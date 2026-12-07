"""
FastAPI server for multi-model Arabic ITSM ticket classification.

Public:   POST /api/classify, GET /api/models, GET /api/models/{id}/status, POST /api/feedback
Account:  /api/auth/*, /api/tokens
Admin:    history, stats, monitoring, export, research, model unload, classify/all

Models load lazily on the first request that needs them (downloaded into MODEL_DIRS on
first use), at most MAX_LOADED_MODELS stay resident, and idle ones are unloaded after
IDLE_UNLOAD_MINUTES.
"""
from __future__ import annotations

import asyncio
import csv
import gc
import io
import os
import subprocess
import sys
import threading
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

import psutil
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware

from app import auth, limits
from app.database import (
    count_classifications,
    export_classifications_csv_rows,
    export_sql_dump,
    get_classification,
    get_monitoring_history,
    get_stats,
    get_visitor_stats,
    init_db,
    insert_classification,
    insert_feedback,
    insert_monitoring_snapshot,
    insert_visitor,
    list_classifications,
    prune_monitoring_log,
)
from app.mailer import send_password_reset, smtp_configured

load_dotenv()

# ── Model state ────────────────────────────────────────────────────────────────
_profiles: dict[str, dict] = {}
_models: dict[str, object] = {}
_last_used: dict[str, float] = {}
_load_state: dict[str, dict] = {}
_state_lock = threading.RLock()
# ponytail: one load at a time so two cold models never sit in RAM together on a small VPS.
_load_lock = threading.Lock()
_inference_sem: asyncio.Semaphore | None = None

# ── Server metrics ─────────────────────────────────────────────────────────────
_active_requests: int = 0
_active_requests_lock = threading.Lock()
_server_start_time: float = time.time()

# ── Research benchmark state ───────────────────────────────────────────────────
_research_state: dict[str, object] = {
    "status": "idle",  # idle | running | success | error
    "started_at": None,
    "finished_at": None,
    "return_code": None,
    "message": "No benchmark has been executed yet.",
    "last_run_cmd": None,
    "last_run_duration_sec": None,
    "log_tail": [],
}
_research_lock = threading.RLock()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _max_loaded() -> int:
    return max(1, _env_int("MAX_LOADED_MODELS", 1))


def _idle_seconds() -> int:
    return max(1, _env_int("IDLE_UNLOAD_MINUTES", 15)) * 60


def _model_root() -> Path:
    first = next((p.strip() for p in os.getenv("MODEL_DIRS", "models").split(";") if p.strip()), "models")
    return Path(first)


def _discover_profiles() -> dict[str, dict]:
    """
    Discover model profiles. Nothing is downloaded here.
    1. MODEL_DIRS — semicolon-separated dirs; each subfolder with heads.pt is a profile
    2. MULTITASK_MODEL_PATH — direct path to one checkpoint
    3. HF_MODEL_REPOS — comma-separated HF repo ids (downloaded on first use into MODEL_DIRS)
    """
    dirs = [Path(p.strip()) for p in os.getenv("MODEL_DIRS", "").split(";") if p.strip()]
    profiles: dict[str, dict] = {}

    def _register(path: Path):
        model_id = path.name.lower().replace(" ", "_")
        if model_id not in profiles:
            profiles[model_id] = {"id": model_id, "name": path.name, "path": str(path), "hf_repo": None}

    for base in dirs:
        if base.is_dir():
            for child in sorted(base.iterdir()):
                if child.is_dir() and (child / "heads.pt").exists():
                    _register(child)

    mt = os.getenv("MULTITASK_MODEL_PATH", "").strip()
    if mt and (Path(mt) / "heads.pt").exists():
        _register(Path(mt))

    for repo_id in [r.strip() for r in os.getenv("HF_MODEL_REPOS", "").split(",") if r.strip()]:
        name = repo_id.rsplit("/", 1)[-1]
        model_id = name.lower().replace(" ", "_")
        if model_id in profiles:
            profiles[model_id]["hf_repo"] = repo_id
        else:
            profiles[model_id] = {
                "id": model_id,
                "name": name,
                "path": str(_model_root() / name),
                "hf_repo": repo_id,
            }
    return profiles


def _default_model_id() -> str:
    env_default = os.getenv("DEFAULT_MODEL_ID")
    if env_default and env_default in _profiles:
        return env_default
    return next(iter(_profiles), "")


def _set_state(model_id: str, *, status: str, progress: int, message: str, error: str | None = None):
    now = time.time()
    with _state_lock:
        current = _load_state.get(model_id, {})
        _load_state[model_id] = {
            "model_id": model_id,
            "status": status,
            "progress": max(0, min(100, int(progress))),
            "message": message,
            "loaded": model_id in _models,
            "error": error,
            "updated_at": now,
            "started_at": current.get("started_at", now) if status == "loading" else now,
        }


def _unload(model_id: str) -> bool:
    with _state_lock:
        if model_id not in _models:
            return False
        del _models[model_id]
        _last_used.pop(model_id, None)
        _load_state.pop(model_id, None)
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    print(f"[models] unloaded {model_id}", flush=True)
    return True


def _ensure_local_files(profile: dict) -> str:
    """Download the HF snapshot into MODEL_DIRS once; reuse it afterwards (volume cache)."""
    local = Path(profile["path"])
    repo = profile.get("hf_repo")
    if not repo:
        return str(local)
    marker = local / ".download_complete"
    if marker.exists() and (local / "heads.pt").exists():
        return str(local)
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(repo_id=repo, repo_type="model", local_dir=str(local))
        marker.write_text("ok\n", encoding="utf-8")
    except Exception:
        if not (local / "heads.pt").exists():
            raise
        print(f"[warn] HF sync failed for {repo}; using existing local files", flush=True)
    return str(local)


def _load_model_blocking(model_id: str) -> None:
    """Runs in a worker thread. Evicts LRU models first so memory stays bounded."""
    with _load_lock:
        if model_id in _models:
            return
        try:
            while len(_models) >= _max_loaded():
                with _state_lock:
                    lru = min(_models, key=lambda m: _last_used.get(m, 0))
                _unload(lru)

            profile = _profiles[model_id]
            _set_state(model_id, status="loading", progress=15,
                       message="Fetching model files (first use downloads them once)")
            path = _ensure_local_files(profile)

            _set_state(model_id, status="loading", progress=60, message="Loading weights into memory")
            from app.classifier import CheckpointClassifier

            try:
                import torch
                torch.set_num_threads(max(1, _env_int("TORCH_NUM_THREADS", 1)))
            except Exception:
                pass
            model = CheckpointClassifier(model_path=path, device=os.getenv("DEVICE") or None)
            with _state_lock:
                _models[model_id] = model
                _last_used[model_id] = time.time()
            _set_state(model_id, status="ready", progress=100, message="Model loaded")
            print(f"[models] loaded {model_id}", flush=True)
        except Exception as exc:
            print(f"[error] loading {model_id} failed: {exc}", flush=True)
            _set_state(model_id, status="error", progress=100, message="Model loading failed", error=str(exc))


def _start_load(model_id: str) -> None:
    with _state_lock:
        if model_id in _models or _load_state.get(model_id, {}).get("status") == "loading":
            return
        _load_state[model_id] = {
            "model_id": model_id, "status": "loading", "progress": 5,
            "message": "Queued for loading", "loaded": False, "error": None,
            "started_at": time.time(), "updated_at": time.time(),
        }
    threading.Thread(target=_load_model_blocking, args=(model_id,), daemon=True).start()


def _status_of(model_id: str) -> dict:
    with _state_lock:
        if model_id in _models:
            last = _last_used.get(model_id, time.time())
            return {
                "model_id": model_id, "status": "ready", "progress": 100, "message": "Model loaded",
                "loaded": True, "error": None,
                "idle_unload_in_sec": max(0, int(last + _idle_seconds() - time.time())),
            }
        state = _load_state.get(model_id)
    if state:
        return {**state, "idle_unload_in_sec": None}
    return {"model_id": model_id, "status": "idle", "progress": 0, "message": "Not loaded. It loads on the first request.",
            "loaded": False, "error": None, "idle_unload_in_sec": None}


def _get_ready_model(model_id: str):
    """Return the loaded model, or kick off loading and answer 503 + Retry-After."""
    if model_id not in _profiles:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")
    with _state_lock:
        model = _models.get(model_id)
        if model is not None:
            _last_used[model_id] = time.time()
            return model
        failed = _load_state.get(model_id, {}).get("status") == "error"
    if failed:
        _load_state.pop(model_id, None)  # allow a retry on the next request
    _start_load(model_id)
    status = _status_of(model_id)
    raise HTTPException(
        status_code=503,
        detail={**status, "message": "Model is warming up. Retry shortly."},
        headers={"Retry-After": "5"},
    )


def _reap_idle_models() -> None:
    cutoff = time.time() - _idle_seconds()
    with _state_lock:
        idle = [m for m in _models if _last_used.get(m, 0) < cutoff]
    for m in idle:
        _unload(m)


def _update_research_state(**kwargs):
    with _research_lock:
        _research_state.update(kwargs)


def _append_research_log(line: str, limit: int = 120):
    text = line.strip()
    if not text:
        return
    with _research_lock:
        logs = list(_research_state.get("log_tail", []))
        logs.append(text)
        _research_state["log_tail"] = logs[-limit:]


def _run_research_benchmark(
    limit: int | None = None,
    split_name: str = "test",
    model_a_id_override: str | None = None,
    model_b_id_override: str | None = None,
    model_a_path_override: str | None = None,
    model_b_path_override: str | None = None,
    dataset_csv_override: str | None = None,
    dataset_url_override: str | None = None,
):
    model_a_id = (model_a_id_override or os.getenv("COMPARISON_MODEL_A_ID", "marbert-arabic-itsm-l3-categories")).strip()
    model_b_id = (model_b_id_override or os.getenv("COMPARISON_MODEL_B_ID", "arabert-arabic-itsm-l3-categories")).strip()
    model_a_path = (model_a_path_override or os.getenv("COMPARISON_MODEL_A_PATH", "")).strip()
    model_b_path = (model_b_path_override or os.getenv("COMPARISON_MODEL_B_PATH", "")).strip()
    if not model_a_path and model_a_id in _profiles:
        model_a_path = str(_profiles[model_a_id]["path"])
    if not model_b_path and model_b_id in _profiles:
        model_b_path = str(_profiles[model_b_id]["path"])

    dataset_csv = (dataset_csv_override or os.getenv("COMPARISON_DATASET_CSV", "data/processed/test.csv")).strip()
    dataset_url = (dataset_url_override or os.getenv("COMPARISON_DATASET_URL", "")).strip()
    model_a_url = os.getenv(
        "COMPARISON_MODEL_A_URL",
        "https://huggingface.co/albaz2000/marbert-arabic-itsm-l3-categories",
    ).strip()
    model_b_url = os.getenv(
        "COMPARISON_MODEL_B_URL",
        "https://huggingface.co/albaz2000/arabert-arabic-itsm-l3-categories",
    ).strip()
    dataset_hf_url = os.getenv(
        "COMPARISON_DATASET_HF_URL",
        "https://huggingface.co/datasets/albaz2000/arabic-itsm-dataset",
    ).strip()

    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "run_model_comparison.py"
    cmd = [
        sys.executable,
        str(script_path),
        "--split-name",
        split_name,
        "--model-a-id",
        model_a_id,
        "--model-b-id",
        model_b_id,
        "--model-a-url",
        model_a_url,
        "--model-b-url",
        model_b_url,
        "--dataset-hf-url",
        dataset_hf_url,
    ]
    if dataset_csv:
        cmd.extend(["--dataset-csv", dataset_csv])
    if dataset_url:
        cmd.extend(["--dataset-url", dataset_url])
    if model_a_path:
        cmd.extend(["--model-a-path", model_a_path])
    if model_b_path:
        cmd.extend(["--model-b-path", model_b_path])
    if limit is not None:
        cmd.extend(["--limit", str(limit)])

    _update_research_state(
        status="running",
        started_at=time.time(),
        finished_at=None,
        return_code=None,
        message="Benchmark is running.",
        last_run_cmd=" ".join(cmd),
        last_run_duration_sec=None,
        log_tail=[],
    )

    start = time.perf_counter()
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except Exception as exc:
        _update_research_state(
            status="error",
            finished_at=time.time(),
            return_code=-1,
            message=f"Failed to start benchmark: {exc}",
        )
        return

    assert proc.stdout is not None
    for line in proc.stdout:
        _append_research_log(line)

    code = proc.wait()
    duration = round(time.perf_counter() - start, 2)
    if code == 0:
        _update_research_state(
            status="success",
            finished_at=time.time(),
            return_code=0,
            message="Benchmark completed successfully.",
            last_run_duration_sec=duration,
        )
    else:
        _update_research_state(
            status="error",
            finished_at=time.time(),
            return_code=code,
            message="Benchmark failed. Check logs for details.",
            last_run_duration_sec=duration,
        )


def _start_research_benchmark(
    limit: int | None = None,
    split_name: str = "test",
    model_a_id_override: str | None = None,
    model_b_id_override: str | None = None,
    model_a_path_override: str | None = None,
    model_b_path_override: str | None = None,
    dataset_csv_override: str | None = None,
    dataset_url_override: str | None = None,
) -> bool:
    with _research_lock:
        if _research_state.get("status") == "running":
            return False
    t = threading.Thread(
        target=_run_research_benchmark,
        kwargs={
            "limit": limit,
            "split_name": split_name,
            "model_a_id_override": model_a_id_override,
            "model_b_id_override": model_b_id_override,
            "model_a_path_override": model_a_path_override,
            "model_b_path_override": model_b_path_override,
            "dataset_csv_override": dataset_csv_override,
            "dataset_url_override": dataset_url_override,
        },
        daemon=True,
    )
    t.start()
    return True



# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _profiles, _inference_sem
    init_db()
    auth.ensure_admin_user()
    print("[ok] SQLite database initialized", flush=True)

    _profiles = _discover_profiles()
    print(f"[ok] {len(_profiles)} model profile(s): {', '.join(_profiles) or 'none'}", flush=True)
    _inference_sem = asyncio.Semaphore(1)

    async def _housekeeping_loop():
        while True:
            await asyncio.sleep(60)
            try:
                _reap_idle_models()
                limits.prune()
                auth.cleanup_expired()
                cpu = psutil.cpu_percent(interval=None)
                mem = psutil.Process().memory_info().rss / (1024 * 1024)
                with _active_requests_lock:
                    active = _active_requests
                insert_monitoring_snapshot(cpu, mem, active)
                prune_monitoring_log(keep_hours=48)
            except Exception as exc:
                print(f"[warn] housekeeping failed: {exc}", flush=True)

    task = asyncio.create_task(_housekeeping_loop())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


# ── App ────────────────────────────────────────────────────────────────────────

_OPENAPI_TAGS = [
    {"name": "Inference", "description": "Classify Arabic IT service-management tickets (public, rate limited)."},
    {"name": "Models", "description": "List models and their load state. Models load automatically on first request."},
    {"name": "Feedback", "description": "Thumbs-up / thumbs-down on a classification."},
    {"name": "Account", "description": "Register, login, password reset (browser session cookie)."},
    {"name": "Tokens", "description": "Personal API tokens (7-day expiry) for higher rate limits."},
    {"name": "Admin", "description": "Admin-only: history, stats, monitoring, export, research, model unload."},
    {"name": "Health", "description": "Liveness probe."},
]

_API_DESCRIPTION = """\
Classify **Arabic IT service-management tickets** into hierarchical categories (L1 / L2 / L3,
plus priority and sentiment when the checkpoint has those heads).

### Authentication
* **Anonymous** — no header needed. Strict per-IP limits.
* **API token** — create one at `/account`, then send `Authorization: Bearer itsm_...`.
  Tokens expire after 7 days.

### Rate limits
| Caller | Per minute | Per day |
|---|---|---|
| Anonymous (per IP) | 3 | 20 |
| API token / signed-in user | 20 | 1000 |

Over the limit → `429` with a `Retry-After` header.

### Cold models
Models load on demand and unload after a period of inactivity. If the model is cold,
`POST /api/classify` returns `503` with `Retry-After: 5` and a `progress` value — retry until it answers.

Human-friendly guide with examples: **`/docs`**.
"""

app = FastAPI(
    title="Arabic ITSM Classifier API",
    description=_API_DESCRIPTION,
    version="4.0.0",
    lifespan=lifespan,
    docs_url="/swagger",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    openapi_tags=_OPENAPI_TAGS,
    contact={"name": "Mo-Baz", "url": "https://huggingface.co/albaz2000"},
    license_info={"name": "MIT"},
)

app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/assets", StaticFiles(directory="assets"), name="assets")


class VisitorMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        global _active_requests
        path = request.url.path
        if not path.startswith(("/static", "/assets", "/api/health", "/api/models")):
            try:
                insert_visitor(auth.client_ip(request), path, request.headers.get("user-agent", "")[:300])
            except Exception:
                pass
        with _active_requests_lock:
            _active_requests += 1
        try:
            response = await call_next(request)
        finally:
            with _active_requests_lock:
                _active_requests -= 1
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("X-Frame-Options", "DENY")
        return response


app.add_middleware(VisitorMiddleware)


# ── Request bodies ─────────────────────────────────────────────────────────────

class TicketIn(BaseModel):
    title_ar: str = Field(..., min_length=1, max_length=300, description="Arabic ticket title")
    description_ar: str = Field("", max_length=2000, description="Arabic ticket body (optional, improves accuracy)")
    website: str | None = Field(None, description="Leave empty (bot trap).", json_schema_extra={"deprecated": True})

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "title_ar": "مشكلة في الاتصال بالإنترنت",
                "description_ar": "لا يمكنني الاتصال بالإنترنت منذ الصباح، الشبكة ظاهرة لكن لا يوجد اتصال فعلي.",
            }]
        }
    }


class FeedbackIn(BaseModel):
    classification_id: int
    thumbs: str
    comment: str | None = Field(None, max_length=1000)
    email: str | None = Field(None, max_length=254)


class CredentialsIn(BaseModel):
    email: str = Field(..., max_length=254)
    password: str = Field(..., max_length=128)
    website: str | None = None
    turnstile_token: str | None = None


class ForgotIn(BaseModel):
    email: str = Field(..., max_length=254)
    website: str | None = None
    turnstile_token: str | None = None


class ResetIn(BaseModel):
    token: str = Field(..., max_length=200)
    password: str = Field(..., max_length=128)


class ChangePasswordIn(BaseModel):
    current_password: str = Field(..., max_length=128)
    new_password: str = Field(..., max_length=128)


class TokenIn(BaseModel):
    name: str = Field("token", max_length=60)


class ResearchRunIn(BaseModel):
    limit: int | None = None
    split_name: str = "test"
    dataset_csv: str | None = None
    dataset_url: str | None = None
    model_a_id: str | None = None
    model_b_id: str | None = None
    model_a_path: str | None = None
    model_b_path: str | None = None


def _honeypot(value: str | None) -> None:
    if value:
        raise HTTPException(status_code=400, detail="Bad request.")


# ── Public: models ─────────────────────────────────────────────────────────────

@app.get("/api/models", tags=["Models"], summary="List models and load state")
async def list_models():
    items = []
    for model_id, profile in _profiles.items():
        st = _status_of(model_id)
        model = _models.get(model_id)
        items.append({
            "id": model_id,
            "name": profile["name"],
            "hf_repo": profile.get("hf_repo"),
            "loaded": st["loaded"],
            "status": st["status"],
            "progress": st["progress"],
            "idle_unload_in_sec": st.get("idle_unload_in_sec"),
            "tasks": getattr(model, "tasks", []) if model else [],
        })
    return {
        "default_model_id": _default_model_id(),
        "max_loaded_models": _max_loaded(),
        "idle_unload_minutes": _idle_seconds() // 60,
        "models": items,
    }


@app.get("/api/models/{model_id}/status", tags=["Models"], summary="Model load status (poll while warming up)")
async def model_status(model_id: str):
    if model_id not in _profiles:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")
    return _status_of(model_id)


@app.post("/api/models/{model_id}/unload", tags=["Admin"], summary="Unload a model from memory (admin)")
async def unload_model(model_id: str, _admin=Depends(auth.require_admin)):
    if model_id not in _profiles:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")
    done = _unload(model_id)
    return {"model_id": model_id, "status": "idle", "message": "Model unloaded" if done else "Model was not loaded"}


# ── Public: inference ──────────────────────────────────────────────────────────

async def _predict(clf, body: TicketIn) -> dict:
    assert _inference_sem is not None
    try:
        await asyncio.wait_for(_inference_sem.acquire(), timeout=20)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=503, detail="Server busy, retry shortly.", headers={"Retry-After": "3"})
    try:
        return await asyncio.get_running_loop().run_in_executor(None, clf.predict, body.title_ar, body.description_ar)
    finally:
        _inference_sem.release()


@app.post(
    "/api/classify",
    tags=["Inference"],
    summary="Classify an Arabic ticket",
    responses={
        429: {"description": "Rate limit exceeded (see Retry-After)."},
        503: {"description": "Model warming up (see Retry-After and detail.progress) or server busy."},
    },
)
async def classify(
    body: TicketIn,
    request: Request,
    response: Response,
    model_id: str | None = Query(default=None, description="Model id from `/api/models`. Defaults to the server default."),
):
    api_start = time.perf_counter()
    _honeypot(body.website)
    if not body.title_ar.strip():
        raise HTTPException(status_code=400, detail="title_ar must not be empty")
    ident = auth.identify(request)

    target = model_id or _default_model_id()
    if not target:
        raise HTTPException(status_code=503, detail="No model profiles available")
    if target in _profiles and target not in _models and ident["kind"] != "admin":
        # cold loads are expensive: cap how often one caller can trigger them
        if _load_state.get(target, {}).get("status") != "loading":
            limits.check(f"warm:{ident['key']}", 4 if ident["kind"] == "anon" else 12, 3600)
    clf = _get_ready_model(target)  # 503 while warming up; polling is not counted against quota

    remaining = limits.check_inference(ident)
    if remaining >= 0:
        response.headers["X-RateLimit-Remaining"] = str(remaining)

    try:
        result = await _predict(clf, body)
    except HTTPException:
        raise
    except Exception as exc:
        print(f"[error] inference failed for {target}: {exc}", flush=True)
        raise HTTPException(status_code=500, detail="Inference error")
    with _state_lock:
        _last_used[target] = time.time()

    result["model_id"] = target
    result["tasks"] = clf.tasks
    result["api_time_ms"] = round((time.perf_counter() - api_start) * 1000, 1)
    try:
        result["classification_id"] = insert_classification(
            ticket_title=body.title_ar,
            ticket_text=body.description_ar,
            model_id=target,
            model_response=result,
            api_time_ms=result["api_time_ms"],
            inference_time_ms=float(result.get("latency_ms", 0)),
        )
    except Exception as exc:
        print(f"[warn] DB insert failed: {exc}", flush=True)
        result["classification_id"] = None
    return result


@app.post("/api/classify/all", tags=["Admin"], summary="Classify with every model (admin, slow)")
async def classify_all(body: TicketIn, _admin=Depends(auth.require_admin)):
    results = []
    for mid in _profiles:
        # admin path: wait for each model to load in turn (evicting the previous one)
        await asyncio.get_running_loop().run_in_executor(None, _load_model_blocking, mid)
        clf = _models.get(mid)
        if clf is None:
            results.append({"model_id": mid, "error": _status_of(mid).get("error")})
            continue
        result = await _predict(clf, body)
        result["model_id"] = mid
        result["tasks"] = clf.tasks
        results.append(result)
    return {"count": len(results), "results": results}


@app.post("/api/feedback", tags=["Feedback"], summary="Thumbs up/down on a classification")
async def api_feedback(body: FeedbackIn, request: Request):
    limits.check(f"fb:{auth.client_ip(request)}", 10, 60)
    if body.thumbs not in ("up", "down"):
        raise HTTPException(status_code=400, detail="thumbs must be 'up' or 'down'")
    try:
        fid = insert_feedback(body.classification_id, body.thumbs, body.comment, body.email)
    except Exception:
        raise HTTPException(status_code=400, detail="Unknown classification_id")
    return {"feedback_id": fid, "status": "ok"}


# ── Account ────────────────────────────────────────────────────────────────────

def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        auth.SESSION_COOKIE, token, max_age=auth.SESSION_TTL, httponly=True,
        secure=os.getenv("COOKIE_SECURE", "1") == "1", samesite="lax", path="/",
    )


def _public_base(request: Request) -> str:
    return os.getenv("PUBLIC_BASE_URL", "").rstrip("/") or str(request.base_url).rstrip("/")


@app.get("/api/config", tags=["Account"], summary="Public UI config + caller's identity and quota")
async def api_config(request: Request):
    try:
        ident = auth.identify(request)
    except HTTPException:
        ident = {"kind": "anon", "key": f"ip:{auth.client_ip(request)}", "user": None}
    t = limits.tiers()
    tier = t["anonymous"] if ident["kind"] == "anon" else t["user"]
    return {
        "user": ident["user"],
        "tier": ident["kind"],
        "limits": t,
        "remaining_today": None if ident["kind"] == "admin"
        else limits.peek(f"inf:day:{ident['key']}", tier["per_day"], 86400),
        "turnstile_site_key": limits.turnstile_site_key() or None,
        "email_enabled": smtp_configured(),
    }


@app.post("/api/auth/register", tags=["Account"], summary="Create an account")
async def register(body: CredentialsIn, request: Request, response: Response):
    ip = auth.client_ip(request)
    _honeypot(body.website)
    limits.check(f"register:{ip}", 5, 3600)
    limits.verify_turnstile(body.turnstile_token, ip)
    email = auth.validate_credentials(body.email, body.password)
    user = auth.create_user(email, body.password)
    _set_session_cookie(response, auth.create_session(user["id"]))
    return {"user": user}


@app.post("/api/auth/login", tags=["Account"], summary="Sign in (sets session cookie)")
async def login(body: CredentialsIn, request: Request, response: Response):
    _honeypot(body.website)
    limits.check(f"login:{auth.client_ip(request)}", 10, 900)
    limits.check(f"login-email:{body.email.strip().lower()}", 10, 900)
    user = auth.authenticate(body.email, body.password)
    _set_session_cookie(response, auth.create_session(user["id"]))
    return {"user": user}


@app.post("/api/auth/logout", tags=["Account"], summary="Sign out")
async def logout(request: Request, response: Response):
    token = request.cookies.get(auth.SESSION_COOKIE)
    if token:
        auth.delete_session(token)
    response.delete_cookie(auth.SESSION_COOKIE, path="/")
    return {"status": "ok"}


@app.post("/api/auth/forgot", tags=["Account"], summary="Email a password-reset link")
async def forgot(body: ForgotIn, request: Request):
    ip = auth.client_ip(request)
    _honeypot(body.website)
    email = body.email.strip().lower()
    limits.check(f"forgot:{ip}", 3, 3600)
    limits.check(f"forgot-email:{email}", 3, 3600)
    limits.verify_turnstile(body.turnstile_token, ip)
    user = auth.get_user_by_email(email)
    if user:
        link = f"{_public_base(request)}/reset?token={auth.create_reset(user['id'])}"
        send_password_reset(user["email"], link)
    # same answer either way: no account enumeration
    return {"status": "ok", "message": "If that email has an account, a reset link is on its way."}


@app.post("/api/auth/reset", tags=["Account"], summary="Set a new password using a reset token")
async def reset_password(body: ResetIn, request: Request):
    limits.check(f"reset:{auth.client_ip(request)}", 10, 3600)
    if not 8 <= len(body.password) <= 128:
        raise HTTPException(status_code=400, detail="Password must be 8-128 characters.")
    auth.consume_reset(body.token, body.password)
    return {"status": "ok"}


@app.post("/api/auth/password", tags=["Account"], summary="Change password (signed in)")
async def change_password(body: ChangePasswordIn, request: Request, response: Response,
                          user=Depends(auth.require_user)):
    limits.check(f"chpw:{user['id']}", 5, 3600)
    auth.authenticate(user["email"], body.current_password)
    if not 8 <= len(body.new_password) <= 128:
        raise HTTPException(status_code=400, detail="Password must be 8-128 characters.")
    auth.set_password(user["id"], body.new_password)  # also kills other sessions
    _set_session_cookie(response, auth.create_session(user["id"]))
    return {"status": "ok"}


# ── API tokens ─────────────────────────────────────────────────────────────────

@app.get("/api/tokens", tags=["Tokens"], summary="List your active API tokens")
async def tokens_list(user=Depends(auth.require_user)):
    return {"tokens": auth.list_tokens(user["id"]), "max_active": auth.MAX_ACTIVE_TOKENS}


@app.post("/api/tokens", tags=["Tokens"], summary="Create an API token (shown once, 7-day expiry)")
async def tokens_create(body: TokenIn, user=Depends(auth.require_user)):
    return auth.create_token(user["id"], body.name)


@app.delete("/api/tokens/{token_id}", tags=["Tokens"], summary="Revoke an API token")
async def tokens_revoke(token_id: int, user=Depends(auth.require_user)):
    auth.revoke_token(user["id"], token_id)
    return {"status": "ok"}


# ── Admin ──────────────────────────────────────────────────────────────────────

@app.get("/api/classifications", tags=["Admin"], summary="Paginated classification history")
async def api_list_classifications(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    _admin=Depends(auth.require_admin),
):
    return {"total": count_classifications(), "limit": limit, "offset": offset,
            "items": list_classifications(limit=limit, offset=offset)}


@app.get("/api/classifications/{classification_id}", tags=["Admin"], summary="One classification record")
async def api_get_classification(classification_id: int, _admin=Depends(auth.require_admin)):
    row = get_classification(classification_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Classification {classification_id} not found")
    return row


@app.get("/api/stats", tags=["Admin"], summary="Aggregated usage stats")
async def api_stats(_admin=Depends(auth.require_admin)):
    return get_stats()


@app.get("/api/monitoring", tags=["Admin"], summary="Process stats + 24h history")
async def api_monitoring(_admin=Depends(auth.require_admin)):
    proc = psutil.Process()
    limit_bytes = None
    try:  # cgroup v2 memory limit (container cap)
        raw = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        limit_bytes = int(raw) if raw.isdigit() else None
    except Exception:
        pass
    return {
        "current": {
            "cpu_pct": psutil.cpu_percent(interval=None),
            "mem_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
            "mem_limit_mb": round(limit_bytes / (1024 * 1024)) if limit_bytes else None,
            "uptime_seconds": round(time.time() - _server_start_time),
            "active_requests": _active_requests,
            "loaded_models": list(_models),
        },
        "history_24h": get_monitoring_history(hours=24),
        "visitor_stats": get_visitor_stats(),
    }


@app.get("/api/export/csv", tags=["Admin"], summary="All classifications as CSV (zip)")
async def api_export_csv(_admin=Depends(auth.require_admin)):
    rows = export_classifications_csv_rows()
    buf = io.StringIO()
    if rows:
        writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("classifications.csv", ("﻿" + buf.getvalue()).encode("utf-8"))
    zip_buf.seek(0)
    return StreamingResponse(zip_buf, media_type="application/zip",
                             headers={"Content-Disposition": "attachment; filename=itsm_classifications.zip"})


@app.get("/api/export/sql", tags=["Admin"], summary="Full SQLite dump (contains user hashes; keep private)")
async def api_export_sql(_admin=Depends(auth.require_admin)):
    dump = export_sql_dump()
    return StreamingResponse(iter([dump.encode("utf-8")]), media_type="text/plain; charset=utf-8",
                             headers={"Content-Disposition": "attachment; filename=itsm_backup.sql"})


@app.get("/api/research/status", tags=["Admin"], summary="Benchmark status")
async def api_research_status(_admin=Depends(auth.require_admin)):
    with _research_lock:
        return dict(_research_state)


@app.post("/api/research/run", tags=["Admin"], summary="Run offline model comparison (needs free RAM)")
async def api_research_run(body: ResearchRunIn, _admin=Depends(auth.require_admin)):
    if body.limit is not None and body.limit <= 0:
        raise HTTPException(status_code=400, detail="limit must be positive when provided")
    started = _start_research_benchmark(
        limit=body.limit, split_name=body.split_name,
        model_a_id_override=body.model_a_id, model_b_id_override=body.model_b_id,
        model_a_path_override=body.model_a_path, model_b_path_override=body.model_b_path,
        dataset_csv_override=body.dataset_csv, dataset_url_override=body.dataset_url,
    )
    with _research_lock:
        return {"accepted": started,
                "message": "Benchmark started." if started else "Benchmark is already running.",
                "status": dict(_research_state)}


# ── Health ─────────────────────────────────────────────────────────────────────

@app.get("/api/health", tags=["Health"], summary="Liveness probe")
async def health():
    return {
        "status": "ok",
        "profiles_count": len(_profiles),
        "loaded_models_count": len(_models),
        "default_model_id": _default_model_id(),
    }


# ── Pages ──────────────────────────────────────────────────────────────────────

def _page(name: str) -> FileResponse:
    return FileResponse(f"static/{name}.html", headers={"Cache-Control": "no-cache"})


@app.get("/", include_in_schema=False)
async def home_page():
    return _page("index")


@app.get("/models", include_in_schema=False)
async def models_page():
    return _page("models")


@app.get("/models/{model_id}", include_in_schema=False)
async def model_page(model_id: str):
    if model_id not in _profiles:
        return RedirectResponse(url="/models")
    return _page("model")


@app.get("/docs", include_in_schema=False)
async def docs_page():
    return _page("docs")


@app.get("/login", include_in_schema=False)
@app.get("/register", include_in_schema=False)
@app.get("/forgot", include_in_schema=False)
@app.get("/reset", include_in_schema=False)
async def auth_page():
    return _page("auth")


@app.get("/account", include_in_schema=False)
async def account_page(request: Request):
    if not auth.user_from_session(request.cookies.get(auth.SESSION_COOKIE)):
        return RedirectResponse(url="/login?next=/account")
    return _page("account")


@app.get("/admin", include_in_schema=False)
async def admin_page(request: Request):
    user = auth.user_from_session(request.cookies.get(auth.SESSION_COOKIE))
    if not user:
        return RedirectResponse(url="/login?next=/admin")
    if not user["is_admin"]:
        return RedirectResponse(url="/")
    return _page("admin")


# old URLs → new admin tabs
for _old, _tab in {"/dashboard": "overview", "/monitoring": "monitoring",
                   "/admin/export": "export", "/research": "research"}.items():
    app.add_api_route(_old, (lambda t: (lambda: RedirectResponse(url=f"/admin#{t}")))(_tab),
                      include_in_schema=False)
