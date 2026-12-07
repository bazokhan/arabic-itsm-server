# Arabic ITSM Classification Server
### Multi-Model FastAPI Inference + Per-Model Demo Pages

> **Faculty of Computers and Artificial Intelligence - Cairo University**  
> Professional Master's in Cloud Computing Networks - February 2026  
> **Author**: Mohamed A. Elbaz | **Supervisor**: Dr. Eman E. Sanad

---

## Overview

This repository is the serving layer for Arabic ITSM ticket classification:

- public playground (`/`) and model pages (`/models`, `/models/{model_id}`)
- public JSON API (`POST /api/classify`) with human docs at `/docs` and OpenAPI at `/swagger`
- accounts (register / sign in / password reset by email) and personal API tokens (7-day expiry)
- per-IP and per-token rate limits, honeypot fields, optional Cloudflare Turnstile
- models load on first request, at most `MAX_LOADED_MODELS` stay in memory, idle ones unload after `IDLE_UNLOAD_MINUTES`
- admin console (`/admin`): history, stats, model status/unload, monitoring, export, research benchmark
- dynamic task support per checkpoint (`l1`, `l2`, `l3`, etc. based on `heads.pt`)

Companion repositories:

- Training remote: `https://github.com/bazokhan/arabic-itsm-classification.git`
- Dataset remote: `git@github.com:bazokhan/arabic-itsm-dataset.git`

---

## Academic Documentation

For academic traceability and reproducibility:

- Classification docs: `https://github.com/bazokhan/arabic-itsm-classification/tree/master/docs`
- Project abstract: `https://github.com/bazokhan/arabic-itsm-classification/blob/master/docs/abstract.pdf`
- Dataset methodology: `https://github.com/bazokhan/arabic-itsm-dataset`
- Inference validity notes in this repo: [docs/academic_inference_notes.md](/D:/AI/arabic-itsm-server/docs/academic_inference_notes.md)
- Comparison methodology: [docs/model_comparison_methodology.md](/D:/AI/arabic-itsm-server/docs/model_comparison_methodology.md)
- Cloud demo deployment guide: [docs/cloud_demo_guide.md](/D:/AI/arabic-itsm-server/docs/cloud_demo_guide.md)
- Coolify VPS Docker deployment guide: [docs/coolify_deployment_guide.md](/D:/AI/arabic-itsm-server/docs/coolify_deployment_guide.md)

`docs/academic_inference_notes.md` includes:
- tokenizer consistency fix (2026-02-26),
- why it matters for experimental validity,
- multi-model demo protocol.

---

## Repository Structure

```text
arabic-itsm-server/
├── app/
│   ├── main.py          # routes, model lifecycle (lazy load, LRU, idle unload)
│   ├── auth.py          # users, sessions, password resets, API tokens (stdlib crypto)
│   ├── limits.py        # in-process rate limiter + optional Turnstile check
│   ├── mailer.py        # SMTP (Zoho) password-reset mail
│   ├── database.py      # SQLite schema + queries
│   └── classifier.py    # checkpoint inference
├── static/
│   ├── css/app.css, js/app.js     # shared design system, shell, i18n (AR/EN), playground
│   ├── index.html, models.html, model.html, docs.html
│   ├── auth.html, account.html, admin.html
│   └── reports/         # generated research artefacts
├── scripts/             # entrypoint.sh, run_model_comparison.py
├── tests/               # pytest smoke checks (no torch needed)
├── docker-compose.yaml  # local / fresh-server run (production uses the Dockerfile on Coolify)
└── Dockerfile
```

---

## Getting Started

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

Install PyTorch separately (CPU/CUDA as needed), for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 2) Place checkpoints

Any subfolder containing `heads.pt` is treated as a model profile candidate.

Model discovery is controlled only from `.env` (`MODEL_DIRS`):

```env
MODEL_DIRS=models;D:/AI/custom-checkpoints
DEFAULT_MODEL_ID=marbert_l2_best
DEVICE=cpu
```

### 3) Run

```bash
uvicorn app.main:app --reload
```

Open:

- Playground: `http://127.0.0.1:8000/`
- API docs: `http://127.0.0.1:8000/docs` (OpenAPI explorer at `/swagger`)
- Admin: `http://127.0.0.1:8000/admin` (sign in as `ADMIN_EMAIL`; set `COOKIE_SECURE=0` for plain-http local runs)
  Set `ADMIN_PASSWORD` to give that account a password without email: it is re-applied at every start, so it overrides a password changed in the UI.

Run the checks: `pytest -q tests`

---

## API Guide

Full guide with curl / Python / JavaScript examples: `/docs`.

| Endpoint | Access |
|---|---|
| `POST /api/classify?model_id=<id>` | public (rate limited) |
| `GET /api/models`, `GET /api/models/{id}/status` | public |
| `POST /api/feedback` | public (rate limited) |
| `/api/auth/*`, `/api/config` | public |
| `GET/POST/DELETE /api/tokens` | signed in |
| `/api/classifications`, `/api/stats`, `/api/monitoring`, `/api/export/*`, `/api/research/*`, `POST /api/models/{id}/unload`, `POST /api/classify/all` | admin |

Auth: `Authorization: Bearer itsm_...` (token from `/account`) or the browser session cookie.
A cold model answers `503` with `Retry-After: 5` while it loads; retry the same request.
There is no manual preload: models load when a request needs them.

---

## Comparative Model Evaluation

Use the offline pipeline to benchmark two local checkpoints on a labeled split and publish artifacts directly to the web UI.

### Run the benchmark

```bash
python scripts/run_model_comparison.py
```

Or from the web UI:

- open `/admin#research` (admin only)
- click **Run benchmark** and watch the log tail

### Deployment-safe configuration

The comparison runner is not tied to a local Windows path.  
The repository includes a committed split at:

- `data/processed/test.csv`

On deployed servers, configure `.env` with:

- `COMPARISON_MODEL_A_ID` / `COMPARISON_MODEL_B_ID` (or explicit `*_PATH`)
- `COMPARISON_DATASET_CSV=data/processed/test.csv` (default and recommended)
- `COMPARISON_MODEL_A_URL`, `COMPARISON_MODEL_B_URL`, dataset reference URLs

Optional arguments:

```bash
python scripts/run_model_comparison.py ^
  --dataset-csv "data/processed/test.csv" ^
  --model-a-path "models/marbert_l1_l2_l3_best" ^
  --model-b-path "models/arabert_l1_l2_l3_best" ^
  --model-a-id "marbert-arabic-itsm-l3-categories" ^
  --model-b-id "arabert-arabic-itsm-l3-categories" ^
  --split-name "test" ^
  --bootstrap-samples 1000
```

Generated artifacts (under `static/reports/`):

- `model_comparison_raw_predictions.csv` — ticket-level predictions and confidences.
- `model_comparison_report.json` — all aggregate metrics, paired tests, chart-ready payloads.
- `model_comparison_article.md` — auto-generated narrative article text.

Then open:

- `/admin#export` (download DB backups + comparison artifacts)

---

## Tokenizer Consistency Note

A critical inference fix was applied: local paths are no longer allowed to silently fallback tokenizer loading when tokenizer assets are missing.  
The loader now prefers tokenizer-bearing checkpoints (especially L3 for two-checkpoint setups), then falls back to `UBC-NLP/MARBERTv2`.

See: [docs/academic_inference_notes.md](/D:/AI/arabic-itsm-server/docs/academic_inference_notes.md)

---

## Recommended Workspace Layout

```text
D:/AI/
├── arabic-itsm-dataset/
├── arabic-itsm-classification/
└── arabic-itsm-server/
```

---

## Citation

```bibtex
@misc{elbaz2026arabic_server,
  title   = {Arabic ITSM Classification Server: Multi-Model FastAPI Inference and Web Demo Layer},
  author  = {Elbaz, Mohamed A.},
  year    = {2026},
  note    = {Professional Master's Project, Faculty of Computers and Artificial Intelligence, Cairo University. Supervised by Dr. Eman E. Sanad.}
}
```

## License

MIT
