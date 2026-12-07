"""In-process sliding-window rate limiter + Turnstile verification."""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.parse
import urllib.request
from collections import defaultdict, deque

from fastapi import HTTPException

# ponytail: in-process limiter, correct for a single uvicorn worker; move to Redis if >1 worker.
_hits: dict[str, deque] = defaultdict(deque)
_lock = threading.Lock()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def check(key: str, limit: int, window_s: int) -> int:
    """Record a hit for key; raise 429 if over limit. Returns remaining."""
    now = time.time()
    with _lock:
        q = _hits[key]
        while q and q[0] <= now - window_s:
            q.popleft()
        if len(q) >= limit:
            retry = int(q[0] + window_s - now) + 1
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Slow down or use an API token.",
                headers={"Retry-After": str(retry), "X-RateLimit-Remaining": "0"},
            )
        q.append(now)
        return limit - len(q)


def peek(key: str, limit: int, window_s: int) -> int:
    now = time.time()
    with _lock:
        q = _hits.get(key)
        used = sum(1 for t in q if t > now - window_s) if q else 0
    return max(0, limit - used)


def tiers() -> dict:
    return {
        "anonymous": {
            "per_minute": _env_int("RL_ANON_PER_MIN", 3),
            "per_day": _env_int("RL_ANON_PER_DAY", 20),
            "global_per_day": _env_int("RL_ANON_GLOBAL_PER_DAY", 500),
        },
        "user": {
            "per_minute": _env_int("RL_USER_PER_MIN", 20),
            "per_day": _env_int("RL_USER_PER_DAY", 1000),
        },
    }


def check_inference(identity: dict) -> int:
    """identity: {'kind': 'anon'|'user'|'admin', 'key': str}. Returns remaining today."""
    kind = identity["kind"]
    if kind == "admin":
        return -1
    t = tiers()
    if kind == "anon":
        a = t["anonymous"]
        # check day budget before consuming the global pool
        check(f"inf:min:{identity['key']}", a["per_minute"], 60)
        remaining = check(f"inf:day:{identity['key']}", a["per_day"], 86400)
        check("inf:global-anon", a["global_per_day"], 86400)
        return remaining
    u = t["user"]
    check(f"inf:min:{identity['key']}", u["per_minute"], 60)
    return check(f"inf:day:{identity['key']}", u["per_day"], 86400)


def prune() -> None:
    now = time.time()
    with _lock:
        for k in [k for k, q in _hits.items() if not q or q[-1] <= now - 86400]:
            del _hits[k]


def reset_all() -> None:
    with _lock:
        _hits.clear()


# ── Cloudflare Turnstile (optional) ──────────────────────────────────────────

def turnstile_site_key() -> str:
    return os.getenv("TURNSTILE_SITE_KEY", "")


def verify_turnstile(token: str | None, ip: str) -> None:
    secret = os.getenv("TURNSTILE_SECRET", "")
    if not secret:
        return
    if not token:
        raise HTTPException(status_code=400, detail="Bot check missing. Reload the page and try again.")
    data = urllib.parse.urlencode({"secret": secret, "response": token, "remoteip": ip}).encode()
    try:
        with urllib.request.urlopen(
            "https://challenges.cloudflare.com/turnstile/v0/siteverify", data=data, timeout=10
        ) as r:
            ok = json.load(r).get("success", False)
    except Exception:
        ok = False
    if not ok:
        raise HTTPException(status_code=400, detail="Bot check failed. Reload the page and try again.")
