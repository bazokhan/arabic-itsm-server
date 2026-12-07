#!/usr/bin/env bash
set -euo pipefail

# Models are NOT downloaded here: the server starts immediately (so the
# healthcheck passes) and each model is fetched into MODEL_DIRS on its first
# request. With a persistent /data volume that happens once, ever.
mkdir -p "${MODEL_DIRS:-/data/models}" "${HF_HOME:-/data/hf_cache}"
mkdir -p "$(dirname "${DB_PATH:-/data/db/itsm.db}")"

if [[ -n "${HF_TOKEN:-}" ]]; then
  export HUGGINGFACE_HUB_TOKEN="${HF_TOKEN}"
fi

echo "[start] uvicorn on ${HOST:-0.0.0.0}:${PORT:-8000}"
# --proxy-headers: trust X-Forwarded-For from Traefik so rate limits see real client IPs.
exec uvicorn app.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}" \
  --proxy-headers --forwarded-allow-ips='*'
