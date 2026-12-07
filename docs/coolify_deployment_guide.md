# Coolify Deployment Guide

Production runs on Coolify with the **Dockerfile** build pack. The `Dockerfile` already sets every
path and model default, and includes a healthcheck on `/api/health`.

`docker-compose.yaml` describes the same setup for local runs or a fresh server; Coolify does not use it
(see section 7).

## 1) Current production setup

| Setting | Value |
|---|---|
| Coolify resource | `bazokhan/arabic-itsm-server:main`, build pack **Dockerfile**, branch `master` |
| Domain | `https://marbert.mo-baz.com`, internal port `8000` |
| Server | `contabo_vps` (6 vCPU / 12 GB, shared with other apps) |
| Persistent storage | host folder `/itsm-data` mounted at `/data` |
| Resource limits | 3 CPUs, 4 GB memory, 4 GB memory+swap |

`/data` holds everything that must survive a redeploy:

- `/data/models` — model snapshots (~1 GB each), downloaded once on first use
- `/data/hf_cache` — Hugging Face cache
- `/data/db/itsm.db` — SQLite: users, API tokens, classifications, feedback, monitoring

**Never remove the `/itsm-data` mount.** Without it every deploy re-downloads the models and wipes all accounts.

## 2) How startup works

The container starts uvicorn immediately, so the healthcheck passes within ~40 s. Models are not downloaded
at startup: each one is fetched into `/data/models` the first time a request needs it, then loaded into memory.
While that happens, `POST /api/classify` answers `503` with `Retry-After: 5` and the web page retries by itself.

Loaded models unload after `IDLE_UNLOAD_MINUTES` without requests. At most `MAX_LOADED_MODELS` stay in
memory; loading another evicts the least recently used.

## 3) Environment variables

Set in Coolify → resource → **Environment Variables**. Mark secrets as runtime-only (not build-time), so they
are not baked into the image.

Required for accounts and email:

| Variable | Production value |
|---|---|
| `PUBLIC_BASE_URL` | `https://marbert.mo-baz.com` (used in password-reset links) |
| `SMTP_HOST` | `smtppro.zoho.com` |
| `SMTP_PORT` | `465` (SSL) — use `587` for STARTTLS |
| `SMTP_USER` | `baz@trugraph.io` |
| `SMTP_PASSWORD` | Zoho app password (same as the Job Hunt app's `SMTP_PASS`) |
| `SMTP_FROM` | `baz@trugraph.io` |
| `SMTP_FROM_NAME` | `Mo-Baz` |

Optional:

| Variable | Default | Meaning |
|---|---|---|
| `ADMIN_EMAIL` | `albaz2000eg@gmail.com` | admin account, created on first start |
| `ADMIN_PASSWORD` | unset | if set, the admin password is forced to this on every start (UI changes revert) |
| `TURNSTILE_SITE_KEY` / `TURNSTILE_SECRET` | unset | Cloudflare Turnstile on register + forgot-password |
| `MAX_LOADED_MODELS` | `1` | models kept in RAM; `2` fits in the 4 GB limit |
| `IDLE_UNLOAD_MINUTES` | `15` | unload a model after this long without requests |
| `TORCH_NUM_THREADS` | `1` | CPU threads per inference |
| `RL_ANON_PER_MIN` / `RL_ANON_PER_DAY` | `3` / `20` | anonymous per-IP limits |
| `RL_ANON_GLOBAL_PER_DAY` | `500` | all anonymous traffic combined |
| `RL_USER_PER_MIN` / `RL_USER_PER_DAY` | `20` / `1000` | API token / signed-in user limits |
| `HF_MODEL_REPOS` | 4 L3 repos (see Dockerfile) | comma-separated model repos |
| `DEFAULT_MODEL_ID` | `marbert-arabic-itsm-l3-categories` | |
| `HF_TOKEN` | unset | only if model repos become private |

Check what the live app sees: `GET /api/config` shows `email_enabled` and the active rate limits.

## 4) Setting up from scratch

1. Coolify → **+ New Resource → Application**, repo `bazokhan/arabic-itsm-server`, branch `master`,
   build pack **Dockerfile**, port `8000`, your domain.
2. **Persistent Storage** → add a directory mount: source `/itsm-data` on the host, destination `/data`.
3. **Resource Limits** → CPUs `3`, memory `4g`, memory+swap `4g` (lower them on a small VPS:
   roughly 1.3 GB per loaded MARBERT-size model, more for ByT5).
4. Environment variables from section 3.
5. Deploy. Build logs stream, and the container turns healthy in ~40 s.
6. Set the admin password: open `/forgot` and enter `ADMIN_EMAIL`, or set `ADMIN_PASSWORD` and redeploy.
7. Send a ticket from `/`. The first request per model waits while it downloads once and loads.

## 5) Troubleshooting

- **Deployment stuck "in progress"**: Coolify runs one deployment per resource at a time. Cancel it in
  **Deployments**; if it won't cancel, stop the stuck `coolify-helper` container on the server.
- **Build fails, site unchanged**: when a deploy fails Coolify keeps the old container running. Read the
  deployment log.
- **Forgot-password says email isn't configured**: `SMTP_USER` or `SMTP_PASSWORD` is missing; `/api/config`
  shows `email_enabled: false`. Send failures are logged as `[mail] failed: ...` in the app logs.
- **Container restarts / OOM**: lower `MAX_LOADED_MODELS` or raise the memory limit. `/admin#monitoring`
  shows memory use against the cap.
- **Research benchmark**: `/admin#research` loads two models in a separate process. Unload models first.

## 6) Backups and model updates

- `/admin#export` → CSV zip or full SQL dump (admin only; the dump contains password hashes).
- Or on the server: `cp /itsm-data/db/itsm.db ~/itsm-backup-$(date +%F).db`
- To refresh a model after its Hugging Face repo changes, delete its marker and the next request re-downloads it:
  `rm /itsm-data/models/<model-name>/.download_complete`

## 7) docker-compose.yaml

The compose file runs the same container with the same bind mount and limits:

```bash
docker compose up --build
```

It mounts `/itsm-data` from the host, so on the production server it would reuse the existing data. Don't
switch the Coolify resource to the Docker Compose build pack without a reason: it gains nothing over the
Dockerfile setup above, and getting the mount wrong orphans the database and model cache.
