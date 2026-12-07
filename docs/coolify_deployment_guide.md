# Coolify VPS Deployment Guide (Docker Compose)

Deploys this project on Coolify with `docker-compose.yaml`, which carries:

- a named volume `itsm_data` mounted at `/data` (models, HF cache, SQLite DB) so nothing is re-downloaded on redeploy
- container limits sized for a 2 vCPU / 4 GB VPS: `mem_limit: 2560m`, `cpus: 1.5`
- a healthcheck on `/api/health`

## 1) Why the old Dockerfile deploy hung

- The old entrypoint downloaded every model (~3 GB) **before** starting uvicorn, so the port stayed closed for minutes and Coolify kept the deployment "in progress".
- Dockerfile mode had no volume unless one was added by hand, so `/data` was thrown away on each deploy and the models downloaded again.

Now the server starts in seconds and each model downloads into `/data/models` on its **first request**, once.

## 2) Switch the Coolify resource to Docker Compose

1. If a deployment is stuck: open the resource → **Deployments** → cancel the running one. If it won't cancel, restart the Coolify proxy/queue from **Servers → your server**, or run `docker ps` on the VPS and stop the stuck `coolify-helper` container.
2. Resource → **Configuration → General → Build Pack**: choose **Docker Compose**, compose file `docker-compose.yaml` (repo root).
   If Coolify doesn't let you change the build pack, create a new resource from the same repo with **Docker Compose** and delete the old one.
3. Domain: set it on the `app` service, port `8000` (the compose file declares `SERVICE_FQDN_APP_8000`).

## 3) Environment variables

Set these in Coolify → **Environment Variables**. Everything else has a sensible default in the compose file.

| Variable | Value |
|---|---|
| `PUBLIC_BASE_URL` | `https://your-domain` (used in password-reset links) |
| `ADMIN_EMAIL` | `albaz2000eg@gmail.com` (default) |
| `SMTP_HOST` | `smtp.zoho.com` (default) — copy from your other project if it uses `smtp.zoho.eu` etc. |
| `SMTP_PORT` | `465` (SSL, default) or `587` (STARTTLS) |
| `SMTP_USER` | Zoho mailbox login |
| `SMTP_PASSWORD` | Zoho app password |
| `SMTP_FROM` | sender address (defaults to `SMTP_USER`) |
| `SMTP_FROM_NAME` | `Mo-Baz` (default) |
| `TURNSTILE_SITE_KEY` / `TURNSTILE_SECRET` | optional; enables Cloudflare Turnstile on register + forgot-password |
| `HF_TOKEN` | only if model repos become private |

Tuning (optional):

| Variable | Default | Meaning |
|---|---|---|
| `MAX_LOADED_MODELS` | `1` | models kept in RAM at once (LRU evicts the rest) |
| `IDLE_UNLOAD_MINUTES` | `15` | unload a model after this long with no requests |
| `RL_ANON_PER_MIN` / `RL_ANON_PER_DAY` | `3` / `20` | anonymous per-IP limits |
| `RL_ANON_GLOBAL_PER_DAY` | `500` | all anonymous traffic combined |
| `RL_USER_PER_MIN` / `RL_USER_PER_DAY` | `20` / `1000` | API token / signed-in user limits |
| `HF_MODEL_REPOS` | 4 L3 repos | comma-separated model repos |
| `DEFAULT_MODEL_ID` | `marbert-arabic-itsm-l3-categories` | |

## 4) First deploy

1. Deploy. Build logs should stream; the container turns healthy within ~40 s.
2. Open `/forgot`, enter `albaz2000eg@gmail.com`, and use the emailed link to set your admin password.
   The admin account is created automatically with a random password on first start.
3. Open `/`, send a ticket. The first request answers "warming up" while the model downloads (a few minutes, once) and loads; the page retries by itself.
4. Check `/admin#monitoring`: memory should show the 2560 MB cap.

## 5) Resource notes for 2 vCPU / 4 GB

- One MARBERT-size model needs roughly 1–1.3 GB RSS on CPU; ByT5 more. Keep `MAX_LOADED_MODELS=1`.
- Inference runs one request at a time (`TORCH_NUM_THREADS=1`), others queue up to 20 s, then get `503`.
- The research benchmark (`/admin#research`) loads two models in a separate process. Unload models first, or run it locally.

## 6) Backups

- `/admin#export` → CSV zip or full SQL dump (admin only; the dump contains password hashes).
- Or on the VPS: `docker run --rm -v <project>_itsm_data:/data -v $PWD:/out alpine cp /data/db/itsm.db /out/`

## 7) Updating models

Delete the model folder from the volume (or the `.download_complete` marker inside it) and the next request re-downloads it:

```bash
docker exec <container> rm /data/models/<model-name>/.download_complete
```
