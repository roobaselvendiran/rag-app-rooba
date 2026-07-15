# Deploying to Production

This covers taking the app from "runs on my laptop" to "runs on a real URL,
safely, for real users."

## What changed from the dev version

- **`rag/security.py`** — API key auth (`X-API-Key` header) and per-IP rate
  limiting. Auth is OFF automatically until you set `API_KEY` in your
  environment, so local dev is unaffected.
- **`rag/logging_config.py`** — structured logs to stdout, which every
  hosting platform captures automatically.
- **`main.py`** — every request now gets a short id and a timing log line;
  uploads are capped at `MAX_UPLOAD_MB` (streamed to disk, not loaded fully
  into memory first); Claude API errors return a clean 502 instead of a
  raw traceback.
- **`static/index.html`** — if the server demands an API key, the page
  prompts for it once and remembers it in the browser.
- **`Dockerfile` / `.dockerignore` / `docker-compose.yml`** — containerizes
  the whole app.

## 1. Test the container locally first

Install [Docker Desktop](https://www.docker.com/products/docker-desktop/)
if you don't have it, then from the project folder:

```bash
cp .env.example .env
# edit .env: set ANTHROPIC_API_KEY and a real API_KEY (any random string)

docker compose up --build
```

Visit `http://localhost:8000` — same app, now running inside a container
with persistent volumes for `chroma_db/` and `data/uploads/`. This is the
closest you can get to "exactly what production will run" before actually
deploying.

Stop it with `docker compose down` (add `-v` to also wipe the volumes).

## 2. Set a real API key

Generate one and put it in `.env`:
```bash
API_KEY=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
```
Anyone calling `/upload` or `/query` without this in the `X-API-Key` header
gets a 401. `/` (the UI) and `/api/status` stay open so health checks work.

## 3. Deploy — pick one

### Option A: Railway (least setup)
1. Push this project to a GitHub repo
2. railway.app → New Project → Deploy from GitHub repo
3. Railway auto-detects the `Dockerfile`
4. In the Variables tab, set `ANTHROPIC_API_KEY`, `API_KEY`, and anything
   else from `.env.example` you want to override
5. Add a **Volume** mounted at `/app/chroma_db` and another at
   `/app/data/uploads` (Railway's volume UI) — without this, every redeploy
   wipes your index
6. Deploy — Railway gives you a public URL

### Option B: Google Cloud Run
```bash
gcloud run deploy rag-app \
  --source . \
  --set-env-vars ANTHROPIC_API_KEY=sk-ant-...,API_KEY=your-generated-key \
  --allow-unauthenticated \
  --memory 2Gi
```
Note: Cloud Run's filesystem is ephemeral by default — for real persistence
here you'd mount a **Cloud Storage FUSE volume** or migrate to a managed
vector DB (see below). Fine for a demo/testing deploy as-is.

### Option C: Render
1. Push to GitHub
2. render.com → New → Web Service → connect repo (Render detects the
   Dockerfile automatically)
3. Add a **Disk** mounted at `/app/chroma_db` under the service's Disks tab
4. Set environment variables the same way as Railway

Any of these gets you a working, authenticated, rate-limited deployment.
Railway is the fastest to get right if this is your first deploy.

## 4. The part that will eventually need upgrading: the vector database

Local ChromaDB (a folder on disk) works fine for one server instance. It
becomes a problem once you:
- Scale to more than one container/instance (each gets its own disk —
  they won't share an index)
- Need guaranteed backups
- Have enough traffic that a single process becomes a bottleneck

When you hit that point, two low-friction migrations:
- **Chroma Cloud** — same `chromadb` client library, just point it at a
  hosted collection instead of a local path. Smallest code change.
- **pgvector** — a Postgres extension. Good choice if you're already using
  Postgres for anything else in this project.

You'll know you need this when you're running more than one container, or
when someone asks "what happens to the data if the server restarts."

## 5. Before you call it "production"

- [ ] `API_KEY` is set to a real random value, not left blank
- [ ] `ANTHROPIC_API_KEY` is set via your host's secrets/env panel, never
      committed to git
- [ ] `chroma_db/` and `data/uploads/` are on a persistent volume, not the
      container's ephemeral filesystem
- [ ] You've tested what happens when `ANTHROPIC_API_KEY` is invalid or
      the Claude API is briefly down (should 502 cleanly, not crash)
- [ ] You have some way to see logs after deploying (every platform above
      shows stdout logs in its dashboard — that's what `logging_config.py`
      is feeding)
- [ ] You know your Anthropic API spending limit / have budget alerts on,
      since a public URL means unpredictable usage

## 6. Optional next hardening steps

- Real user accounts instead of one shared API key (e.g. Clerk, Auth0, or
  FastAPI's own OAuth2 support)
- Per-user document isolation (right now all uploads go into one shared
  collection — fine for a personal tool, not for multiple people sharing
  a deployment)
- CI: run `python -m py_compile` and a basic smoke test on every push
  before deploying
