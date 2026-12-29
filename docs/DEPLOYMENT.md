# Deployment & Operations Guide (`CareTrace AI`)

> **Local-First Prototype:** CareTrace AI is designed to run locally for education, retrieval evaluation, and demonstration with synthetic documents. Do **not** expose uploaded documents publicly or claim HIPAA compliance / clinical validation without a full security, legal, and clinical review.

## 1. Local Windows PowerShell (Recommended)

```powershell
# Start FastAPI (127.0.0.1:8000) + Vite React (127.0.0.1:5173) using npm.cmd
.\scripts\start-dev.ps1

# Stop only the processes started by start-dev.ps1
.\scripts\stop-dev.ps1
```

Optional manual startup (two terminals):

```powershell
# Terminal 1 — Backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend (uses npm.cmd to avoid PS1 ExecutionPolicy blocks)
Set-Location frontend
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

## 2. Docker Compose Setup

Files provided:
- [backend/Dockerfile](../backend/Dockerfile) — `python:3.11-slim`, Tesseract OCR, `snowballstemmer`, non-root user `caretrace` (`10001`), healthcheck on `/health`, **no baked `data/` directory**.
- [frontend/Dockerfile](../frontend/Dockerfile) — multi-stage `node:22-alpine` builder → `nginx:1.27-alpine` runtime serving SPA + proxying `/api/` → `http://backend:8000/`.
- [docker-compose.yml](../docker-compose.yml) — binds ports strictly to `127.0.0.1` (`8000` backend, `8080` frontend) with persistent named volumes (`caretrace_data`, `caretrace_reports`, `caretrace_experiments`).
- [.dockerignore](../.dockerignore) — excludes `.env`, `.venv`, `data/raw`, `data/processed`, `data/uploads`, `data/backups`, `*.db`, `node_modules`, and screenshots from build contexts.

```bash
# On a host with Docker Desktop / Docker Engine installed:
cp .env.example .env
docker compose up --build -d
docker compose ps
# Frontend: http://127.0.0.1:8080 | API Docs: http://127.0.0.1:8000/docs
```

> **Honest Status:** The `docker` CLI is **not** installed on the development laptop; Dockerfiles and `docker-compose.yml` were validated structurally and via YAML parsing only. No `docker build` or container runtime test has been executed yet.

## 3. Environment Variables (`.env.example`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | `sqlite:///./data/caretrace.db` | SQLAlchemy database connection string |
| `MAX_UPLOAD_SIZE_MB` | `25` | Hard upload size cap |
| `OCR_TEXT_CHAR_THRESHOLD` | `30` | Below this char count per PDF page, triggers OCR fallback |
| `TESSERACT_CMD` | *(empty — PATH lookup)* | Explicit Windows path to `tesseract.exe` |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed frontend origins |
| `LLM_PROVIDER` | `extractive` | Default mode (`extractive` requires zero API keys) |
| `GEMINI_API_KEY` | *(empty)* | Optional cloud key — **never commit or expose to frontend** |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Optional Gemini model ID |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Optional local Ollama endpoint |
| `OLLAMA_MODEL` | `llama3.2:3b` | Optional local Ollama model |
| `ALLOW_EXTERNAL_LLM_FOR_UPLOADED_DOCS` | `false` | Server-side gate requiring explicit user consent |

## 4. Database Backup & Safe Migrations

- Schema migrations in `backend/app/database/migrate.py` run idempotently on FastAPI startup (`CREATE TABLE IF NOT EXISTS` / `CREATE INDEX IF NOT EXISTS`, preserving existing rows and recovering orphaned `running` evaluation jobs as `interrupted`).
- Back up SQLite before major schema changes (`backup_sqlite_db()` stores timestamped copies under `data/backups/`, excluded from Git).

## 5. CI/CD Workflows (`.github/workflows/`)

- `ci.yml` — lightweight PR/push CI (Python 3.11, `compileall`, lightweight pytest excluding OCR binary & heavy ML models).
- `full-evaluation.yml` — manual `workflow_dispatch` workflow for CPU ML evaluation and report artifact upload.
- **Honest Status:** Validated locally with PyYAML only; not yet executed on GitHub Actions (repository not pushed).

## 6. Pre-Production Security Checklist (Before Any Public Hosting)

- [ ] Replace query-parameter scope checks (`owner_scope`, `collection_id`, `patient_scope`) with real server-side authentication (OIDC/JWT) and RBAC.
- [ ] Put TLS termination (HTTPS) in front of Nginx and tighten `CORS_ORIGINS`.
- [ ] Migrate SQLite to PostgreSQL if supporting multi-user concurrent writes.
- [ ] Enforce rate limiting, malware scanning for uploaded files, audit logging, and encrypted storage at rest.
- [ ] Complete formal clinical validation and regulatory assessment before any non-synthetic medical use.
