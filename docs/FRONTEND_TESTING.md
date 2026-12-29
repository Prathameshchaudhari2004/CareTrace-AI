# Frontend Testing & Browser QA Summary (`Phase 8`)

## Automated Checks Executed (All Passing)

- **Backend Pytest Suite:** `.\.venv\Scripts\python.exe -m pytest backend\tests -v` — **`39 passed, 0 failed, 1 warning`** (`66.77s`), including `test_document_file_preview_scope_and_traversal_safety`.
- **TypeScript Strict Mode:** `npm.cmd run typecheck` (`tsc --noEmit`) — **`0` errors**.
- **Vitest + React Testing Library:** `npm.cmd test` (`vitest run`, excluding `e2e/**`) — **`2` files passed, `12` passed, `0` failed** (`7.33s`).
- **Production Build:** `npm.cmd run build` (`tsc -b && vite build`) — **succeeded** (`11.80s`, `2161` modules, route-level lazy chunks + `charts` bundle `395.69 kB` / `108.85 kB` gzip).
- **Playwright E2E Suite (Isolated Chromium v1260, Real FastAPI Backend):** `npx.cmd playwright test` — **`8 passed, 0 failed`** (`1.4m`):
  - Journey 1: Upload disposable TXT → index → inspect extracted text / chunks / `/file` preview → delete (`9.7s`)
  - Journey 2: Real NFCorpus `methylmalonic acid` search → ranking breakdown → BM25 vs Hybrid side-by-side (`1.0m` incl. cold BM25/FAISS load)
  - Journey 3: Ask CareTrace factual + follow-up + inline citation inspector + delete disposable session (`1.5s`)
  - Journey 4: Failure Analysis inspection without mutating historical reviews (`1.4s`)
  - Journey 5: Compatible experiment comparison + paired bootstrap CI + blocked regression report + real `json`/`csv`/`markdown` export checks (`1.7s`)
  - Journey 6: Simulated network failure (`route.abort()`) → honest `ErrorBanner` → unroute + `Retry` recovery (`5.3s`)
  - Journey 7: Top-header collection scope switch (`1.1s`)
  - Command palette `Ctrl+K` / `Escape` + mobile navigation drawer at `390×844` (`2.1s`)

## Visual Audit, Console & Responsive Telemetry (Final Capture)

- **Console errors:** `0`
- **Failed network requests (`>= 400`):** `0`
- **Responsive horizontal overflow (`scrollWidth > innerWidth + 1`):** `false` on **all 7 viewports** (`1920×1080`, `1440×900`, `1366×768`, `1024×768`, `768×1024`, `390×844`, `360×800`).
- **Navigation timing (`1366×768`, Overview):** `domContentLoadedMs = 86 ms`, `loadEventMs = 87 ms`, `resourceCount = 43`, `jsHeapMb = 61 MB` (warm local backend; initial `networkidle` settle `4,602 ms`).
- **Screenshots:** Initial capture saved under `docs/screenshots/before/`; refined final 15 screenshots saved under `docs/screenshots/01-overview.png` … `15-mobile-ask-caretrace.png`.

## Honest Caveats

- Automated accessibility checks do **not** guarantee full WCAG compliance; manual screen-reader testing remains recommended before any clinical/public deployment.
- Headless Chromium shell does not render inline PDFium inside `<object type="application/pdf">`; the UI provides a graceful fallback box, direct `"Open PDF in new tab"` link, and extracted page text summary.
- `docker` CLI is not installed on this Windows host; Dockerfiles and `docker-compose.yml` were validated structurally/YAML-parsed only (no image build executed).
