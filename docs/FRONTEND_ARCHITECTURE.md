# Frontend Architecture (`CareTrace AI`)

Built with **React 18**, **TypeScript (`strict: true`)**, **Vite 6**, **Tailwind CSS 3**, **React Router 6**, **TanStack Query 5**, **Recharts 2**, **Radix UI**, **React Hook Form + Zod**, **Sonner**, and **Lucide React**.

## Directory Structure

```text
frontend/
  index.html
  package.json
  tsconfig.json
  vite.config.ts
  tailwind.config.ts
  public/favicon.svg
  src/
    main.tsx
    App.tsx                 # Providers + lazy-loaded routes
    index.css               # CSS custom properties & design tokens
    test-setup.ts           # Vitest + jsdom mocks
    types/api.ts            # Strict types derived from docs/openapi.json
    services/api.ts         # Typed fetch/XHR/SSE client (47 backend paths)
    hooks/usePreferences.tsx# localStorage UI prefs + active collection scope
    utils/
      cn.ts                 # clsx + tailwind-merge
      format.ts             # Honest null formatting, polarity, safe highlighting
    components/
      BrandLogo.tsx         # Original CareTrace geometric SVG mark + wordmark
      CommandPalette.tsx    # Ctrl+K / Cmd+K navigation & quick actions
      ErrorBoundary.tsx     # Route-level crash isolation
      ui.tsx                # Button, StatusBadge, PageHeader, ConfirmDialog, etc.
    layouts/AppShell.tsx    # Navy collapsible sidebar, mobile drawer, header
    pages/
      OverviewPage.tsx
      DocumentsPage.tsx
      RetrievalPlaygroundPage.tsx
      AskCareTracePage.tsx
      EvaluationLabPage.tsx
      ExperimentsPage.tsx
      FailureAnalysisPage.tsx
      RegressionReportsPage.tsx
      SettingsPage.tsx
    __tests__/
      format.test.ts
      components.test.tsx
```

## Key Architectural Decisions

- **API Proxy & Env Override:** Vite proxies `/api/*` → `http://127.0.0.1:8000/*` by default, preventing local CORS issues; `VITE_API_BASE_URL` overrides the origin when configured.
- **No Unsanitized HTML:** Inline citation chips, highlighted search snippets, and document passages render exclusively via pure React nodes (zero `dangerouslySetInnerHTML`).
- **Scope-Aware Cache Invalidation:** Switching the active collection in the top header removes cached `scoped-search` and `scoped-rag` TanStack Query entries to prevent stale cross-collection display.
- **Honest Streaming:** `api.ragQueryStream()` consumes real FastAPI SSE (`meta` with `verified: false` → `evidence` → `verification` → `final`), avoiding simulated typing animations.
- **Route-Level Code Splitting:** Every page is loaded via `React.lazy` + `Suspense`, splitting Recharts into a dedicated `charts` chunk.
- **Secrets Isolation:** Only UI preferences (sidebar state, density, defaults) are persisted in `localStorage`; API keys never touch the browser.
