# UI Design System (`CareTrace AI`)

Designed as a calm, precise internal workspace inspired by the clarity principles of Linear, Stripe Dashboard, LangSmith, Grafana, and GitHub without copying any product layout.

## Color Tokens (`frontend/src/index.css`)

| Token | Hex | Role |
| --- | --- | --- |
| `--ct-bg` | `#F8F9FB` | Main application canvas |
| `--ct-surface` | `#FFFFFF` | Tables, panels, forms |
| `--ct-sidebar` | `#10232E` | Deep navy navigation rail |
| `--ct-sidebar-active` | `#1B3944` | Active navigation item |
| `--ct-text` | `#172B3A` | Primary body text |
| `--ct-text-secondary` | `#526477` | Secondary text / labels |
| `--ct-accent` | `#0F766E` | Primary teal actions & highlights |
| `--ct-accent-subtle` | `#EAF6F3` | Subtle accent surfaces |
| `--ct-border` | `#E2E8F0` | Hairline separators |
| `--ct-success` | `#15803D` | Verified / passing states |
| `--ct-warning` | `#B45309` | Warnings / soft regressions |
| `--ct-error` | `#B91C1C` | Blocked releases / failures / errors |

## Typography

- **UI Sans:** `Inter` (`14px` base, `24px` semibold page titles, `15–16px` section headings, `12–13px` table/metadata).
- **Technical Mono:** `JetBrains Mono` for experiment IDs, chunk IDs, query IDs, model names, hashes, and timings.
- **Tabular Numbers:** `tabular-nums` applied to all KPI values, chart tooltips, and numeric table columns.

## Layout & Brand

- **Logo:** Minimal geometric document silhouette with two connected evidence nodes (`#2DD4BF` / `#99F6E4`) symbolizing traceable retrieval provenance (`BrandLogo.tsx` + `public/favicon.svg`).
- **Radius & Elevation:** Consistent `6px–10px` radius, hairline borders, minimal shadows reserved for popovers/modals.
- **Accessibility:** Keyboard-focus rings (`2px solid var(--ct-accent)`), ARIA sort headers on sortable columns, `role="region"` scrollable tables, `Cancel` autofocus on destructive confirmations, and `prefers-reduced-motion` support.
