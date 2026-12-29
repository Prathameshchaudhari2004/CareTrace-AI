import type { Config } from "tailwindcss";

export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "var(--ct-bg)",
        surface: "var(--ct-surface)",
        "surface-subtle": "var(--ct-surface-subtle)",
        sidebar: "var(--ct-sidebar)",
        "sidebar-active": "var(--ct-sidebar-active)",
        "sidebar-border": "var(--ct-sidebar-border)",
        ink: "var(--ct-text)",
        "ink-secondary": "var(--ct-text-secondary)",
        "ink-muted": "var(--ct-text-muted)",
        accent: "var(--ct-accent)",
        "accent-hover": "var(--ct-accent-hover)",
        "accent-subtle": "var(--ct-accent-subtle)",
        line: "var(--ct-border)",
        "line-strong": "var(--ct-border-strong)",
        ok: "var(--ct-success)",
        "ok-subtle": "var(--ct-success-subtle)",
        warn: "var(--ct-warning)",
        "warn-subtle": "var(--ct-warning-subtle)",
        err: "var(--ct-error)",
        "err-subtle": "var(--ct-error-subtle)",
        info: "var(--ct-info)",
        "info-subtle": "var(--ct-info-subtle)",
      },
      fontFamily: {
        sans: ["Inter", "ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "Consolas", "monospace"],
      },
      borderRadius: {
        sm: "6px",
        md: "8px",
        lg: "10px",
      },
      boxShadow: {
        xs: "0 1px 2px rgba(16, 35, 46, 0.04)",
        popover: "0 8px 24px rgba(16, 35, 46, 0.12), 0 1px 3px rgba(16, 35, 46, 0.08)",
      },
    },
  },
  plugins: [],
} satisfies Config;
