import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertOctagon,
  BarChart3,
  ChevronLeft,
  ChevronRight,
  FileText,
  FlaskConical,
  LayoutDashboard,
  Menu,
  MessageSquareText,
  Search,
  Settings,
  ShieldAlert,
  X,
} from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { NavLink, useLocation } from "react-router-dom";
import { BrandWordmark } from "@/components/BrandLogo";
import { CommandPalette } from "@/components/CommandPalette";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { usePreferences } from "@/hooks/usePreferences";
import { api } from "@/services/api";
import { cn } from "@/utils/cn";

interface NavItem {
  to: string;
  label: string;
  icon: ReactNode;
  badgeKey?: "open_failures";
}

const NAV_GROUPS: Array<{ title: string; items: NavItem[] }> = [
  {
    title: "Workspace",
    items: [
      { to: "/overview", label: "Overview", icon: <LayoutDashboard className="h-[17px] w-[17px]" /> },
      { to: "/documents", label: "Documents", icon: <FileText className="h-[17px] w-[17px]" /> },
      { to: "/playground", label: "Retrieval Playground", icon: <Search className="h-[17px] w-[17px]" /> },
      { to: "/ask", label: "Ask CareTrace", icon: <MessageSquareText className="h-[17px] w-[17px]" /> },
    ],
  },
  {
    title: "Evaluation",
    items: [
      { to: "/evaluations", label: "Evaluation Lab", icon: <FlaskConical className="h-[17px] w-[17px]" /> },
      { to: "/experiments", label: "Experiments", icon: <BarChart3 className="h-[17px] w-[17px]" /> },
      { to: "/failures", label: "Failure Analysis", icon: <AlertOctagon className="h-[17px] w-[17px]" />, badgeKey: "open_failures" },
      { to: "/regressions", label: "Regression Reports", icon: <ShieldAlert className="h-[17px] w-[17px]" /> },
    ],
  },
  {
    title: "System",
    items: [
      { to: "/settings", label: "Settings", icon: <Settings className="h-[17px] w-[17px]" /> },
    ],
  },
];

const ROUTE_LABELS: Record<string, string> = {
  "/overview": "Overview",
  "/documents": "Documents",
  "/playground": "Retrieval Playground",
  "/ask": "Ask CareTrace",
  "/evaluations": "Evaluation Lab",
  "/experiments": "Experiments",
  "/failures": "Failure Analysis",
  "/regressions": "Regression Reports",
  "/settings": "Settings",
};

const COLLECTION_OPTIONS = [
  { value: "synthetic_demo_v2", label: "synthetic_demo_v2 (Clean)" },
  { value: "synthetic_demo", label: "synthetic_demo (Legacy v1)" },
  { value: "policy_demo", label: "policy_demo" },
  { value: "conflict_demo", label: "conflict_demo" },
  { value: "nfcorpus", label: "nfcorpus (Benchmark)" },
  { value: "uploaded", label: "uploaded" },
];

export function AppShell({ children }: { children: ReactNode }) {
  const { prefs, updatePrefs, activeCollection, setActiveCollection } = usePreferences();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const location = useLocation();
  const queryClient = useQueryClient();

  const collapsed = prefs.sidebarCollapsed;

  // Genuine backend connection check
  const healthQuery = useQuery({
    queryKey: ["system-health"],
    queryFn: api.health,
    refetchInterval: 25_000,
    retry: 1,
  });

  // Real open failure count badge (never fabricated!)
  const summaryQuery = useQuery({
    queryKey: ["dashboard-summary"],
    queryFn: api.dashboardSummary,
    staleTime: 20_000,
    retry: 1,
  });

  const openFailures = summaryQuery.data?.open_failures;
  const connected = healthQuery.isSuccess && healthQuery.data?.status === "ok";
  const checking = healthQuery.isLoading;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    setMobileOpen(false);
  }, [location.pathname]);

  const currentLabel = ROUTE_LABELS[location.pathname] || "Overview";

  const handleCollectionChange = (nextCol: string) => {
    setActiveCollection(nextCol);
    // Clear cached collection-scoped search/RAG results on scope change
    queryClient.removeQueries({ queryKey: ["scoped-search"] });
    queryClient.removeQueries({ queryKey: ["scoped-rag"] });
  };

  const renderSidebarBody = (isMobileDrawer: boolean) => {
    const isNarrow = !isMobileDrawer && collapsed;
    return (
      <div className="flex h-full flex-col bg-sidebar text-slate-200">
        {/* Brand bar */}
        <div
          className={cn(
            "flex h-[54px] shrink-0 items-center border-b border-sidebar-border",
            isNarrow ? "justify-center px-2" : "justify-between px-4"
          )}
        >
          <BrandWordmark collapsed={isNarrow} />
          {isMobileDrawer ? (
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              aria-label="Close navigation menu"
              className="rounded-sm p-1 text-slate-300 hover:bg-sidebar-active hover:text-white"
            >
              <X className="h-4 w-4" />
            </button>
          ) : (
            !isNarrow && (
              <button
                type="button"
                onClick={() => updatePrefs({ sidebarCollapsed: true })}
                aria-label="Collapse sidebar"
                title="Collapse sidebar"
                className="rounded-sm p-1 text-slate-400 hover:bg-sidebar-active hover:text-white transition-colors"
              >
                <ChevronLeft className="h-4 w-4" />
              </button>
            )
          )}
        </div>

        {/* Navigation groups */}
        <nav aria-label="Main navigation" className="flex-1 overflow-y-auto px-2.5 py-4 space-y-5 ct-scroll">
          {NAV_GROUPS.map((group) => (
            <div key={group.title}>
              {!isNarrow && (
                <div className="px-2.5 mb-1.5 text-[10.5px] font-semibold uppercase tracking-[0.08em] text-slate-400">
                  {group.title}
                </div>
              )}
              <ul className="space-y-0.5">
                {group.items.map((item) => {
                  const showBadge =
                    item.badgeKey === "open_failures" && typeof openFailures === "number" && openFailures > 0;
                  return (
                    <li key={item.to}>
                      <NavLink
                        to={item.to}
                        title={isNarrow ? item.label : undefined}
                        className={({ isActive }) =>
                          cn(
                            "group relative flex items-center rounded-sm text-[13.5px] font-medium transition-colors duration-150",
                            isNarrow ? "justify-center px-2 py-2.5" : "gap-2.5 px-2.5 py-2",
                            isActive
                              ? "bg-sidebar-active text-white"
                              : "text-slate-300 hover:bg-white/[0.06] hover:text-white"
                          )
                        }
                      >
                        {({ isActive }) => (
                          <>
                            {isActive && (
                              <span
                                aria-hidden="true"
                                className="absolute left-0 top-1.5 bottom-1.5 w-[2.5px] rounded-r bg-teal-400"
                              />
                            )}
                            <span className={cn("shrink-0", isActive ? "text-teal-300" : "text-slate-400 group-hover:text-slate-200")}>
                              {item.icon}
                            </span>
                            {!isNarrow && <span className="truncate flex-1">{item.label}</span>}
                            {!isNarrow && showBadge && (
                              <span className="ml-auto rounded bg-white/10 px-1.5 py-0.5 font-mono text-[10.5px] tabular-nums text-slate-200">
                                {openFailures}
                              </span>
                            )}
                          </>
                        )}
                      </NavLink>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </nav>

        {/* Bottom system connection status */}
        <div className={cn("border-t border-sidebar-border p-3", isNarrow && "px-2")}>
          {isNarrow ? (
            <div className="flex flex-col items-center gap-2">
              <span
                title={connected ? "Backend connected" : "Backend offline"}
                className={cn(
                  "h-2.5 w-2.5 rounded-full",
                  checking ? "bg-amber-400" : connected ? "bg-emerald-400" : "bg-red-400"
                )}
              />
              <button
                type="button"
                onClick={() => updatePrefs({ sidebarCollapsed: false })}
                aria-label="Expand sidebar"
                className="rounded-sm p-1 text-slate-400 hover:bg-sidebar-active hover:text-white"
              >
                <ChevronRight className="h-4 w-4" />
              </button>
            </div>
          ) : (
            <div className="flex items-center justify-between gap-2 text-[12px]">
              <div className="flex items-center gap-2 min-w-0">
                <span
                  className={cn(
                    "h-2 w-2 rounded-full shrink-0",
                    checking ? "bg-amber-400" : connected ? "bg-emerald-400" : "bg-red-400"
                  )}
                />
                <span className="truncate text-slate-300">
                  {checking ? "Checking API..." : connected ? "API Connected" : "API Offline"}
                </span>
              </div>
              <span className="font-mono text-[11px] text-slate-400 shrink-0">v0.7.0</span>
            </div>
          )}
        </div>
      </div>
    );
  };

  return (
    <div className="min-h-screen flex bg-canvas">
      {/* Desktop persistent sidebar */}
      <aside
        className={cn(
          "hidden lg:flex flex-col shrink-0 sticky top-0 h-screen transition-[width] duration-150 z-30",
          collapsed ? "w-[68px]" : "w-[240px]"
        )}
      >
        {renderSidebarBody(false)}
      </aside>

      {/* Mobile navigation drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-950/50"
            onClick={() => setMobileOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative w-[260px] max-w-[82vw] h-full shadow-popover z-10">
            {renderSidebarBody(true)}
          </aside>
        </div>
      )}

      {/* Main column */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top bar */}
        <header className="sticky top-0 z-20 flex h-[54px] items-center justify-between gap-3 border-b border-line bg-surface px-4 lg:px-7">
          <div className="flex items-center gap-2.5 min-w-0">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation menu"
              className="lg:hidden rounded-sm p-1.5 text-ink-secondary hover:bg-surface-subtle hover:text-ink"
            >
              <Menu className="h-5 w-5" />
            </button>
            <nav aria-label="Breadcrumb" className="flex items-center gap-1.5 text-[13px] min-w-0">
              <span className="text-ink-muted hidden sm:inline">CareTrace</span>
              <span className="text-ink-muted hidden sm:inline">/</span>
              <span className="font-medium text-ink truncate">{currentLabel}</span>
            </nav>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            {/* Active collection selector */}
            <label className="hidden md:flex items-center gap-1.5 text-[12px] text-ink-muted">
              <span className="sr-only">Active collection</span>
              <select
                value={activeCollection}
                onChange={(e) => handleCollectionChange(e.target.value)}
                aria-label="Active collection scope"
                className="h-8 rounded-sm border border-line bg-surface px-2.5 font-mono text-[11.5px] text-ink hover:border-line-strong focus:border-accent"
              >
                {COLLECTION_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </label>

            {/* Command palette button */}
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              className="inline-flex h-8 items-center gap-2 rounded-sm border border-line bg-canvas px-2.5 text-[12.5px] text-ink-secondary hover:border-line-strong hover:text-ink transition-colors"
              aria-label="Open command palette"
            >
              <Search className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Jump to...</span>
              <kbd className="hidden sm:inline rounded border border-line bg-surface px-1 py-0.5 font-mono text-[10px] text-ink-muted">
                Ctrl+K
              </kbd>
            </button>

            {/* Connection badge (compact on header) */}
            <span
              className={cn(
                "hidden sm:inline-flex items-center gap-1.5 rounded-sm border px-2 py-1 text-[11.5px] font-medium",
                checking
                  ? "border-line bg-surface-subtle text-ink-muted"
                  : connected
                  ? "border-green-200 bg-ok-subtle text-ok"
                  : "border-red-200 bg-err-subtle text-err"
              )}
            >
              <span
                className={cn(
                  "h-1.5 w-1.5 rounded-full",
                  checking ? "bg-slate-400" : connected ? "bg-ok" : "bg-err"
                )}
              />
              {checking ? "Connecting" : connected ? "Backend Live" : "Offline"}
            </span>
          </div>
        </header>

        {/* Page body */}
        <main className="flex-1 w-full max-w-[1600px] mx-auto px-4 py-5 sm:px-6 lg:px-8 lg:py-6 min-w-0">
          <ErrorBoundary>{children}</ErrorBoundary>
        </main>
      </div>

      <CommandPalette open={paletteOpen} onOpenChange={setPaletteOpen} />
    </div>
  );
}
