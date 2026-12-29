import * as Dialog from "@radix-ui/react-dialog";
import {
  AlertOctagon,
  BarChart3,
  FileText,
  FlaskConical,
  GitCompare,
  LayoutDashboard,
  MessageSquareText,
  Search,
  Settings,
  ShieldAlert,
} from "lucide-react";
import { useEffect, useMemo, useState, type ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import { cn } from "@/utils/cn";

interface CommandItem {
  id: string;
  label: string;
  group: "Navigate" | "Actions";
  keywords: string;
  icon: ReactNode;
  run: () => void;
}

export function CommandPalette({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const navigate = useNavigate();
  const [query, setQuery] = useState("");
  const [activeIdx, setActiveIdx] = useState(0);

  const items = useMemo<CommandItem[]>(
    () => [
      { id: "ov", label: "Overview Dashboard", group: "Navigate", keywords: "home dashboard summary metrics", icon: <LayoutDashboard className="h-4 w-4" />, run: () => navigate("/overview") },
      { id: "docs", label: "Documents Library", group: "Navigate", keywords: "files upload ocr chunks pdf", icon: <FileText className="h-4 w-4" />, run: () => navigate("/documents") },
      { id: "pg", label: "Retrieval Playground", group: "Navigate", keywords: "search bm25 dense hybrid rrf rerank compare", icon: <Search className="h-4 w-4" />, run: () => navigate("/playground") },
      { id: "ask", label: "Ask CareTrace", group: "Navigate", keywords: "rag question citations evidence chat", icon: <MessageSquareText className="h-4 w-4" />, run: () => navigate("/ask") },
      { id: "eval", label: "Evaluation Lab", group: "Navigate", keywords: "run benchmark rag eval job metrics", icon: <FlaskConical className="h-4 w-4" />, run: () => navigate("/evaluations") },
      { id: "exp", label: "Experiment History", group: "Navigate", keywords: "runs history compare baseline candidate", icon: <BarChart3 className="h-4 w-4" />, run: () => navigate("/experiments") },
      { id: "fail", label: "Failure Analysis", group: "Navigate", keywords: "review bugs triage root cause", icon: <AlertOctagon className="h-4 w-4" />, run: () => navigate("/failures") },
      { id: "reg", label: "Regression Reports", group: "Navigate", keywords: "release gate blocked pass warning", icon: <ShieldAlert className="h-4 w-4" />, run: () => navigate("/regressions") },
      { id: "set", label: "Settings", group: "Navigate", keywords: "preferences config provider health", icon: <Settings className="h-4 w-4" />, run: () => navigate("/settings") },
      { id: "act-up", label: "Upload Document", group: "Actions", keywords: "add pdf csv txt png", icon: <FileText className="h-4 w-4" />, run: () => navigate("/documents?upload=1") },
      { id: "act-cmp", label: "Compare Retrieval Strategies", group: "Actions", keywords: "bm25 vs hybrid", icon: <GitCompare className="h-4 w-4" />, run: () => navigate("/playground?mode=compare") },
      { id: "act-eval", label: "Run New Evaluation", group: "Actions", keywords: "start evaluation job", icon: <FlaskConical className="h-4 w-4" />, run: () => navigate("/evaluations?new=1") },
    ],
    [navigate]
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (i) => i.label.toLowerCase().includes(q) || i.keywords.includes(q) || i.group.toLowerCase().includes(q)
    );
  }, [items, query]);

  useEffect(() => {
    setActiveIdx(0);
  }, [query, open]);

  useEffect(() => {
    if (!open) setQuery("");
  }, [open]);

  const execute = (item: CommandItem) => {
    item.run();
    onOpenChange(false);
  };

  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-slate-950/40 backdrop-blur-[1px]" />
        <Dialog.Content
          aria-label="Command palette"
          className="fixed left-1/2 top-[16vh] z-50 w-[min(560px,calc(100vw-24px))] -translate-x-1/2 overflow-hidden rounded-md border border-line bg-surface shadow-popover"
        >
          <Dialog.Title className="sr-only">Command palette</Dialog.Title>
          <div className="flex items-center gap-2.5 border-b border-line px-3.5 py-2.5">
            <Search className="h-4 w-4 text-ink-muted shrink-0" />
            <input
              autoFocus
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "ArrowDown") {
                  e.preventDefault();
                  setActiveIdx((i) => (filtered.length ? (i + 1) % filtered.length : 0));
                } else if (e.key === "ArrowUp") {
                  e.preventDefault();
                  setActiveIdx((i) => (filtered.length ? (i - 1 + filtered.length) % filtered.length : 0));
                } else if (e.key === "Enter" && filtered[activeIdx]) {
                  e.preventDefault();
                  execute(filtered[activeIdx]);
                }
              }}
              placeholder="Jump to a page or run an action..."
              className="w-full bg-transparent text-[14px] text-ink placeholder:text-ink-muted focus:outline-none"
            />
            <kbd className="rounded border border-line bg-surface-subtle px-1.5 py-0.5 font-mono text-[10px] text-ink-muted">
              ESC
            </kbd>
          </div>
          <div className="max-h-[340px] overflow-y-auto p-1.5 ct-scroll">
            {filtered.length === 0 ? (
              <p className="px-3 py-6 text-center text-[13px] text-ink-muted">No matching commands.</p>
            ) : (
              (["Navigate", "Actions"] as const).map((grp) => {
                const grpItems = filtered.filter((i) => i.group === grp);
                if (!grpItems.length) return null;
                return (
                  <div key={grp} className="mb-1">
                    <div className="px-2.5 py-1.5 text-[10.5px] font-semibold uppercase tracking-wider text-ink-muted">
                      {grp}
                    </div>
                    {grpItems.map((item) => {
                      const flatIdx = filtered.indexOf(item);
                      const isActive = flatIdx === activeIdx;
                      return (
                        <button
                          key={item.id}
                          type="button"
                          onMouseEnter={() => setActiveIdx(flatIdx)}
                          onClick={() => execute(item)}
                          className={cn(
                            "flex w-full items-center gap-2.5 rounded-sm px-2.5 py-2 text-left text-[13.5px] transition-colors",
                            isActive ? "bg-accent-subtle text-accent" : "text-ink hover:bg-surface-subtle"
                          )}
                        >
                          <span className={cn(isActive ? "text-accent" : "text-ink-muted")}>{item.icon}</span>
                          <span className="font-medium">{item.label}</span>
                        </button>
                      );
                    })}
                  </div>
                );
              })
            )}
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
