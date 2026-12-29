import * as Dialog from "@radix-ui/react-dialog";
import * as Tooltip from "@radix-ui/react-tooltip";
import { AlertCircle, Check, Copy, HelpCircle, RefreshCw, X } from "lucide-react";
import { forwardRef, useState, type ButtonHTMLAttributes, type ReactNode } from "react";
import { cn } from "@/utils/cn";

/* --------------------------------- Button --------------------------------- */
type ButtonVariant = "primary" | "secondary" | "ghost" | "danger";
type ButtonSize = "sm" | "md" | "icon";

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
}

const variantClasses: Record<ButtonVariant, string> = {
  primary:
    "bg-accent text-white border border-accent hover:bg-accent-hover disabled:opacity-50",
  secondary:
    "bg-surface text-ink border border-line hover:bg-surface-subtle hover:border-line-strong disabled:opacity-50",
  ghost:
    "bg-transparent text-ink-secondary border border-transparent hover:bg-surface-subtle hover:text-ink disabled:opacity-50",
  danger:
    "bg-err text-white border border-err hover:bg-red-800 disabled:opacity-50",
};

const sizeClasses: Record<ButtonSize, string> = {
  sm: "h-8 px-3 text-[13px] gap-1.5 rounded-sm",
  md: "h-9 px-3.5 text-[13.5px] gap-2 rounded-sm",
  icon: "h-8 w-8 rounded-sm justify-center",
};

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant = "secondary", size = "md", type = "button", ...props }, ref) => (
    <button
      ref={ref}
      type={type}
      className={cn(
        "inline-flex items-center font-medium transition-colors duration-150 whitespace-nowrap select-none disabled:cursor-not-allowed",
        variantClasses[variant],
        sizeClasses[size],
        className
      )}
      {...props}
    />
  )
);
Button.displayName = "Button";

/* ------------------------------ Status Badge ------------------------------ */
export type BadgeTone = "neutral" | "accent" | "success" | "warning" | "error" | "info";

const toneClasses: Record<BadgeTone, string> = {
  neutral: "bg-surface-subtle text-ink-secondary border-line",
  accent: "bg-accent-subtle text-accent border-teal-200",
  success: "bg-ok-subtle text-ok border-green-200",
  warning: "bg-warn-subtle text-warn border-amber-200",
  error: "bg-err-subtle text-err border-red-200",
  info: "bg-info-subtle text-info border-blue-200",
};

export function StatusBadge({
  tone = "neutral",
  children,
  className,
}: {
  tone?: BadgeTone;
  children: ReactNode;
  className?: string;
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-[5px] border px-2 py-0.5 text-[11.5px] font-medium leading-4 whitespace-nowrap",
        toneClasses[tone],
        className
      )}
    >
      {children}
    </span>
  );
}

export function statusToneFor(value: string | null | undefined): BadgeTone {
  const v = (value || "").toLowerCase();
  if (["pass", "completed", "indexed", "ready", "resolved", "ok", "answered", "verbatim_extractive"].includes(v)) return "success";
  if (["evidence_only", "hybrid", "hybrid_rrf", "investigating", "running"].includes(v)) return "accent";
  if (["warning", "conflicting_evidence", "clarification_required", "high", "queued", "fixture_issue", "lexical_overlap_supported"].includes(v)) return "warning";
  if (["blocked", "failed", "error", "critical", "access_denied", "provider_unavailable", "ocr_unavailable", "interrupted"].includes(v)) return "error";
  if (["insufficient_evidence", "info", "accepted_limitation"].includes(v)) return "info";
  return "neutral";
}

/* ------------------------------ Page Header ------------------------------- */
export function PageHeader({
  title,
  subtitle,
  actions,
  meta,
}: {
  title: string;
  subtitle?: string;
  actions?: ReactNode;
  meta?: ReactNode;
}) {
  return (
    <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between pb-5 border-b border-line mb-6">
      <div className="min-w-0">
        <div className="flex items-center gap-2.5 flex-wrap">
          <h1 className="text-[24px] font-semibold tracking-[-0.02em] text-ink leading-tight">
            {title}
          </h1>
          {meta}
        </div>
        {subtitle && (
          <p className="mt-1 text-[13.5px] text-ink-secondary max-w-3xl">{subtitle}</p>
        )}
      </div>
      {actions && <div className="flex items-center gap-2 shrink-0 flex-wrap">{actions}</div>}
    </div>
  );
}

/* ------------------------------ Copy Button ------------------------------- */
export function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // clipboard blocked
    }
  };

  return (
    <button
      type="button"
      onClick={handleCopy}
      aria-label={label}
      className="inline-flex items-center gap-1 rounded-sm px-1.5 py-0.5 text-[11.5px] text-ink-muted hover:text-ink hover:bg-surface-subtle transition-colors"
    >
      {copied ? <Check className="h-3.5 w-3.5 text-ok" /> : <Copy className="h-3.5 w-3.5" />}
      {copied ? "Copied" : label}
    </button>
  );
}

/* ------------------------------- Tooltip ---------------------------------- */
export function InfoTooltip({ text }: { text: string }) {
  return (
    <Tooltip.Root delayDuration={200}>
      <Tooltip.Trigger asChild>
        <button
          type="button"
          aria-label={text}
          className="inline-flex items-center text-ink-muted hover:text-ink transition-colors"
        >
          <HelpCircle className="h-3.5 w-3.5" />
        </button>
      </Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content
          side="top"
          sideOffset={6}
          className="z-50 max-w-xs rounded-sm bg-sidebar px-2.5 py-1.5 text-[12px] leading-snug text-slate-100 shadow-popover"
        >
          {text}
          <Tooltip.Arrow className="fill-sidebar" />
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
}

/* ----------------------------- Empty & Error ------------------------------ */
export function EmptyState({
  title,
  description,
  action,
  icon,
}: {
  title: string;
  description: string;
  action?: ReactNode;
  icon?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-md border border-dashed border-line-strong bg-surface px-6 py-10 text-center">
      {icon && <div className="mb-3 text-ink-muted">{icon}</div>}
      <h3 className="text-[14.5px] font-semibold text-ink">{title}</h3>
      <p className="mt-1 max-w-md text-[13px] text-ink-secondary">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function ErrorBanner({
  message,
  onRetry,
  className,
}: {
  message: string;
  onRetry?: () => void;
  className?: string;
}) {
  return (
    <div
      role="alert"
      className={cn(
        "flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 rounded-md border border-red-200 bg-err-subtle px-4 py-3 text-[13px] text-err",
        className
      )}
    >
      <div className="flex items-start gap-2.5 min-w-0">
        <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
        <span className="break-words">{message}</span>
      </div>
      {onRetry && (
        <Button size="sm" variant="secondary" onClick={onRetry} className="shrink-0">
          <RefreshCw className="h-3.5 w-3.5" />
          Retry
        </Button>
      )}
    </div>
  );
}

/* ------------------------------- Skeletons -------------------------------- */
export function TableSkeleton({ rows = 5, cols = 6 }: { rows?: number; cols?: number }) {
  return (
    <div className="w-full overflow-hidden rounded-md border border-line bg-surface">
      <div className="border-b border-line bg-surface-subtle px-4 py-2.5 flex gap-4">
        {Array.from({ length: cols }).map((_, i) => (
          <div key={i} className="h-3 flex-1 animate-pulse rounded bg-slate-200" />
        ))}
      </div>
      <div className="divide-y divide-line">
        {Array.from({ length: rows }).map((_, r) => (
          <div key={r} className="px-4 py-3 flex gap-4">
            {Array.from({ length: cols }).map((__, c) => (
              <div key={c} className="h-3.5 flex-1 animate-pulse rounded bg-slate-100" />
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}

/* ----------------------------- Confirm Dialog ----------------------------- */
export function ConfirmDialog({
  open,
  onOpenChange,
  title,
  description,
  confirmLabel = "Confirm",
  destructive = false,
  loading = false,
  onConfirm,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  description: string;
  confirmLabel?: string;
  destructive?: boolean;
  loading?: boolean;
  onConfirm: () => void;
}) {
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-slate-950/40 backdrop-blur-[1px]" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 w-[min(440px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2 rounded-md border border-line bg-surface p-5 shadow-popover">
          <div className="flex items-start justify-between gap-3">
            <Dialog.Title className="text-[16px] font-semibold text-ink">{title}</Dialog.Title>
            <Dialog.Close asChild>
              <button
                type="button"
                aria-label="Close dialog"
                className="rounded-sm p-1 text-ink-muted hover:bg-surface-subtle hover:text-ink"
              >
                <X className="h-4 w-4" />
              </button>
            </Dialog.Close>
          </div>
          <Dialog.Description className="mt-2 text-[13.5px] text-ink-secondary">
            {description}
          </Dialog.Description>
          <div className="mt-5 flex justify-end gap-2">
            <Dialog.Close asChild>
              <Button variant="secondary" size="sm" autoFocus={destructive}>
                Cancel
              </Button>
            </Dialog.Close>
            <Button
              variant={destructive ? "danger" : "primary"}
              size="sm"
              disabled={loading}
              onClick={onConfirm}
            >
              {loading ? "Working..." : confirmLabel}
            </Button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
