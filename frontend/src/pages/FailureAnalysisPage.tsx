import { zodResolver } from "@hookform/resolvers/zod";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, History, Save } from "lucide-react";
import { useEffect, useState } from "react";
import { useForm } from "react-hook-form";
import { useSearchParams } from "react-router-dom";
import { toast } from "sonner";
import { z } from "zod";
import {
  Button,
  ConfirmDialog,
  EmptyState,
  ErrorBanner,
  PageHeader,
  StatusBadge,
  TableSkeleton,
  statusToneFor,
} from "@/components/ui";
import { api } from "@/services/api";
import type { FailureRecord } from "@/types/api";
import { formatDateTime, formatLabel, shortId } from "@/utils/format";

const PAGE_SIZE = 20;

const FAILURE_CATEGORIES = [
  "retrieval_failure",
  "ranking_failure",
  "evidence_extraction_failure",
  "citation_failure",
  "missing_information",
  "incorrect_abstention",
  "contradiction_handling",
  "document_trust_failure",
  "isolation_failure",
  "provider_failure",
  "latency_regression",
  "evaluation_issue",
];

const reviewSchema = z.object({
  review_status: z.enum(["open", "investigating", "resolved", "accepted_limitation", "fixture_issue"]),
  severity: z.enum(["critical", "high", "medium", "low"]),
  failure_category: z.string().min(1),
  reviewer: z.string().trim().min(1, "Reviewer name required").max(128),
  reviewer_notes: z.string().max(4000),
  suspected_root_cause: z.string().max(2000),
  proposed_experiment: z.string().max(2000),
  resolution: z.string().max(2000),
});

type ReviewFormValues = z.infer<typeof reviewSchema>;

export default function FailureAnalysisPage() {
  const queryClient = useQueryClient();
  const [searchParams, setSearchParams] = useSearchParams();

  const [category, setCategory] = useState(searchParams.get("category") || "");
  const [severity, setSeverity] = useState(searchParams.get("severity") || "");
  const [reviewStatus, setReviewStatus] = useState(searchParams.get("status") || "");
  const [kind, setKind] = useState<"" | "rag" | "retrieval">("");
  const [searchInput, setSearchInput] = useState("");
  const [debouncedQ, setDebouncedQ] = useState("");
  const [page, setPage] = useState(0);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [pendingSelectId, setPendingSelectId] = useState<string | null>(null);

  useEffect(() => {
    const t = window.setTimeout(() => {
      setDebouncedQ(searchInput.trim());
      setPage(0);
    }, 260);
    return () => window.clearTimeout(t);
  }, [searchInput]);

  useEffect(() => {
    const catParam = searchParams.get("category");
    if (catParam !== null && catParam !== category) setCategory(catParam);
  }, [searchParams, category]);

  const distQ = useQuery({ queryKey: ["failure-distribution"], queryFn: () => api.failureDistribution() });
  const listQ = useQuery({
    queryKey: ["failures", kind, category, severity, reviewStatus, debouncedQ, page],
    queryFn: () =>
      api.listFailures({
        experiment_kind: kind || undefined,
        category: category || undefined,
        severity: severity || undefined,
        review_status: reviewStatus || undefined,
        q: debouncedQ || undefined,
        limit: PAGE_SIZE,
        offset: page * PAGE_SIZE,
      }),
  });

  const detailQ = useQuery({
    queryKey: ["failure-detail", selectedId],
    queryFn: () => api.getFailure(selectedId!),
    enabled: Boolean(selectedId),
  });

  const form = useForm<ReviewFormValues>({
    resolver: zodResolver(reviewSchema),
    defaultValues: {
      review_status: "open",
      severity: "medium",
      failure_category: "retrieval_failure",
      reviewer: "local_reviewer",
      reviewer_notes: "",
      suspected_root_cause: "",
      proposed_experiment: "",
      resolution: "",
    },
  });

  useEffect(() => {
    const d = detailQ.data;
    if (!d) return;
    form.reset({
      review_status: d.review_status,
      severity: d.severity,
      failure_category: d.failure_category,
      reviewer: "local_reviewer",
      reviewer_notes: d.reviewer_notes,
      suspected_root_cause: d.suspected_root_cause,
      proposed_experiment: d.proposed_experiment,
      resolution: d.resolution,
    });
  }, [detailQ.data, form]);

  const saveMut = useMutation({
    mutationFn: (values: ReviewFormValues) => api.reviewFailure(selectedId!, values),
    onSuccess: (updated) => {
      toast.success("Failure review saved to history.");
      queryClient.setQueryData(["failure-detail", updated.failure_id], updated);
      queryClient.invalidateQueries({ queryKey: ["failures"] });
      queryClient.invalidateQueries({ queryKey: ["failure-distribution"] });
      queryClient.invalidateQueries({ queryKey: ["dashboard-summary"] });
    },
    onError: (err) => toast.error(err instanceof Error ? err.message : "Failed to save review."),
  });

  const handleSelectRow = (id: string) => {
    if (id === selectedId) return;
    if (form.formState.isDirty) {
      setPendingSelectId(id);
      return;
    }
    setSelectedId(id);
  };

  const d = distQ.data;
  const items = listQ.data?.items || [];
  const total = listQ.data?.total ?? 0;

  return (
    <div>
      <PageHeader
        title="Failure Analysis"
        subtitle="Inspect retrieved vs expected evidence, preserve auto-classifications separately from human reviews, and track root-cause hypotheses."
      />

      {/* Compact real counts strip */}
      <div className="mb-5 grid grid-cols-2 sm:grid-cols-5 rounded-md border border-line bg-surface divide-y sm:divide-y-0 sm:divide-x divide-line">
        {[
          ["Open", (d?.by_status?.open ?? 0)],
          ["Critical", d?.by_severity?.critical ?? 0],
          ["Investigating", d?.by_status?.investigating ?? 0],
          ["Resolved", d?.by_status?.resolved ?? 0],
          ["Fixture issues", d?.by_status?.fixture_issue ?? 0],
        ].map(([label, val]) => (
          <div key={String(label)} className="px-4 py-3">
            <div className="text-[11.5px] font-medium text-ink-secondary">{label}</div>
            <div className="mt-0.5 font-mono text-[22px] font-semibold tabular-nums text-ink">{val}</div>
          </div>
        ))}
      </div>

      {/* Filters */}
      <div className="mb-4 flex flex-wrap items-center gap-2.5">
        <input
          type="search"
          value={searchInput}
          onChange={(e) => setSearchInput(e.target.value)}
          placeholder="Search query ID, text, or failure reason..."
          aria-label="Search failures"
          className="h-9 flex-1 min-w-[200px] max-w-xs rounded-sm border border-line bg-surface px-3 text-[13px] text-ink"
        />
        <select
          aria-label="Filter experiment kind"
          value={kind}
          onChange={(e) => { setKind(e.target.value as typeof kind); setPage(0); }}
          className="h-9 rounded-sm border border-line bg-surface px-2.5 text-[13px] text-ink"
        >
          <option value="">All kinds</option>
          <option value="rag">RAG failures</option>
          <option value="retrieval">Retrieval failures</option>
        </select>
        <select
          aria-label="Filter category"
          value={category}
          onChange={(e) => {
            setCategory(e.target.value);
            setPage(0);
            setSearchParams((prev) => {
              if (e.target.value) prev.set("category", e.target.value);
              else prev.delete("category");
              return prev;
            });
          }}
          className="h-9 rounded-sm border border-line bg-surface px-2.5 text-[13px] text-ink"
        >
          <option value="">All categories</option>
          {FAILURE_CATEGORIES.map((c) => (
            <option key={c} value={c}>{formatLabel(c)}</option>
          ))}
        </select>
        <select
          aria-label="Filter severity"
          value={severity}
          onChange={(e) => { setSeverity(e.target.value); setPage(0); }}
          className="h-9 rounded-sm border border-line bg-surface px-2.5 text-[13px] text-ink"
        >
          <option value="">All severities</option>
          {(["critical", "high", "medium", "low"] as const).map((s) => (
            <option key={s} value={s}>{formatLabel(s)}</option>
          ))}
        </select>
        <select
          aria-label="Filter review status"
          value={reviewStatus}
          onChange={(e) => { setReviewStatus(e.target.value); setPage(0); }}
          className="h-9 rounded-sm border border-line bg-surface px-2.5 text-[13px] text-ink"
        >
          <option value="">All statuses</option>
          {(["open", "investigating", "resolved", "accepted_limitation", "fixture_issue"] as const).map((s) => (
            <option key={s} value={s}>{formatLabel(s)}</option>
          ))}
        </select>
        {(category || severity || reviewStatus || kind || searchInput) && (
          <Button
            variant="ghost"
            size="sm"
            onClick={() => {
              setCategory("");
              setSeverity("");
              setReviewStatus("");
              setKind("");
              setSearchInput("");
              setPage(0);
              setSearchParams({});
            }}
          >
            Clear filters
          </Button>
        )}
      </div>

      {listQ.isError && (
        <ErrorBanner
          message={listQ.error instanceof Error ? listQ.error.message : "Failed to load failures."}
          onRetry={() => listQ.refetch()}
          className="mb-4"
        />
      )}

      {/* Master-detail split */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="xl:col-span-7 min-w-0">
          {listQ.isLoading ? (
            <TableSkeleton rows={8} cols={5} />
          ) : items.length === 0 ? (
            <EmptyState
              title="No matching failures"
              description="No failure records matched your active filters."
            />
          ) : (
            <>
              <div
                role="region"
                aria-label="Failure records table"
                tabIndex={0}
                className="overflow-x-auto rounded-md border border-line bg-surface ct-scroll"
              >
                <table className="w-full min-w-[600px] text-left border-collapse text-[12.5px]">
                  <thead className="bg-surface-subtle border-b border-line text-[11px] font-semibold uppercase tracking-wider text-ink-secondary">
                    <tr>
                      <th scope="col" className="px-3 py-2.5">Query</th>
                      <th scope="col" className="px-3 py-2.5">Category</th>
                      <th scope="col" className="px-3 py-2.5">Severity</th>
                      <th scope="col" className="px-3 py-2.5">Status</th>
                      <th scope="col" className="px-3 py-2.5 hidden 2xl:table-cell">Experiment</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {items.map((item: FailureRecord) => (
                      <tr
                        key={item.failure_id}
                        onClick={() => handleSelectRow(item.failure_id)}
                        className={`cursor-pointer transition-colors ${
                          item.failure_id === selectedId ? "bg-accent-subtle/60" : "hover:bg-canvas"
                        }`}
                      >
                        <td className="px-3 py-2.5 max-w-[230px]">
                          <div className="font-mono text-[11px] text-ink-muted">
                            {item.query_id} · {item.experiment_kind.toUpperCase()}
                            {item.human_reviewed ? " · Reviewed" : ""}
                          </div>
                          <div className="text-ink truncate">{item.original_question}</div>
                        </td>
                        <td className="px-3 py-2.5 text-ink-secondary">{formatLabel(item.failure_category)}</td>
                        <td className="px-3 py-2.5">
                          <StatusBadge tone={statusToneFor(item.severity)}>{formatLabel(item.severity)}</StatusBadge>
                        </td>
                        <td className="px-3 py-2.5">
                          <StatusBadge tone={statusToneFor(item.review_status)}>{formatLabel(item.review_status)}</StatusBadge>
                        </td>
                        <td className="px-3 py-2.5 font-mono text-[11px] text-ink-muted whitespace-nowrap hidden 2xl:table-cell">
                          {shortId(item.experiment_id, 18)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="mt-3 flex items-center justify-between text-[12.5px] text-ink-secondary">
                <span>
                  {page * PAGE_SIZE + 1}–{Math.min((page + 1) * PAGE_SIZE, total)} of {total}
                </span>
                <div className="flex gap-1.5">
                  <Button variant="secondary" size="sm" disabled={page === 0} onClick={() => setPage((p) => p - 1)}>
                    <ChevronLeft className="h-3.5 w-3.5" /> Prev
                  </Button>
                  <Button variant="secondary" size="sm" disabled={(page + 1) * PAGE_SIZE >= total} onClick={() => setPage((p) => p + 1)}>
                    Next <ChevronRight className="h-3.5 w-3.5" />
                  </Button>
                </div>
              </div>
            </>
          )}
        </div>

        {/* Right: Investigation & Human Review Panel */}
        <aside className="xl:col-span-5 rounded-md border border-line bg-surface p-4 xl:sticky xl:top-[70px] max-h-[calc(100vh-92px)] overflow-y-auto ct-scroll">
          {!selectedId ? (
            <EmptyState
              title="Select a failure to inspect"
              description="Click any row on the left to compare expected vs retrieved evidence, inspect auto-classification, and record human triage notes."
            />
          ) : detailQ.isLoading || !detailQ.data ? (
            <div className="space-y-2.5">
              {[1, 2, 3, 4].map((i) => (
                <div key={i} className="h-6 animate-pulse rounded bg-surface-subtle" />
              ))}
            </div>
          ) : (
            <div className="space-y-4">
              <div className="border-b border-line pb-3">
                <div className="flex items-center justify-between gap-2 mb-1">
                  <span className="font-mono text-[11.5px] font-semibold text-accent">{detailQ.data.query_id}</span>
                  <StatusBadge tone={detailQ.data.human_reviewed ? "success" : "neutral"}>
                    {detailQ.data.human_reviewed ? "Human Reviewed" : "Auto-classified only"}
                  </StatusBadge>
                </div>
                <h2 className="text-[14.5px] font-semibold text-ink">{detailQ.data.original_question}</h2>
                <div className="font-mono text-[11px] text-ink-muted mt-1">
                  auto: {detailQ.data.auto_category} · exp: {detailQ.data.experiment_id}
                </div>
              </div>

              {/* Expected vs Actual */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-[12px]">
                <div className="rounded-sm border border-line bg-canvas p-2.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-ink-muted mb-1">Expected</div>
                  <div className="text-ink break-words">{detailQ.data.expected_result || "—"}</div>
                  {detailQ.data.expected_doc_ids.length > 0 && (
                    <div className="mt-1.5 font-mono text-[10.5px] text-ink-secondary break-all">
                      {detailQ.data.expected_doc_ids.slice(0, 6).join(", ")}
                    </div>
                  )}
                </div>
                <div className="rounded-sm border border-line bg-canvas p-2.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-ink-muted mb-1">Actual</div>
                  <div className="text-ink break-words">{detailQ.data.actual_result || "—"}</div>
                  {detailQ.data.retrieved_doc_ids.length > 0 && (
                    <div className="mt-1.5 font-mono text-[10.5px] text-ink-secondary break-all">
                      {detailQ.data.retrieved_doc_ids.slice(0, 6).join(", ")}
                    </div>
                  )}
                </div>
              </div>

              {/* Review Form */}
              <form onSubmit={form.handleSubmit((vals) => saveMut.mutate(vals))} className="space-y-3 pt-2 border-t border-line">
                <div className="grid grid-cols-2 gap-2.5">
                  <label className="text-[12px] font-medium text-ink-secondary">
                    Review status
                    <select
                      {...form.register("review_status")}
                      className="mt-1 h-8 w-full rounded-sm border border-line bg-surface px-2 text-[12.5px] text-ink"
                    >
                      <option value="open">Open</option>
                      <option value="investigating">Investigating</option>
                      <option value="resolved">Resolved</option>
                      <option value="accepted_limitation">Accepted limitation</option>
                      <option value="fixture_issue">Fixture issue</option>
                    </select>
                  </label>
                  <label className="text-[12px] font-medium text-ink-secondary">
                    Severity
                    <select
                      {...form.register("severity")}
                      className="mt-1 h-8 w-full rounded-sm border border-line bg-surface px-2 text-[12.5px] text-ink"
                    >
                      <option value="critical">Critical</option>
                      <option value="high">High</option>
                      <option value="medium">Medium</option>
                      <option value="low">Low</option>
                    </select>
                  </label>
                </div>

                <div className="grid grid-cols-2 gap-2.5">
                  <label className="text-[12px] font-medium text-ink-secondary">
                    Category
                    <select
                      {...form.register("failure_category")}
                      className="mt-1 h-8 w-full rounded-sm border border-line bg-surface px-2 text-[12px] text-ink"
                    >
                      {FAILURE_CATEGORIES.map((c) => (
                        <option key={c} value={c}>{formatLabel(c)}</option>
                      ))}
                    </select>
                  </label>
                  <label className="text-[12px] font-medium text-ink-secondary">
                    Reviewer
                    <input
                      {...form.register("reviewer")}
                      className="mt-1 h-8 w-full rounded-sm border border-line bg-surface px-2 text-[12.5px] text-ink"
                    />
                  </label>
                </div>

                <label className="block text-[12px] font-medium text-ink-secondary">
                  Suspected root cause
                  <input
                    {...form.register("suspected_root_cause")}
                    className="mt-1 h-8 w-full rounded-sm border border-line bg-surface px-2 text-[12.5px] text-ink"
                  />
                </label>

                <label className="block text-[12px] font-medium text-ink-secondary">
                  Proposed experiment
                  <input
                    {...form.register("proposed_experiment")}
                    className="mt-1 h-8 w-full rounded-sm border border-line bg-surface px-2 text-[12.5px] text-ink"
                  />
                </label>

                <label className="block text-[12px] font-medium text-ink-secondary">
                  Reviewer notes
                  <textarea
                    rows={3}
                    {...form.register("reviewer_notes")}
                    className="mt-1 w-full rounded-sm border border-line bg-surface px-2.5 py-1.5 text-[12.5px] text-ink"
                  />
                </label>

                <label className="block text-[12px] font-medium text-ink-secondary">
                  Resolution
                  <input
                    {...form.register("resolution")}
                    className="mt-1 h-8 w-full rounded-sm border border-line bg-surface px-2 text-[12.5px] text-ink"
                  />
                </label>

                <Button type="submit" variant="primary" size="sm" className="w-full justify-center" disabled={saveMut.isPending}>
                  <Save className="h-3.5 w-3.5" />
                  {saveMut.isPending ? "Saving..." : "Save review"}
                </Button>
              </form>

              {/* Review History */}
              {(detailQ.data.history || []).length > 0 && (
                <div className="pt-3 border-t border-line">
                  <h3 className="text-[12px] font-semibold text-ink inline-flex items-center gap-1.5 mb-2">
                    <History className="h-3.5 w-3.5 text-ink-muted" />
                    Immutable Review History
                  </h3>
                  <ul className="space-y-2">
                    {(detailQ.data.history || []).map((h) => (
                      <li key={h.id} className="rounded-sm border border-line bg-canvas p-2 text-[11.5px]">
                        <div className="flex justify-between gap-2">
                          <span className="font-medium text-ink">{h.reviewer}</span>
                          <span className="text-ink-muted">{formatDateTime(h.created_at)}</span>
                        </div>
                        <div className="font-mono text-[11px] text-ink-secondary">
                          {h.previous_status} → {h.new_status} · {h.previous_severity} → {h.new_severity}
                        </div>
                        {h.notes && <p className="mt-1 text-ink">{h.notes}</p>}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </aside>
      </div>

      {/* Unsaved changes confirmation */}
      <ConfirmDialog
        open={Boolean(pendingSelectId)}
        onOpenChange={(o) => !o && setPendingSelectId(null)}
        title="Discard unsaved review changes?"
        description="You have unsaved notes in the current failure review form. Switching rows will discard those edits."
        confirmLabel="Discard changes"
        destructive
        onConfirm={() => {
          form.reset();
          if (pendingSelectId) setSelectedId(pendingSelectId);
          setPendingSelectId(null);
        }}
      />
    </div>
  );
}
