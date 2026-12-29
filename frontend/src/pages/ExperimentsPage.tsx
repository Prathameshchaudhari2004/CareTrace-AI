import { useQuery } from "@tanstack/react-query";
import { GitCompare, X } from "lucide-react";
import { useMemo, useState } from "react";
import {
  Button,
  EmptyState,
  ErrorBanner,
  PageHeader,
  StatusBadge,
  TableSkeleton,
  statusToneFor,
} from "@/components/ui";
import { api } from "@/services/api";
import {
  deltaPolarity,
  formatLabel,
  formatMetric,
  formatMs,
  formatPercent,
  formatShortDate,
} from "@/utils/format";

export default function ExperimentsPage() {
  const [kindFilter, setKindFilter] = useState<"all" | "retrieval" | "rag">("all");
  const [search, setSearch] = useState("");
  const [selected, setSelected] = useState<string[]>([]);

  const expsQ = useQuery({
    queryKey: ["experiments", kindFilter],
    queryFn: () => api.listExperiments({ kind: kindFilter }),
  });

  const rows = useMemo(() => {
    const q = search.trim().toLowerCase();
    return (expsQ.data || []).filter(
      (r) =>
        !q ||
        r.name.toLowerCase().includes(q) ||
        r.run_id.toLowerCase().includes(q) ||
        r.dataset_name.toLowerCase().includes(q) ||
        r.strategy_name.toLowerCase().includes(q)
    );
  }, [expsQ.data, search]);

  const canCompare = selected.length === 2;
  const compareQ = useQuery({
    queryKey: ["experiment-compare", selected[0], selected[1]],
    queryFn: () => api.compareExperiments(selected[0], selected[1]),
    enabled: canCompare,
  });

  const togglePick = (runId: string) => {
    setSelected((prev) => {
      if (prev.includes(runId)) return prev.filter((id) => id !== runId);
      if (prev.length >= 2) return [prev[1], runId];
      return [...prev, runId];
    });
  };

  return (
    <div>
      <PageHeader
        title="Experiments"
        subtitle="Track reproducible retrieval and RAG evaluation runs, inspect configuration hashes, and compare any two compatible runs."
        actions={
          selected.length > 0 ? (
            <Button variant="secondary" size="sm" onClick={() => setSelected([])}>
              <X className="h-3.5 w-3.5" /> Clear selection ({selected.length}/2)
            </Button>
          ) : undefined
        }
      />

      {/* Filters */}
      <div className="mb-4 flex flex-wrap items-center gap-2.5">
        <input
          type="search"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search name, run ID, dataset, strategy..."
          aria-label="Search experiments"
          className="h-9 flex-1 min-w-[220px] max-w-sm rounded-sm border border-line bg-surface px-3 text-[13px] text-ink"
        />
        <select
          aria-label="Filter experiment type"
          value={kindFilter}
          onChange={(e) => setKindFilter(e.target.value as typeof kindFilter)}
          className="h-9 rounded-sm border border-line bg-surface px-2.5 text-[13px] text-ink"
        >
          <option value="all">All types</option>
          <option value="retrieval">Retrieval benchmarks</option>
          <option value="rag">RAG evaluations</option>
        </select>
        <span className="text-[12px] text-ink-muted ml-auto">
          Select 2 checkboxes to compare baseline vs candidate.
        </span>
      </div>

      {expsQ.isError && (
        <ErrorBanner
          message={expsQ.error instanceof Error ? expsQ.error.message : "Failed to load experiments."}
          onRetry={() => expsQ.refetch()}
          className="mb-4"
        />
      )}

      {/* Table */}
      {expsQ.isLoading ? (
        <TableSkeleton rows={7} cols={8} />
      ) : rows.length === 0 ? (
        <EmptyState
          title="No matching experiments"
          description="Try broadening your filters or execute a new run in Evaluation Lab."
        />
      ) : (
        <div
          role="region"
          aria-label="Experiment history table"
          tabIndex={0}
          className="overflow-x-auto rounded-md border border-line bg-surface ct-scroll mb-6"
        >
          <table className="w-full text-left border-collapse text-[12.5px]">
            <thead className="bg-surface-subtle border-b border-line text-[11px] font-semibold uppercase tracking-wider text-ink-secondary">
              <tr>
                <th scope="col" className="w-9 px-2.5 py-2.5">Pick</th>
                <th scope="col" className="px-2.5 py-2.5">Experiment / Run ID</th>
                <th scope="col" className="px-2.5 py-2.5">Type</th>
                <th scope="col" className="px-2.5 py-2.5 hidden md:table-cell">Dataset</th>
                <th scope="col" className="px-2.5 py-2.5 hidden lg:table-cell">Strategy</th>
                <th scope="col" className="px-2.5 py-2.5 hidden xl:table-cell">Hash</th>
                <th scope="col" className="px-2.5 py-2.5 text-right">Metric</th>
                <th scope="col" className="px-2.5 py-2.5 text-right">P95</th>
                <th scope="col" className="px-2.5 py-2.5 text-right">Date</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {rows.map((r) => {
                const pickedIdx = selected.indexOf(r.run_id);
                const isIr = r.experiment_kind === "retrieval";
                const mainMetric = isIr
                  ? `nDCG ${formatMetric(r.metrics["ndcg@10"], 4)}`
                  : `Task ${formatPercent(r.metrics["task_completion_rate"], 1)}`;
                const p95 = isIr
                  ? (r.metrics["p95_latency_ms"] as number | null | undefined)
                  : (r.metrics["p95_total_latency_ms"] as number | null | undefined);
                return (
                  <tr
                    key={r.run_id}
                    onClick={() => togglePick(r.run_id)}
                    className={`cursor-pointer transition-colors ${pickedIdx >= 0 ? "bg-accent-subtle/60" : "hover:bg-canvas"}`}
                  >
                    <td className="px-2.5 py-2.5">
                      <input
                        type="checkbox"
                        checked={pickedIdx >= 0}
                        onChange={() => {}}
                        aria-label={`Select ${r.name} for comparison`}
                        className="h-3.5 w-3.5 accent-[#0F766E]"
                      />
                    </td>
                    <td className="px-2.5 py-2.5 max-w-[230px]">
                      <div className="font-medium text-ink truncate">{r.name}</div>
                      <div className="font-mono text-[10.5px] text-ink-muted truncate">{r.run_id}</div>
                    </td>
                    <td className="px-2.5 py-2.5">
                      <StatusBadge tone={isIr ? "neutral" : "accent"}>
                        {isIr ? "IR" : "RAG"}
                      </StatusBadge>
                    </td>
                    <td className="px-2.5 py-2.5 font-mono text-[11.5px] text-ink-secondary hidden md:table-cell">{r.dataset_name}</td>
                    <td className="px-2.5 py-2.5 text-[11.5px] text-ink-secondary max-w-[165px] hidden lg:table-cell">
                      <div className="truncate">{r.strategy_name}</div>
                      <div className="font-mono text-[10.5px] text-ink-muted truncate">{r.model_version}</div>
                    </td>
                    <td className="px-2.5 py-2.5 font-mono text-[10.5px] text-ink-muted hidden xl:table-cell">{r.config_hash ? r.config_hash.slice(0, 10) : "—"}</td>
                    <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-ink whitespace-nowrap">{mainMetric}</td>
                    <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-ink-secondary whitespace-nowrap">{formatMs(p95)}</td>
                    <td className="px-2.5 py-2.5 text-right text-[11.5px] text-ink-muted whitespace-nowrap">
                      {formatShortDate(r.created_at)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* Comparison Panel */}
      {canCompare && (
        <section className="rounded-md border border-line bg-surface p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-3">
            <div className="flex items-center gap-2">
              <GitCompare className="h-4 w-4 text-accent" />
              <h2 className="text-[16px] font-semibold text-ink">Comparison: Baseline vs Candidate</h2>
            </div>
            {compareQ.data && (
              <StatusBadge tone={statusToneFor(compareQ.data.release_decision)}>
                {formatLabel(compareQ.data.release_decision)}
              </StatusBadge>
            )}
          </div>

          <div className="font-mono text-[11.5px] text-ink-secondary flex flex-wrap gap-3">
            <span>Baseline: <strong className="text-ink">{selected[0]}</strong></span>
            <span>→</span>
            <span>Candidate: <strong className="text-ink">{selected[1]}</strong></span>
          </div>

          {compareQ.isLoading ? (
            <TableSkeleton rows={5} cols={5} />
          ) : compareQ.isError ? (
            <ErrorBanner message={compareQ.error instanceof Error ? compareQ.error.message : "Comparison failed."} onRetry={() => compareQ.refetch()} />
          ) : compareQ.data && !compareQ.data.compatible ? (
            <div className="rounded-sm border border-amber-200 bg-warn-subtle px-4 py-3 text-[13px] text-warn">
              <div className="font-semibold mb-1">Incompatible experiments cannot be compared directly</div>
              <ul className="list-disc pl-5 space-y-0.5">
                {compareQ.data.incompatibility_reasons.map((r, i) => (
                  <li key={i}>{r}</li>
                ))}
              </ul>
            </div>
          ) : compareQ.data ? (
            <>
              {(compareQ.data.comparison_notes || []).length > 0 && (
                <div className="rounded-sm border border-line bg-canvas px-3 py-2 text-[12px] text-ink-secondary">
                  {(compareQ.data.comparison_notes || []).join(" ")}
                </div>
              )}
              <div className="overflow-x-auto ct-scroll rounded-sm border border-line">
                <table className="w-full min-w-[540px] text-left border-collapse text-[13px]">
                  <thead className="bg-surface-subtle border-b border-line text-[11.5px] uppercase tracking-wider text-ink-secondary">
                    <tr>
                      <th scope="col" className="px-3.5 py-2">Metric</th>
                      <th scope="col" className="px-3.5 py-2 text-right">Baseline</th>
                      <th scope="col" className="px-3.5 py-2 text-right">Candidate</th>
                      <th scope="col" className="px-3.5 py-2 text-right">Abs. Change</th>
                      <th scope="col" className="px-3.5 py-2 text-right">Rel. Change</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line font-mono text-[12.5px] tabular-nums">
                    {Object.entries(compareQ.data.metric_deltas).map(([key, d]) => {
                      const pol = deltaPolarity(key, d.abs_diff);
                      const color =
                        pol === "positive" ? "text-ok" : pol === "negative" ? "text-err" : "text-ink-muted";
                      return (
                        <tr key={key}>
                          <td className="px-3.5 py-2 text-ink-secondary">{key}</td>
                          <td className="px-3.5 py-2 text-right text-ink">{key.includes("_ms") ? formatMs(d.baseline) : formatMetric(d.baseline, 4)}</td>
                          <td className="px-3.5 py-2 text-right text-ink">{key.includes("_ms") ? formatMs(d.candidate) : formatMetric(d.candidate, 4)}</td>
                          <td className={`px-3.5 py-2 text-right font-semibold ${color}`}>
                            {d.abs_diff > 0 ? `+${d.abs_diff.toFixed(key.includes("_ms") ? 1 : 4)}` : d.abs_diff.toFixed(key.includes("_ms") ? 1 : 4)}
                            {key.includes("_ms") ? " ms" : ""}
                          </td>
                          <td className={`px-3.5 py-2 text-right ${color}`}>
                            {d.pct_change !== null ? `${d.pct_change > 0 ? "+" : ""}${d.pct_change.toFixed(1)}%` : "—"}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {compareQ.data.bootstrap_ndcg10 && (
                <div className="rounded-sm border border-line bg-canvas px-3.5 py-2.5 text-[12px] text-ink-secondary">
                  Paired bootstrap 95% CI (`nDCG@10`, {compareQ.data.bootstrap_ndcg10.n_queries}q):{" "}
                  <span className="font-mono text-ink">
                    [{compareQ.data.bootstrap_ndcg10.ci_low}, {compareQ.data.bootstrap_ndcg10.ci_high}]
                  </span>{" "}
                  · p={compareQ.data.bootstrap_ndcg10.p_value_two_sided} ·{" "}
                  <strong className={compareQ.data.bootstrap_ndcg10.ci_excludes_zero ? "text-ok" : "text-warn"}>
                    {compareQ.data.bootstrap_ndcg10.ci_excludes_zero ? "CI excludes zero" : "Not significant (CI crosses zero)"}
                  </strong>
                </div>
              )}

              {compareQ.data.query_summary && (
                <div className="flex flex-wrap gap-3 text-[12px] font-mono">
                  {Object.entries(compareQ.data.query_summary).map(([k, v]) => (
                    <span key={k} className="rounded border border-line bg-canvas px-2.5 py-1 text-ink">
                      {formatLabel(k)}: <strong>{v}</strong>
                    </span>
                  ))}
                </div>
              )}
            </>
          ) : null}
        </section>
      )}
    </div>
  );
}
