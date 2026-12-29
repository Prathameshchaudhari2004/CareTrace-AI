import { useQuery } from "@tanstack/react-query";
import { ArrowRight, FlaskConical, ShieldAlert, Upload } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  Button,
  EmptyState,
  ErrorBanner,
  InfoTooltip,
  PageHeader,
  StatusBadge,
  TableSkeleton,
  statusToneFor,
} from "@/components/ui";
import { api } from "@/services/api";
import {
  formatDateTime,
  formatLabel,
  formatMetric,
  formatMs,
  formatPercent,
  shortId,
} from "@/utils/format";

type IrMetricKey = "ndcg_at_10" | "recall_at_10" | "mrr_at_10";

const IR_METRIC_OPTIONS: Array<{ key: IrMetricKey; label: string }> = [
  { key: "ndcg_at_10", label: "nDCG@10" },
  { key: "recall_at_10", label: "Recall@10" },
  { key: "mrr_at_10", label: "MRR@10" },
];

export default function OverviewPage() {
  const navigate = useNavigate();
  const [irMetric, setIrMetric] = useState<IrMetricKey>("ndcg_at_10");
  const [datasetFilter, setDatasetFilter] = useState<string>("all");

  const summaryQ = useQuery({ queryKey: ["dashboard-summary"], queryFn: api.dashboardSummary });
  const trendsQ = useQuery({ queryKey: ["dashboard-trends"], queryFn: api.dashboardTrends });
  const distQ = useQuery({ queryKey: ["failure-distribution"], queryFn: () => api.failureDistribution() });
  const activityQ = useQuery({ queryKey: ["dashboard-activity"], queryFn: () => api.dashboardActivity(8) });
  const expsQ = useQuery({ queryKey: ["experiments", "all"], queryFn: () => api.listExperiments({ kind: "all" }) });
  const regsQ = useQuery({ queryKey: ["regressions"], queryFn: () => api.listRegressions(10) });

  const datasets = useMemo(() => {
    const names = new Set((trendsQ.data?.retrieval_trends || []).map((t) => t.dataset_name));
    return Array.from(names);
  }, [trendsQ.data]);

  const irChartData = useMemo(() => {
    const rows = trendsQ.data?.retrieval_trends || [];
    const filtered = datasetFilter === "all" ? rows : rows.filter((r) => r.dataset_name === datasetFilter);
    return filtered.map((r) => {
      let shortName = r.label.replace(/^bm25_/, "BM25 ").replace(/_/g, " ");
      if (r.run_id === "run_20261228_090232_fc8b86") shortName = "BM25 (global)";
      else if (r.run_id === "run_20261228_094617_c67ab9") shortName = "BM25 (isolated)";
      return {
        name: shortName.slice(0, 22),
        fullLabel: r.label,
        dataset: r.dataset_name,
        runId: r.run_id,
        value: r[irMetric] ?? 0,
        p95: r.p95_latency_ms,
      };
    });
  }, [trendsQ.data, irMetric, datasetFilter]);

  const failureChartData = useMemo(() => {
    const byCat = distQ.data?.by_category || {};
    return Object.entries(byCat)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 7)
      .map(([cat, count]) => ({
        category: cat,
        label: formatLabel(cat),
        count,
      }));
  }, [distQ.data]);

  const blockedRegs = (regsQ.data || []).filter((r) => r.release_decision === "blocked");
  const s = summaryQ.data;
  const latestNdcg = s?.latest_retrieval_metrics?.["ndcg@10"];
  const latestRagTask = s?.latest_rag_metrics?.["task_completion_rate"];

  return (
    <div>
      <PageHeader
        title="Overview"
        subtitle="Monitor document processing, retrieval quality and evaluation performance."
        actions={
          <>
            <Button variant="secondary" size="sm" onClick={() => navigate("/documents?upload=1")}>
              <Upload className="h-3.5 w-3.5" />
              Upload documents
            </Button>
            <Button variant="primary" size="sm" onClick={() => navigate("/evaluations?new=1")}>
              <FlaskConical className="h-3.5 w-3.5" />
              Run evaluation
            </Button>
          </>
        }
      />

      {summaryQ.isError && (
        <ErrorBanner
          message={summaryQ.error instanceof Error ? summaryQ.error.message : "Failed to load dashboard summary."}
          onRetry={() => {
            summaryQ.refetch();
            trendsQ.refetch();
            distQ.refetch();
            expsQ.refetch();
          }}
          className="mb-6"
        />
      )}

      {/* Compact horizontally aligned KPI strip (not 5 floating cards) */}
      <section
        aria-label="System metrics summary"
        className="mb-5 rounded-md border border-line bg-surface overflow-hidden"
      >
        <div className="grid grid-cols-2 lg:grid-cols-5 gap-px bg-line">
          <MetricCell
            label="Indexed documents"
            value={s ? s.indexed_documents.toLocaleString() : "—"}
            meta={
              s
                ? `${s.nfcorpus_documents.toLocaleString()} bench · ${s.synthetic_documents} syn · ${s.uploaded_documents} up`
                : "Loading..."
            }
          />
          <MetricCell
            label="Evaluation runs"
            value={s ? String(s.total_experiments) : "—"}
            meta={s ? `${s.evaluation_runs} retrieval · ${s.rag_evaluation_runs} RAG` : "Loading..."}
          />
          <MetricCell
            label="Latest nDCG@10"
            tooltip="Exponential Burges gain nDCG@10 on retrieval benchmark runs only."
            value={s ? formatMetric(latestNdcg, 4) : "—"}
            meta={
              s?.latest_run
                ? `${s.latest_run.dataset_name} · ${shortId(s.latest_run.run_id, 14)}`
                : "No retrieval runs yet"
            }
            monoMeta
          />
          <MetricCell
            label="Latest RAG task comp."
            tooltip="Pass fraction across authored synthetic RAG fixture questions; separate from NFCorpus IR."
            value={s ? formatPercent(latestRagTask, 1) : "—"}
            meta={
              s?.latest_rag_run
                ? `${s.latest_rag_run.dataset_name} · ${s.latest_rag_run.query_count}q`
                : "No RAG runs yet"
            }
          />
          <MetricCell
            label="Open failures (all runs)"
            tooltip="Cumulative historical evaluation query failures across executed runs — not unique users."
            value={s ? s.open_failures.toLocaleString() : "—"}
            meta={
              s
                ? `${s.critical_failures} critical · ${s.resolved_failures} resolved`
                : "Loading..."
            }
            highlight={s && s.critical_failures > 0 ? "warning" : undefined}
            className="col-span-2 lg:col-span-1"
          />
        </div>
      </section>

      {/* Main 65 / 35 Analytics Area */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 mb-6">
        {/* Left: Retrieval Performance */}
        <section className="xl:col-span-8 rounded-md border border-line bg-surface p-5 min-w-0">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 mb-4">
            <div>
              <div className="flex items-center gap-1.5">
                <h2 className="text-[15.5px] font-semibold text-ink">Retrieval Performance</h2>
                <InfoTooltip text="Compares executed retrieval benchmark runs on the same split. Distinct strategies are plotted as bars rather than fabricated time trends." />
              </div>
              <p className="text-[12.5px] text-ink-secondary">
                Actual executed retrieval benchmarks · isolated NFCorpus dev split (test split locked)
              </p>
            </div>
            <div className="flex items-center gap-2 flex-wrap">
              <div className="inline-flex rounded-sm border border-line bg-canvas p-0.5">
                {IR_METRIC_OPTIONS.map((opt) => (
                  <button
                    key={opt.key}
                    type="button"
                    onClick={() => setIrMetric(opt.key)}
                    className={`rounded-[4px] px-2.5 py-1 text-[12px] font-medium transition-colors ${
                      irMetric === opt.key
                        ? "bg-surface text-accent shadow-xs border border-line"
                        : "text-ink-secondary hover:text-ink"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              {datasets.length > 1 && (
                <select
                  aria-label="Filter retrieval dataset"
                  value={datasetFilter}
                  onChange={(e) => setDatasetFilter(e.target.value)}
                  className="h-8 rounded-sm border border-line bg-surface px-2 font-mono text-[11.5px] text-ink"
                >
                  <option value="all">All datasets</option>
                  {datasets.map((d) => (
                    <option key={d} value={d}>
                      {d}
                    </option>
                  ))}
                </select>
              )}
            </div>
          </div>

          {trendsQ.isLoading ? (
            <div className="h-[270px] animate-pulse rounded bg-surface-subtle" />
          ) : irChartData.length === 0 ? (
            <EmptyState
              title="No retrieval benchmark runs"
              description="Execute a retrieval benchmark evaluation to compare BM25, Dense FAISS, and Hybrid RRF scores."
            />
          ) : (
            <div className="h-[270px] w-full min-w-0">
              <ResponsiveContainer width="100%" height={270} minWidth={0}>
                <BarChart data={irChartData} margin={{ top: 8, right: 12, left: 0, bottom: 26 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E2E8F0" />
                  <XAxis
                    dataKey="name"
                    tick={{ fontSize: 11, fill: "#526477" }}
                    axisLine={{ stroke: "#CBD5E1" }}
                    tickLine={false}
                    angle={-15}
                    textAnchor="end"
                    height={52}
                  />
                  <YAxis
                    tick={{ fontSize: 11, fill: "#526477" }}
                    axisLine={false}
                    tickLine={false}
                    domain={[0, "auto"]}
                    width={44}
                  />
                  <Tooltip
                    cursor={{ fill: "#F1F5F9" }}
                    content={({ active, payload }) => {
                      if (!active || !payload?.length) return null;
                      const d = payload[0].payload as (typeof irChartData)[number];
                      return (
                        <div className="rounded-sm border border-line bg-surface px-3 py-2 shadow-popover text-[12px]">
                          <div className="font-semibold text-ink">{d.fullLabel}</div>
                          <div className="font-mono text-[11px] text-ink-muted mb-1">{d.runId}</div>
                          <div className="tabular-nums text-ink">
                            {IR_METRIC_OPTIONS.find((o) => o.key === irMetric)?.label}:{" "}
                            <span className="font-mono font-semibold text-accent">{formatMetric(d.value, 4)}</span>
                          </div>
                          <div className="tabular-nums text-ink-secondary">
                            Dataset: <span className="font-mono">{d.dataset}</span>
                          </div>
                        </div>
                      );
                    }}
                  />
                  <Bar dataKey="value" radius={[4, 4, 0, 0]} maxBarSize={44} isAnimationActive={false}>
                    {irChartData.map((row, idx) => (
                      <Cell
                        key={row.runId}
                        fill={idx === irChartData.length - 1 ? "#0F766E" : "#64748B"}
                        fillOpacity={idx === irChartData.length - 1 ? 0.95 : 0.65}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </section>

        {/* Right: Failure Breakdown */}
        <section className="xl:col-span-4 rounded-md border border-line bg-surface p-5 min-w-0">
          <div className="flex items-start justify-between gap-2 mb-4">
            <div>
              <h2 className="text-[15.5px] font-semibold text-ink">Failure Breakdown</h2>
              <p className="text-[12.5px] text-ink-secondary">
                {distQ.data ? `${distQ.data.total} logged records · ${distQ.data.human_reviewed_count} human-reviewed` : "Click a bar to triage"}
              </p>
            </div>
            <Link
              to="/failures"
              className="text-[12px] font-medium text-accent hover:text-accent-hover inline-flex items-center gap-0.5 shrink-0"
            >
              View all <ArrowRight className="h-3 w-3" />
            </Link>
          </div>

          {distQ.isLoading ? (
            <div className="h-[270px] animate-pulse rounded bg-surface-subtle" />
          ) : failureChartData.length === 0 ? (
            <EmptyState title="No failures recorded" description="Failures appear automatically after running evaluations." />
          ) : (
            <div className="h-[270px] w-full min-w-0">
              <ResponsiveContainer width="100%" height={270} minWidth={0}>
                <BarChart
                  data={failureChartData}
                  layout="vertical"
                  margin={{ top: 4, right: 16, left: 8, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#E2E8F0" />
                  <XAxis type="number" tick={{ fontSize: 11, fill: "#526477" }} axisLine={false} tickLine={false} />
                  <YAxis
                    type="category"
                    dataKey="label"
                    width={142}
                    tick={{ fontSize: 11, fill: "#172B3A" }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    cursor={{ fill: "#F1F5F9" }}
                    formatter={(val: number) => [`${val} records`, "Count"]}
                  />
                  <Bar
                    dataKey="count"
                    fill="#172B3A"
                    radius={[0, 4, 4, 0]}
                    maxBarSize={22}
                    isAnimationActive={false}
                    className="cursor-pointer"
                    onClick={(entry) => {
                      const cat = (entry as unknown as { category?: string })?.category;
                      if (cat) navigate(`/failures?category=${encodeURIComponent(cat)}`);
                    }}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </section>
      </div>

      {/* Secondary area: Experiment Table + Activity & Blocked Regressions */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Experiment History Table */}
        <section className="xl:col-span-8 min-w-0">
          <div className="flex items-center justify-between mb-2.5">
            <h2 className="text-[15.5px] font-semibold text-ink">Recent Experiments</h2>
            <Link to="/experiments" className="text-[12.5px] font-medium text-accent hover:text-accent-hover inline-flex items-center gap-1">
              Full history <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
          {expsQ.isLoading ? (
            <TableSkeleton rows={5} cols={6} />
          ) : (expsQ.data || []).length === 0 ? (
            <EmptyState
              title="No experiments recorded"
              description="Run a retrieval or RAG evaluation to inspect reproducible runs here."
            />
          ) : (
            <div
              role="region"
              aria-label="Recent experiments table"
              tabIndex={0}
              className="overflow-x-auto rounded-md border border-line bg-surface ct-scroll"
            >
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-line bg-surface-subtle text-[11px] font-semibold uppercase tracking-wider text-ink-secondary">
                    <th scope="col" className="px-3 py-2.5">Experiment</th>
                    <th scope="col" className="px-3 py-2.5">Type</th>
                    <th scope="col" className="px-3 py-2.5 text-right">Quality</th>
                    <th scope="col" className="px-3 py-2.5 text-right">P95</th>
                    <th scope="col" className="px-3 py-2.5">Status</th>
                    <th scope="col" className="px-3 py-2.5 text-right hidden 2xl:table-cell">Executed</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line text-[12.5px]">
                  {(expsQ.data || []).slice(0, 8).map((exp) => {
                    const isIr = exp.experiment_kind === "retrieval";
                    const qLabel = isIr
                      ? `nDCG ${formatMetric(exp.metrics["ndcg@10"], 4)}`
                      : `Task ${formatPercent(exp.metrics["task_completion_rate"], 1)}`;
                    const p95 = isIr
                      ? (exp.metrics["p95_latency_ms"] as number | null | undefined)
                      : (exp.metrics["p95_total_latency_ms"] as number | null | undefined);
                    return (
                      <tr key={exp.run_id} className="hover:bg-canvas transition-colors">
                        <td className="px-3 py-2.5 max-w-[240px]">
                          <Link
                            to={`/experiments?run=${encodeURIComponent(exp.run_id)}`}
                            className="font-medium text-ink hover:text-accent block truncate"
                          >
                            {exp.name}
                          </Link>
                          <span className="font-mono text-[10.5px] text-ink-muted block truncate">
                            {exp.dataset_name} · {shortId(exp.run_id, 18)}
                          </span>
                        </td>
                        <td className="px-3 py-2.5">
                          <StatusBadge tone={isIr ? "neutral" : "accent"}>
                            {isIr ? "IR" : "RAG"}
                          </StatusBadge>
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-[12px] tabular-nums text-ink whitespace-nowrap">
                          {qLabel}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-[12px] tabular-nums text-ink-secondary whitespace-nowrap">
                          {formatMs(p95)}
                        </td>
                        <td className="px-3 py-2.5">
                          <StatusBadge tone={statusToneFor(exp.status)}>{formatLabel(exp.status)}</StatusBadge>
                        </td>
                        <td className="px-3 py-2.5 text-right text-[11.5px] text-ink-muted whitespace-nowrap hidden 2xl:table-cell">
                          {formatDateTime(exp.created_at)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>

        {/* Right column: Release Alerts & Activity */}
        <div className="xl:col-span-4 space-y-5 min-w-0">
          <section className="rounded-md border border-line bg-surface p-4">
            <div className="flex items-center justify-between mb-3">
              <h2 className="text-[14.5px] font-semibold text-ink inline-flex items-center gap-1.5">
                <ShieldAlert className="h-4 w-4 text-err" />
                Release-Blocking Regressions
              </h2>
              <Link to="/regressions" className="text-[12px] font-medium text-accent hover:text-accent-hover">
                Reports
              </Link>
            </div>
            {blockedRegs.length === 0 ? (
              <p className="text-[12.5px] text-ink-secondary">
                No release-blocking regression reports currently recorded.
              </p>
            ) : (
              <ul className="space-y-2.5">
                {blockedRegs.slice(0, 3).map((reg) => (
                  <li key={reg.report_id} className="rounded-sm border border-red-200 bg-err-subtle px-3 py-2 text-[12.5px]">
                    <div className="flex items-center justify-between gap-2">
                      <Link
                        to={`/regressions?id=${encodeURIComponent(reg.report_id)}`}
                        className="font-medium text-ink hover:text-accent truncate"
                      >
                        {reg.name}
                      </Link>
                      <StatusBadge tone="error">Blocked</StatusBadge>
                    </div>
                    <div className="mt-1 font-mono text-[11px] text-ink-secondary">
                      {reg.dataset_name} · {shortId(reg.report_id, 18)}
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </section>

          <section className="rounded-md border border-line bg-surface p-4">
            <h2 className="text-[14.5px] font-semibold text-ink mb-3">Recent Activity</h2>
            {activityQ.isLoading ? (
              <div className="space-y-2">
                {[1, 2, 3].map((i) => (
                  <div key={i} className="h-9 animate-pulse rounded bg-surface-subtle" />
                ))}
              </div>
            ) : (activityQ.data?.items || []).length === 0 ? (
              <p className="text-[12.5px] text-ink-secondary">No activity recorded yet.</p>
            ) : (
              <ul className="divide-y divide-line">
                {(activityQ.data?.items || []).slice(0, 6).map((item) => (
                  <li key={`${item.kind}-${item.id}`} className="py-2 flex items-start justify-between gap-2 text-[12.5px]">
                    <div className="min-w-0">
                      <div className="font-medium text-ink truncate">{item.title}</div>
                      <div className="font-mono text-[11px] text-ink-muted">{formatLabel(item.kind)} · {shortId(item.id, 18)}</div>
                    </div>
                    <StatusBadge tone={statusToneFor(item.status)} className="shrink-0">
                      {formatLabel(item.status)}
                    </StatusBadge>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </div>
      </div>

      <p className="mt-6 text-[11.5px] text-ink-muted">
        Research prototype disclaimer: BEIR NFCorpus scientific abstracts, authored synthetic clinical demos, and uploaded documents are strictly separated. Historical failure counts represent logged evaluation queries, not real patients.
      </p>
    </div>
  );
}

function MetricCell({
  label,
  value,
  meta,
  tooltip,
  monoMeta,
  highlight,
  className,
}: {
  label: string;
  value: string;
  meta: string;
  tooltip?: string;
  monoMeta?: boolean;
  highlight?: "warning";
  className?: string;
}) {
  return (
    <div className={`bg-surface px-4 py-3.5 min-w-0 ${className || ""}`}>
      <div className="flex items-center gap-1 text-[12px] font-medium text-ink-secondary">
        <span className="truncate">{label}</span>
        {tooltip && <InfoTooltip text={tooltip} />}
      </div>
      <div
        className={`mt-1.5 text-[26px] font-semibold tracking-[-0.02em] tabular-nums leading-none ${
          highlight === "warning" ? "text-warn" : "text-ink"
        }`}
      >
        {value}
      </div>
      <div className={`mt-1.5 text-[11.5px] text-ink-muted truncate ${monoMeta ? "font-mono" : ""}`}>
        {meta}
      </div>
    </div>
  );
}
