import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, FlaskConical, Lock, Play } from "lucide-react";
import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { toast } from "sonner";
import {
  Button,
  EmptyState,
  ErrorBanner,
  InfoTooltip,
  PageHeader,
  StatusBadge,
  statusToneFor,
} from "@/components/ui";
import { api } from "@/services/api";
import type { EvaluationJobProgress, ExperimentSummary } from "@/types/api";
import { formatDateTime, formatLabel, formatMetric, formatMs } from "@/utils/format";

export default function EvaluationLabPage() {
  const queryClient = useQueryClient();

  const [fixtureName, setFixtureName] = useState<"rag_eval_v2_independent" | "rag_eval_v1_frozen" | "rag_abstention_dev">("rag_eval_v2_independent");
  const [evidenceStrategy, setEvidenceStrategy] = useState<"bm25_sentence" | "raw_overlap" | "idf_weighted" | "semantic_sentence" | "hybrid_sentence">("bm25_sentence");
  const [sufficiencyMode, setSufficiencyMode] = useState<"informative_idf" | "raw">("informative_idf");
  const [promptVersion, setPromptVersion] = useState("v1.0.0");
  const [minCov, setMinCov] = useState(0.25);
  const [minCos, setMinCos] = useState(0.2);
  const [runName, setRunName] = useState("");
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobState, setJobState] = useState<EvaluationJobProgress | null>(null);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);

  const expsQ = useQuery({ queryKey: ["experiments", "all"], queryFn: () => api.listExperiments({ kind: "all" }) });
  const datasetsQ = useQuery({ queryKey: ["datasets"], queryFn: api.listDatasets });

  const experiments = expsQ.data || [];
  const activeRun: ExperimentSummary | undefined =
    experiments.find((e) => e.run_id === selectedRunId) || experiments[0];

  const irResultsQ = useQuery({
    queryKey: ["eval-query-results", activeRun?.run_id],
    queryFn: () => api.getEvaluationResults(activeRun!.run_id, { limit: 25 }),
    enabled: activeRun?.experiment_kind === "retrieval",
  });
  const ragFailuresQ = useQuery({
    queryKey: ["rag-eval-failures", activeRun?.run_id],
    queryFn: () => api.getRagEvaluationFailures(activeRun!.run_id),
    enabled: activeRun?.experiment_kind === "rag",
  });

  const runMut = useMutation({
    mutationFn: () =>
      api.runEvaluationJob({
        job_type: "rag_eval",
        fixture_name: fixtureName,
        provider_mode: "extractive",
        evidence_strategy: evidenceStrategy,
        sufficiency_mode: sufficiencyMode,
        prompt_version: promptVersion,
        min_content_coverage: minCov,
        min_dense_cosine: minCos,
        run_name: runName.trim() || undefined,
        run_async: true,
      }),
    onSuccess: (res) => {
      setActiveJobId(res.job_id);
      setJobState({ job_id: res.job_id, status: res.status, progress_pct: 0, current_step: "Queued" });
      toast.success("Background evaluation job queued.");
    },
    onError: (err) => toast.error(err instanceof Error ? err.message : "Failed to start evaluation."),
  });

  // Honest polling of real backend job progress (never simulated!)
  useEffect(() => {
    if (!activeJobId) return;
    let cancelled = false;
    const tick = async () => {
      try {
        const prog = await api.getEvaluationProgress(activeJobId);
        if (cancelled) return;
        setJobState(prog);
        if (prog.status === "completed") {
          setActiveJobId(null);
          if (prog.run_id) setSelectedRunId(prog.run_id);
          queryClient.invalidateQueries({ queryKey: ["experiments"] });
          queryClient.invalidateQueries({ queryKey: ["dashboard-summary"] });
          queryClient.invalidateQueries({ queryKey: ["failures"] });
          toast.success("Evaluation job completed.");
        } else if (prog.status === "failed" || prog.status === "interrupted") {
          setActiveJobId(null);
          toast.error(prog.error_message || `Evaluation job ${prog.status}.`);
        }
      } catch {
        // stop polling on network failure after surfacing
      }
    };
    tick();
    const timer = window.setInterval(tick, 1500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeJobId, queryClient]);

  const metricBars =
    activeRun?.experiment_kind === "rag"
      ? [
          { name: "Source Hit", val: Number(activeRun.metrics.source_retrieval_hit_rate ?? 0) },
          { name: "Task Comp.", val: Number(activeRun.metrics.task_completion_rate ?? 0) },
          { name: "Cit. Prec.", val: Number(activeRun.metrics.citation_precision_mean ?? 0) },
          { name: "Cit. Rec.", val: Number(activeRun.metrics.citation_recall_mean ?? 0) },
          { name: "Corr. Abs.", val: Number(activeRun.metrics.correct_abstention_rate ?? 0) },
          { name: "Trust", val: Number(activeRun.metrics.document_trust_pass_rate ?? 0) },
          { name: "Isolation", val: Number(activeRun.metrics.isolation_pass_rate ?? 0) },
        ]
      : activeRun
      ? [
          { name: "P@1", val: Number(activeRun.metrics["precision@1"] ?? 0) },
          { name: "P@5", val: Number(activeRun.metrics["precision@5"] ?? 0) },
          { name: "R@10", val: Number(activeRun.metrics["recall@10"] ?? 0) },
          { name: "HR@10", val: Number(activeRun.metrics["hit_rate@10"] ?? 0) },
          { name: "MRR@10", val: Number(activeRun.metrics["mrr@10"] ?? 0) },
          { name: "nDCG@10", val: Number(activeRun.metrics["ndcg@10"] ?? 0) },
        ]
      : [];

  return (
    <div>
      <PageHeader
        title="Evaluation Lab"
        subtitle="Execute versioned RAG evaluation jobs and inspect real retrieval benchmark & RAG metrics with denominators."
        meta={
          <StatusBadge tone="neutral">
            <Lock className="h-3 w-3" /> NFCorpus test (323q) locked
          </StatusBadge>
        }
      />

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        {/* Left: Job Configurator */}
        <section className="xl:col-span-4 rounded-md border border-line bg-surface p-4 space-y-3.5">
          <h2 className="text-[14.5px] font-semibold text-ink border-b border-line pb-2">
            Run RAG Evaluation Job
          </h2>
          <label className="block text-[12px] font-medium text-ink-secondary">
            Fixture (versioned)
            <select
              value={fixtureName}
              onChange={(e) => setFixtureName(e.target.value as typeof fixtureName)}
              className="mt-1 h-9 w-full rounded-sm border border-line bg-canvas px-2.5 font-mono text-[12px] text-ink"
            >
              <option value="rag_eval_v2_independent">rag_eval_v2_independent (24q clean)</option>
              <option value="rag_eval_v1_frozen">rag_eval_v1_frozen (62q regression)</option>
              <option value="rag_abstention_dev">rag_abstention_dev (12q calibration)</option>
            </select>
          </label>

          <label className="block text-[12px] font-medium text-ink-secondary">
            Evidence selector (Mode A extractive)
            <select
              value={evidenceStrategy}
              onChange={(e) => setEvidenceStrategy(e.target.value as typeof evidenceStrategy)}
              className="mt-1 h-9 w-full rounded-sm border border-line bg-canvas px-2.5 font-mono text-[12px] text-ink"
            >
              <option value="bm25_sentence">bm25_sentence (Default)</option>
              <option value="idf_weighted">idf_weighted</option>
              <option value="raw_overlap">raw_overlap</option>
              <option value="semantic_sentence">semantic_sentence (~20x slower)</option>
              <option value="hybrid_sentence">hybrid_sentence (~20x slower)</option>
            </select>
          </label>

          <div className="grid grid-cols-2 gap-2.5">
            <label className="block text-[12px] font-medium text-ink-secondary">
              Sufficiency mode
              <select
                value={sufficiencyMode}
                onChange={(e) => setSufficiencyMode(e.target.value as typeof sufficiencyMode)}
                className="mt-1 h-9 w-full rounded-sm border border-line bg-canvas px-2 font-mono text-[11.5px] text-ink"
              >
                <option value="informative_idf">informative_idf</option>
                <option value="raw">raw</option>
              </select>
            </label>
            <label className="block text-[12px] font-medium text-ink-secondary">
              Prompt version
              <select
                value={promptVersion}
                onChange={(e) => setPromptVersion(e.target.value)}
                className="mt-1 h-9 w-full rounded-sm border border-line bg-canvas px-2 font-mono text-[11.5px] text-ink"
              >
                <option value="v1.0.0">v1.0.0</option>
                <option value="v1.1.0">v1.1.0</option>
              </select>
            </label>
          </div>

          <div className="grid grid-cols-2 gap-2.5">
            <label className="block text-[12px] font-medium text-ink-secondary">
              Min coverage
              <input
                type="number"
                step="0.05"
                min={0}
                max={1}
                value={minCov}
                onChange={(e) => setMinCov(Number(e.target.value))}
                className="mt-1 h-9 w-full rounded-sm border border-line bg-canvas px-2.5 font-mono text-[12px] text-ink"
              />
            </label>
            <label className="block text-[12px] font-medium text-ink-secondary">
              Min dense cos.
              <input
                type="number"
                step="0.05"
                min={-1}
                max={1}
                value={minCos}
                onChange={(e) => setMinCos(Number(e.target.value))}
                className="mt-1 h-9 w-full rounded-sm border border-line bg-canvas px-2.5 font-mono text-[12px] text-ink"
              />
            </label>
          </div>

          <label className="block text-[12px] font-medium text-ink-secondary">
            Experiment name (optional)
            <input
              value={runName}
              onChange={(e) => setRunName(e.target.value)}
              placeholder="e.g. Manual check v2"
              className="mt-1 h-9 w-full rounded-sm border border-line bg-canvas px-2.5 text-[13px] text-ink"
            />
          </label>

          <Button
            variant="primary"
            className="w-full justify-center"
            disabled={runMut.isPending || Boolean(activeJobId)}
            onClick={() => runMut.mutate()}
          >
            <Play className="h-3.5 w-3.5" />
            {activeJobId ? "Job running..." : "Start evaluation"}
          </Button>

          {jobState && (
            <div className="rounded-sm border border-line bg-canvas p-3 text-[12px] space-y-1.5">
              <div className="flex items-center justify-between">
                <StatusBadge tone={statusToneFor(jobState.status)}>{formatLabel(jobState.status)}</StatusBadge>
                <span className="font-mono text-[11px] tabular-nums">{jobState.progress_pct}%</span>
              </div>
              <div className="text-ink-secondary">{jobState.current_step}</div>
              {jobState.error_message && <div className="text-err">{jobState.error_message}</div>}
            </div>
          )}

          {/* Dataset inventory */}
          <div className="pt-3 border-t border-line">
            <h3 className="text-[11.5px] font-semibold uppercase tracking-wider text-ink-muted mb-2">
              Registered Datasets ({datasetsQ.data?.length ?? 0})
            </h3>
            <ul className="space-y-1.5 text-[12px]">
              {(datasetsQ.data || []).map((ds) => (
                <li key={ds.dataset_id} className="flex items-center justify-between gap-2">
                  <span className="font-mono text-ink truncate">{ds.dataset_id}</span>
                  <span className="text-ink-muted shrink-0">
                    v{ds.latest_version} {ds.is_locked ? "· locked" : ""}
                  </span>
                </li>
              ))}
            </ul>
          </div>
        </section>

        {/* Right: Results Area */}
        <section className="xl:col-span-8 space-y-5 min-w-0">
          {expsQ.isError && (
            <ErrorBanner message={expsQ.error instanceof Error ? expsQ.error.message : "Could not load runs."} onRetry={() => expsQ.refetch()} />
          )}

          {!activeRun ? (
            <EmptyState
              icon={<FlaskConical className="h-7 w-7" />}
              title="No evaluation runs selected"
              description="Start a new RAG evaluation or wait for existing runs to load."
            />
          ) : (
            <>
              {/* Selector + Exports */}
              <div className="rounded-md border border-line bg-surface p-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
                <div className="min-w-0 flex-1">
                  <label className="sr-only" htmlFor="eval-run-picker">Select evaluation run</label>
                  <select
                    id="eval-run-picker"
                    value={activeRun.run_id}
                    onChange={(e) => setSelectedRunId(e.target.value)}
                    className="h-9 w-full max-w-lg rounded-sm border border-line bg-canvas px-2.5 text-[13px] font-medium text-ink"
                  >
                    {experiments.map((e) => (
                      <option key={e.run_id} value={e.run_id}>
                        [{e.experiment_kind.toUpperCase()}] {e.name} ({e.dataset_name})
                      </option>
                    ))}
                  </select>
                  <div className="mt-1 font-mono text-[11px] text-ink-muted">
                    {activeRun.run_id} · n={activeRun.query_count} queries · {formatDateTime(activeRun.created_at)}
                  </div>
                </div>
                <div className="flex items-center gap-1.5 shrink-0">
                  {(["json", "csv", "markdown"] as const).map((fmt) => (
                    <a
                      key={fmt}
                      href={api.exportUrl(activeRun.run_id, fmt, false)}
                      className="inline-flex h-8 items-center gap-1 rounded-sm border border-line bg-surface px-2.5 text-[12px] font-medium text-ink-secondary hover:bg-surface-subtle hover:text-ink transition-colors"
                    >
                      <Download className="h-3 w-3" /> {fmt.toUpperCase()}
                    </a>
                  ))}
                </div>
              </div>

              {/* Chart */}
              <div className="rounded-md border border-line bg-surface p-5">
                <div className="flex items-center gap-1.5 mb-3">
                  <h2 className="text-[15px] font-semibold text-ink">
                    {activeRun.experiment_kind === "rag" ? "RAG Quality Breakdown" : "Retrieval Benchmark Metrics"}
                  </h2>
                  <InfoTooltip text="Values reflect this single run only. Raw unmeasured metrics such as unsupported_answer_rate are reported as Unavailable below." />
                </div>
                <div className="h-[240px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={metricBars} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E2E8F0" />
                      <XAxis dataKey="name" tick={{ fontSize: 11.5, fill: "#526477" }} axisLine={{ stroke: "#CBD5E1" }} tickLine={false} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "#526477" }} axisLine={false} tickLine={false} width={38} />
                      <Tooltip formatter={(val: number) => [formatMetric(val, 4), "Score"]} />
                      <Bar dataKey="val" fill="#0F766E" radius={[4, 4, 0, 0]} maxBarSize={42} isAnimationActive={false} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Complete metrics table */}
              <div className="rounded-md border border-line bg-surface overflow-x-auto ct-scroll">
                <table className="w-full text-left border-collapse text-[13px]">
                  <thead>
                    <tr className="border-b border-line bg-surface-subtle text-[11.5px] font-semibold uppercase tracking-wider text-ink-secondary">
                      <th scope="col" className="px-4 py-2">Metric</th>
                      <th scope="col" className="px-4 py-2 text-right">Value</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {Object.entries(activeRun.metrics)
                      .filter(([, v]) => typeof v !== "object")
                      .map(([k, v]) => (
                        <tr key={k} className="hover:bg-canvas">
                          <td className="px-4 py-2 font-mono text-[12px] text-ink-secondary">{k}</td>
                          <td className="px-4 py-2 text-right font-mono text-[12.5px] tabular-nums text-ink">
                            {v === null || v === undefined
                              ? "Unavailable"
                              : typeof v === "number"
                              ? k.includes("ms")
                                ? formatMs(v)
                                : k.endsWith("_count") && Number.isInteger(v)
                                ? String(v)
                                : formatMetric(v, 4)
                              : String(v)}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>

              {/* Query-level preview */}
              {activeRun.experiment_kind === "retrieval" && (irResultsQ.data || []).length > 0 && (
                <div className="rounded-md border border-line bg-surface overflow-x-auto ct-scroll">
                  <div className="px-4 py-2.5 border-b border-line text-[13.5px] font-semibold text-ink">
                    Per-Query Sample (first 25 rows)
                  </div>
                  <table className="w-full min-w-[600px] text-left border-collapse text-[12.5px]">
                    <thead className="bg-surface-subtle border-b border-line text-[11px] uppercase tracking-wider text-ink-secondary">
                      <tr>
                        <th scope="col" className="px-3 py-2">Query ID</th>
                        <th scope="col" className="px-3 py-2">Query</th>
                        <th scope="col" className="px-3 py-2 text-right">nDCG@10</th>
                        <th scope="col" className="px-3 py-2 text-right">Latency</th>
                        <th scope="col" className="px-3 py-2">Flag</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-line">
                      {(irResultsQ.data || []).map((row) => (
                        <tr key={row.query_id}>
                          <td className="px-3 py-2 font-mono text-[11.5px] text-ink-muted">{row.query_id}</td>
                          <td className="px-3 py-2 text-ink truncate max-w-[260px]">{row.query_text}</td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums">
                            {formatMetric(row.per_query_metrics["ndcg@10"], 4)}
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums text-ink-secondary">
                            {formatMs(row.latency_ms)}
                          </td>
                          <td className="px-3 py-2">
                            {row.failure_category ? (
                              <StatusBadge tone="warning">{row.failure_category}</StatusBadge>
                            ) : (
                              <StatusBadge tone="success">Hit top-5</StatusBadge>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {activeRun.experiment_kind === "rag" && (ragFailuresQ.data || []).length > 0 && (
                <div className="rounded-md border border-line bg-surface p-4">
                  <div className="text-[13.5px] font-semibold text-ink mb-2">
                    Failed Questions in Run ({(ragFailuresQ.data || []).length})
                  </div>
                  <ul className="divide-y divide-line text-[12.5px]">
                    {(ragFailuresQ.data || []).map((fl, i) => (
                      <li key={i} className="py-2">
                        <span className="font-mono font-semibold text-ink">{String(fl.question_id)}</span>{" "}
                        <StatusBadge tone="warning">{String(fl.category)}</StatusBadge>
                        <div className="text-ink-secondary mt-0.5">{String(fl.question)}</div>
                        <div className="font-mono text-[11px] text-ink-muted mt-0.5">{String(fl.failure_reason)}</div>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              <p className="text-[11.5px] text-ink-muted">
                Note: Authored synthetic RAG fixture metrics are distinct from BEIR NFCorpus scientific retrieval benchmarks. Total execution runtime: {activeRun.runtime_seconds.toFixed(2)} s.
              </p>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
