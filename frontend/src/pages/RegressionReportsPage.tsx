import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, Download, Plus, ShieldAlert } from "lucide-react";
import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { toast } from "sonner";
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
import { deltaPolarity, formatLabel, formatMetric, formatMs, formatShortDate } from "@/utils/format";

export default function RegressionReportsPage() {
  const queryClient = useQueryClient();
  const [searchParams] = useSearchParams();
  const [selectedId, setSelectedId] = useState<string | null>(searchParams.get("id"));
  const [showNew, setShowNew] = useState(false);
  const [baselineId, setBaselineId] = useState("");
  const [candidateId, setCandidateId] = useState("");
  const [checkName, setCheckName] = useState("");

  const regsQ = useQuery({ queryKey: ["regressions"], queryFn: () => api.listRegressions(50) });
  const expsQ = useQuery({ queryKey: ["experiments", "all"], queryFn: () => api.listExperiments({ kind: "all" }) });
  const detailQ = useQuery({
    queryKey: ["regression-detail", selectedId],
    queryFn: () => api.getRegression(selectedId!),
    enabled: Boolean(selectedId),
  });

  useEffect(() => {
    const idParam = searchParams.get("id");
    if (idParam) setSelectedId(idParam);
    else if (!selectedId && regsQ.data?.length) setSelectedId(regsQ.data[0].report_id);
  }, [searchParams, regsQ.data, selectedId]);

  const checkMut = useMutation({
    mutationFn: () =>
      api.checkRegression({
        baseline_run_id: baselineId,
        candidate_run_id: candidateId,
        name: checkName.trim() || undefined,
      }),
    onSuccess: (rep) => {
      toast.success(`Regression check saved: ${rep.release_decision.toUpperCase()}`);
      queryClient.invalidateQueries({ queryKey: ["regressions"] });
      queryClient.invalidateQueries({ queryKey: ["dashboard-summary"] });
      if (rep.report_id) setSelectedId(rep.report_id);
      setShowNew(false);
      setCheckName("");
    },
    onError: (err) => toast.error(err instanceof Error ? err.message : "Failed to run regression check."),
  });

  const rows = regsQ.data || [];
  const exps = expsQ.data || [];

  return (
    <div>
      <PageHeader
        title="Regression Reports"
        subtitle="Automated release gating comparing baseline vs candidate experiments. Confirmed unauthorized leaks or hard metric drops block releases."
        actions={
          <Button variant="primary" size="sm" onClick={() => setShowNew((v) => !v)}>
            <Plus className="h-3.5 w-3.5" />
            New regression check
          </Button>
        }
      />

      {showNew && (
        <section className="mb-5 rounded-md border border-line bg-surface p-4">
          <h2 className="text-[14.5px] font-semibold text-ink mb-3">Generate Regression Report</h2>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mb-3">
            <label className="text-[12px] font-medium text-ink-secondary">
              Baseline run
              <select
                value={baselineId}
                onChange={(e) => setBaselineId(e.target.value)}
                className="mt-1 h-9 w-full rounded-sm border border-line bg-canvas px-2 text-[12.5px] text-ink"
              >
                <option value="">Select baseline...</option>
                {exps.map((e) => (
                  <option key={e.run_id} value={e.run_id}>
                    [{e.experiment_kind.toUpperCase()}] {e.name}
                  </option>
                ))}
              </select>
            </label>
            <label className="text-[12px] font-medium text-ink-secondary">
              Candidate run
              <select
                value={candidateId}
                onChange={(e) => setCandidateId(e.target.value)}
                className="mt-1 h-9 w-full rounded-sm border border-line bg-canvas px-2 text-[12.5px] text-ink"
              >
                <option value="">Select candidate...</option>
                {exps.map((e) => (
                  <option key={e.run_id} value={e.run_id}>
                    [{e.experiment_kind.toUpperCase()}] {e.name}
                  </option>
                ))}
              </select>
            </label>
            <label className="text-[12px] font-medium text-ink-secondary">
              Report name (optional)
              <input
                value={checkName}
                onChange={(e) => setCheckName(e.target.value)}
                placeholder="e.g. Candidate release gate"
                className="mt-1 h-9 w-full rounded-sm border border-line bg-canvas px-2.5 text-[13px] text-ink"
              />
            </label>
          </div>
          <div className="flex justify-end gap-2">
            <Button variant="secondary" size="sm" onClick={() => setShowNew(false)}>Cancel</Button>
            <Button
              variant="primary"
              size="sm"
              disabled={!baselineId || !candidateId || checkMut.isPending}
              onClick={() => checkMut.mutate()}
            >
              {checkMut.isPending ? "Checking..." : "Run & persist check"}
            </Button>
          </div>
        </section>
      )}

      {regsQ.isError && (
        <ErrorBanner message={regsQ.error instanceof Error ? regsQ.error.message : "Could not load reports."} onRetry={() => regsQ.refetch()} className="mb-4" />
      )}

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        {/* Table */}
        <div className="xl:col-span-5 min-w-0">
          {regsQ.isLoading ? (
            <TableSkeleton rows={5} cols={4} />
          ) : rows.length === 0 ? (
            <EmptyState
              icon={<ShieldAlert className="h-7 w-7" />}
              title="No regression reports"
              description="Generate a regression check between two compatible experiments to monitor release quality."
            />
          ) : (
            <div className="rounded-md border border-line bg-surface overflow-x-auto ct-scroll">
              <table className="w-full text-left border-collapse text-[12.5px]">
                <thead className="bg-surface-subtle border-b border-line text-[11px] uppercase tracking-wider text-ink-secondary">
                  <tr>
                    <th scope="col" className="px-3.5 py-2.5">Report</th>
                    <th scope="col" className="px-3.5 py-2.5">Decision</th>
                    <th scope="col" className="px-3.5 py-2.5 text-right">Date</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line">
                  {rows.map((r) => (
                    <tr
                      key={r.report_id}
                      onClick={() => setSelectedId(r.report_id)}
                      className={`cursor-pointer transition-colors ${
                        r.report_id === selectedId ? "bg-accent-subtle/60" : "hover:bg-canvas"
                      }`}
                    >
                      <td className="px-3.5 py-2.5 max-w-[260px]">
                        <div className="font-medium text-ink truncate">{r.name}</div>
                        <div className="font-mono text-[11px] text-ink-muted">
                          {r.dataset_name} · {r.report_id}
                        </div>
                      </td>
                      <td className="px-3.5 py-2.5">
                        <StatusBadge tone={statusToneFor(r.release_decision)}>
                          {formatLabel(r.release_decision)}
                        </StatusBadge>
                      </td>
                      <td className="px-3.5 py-2.5 text-right text-[11.5px] text-ink-muted whitespace-nowrap">
                        {formatShortDate(r.created_at)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Detail */}
        <section className="xl:col-span-7 rounded-md border border-line bg-surface p-5 min-w-0">
          {!selectedId ? (
            <EmptyState title="Select a regression report" description="Pick a report from the table to inspect metric deltas and threshold alerts." />
          ) : detailQ.isLoading || !detailQ.data ? (
            <TableSkeleton rows={5} cols={4} />
          ) : (
            <div className="space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-line pb-3">
                <div>
                  <h2 className="text-[16px] font-semibold text-ink">{detailQ.data.name}</h2>
                  <div className="font-mono text-[11.5px] text-ink-muted mt-1">
                    {detailQ.data.baseline_run_id} → {detailQ.data.candidate_run_id}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <StatusBadge tone={statusToneFor(detailQ.data.release_decision)}>
                    {formatLabel(detailQ.data.release_decision)}
                  </StatusBadge>
                  {(["json", "csv", "markdown"] as const).map((fmt) => (
                    <a
                      key={fmt}
                      href={api.exportUrl(detailQ.data.report_id, fmt, false)}
                      className="inline-flex h-7 items-center gap-1 rounded-sm border border-line bg-canvas px-2 text-[11.5px] text-ink-secondary hover:text-ink"
                    >
                      <Download className="h-3 w-3" /> {fmt.toUpperCase()}
                    </a>
                  ))}
                </div>
              </div>

              {/* Alerts */}
              {detailQ.data.report.regression_alerts.length > 0 && (
                <div className="rounded-sm border border-red-200 bg-err-subtle px-3.5 py-2.5 text-[12.5px] text-err">
                  <div className="font-semibold inline-flex items-center gap-1.5 mb-1">
                    <AlertTriangle className="h-4 w-4" /> Threshold Violations
                  </div>
                  <ul className="list-disc pl-5 space-y-0.5">
                    {detailQ.data.report.regression_alerts.map((a, i) => (
                      <li key={i}>{a}</li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Measurement definition change notice */}
              {(detailQ.data.report.comparison_notes || []).length > 0 && (
                <div className="rounded-sm border border-amber-200 bg-warn-subtle px-3.5 py-2.5 text-[12px] text-warn">
                  {(detailQ.data.report.comparison_notes || []).map((n, i) => (
                    <p key={i}>{n}</p>
                  ))}
                </div>
              )}

              {/* Metric Delta Table */}
              <div className="overflow-x-auto ct-scroll rounded-sm border border-line">
                <table className="w-full min-w-[460px] text-left border-collapse text-[12.5px]">
                  <thead className="bg-surface-subtle border-b border-line text-[11px] uppercase tracking-wider text-ink-secondary">
                    <tr>
                      <th scope="col" className="px-3 py-2">Metric</th>
                      <th scope="col" className="px-3 py-2 text-right">Baseline</th>
                      <th scope="col" className="px-3 py-2 text-right">Candidate</th>
                      <th scope="col" className="px-3 py-2 text-right">Delta</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line font-mono tabular-nums">
                    {Object.entries(detailQ.data.report.metric_deltas || {}).map(([k, d]) => {
                      const pol = deltaPolarity(k, d.abs_diff);
                      const col = pol === "positive" ? "text-ok" : pol === "negative" ? "text-err" : "text-ink-muted";
                      return (
                        <tr key={k}>
                          <td className="px-3 py-2 text-ink-secondary">{k}</td>
                          <td className="px-3 py-2 text-right text-ink">{k.includes("_ms") ? formatMs(d.baseline) : formatMetric(d.baseline, 4)}</td>
                          <td className="px-3 py-2 text-right text-ink">{k.includes("_ms") ? formatMs(d.candidate) : formatMetric(d.candidate, 4)}</td>
                          <td className={`px-3 py-2 text-right font-semibold ${col}`}>
                            {d.abs_diff > 0 ? `+${d.abs_diff.toFixed(k.includes("_ms") ? 1 : 4)}` : d.abs_diff.toFixed(k.includes("_ms") ? 1 : 4)}
                            {k.includes("_ms") ? " ms" : ""}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {detailQ.data.report.query_summary && (
                <div className="flex flex-wrap gap-2 text-[11.5px] font-mono">
                  {Object.entries(detailQ.data.report.query_summary).map(([k, v]) => (
                    <span key={k} className="rounded border border-line bg-canvas px-2 py-1 text-ink">
                      {formatLabel(k)}: <strong>{v}</strong>
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
