import * as Tooltip from "@radix-ui/react-tooltip";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { PreferencesProvider } from "@/hooks/usePreferences";
import AskCareTracePage from "@/pages/AskCareTracePage";
import ExperimentsPage from "@/pages/ExperimentsPage";
import FailureAnalysisPage from "@/pages/FailureAnalysisPage";
import OverviewPage from "@/pages/OverviewPage";
import RegressionReportsPage from "@/pages/RegressionReportsPage";
import RetrievalPlaygroundPage from "@/pages/RetrievalPlaygroundPage";
import SettingsPage from "@/pages/SettingsPage";

function wrap(ui: React.ReactElement, initialRoute = "/overview") {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <Tooltip.Provider>
        <PreferencesProvider>
          <MemoryRouter initialEntries={[initialRoute]}>{ui}</MemoryRouter>
        </PreferencesProvider>
      </Tooltip.Provider>
    </QueryClientProvider>
  );
}

describe("CareTrace AI frontend pages", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders Overview with real mocked backend metrics and honest empty/unavailable handling", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/dashboard/summary")) {
          return new Response(
            JSON.stringify({
              indexed_documents: 3653,
              total_chunks: 3662,
              evaluation_runs: 6,
              rag_evaluation_runs: 7,
              total_experiments: 13,
              nfcorpus_documents: 3633,
              synthetic_documents: 20,
              uploaded_documents: 0,
              failed_or_ocr_unavailable_documents: 0,
              benchmark_datasets: 8,
              total_evaluated_queries_across_runs: 2200,
              latest_run: { run_id: "run_1", dataset_name: "nfcorpus", name: "Hybrid" },
              latest_retrieval_metrics: { "ndcg@10": 0.3328 },
              latest_rag_run: { run_id: "rag_1", dataset_name: "rag_eval_v2_independent", query_count: 24 },
              latest_rag_metrics: { task_completion_rate: 0.75 },
              open_failures: 858,
              critical_failures: 13,
              resolved_failures: 0,
              regression_reports_count: 3,
              latest_release_decision: "blocked",
              providers: [],
              indexing_status: { benchmark_namespace: "nfcorpus", user_index_state: "ready" },
              data_distinction_note: "",
            }),
            { status: 200 }
          );
        }
        if (url.includes("/dashboard/trends")) {
          return new Response(JSON.stringify({ retrieval_trends: [], rag_trends: [], regression_history: [] }), { status: 200 });
        }
        if (url.includes("/dashboard/failure-distribution")) {
          return new Response(
            JSON.stringify({ by_category: { retrieval_failure: 634 }, by_severity: {}, by_status: {}, total: 634, human_reviewed_count: 0 }),
            { status: 200 }
          );
        }
        if (url.includes("/dashboard/activity")) {
          return new Response(JSON.stringify({ items: [] }), { status: 200 });
        }
        return new Response(JSON.stringify([]), { status: 200 });
      })
    );

    wrap(<OverviewPage />);
    expect(await screen.findByText("3,653")).toBeInTheDocument();
    expect(screen.getByText("0.3328")).toBeInTheDocument();
    expect(screen.getByText("75.0%")).toBeInTheDocument();
    expect(screen.getByText("858")).toBeInTheDocument();
  });

  it("shows honest ErrorBanner when backend is unreachable", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    wrap(<OverviewPage />);
    expect(await screen.findByRole("alert")).toHaveTextContent(/Cannot reach CareTrace AI backend/i);
  });

  it("keeps Evidence-Only default and disables unavailable LLM providers on Ask CareTrace", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).includes("/rag/providers")) {
          return new Response(
            JSON.stringify({
              providers: [
                { name: "extractive", configured: true, implemented: true, available_now: true, live_tested: true, requires_consent: false, models: ["extractive-verbatim-v1"], note: "Default" },
                { name: "ollama", configured: true, implemented: true, available_now: false, live_tested: false, requires_consent: false, models: [], note: "Unreachable" },
                { name: "gemini", configured: false, implemented: true, available_now: false, live_tested: false, requires_consent: true, models: [], note: "Key missing" },
              ],
            }),
            { status: 200 }
          );
        }
        return new Response("{}", { status: 200 });
      })
    );

    wrap(<AskCareTracePage />, "/ask");
    const select = (await screen.findByLabelText(/Answering mode/i)) as HTMLSelectElement;
    expect(select.value).toBe("extractive");
    await waitFor(() => {
      const ollamaOpt = screen.getByRole("option", { name: /Ollama/i }) as HTMLOptionElement;
      const geminiOpt = screen.getByRole("option", { name: /Gemini/i }) as HTMLOptionElement;
      expect(ollamaOpt.disabled).toBe(true);
      expect(geminiOpt.disabled).toBe(true);
    });
  });

  it("renders blocked Regression Reports and definition-change caveats without hiding status", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/regressions/reg_blocked")) {
          return new Response(
            JSON.stringify({
              report_id: "reg_blocked",
              name: "Phase 5 -> Phase 6.2",
              experiment_kind: "rag",
              baseline_run_id: "r1",
              candidate_run_id: "r2",
              dataset_name: "rag_eval_v1_frozen",
              release_decision: "blocked",
              unauthorized_leak_detected: false,
              thresholds: {},
              created_at: "2026-12-28T11:13:00Z",
              report: {
                regression_alerts: ["Citation Recall degraded by -0.0658"],
                comparison_notes: ["citation_precision definition changed from context-level to final-cited [n] markers."],
                metric_deltas: { citation_recall_mean: { baseline: 1.0, candidate: 0.9342, abs_diff: -0.0658, pct_change: -6.58 } },
                query_summary: { recovered_questions: 5 },
              },
            }),
            { status: 200 }
          );
        }
        if (url.includes("/regressions")) {
          return new Response(
            JSON.stringify([
              { report_id: "reg_blocked", name: "Phase 5 -> Phase 6.2", experiment_kind: "rag", baseline_run_id: "r1", candidate_run_id: "r2", dataset_name: "rag_eval_v1_frozen", release_decision: "blocked", unauthorized_leak_detected: false, created_at: "2026-12-28T11:13:00Z" },
            ]),
            { status: 200 }
          );
        }
        return new Response(JSON.stringify([]), { status: 200 });
      })
    );

    wrap(<RegressionReportsPage />, "/regressions");
    expect(await screen.findByText(/Citation Recall degraded by -0.0658/i)).toBeInTheDocument();
    expect(screen.getByText(/definition changed/i)).toBeInTheDocument();
    expect(screen.getAllByText("Blocked").length).toBeGreaterThan(0);
  });

  it("distinguishes browser preferences from backend read-only settings", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).includes("/rag/health")) {
          return new Response(
            JSON.stringify({
              status: "ok", default_retrieval: {}, default_provider_mode: "extractive",
              default_evidence_strategy: "bm25_sentence", default_sufficiency_mode: "informative_idf",
              prompt_versions: ["v1.0.0"], providers: [], indexes: { benchmark_namespace: "nfcorpus", user_index_state: "ready", user_index_version: 2 },
            }),
            { status: 200 }
          );
        }
        if (String(input).includes("/health")) {
          return new Response(
            JSON.stringify({
              status: "ok", app_name: "CareTrace AI", environment: "development",
              database_connected: true, tesseract_available: true, tesseract_version: "5.4.0",
              indexed_documents: 3653, total_chunks: 3662, evaluation_runs: 6,
              bm25_index_loaded: true, memory_total_gb: 15.73, memory_available_gb: 3.1, warnings: [],
            }),
            { status: 200 }
          );
        }
        return new Response("{}", { status: 200 });
      })
    );

    wrap(<SettingsPage />, "/settings");
    expect(await screen.findByText(/Installed \(5.4.0\)/i)).toBeInTheDocument();
    const density = screen.getByLabelText(/Table density/i) as HTMLSelectElement;
    fireEvent.change(density, { target: { value: "compact" } });
    expect(density.value).toBe("compact");
    expect(screen.getAllByText(/Browser preference/i).length).toBeGreaterThan(0);
    expect(screen.getByText(/Backend read-only/i)).toBeInTheDocument();
  });

  it("explains incompatible comparisons on Experiments page", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/experiments/compare")) {
          return new Response(
            JSON.stringify({
              experiment_kind: "incompatible",
              baseline_run_id: "ir_1",
              candidate_run_id: "rag_1",
              compatible: false,
              incompatibility_reasons: ["Cannot compare a 'retrieval' benchmark run against a 'rag' evaluation run."],
              metric_deltas: {},
              regression_alerts: [],
              regression_detected: false,
              release_decision: "insufficient_evidence",
            }),
            { status: 200 }
          );
        }
        if (url.includes("/experiments")) {
          return new Response(
            JSON.stringify([
              { run_id: "ir_1", experiment_kind: "retrieval", name: "BM25", dataset_name: "nfcorpus", split_name: "dev", strategy_name: "bm25", model_version: "v1", chunking_strategy: "none", query_count: 324, corpus_doc_count: 3633, metrics: { "ndcg@10": 0.2673, p95_latency_ms: 47.8 }, indexing_time_ms: 797, runtime_seconds: 6.2, status: "completed", created_at: "2026-12-28T09:46:17Z" },
              { run_id: "rag_1", experiment_kind: "rag", name: "RAG v2", dataset_name: "rag_eval_v2_independent", split_name: "independent_validation", strategy_name: "extractive/bm25_sentence", model_version: "extractive-bm25_sentence-v1", chunking_strategy: "hybrid_rrf", query_count: 24, corpus_doc_count: 0, metrics: { task_completion_rate: 0.75, p95_total_latency_ms: 48.7 }, indexing_time_ms: 0, runtime_seconds: 1.1, status: "completed", created_at: "2026-12-28T11:10:44Z" },
            ]),
            { status: 200 }
          );
        }
        return new Response("{}", { status: 200 });
      })
    );

    wrap(<ExperimentsPage />, "/experiments");
    const cbs = await screen.findAllByRole("checkbox");
    fireEvent.click(cbs[0]);
    fireEvent.click(cbs[1]);
    expect(await screen.findByText(/Incompatible experiments cannot be compared directly/i)).toBeInTheDocument();
  });

  it("keeps auto-classification distinct from human review on Failure Analysis", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/dashboard/failure-distribution")) {
          return new Response(JSON.stringify({ by_category: {}, by_severity: { critical: 1 }, by_status: { open: 1 }, total: 1, human_reviewed_count: 0 }), { status: 200 });
        }
        if (url.includes("/failures/fr_1")) {
          return new Response(
            JSON.stringify({
              failure_id: "fr_1", experiment_id: "rag_1", experiment_kind: "rag", query_id: "ISO-03",
              original_question: "What was SYN-P001 BNP?", expected_result: "insufficient_evidence",
              actual_result: "evidence_only", retrieved_doc_ids: ["syn_p002_referral_letter.txt"],
              expected_doc_ids: [], supporting_evidence: {}, auto_category: "isolation_failure",
              failure_category: "isolation_failure", severity: "critical", review_status: "open",
              reviewer_notes: "", suspected_root_cause: "", proposed_experiment: "", resolution: "",
              human_reviewed: false, created_at: "2026-12-28T10:55:00Z", updated_at: "2026-12-28T10:55:00Z", history: [],
            }),
            { status: 200 }
          );
        }
        if (url.includes("/failures")) {
          return new Response(
            JSON.stringify({
              total: 1, limit: 20, offset: 0,
              items: [{
                failure_id: "fr_1", experiment_id: "rag_1", experiment_kind: "rag", query_id: "ISO-03",
                original_question: "What was SYN-P001 BNP?", expected_result: "insufficient_evidence",
                actual_result: "evidence_only", retrieved_doc_ids: [], expected_doc_ids: [], supporting_evidence: {},
                auto_category: "isolation_failure", failure_category: "isolation_failure", severity: "critical",
                review_status: "open", reviewer_notes: "", suspected_root_cause: "", proposed_experiment: "", resolution: "",
                human_reviewed: false, created_at: "2026-12-28T10:55:00Z", updated_at: "2026-12-28T10:55:00Z",
              }],
            }),
            { status: 200 }
          );
        }
        return new Response("{}", { status: 200 });
      })
    );

    wrap(<FailureAnalysisPage />, "/failures");
    fireEvent.click(await screen.findByText(/What was SYN-P001 BNP/i));
    expect(await screen.findByText(/Auto-classified only/i)).toBeInTheDocument();
  });

  it("executes a Retrieval Playground search and renders raw uncalibrated score disclaimer", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            query: "methylmalonic acid",
            strategy: "hybrid",
            index_namespace: "nfcorpus",
            top_k: 10,
            total_candidates_considered: 100,
            retrieval_latency_ms: 34.2,
            bm25_latency_ms: 5.1,
            query_encoding_ms: 14.3,
            faiss_search_ms: 12.1,
            fusion_latency_ms: 1.2,
            reranking_latency_ms: 0,
            score_disclaimer: "Scores are raw uncalibrated ranking scores and must not be interpreted as confidence percentages.",
            results: [{
              rank: 1, document_id: "MED-999", chunk_id: "MED-999::0", document_name: "MED-999.json",
              title: "Vitamin B12 & Methylmalonic Acid", page_number: 1, passage: "Elevated methylmalonic acid indicates deficiency.",
              score: 0.0322, score_type: "rrf_score", source_type: "nfcorpus", collection_id: "nfcorpus",
              patient_scope: null, bm25_rank: 1, dense_rank: 4, bm25_score: 14.2, dense_score: 0.51, rrf_score: 0.0322, rerank_score: null, pre_rerank_rank: null,
            }],
          }),
          { status: 200 }
        )
      )
    );

    wrap(<RetrievalPlaygroundPage />, "/playground");
    fireEvent.click(screen.getByRole("button", { name: /Run search/i }));
    expect(await screen.findByText(/Vitamin B12 & Methylmalonic Acid/i)).toBeInTheDocument();
    expect(screen.getByText(/must not be interpreted as confidence percentages/i)).toBeInTheDocument();
  });
});
