/** Typed API client wrapping the CareTrace AI FastAPI contract (47 endpoints). */

import type {
  ActivityItem,
  ChunkRecord,
  ComparisonReport,
  ContextSnapshot,
  DashboardSummary,
  DashboardTrends,
  DatasetSummary,
  DatasetVersionDetail,
  DocumentDetail,
  DocumentSummary,
  DocumentUploadResult,
  EvaluationJobProgress,
  EvaluationQueryRow,
  ExperimentSummary,
  FailureDistribution,
  FailureRecord,
  FailureReviewHistoryItem,
  FailureReviewUpdateInput,
  FailuresListResponse,
  HealthResponse,
  ProviderStatus,
  RagHealthResponse,
  RagQueryRequest,
  RagQueryResponse,
  RegressionDetail,
  RegressionListItem,
  RetrievalConfigResponse,
  SearchCompareResponse,
  SearchRequest,
  SearchResponse,
  SessionInfo,
  SessionMessage,
} from "@/types/api";

/** Uses Vite dev proxy `/api` by default so zero CORS issues occur locally; respects `VITE_API_BASE_URL`. */
export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, "") || "/api";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  let res: Response;
  try {
    res = await fetch(url, {
      ...init,
      headers: {
        ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
        ...(init?.headers || {}),
      },
    });
  } catch {
    throw new ApiError(0, "Cannot reach CareTrace AI backend. Confirm FastAPI is running on http://127.0.0.1:8000.");
  }
  if (!res.ok) {
    let detail = `Request failed (HTTP ${res.status})`;
    try {
      const data = (await res.json()) as { detail?: string | Array<{ msg?: string }> };
      if (typeof data.detail === "string") detail = data.detail;
      else if (Array.isArray(data.detail) && data.detail.length) {
        detail = data.detail.map((d) => d.msg || "Validation error").join("; ");
      }
    } catch {
      // keep fallback detail
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

function qs(params: Record<string, string | number | boolean | null | undefined>): string {
  const sp = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== "") sp.set(k, String(v));
  });
  const s = sp.toString();
  return s ? `?${s}` : "";
}

export const api = {
  // System
  health: () => requestJson<HealthResponse>("/health"),
  retrievalConfigs: () => requestJson<RetrievalConfigResponse>("/retrieval/configurations"),
  retrievalHealth: () => requestJson<Record<string, unknown>>("/retrieval/health"),
  ragHealth: () => requestJson<RagHealthResponse>("/rag/health"),
  ragProviders: () => requestJson<{ providers: ProviderStatus[] }>("/rag/providers"),

  // Dashboard
  dashboardSummary: () => requestJson<DashboardSummary>("/dashboard/summary"),
  dashboardTrends: () => requestJson<DashboardTrends>("/dashboard/trends"),
  dashboardActivity: (limit = 20) => requestJson<{ items: ActivityItem[] }>(`/dashboard/activity${qs({ limit })}`),
  failureDistribution: (experimentKind?: "rag" | "retrieval") =>
    requestJson<FailureDistribution>(`/dashboard/failure-distribution${qs({ experiment_kind: experimentKind })}`),

  // Documents
  listDocuments: (params: {
    collection_id?: string;
    source_type?: string;
    status?: string;
    q?: string;
    limit?: number;
    offset?: number;
  }) => requestJson<DocumentSummary[]>(`/documents${qs(params)}`),
  getDocument: (docId: string) => requestJson<DocumentDetail>(`/documents/${encodeURIComponent(docId)}`),
  documentFileUrl: (docId: string, scope?: { collection_id?: string | null; patient_scope?: string | null }) =>
    `${API_BASE_URL}/documents/${encodeURIComponent(docId)}/file${qs(scope || {})}`,
  getDocumentChunks: (docId: string) => requestJson<ChunkRecord[]>(`/documents/${encodeURIComponent(docId)}/chunks`),
  deleteDocument: (docId: string) =>
    requestJson<{ deleted: boolean; document_id: string }>(`/documents/${encodeURIComponent(docId)}`, {
      method: "DELETE",
    }),
  uploadDocument: (
    formData: FormData,
    onProgress?: (pct: number) => void
  ): Promise<DocumentUploadResult> => {
    // Use XMLHttpRequest for authentic byte upload progress events (never simulated!)
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${API_BASE_URL}/documents/upload`);
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && onProgress) {
          onProgress(Math.round((ev.loaded / ev.total) * 100));
        }
      };
      xhr.onload = () => {
        try {
          const parsed = JSON.parse(xhr.responseText || "{}");
          if (xhr.status >= 200 && xhr.status < 300) {
            resolve(parsed as DocumentUploadResult);
          } else {
            reject(new ApiError(xhr.status, parsed.detail || `Upload failed (HTTP ${xhr.status})`));
          }
        } catch {
          reject(new ApiError(xhr.status, `Upload failed (HTTP ${xhr.status})`));
        }
      };
      xhr.onerror = () => reject(new ApiError(0, "Network error during document upload."));
      xhr.send(formData);
    });
  },

  // Retrieval
  search: (body: SearchRequest) =>
    requestJson<SearchResponse>("/search", { method: "POST", body: JSON.stringify(body) }),
  compareSearch: (body: {
    query: string;
    strategies: Array<"bm25" | "dense" | "hybrid" | "hybrid_rerank">;
    top_k: number;
    collection_id?: string | null;
    patient_scope?: string | null;
    rrf_k?: number;
    bm25_depth?: number;
    dense_depth?: number;
    candidate_pool_size?: number;
  }) =>
    requestJson<SearchCompareResponse>("/search/compare", { method: "POST", body: JSON.stringify(body) }),

  // RAG & Sessions
  ragQuery: (body: RagQueryRequest) =>
    requestJson<RagQueryResponse>("/rag/query", { method: "POST", body: JSON.stringify(body) }),
  async ragQueryStream(
    body: RagQueryRequest,
    handlers: {
      onMeta?: (payload: { request_id: string; provider_mode: string; verified: boolean }) => void;
      onEvidence?: (payload: { citations: RagQueryResponse["citations"]; context_summary: RagQueryResponse["context_summary"] }) => void;
      onVerification?: (payload: { verification: RagQueryResponse["verification"]; sufficiency: RagQueryResponse["sufficiency"]; conflicts: RagQueryResponse["conflicts"] }) => void;
      onFinal?: (payload: RagQueryResponse) => void;
    },
    signal?: AbortSignal
  ): Promise<RagQueryResponse> {
    const res = await fetch(`${API_BASE_URL}/rag/query/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    if (!res.ok || !res.body) {
      throw new ApiError(res.status, `Stream failed (HTTP ${res.status})`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finalResp: RagQueryResponse | null = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";
      for (const blk of blocks) {
        const lines = blk.split("\n");
        let evName = "";
        let dataLine = "";
        for (const ln of lines) {
          if (ln.startsWith("event:")) evName = ln.slice(6).trim();
          else if (ln.startsWith("data:")) dataLine += ln.slice(5).trim();
        }
        if (!dataLine) continue;
        const parsed = JSON.parse(dataLine);
        if (evName === "meta") handlers.onMeta?.(parsed);
        else if (evName === "evidence") handlers.onEvidence?.(parsed);
        else if (evName === "verification") handlers.onVerification?.(parsed);
        else if (evName === "final") {
          finalResp = parsed as RagQueryResponse;
          handlers.onFinal?.(finalResp);
        }
      }
    }
    if (!finalResp) throw new ApiError(500, "Stream ended without final verified response payload.");
    return finalResp;
  },
  createSession: (body: { collection_id?: string | null; patient_scope?: string | null; ttl_minutes?: number }) =>
    requestJson<SessionInfo>("/sessions", { method: "POST", body: JSON.stringify(body) }),
  getSessionHistory: (sessionId: string, params?: { collection_id?: string | null; patient_scope?: string | null }) =>
    requestJson<{ session_id: string; messages: SessionMessage[] }>(
      `/sessions/${encodeURIComponent(sessionId)}/history${qs(params || {})}`
    ),
  resetSession: (sessionId: string) =>
    requestJson<{ reset: boolean }>(`/sessions/${encodeURIComponent(sessionId)}/reset`, { method: "POST" }),
  deleteSession: (sessionId: string) =>
    requestJson<{ deleted: boolean }>(`/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" }),
  getContextSnapshot: (requestId: string, scope?: { collection_id?: string | null; patient_scope?: string | null }) =>
    requestJson<ContextSnapshot>(`/context/${encodeURIComponent(requestId)}${qs(scope || {})}`),

  // Datasets, Experiments & Evaluations
  listDatasets: () => requestJson<DatasetSummary[]>("/datasets"),
  getDatasetVersions: (datasetId: string) =>
    requestJson<DatasetVersionDetail[]>(`/datasets/${encodeURIComponent(datasetId)}/versions`),
  listExperiments: (params?: { kind?: "all" | "retrieval" | "rag"; dataset_name?: string }) =>
    requestJson<ExperimentSummary[]>(`/experiments${qs(params || {})}`),
  getExperiment: (expId: string) => requestJson<ExperimentSummary>(`/experiments/${encodeURIComponent(expId)}`),
  compareExperiments: (baselineId: string, candidateId: string) =>
    requestJson<ComparisonReport>(
      `/experiments/compare${qs({ baseline_run_id: baselineId, candidate_run_id: candidateId })}`
    ),
  getEvaluationResults: (runId: string, params?: { only_failures?: boolean; limit?: number; offset?: number }) =>
    requestJson<EvaluationQueryRow[]>(`/evaluations/${encodeURIComponent(runId)}/results${qs(params || {})}`),
  getRagEvaluationFailures: (runId: string) =>
    requestJson<Array<Record<string, unknown>>>(`/rag/evaluations/${encodeURIComponent(runId)}/failures`),
  runEvaluationJob: (body: {
    job_type: "rag_eval";
    fixture_name: "rag_eval_v1_frozen" | "rag_eval_v2_independent" | "rag_abstention_dev";
    provider_mode: "extractive" | "ollama" | "gemini";
    evidence_strategy: "raw_overlap" | "idf_weighted" | "bm25_sentence" | "semantic_sentence" | "hybrid_sentence";
    sufficiency_mode: "raw" | "informative_idf";
    prompt_version: string;
    min_content_coverage: number;
    min_dense_cosine: number;
    run_name?: string;
    run_async: boolean;
  }) =>
    requestJson<{ job_id: string; status: string; progress_url?: string; run_id?: string }>("/evaluations/run", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getEvaluationProgress: (targetId: string) =>
    requestJson<EvaluationJobProgress>(`/evaluations/${encodeURIComponent(targetId)}/progress`),

  // Failures
  listFailures: (params: {
    run_id?: string;
    experiment_kind?: "rag" | "retrieval";
    category?: string;
    severity?: string;
    review_status?: string;
    q?: string;
    sort_by?: "created_at" | "severity" | "updated_at" | "query_id";
    sort_order?: "asc" | "desc";
    limit?: number;
    offset?: number;
  }) => requestJson<FailuresListResponse>(`/failures${qs(params)}`),
  getFailure: (failureId: string) => requestJson<FailureRecord>(`/failures/${encodeURIComponent(failureId)}`),
  getFailureHistory: (failureId: string) =>
    requestJson<{ failure_id: string; history: FailureReviewHistoryItem[] }>(
      `/failures/${encodeURIComponent(failureId)}/history`
    ),
  reviewFailure: (failureId: string, body: FailureReviewUpdateInput) =>
    requestJson<FailureRecord>(`/failures/${encodeURIComponent(failureId)}/review`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  // Regressions & Exports
  listRegressions: (limit = 50) => requestJson<RegressionListItem[]>(`/regressions${qs({ limit })}`),
  getRegression: (reportId: string) => requestJson<RegressionDetail>(`/regressions/${encodeURIComponent(reportId)}`),
  checkRegression: (body: {
    baseline_run_id: string;
    candidate_run_id: string;
    name?: string;
    max_precision5_drop?: number;
    max_recall_drop?: number;
    max_mrr_drop?: number;
    max_ndcg_drop?: number;
    max_hit_rate10_drop?: number;
    max_citation_precision_drop?: number;
    max_citation_recall_drop?: number;
    max_task_completion_drop?: number;
    max_correct_abstention_drop?: number;
    max_isolation_pass_drop?: number;
    max_p95_latency_increase_pct?: number;
    max_cost_increase_pct?: number;
  }) => requestJson<ComparisonReport>("/regressions/check", { method: "POST", body: JSON.stringify(body) }),
  exportUrl: (id: string, format: "json" | "csv" | "markdown", includeEvidence = false) =>
    `${API_BASE_URL}/reports/export${qs({ id, format, include_evidence: includeEvidence })}`,
};
