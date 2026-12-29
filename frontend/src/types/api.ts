/** Strict TypeScript types derived directly from `docs/openapi.json` and backend routes. */

export interface HealthResponse {
  status: string;
  app_name: string;
  environment: string;
  database_connected: boolean;
  tesseract_available: boolean;
  tesseract_version: string | null;
  indexed_documents: number;
  total_chunks: number;
  evaluation_runs: number;
  bm25_index_loaded: boolean;
  memory_total_gb: number;
  memory_available_gb: number;
  warnings: string[];
}

export interface ProviderStatus {
  name: "extractive" | "ollama" | "gemini" | string;
  configured: boolean;
  implemented: boolean;
  available_now: boolean;
  live_tested: boolean;
  requires_consent: boolean;
  models: string[];
  note: string;
}

export interface IndexHealthSnapshot {
  benchmark_namespace: string;
  nfcorpus_dense_exists?: boolean;
  nfcorpus_bm25_exists?: boolean;
  user_index_state: string;
  user_index_version?: number;
  user_doc_count?: number;
  user_vector_count?: number;
  [key: string]: unknown;
}

export interface RetrievalConfigResponse {
  strategies: Array<"bm25" | "dense" | "hybrid" | "hybrid_rerank">;
  tokenizers: Record<string, string>;
  embedding_model: string;
  reranker_model: string;
  rrf_defaults: {
    rrf_k: number;
    bm25_depth: number;
    dense_depth: number;
    bm25_weight: number;
    dense_weight: number;
  };
  rerank_defaults: {
    candidate_pool_size: number;
    batch_size: number;
    passage_strategy: string;
  };
  isolation: {
    benchmark_collection: string;
    user_namespace: string;
    note: string;
  };
}

export interface RagHealthResponse {
  status: string;
  default_retrieval: {
    strategy: string;
    bm25_tokenizer: string;
    embedding_model: string;
    rrf_k: number;
    candidate_depth: number;
    optional_rerank_pool: number;
  };
  default_provider_mode: string;
  default_evidence_strategy: string;
  default_sufficiency_mode: string;
  prompt_versions: string[];
  providers: ProviderStatus[];
  indexes: IndexHealthSnapshot;
}

export interface DocumentSummary {
  id: string;
  filename: string;
  title: string;
  file_format: string;
  file_size_bytes: number;
  content_hash: string;
  source_type: string;
  collection_id: string;
  patient_scope: string | null;
  document_type: string;
  page_count: number;
  status: string;
  ocr_used: boolean;
  error_message: string | null;
  chunk_count: number;
  created_at: string;
  updated_at: string;
}

export interface DocumentPagePreview {
  page_number: number;
  extraction_method: string;
  char_count: number;
  preview: string;
}

export interface DocumentLogEntry {
  stage: string;
  level: string;
  message: string;
  created_at: string;
}

export interface DocumentDetail extends DocumentSummary {
  raw_metadata: Record<string, unknown>;
  pages_preview: DocumentPagePreview[];
  logs: DocumentLogEntry[];
}

export interface ChunkRecord {
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_number: number;
  chunk_text: string;
  chunk_index: number;
  token_estimate: number;
  source_type: string;
  collection_id: string;
  patient_scope: string | null;
  chunking_strategy: string;
  created_at: string;
}

export interface DocumentUploadResult {
  document: DocumentSummary;
  duplicate_detected: boolean;
  message: string;
}

export type RetrievalStrategy = "bm25" | "dense" | "hybrid" | "hybrid_rerank";

export interface SearchRequest {
  query: string;
  strategy: RetrievalStrategy;
  top_k: number;
  collection_id?: string | null;
  patient_scope?: string | null;
  deduplicate_by_document?: boolean;
  candidate_pool_size?: number | null;
  rrf_k?: number;
  bm25_depth?: number;
  dense_depth?: number;
  bm25_weight?: number;
  dense_weight?: number;
  tokenizer_name?: string | null;
}

export interface SearchResultItem {
  rank: number;
  document_id: string;
  chunk_id: string;
  document_name: string;
  title: string;
  page_number: number;
  passage: string;
  score: number;
  score_type: string;
  source_type: string;
  collection_id: string;
  patient_scope: string | null;
  bm25_rank: number | null;
  dense_rank: number | null;
  bm25_score: number | null;
  dense_score: number | null;
  rrf_score: number | null;
  rerank_score: number | null;
  pre_rerank_rank: number | null;
}

export interface SearchResponse {
  query: string;
  strategy: string;
  index_namespace: string;
  top_k: number;
  total_candidates_considered: number;
  retrieval_latency_ms: number;
  bm25_latency_ms: number;
  query_encoding_ms: number;
  faiss_search_ms: number;
  fusion_latency_ms: number;
  reranking_latency_ms: number;
  score_disclaimer: string;
  results: SearchResultItem[];
}

export interface SearchCompareResponse {
  query: string;
  collection_id: string | null;
  patient_scope: string | null;
  comparisons: Record<string, SearchResponse>;
}

export type RagResponseState =
  | "answered"
  | "evidence_only"
  | "insufficient_evidence"
  | "conflicting_evidence"
  | "clarification_required"
  | "provider_unavailable"
  | "access_denied";

export interface CitationItem {
  citation_id: string;
  marker: string;
  document_id: string;
  document_name: string;
  page_number: number;
  chunk_id: string;
  original_text: string;
  start_offset: number | null;
  end_offset: number | null;
  document_type: string;
  retrieval_rank: number;
  collection_id: string;
  patient_scope: string | null;
}

export interface CitationVerification {
  all_citations_valid: boolean;
  cited_markers: string[];
  invalid_markers: string[];
  unauthorized_markers: string[];
  deleted_document_markers: string[];
  unverified_quotes: string[];
  claim_support_status: string;
  citation_existence_note: string;
  claim_support_note: string;
}

export interface SufficiencyReport {
  sufficient: boolean;
  reason: string;
  content_token_coverage: number;
  matched_content_tokens: string[];
  missing_content_tokens: string[];
  max_dense_score: number | null;
  missing_explicit_ids: string[];
  thresholds_used: Record<string, number>;
  untrusted_instruction_detected: boolean;
  injection_matches: string[];
  query_override_detected?: boolean;
  idf_weighted_coverage?: number | null;
  scoring_mode?: string;
}

export interface EvidenceSpan {
  citation_marker: string;
  document_id: string;
  document_name: string;
  page_number: number;
  chunk_id: string;
  text: string;
  surrounding_context: string;
  score: number;
  strategy: string;
}

export interface RagQueryRequest {
  query: string;
  collection_id?: string | null;
  patient_scope?: string | null;
  session_id?: string | null;
  owner_scope?: string;
  provider_mode: "extractive" | "ollama" | "gemini";
  model_name?: string | null;
  external_provider_consent?: boolean;
  token_budget?: number;
  top_k?: number;
  use_reranking?: boolean;
  rerank_pool_size?: number;
  rrf_k?: number;
  candidate_depth?: number;
  date_from?: string | null;
  date_to?: string | null;
  clear_session_on_scope_change?: boolean;
  evidence_strategy?: "raw_overlap" | "idf_weighted" | "bm25_sentence" | "semantic_sentence" | "hybrid_sentence";
  sufficiency_mode?: "raw" | "informative_idf";
  prompt_version?: string;
}

export interface RagQueryResponse {
  request_id: string;
  response_state: RagResponseState;
  answer: string;
  query: string;
  resolved_query: string;
  followup_resolved: boolean;
  provider_mode: string;
  model_name: string;
  retrieval_strategy: string;
  collection_id: string | null;
  patient_scope: string | null;
  session_id: string | null;
  citations: CitationItem[];
  context_citations?: CitationItem[] | null;
  evidence_spans?: EvidenceSpan[] | null;
  verification: CitationVerification | null;
  sufficiency: SufficiencyReport | null;
  conflicts: {
    has_contradiction: boolean;
    conflicts: Array<{ description: string; clarification_prompt?: string; [k: string]: unknown }>;
    temporal_changes?: unknown[];
  } | null;
  structured_extractions: Array<Record<string, unknown>>;
  context_summary: {
    token_budget: number;
    tokens_used: number;
    remaining_tokens: number;
    history_tokens?: number;
    selected_count: number;
    cited_count?: number;
    excluded_count: number;
    excluded_reasons?: Record<string, number>;
  } | null;
  timings_ms: Record<string, number>;
  usage: {
    prompt_tokens: number | null;
    completion_tokens: number | null;
    total_tokens: number | null;
    estimated_cost_usd?: number | null;
    cost_status: string;
  };
  warnings: string[];
  prompt_version?: string | null;
  disclaimer: string;
}

export interface ContextSnapshot {
  request_id: string;
  session_id: string | null;
  collection_id: string | null;
  patient_scope: string | null;
  query_text: string;
  resolved_query: string;
  retrieval_strategy: string;
  token_budget: number;
  tokens_used: number;
  remaining_tokens: number;
  response_state: string;
  selected_chunks: Array<{
    citation_marker: string;
    document_id: string;
    document_name: string;
    page_number: number;
    chunk_id: string;
    token_estimate: number;
    text: string;
  }>;
  excluded_chunks: Array<{
    document_id: string;
    document_name: string;
    page_number: number;
    chunk_id: string;
    retrieval_rank: number;
    token_estimate: number;
    reason: string;
  }>;
  timings_ms: Record<string, number>;
  created_at: string;
}

export interface SessionInfo {
  session_id: string;
  collection_id: string | null;
  patient_scope: string | null;
  owner_scope?: string;
  created_at: string;
  expires_at: string;
  message_count?: number;
}

export interface SessionMessage {
  id: number;
  role: "user" | "assistant";
  content: string;
  response_state: string | null;
  referenced_doc_ids: string[];
  created_at: string;
}

export interface ExperimentSummary {
  run_id: string;
  experiment_kind: "retrieval" | "rag";
  name: string;
  dataset_name: string;
  dataset_version?: string;
  split_name: string;
  strategy_name: string;
  model_version: string;
  chunking_strategy: string;
  query_count: number;
  corpus_doc_count: number;
  metrics: Record<string, number | string | null | undefined>;
  config_hash?: string;
  dataset_checksum?: string;
  indexing_time_ms: number;
  runtime_seconds: number;
  status: string;
  created_at: string;
  retrieval_config?: Record<string, unknown>;
  chunk_config?: Record<string, unknown>;
  hardware_info?: Record<string, unknown>;
  provider_mode?: string;
  failure_count?: number;
  notes?: string;
}

export interface MetricDelta {
  baseline: number;
  candidate: number;
  abs_diff: number;
  pct_change: number | null;
}

export interface ComparisonReport {
  report_id?: string;
  name?: string;
  experiment_kind: "retrieval" | "rag" | "incompatible" | string;
  baseline_run_id: string;
  candidate_run_id: string;
  compatible: boolean;
  incompatibility_reasons: string[];
  common_query_count?: number;
  metric_deltas: Record<string, MetricDelta>;
  regression_alerts: string[];
  blocking_alerts?: string[];
  warning_alerts?: string[];
  regression_detected: boolean;
  release_decision: "pass" | "warning" | "blocked" | "insufficient_evidence";
  unauthorized_leak_detected?: boolean;
  leaked_question_ids?: string[];
  bootstrap_ndcg10?: {
    n_queries: number;
    mean_diff_b_minus_a: number;
    ci_low: number;
    ci_high: number;
    confidence: number;
    p_value_two_sided: number;
    ci_excludes_zero: boolean;
  } | null;
  query_summary?: Record<string, number>;
  top_improved_examples?: Array<{ query_id: string; query_text: string; delta_ndcg10: number }>;
  top_regressed_examples?: Array<{ query_id: string; query_text: string; delta_ndcg10: number }>;
  recovered_query_ids?: string[];
  newly_failed_query_ids?: string[];
  persistent_failure_query_ids?: string[];
  comparison_notes?: string[];
  thresholds_used?: Record<string, number>;
  created_at?: string;
}

export interface EvaluationQueryRow {
  query_id: string;
  query_text: string;
  expected_doc_ids: Record<string, number>;
  retrieved_doc_ids: string[];
  retrieved_scores: number[];
  per_query_metrics: Record<string, number>;
  latency_ms: number;
  failure_category: string | null;
}

export interface EvaluationJobProgress {
  job_id?: string;
  run_id?: string | null;
  status: "queued" | "running" | "completed" | "failed" | "interrupted" | string;
  progress_pct: number;
  current_step: string;
  error_message?: string | null;
  created_at?: string;
  updated_at?: string;
}

export interface FailureReviewHistoryItem {
  id: number;
  reviewer: string;
  previous_status: string;
  new_status: string;
  previous_severity: string;
  new_severity: string;
  previous_category: string;
  new_category: string;
  notes: string;
  suspected_root_cause: string;
  proposed_experiment: string;
  resolution: string;
  created_at: string;
}

export interface FailureRecord {
  failure_id: string;
  experiment_id: string;
  experiment_kind: "rag" | "retrieval";
  query_id: string;
  original_question: string;
  expected_result: string;
  actual_result: string;
  retrieved_doc_ids: string[];
  expected_doc_ids: string[];
  supporting_evidence: Record<string, unknown>;
  auto_category: string;
  failure_category: string;
  severity: "critical" | "high" | "medium" | "low";
  review_status: "open" | "investigating" | "resolved" | "accepted_limitation" | "fixture_issue";
  reviewer_notes: string;
  suspected_root_cause: string;
  proposed_experiment: string;
  resolution: string;
  human_reviewed: boolean;
  created_at: string;
  updated_at: string;
  history?: FailureReviewHistoryItem[];
}

export interface FailuresListResponse {
  total: number;
  limit: number;
  offset: number;
  items: FailureRecord[];
}

export interface FailureReviewUpdateInput {
  review_status: FailureRecord["review_status"];
  severity?: FailureRecord["severity"];
  failure_category?: string;
  reviewer: string;
  reviewer_notes: string;
  suspected_root_cause?: string;
  proposed_experiment?: string;
  resolution?: string;
}

export interface RegressionListItem {
  report_id: string;
  name: string;
  experiment_kind: string;
  baseline_run_id: string;
  candidate_run_id: string;
  dataset_name: string;
  release_decision: "pass" | "warning" | "blocked" | "insufficient_evidence";
  unauthorized_leak_detected: boolean;
  created_at: string;
}

export interface RegressionDetail extends RegressionListItem {
  thresholds: Record<string, number>;
  report: ComparisonReport;
}

export interface DatasetSummary {
  dataset_id: string;
  dataset_kind: string;
  latest_version: string;
  version_count: number;
  is_locked: boolean;
  doc_count: number;
  query_count: number;
  sha256: string;
  limitations_note: string;
}

export interface DatasetVersionDetail {
  dataset_id: string;
  version: string;
  dataset_kind: string;
  sha256: string;
  doc_count: number;
  query_count: number;
  split_info: Record<string, unknown>;
  is_locked: boolean;
  source_path: string;
  license_note: string;
  limitations_note: string;
  created_at: string;
}

export interface DashboardSummary {
  indexed_documents: number;
  total_chunks: number;
  evaluation_runs: number;
  latest_run: ExperimentSummary | null;
  latest_recall_at_5: number | null;
  latest_mrr: number | null;
  latest_p95_latency_ms: number | null;
  synthetic_documents: number;
  nfcorpus_documents: number;
  uploaded_documents: number;
  failed_or_ocr_unavailable_documents: number;
  benchmark_datasets: number;
  total_experiments: number;
  rag_evaluation_runs: number;
  total_evaluated_queries_across_runs: number;
  latest_retrieval_metrics: Record<string, number | string | null | undefined>;
  latest_rag_run: ExperimentSummary | null;
  latest_rag_metrics: Record<string, number | string | null | undefined>;
  open_failures: number;
  critical_failures: number;
  resolved_failures: number;
  regression_reports_count: number;
  latest_release_decision: string | null;
  providers: ProviderStatus[];
  indexing_status: IndexHealthSnapshot;
  data_distinction_note: string;
}

export interface DashboardTrends {
  retrieval_trends: Array<{
    run_id: string;
    label: string;
    dataset_name: string;
    created_at: string;
    ndcg_at_10: number | null;
    mrr_at_10: number | null;
    recall_at_10: number | null;
    p95_latency_ms: number | null;
  }>;
  rag_trends: Array<{
    run_id: string;
    label: string;
    fixture_name: string;
    created_at: string;
    task_completion_rate: number | null;
    citation_precision_mean: number | null;
    correct_abstention_rate: number | null;
    isolation_pass_rate: number | null;
    p95_total_latency_ms: number | null;
  }>;
  regression_history: Array<{
    report_id: string;
    name: string;
    experiment_kind: string;
    release_decision: string;
    unauthorized_leak_detected: boolean;
    created_at: string;
  }>;
}

export interface ActivityItem {
  kind: string;
  id: string;
  title: string;
  status: string;
  created_at: string;
}

export interface FailureDistribution {
  by_category: Record<string, number>;
  by_severity: Record<string, number>;
  by_status: Record<string, number>;
  total: number;
  human_reviewed_count: number;
}
