import { useMutation } from "@tanstack/react-query";
import { ChevronDown, ChevronUp, ExternalLink, GitCompare, Search } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  Button,
  EmptyState,
  ErrorBanner,
  PageHeader,
  StatusBadge,
} from "@/components/ui";
import { usePreferences } from "@/hooks/usePreferences";
import { api } from "@/services/api";
import type { RetrievalStrategy, SearchResultItem } from "@/types/api";
import { formatMetric, formatMs, splitHighlightParts } from "@/utils/format";

const EXAMPLE_QUERIES = [
  { query: "methylmalonic acid", col: "nfcorpus" },
  { query: "lovastatin", col: "nfcorpus" },
  { query: "Prozac", col: "nfcorpus" },
  { query: "endocannabinoids", col: "nfcorpus" },
  { query: "Easter Island", col: "nfcorpus" },
  { query: "What was the discharge blood pressure?", col: "synthetic_demo_v2" },
];

const STRATEGY_LABELS: Record<RetrievalStrategy, string> = {
  bm25: "BM25 Keyword",
  dense: "Dense FAISS",
  hybrid: "Hybrid RRF (Default)",
  hybrid_rerank: "Hybrid RRF + Cross-Encoder",
};

export default function RetrievalPlaygroundPage() {
  const [searchParams] = useSearchParams();
  const { prefs, activeCollection } = usePreferences();

  const [query, setQuery] = useState("methylmalonic acid");
  const [collectionId, setCollectionId] = useState<string>(
    activeCollection || "nfcorpus"
  );
  const [patientScope, setPatientScope] = useState("");
  const [strategy, setStrategy] = useState<RetrievalStrategy>(prefs.defaultStrategy);
  const [compareMode, setCompareMode] = useState(searchParams.get("mode") === "compare");
  const [leftStrategy, setLeftStrategy] = useState<RetrievalStrategy>("bm25");
  const [rightStrategy, setRightStrategy] = useState<RetrievalStrategy>("hybrid");
  const [topK, setTopK] = useState(prefs.defaultTopK);
  const [candidateDepth, setCandidateDepth] = useState(prefs.defaultCandidateDepth);
  const [rrfK, setRrfK] = useState(prefs.defaultRrfK);
  const [rerankPool, setRerankPool] = useState(10);
  const [expandedKey, setExpandedKey] = useState<string | null>(null);

  const searchMut = useMutation({
    mutationFn: () =>
      api.search({
        query: query.trim(),
        strategy,
        top_k: topK,
        collection_id: collectionId,
        patient_scope: collectionId !== "nfcorpus" && patientScope.trim() ? patientScope.trim() : null,
        candidate_pool_size: strategy === "hybrid_rerank" ? rerankPool : undefined,
        rrf_k: rrfK,
        bm25_depth: candidateDepth,
        dense_depth: candidateDepth,
        tokenizer_name: collectionId === "nfcorpus" && strategy !== "dense" ? "clinical_combined" : undefined,
      }),
  });

  const compareMut = useMutation({
    mutationFn: () =>
      api.compareSearch({
        query: query.trim(),
        strategies: Array.from(new Set([leftStrategy, rightStrategy])),
        top_k: topK,
        collection_id: collectionId,
        patient_scope: collectionId !== "nfcorpus" && patientScope.trim() ? patientScope.trim() : null,
        rrf_k: rrfK,
        bm25_depth: candidateDepth,
        dense_depth: candidateDepth,
        candidate_pool_size: rerankPool,
      }),
  });

  const activeError = compareMode ? compareMut.error : searchMut.error;
  const loading = compareMode ? compareMut.isPending : searchMut.isPending;

  const runAction = (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!query.trim()) return;
    if (compareMode) compareMut.mutate();
    else searchMut.mutate();
  };

  const diffSummary = useMemo(() => {
    if (!compareMut.data) return null;
    const left = compareMut.data.comparisons[leftStrategy]?.results || [];
    const right = compareMut.data.comparisons[rightStrategy]?.results || [];
    const leftRank = new Map(left.map((r) => [r.document_id, r.rank]));
    const rightRank = new Map(right.map((r) => [r.document_id, r.rank]));
    let added = 0;
    let removed = 0;
    let moved = 0;
    for (const r of right) {
      if (!leftRank.has(r.document_id)) added += 1;
      else if (leftRank.get(r.document_id) !== r.rank) moved += 1;
    }
    for (const l of left) {
      if (!rightRank.has(l.document_id)) removed += 1;
    }
    return { left, right, leftRank, rightRank, added, removed, moved };
  }, [compareMut.data, leftStrategy, rightStrategy]);

  const showRrfControls = compareMode
    ? ["hybrid", "hybrid_rerank"].includes(leftStrategy) || ["hybrid", "hybrid_rerank"].includes(rightStrategy)
    : strategy === "hybrid" || strategy === "hybrid_rerank";
  const showRerankControls = compareMode
    ? leftStrategy === "hybrid_rerank" || rightStrategy === "hybrid_rerank"
    : strategy === "hybrid_rerank";

  return (
    <div>
      <PageHeader
        title="Retrieval Playground"
        subtitle="Test and compare BM25, Dense FAISS, Hybrid RRF, and Cross-Encoder reranking with raw uncalibrated scores and timing breakdowns."
        actions={
          <Button
            variant={compareMode ? "primary" : "secondary"}
            size="sm"
            onClick={() => setCompareMode((v) => !v)}
          >
            <GitCompare className="h-3.5 w-3.5" />
            {compareMode ? "Comparison mode ON" : "Compare side-by-side"}
          </Button>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Left config panel */}
        <form
          onSubmit={runAction}
          className="lg:col-span-4 rounded-md border border-line bg-surface p-4 space-y-4 lg:sticky lg:top-[70px]"
        >
          <div>
            <label htmlFor="pg-query" className="block text-[12px] font-semibold text-ink-secondary mb-1.5">
              Search query
            </label>
            <textarea
              id="pg-query"
              rows={3}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === "Enter") runAction();
              }}
              placeholder="Enter medical term or document query..."
              className="w-full rounded-sm border border-line bg-canvas px-3 py-2 text-[13.5px] text-ink placeholder:text-ink-muted focus:border-accent"
            />
            <div className="mt-2 flex flex-wrap gap-1.5">
              {EXAMPLE_QUERIES.map((ex) => (
                <button
                  key={ex.query}
                  type="button"
                  onClick={() => {
                    setQuery(ex.query);
                    setCollectionId(ex.col);
                  }}
                  className="rounded border border-line bg-canvas px-2 py-0.5 text-[11px] text-ink-secondary hover:border-accent hover:text-accent transition-colors"
                >
                  {ex.query.length > 22 ? `${ex.query.slice(0, 22)}...` : ex.query}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 gap-3 pt-2 border-t border-line">
            <label className="text-[12px] font-medium text-ink-secondary">
              Collection / Dataset
              <select
                value={collectionId}
                onChange={(e) => setCollectionId(e.target.value)}
                className="mt-1 h-9 w-full rounded-sm border border-line bg-surface px-2.5 font-mono text-[12px] text-ink"
              >
                <option value="nfcorpus">nfcorpus (3,633 benchmark docs)</option>
                <option value="synthetic_demo_v2">synthetic_demo_v2 (Clean)</option>
                <option value="synthetic_demo">synthetic_demo (Legacy v1)</option>
                <option value="policy_demo">policy_demo</option>
                <option value="conflict_demo">conflict_demo</option>
                <option value="uploaded">uploaded</option>
              </select>
            </label>

            {collectionId !== "nfcorpus" && (
              <label className="text-[12px] font-medium text-ink-secondary">
                Patient scope (optional)
                <input
                  value={patientScope}
                  onChange={(e) => setPatientScope(e.target.value)}
                  placeholder="e.g. SYN-P001"
                  className="mt-1 h-9 w-full rounded-sm border border-line bg-surface px-2.5 font-mono text-[12px] text-ink"
                />
              </label>
            )}

            {!compareMode ? (
              <label className="text-[12px] font-medium text-ink-secondary">
                Retrieval strategy
                <select
                  value={strategy}
                  onChange={(e) => setStrategy(e.target.value as RetrievalStrategy)}
                  className="mt-1 h-9 w-full rounded-sm border border-line bg-surface px-2.5 text-[13px] text-ink"
                >
                  {(Object.keys(STRATEGY_LABELS) as RetrievalStrategy[]).map((k) => (
                    <option key={k} value={k}>
                      {STRATEGY_LABELS[k]}
                    </option>
                  ))}
                </select>
              </label>
            ) : (
              <div className="grid grid-cols-2 gap-2.5">
                <label className="text-[12px] font-medium text-ink-secondary">
                  Baseline (A)
                  <select
                    value={leftStrategy}
                    onChange={(e) => setLeftStrategy(e.target.value as RetrievalStrategy)}
                    className="mt-1 h-9 w-full rounded-sm border border-line bg-surface px-2 text-[12.5px] text-ink"
                  >
                    {(Object.keys(STRATEGY_LABELS) as RetrievalStrategy[]).map((k) => (
                      <option key={k} value={k}>
                        {k}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="text-[12px] font-medium text-ink-secondary">
                  Candidate (B)
                  <select
                    value={rightStrategy}
                    onChange={(e) => setRightStrategy(e.target.value as RetrievalStrategy)}
                    className="mt-1 h-9 w-full rounded-sm border border-line bg-surface px-2 text-[12.5px] text-ink"
                  >
                    {(Object.keys(STRATEGY_LABELS) as RetrievalStrategy[]).map((k) => (
                      <option key={k} value={k}>
                        {k}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
            )}

            <div className="grid grid-cols-2 gap-2.5">
              <label className="text-[12px] font-medium text-ink-secondary">
                Top K
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value) || 10)}
                  className="mt-1 h-9 w-full rounded-sm border border-line bg-surface px-2.5 font-mono text-[12.5px] text-ink"
                />
              </label>
              {showRrfControls && (
                <label className="text-[12px] font-medium text-ink-secondary">
                  RRF k
                  <input
                    type="number"
                    min={0}
                    max={500}
                    value={rrfK}
                    onChange={(e) => setRrfK(Number(e.target.value) || 30)}
                    className="mt-1 h-9 w-full rounded-sm border border-line bg-surface px-2.5 font-mono text-[12.5px] text-ink"
                  />
                </label>
              )}
            </div>

            {showRrfControls && (
              <label className="text-[12px] font-medium text-ink-secondary">
                Candidate depth (BM25 / Dense)
                <input
                  type="number"
                  min={10}
                  max={500}
                  value={candidateDepth}
                  onChange={(e) => setCandidateDepth(Number(e.target.value) || 100)}
                  className="mt-1 h-9 w-full rounded-sm border border-line bg-surface px-2.5 font-mono text-[12.5px] text-ink"
                />
              </label>
            )}

            {showRerankControls && (
              <label className="text-[12px] font-medium text-ink-secondary">
                Cross-Encoder pool size
                <input
                  type="number"
                  min={5}
                  max={50}
                  value={rerankPool}
                  onChange={(e) => setRerankPool(Number(e.target.value) || 10)}
                  className="mt-1 h-9 w-full rounded-sm border border-line bg-surface px-2.5 font-mono text-[12.5px] text-ink"
                />
              </label>
            )}
          </div>

          <Button type="submit" variant="primary" className="w-full justify-center" disabled={loading || !query.trim()}>
            <Search className="h-4 w-4" />
            {loading ? "Searching..." : compareMode ? "Run comparison" : "Run search"}
          </Button>
          <p className="text-[11px] text-ink-muted">
            Approved default: <span className="font-mono">bm25_clinical_combined + all-MiniLM-L6-v2</span>, RRF <span className="font-mono">k=30</span>, depth <span className="font-mono">100</span>.
          </p>
        </form>

        {/* Right results panel */}
        <div className="lg:col-span-8 min-w-0 space-y-4">
          {activeError && (
            <ErrorBanner
              message={activeError instanceof Error ? activeError.message : "Search failed."}
              onRetry={() => runAction()}
            />
          )}

          {!compareMode ? (
            !searchMut.data ? (
              <EmptyState
                icon={<Search className="h-7 w-7" />}
                title="Run a retrieval query"
                description="Select a collection and strategy on the left, then execute a search to inspect ranked passages, raw scores, and per-stage latency."
              />
            ) : (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-line bg-surface px-4 py-2.5 text-[12px]">
                  <div className="flex items-center gap-2 flex-wrap">
                    <StatusBadge tone="accent">{searchMut.data.strategy}</StatusBadge>
                    <span className="font-mono text-ink-secondary">
                      ns={searchMut.data.index_namespace} · {searchMut.data.total_candidates_considered} candidates
                    </span>
                  </div>
                  <div className="flex items-center gap-3 font-mono text-[11.5px] text-ink tabular-nums flex-wrap">
                    <span>Total {formatMs(searchMut.data.retrieval_latency_ms)}</span>
                    {searchMut.data.bm25_latency_ms > 0 && <span className="text-ink-muted">BM25 {formatMs(searchMut.data.bm25_latency_ms)}</span>}
                    {searchMut.data.query_encoding_ms > 0 && <span className="text-ink-muted">Enc {formatMs(searchMut.data.query_encoding_ms)}</span>}
                    {searchMut.data.faiss_search_ms > 0 && <span className="text-ink-muted">FAISS {formatMs(searchMut.data.faiss_search_ms)}</span>}
                    {searchMut.data.reranking_latency_ms > 0 && <span className="text-warn">Rerank {formatMs(searchMut.data.reranking_latency_ms)}</span>}
                  </div>
                </div>
                <p className="text-[11.5px] text-ink-muted">{searchMut.data.score_disclaimer}</p>
                <div className="space-y-2.5">
                  {searchMut.data.results.length === 0 ? (
                    <EmptyState title="Zero matching documents" description="No indexed documents matched this query within the selected scope." />
                  ) : (
                    searchMut.data.results.map((hit) => (
                      <ResultRow
                        key={hit.chunk_id}
                        hit={hit}
                        query={searchMut.data.query}
                        expanded={expandedKey === hit.chunk_id}
                        onToggle={() => setExpandedKey((k) => (k === hit.chunk_id ? null : hit.chunk_id))}
                      />
                    ))
                  )}
                </div>
              </>
            )
          ) : !diffSummary ? (
            <EmptyState
              icon={<GitCompare className="h-7 w-7" />}
              title="Compare retrieval strategies"
              description="Run comparison mode to inspect aligned rankings, rank changes, and documents added or dropped between two strategies."
            />
          ) : (
            <>
              <div className="grid grid-cols-3 gap-3 rounded-md border border-line bg-surface p-3 text-center text-[12.5px]">
                <div>
                  <div className="font-mono text-[18px] font-semibold text-ok tabular-nums">{diffSummary.added}</div>
                  <div className="text-ink-muted">Added in {rightStrategy}</div>
                </div>
                <div>
                  <div className="font-mono text-[18px] font-semibold text-err tabular-nums">{diffSummary.removed}</div>
                  <div className="text-ink-muted">Dropped from {leftStrategy}</div>
                </div>
                <div>
                  <div className="font-mono text-[18px] font-semibold text-ink tabular-nums">{diffSummary.moved}</div>
                  <div className="text-ink-muted">Re-ranked</div>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {[
                  { key: leftStrategy, list: diffSummary.left, otherMap: diffSummary.rightRank, isRight: false },
                  { key: rightStrategy, list: diffSummary.right, otherMap: diffSummary.leftRank, isRight: true },
                ].map((col) => {
                  const meta = compareMut.data?.comparisons[col.key];
                  return (
                    <div key={col.key} className="min-w-0 space-y-2">
                      <div className="flex items-center justify-between rounded-sm border border-line bg-surface-subtle px-3 py-2 text-[12px]">
                        <span className="font-semibold text-ink">{STRATEGY_LABELS[col.key]}</span>
                        <span className="font-mono tabular-nums text-ink-secondary">
                          {formatMs(meta?.retrieval_latency_ms)}
                        </span>
                      </div>
                      {col.list.map((hit) => {
                        const other = col.otherMap.get(hit.document_id);
                        const delta = col.isRight && other !== undefined ? other - hit.rank : null;
                        return (
                          <div key={`${col.key}-${hit.chunk_id}`} className="rounded-sm border border-line bg-surface p-3">
                            <div className="flex items-center justify-between gap-2 mb-1">
                              <div className="flex items-center gap-1.5 min-w-0">
                                <span className="font-mono text-[12px] font-semibold text-ink shrink-0">#{hit.rank}</span>
                                <span className="font-medium text-[13px] text-ink truncate">
                                  {hit.title || hit.document_name}
                                </span>
                              </div>
                              {col.isRight && (
                                other === undefined ? (
                                  <StatusBadge tone="success">NEW</StatusBadge>
                                ) : delta && delta > 0 ? (
                                  <StatusBadge tone="success">+{delta}</StatusBadge>
                                ) : delta && delta < 0 ? (
                                  <StatusBadge tone="warning">{delta}</StatusBadge>
                                ) : (
                                  <StatusBadge tone="neutral">=</StatusBadge>
                                )
                              )}
                            </div>
                            <div className="font-mono text-[11px] text-ink-muted mb-1">
                              {hit.document_id} · p.{hit.page_number} · score {formatMetric(hit.score, 4)}
                            </div>
                            <p className="text-[12px] text-ink-secondary line-clamp-3">{hit.passage}</p>
                          </div>
                        );
                      })}
                    </div>
                  );
                })}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function ResultRow({
  hit,
  query,
  expanded,
  onToggle,
}: {
  hit: SearchResultItem;
  query: string;
  expanded: boolean;
  onToggle: () => void;
}) {
  return (
    <article className="rounded-md border border-line bg-surface overflow-hidden">
      <div className="p-4">
        <div className="flex items-start justify-between gap-3 mb-1.5">
          <div className="flex items-baseline gap-2 min-w-0">
            <span className="font-mono text-[12px] font-semibold text-accent shrink-0">#{hit.rank}</span>
            <h3 className="text-[14px] font-semibold text-ink truncate">
              {hit.title || hit.document_name}
            </h3>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <span className="rounded bg-surface-subtle px-2 py-0.5 font-mono text-[11.5px] tabular-nums text-ink">
              {formatMetric(hit.score, 4)}{" "}
              <span className="text-ink-muted text-[10.5px]">{hit.score_type}</span>
            </span>
          </div>
        </div>
        <div className="flex items-center gap-2 font-mono text-[11px] text-ink-muted mb-2 flex-wrap">
          <span>{hit.document_id}</span>
          <span>·</span>
          <span>{hit.document_name}</span>
          <span>·</span>
          <span>p.{hit.page_number}</span>
          {hit.patient_scope && (
            <>
              <span>·</span>
              <span>scope:{hit.patient_scope}</span>
            </>
          )}
        </div>
        <p className="text-[13px] text-ink-secondary leading-relaxed">
          {splitHighlightParts(hit.passage, query).map((part, i) =>
            part.hit ? (
              <mark key={i} className="bg-amber-100 text-ink px-0.5 rounded-[2px]">
                {part.text}
              </mark>
            ) : (
              <span key={i}>{part.text}</span>
            )
          )}
        </p>
        <div className="mt-3 flex items-center justify-between gap-2">
          <button
            type="button"
            onClick={onToggle}
            className="inline-flex items-center gap-1 text-[12px] font-medium text-ink-secondary hover:text-ink"
          >
            {expanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            {expanded ? "Hide ranking breakdown" : "Inspect ranking breakdown"}
          </button>
          <Link
            to={`/documents?doc=${encodeURIComponent(hit.document_id)}&highlight=${encodeURIComponent(query)}`}
            className="inline-flex items-center gap-1 text-[12px] font-medium text-accent hover:text-accent-hover"
          >
            Open source <ExternalLink className="h-3 w-3" />
          </Link>
        </div>
      </div>
      {expanded && (
        <div className="border-t border-line bg-canvas px-4 py-2.5 grid grid-cols-2 sm:grid-cols-5 gap-3 font-mono text-[11.5px]">
          <div><span className="block text-ink-muted">BM25 rank</span>{hit.bm25_rank ?? "—"}</div>
          <div><span className="block text-ink-muted">BM25 score</span>{hit.bm25_score !== null ? formatMetric(hit.bm25_score, 4) : "—"}</div>
          <div><span className="block text-ink-muted">Dense rank</span>{hit.dense_rank ?? "—"}</div>
          <div><span className="block text-ink-muted">Dense cos.</span>{hit.dense_score !== null ? formatMetric(hit.dense_score, 4) : "—"}</div>
          <div><span className="block text-ink-muted">RRF / Rerank</span>{hit.rerank_score !== null ? formatMetric(hit.rerank_score, 4) : hit.rrf_score !== null ? formatMetric(hit.rrf_score, 5) : "—"}</div>
        </div>
      )}
    </article>
  );
}
