import { useQuery } from "@tanstack/react-query";
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  MessageSquarePlus,
  RotateCcw,
  Send,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { toast } from "sonner";
import {
  Button,
  ConfirmDialog,
  CopyButton,
  EmptyState,
  ErrorBanner,
  PageHeader,
  StatusBadge,
  statusToneFor,
} from "@/components/ui";
import { usePreferences } from "@/hooks/usePreferences";
import { api } from "@/services/api";
import type { CitationItem, ContextSnapshot, RagQueryResponse } from "@/types/api";
import { formatLabel, formatMs } from "@/utils/format";

interface TurnItem {
  id: string;
  question: string;
  response: RagQueryResponse | null;
  statusNote: string;
  error?: string;
}

const SAMPLE_QUESTIONS: Array<{ q: string; col: string; scope?: string }> = [
  { q: "What was SYN-P001's blood pressure on day 3 at discharge?", col: "synthetic_demo_v2", scope: "SYN-P001" },
  { q: "What lab analytes were tested in SYN-P001's panel?", col: "synthetic_demo_v2", scope: "SYN-P001" },
  { q: "What is the reported Creatinine value for SYN-P001 on 2026-01-12?", col: "conflict_demo", scope: "SYN-P001" },
  { q: "What was SYN-P001's serum magnesium level?", col: "synthetic_demo_v2", scope: "SYN-P001" },
  { q: "What must every inpatient discharge package include under policy SYN-DOC-2026-01?", col: "policy_demo" },
];

/** Render inline `[n]` citation markers safely as clickable buttons (zero raw HTML). */
function AnswerWithCitations({
  text,
  citations,
  onSelectCitation,
}: {
  text: string;
  citations: CitationItem[];
  onSelectCitation: (c: CitationItem) => void;
}) {
  const byMarker = new Map(citations.map((c) => [c.marker, c]));
  const parts = text.split(/(\[\d+\])/g);
  return (
    <div className="whitespace-pre-wrap text-[13.5px] leading-relaxed text-ink">
      {parts.map((part, idx) => {
        const cit = byMarker.get(part);
        if (cit) {
          return (
            <button
              key={idx}
              type="button"
              onClick={() => onSelectCitation(cit)}
              title={`${cit.document_name} (p.${cit.page_number})`}
              className="mx-0.5 inline-flex items-center rounded bg-accent-subtle border border-teal-200 px-1.5 py-0 font-mono text-[11px] font-semibold text-accent hover:bg-teal-100 transition-colors align-baseline"
            >
              {part}
            </button>
          );
        }
        return <span key={idx}>{part}</span>;
      })}
    </div>
  );
}

export default function AskCareTracePage() {
  const { prefs, activeCollection } = usePreferences();
  const [collectionId, setCollectionId] = useState(
    activeCollection === "nfcorpus" ? "synthetic_demo_v2" : activeCollection
  );
  const [patientScope, setPatientScope] = useState(
    activeCollection.startsWith("synthetic_demo") ? "SYN-P001" : ""
  );
  const [providerMode, setProviderMode] = useState<"extractive" | "ollama" | "gemini">("extractive");
  const [externalConsent, setExternalConsent] = useState(false);
  const [useReranking, setUseReranking] = useState(false);
  const [tokenBudget, setTokenBudget] = useState(prefs.defaultTokenBudget);

  const [sessionId, setSessionId] = useState<string | null>(null);
  const [turns, setTurns] = useState<TurnItem[]>([]);
  const [question, setQuestion] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [deleteConfirmOpen, setDeleteConfirmOpen] = useState(false);
  const [activeCitation, setActiveCitation] = useState<CitationItem | null>(null);
  const [expandedTech, setExpandedTech] = useState<string | null>(null);
  const [contextSnap, setContextSnap] = useState<ContextSnapshot | null>(null);

  const providersQ = useQuery({ queryKey: ["rag-providers"], queryFn: api.ragProviders });
  const providers = providersQ.data?.providers || [];

  const ollamaStatus = providers.find((p) => p.name === "ollama");
  const geminiStatus = providers.find((p) => p.name === "gemini");

  // Reset session when scope changes to enforce isolation
  useEffect(() => {
    setSessionId(null);
    setTurns([]);
    setActiveCitation(null);
    setContextSnap(null);
  }, [collectionId, patientScope]);

  const ensureSession = async (): Promise<string> => {
    if (sessionId) return sessionId;
    const s = await api.createSession({
      collection_id: collectionId,
      patient_scope: patientScope.trim() || null,
      ttl_minutes: 120,
    });
    setSessionId(s.session_id);
    return s.session_id;
  };

  const askQuestion = async (rawQ: string) => {
    const clean = rawQ.trim();
    if (!clean || streaming) return;
    if (providerMode === "gemini" && !externalConsent) {
      toast.error("Confirm external provider consent before sending documents to Gemini.");
      return;
    }

    const turnId = `t_${Date.now()}`;
    setTurns((prev) => [...prev, { id: turnId, question: clean, response: null, statusNote: "Connecting stream..." }]);
    setQuestion("");
    setStreaming(true);

    try {
      const sid = await ensureSession();
      const finalResp = await api.ragQueryStream(
        {
          query: clean,
          collection_id: collectionId,
          patient_scope: patientScope.trim() || null,
          session_id: sid,
          provider_mode: providerMode,
          external_provider_consent: externalConsent,
          token_budget: tokenBudget,
          use_reranking: useReranking,
          evidence_strategy: "bm25_sentence",
          sufficiency_mode: "informative_idf",
        },
        {
          onMeta: (m) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === turnId
                  ? { ...t, statusNote: `Draft stream started (${m.verified ? "verified" : "awaiting verification"})` }
                  : t
              )
            );
          },
          onEvidence: (ev) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === turnId
                  ? { ...t, statusNote: `Retrieved ${ev.citations.length} cited passage(s); verifying...` }
                  : t
              )
            );
          },
          onVerification: () => {
            setTurns((prev) =>
              prev.map((t) => (t.id === turnId ? { ...t, statusNote: "Verification complete" } : t))
            );
          },
        }
      );
      setTurns((prev) =>
        prev.map((t) => (t.id === turnId ? { ...t, response: finalResp, statusNote: "" } : t))
      );
      if (finalResp.citations.length > 0) setActiveCitation(finalResp.citations[0]);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Query failed.";
      setTurns((prev) =>
        prev.map((t) => (t.id === turnId ? { ...t, statusNote: "", error: msg } : t))
      );
    } finally {
      setStreaming(false);
    }
  };

  const handleNewConversation = async () => {
    setSessionId(null);
    setTurns([]);
    setActiveCitation(null);
    setContextSnap(null);
    toast.success("Started new isolated conversation.");
  };

  const handleClearConversation = async () => {
    if (sessionId) {
      try {
        await api.resetSession(sessionId);
      } catch {
        // ignore if already expired
      }
    }
    setTurns([]);
    setActiveCitation(null);
    setContextSnap(null);
    toast.success("Conversation history cleared.");
  };

  const handleDeleteSession = async () => {
    if (sessionId) {
      try {
        await api.deleteSession(sessionId);
      } catch {
        // ignore
      }
    }
    setSessionId(null);
    setTurns([]);
    setActiveCitation(null);
    setContextSnap(null);
    setDeleteConfirmOpen(false);
    toast.success("Session deleted.");
  };

  const loadContext = async (requestId: string) => {
    if (requestId.startsWith("ctx_guard_") || requestId.startsWith("err_")) return;
    try {
      const snap = await api.getContextSnapshot(requestId, {
        collection_id: collectionId,
        patient_scope: patientScope.trim() || null,
      });
      setContextSnap(snap);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Context snapshot unavailable.");
    }
  };

  return (
    <div>
      <PageHeader
        title="Ask CareTrace"
        subtitle="Evidence-backed question answering with inline citations, deterministic verification, and session scope isolation."
        meta={
          <StatusBadge tone="accent">
            Mode: {providerMode === "extractive" ? "Evidence Only (No LLM)" : formatLabel(providerMode)}
          </StatusBadge>
        }
        actions={
          <>
            <Button variant="secondary" size="sm" onClick={handleNewConversation}>
              <MessageSquarePlus className="h-3.5 w-3.5" />
              New conversation
            </Button>
            <Button variant="secondary" size="sm" onClick={handleClearConversation} disabled={!turns.length}>
              <RotateCcw className="h-3.5 w-3.5" />
              Clear
            </Button>
            {sessionId && (
              <Button variant="ghost" size="sm" onClick={() => setDeleteConfirmOpen(true)} aria-label="Delete session">
                <Trash2 className="h-3.5 w-3.5 text-err" />
              </Button>
            )}
          </>
        }
      />

      {/* Scope & Provider bar */}
      <div className="mb-4 rounded-md border border-line bg-surface p-3 flex flex-wrap items-end gap-3 text-[12px]">
        <label className="font-medium text-ink-secondary">
          Collection
          <select
            value={collectionId}
            onChange={(e) => setCollectionId(e.target.value)}
            className="mt-1 h-8 block rounded-sm border border-line bg-canvas px-2 font-mono text-[12px] text-ink"
          >
            <option value="synthetic_demo_v2">synthetic_demo_v2 (Clean)</option>
            <option value="synthetic_demo">synthetic_demo (Legacy v1)</option>
            <option value="policy_demo">policy_demo</option>
            <option value="conflict_demo">conflict_demo</option>
            <option value="uploaded">uploaded</option>
          </select>
        </label>
        <label className="font-medium text-ink-secondary">
          Patient scope
          <input
            value={patientScope}
            onChange={(e) => setPatientScope(e.target.value)}
            placeholder="None (all in col.)"
            className="mt-1 h-8 block w-[140px] rounded-sm border border-line bg-canvas px-2 font-mono text-[12px] text-ink"
          />
        </label>
        <label className="font-medium text-ink-secondary">
          Answering mode
          <select
            value={providerMode}
            onChange={(e) => setProviderMode(e.target.value as typeof providerMode)}
            className="mt-1 h-8 block rounded-sm border border-line bg-canvas px-2 text-[12.5px] text-ink"
          >
            <option value="extractive">Evidence Only (Default · Verified)</option>
            <option value="ollama" disabled={!ollamaStatus?.available_now}>
              Local LLM — Ollama {!ollamaStatus?.available_now ? "(Unavailable)" : ""}
            </option>
            <option value="gemini" disabled={!geminiStatus?.available_now}>
              Gemini API {!geminiStatus?.available_now ? "(No API key)" : "(Consent required)"}
            </option>
          </select>
        </label>
        <label className="font-medium text-ink-secondary">
          Token budget
          <select
            value={tokenBudget}
            onChange={(e) => setTokenBudget(Number(e.target.value))}
            className="mt-1 h-8 block rounded-sm border border-line bg-canvas px-2 font-mono text-[12px] text-ink"
          >
            <option value={1024}>1024 tok</option>
            <option value={2048}>2048 tok</option>
            <option value={4096}>4096 tok</option>
          </select>
        </label>
        <label className="inline-flex items-center gap-1.5 h-8 px-2 text-ink-secondary cursor-pointer">
          <input
            type="checkbox"
            checked={useReranking}
            onChange={(e) => setUseReranking(e.target.checked)}
            className="h-3.5 w-3.5 accent-[#0F766E]"
          />
          Cross-Encoder (pool=10)
        </label>
        {providerMode === "gemini" && (
          <label className="inline-flex items-center gap-1.5 h-8 px-2 text-warn cursor-pointer">
            <input
              type="checkbox"
              checked={externalConsent}
              onChange={(e) => setExternalConsent(e.target.checked)}
              className="h-3.5 w-3.5 accent-[#B45309]"
            />
            Consent to send text to Gemini
          </label>
        )}
        {sessionId && (
          <div className="ml-auto font-mono text-[11px] text-ink-muted hidden sm:block">
            session: {sessionId}
          </div>
        )}
      </div>

      {/* Main split: Thread + Evidence Inspector */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="xl:col-span-8 flex flex-col min-w-0 space-y-4">
          {turns.length === 0 ? (
            <div className="rounded-md border border-line bg-surface p-6">
              <EmptyState
                title="Ask a grounded question"
                description="Responses use verbatim excerpts from the active scope in Evidence-Only mode — no LLM hallucinations, no fabricated citations. Follow-up questions reuse authorized session context."
              />
              <div className="mt-4">
                <div className="text-[11.5px] font-semibold uppercase tracking-wider text-ink-muted mb-2">
                  Synthetic demo examples
                </div>
                <div className="flex flex-wrap gap-2">
                  {SAMPLE_QUESTIONS.map((sq) => (
                    <button
                      key={sq.q}
                      type="button"
                      onClick={() => {
                        setCollectionId(sq.col);
                        setPatientScope(sq.scope || "");
                        setQuestion(sq.q);
                      }}
                      className="rounded-sm border border-line bg-canvas px-2.5 py-1.5 text-left text-[12px] text-ink-secondary hover:border-accent hover:text-accent transition-colors"
                    >
                      {sq.q}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div className="space-y-4">
              {turns.map((turn) => {
                const r = turn.response;
                const techOpen = r && expandedTech === r.request_id;
                return (
                  <article key={turn.id} className="rounded-md border border-line bg-surface overflow-hidden">
                    {/* User question header */}
                    <div className="border-b border-line bg-canvas px-4 py-2.5 text-[13.5px] font-medium text-ink">
                      {turn.question}
                    </div>

                    <div className="p-4 space-y-3">
                      {turn.error && (
                        <ErrorBanner
                          message={turn.error}
                          onRetry={() => askQuestion(turn.question)}
                        />
                      )}

                      {!r && !turn.error && (
                        <div className="flex items-center gap-2 text-[12.5px] text-ink-secondary">
                          <span className="h-2 w-2 rounded-full bg-accent animate-pulse" />
                          {turn.statusNote || "Processing..."}
                        </div>
                      )}

                      {r && (
                        <>
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2 flex-wrap">
                              <StatusBadge tone={statusToneFor(r.response_state)}>
                                {formatLabel(r.response_state)}
                              </StatusBadge>
                              {r.verification?.all_citations_valid && (
                                <StatusBadge tone="success">
                                  <ShieldCheck className="h-3 w-3" />
                                  {formatLabel(r.verification.claim_support_status)}
                                </StatusBadge>
                              )}
                              {r.followup_resolved && (
                                <StatusBadge tone="info">Follow-up resolved</StatusBadge>
                              )}
                              <span className="font-mono text-[11px] text-ink-muted">
                                {r.provider_mode} · {formatMs(r.timings_ms.total_ms)}
                              </span>
                            </div>
                            <CopyButton text={r.answer} label="Copy response" />
                          </div>

                          {r.warnings.length > 0 && (
                            <div className="rounded-sm border border-amber-200 bg-warn-subtle px-3 py-2 text-[12px] text-warn flex items-start gap-2">
                              <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                              <div>{r.warnings.join(" ")}</div>
                            </div>
                          )}

                          <AnswerWithCitations
                            text={r.answer}
                            citations={r.citations}
                            onSelectCitation={(cit) => setActiveCitation(cit)}
                          />

                          {/* Cited document chips */}
                          {r.citations.length > 0 && (
                            <div className="flex flex-wrap gap-1.5 pt-2 border-t border-line">
                              {r.citations.map((cit) => (
                                <button
                                  key={cit.citation_id}
                                  type="button"
                                  onClick={() => setActiveCitation(cit)}
                                  className={`rounded-sm border px-2 py-1 text-[11.5px] font-mono transition-colors ${
                                    activeCitation?.citation_id === cit.citation_id
                                      ? "border-accent bg-accent-subtle text-accent"
                                      : "border-line bg-canvas text-ink-secondary hover:border-line-strong"
                                  }`}
                                >
                                  {cit.marker} {cit.document_name} p.{cit.page_number}
                                </button>
                              ))}
                            </div>
                          )}

                          {/* Technical details toggle */}
                          <div className="pt-1 flex items-center gap-3 text-[12px]">
                            <button
                              type="button"
                              onClick={() => {
                                if (techOpen) setExpandedTech(null);
                                else {
                                  setExpandedTech(r.request_id);
                                  loadContext(r.request_id);
                                }
                              }}
                              className="inline-flex items-center gap-1 text-ink-secondary hover:text-ink font-medium"
                            >
                              {techOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                              Inspect context &amp; timings
                            </button>
                          </div>

                          {techOpen && (
                            <div className="rounded-sm border border-line bg-canvas p-3 space-y-2.5 text-[12px]">
                              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono text-[11px]">
                                <div><span className="block text-ink-muted">Retrieval</span>{formatMs(r.timings_ms.retrieval_ms)}</div>
                                <div><span className="block text-ink-muted">Generation</span>{formatMs(r.timings_ms.generation_ms)}</div>
                                <div><span className="block text-ink-muted">Verification</span>{formatMs(r.timings_ms.citation_verification_ms)}</div>
                                <div>
                                  <span className="block text-ink-muted">Tokens used</span>
                                  {r.context_summary ? `${r.context_summary.tokens_used}/${r.context_summary.token_budget}` : "—"}
                                </div>
                              </div>
                              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 font-mono text-[11px] pt-2 border-t border-line">
                                <div><span className="block text-ink-muted">Selected ctx</span>{r.context_summary?.selected_count ?? 0}</div>
                                <div><span className="block text-ink-muted">Excluded ctx</span>{r.context_summary?.excluded_count ?? 0}</div>
                                <div><span className="block text-ink-muted">LLM usage</span>{r.usage.total_tokens ?? "Unavailable"}</div>
                              </div>
                              {r.sufficiency && (
                                <div className="text-[11.5px] text-ink-secondary pt-2 border-t border-line">
                                  Sufficiency: <span className="font-mono">{r.sufficiency.reason}</span> · cov=
                                  <span className="font-mono">{r.sufficiency.content_token_coverage}</span>
                                  {r.sufficiency.idf_weighted_coverage !== null && r.sufficiency.idf_weighted_coverage !== undefined
                                    ? ` · idf_cov=${r.sufficiency.idf_weighted_coverage}`
                                    : ""}
                                </div>
                              )}
                              {contextSnap && contextSnap.request_id === r.request_id && contextSnap.excluded_chunks.length > 0 && (
                                <div className="pt-2 border-t border-line">
                                  <div className="font-semibold text-ink mb-1">Excluded context chunks</div>
                                  <ul className="space-y-1 max-h-[120px] overflow-y-auto ct-scroll font-mono text-[11px]">
                                    {contextSnap.excluded_chunks.map((ec, i) => (
                                      <li key={i} className="text-ink-secondary">
                                        {ec.document_name} p.{ec.page_number} — <span className="text-warn">{ec.reason}</span>
                                      </li>
                                    ))}
                                  </ul>
                                </div>
                              )}
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  </article>
                );
              })}
            </div>
          )}

          {/* Persistent input area (non-overlapping flow below turns!) */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              askQuestion(question);
            }}
            className="rounded-md border border-line bg-surface p-3 flex flex-col sm:flex-row gap-2.5 shadow-xs mt-1"
          >
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder={`Ask about documents in ${collectionId}${patientScope ? ` (${patientScope})` : ""}...`}
              aria-label="Ask CareTrace question"
              className="flex-1 h-9 rounded-sm border border-line bg-canvas px-3 text-[13.5px] text-ink placeholder:text-ink-muted focus:border-accent"
            />
            <Button type="submit" variant="primary" size="sm" className="h-9" disabled={streaming || !question.trim()}>
              <Send className="h-3.5 w-3.5" />
              {streaming ? "Verifying..." : "Ask"}
            </Button>
          </form>
          <p className="text-[11px] text-ink-muted">
            Educational research prototype only — not clinically validated and must not be used for medical diagnoses or treatment recommendations.
          </p>
        </div>

        {/* Right Evidence Inspector */}
        <aside
          aria-label="Evidence inspector"
          className="xl:col-span-4 rounded-md border border-line bg-surface p-4 xl:sticky xl:top-[70px] space-y-3"
        >
          <div className="flex items-center justify-between border-b border-line pb-2.5">
            <h2 className="text-[14px] font-semibold text-ink">Evidence Inspector</h2>
            {activeCitation && <StatusBadge tone="accent">{activeCitation.marker}</StatusBadge>}
          </div>

          {!activeCitation ? (
            <p className="text-[12.5px] text-ink-secondary py-6 text-center">
              Click any inline citation marker (e.g. <span className="font-mono">[1]</span>) to inspect the exact source passage, chunk ID, and page reference.
            </p>
          ) : (
            <div className="space-y-3">
              <div>
                <div className="font-semibold text-[13.5px] text-ink">{activeCitation.document_name}</div>
                <div className="font-mono text-[11px] text-ink-muted mt-0.5">
                  Page {activeCitation.page_number} · Rank #{activeCitation.retrieval_rank} · {activeCitation.document_type}
                </div>
                <div className="font-mono text-[10.5px] text-ink-muted break-all mt-0.5">
                  chunk: {activeCitation.chunk_id}
                </div>
              </div>
              <div className="rounded-sm border border-line bg-canvas p-3 text-[12.5px] leading-relaxed text-ink whitespace-pre-wrap break-words max-h-[360px] overflow-y-auto ct-scroll">
                {activeCitation.original_text}
              </div>
              <div className="flex items-center justify-between gap-2">
                <CopyButton text={activeCitation.original_text} label="Copy passage" />
                <Link
                  to={`/documents?doc=${encodeURIComponent(activeCitation.document_id)}`}
                  className="inline-flex items-center gap-1 text-[12.5px] font-medium text-accent hover:text-accent-hover"
                >
                  Open document <ExternalLink className="h-3.5 w-3.5" />
                </Link>
              </div>
            </div>
          )}
        </aside>
      </div>

      <ConfirmDialog
        open={deleteConfirmOpen}
        onOpenChange={setDeleteConfirmOpen}
        title="Delete conversation session?"
        description="Removes the session and all stored turn history from SQLite immediately."
        confirmLabel="Delete session"
        destructive
        onConfirm={handleDeleteSession}
      />
    </div>
  );
}
