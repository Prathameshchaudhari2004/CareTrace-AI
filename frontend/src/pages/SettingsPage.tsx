import { useQuery } from "@tanstack/react-query";
import { RotateCcw } from "lucide-react";
import { toast } from "sonner";
import {
  Button,
  PageHeader,
  StatusBadge,
  statusToneFor,
} from "@/components/ui";
import { usePreferences } from "@/hooks/usePreferences";
import { api } from "@/services/api";
import type { RetrievalStrategy } from "@/types/api";
import { formatLabel } from "@/utils/format";

export default function SettingsPage() {
  const { prefs, updatePrefs, resetPrefs } = usePreferences();

  const healthQ = useQuery({ queryKey: ["system-health"], queryFn: api.health });
  const ragHealthQ = useQuery({ queryKey: ["rag-health"], queryFn: api.ragHealth });

  const h = healthQ.data;
  const rh = ragHealthQ.data;

  return (
    <div className="max-w-4xl">
      <PageHeader
        title="Settings"
        subtitle="Browser-local workspace preferences are clearly separated from read-only backend runtime configuration. No secrets are stored in browser storage."
        actions={
          <Button
            variant="secondary"
            size="sm"
            onClick={() => {
              resetPrefs();
              toast.success("Browser preferences reset to defaults.");
            }}
          >
            <RotateCcw className="h-3.5 w-3.5" /> Reset browser defaults
          </Button>
        }
      />

      <div className="space-y-6">
        {/* General (Browser local) */}
        <section className="rounded-md border border-line bg-surface p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-line pb-2.5">
            <h2 className="text-[15px] font-semibold text-ink">General</h2>
            <StatusBadge tone="neutral">Browser preference</StatusBadge>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <label className="text-[12.5px] font-medium text-ink-secondary">
              Default collection
              <select
                value={prefs.defaultCollection}
                onChange={(e) => updatePrefs({ defaultCollection: e.target.value })}
                className="mt-1.5 h-9 w-full rounded-sm border border-line bg-canvas px-2.5 font-mono text-[12px] text-ink"
              >
                <option value="synthetic_demo_v2">synthetic_demo_v2</option>
                <option value="synthetic_demo">synthetic_demo</option>
                <option value="policy_demo">policy_demo</option>
                <option value="conflict_demo">conflict_demo</option>
                <option value="nfcorpus">nfcorpus</option>
                <option value="uploaded">uploaded</option>
              </select>
            </label>
            <label className="text-[12.5px] font-medium text-ink-secondary">
              Table density
              <select
                value={prefs.tableDensity}
                onChange={(e) => updatePrefs({ tableDensity: e.target.value as "compact" | "comfortable" })}
                className="mt-1.5 h-9 w-full rounded-sm border border-line bg-canvas px-2.5 text-[13px] text-ink"
              >
                <option value="comfortable">Comfortable</option>
                <option value="compact">Compact</option>
              </select>
            </label>
            <label className="flex items-center gap-2 text-[12.5px] font-medium text-ink-secondary pt-6 cursor-pointer">
              <input
                type="checkbox"
                checked={prefs.sidebarCollapsed}
                onChange={(e) => updatePrefs({ sidebarCollapsed: e.target.checked })}
                className="h-4 w-4 accent-[#0F766E]"
              />
              Collapse sidebar by default
            </label>
          </div>
        </section>

        {/* Retrieval defaults (Browser local) */}
        <section className="rounded-md border border-line bg-surface p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-line pb-2.5">
            <h2 className="text-[15px] font-semibold text-ink">Retrieval Defaults</h2>
            <StatusBadge tone="neutral">Browser preference</StatusBadge>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <label className="text-[12.5px] font-medium text-ink-secondary">
              Strategy
              <select
                value={prefs.defaultStrategy}
                onChange={(e) => updatePrefs({ defaultStrategy: e.target.value as RetrievalStrategy })}
                className="mt-1.5 h-9 w-full rounded-sm border border-line bg-canvas px-2 text-[12.5px] text-ink"
              >
                <option value="hybrid">Hybrid RRF</option>
                <option value="bm25">BM25</option>
                <option value="dense">Dense FAISS</option>
                <option value="hybrid_rerank">Hybrid + Rerank</option>
              </select>
            </label>
            <label className="text-[12.5px] font-medium text-ink-secondary">
              RRF k
              <input
                type="number"
                value={prefs.defaultRrfK}
                onChange={(e) => updatePrefs({ defaultRrfK: Number(e.target.value) || 30 })}
                className="mt-1.5 h-9 w-full rounded-sm border border-line bg-canvas px-2.5 font-mono text-[12.5px] text-ink"
              />
            </label>
            <label className="text-[12.5px] font-medium text-ink-secondary">
              Candidate depth
              <input
                type="number"
                value={prefs.defaultCandidateDepth}
                onChange={(e) => updatePrefs({ defaultCandidateDepth: Number(e.target.value) || 100 })}
                className="mt-1.5 h-9 w-full rounded-sm border border-line bg-canvas px-2.5 font-mono text-[12.5px] text-ink"
              />
            </label>
            <label className="text-[12.5px] font-medium text-ink-secondary">
              Default Top K
              <input
                type="number"
                value={prefs.defaultTopK}
                onChange={(e) => updatePrefs({ defaultTopK: Number(e.target.value) || 10 })}
                className="mt-1.5 h-9 w-full rounded-sm border border-line bg-canvas px-2.5 font-mono text-[12.5px] text-ink"
              />
            </label>
          </div>
          <label className="text-[12.5px] font-medium text-ink-secondary block max-w-[200px]">
            Context token budget
            <select
              value={prefs.defaultTokenBudget}
              onChange={(e) => updatePrefs({ defaultTokenBudget: Number(e.target.value) })}
              className="mt-1.5 h-9 w-full rounded-sm border border-line bg-canvas px-2.5 font-mono text-[12px] text-ink"
            >
              <option value={1024}>1024 tokens</option>
              <option value={2048}>2048 tokens</option>
              <option value={4096}>4096 tokens</option>
            </select>
          </label>
        </section>

        {/* Answer Generation Providers (Read-only from backend) */}
        <section className="rounded-md border border-line bg-surface p-5 space-y-3">
          <div className="flex items-center justify-between border-b border-line pb-2.5">
            <h2 className="text-[15px] font-semibold text-ink">Answer Generation Providers</h2>
            <StatusBadge tone="info">Backend read-only</StatusBadge>
          </div>
          <ul className="divide-y divide-line">
            {(rh?.providers || []).map((p) => (
              <li key={p.name} className="py-3 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
                <div className="min-w-0">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="font-semibold text-[13.5px] text-ink">{formatLabel(p.name)}</span>
                    <StatusBadge tone={p.available_now ? "success" : "neutral"}>
                      {p.available_now ? "Available" : "Unavailable"}
                    </StatusBadge>
                    {p.live_tested && <StatusBadge tone="accent">Live-verified</StatusBadge>}
                    {p.requires_consent && <StatusBadge tone="warning">Consent gated</StatusBadge>}
                  </div>
                  <p className="text-[12.5px] text-ink-secondary mt-0.5">{p.note}</p>
                </div>
                <span className="font-mono text-[11px] text-ink-muted shrink-0">
                  {p.models.length ? p.models.join(", ") : "no models active"}
                </span>
              </li>
            ))}
          </ul>
        </section>

        {/* System Health */}
        <section className="rounded-md border border-line bg-surface p-5 space-y-3">
          <div className="flex items-center justify-between border-b border-line pb-2.5">
            <h2 className="text-[15px] font-semibold text-ink">System Health</h2>
            <StatusBadge tone={statusToneFor(h?.status)}>
              {h ? "Connected" : "Checking / Offline"}
            </StatusBadge>
          </div>
          {h ? (
            <dl className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-[12.5px]">
              <div className="rounded-sm border border-line bg-canvas px-3 py-2">
                <dt className="text-ink-muted">Environment</dt>
                <dd className="font-mono text-ink mt-0.5">{h.environment}</dd>
              </div>
              <div className="rounded-sm border border-line bg-canvas px-3 py-2">
                <dt className="text-ink-muted">Tesseract OCR</dt>
                <dd className="font-mono text-ink mt-0.5">
                  {h.tesseract_available ? `Installed (${h.tesseract_version || "ok"})` : "Not installed"}
                </dd>
              </div>
              <div className="rounded-sm border border-line bg-canvas px-3 py-2">
                <dt className="text-ink-muted">System Memory</dt>
                <dd className="font-mono text-ink mt-0.5">
                  {h.memory_available_gb} GB free / {h.memory_total_gb} GB total
                </dd>
              </div>
              <div className="rounded-sm border border-line bg-canvas px-3 py-2">
                <dt className="text-ink-muted">User Vector Index</dt>
                <dd className="font-mono text-ink mt-0.5">
                  {rh?.indexes?.user_index_state || "unknown"} (v{rh?.indexes?.user_index_version ?? "—"})
                </dd>
              </div>
            </dl>
          ) : (
            <p className="text-[13px] text-ink-secondary">Backend status unavailable.</p>
          )}
        </section>

        {/* Privacy Notice */}
        <section className="rounded-md border border-line bg-surface p-5 space-y-2 text-[13px] text-ink-secondary">
          <h2 className="text-[15px] font-semibold text-ink">Privacy &amp; Limitations</h2>
          <p>
            CareTrace AI is an educational research prototype running locally. It is <strong>not</strong> clinically validated, <strong>not</strong> HIPAA compliant, and must never process real private patient records.
          </p>
          <p>
            API credentials (<span className="font-mono">GEMINI_API_KEY</span>) are managed exclusively via backend environment variables and are never exposed or stored in <span className="font-mono">localStorage</span>.
          </p>
        </section>
      </div>
    </div>
  );
}
