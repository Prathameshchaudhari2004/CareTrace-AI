/** Formatting helpers enforcing honest null/unavailable handling and tabular consistency. */

export function formatMetric(value: number | string | null | undefined, digits = 4): string {
  if (value === null || value === undefined || value === "") return "Unavailable";
  const num = typeof value === "number" ? value : Number(value);
  if (Number.isNaN(num)) return String(value);
  return num.toFixed(digits);
}

export function formatPercent(value: number | string | null | undefined, digits = 1): string {
  if (value === null || value === undefined || value === "") return "Unavailable";
  const num = typeof value === "number" ? value : Number(value);
  if (Number.isNaN(num)) return "Unavailable";
  return `${(num * 100).toFixed(digits)}%`;
}

export function formatMs(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "Unavailable";
  if (value >= 1000) return `${(value / 1000).toFixed(2)} s`;
  return `${value.toFixed(digits)} ms`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || Number.isNaN(bytes)) return "Unavailable";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return "Unavailable";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function formatShortDate(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleDateString("en-US", { month: "short", day: "numeric" });
}

export function formatLabel(raw: string | null | undefined): string {
  if (!raw) return "Unknown";
  return raw
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

export function shortId(id: string | null | undefined, keep = 16): string {
  if (!id) return "—";
  return id.length <= keep ? id : `${id.slice(0, keep)}...`;
}

export function isLowerBetterMetric(metricKey: string): boolean {
  const k = metricKey.toLowerCase();
  return k.includes("latency") || k.includes("cost") || k.includes("incorrect_abstention") || k.includes("error");
}

export function deltaPolarity(metricKey: string, absDiff: number): "positive" | "negative" | "neutral" {
  if (Math.abs(absDiff) < 1e-7) return "neutral";
  const lowerBetter = isLowerBetterMetric(metricKey);
  if (lowerBetter) return absDiff < 0 ? "positive" : "negative";
  return absDiff > 0 ? "positive" : "negative";
}

/** Escape regex metacharacters cleanly before highlighting matched terms safely as React nodes. */
export function splitHighlightParts(text: string, query: string): Array<{ text: string; hit: boolean }> {
  const terms = Array.from(
    new Set(
      (query || "")
        .toLowerCase()
        .split(/[^a-z0-9]+/)
        .filter((t) => t.length >= 2)
    )
  ).slice(0, 12);
  if (!terms.length || !text) return [{ text, hit: false }];
  const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const re = new RegExp(`(${escaped.join("|")})`, "gi");
  const parts = text.split(re);
  const termSet = new Set(terms);
  return parts
    .filter((p) => p.length > 0)
    .map((p) => ({ text: p, hit: termSet.has(p.toLowerCase()) }));
}
