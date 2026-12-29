import { describe, expect, it } from "vitest";
import {
  deltaPolarity,
  formatBytes,
  formatMetric,
  formatMs,
  formatPercent,
  splitHighlightParts,
} from "@/utils/format";

describe("format utilities", () => {
  it("renders null/undefined/empty values honestly as Unavailable", () => {
    expect(formatMetric(null)).toBe("Unavailable");
    expect(formatMetric(undefined)).toBe("Unavailable");
    expect(formatMetric("")).toBe("Unavailable");
    expect(formatPercent(null)).toBe("Unavailable");
    expect(formatMs(null)).toBe("Unavailable");
    expect(formatBytes(null)).toBe("Unavailable");
  });

  it("formats numeric metrics, percentages, bytes, and latencies accurately", () => {
    expect(formatMetric(0.33284, 4)).toBe("0.3328");
    expect(formatPercent(0.75, 1)).toBe("75.0%");
    expect(formatMs(46.84, 1)).toBe("46.8 ms");
    expect(formatMs(2565.9, 1)).toBe("2.57 s");
    expect(formatBytes(2048)).toBe("2.0 KB");
  });

  it("uses correct improvement direction for lower-is-better vs higher-is-better metrics", () => {
    expect(deltaPolarity("ndcg@10", 0.05)).toBe("positive");
    expect(deltaPolarity("ndcg@10", -0.05)).toBe("negative");
    expect(deltaPolarity("p95_latency_ms", -15)).toBe("positive");
    expect(deltaPolarity("p95_latency_ms", 120)).toBe("negative");
    expect(deltaPolarity("incorrect_abstention_rate", 0.05)).toBe("negative");
    expect(deltaPolarity("mrr@10", 0)).toBe("neutral");
  });

  it("escapes regex metacharacters cleanly when splitting highlight spans", () => {
    const parts = splitHighlightParts("HbA1c (6.1%) matched.", "hba1c (6.1%)");
    expect(parts.some((p) => p.hit && p.text.toLowerCase() === "hba1c")).toBe(true);
    expect(parts.map((p) => p.text).join("")).toBe("HbA1c (6.1%) matched.");
  });
});
