import { chromium } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";

const mode = process.argv[2] === "before" ? "before" : "final";
const outDir =
  mode === "before"
    ? path.resolve("..", "docs", "screenshots", "before")
    : path.resolve("..", "docs", "screenshots");

fs.mkdirSync(outDir, { recursive: true });

const BASE = "http://127.0.0.1:5173";

async function waitStable(page) {
  await page.waitForLoadState("networkidle").catch(() => {});
  await page.waitForTimeout(450);
}

async function run() {
  const browser = await chromium.launch({ headless: true });
  const consoleErrors = [];
  const failedRequests = [];

  try {
    const context = await browser.newContext({ viewport: { width: 1366, height: 768 } });
    const page = await context.newPage();

    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(`${page.url()} :: ${msg.text()}`);
    });
    page.on("response", (res) => {
      if (res.status() >= 400 && !res.url().includes("/favicon")) {
        failedRequests.push(`${res.status()} ${res.url()}`);
      }
    });

    // Measure initial load timing
    const t0 = Date.now();
    await page.goto(`${BASE}/overview`, { waitUntil: "networkidle" });
    await page.waitForSelector("h1");
    await page.waitForTimeout(600);
    const loadMs = Date.now() - t0;

    // 1. Overview (1366x768 laptop target)
    await page.screenshot({ path: path.join(outDir, "01-overview.png"), fullPage: mode === "before" });

    // 2. Document Library
    await page.goto(`${BASE}/documents`, { waitUntil: "networkidle" });
    await page.waitForTimeout(400);
    await page.locator('select[aria-label="Filter by collection"]').selectOption("synthetic_demo_v2");
    await waitStable(page);
    await page.screenshot({ path: path.join(outDir, "02-document-library.png") });

    // 3. Document Preview (open synthetic PDF preview & verify /file HTTP 200!)
    const pdfRow = page.getByText("syn_p001_discharge_summary.pdf").first();
    if (await pdfRow.isVisible().catch(() => false)) {
      await pdfRow.click();
      await waitStable(page);
      await page.waitForTimeout(500);
    }
    await page.screenshot({ path: path.join(outDir, "03-document-preview.png") });

    // 4. Retrieval Playground (REAL NFCorpus query: methylmalonic acid)
    await page.goto(`${BASE}/playground`, { waitUntil: "networkidle" });
    await page.waitForTimeout(300);
    await page.getByRole("button", { name: "methylmalonic acid" }).click();
    await page.getByRole("button", { name: /Run search/i }).click();
    await page.waitForSelector("article", { timeout: 75_000 }).catch(() => {});
    await waitStable(page);
    await page.screenshot({ path: path.join(outDir, "04-retrieval-playground.png") });

    // 5. Retrieval Comparison (BM25 vs Hybrid)
    await page.getByRole("button", { name: /Compare side-by-side/i }).click();
    await page.getByRole("button", { name: /Run comparison/i }).click();
    await page.getByText(/Added in hybrid/i).waitFor({ timeout: 60_000 }).catch(() => {});
    await waitStable(page);
    await page.screenshot({ path: path.join(outDir, "05-retrieval-comparison.png") });

    // 6. Ask CareTrace + 7. Citation Inspector (disposable session, deleted afterward!)
    await page.goto(`${BASE}/ask`, { waitUntil: "networkidle" });
    await page.waitForTimeout(300);
    const input = page.getByLabel(/Ask CareTrace question/i);
    await input.fill("What was SYN-P001's blood pressure on day 3 at discharge?");
    await page.getByRole("button", { name: /^Ask$/i }).click();
    await page.waitForSelector('button:has-text("[1]")', { timeout: 25_000 }).catch(() => {});
    await waitStable(page);
    await page.screenshot({ path: path.join(outDir, "06-ask-caretrace.png") });

    const citBtn = page.locator('article button:has-text("[1]")').first();
    if (await citBtn.isVisible().catch(() => false)) {
      await citBtn.click();
      await page.waitForTimeout(300);
    }
    const techBtn = page.getByRole("button", { name: /Inspect context & timings/i }).first();
    if (await techBtn.isVisible().catch(() => false)) {
      await techBtn.click();
      await waitStable(page);
    }
    await page.screenshot({ path: path.join(outDir, "07-citation-inspector.png") });

    // Clean up disposable session via UI
    const delBtn = page.getByLabel(/Delete session/i);
    if (await delBtn.isVisible().catch(() => false)) {
      await delBtn.click();
      await page.getByRole("button", { name: /Delete session/i }).click();
      await page.waitForTimeout(250);
    }

    // 8. Evaluation Lab
    await page.goto(`${BASE}/evaluations`, { waitUntil: "networkidle" });
    await waitStable(page);
    await page.screenshot({ path: path.join(outDir, "08-evaluation-lab.png") });

    // 9. Experiment History
    await page.goto(`${BASE}/experiments`, { waitUntil: "networkidle" });
    await waitStable(page);
    await page.screenshot({ path: path.join(outDir, "09-experiment-history.png") });

    // 10. Experiment Comparison (pick 2 compatible NFCorpus retrieval runs!)
    const irRows = page.locator('tbody tr:has-text("nfcorpus")');
    const irCount = await irRows.count();
    if (irCount >= 2) {
      await irRows.nth(0).click();
      await irRows.nth(1).click();
      await page.getByText(/Comparison: Baseline vs Candidate/i).waitFor({ timeout: 10_000 }).catch(() => {});
      await waitStable(page);
      await page.locator('section:has-text("Comparison: Baseline vs Candidate")').scrollIntoViewIfNeeded().catch(() => {});
      await page.waitForTimeout(250);
    }
    await page.screenshot({ path: path.join(outDir, "10-experiment-comparison.png") });

    // 11. Failure Analysis
    await page.goto(`${BASE}/failures`, { waitUntil: "networkidle" });
    await page.locator('select[aria-label="Filter experiment kind"]').selectOption("rag");
    await waitStable(page);
    const firstFail = page.locator("tbody tr").first();
    if (await firstFail.isVisible().catch(() => false)) {
      await firstFail.click();
      await waitStable(page);
    }
    await page.screenshot({ path: path.join(outDir, "11-failure-analysis.png") });

    // 12. Regression Reports (select blocked report!)
    await page.goto(`${BASE}/regressions`, { waitUntil: "networkidle" });
    await waitStable(page);
    const blockedRow = page.locator('tbody tr:has-text("Blocked")').first();
    if (await blockedRow.isVisible().catch(() => false)) {
      await blockedRow.click();
      await waitStable(page);
    }
    await page.screenshot({ path: path.join(outDir, "12-regression-reports.png") });

    // 13. Settings
    await page.goto(`${BASE}/settings`, { waitUntil: "networkidle" });
    await waitStable(page);
    await page.screenshot({ path: path.join(outDir, "13-settings.png") });

    // Mobile checks (390x844)
    const mobCtx = await browser.newContext({ viewport: { width: 390, height: 844 } });
    const mobPage = await mobCtx.newPage();
    await mobPage.goto(`${BASE}/overview`, { waitUntil: "networkidle" });
    await waitStable(mobPage);
    await mobPage.screenshot({ path: path.join(outDir, "14-mobile-overview.png") });

    await mobPage.goto(`${BASE}/ask`, { waitUntil: "networkidle" });
    await waitStable(mobPage);
    await mobPage.screenshot({ path: path.join(outDir, "15-mobile-ask-caretrace.png") });

    // Responsive overflow check across all 7 required viewports
    const viewports = [
      [1920, 1080],
      [1440, 900],
      [1366, 768],
      [1024, 768],
      [768, 1024],
      [390, 844],
      [360, 800],
    ];
    const overflowReport = [];
    for (const [w, h] of viewports) {
      await page.setViewportSize({ width: w, height: h });
      await page.goto(`${BASE}/overview`, { waitUntil: "networkidle" });
      await page.waitForTimeout(250);
      const dims = await page.evaluate(() => ({
        scrollW: document.documentElement.scrollWidth,
        innerW: window.innerWidth,
      }));
      overflowReport.push({ viewport: `${w}x${h}`, ...dims, overflow: dims.scrollW > dims.innerW + 1 });
    }

    // Grab perf metrics on Overview
    await page.setViewportSize({ width: 1366, height: 768 });
    await page.goto(`${BASE}/overview`, { waitUntil: "networkidle" });
    const perf = await page.evaluate(() => {
      const nav = performance.getEntriesByType("navigation")[0];
      const resources = performance.getEntriesByType("resource");
      return {
        domContentLoadedMs: nav ? Math.round(nav.domContentLoadedEventEnd) : null,
        loadEventMs: nav ? Math.round(nav.loadEventEnd) : null,
        resourceCount: resources.length,
        jsHeapMb: performance.memory ? Math.round(performance.memory.usedJSHeapSize / (1024 * 1024)) : null,
      };
    });

    console.log(
      JSON.stringify(
        {
          mode,
          outDir,
          initialOverviewLoadMs: loadMs,
          perf,
          overflowReport,
          consoleErrorCount: consoleErrors.length,
          consoleErrors,
          failedRequestCount: failedRequests.length,
          failedRequests,
        },
        null,
        2
      )
    );
  } finally {
    await browser.close();
  }
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
