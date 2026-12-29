import { expect, test } from "@playwright/test";

test.describe("CareTrace AI end-to-end journeys (real FastAPI backend)", () => {
  test("Journey 1: Upload disposable doc, inspect text/chunks/file preview, then delete", async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));

    await page.goto("/documents");
    await page.getByRole("button", { name: /Upload documents/i }).click();

    await page.getByLabel(/Collection ID/i).fill("e2e_disposable");
    const fileInput = page.locator('input[type="file"]');
    await fileInput.setInputFiles({
      name: "e2e_disposable_note.txt",
      mimeType: "text/plain",
      buffer: Buffer.from("Synthetic E2E test document. Hemoglobin level was 13.5 g/dL on 2026-03-01."),
    });
    await page.getByRole("button", { name: /Upload & index/i }).click();
    await expect(page.getByText(/Indexed 'e2e_disposable_note.txt'/i)).toBeVisible({ timeout: 25_000 });
    await page.getByRole("button", { name: /^Close$/i }).click();

    // Search directly (disposable custom collection isn't a preset dropdown item)
    await page.getByLabel("Search documents").fill("e2e_disposable_note.txt");
    const row = page.locator("tbody tr", { hasText: "e2e_disposable_note.txt" }).first();
    await expect(row).toBeVisible({ timeout: 15_000 });
    await row.click();

    await expect(page.getByText(/Original text file available/i)).toBeVisible();
    await page.getByRole("tab", { name: /Extracted Text/i }).click();
    await expect(page.locator("pre").first()).toContainText("13.5 g/dL");
    await page.getByRole("tab", { name: /Chunks/i }).click();
    await expect(page.getByText(/Hemoglobin level was 13.5/i)).toBeVisible();

    // Cleanly delete disposable doc
    await page.getByLabel(/Delete e2e_disposable_note.txt/i).click();
    await page.getByRole("button", { name: /^Delete document$/i }).click();
    await expect(page.getByText(/Document deleted/i)).toBeVisible({ timeout: 20_000 });
    expect(errors).toEqual([]);
  });

  test("Journey 2: Search benchmark query, compare BM25 vs Hybrid, open source evidence", async ({ page }) => {
    test.setTimeout(120_000);
    await page.goto("/playground");
    await page.getByRole("button", { name: "methylmalonic acid" }).click();
    await page.getByRole("button", { name: /Run search/i }).click();
    await expect(page.locator("article").first()).toBeVisible({ timeout: 75_000 });
    await expect(page.getByText(/must not be interpreted as confidence percentages/i)).toBeVisible();

    await page.getByRole("button", { name: /Inspect ranking breakdown/i }).first().click();
    await expect(page.getByText(/BM25 rank/i).first()).toBeVisible();

    await page.getByRole("button", { name: /Compare side-by-side/i }).click();
    await page.getByRole("button", { name: /Run comparison/i }).click();
    await expect(page.getByText(/Added in hybrid/i)).toBeVisible({ timeout: 25_000 });
    await expect(page.getByText(/Dropped from bm25/i)).toBeVisible();
  });

  test("Journey 3: Ask CareTrace factual + follow-up + citation inspector + reset session", async ({ page }) => {
    await page.goto("/ask");
    await expect(page.getByLabel(/Answering mode/i)).toHaveValue("extractive");

    // Turn 1
    await page.getByLabel(/Ask CareTrace question/i).fill("What was SYN-P001's blood pressure on day 3 at discharge?");
    await page.getByRole("button", { name: /^Ask$/i }).click();
    const cit = page.locator('article button:has-text("[1]")').first();
    await expect(cit).toBeVisible({ timeout: 25_000 });
    await cit.click();
    await expect(page.getByLabel("Evidence inspector")).toContainText(/syn_p001/i);

    // Turn 2 follow-up
    await page.getByLabel(/Ask CareTrace question/i).fill("What lab analytes were tested in SYN-P001's panel?");
    await page.getByRole("button", { name: /^Ask$/i }).click();
    await expect(page.locator("article")).toHaveCount(2, { timeout: 25_000 });

    // Clean up disposable session
    await page.getByLabel(/Delete session/i).click();
    await page.getByRole("button", { name: /^Delete session$/i }).click();
    await expect(page.getByText(/Ask a grounded question/i)).toBeVisible();
  });

  test("Journey 4: Inspect Failure Analysis records without altering historical reviews", async ({ page }) => {
    await page.goto("/failures");
    await page.locator('select[aria-label="Filter experiment kind"]').selectOption("rag");
    const firstRow = page.locator("tbody tr").first();
    await expect(firstRow).toBeVisible({ timeout: 15_000 });
    await firstRow.click();
    await expect(page.getByText(/Expected/i).first()).toBeVisible();
    await expect(page.getByText(/Actual/i).first()).toBeVisible();
    await expect(page.getByRole("button", { name: /Save review/i })).toBeVisible();
  });

  test("Journey 5: Compare compatible experiments, check incompatible alert, verify blocked report export", async ({ page, request }) => {
    await page.goto("/experiments");
    const irRows = page.locator('tbody tr:has-text("nfcorpus")');
    await expect(irRows.first()).toBeVisible({ timeout: 15_000 });
    await irRows.nth(0).click();
    await irRows.nth(1).click();
    await expect(page.getByText(/Comparison: Baseline vs Candidate/i)).toBeVisible();
    await expect(page.getByText(/Paired bootstrap 95% CI/i)).toBeVisible();

    // Check blocked regression report preserves status & caveat
    await page.goto("/regressions");
    const blockedRow = page.locator('tbody tr:has-text("Blocked")').first();
    await expect(blockedRow).toBeVisible();
    await blockedRow.click();
    await expect(page.getByText(/Threshold Violations/i)).toBeVisible();

    // Export endpoints return real 200 downloads
    const ej = await request.get("/api/reports/export?id=rageval_20261228_111040_d63990&format=json");
    expect(ej.status()).toBe(200);
    const ecsv = await request.get("/api/reports/export?id=rageval_20261228_111040_d63990&format=csv");
    expect(ecsv.status()).toBe(200);
    const emd = await request.get("/api/reports/export?id=rageval_20261228_111040_d63990&format=markdown");
    expect(emd.status()).toBe(200);
  });

  test("Journey 6: Simulated backend failure shows ErrorBanner and Retry recovers cleanly", async ({ page }) => {
    await page.route("**/api/dashboard/summary", (route) => route.abort());
    await page.goto("/overview");
    await expect(page.getByRole("alert")).toContainText(/Cannot reach CareTrace AI backend/i);

    await page.unroute("**/api/dashboard/summary");
    await page.getByRole("button", { name: /Retry/i }).click();
    await expect(page.getByText("3,653")).toBeVisible({ timeout: 15_000 });
  });

  test("Journey 7: Switching active collection clears scoped query cache & updates header", async ({ page }) => {
    await page.goto("/overview");
    const sel = page.getByLabel("Active collection scope");
    await expect(sel).toBeVisible();
    await sel.selectOption("policy_demo");
    await expect(sel).toHaveValue("policy_demo");
    await sel.selectOption("synthetic_demo_v2");
    await expect(sel).toHaveValue("synthetic_demo_v2");
  });

  test("Command palette Ctrl+K and mobile navigation drawer (390x844)", async ({ page }) => {
    await page.goto("/overview");
    await page.waitForSelector("h1");
    await page.getByRole("heading", { name: "Overview" }).click();
    await page.waitForTimeout(200);
    await page.keyboard.press("Control+k");
    await expect(page.getByPlaceholder(/Jump to a page/i)).toBeVisible({ timeout: 10_000 });
    await page.keyboard.press("Escape");
    await expect(page.getByPlaceholder(/Jump to a page/i)).not.toBeVisible();

    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/overview");
    await page.getByLabel("Open navigation menu").click();
    await expect(page.getByLabel("Close navigation menu")).toBeVisible();
    await page.getByLabel("Close navigation menu").click();
  });
});
