// E2E smoke tests — Phase P1.6, task 1.6.7.
//
// WHAT THIS PROVES: the exact thing Gate P1.6 requires — a browser can
// upload a video, watch it progress, and read a verdict, with ZERO
// console errors on the happy path (test T6) — plus the two failure
// paths (T2 invalid file; the API contract behind them).
//
// WHY A REAL BROWSER AND NOT JUST pytest: tests/test_api.py already
// pins the HTTP contract. What it cannot see is React rendering, the
// 1.5s poller actually ticking, or an exception in an effect — those
// only exist in a browser.
//
// Run:  cd frontend && npx playwright test
import { test, expect } from "@playwright/test";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const VIDEO = path.join(here, "..", "..", "data", "testkit", "original_000.mp4");

// Display labels AS RENDERED by ResultPage.jsx — note the third one.
// The API's verdict value is "Manipulated", but the UI deliberately
// shows "Likely Manipulated" (ResultPage.jsx VERDICT_STYLE). Matching on
// the API value instead of the rendered text is why this assertion only
// ever passed while the untrained model returned "Inconclusive" for
// everything: the moment the trained model said "Manipulated", the
// rendered text stopped matching the list.
const VERDICT_LABELS = ["Likely Authentic", "Inconclusive", "Likely Manipulated"];

/** Collect console errors + uncaught exceptions for the whole test. */
function trackErrors(page) {
  const errors = [];
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(`console: ${msg.text()}`);
  });
  page.on("pageerror", (err) => errors.push(`pageerror: ${err.message}`));
  return errors;
}

test.describe("happy path", () => {
  test("upload -> progress -> verdict, zero console errors (T1 + T6)", async ({ page }) => {
    const errors = trackErrors(page);

    await page.goto("/");
    await expect(page.getByRole("heading", { name: "DeepTrace" })).toBeVisible();

    // the file input is visually hidden (drag-and-drop is the UI), but
    // Playwright can set files on it directly — same code path as a drop

    // capture the API's own result payload so we can check the UI against it
    let apiResult = null;
    page.on("response", async (res) => {
      if (/\/api\/scans\/[0-9a-f]{16}\/results$/.test(res.url())) {
        try { apiResult = await res.json(); } catch { /* body already read */ }
      }
    });

    await page.setInputFiles('input[type="file"]', VIDEO);

    // progress view must appear WITHOUT a page reload (T1)
    await expect(page.getByText(/updates by itself/)).toBeVisible({ timeout: 15_000 });

    // ...and the result must appear by itself when polling sees `done`
    await expect(page.getByText("VIDEO SCORE")).toBeVisible({ timeout: 90_000 });

    // verdict is one of the three labels the UI actually renders
    // (never a free-form string)
    const verdict = page.locator("p").filter({ hasText: new RegExp(`^(${VERDICT_LABELS.join("|")})$`) });
    await expect(verdict.first()).toBeVisible();

    // A warning must be SHOWN whenever the API reported one, and must NOT
    // be shown when it didn't (1.6.6: surface it, never hide it).
    //
    // Asserting the literal text "MODEL IS NOT TRAINED" here used to be
    // right and became wrong the moment the trained checkpoint landed —
    // the banner correctly disappeared. Tying the assertion to the API's
    // own `warning` field makes it true in both states instead of
    // encoding one era's expectation.
    expect(apiResult, "results response was never captured").not.toBeNull();
    const banner = page.getByText(/MODEL IS NOT TRAINED/);
    if (apiResult.warning) {
      await expect(banner).toBeVisible();
    } else {
      await expect(banner).toHaveCount(0);
    }

    // frame bars rendered: one list item per scored frame
    const bars = page.locator("ol li").filter({ hasText: /^\s*#\d+/ });
    expect(await bars.count()).toBeGreaterThan(0);

    // reset works and returns to the upload view
    await page.getByRole("button", { name: "Analyse another video" }).click();
    await expect(page.getByText(/Drag a video here/)).toBeVisible();

    // T6: the entire happy path logged NOTHING to console.error
    expect(errors, errors.join("\n")).toEqual([]);
  });
});

test.describe("failure paths", () => {
  test("T2: non-video file -> inline error, no crash, no console errors", async ({ page }) => {
    const errors = trackErrors(page);

    await page.goto("/");
    await page.setInputFiles('input[type="file"]', {
      name: "not_a_video.txt",
      mimeType: "text/plain",
      buffer: Buffer.from("hello"),
    });

    // inline alert, still on the upload page, page still usable
    await expect(page.getByRole("alert")).toContainText(/not a supported video type/);
    await expect(page.getByText(/Drag a video here/)).toBeVisible();

    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("T4: unknown scan id from the API shows a sentence, not a crash", async ({ page }) => {
    // contract check through the browser's own fetch: 404 body shape
    const res = await page.request.get("/api/scans/doesnotexist");
    expect(res.status()).toBe(404);
    const body = await res.json();
    expect(body.detail).toContain("doesnotexist");
  });
});

// P1.7: history survives a restart (the DB, not the page) and the PDF
// report downloads from the UI (task 1.7.4 "Download works from UI").
test.describe("P1.7 history + report", () => {
  test("result -> History -> re-open the same result -> PDF downloads", async ({ page }) => {
    const errors = trackErrors(page);

    // 1. produce one finished scan
    await page.goto("/");
    await page.setInputFiles('input[type="file"]', VIDEO);
    await expect(page.getByText("VIDEO SCORE")).toBeVisible({ timeout: 90_000 });
    const scoreText = await page.locator("p").filter({ hasText: /^\d\.\d{4}$/ }).first().textContent();

    // 2. go to History from the result page
    await page.getByRole("button", { name: "History", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Analysis history" })).toBeVisible();

    // the scan we just ran is listed, with its filename and a done badge
    await expect(page.getByText("original_000.mp4").first()).toBeVisible();
    await expect(page.getByText("done", { exact: true }).first()).toBeVisible();

    // 3. re-open it -> the SAME ResultPage renders, same score
    await page.getByRole("button", { name: "Open" }).first().click();
    await expect(page.getByText("VIDEO SCORE")).toBeVisible({ timeout: 15_000 });
    const reopened = await page.locator("p").filter({ hasText: /^\d\.\d{4}$/ }).first().textContent();
    expect(reopened).toBe(scoreText);

    // 4. the PDF report downloads (task 1.7.4)
    const downloadPromise = page.waitForEvent("download");
    await page.getByRole("button", { name: "Download PDF report" }).click();
    const download = await downloadPromise;
    expect(download.suggestedFilename()).toMatch(/^deeptrace_[0-9a-f]{16}\.pdf$/);

    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("backing out of history never strands the user on a dead spinner", async ({ page }) => {
    // Regression: App.jsx rendered ProgressView whenever `scan` was set,
    // ignoring scan.status. Upload -> result -> History clears `result`
    // but kept `scan`; "← New analysis" cleared `showHistory` but kept
    // `scan`; so the app re-entered ProgressView for an ALREADY DONE
    // scan. Stage read "complete", the spinner never resolved, and
    // ProgressView has no buttons — a page with no way out and no
    // console error to explain it. Found by eyeballing the running app.
    const errors = trackErrors(page);

    await page.goto("/");
    await page.setInputFiles('input[type="file"]', VIDEO);
    await expect(page.getByText("VIDEO SCORE")).toBeVisible({ timeout: 90_000 });

    // to History, then straight back out via "New analysis"
    await page.getByRole("button", { name: "History", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Analysis history" })).toBeVisible();
    await page.getByRole("button", { name: /New analysis/ }).click();

    // must land on a usable upload view: drop zone present, no spinner
    await expect(page.getByText(/Drag a video here/)).toBeVisible({ timeout: 10_000 });
    await expect(page.locator('[class*="animate-spin"]')).toHaveCount(0);

    // and it must actually be usable: run another analysis end to end
    await page.setInputFiles('input[type="file"]', VIDEO);
    await expect(page.getByText("VIDEO SCORE")).toBeVisible({ timeout: 90_000 });

    expect(errors, errors.join("\n")).toEqual([]);
  });

  test("upload page links to an empty-or-populated history and back", async ({ page }) => {
    const errors = trackErrors(page);

    await page.goto("/");
    await page.getByRole("button", { name: /Past analyses/ }).click();
    await expect(page.getByRole("heading", { name: "Analysis history" })).toBeVisible();
    // whichever state it is in, it must not be a crash or a blank screen:
    // either the empty message or a populated list of rows
    const empty = page.getByText("No analyses yet");
    const rows = page.getByRole("listitem");
    await expect(empty.or(rows.first())).toBeVisible();

    await page.getByRole("button", { name: "← New analysis" }).click();
    await expect(page.getByText(/Drag a video here/)).toBeVisible();

    expect(errors, errors.join("\n")).toEqual([]);
  });
});
