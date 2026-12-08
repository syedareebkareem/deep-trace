// Capture every DeepTrace screen as a PNG proof — V1 re-verification.
//
// WHY THIS EXISTS
//   pytest proves the API contract and Playwright proves the wiring, but
//   neither leaves a picture a supervisor can look at. This walks the real
//   app end to end and writes one screenshot per screen to
//   evidence/phases/P1.7/ui-shots/, so "what did the UI look like at V1"
//   has an answer that does not depend on anyone's memory.
//
// It also downloads the PDF report from the UI (not from the filesystem)
// and keeps it next to the shots — the same bytes the button produces.
//
// Run (servers must be up — see playwright.config.js webServer):
//   cd frontend && node scripts/capture-ui-shots.mjs
import { chromium } from "@playwright/test";
import { copyFile, mkdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.join(here, "..", "..");
const outDir = path.join(repo, "evidence", "phases", "P1.7", "ui-shots");
const VIDEO = path.join(repo, "data", "testkit", "original_000.mp4");
const BASE = process.env.DEEPTRACE_UI ?? "http://localhost:5173";

const shot = async (page, name, opts = {}) => {
  const file = path.join(outDir, `${name}.png`);
  await page.screenshot({ path: file, ...opts });
  console.log(`  saved ${path.relative(repo, file)}`);
};

const main = async () => {
  await mkdir(outDir, { recursive: true });
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });

  // a console error on any screen fails the run — the screenshots are
  // only worth keeping if the app was actually clean while taking them
  const errors = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(`console: ${m.text()}`);
  });
  page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));

  console.log("1. upload page");
  await page.goto(BASE);
  await page.getByRole("heading", { name: "DeepTrace" }).waitFor();
  await shot(page, "01-upload");

  console.log("2. progress page");
  await page.setInputFiles('input[type="file"]', VIDEO);
  await page.getByText(/updates by itself/).waitFor({ timeout: 15_000 });
  await shot(page, "02-progress");

  console.log("3. result page");
  await page.getByText("VIDEO SCORE").waitFor({ timeout: 90_000 });
  await page.waitForTimeout(400);       // let the chart/bars settle
  await shot(page, "03-result-top");
  // full page too, so the flagged-frame list is in the proof
  await shot(page, "04-result-full", { fullPage: true });

  console.log("4. history page");
  await page.getByRole("button", { name: "History", exact: true }).click();
  await page.getByRole("heading", { name: "Analysis history" }).waitFor();
  await shot(page, "05-history");

  console.log("5. re-opened result from history");
  await page.getByRole("button", { name: "Open" }).first().click();
  await page.getByText("VIDEO SCORE").waitFor({ timeout: 15_000 });
  await shot(page, "06-reopened");

  console.log("6. PDF downloaded FROM THE UI");
  const dl = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download PDF report" }).click();
  const download = await dl;
  // download.path() is Playwright's own temp copy of the bytes the
  // browser actually received — so this is the button's output, not a
  // report generated straight from the filesystem.
  const pdfPath = path.join(outDir, "07-ui-download.pdf");
  await copyFile(await download.path(), pdfPath);
  console.log(`  saved ${path.relative(repo, pdfPath)} (${download.suggestedFilename()})`);

  console.log("7. back to a usable upload page (dead-spinner regression)");
  // The "← New analysis" button lives on History, so route through it —
  // this is the exact sequence that used to strand the user: a result is
  // on screen, History clears it, and backing out must NOT resurrect the
  // finished scan as a spinner (App.jsx now gates on `busy`).
  await page.getByRole("button", { name: "History", exact: true }).click();
  await page.getByRole("heading", { name: "Analysis history" }).waitFor();
  await page.getByRole("button", { name: /New analysis/ }).click();
  await page.getByText(/Drag a video here/).waitFor({ timeout: 10_000 });
  const spinners = await page.locator('[class*="animate-spin"]').count();
  await shot(page, "08-back-to-upload");
  if (spinners !== 0) errors.push(`dead spinner present (count=${spinners})`);

  await browser.close();

  if (errors.length) {
    console.error("\nFAILED — console/page errors during capture:");
    for (const e of errors) console.error(`  ${e}`);
    process.exit(1);
  }
  console.log("\nOK — 7 screens + the UI-downloaded PDF captured, zero console errors.");
};

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
