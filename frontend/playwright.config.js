// Playwright config — Phase P1.6, task 1.6.7 (smoke test).
//
// Starts BOTH servers itself (or reuses ones already running), so
// `npx playwright test` is a one-command proof that the whole
// browser -> vite -> fastapi -> pipeline -> browser path works.
//
// WHY reuseExistingServer: true — during development the dev servers
// are usually already up; killing and restarting them for every test
// run wastes ~5s and orphans the background process.
import { defineConfig } from "@playwright/test";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.join(here, "..");

export default defineConfig({
  testDir: "./e2e",
  timeout: 120_000,          // analysis takes ~25s; allow slow machines
  expect: { timeout: 15_000 },
  // one worker: scans share one uvicorn + one GPU-less model instance,
  // and parallel uploads would only queue behind each other
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: "http://localhost:5173",
    headless: true,
  },
  webServer: [
    {
      command: "npm run dev",
      url: "http://localhost:5173",
      reuseExistingServer: true,
      cwd: here,
    },
    {
      command: '.venv\\Scripts\\python.exe -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000',
      url: "http://127.0.0.1:8000/api/health",
      reuseExistingServer: true,
      cwd: repo,
    },
  ],
});
