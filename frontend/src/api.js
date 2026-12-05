// DeepTrace API client (Phase P1.6, tasks 1.6.3-1.6.6).
//
// WHY THIS FILE EXISTS: every network call the UI makes goes through
// here, so three rules are enforced in ONE place instead of five:
//
//   1. fetch does NOT reject on HTTP errors - a 404 resolves happily.
//      Every call checks `res.ok` and throws a real Error, because an
//      unhandled 404 renders as an empty screen and looks like a bug
//      in React rather than in the network.
//   2. every error body is {"detail": "..."} (docs/api.md), so all
//      failures surface the SERVER's human sentence, not "undefined".
//   3. paths are RELATIVE (/api/scans). Never a host:port - the Vite
//      proxy handles dev and FastAPI serves the built UI in prod.

/** Server's limit, mirrored for the client-side pre-check (task 1.6.3).
 *  A mismatch here means we only ever reject a little earlier - the
 *  server's own check is still the authority. */
export const MAX_UPLOAD_BYTES = 100 * 1024 * 1024;

/** Same list as backend/api/validation.py::ALLOWED_EXTENSIONS. */
export const ALLOWED_EXTENSIONS = [".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"];

/** How often to poll status, per docs/api.md. */
export const POLL_INTERVAL_MS = 1500;

/** Safety net: stop polling after this many attempts (~10 minutes).
 *  The backend guarantees a terminal state, but a UI that polls
 *  forever when something goes wrong is indistinguishable from a UI
 *  that is broken - gate test T3 exists to catch exactly this. */
export const MAX_POLLS = 400;

class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/** Turn any thrown value into a sentence safe to show a user. */
export function humanError(err) {
  if (err instanceof ApiError) return err.message;
  if (err instanceof TypeError) {
    // fetch's TypeError === network failure (backend down, no wifi)
    return "Cannot reach the DeepTrace server. Is it still running?";
  }
  return err?.message || String(err);
}

/**
 * Build the right ApiError for a non-ok response.
 *
 * Extracted from request() so file downloads (the PDF report) get the
 * SAME error sentences as JSON calls - a failed download must read
 * like every other failure, not like a special case.
 */
async function toApiError(res) {
  let detail = null;
  try {
    const body = await res.json();
    if (body?.detail) detail = body.detail;
  } catch {
    /* non-JSON error body (e.g. the Vite proxy's HTML 502 page) */
  }
  if (!detail) {
    // 5xx with no JSON detail usually means the proxy could not reach
    // the API at all (dev) or the server crashed mid-request - say so
    // in words a person can act on, not a bare status number.
    detail =
      res.status >= 500
        ? `The DeepTrace server could not process this request (HTTP ${res.status}). Is the backend still running?`
        : `Request failed (${res.status})`;
  }
  return new ApiError(res.status, detail);
}

async function request(path, options = {}) {
  let res;
  try {
    res = await fetch(path, options);
  } catch (err) {
    // network-level failure: rethrow as-is, humanError() classifies it
    throw err;
  }
  if (!res.ok) throw await toApiError(res);
  return res.json();
}

/**
 * POST /api/scans (task 1.6.3).
 *
 * NOTE: do NOT set Content-Type when sending FormData - the browser
 * must add its own multipart boundary, and a manual header overrides
 * it with the wrong one, which the server then cannot parse.
 */
export async function uploadScan(file) {
  const body = new FormData();
  body.append("video", file);
  return request("/api/scans", { method: "POST", body });
}

/** GET /api/scans/{id} (task 1.6.4). */
export function getScan(scanId) {
  return request(`/api/scans/${scanId}`);
}

/** GET /api/scans/{id}/results (task 1.6.5). */
export function getResults(scanId) {
  return request(`/api/scans/${scanId}/results`);
}

/** GET /api/history (task 1.7.2) — past scans, newest first. */
export function getHistory(limit = 100) {
  return request(`/api/history?limit=${limit}`);
}

/**
 * GET /api/scans/{id}/report → save the PDF (task 1.7.4).
 *
 * Uses a blob + object URL rather than a plain <a href>: the endpoint
 * answers 404/409 with JSON on failure, and a bare link would navigate
 * the page TO that JSON (a screen full of braces where a report should
 * be). Fetching first means failures surface as the same human
 * sentence as every other error, via toApiError().
 */
export async function downloadReport(scanId) {
  let res;
  try {
    res = await fetch(`/api/scans/${scanId}/report`);
  } catch (err) {
    throw err; // network down — humanError() classifies it
  }
  if (!res.ok) throw await toApiError(res);

  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `deeptrace_${scanId}.pdf`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  // NOT revoked synchronously: Chrome can abort a download whose URL is
  // revoked in the same tick as the click. A macrotask is enough — the
  // download has already read the blob by then.
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

/**
 * Client-side validation before any bytes leave the machine
 * (task 1.6.3). The SERVER re-checks both - this exists only so the
 * user gets an instant inline message instead of an upload round-trip.
 */
export function validateFile(file) {
  if (!file) return "No file selected.";
  const lower = file.name.toLowerCase();
  const ext = ALLOWED_EXTENSIONS.find((e) => lower.endsWith(e));
  if (!ext) {
    return `'${file.name}' is not a supported video type. Use one of: ${ALLOWED_EXTENSIONS.join(" ")}`;
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return `'${file.name}' is ${(file.size / 1024 / 1024).toFixed(1)} MB — the limit is ${MAX_UPLOAD_BYTES / 1024 / 1024} MB.`;
  }
  if (file.size === 0) return `'${file.name}' is empty (0 bytes).`;
  return "";
}

/**
 * Poll until the scan reaches a terminal state (task 1.6.4).
 *
 * Returns the final scan object. Resolves on done/failed; throws if the
 * backend stops answering or MAX_POLLS is reached, so the caller can
 * show a failure state instead of spinning forever (task 1.6.6).
 */
export async function pollUntilTerminal(scanId, onTick, { signal } = {}) {
  for (let attempt = 0; attempt < MAX_POLLS; attempt++) {
    if (signal?.aborted) throw new ApiError(499, "Polling cancelled.");
    const scan = await getScan(scanId);   // throws on network/404
    onTick?.(scan, attempt);
    if (scan.status === "done" || scan.status === "failed") return scan;
    await new Promise((r) => setTimeout(r, POLL_INTERVAL_MS));
  }
  throw new ApiError(
    504,
    `Analysis did not finish after ${Math.round((MAX_POLLS * POLL_INTERVAL_MS) / 60000)} minutes. The server may be overloaded - check its console.`
  );
}
