import { useCallback, useEffect, useState } from "react";
import { downloadReport, getHistory, humanError } from "../api.js";

/**
 * History page (task 1.7.2): every past scan, newest first, re-openable.
 *
 * WHY THIS EXISTS: V1 without history is a demo — a restart used to
 * erase everything. This list reads GET /api/history (SQLite), so it
 * shows the same rows before and after the server is stopped and
 * started, which is the whole point of P1.7.
 *
 * RE-OPEN vs DOWNLOAD:
 *   Open    → fetch /results and hand the payload to App, which renders
 *             the SAME ResultPage a fresh scan gets (one renderer, no
 *             second "history flavour" of the truth to keep in sync).
 *   Report  → GET /api/scans/{id}/report, saved as a PDF. Failures
 *             (409 while running, scan failed) surface as a sentence on
 *             the row, never as a page of raw JSON.
 *
 * The row shape is docs/api.md section 5; `progress` is always [] and
 * `stage` is derived from status — both rendered here exactly as sent.
 */

const STATUS_BADGE = {
  done: "border-emerald-500/40 text-emerald-400",
  failed: "border-red-500/40 text-red-400",
  running: "border-sky-500/40 text-sky-400",
  queued: "border-slate-600 text-slate-400",
};

function when(iso) {
  // created_at is UTC with an offset; render it as the user's clock
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}

export default function HistoryView({ onOpen, onBack, openError }) {
  const [scans, setScans] = useState(null); // null = still loading
  const [error, setError] = useState("");
  const [reportBusy, setReportBusy] = useState(""); // scan id in flight
  const [rowError, setRowError] = useState("");     // per-row sentence

  // openError comes from App: a re-open that the API refused (409 -
  // scan failed / still running). Shown alongside this view's own
  // errors so the sentence lands where the user clicked.
  const shown = openError || error;

  const load = useCallback(async () => {
    setError("");
    try {
      const body = await getHistory();
      setScans(body.scans);
    } catch (err) {
      setScans([]);
      setError(humanError(err));
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  async function saveReport(scanId) {
    setReportBusy(scanId);
    setRowError("");
    try {
      await downloadReport(scanId);
    } catch (err) {
      setRowError(humanError(err));
    } finally {
      setReportBusy("");
    }
  }

  return (
    <div className="mx-auto w-full max-w-3xl px-4 py-8 sm:py-12">
      <div className="flex flex-wrap items-baseline justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">
            Analysis history
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Stored in SQLite on this machine — it survives a restart.
          </p>
        </div>
        <button
          onClick={onBack}
          className="rounded-lg border border-slate-700 px-4 py-2 text-sm
                     font-medium text-slate-300 transition hover:bg-slate-800
                     focus:outline-none focus:ring-2 focus:ring-sky-500"
        >
          ← New analysis
        </button>
      </div>

      {shown && (
        <div role="alert"
             className="mt-4 rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {shown}
        </div>
      )}
      {rowError && (
        <div role="alert"
             className="mt-4 rounded-lg border border-orange-500/40 bg-orange-500/10 px-4 py-3 text-sm text-orange-300">
          {rowError}
        </div>
      )}

      {scans === null ? (
        <p className="mt-8 text-sm text-slate-500">Loading history…</p>
      ) : scans.length === 0 ? (
        <p className="mt-8 text-sm text-slate-500">
          No analyses yet. Upload a video to create the first one.
        </p>
      ) : (
        <ul className="mt-6 space-y-3">
          {scans.map((s) => (
            <li key={s.id}
                className="rounded-xl border border-slate-800 bg-slate-900 p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="min-w-0">
                  <p className="truncate font-medium">{s.filename}</p>
                  <p className="mt-0.5 text-xs text-slate-500">
                    {when(s.created_at)} · <span className="font-mono">{s.id}</span>
                  </p>
                  {s.status === "failed" && s.error && (
                    <p className="mt-1 text-xs text-red-400">{s.error}</p>
                  )}
                </div>

                <div className="flex items-center gap-2">
                  <span className={`rounded-full border px-2.5 py-0.5 text-xs font-medium ${STATUS_BADGE[s.status] ?? STATUS_BADGE.queued}`}>
                    {s.status}
                  </span>

                  {s.status === "done" && (
                    <>
                      <button
                        onClick={() => onOpen(s)}
                        className="rounded-lg bg-sky-600 px-3 py-1.5 text-xs
                                   font-medium text-white transition hover:bg-sky-500
                                   focus:outline-none focus:ring-2 focus:ring-sky-400"
                      >
                        Open
                      </button>
                      <button
                        onClick={() => saveReport(s.id)}
                        disabled={reportBusy === s.id}
                        className="rounded-lg border border-slate-700 px-3 py-1.5
                                   text-xs font-medium text-slate-300 transition
                                   hover:bg-slate-800 disabled:opacity-50
                                   focus:outline-none focus:ring-2 focus:ring-sky-500"
                      >
                        {reportBusy === s.id ? "Preparing…" : "PDF report"}
                      </button>
                    </>
                  )}
                </div>
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
