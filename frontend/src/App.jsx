import { useCallback, useEffect, useRef, useState } from "react";
import UploadPage from "./components/UploadPage.jsx";
import ProgressView from "./components/ProgressView.jsx";
import ResultPage from "./components/ResultPage.jsx";
import HistoryView from "./components/HistoryView.jsx";
import {
  getResults,
  humanError,
  pollUntilTerminal,
  uploadScan,
} from "./api.js";

/**
 * DeepTrace UI state machine (Phase P1.6, extended in P1.7).
 *
 * FOUR pieces of state, everything else is derived (primer 05 §4):
 *
 *   view:  "upload" | "progress" | "result" | "history" | "error"
 *         <- derived from the below, held explicitly only to keep the
 *            render branches obvious for the viva
 *   file   the video the user picked (never sent anywhere but POST /api/scans)
 *   scan   latest status payload from polling
 *   result the finished AnalysisResult, fetched ONCE when status=done
 *   error  any failure, always shown as a sentence - never a dead spinner
 *
 * `resultScan` remembers WHICH scan the displayed result belongs to
 * (id + filename). A fresh upload knows both already; a row re-opened
 * from history has no `file` and no live `scan`, so without this the
 * result page would render with an empty filename and no id to build a
 * PDF-report URL from (task 1.7.4).
 *
 * WHY THE POLLER LIVES HERE AND NOT INSIDE <ProgressView/>:
 * the timer must keep running across a re-render of the child, and it
 * must be cancellable in exactly one place (reset / unmount). A child
 * that owns its own interval leaks one whenever React re-mounts it -
 * which StrictMode does in development, twice.
 */
export default function App() {
  const [file, setFile] = useState(null);
  const [scan, setScan] = useState(null);
  const [result, setResult] = useState(null);
  const [resultScan, setResultScan] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [showHistory, setShowHistory] = useState(false);

  // guards against a poll resolving AFTER the user reset the page
  const runIdRef = useRef(0);

  const reset = useCallback(() => {
    runIdRef.current += 1;      // invalidates any in-flight poller
    setFile(null);
    setScan(null);
    setResult(null);
    setResultScan(null);
    setError("");
    setBusy(false);
    setShowHistory(false);
  }, []);

  async function startUpload(chosen) {
    const myRun = ++runIdRef.current;
    setFile(chosen);
    setError("");
    setResult(null);
    setResultScan(null);
    setScan(null);
    setBusy(true);

    try {
      // 1. POST the file -> 202 {id, status:"queued"}   (task 1.6.3)
      const job = await uploadScan(chosen);
      if (runIdRef.current !== myRun) return;
      setScan(job);
      setResultScan({ id: job.id, filename: job.filename });

      // 2. poll every 1.5s until done/failed            (task 1.6.4)
      const final = await pollUntilTerminal(job.id, (s) => {
        if (runIdRef.current === myRun) setScan(s);
      });
      if (runIdRef.current !== myRun) return;

      if (final.status === "failed") {
        // backend guarantees failed is terminal - show its sentence (1.6.6)
        setError(final.error || "Analysis failed for an unknown reason.");
        return;
      }

      // 3. fetch the result exactly once                (task 1.6.5)
      const res = await getResults(job.id);
      if (runIdRef.current !== myRun) return;
      setResult(res);
    } catch (err) {
      if (runIdRef.current !== myRun) return;
      // covers: 400/413 from POST, network down, 404, poll timeout
      setError(humanError(err));
    } finally {
      if (runIdRef.current === myRun) setBusy(false);
    }
  }

  /**
   * Re-open a finished scan from history (task 1.7.2 "re-open").
   *
   * Renders through the SAME ResultPage as a fresh scan — one
   * renderer for the truth, so a historical result can never look
   * different from the run that produced it. If the results endpoint
   * refuses (409: scan failed / still running), `error` is set and
   * HistoryView shows the sentence next to the list.
   */
  async function openFromHistory(row) {
    const myRun = ++runIdRef.current;
    setError("");
    try {
      const res = await getResults(row.id);
      if (runIdRef.current !== myRun) return;
      setResult(res);
      setResultScan({ id: row.id, filename: row.filename });
      setShowHistory(false);
    } catch (err) {
      if (runIdRef.current !== myRun) return;
      setError(humanError(err));
    }
  }

  // ---- render: one branch per view, upload is the default ---------
  if (result) {
    return (
      <ResultPage
        result={result}
        fileName={resultScan?.filename || file?.name || scan?.filename || ""}
        scanId={resultScan?.id || scan?.id || null}
        onReset={reset}
        onHistory={() => {
          setResult(null);
          setResultScan(null);
          setError("");
          setShowHistory(true);
        }}
      />
    );
  }

  if (showHistory) {
    return (
      <HistoryView
        onOpen={openFromHistory}
        // "← New analysis" must clear the WHOLE previous run, not just
        // the history flag. It used to leave `scan` set, and because the
        // branch below only checked `scan && !error`, backing out of
        // history after a finished upload re-rendered ProgressView for an
        // ALREADY DONE scan — a spinner that never resolved and, since
        // ProgressView has no buttons, a page with no way out. Caught by
        // eyeballing the running app; no test covered this path.
        onBack={reset}
        openError={error}
      />
    );
  }

  // `busy` is true only while an analysis is actually in flight. The old
  // condition (`scan && !error`) also matched a TERMINAL scan whose
  // result had been cleared, which is precisely the stuck-spinner case
  // above — so gate on the in-flight flag rather than on "we have ever
  // seen a scan".
  if (scan && !error && busy) {
    // queued OR running: the poller above keeps `scan` fresh
    return <ProgressView scan={scan} fileName={file?.name || scan?.filename || ""} />;
  }

  // upload view carries its own error banner (rejected file / failed
  // scan / network down all land here - task 1.6.6)
  return (
    <UploadPage
      onFile={startUpload}
      onHistory={() => { setError(""); setShowHistory(true); }}
      error={error}
      busy={busy}
    />
  );
}
