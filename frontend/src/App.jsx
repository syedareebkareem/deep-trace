import { useCallback, useEffect, useRef, useState } from "react";
import UploadPage from "./components/UploadPage.jsx";
import ProgressView from "./components/ProgressView.jsx";
import ResultPage from "./components/ResultPage.jsx";
import {
  getResults,
  humanError,
  pollUntilTerminal,
  uploadScan,
} from "./api.js";

/**
 * DeepTrace UI state machine (Phase P1.6).
 *
 * FOUR pieces of state, everything else is derived (primer 05 §4):
 *
 *   view:  "upload" | "progress" | "result" | "error"   <- derived from
 *         the three below, held explicitly only to keep the render
 *         branches obvious for the viva
 *   file   the video the user picked (never sent anywhere but POST /api/scans)
 *   scan   latest status payload from polling
 *   result the finished AnalysisResult, fetched ONCE when status=done
 *   error  any failure, always shown as a sentence - never a dead spinner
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
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  // guards against a poll resolving AFTER the user reset the page
  const runIdRef = useRef(0);

  const reset = useCallback(() => {
    runIdRef.current += 1;      // invalidates any in-flight poller
    setFile(null);
    setScan(null);
    setResult(null);
    setError("");
    setBusy(false);
  }, []);

  async function startUpload(chosen) {
    const myRun = ++runIdRef.current;
    setFile(chosen);
    setError("");
    setResult(null);
    setScan(null);
    setBusy(true);

    try {
      // 1. POST the file -> 202 {id, status:"queued"}   (task 1.6.3)
      const job = await uploadScan(chosen);
      if (runIdRef.current !== myRun) return;
      setScan(job);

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

  // ---- render: one branch per view, upload is the default ---------
  if (result) {
    return (
      <ResultPage result={result} fileName={file?.name || scan?.filename || ""} onReset={reset} />
    );
  }

  if (scan && !error) {
    // queued OR running: the poller above keeps `scan` fresh
    return <ProgressView scan={scan} fileName={file?.name || scan?.filename || ""} />;
  }

  // upload view carries its own error banner (rejected file / failed
  // scan / network down all land here - task 1.6.6)
  return <UploadPage onFile={startUpload} error={error} busy={busy} />;
}
