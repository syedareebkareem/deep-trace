import { useState } from "react";
import { downloadReport, humanError } from "../api.js";

/**
 * Result page (task 1.6.5): verdict card, video score, frame scores.
 *
 * HONESTY RULES BAKED INTO THIS COMPONENT:
 *  - a non-empty `warning` (e.g. the model is untrained) is shown
 *    LOUDLY, above the verdict - task 1.6.6 requires failure paths to
 *    be visible, and an untrained model's number is a failure path for
 *    interpretation even when the plumbing worked.
 *  - `thresholds.provisional` is displayed until task 1.4.4 calibration
 *    is recorded, so nobody reads a cutoff as final.
 *  - scores are shown to 4 decimals, not rounded to "87%" - the raw
 *    number is what the report and the tests refer to.
 *
 * Verdict values come from backend/pipeline/aggregate.py:
 *   "Likely Authentic" | "Inconclusive" | "Manipulated"
 */
const VERDICT_STYLE = {
  "Likely Authentic": { ring: "border-emerald-500/50", text: "text-emerald-400", label: "Likely Authentic" },
  "Inconclusive":     { ring: "border-amber-500/50",    text: "text-amber-400",    label: "Inconclusive" },
  "Manipulated":      { ring: "border-red-500/50",      text: "text-red-400",      label: "Likely Manipulated" },
};

function FrameBar({ index, score, flagged }) {
  const pct = Math.round(score * 100);
  return (
    <li className="flex items-center gap-2 text-sm">
      <span className="w-14 shrink-0 text-right font-mono text-slate-500">
        #{index}
      </span>
      <span className="relative h-4 flex-1 overflow-hidden rounded bg-slate-800">
        <span
          className={flagged ? "absolute inset-y-0 left-0 bg-red-500/80" : "absolute inset-y-0 left-0 bg-sky-600/70"}
          style={{ width: `${pct}%` }}
        />
      </span>
      <span className="w-16 shrink-0 font-mono text-slate-400">
        {score.toFixed(4)}
      </span>
    </li>
  );
}

export default function ResultPage({ result, fileName, scanId, onReset, onHistory }) {
  const [reportBusy, setReportBusy] = useState(false);
  const [reportError, setReportError] = useState("");

  const style = VERDICT_STYLE[result.verdict] ?? {
    ring: "border-slate-600", text: "text-slate-200", label: result.verdict,
  };

  const flagged = new Set(
    (result.suspicious_frames ?? []).map((s) => s.frame_index)
  );

  // frame_scores are IN FRAME ORDER (every 15th sampled frame), so the
  // list doubles as a timeline: left = start of video, right = end.
  const scores = result.frame_scores ?? [];

  async function saveReport() {
    if (!scanId) return; // no id, no endpoint - button is hidden anyway
    setReportBusy(true);
    setReportError("");
    try {
      await downloadReport(scanId); // task 1.7.4: download works from UI
    } catch (err) {
      setReportError(humanError(err));
    } finally {
      setReportBusy(false);
    }
  }

  return (
    <div className="mx-auto w-full max-w-3xl px-4 py-8 sm:py-12">
      {result.warning && (
        /* loud on purpose: an untrained model's score is not a detection */
        <div role="alert"
             className="mb-6 rounded-lg border border-orange-500/50 bg-orange-500/10 px-4 py-3 text-sm text-orange-300">
          <strong className="font-semibold">Warning:</strong> {result.warning}
        </div>
      )}

      {/* ---- verdict card ---- */}
      <section className={`rounded-2xl border bg-slate-900 p-6 ${style.ring}`}>
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <div>
            <p className="text-xs uppercase tracking-widest text-slate-500">Verdict</p>
            <p className={`mt-1 text-3xl font-bold sm:text-4xl ${style.text}`}>
              {style.label}
            </p>
          </div>
          <div className="text-right">
            <p className="text-xs uppercase tracking-widest text-slate-500">
              Video score
            </p>
            <p className="mt-1 font-mono text-3xl font-semibold sm:text-4xl">
              {Number(result.video_score).toFixed(4)}
            </p>
          </div>
        </div>

        <dl className="mt-5 grid grid-cols-2 gap-x-6 gap-y-2 border-t border-slate-800 pt-4 text-sm sm:grid-cols-4">
          <div>
            <dt className="text-slate-500">Method</dt>
            <dd className="font-medium">{result.method}</dd>
          </div>
          <div>
            <dt className="text-slate-500">Frames scored</dt>
            <dd className="font-medium">{result.n_frames_scored}</dd>
          </div>
          <div>
            <dt className="text-slate-500">No face</dt>
            <dd className="font-medium">{result.n_frames_no_face}</dd>
          </div>
          <div>
            <dt className="text-slate-500">Thresholds</dt>
            <dd className="font-medium">
              {result.thresholds?.low}–{result.thresholds?.high}
              {result.thresholds?.provisional && (
                <span className="ml-1 text-amber-500" title="Not yet calibrated (task 1.4.4)">
                  (provisional)
                </span>
              )}
            </dd>
          </div>
        </dl>
      </section>

      {/* ---- frame scores ---- */}
      <section className="mt-6 rounded-2xl border border-slate-800 bg-slate-900 p-6">
        <h2 className="text-lg font-semibold">Frame scores</h2>
        <p className="mt-1 text-sm text-slate-500">
          One P(fake) per sampled frame, in video order. Red bars are
          flagged frames; hover a row for the reason.
        </p>
        {scores.length === 0 ? (
          <p className="mt-4 text-sm text-slate-500">No frames were scored.</p>
        ) : (
          <ol className="mt-4 space-y-1.5">
            {scores.map((s, i) => (
              <FrameBar key={i} index={i} score={s} flagged={flagged.has(i)} />
            ))}
          </ol>
        )}
      </section>

      {/* ---- suspicious frames with the backend's own reason ---- */}
      {(result.suspicious_frames ?? []).length > 0 && (
        <section className="mt-6 rounded-2xl border border-slate-800 bg-slate-900 p-6">
          <h2 className="text-lg font-semibold">
            Flagged frames ({result.suspicious_frames.length})
          </h2>
          <ul className="mt-3 divide-y divide-slate-800 text-sm">
            {result.suspicious_frames.map((f) => (
              <li key={f.frame_index} className="py-2">
                <p className="font-medium">
                  Frame #{f.frame_index}{" "}
                  <span className="font-mono text-slate-400">
                    {f.score.toFixed(4)}
                  </span>
                </p>
                <p className="text-slate-500">{f.reason}</p>
              </li>
            ))}
          </ul>
        </section>
      )}

      <p className="mt-6 text-center text-xs text-slate-600">
        {fileName} · deeptrace_meta provenance is carried in the model
        checkpoint, not in this view.
      </p>

      {reportError && (
        <div role="alert"
             className="mt-4 rounded-lg border border-orange-500/40 bg-orange-500/10 px-4 py-3 text-sm text-orange-300">
          {reportError}
        </div>
      )}

      <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
        {scanId && (
          <button
            onClick={saveReport}
            disabled={reportBusy}
            className="rounded-lg bg-sky-600 px-5 py-2.5 text-sm font-medium
                       text-white transition hover:bg-sky-500 disabled:opacity-50
                       focus:outline-none focus:ring-2 focus:ring-sky-400"
          >
            {reportBusy ? "Preparing PDF…" : "Download PDF report"}
          </button>
        )}
        <button
          onClick={onReset}
          className="rounded-lg border border-slate-700 px-5 py-2.5 text-sm
                     font-medium text-slate-300 transition hover:bg-slate-800
                     focus:outline-none focus:ring-2 focus:ring-sky-500"
        >
          Analyse another video
        </button>
        {onHistory && (
          <button
            onClick={onHistory}
            className="rounded-lg border border-slate-700 px-5 py-2.5 text-sm
                       font-medium text-slate-300 transition hover:bg-slate-800
                       focus:outline-none focus:ring-2 focus:ring-sky-500"
          >
            History
          </button>
        )}
      </div>
    </div>
  );
}
