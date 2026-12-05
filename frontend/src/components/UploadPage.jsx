import { useRef, useState } from "react";
import { ALLOWED_EXTENSIONS, MAX_UPLOAD_BYTES, validateFile } from "../api.js";

/**
 * Upload page (task 1.6.3): drag-and-drop + click-to-browse, with a
 * client-side size/type check before any bytes are sent.
 *
 * WHY CLIENT-SIDE CHECKS AT ALL when the server checks too:
 * a rejected upload costs the user a full 100 MB round-trip and a
 * second wait. The client check is a courtesy with a 100ms payoff.
 * The SERVER remains the authority - never treat a passed client check
 * as validation (that is how the .exe-renamed-.mp4 gets in, T2).
 */
export default function UploadPage({ onFile, onHistory, error, busy }) {
  const [dragOver, setDragOver] = useState(false);
  const [localError, setLocalError] = useState("");
  const inputRef = useRef(null);

  function accept(file) {
    const problem = validateFile(file);
    setLocalError(problem);
    if (problem) return;      // do not upload; show inline message
    onFile(file);
  }

  function onDrop(e) {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) accept(file);
  }

  // whichever error exists wins: local (pre-upload) or server (400/413)
  const shown = localError || error;

  return (
    <div className="mx-auto w-full max-w-2xl px-4 py-10 sm:py-16">
      <h1 className="text-center text-3xl font-bold tracking-tight sm:text-4xl">
        DeepTrace
      </h1>
      <p className="mt-2 text-center text-slate-400">
        Visual-only deepfake detection — drop in a video, get a forensic verdict.
      </p>

      <div
        role="button"
        tabIndex={0}
        aria-label="Choose a video to analyse"
        onClick={() => inputRef.current?.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onDrop}
        className={[
          "mt-8 cursor-pointer rounded-2xl border-2 border-dashed p-10 text-center transition",
          "focus:outline-none focus:ring-2 focus:ring-sky-500",
          dragOver
            ? "border-sky-400 bg-sky-500/10"
            : "border-slate-700 bg-slate-900 hover:border-slate-500 hover:bg-slate-800/60",
        ].join(" ")}
      >
        <svg className="mx-auto h-10 w-10 text-slate-500" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5} aria-hidden="true">
          <path strokeLinecap="round" strokeLinejoin="round"
                d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
        </svg>
        <p className="mt-3 font-medium">
          {busy ? "Uploading…" : "Drag a video here, or click to browse"}
        </p>
        <p className="mt-1 text-sm text-slate-500">
          {ALLOWED_EXTENSIONS.join(" ")} · max {MAX_UPLOAD_BYTES / 1024 / 1024} MB
        </p>
        <input
          ref={inputRef}
          type="file"
          className="hidden"
          accept={ALLOWED_EXTENSIONS.join(",")}
          onChange={(e) => e.target.files?.[0] && accept(e.target.files[0])}
        />
      </div>

      {shown && (
        /* inline error, no crash (task 1.6.6, gate T2) */
        <div role="alert"
             className="mt-4 rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {shown}
        </div>
      )}

      <p className="mt-6 text-center text-xs text-slate-600">
        Scores come from a face-level model. A verdict is evidence, not proof —
        always review the flagged frames.
      </p>

      <div className="mt-4 text-center">
        <button
          onClick={onHistory}
          className="text-sm text-slate-400 underline decoration-slate-600
                     underline-offset-4 transition hover:text-slate-200
                     focus:outline-none focus:ring-2 focus:ring-sky-500"
        >
          Past analyses →
        </button>
      </div>
    </div>
  );
}
