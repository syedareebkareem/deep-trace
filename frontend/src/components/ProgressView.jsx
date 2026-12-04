/**
 * Progress view (task 1.6.4): spinner + stage label, fed by the
 * 1.5-second poller in App.jsx.
 *
 * WHY A LIST OF MESSAGES, NOT A PERCENTAGE BAR:
 * the backend records pipeline stages ("extracting frames...", "scored
 * 10/27 frames") - not a completion ratio, because it has none to give.
 * Drawing a percentage bar from stage messages would mean inventing a
 * number, which this project does not do. The list shows exactly what
 * the pipeline actually reported, in order, which is also more useful
 * when something goes wrong: the last line says where it stopped.
 */
export default function ProgressView({ scan, fileName }) {
  const messages = scan?.progress ?? [];

  return (
    <div className="mx-auto w-full max-w-2xl px-4 py-16 text-center">
      {/* spinner: animated ring, announced for screen readers */}
      <svg
        className="mx-auto h-12 w-12 animate-spin text-sky-400"
        viewBox="0 0 24 24" fill="none" aria-hidden="true"
      >
        <circle className="opacity-25" cx="12" cy="12" r="10"
                stroke="currentColor" strokeWidth="4" />
        <path className="opacity-75" fill="currentColor"
              d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z" />
      </svg>

      <p className="mt-4 text-lg font-medium" aria-live="polite">
        {scan?.stage || "waiting for the server…"}
      </p>
      <p className="mt-1 text-sm text-slate-500">
        {fileName}
        {scan?.id ? ` · scan ${scan.id}` : ""}
      </p>

      {/* every message the pipeline has reported, newest last */}
      {messages.length > 0 && (
        <ol className="mx-auto mt-6 max-h-64 w-full max-w-md overflow-y-auto
                       rounded-lg border border-slate-800 bg-slate-900/70
                       px-4 py-3 text-left text-sm text-slate-400">
          {messages.map((m, i) => (
            <li key={i} className="flex gap-2 py-0.5">
              <span className="text-slate-600">{String(i + 1).padStart(2, "0")}</span>
              <span>{m}</span>
            </li>
          ))}
        </ol>
      )}

      <p className="mt-6 text-xs text-slate-600">
        This page updates by itself every 1.5 s — no need to refresh.
      </p>
    </div>
  );
}
