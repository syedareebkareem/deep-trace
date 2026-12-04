# Primer 05 — React: Components, State, and Fetch

> **Phase P1.6 · Task 1.6.1**
> Prerequisite: Primer 04 (HTTP). This primer assumes you know what a
> request, a JSON body and a status code are — you'll be writing the
> code that sends them.

---

## 1. What we are doing in this phase

P1.5 built an API that works with curl. **curl is not a product.**

P1.6 builds the thing a person actually uses:

```
open browser  →  drop in a video  →  watch it progress  →  read a verdict
```

Three screens, one page, built against the frozen contract in
`docs/api.md` — which is why we wrote it first. You will never import
the Python pipeline; you only speak HTTP.

---

## 2. What React is, in one paragraph

React is a JavaScript library that **describes what the screen should
look like for a given state**, and updates the DOM for you when that
state changes. You never write `document.getElementById(...)` or
`element.innerHTML = ...`. You write a function:

```jsx
function VerdictCard({ verdict, score }) {
  return <h2>{verdict}: {score}</h2>;
}
```

and React keeps the real DOM in sync. That inversion — *you describe,
React renders* — is the single idea everything else follows from.

### Why not plain HTML + `fetch`?

You could. For a static page you should. But our UI has three
conditional states (uploading / progressing / finished) and one of them
updates every 1.5 seconds. In plain JS that becomes a tangle of
`style.display` toggles and `innerHTML` strings where the data and the
markup drift apart. React removes that class of bug by making the UI a
**pure function of state**: change the state, and the correct markup is
rebuilt.

---

## 3. Components

A component is a function that returns JSX (HTML-like syntax):

```jsx
function UploadPage() {
  return (
    <main>
      <h1>DeepTrace</h1>
      <DropZone />
    </main>
  );
}
```

Rules that matter in practice:

| Rule | Why |
|---|---|
| Component names are **PascalCase** | `<UploadPage/>` vs `<uploadPage/>` — JSX treats lowercase as an HTML tag |
| Return **one** root element (or a fragment `<>...</>`) | A function returning two siblings has no single place to mount |
| Reuse by composing | `<DropZone/>` inside `<UploadPage/>` — not by copy-pasting markup |
| Props are **read-only** | A component never mutates its own props; it computes a new render |

**Props** are how a parent passes data down:

```jsx
<VerdictCard verdict="Inconclusive" score={0.50294} />
//              ^ prop          ^ prop (numbers use braces)
```

```jsx
function VerdictCard({ verdict, score }) {   // destructured
  return <div>{verdict} — {score.toFixed(4)}</div>;
}
```

---

## 4. State — the part that makes it interactive

**State** is a component's private, changeable data. When it changes,
React re-renders the component.

```jsx
import { useState } from "react";

function Counter() {
  const [n, setN] = useState(0);     // [current value, setter]
  return <button onClick={() => setN(n + 1)}>{n}</button>;
}
```

Three things to internalise:

1. **Never mutate state directly.** `n = 5` does nothing — React
   doesn't see it. `setN(5)` schedules a re-render.
2. **State is snapshot-based.** Inside one render, `n` is the value at
   *that* render. Two `setN(n+1)` calls in the same handler both compute
   `n+1` — use the functional form `setN(prev => prev + 1)` when the new
   value depends on the old.
3. **Derived values are not state.** If you can compute it from state
   during render (`const pct = done / total`), don't store it. Stored
   copies drift.

### The state our app actually needs

```jsx
const [file, setFile] = useState(null);        // chosen video
const [scan, setScan] = useState(null);        // {id, status, stage, ...}
const [result, setResult] = useState(null);    // verdict + scores
const [error, setError] = useState("");        // any failure path
```

That's it. Four pieces. Every screen below is a function of those four.

### Conditional rendering

```jsx
if (error)   return <ErrorBanner message={error} />;
if (result)  return <ResultPage result={result} />;
if (scan)    return <ProgressView scan={scan} />;
return        <UploadPage onPick={setFile} />;
```

React has no `v-if`. You return different JSX — which is why the
"conditional render" concept is listed in this task.

---

## 5. Effects — talking to the outside world

`useEffect` runs code **after** render, for things React does not do
itself: network requests, timers, subscriptions.

```jsx
import { useEffect } from "react";

useEffect(() => {
  if (!scanId) return;                    // no id, no poll
  const timer = setInterval(async () => {
    const r = await fetch(`/api/scans/${scanId}`);
    const data = await r.json();
    setScan(data);
    if (data.status === "done" || data.status === "failed") {
      clearInterval(timer);               // STOP polling
    }
  }, 1500);                               // every 1.5 s - per docs/api.md

  return () => clearInterval(timer);      // cleanup: run before next effect
}, [scanId]);                             // re-run only when scanId changes
```

Read the dependency list `[scanId]` as: *"re-run this effect whenever
`scanId` changes, and only then."* Omitting it is the classic bug — the
effect closes over a stale value and polls the wrong id forever.

The **cleanup function** (the returned `() => clearInterval(...)`) runs
before the effect re-runs and on unmount. Without it, navigating away
from a running scan leaves a timer hammering the API.

> **Why `setInterval` and not `setTimeout` in a loop?** Both work;
> `setInterval` with a cleanup is one expression instead of two, and the
> cleanup is what prevents leaks either way.

---

## 6. Fetching — the contract in code

The polling endpoint and the results endpoint come straight from
`docs/api.md`:

```jsx
// POST /api/scans  (multipart, field name MUST be "video")
const body = new FormData();
body.append("video", file);
const r = await fetch("/api/scans", { method: "POST", body });
if (!r.ok) {
  const { detail } = await r.json();      // every error is {"detail": ...}
  setError(detail);                       // show it inline (task 1.6.6)
  return;
}
const job = await r.json();               // 202 -> {id, status:"queued"}
setScan(job);
```

Details worth getting right the first time:

- **Do not set `Content-Type` manually** with `FormData`. The browser
  must add the `boundary=...` itself; a manual header breaks it.
- **`fetch` does not reject on HTTP errors.** A 404 resolves happily —
  you must check `r.ok`. Forgetting this is the #1 fetch bug.
- **Field name is `video`.** The API declares `video: UploadFile`;
  rename it and every upload 422s.
- **Relative paths.** `/api/scans`, never `http://localhost:8000/...`
  — the Vite proxy (and later, the same-origin production build) makes
  the port irrelevant.

---

## 7. The five failure states the UI must show (task 1.6.6)

| State | Cause | UI must show |
|---|---|---|
| Rejected file | 400/413 from POST | inline error under the drop zone, no crash |
| Scan failed | `status: "failed"` | the `error` string from the status payload |
| Network down | `fetch` throws | "cannot reach the server" — not an infinite spinner |
| Polling never ends | safety net | stop after a bounded number of polls and say so |
| Result not ready | 409 from results | keep polling; 409 means *early*, not *broken* |

The third one is why every `await fetch(...)` in our code sits in a
try/catch. **A rejected promise that escapes an effect is a silent
failure** — React logs it and the spinner spins forever. Gate test T3
(kill the backend mid-analysis) exists precisely to catch this.

---

## 8. Sizing the screens (task T4)

Two widths matter: **1280px** (desktop, the supervisor's demo) and
**390px** (a phone). Tailwind's responsive prefixes make this cheap:

```jsx
<div className="grid gap-4 sm:grid-cols-2">
```

`sm:` applies at ≥640px. The rule we follow: **mobile-first defaults,
then add columns as the viewport grows.** Never `max-md:` on the
primary layout — it means every new breakpoint has to be enumerated.

---

## 9. Glossary

| Term | Meaning |
|---|---|
| **component** | a function returning JSX; the unit of reuse |
| **JSX** | HTML-like syntax compiled to `React.createElement` calls |
| **props** | read-only data passed from parent to child |
| **state** | a component's changeable data; changing it re-renders |
| **render** | computing what the UI should look like for the current state |
| **effect** | side work after render — fetches, timers, subscriptions |
| **conditional render** | returning different JSX depending on state |
| **controlled input** | an input whose value lives in state, not in the DOM |
| **cleanup** | function returned from an effect; runs before it re-runs |

---

## 10. Check yourself (Gate P1.6)

1. Why does the UI poll every 1.5 s instead of holding one connection
   open? *(You answered this in Primer 04 — same answer applies.)*
2. A `fetch` to `/api/scans/x/results` returns 409 while the scan runs.
   Is that an error? What does the UI do?
3. Why must the `useEffect` poller return `clearInterval`?
4. What four pieces of state does the whole app need?
5. `setInterval` fires but the page shows an infinite spinner when the
   backend is killed. What's missing?

---

*Next: `frontend/` — scaffold, upload page, progress view, result page.*
