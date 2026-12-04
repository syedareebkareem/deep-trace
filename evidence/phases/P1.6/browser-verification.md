# P1.6 browser verification — GUI tested in a real browser

**Date:** 2026-12-04
**Environment:** Chromium via OpenCode browser tools, `localhost:5173`
(Vite) → proxy → `127.0.0.1:8000` (uvicorn). Video: testkit
`original_000.mp4` (873 KB). Predictor **UNTRAINED** — same caveat as
the P1.5 gate.

Batch F2 covers plan tasks **1.6.3 (upload), 1.6.4 (progress),
1.6.5 (result), 1.6.6 (error states)**.

---

## T1 — happy path: upload → verdict without page reload ✅

Drop `original_000.mp4` onto the drop zone:

1. upload accepted → progress view appeared automatically
   (`stage: starting`, then pipeline messages, no manual refresh)
2. result page rendered on its own when polling saw `done`:

```
Warning: MODEL IS NOT TRAINED — outputs are random and are NOT
         detections. Plumbing test only.
VERDICT   Inconclusive
VIDEO SCORE  0.4995
Method mean · Frames scored 27 · No face 0 · Thresholds 0.4–0.7 (provisional)
Frame scores: 27 bars, flagged frames in red
Flagged frames (3): #7, #17, #6 — "top 10% of this video's frames"
[Analyse another video]
```

**Console errors during this happy path: ZERO.**

The score ≈ 0.4995 on every frame is the untrained model — a coin
flip, exactly what the warning says. It proves the UI plumbing, not
detection.

## T2 — invalid file → inline error, no crash ✅

Dropped `plan.md` (a text file):

```
'plan.md' is not a supported video type. Use one of:
.mp4 .mov .avi .mkv .webm .m4v
```

Rendered as `role="alert"` under the drop zone; page stayed usable;
**console errors: zero**.

## T3 — backend killed mid-analysis → failure state, not a spinner ✅

Method: a scheduled killer was armed to stop the uvicorn process 15 s
after upload (first attempt failed because the kill ran in the
foreground and blocked the upload — recorded here because the failed
attempt is part of the proof trail). Server log for the successful
attempt:

```
POST /api/scans → 202
GET /api/scans/2a601307a65f405c → 200   (x10, polling every 1.5 s)
WARN @8.2s  (model loading)
[SCHEDULED KILL fired: PID 1284 at 08:36:32]   ← analysis still running
```

UI behaviour after the kill:

- next poll received **HTTP 502** from the Vite proxy (upstream dead)
- UI showed an **alert** and returned to the upload view — no infinite
  spinner, no blank page, no crash
- first wording was the bare `"Request failed (502)"`; `api.js` was
  then changed so any ≥500 without a JSON detail reads:
  *"The DeepTrace server could not process this request (HTTP 502).
  Is the backend still running?"* — a sentence a person can act on.

The console shows the browser's own `Failed to load resource … 502`
line — Chromium logs failed fetches regardless of how the page handles
them; this is not an uncaught error.

## T4 — result page at 1280 px and 390 px ✅

No viewport-resize control exists in the browser tooling, so widths
were emulated with **same-origin iframes** (media queries evaluate
against the iframe's own box, so `sm:` breakpoints behave exactly as on
a real device of that width):

- **390 × 844 iframe** — full flow (upload → progress → result)
  executed *inside* the phone-width frame. Single-column layout,
  verdict card, bars and flagged list all readable; no horizontal
  overflow.
- **1280 px** — the same live React tree was widened in place (no
  reload). Full-width layout, four-column metadata row, bars span the
  card.

Screenshots captured during the run (session artifacts).

## T5 — all 6 test-kit videos → rendered result ✅

Every video was dropped through the UI, polled to `done`, and rendered
a result page (verdict + score + 27–47 frame bars):

| Video | Frames scored | Verdict |
|---|---|---|
| `original_000.mp4` | 27 | Inconclusive |
| `original_001.mp4` | 31 | Inconclusive |
| `original_002.mp4` | 47 | Inconclusive |
| `Deepfakes_000_003.mp4` | 27 | Inconclusive |
| `Deepfakes_001_870.mp4` | 31 | Inconclusive |
| `Deepfakes_002_006.mp4` | 47 | Inconclusive |

All six are **Inconclusive** because the predictor is untrained — a
coin flip between 0.4 and 0.7, exactly what the warning says. T5 tests
that the UI *renders* a result, not that it detects; detection numbers
arrive in B7 with the trained checkpoint. Frame counts differ because
the videos have different lengths (one sampled frame per 15).

**Observation recorded honestly:** the *same* video scored 0.4995 /
0.4971 / 0.5046 across separate runs. Isolated before drawing any
conclusion:

```
same crop file, same process, three calls:
  0.4918524623  0.4918524623  0.4918524623   identical: True
```

So the model and torch are bit-deterministic — the drift comes from
**re-extracting frames on every scan** (each scan gets a fresh work
dir; ffmpeg's decode/sampling is not guaranteed bit-reproducible
across runs). Spread ≈ 0.008 on an untrained model. Not a defect in
inference, and it does not affect B7 (evaluation scores one fixed set
of crop files in one pass). Flagged here so nobody is surprised later.

## T6 — zero console errors on the happy path ✅

Recorded in T1 above: `console({level:"error"})` returned an empty
array after a full upload→result cycle. The only error ever logged in
this session was the browser's own `Failed to load resource … 502`
line from the T3 kill test (Chromium logs failed fetches no matter how
the page handles them — it was handled, with an alert).

---

## Notes for the supervisor

- Every number shown (0.4995, 27 frames) comes from the **untrained**
  V1 predictor. The trained checkpoint (P2.1/B6) will replace it; the
  UI does not change.
- The UI never invents a percentage: progress shows the pipeline's own
  stage messages, in order, exactly as recorded by the backend.
