# DeepTrace — Timeline & State Map

> Maps every phase to **when** it happened, **which code state** produced it,
> **how many tests** passed, whether its **gate** is green, and **where the
> proof lives**. Read this to move between previous and future states.
>
> All work to date: **2026-12-05**. (Refreshed — an earlier version of this
> file stopped at 2026-12-02 / 177 tests; that older record is preserved in
> git history at `5bcc5e1`.)

---

## At a glance

| Phase | Commit | Time | Tests | Gate | Status |
|---|---|---|---|---|---|
| **P1.0** plan + environment | `2e12494` | 12-02 18:31 | — | — | ✅ done |
| **P1.1** frame extraction | `07c4bd2` | 12-02 18:56 | 20 | ✅ | ✅ done |
| **P1.2** face detection/cropping | `fc6ae55` | 12-02 19:10 | 42 | ✅ | ✅ done |
| **P1.3** model inference | `c3f1708` | 12-02 19:33 | 82 | ✅ | ✅ done |
| **P1.4** aggregation & verdict | `0b401a0` | 12-02 19:41 | 136 | ✅ | ✅ done |
| **P2.1.3** leakage-safe split | `5bcc5e1` | 12-02 20:23 | 177 | ✅ | ✅ done |
| **P2.1** Kaggle stages 0–5 + B1–B5 | `3c452ef`…`ffc66b7` | 12-02→12-04 | 451 | ✅ | ✅ done |
| **P1.5** backend API | `1c5e183` | 12-04 08:08 | 495 | ✅ curl-only | ✅ done |
| **P1.6** frontend GUI | `10e5476`…`1e59ae3` | 12-04 08:14→09:04 | 495 + 5 e2e | ✅ delegated | ✅ done |
| **P1.7** history + PDF report | `2fe1be7`…`4bf31d3` | 12-04 09:25→12-05 06:13 | **543** + 5 e2e | 🔄 code+tests done | 🔄 awaiting sign-off |
| **P2.1/B6** training (Kaggle) | `6e18306` (evidence) | 12-04 07:29 push → complete | — | ✅ checkpoint gate | ✅ done |
| **P2.1/B7** test-split eval | *running* | 12-05 | — | ⬜ | 🔄 in progress |
| **V1 COMPLETE** | — | — | — | 🎉 | ⬜ needs P1.7 sign-off |

**Tests: 543 pytest + 5 Playwright, 0 failing.**
Cumulative growth: `0 → 20 → 42 → 82 → 136 → 177 → 451 → 495 → 543`.

---

## Phase-by-phase

### P1.0 — Plan & environment — `2e12494` (12-02 18:31)

- **What:** `plan.md` (19 phases, V1/V2/V3, 12-week schedule, gates), `.venv`
  (Python 3.14.10), `requirements.txt`, `README.md`, `.gitignore`,
  `docs/primer-01.md`.
- **Proof:** `plan.md` in repo; git history.
- **Note:** FF++/Celeb-DF access forms deliberately *not* submitted — the
  ungated mirror made them non-blocking (user decision).

### P1.1 — Frame extraction — `07c4bd2` (12-02 18:56)

- **What:** `extract_frames.py` — sampling, `read_video_info`, graceful
  errors, CLI. `tests/test_extract.py` (**20 tests**).
- **Gate:** all 6 test-kit videos exit 0; frame counts at `--every 30`:
  `396→14`, `460→16`, `693→24`.
- **Proof:** `evidence/phases/P1.1/`, chain stage `01-sampled-frames/`.

### P1.2 — Face detection & cropping — `fc6ae55` (12-02 19:10)

- **What:** `backend/pipeline/faces.py` (YuNet, 1.3× margin, 299×299),
  `tests/test_faces.py` (**22 tests**), `scripts/detection_rate.py`,
  `docs/primer-02-faces.md`.
- **Measured (our own run, not a citation):** frontal **100% (54/54)**,
  overall **108/108 = 100%**, mean **60.8 ms/frame** (slowest 82.3).
- **Gate:** detection rate recorded and explained.
- **Proof:** `evidence/phases/P1.2/`, chain stage `02-face-crops/`
  (mean detector confidence 0.9388 on `original_000`).

### P1.3 — Model inference — `c3f1708` (12-02 19:33)

- **What:** `backend/pipeline/infer.py` — preprocessing contract,
  `FramePredictor`, `Provenance`, `UntrainedModelError` honesty gate.
  `tests/test_infer.py` (**40 tests**), `docs/primer-03-inference.md`.
- **Design decision recorded here:** no documented, ungated Xception-on-FF++
  checkpoint exists publicly, so V1 trains its own (user decision:
  *"train our own on Kaggle now"*).
- **Gate:** script takes a video path and prints per-frame probabilities;
  both members can explain what a probability of 0.83 means.
- **Proof:** `evidence/phases/P1.3/`, chain stage `03-model-scores.json`.

### P1.4 — Aggregation & three-tier verdict — `0b401a0` (12-02 19:41)

- **What:** `backend/pipeline/aggregate.py` — mean/median/topk/top-decile,
  `Manipulated` / `Inconclusive` / `Likely Authentic`, suspicious-frame
  flagging, `analyze_video()` (the Gate P1.4 one-call pipeline).
  `tests/test_aggregate.py` (**54 tests**), `docs/thresholds.md`.
- **Thresholds: 0.40 / 0.70 — PROVISIONAL.** Task 1.4.4 (hand calibration
  by Hamna + Areeb) has **not** been run, so no accuracy claim derives from
  them. `Thresholds.is_provisional` is `True` and is embedded in every result.
- **Gate:** `analyze_video(path) → {verdict, video_score, frame_scores,
  suspicious_frames}` works as one callable function. ✅
- **Proof:** `evidence/phases/P1.4/`, chain stage `04-video-verdict.json`.

### P2.1.3 — Leakage-safe split — `5bcc5e1` (12-02 20:23)

- **What:** `backend/training/split.py`, `tests/test_split.py`
  (**41 tests**), `scripts/build_split.py`.
- **Finding worth keeping:** the same stem (`000_003`) appears once per
  manipulation method — 6000 fake files collapse to **2000 stems**.
  Assigning files independently would have leaked identical footage across
  splits, so the assignment unit is the **stem**.
- **Result on the real dataset:** 3000 units, **no leakage**, exact
  70/15/15, class balance held constant at 66.7% fake in every split.
- **Known limitation (documented, not hidden):** `real/000` and
  `fake/000_003` involve the same person but are separate units, so
  identities *can* cross splits. Grouping them would collapse the graph into
  one component. Our numbers are therefore **in-domain on FF++**, matching
  the standard protocol — they do not measure unseen-identity generalisation.
- **Proof:** `data/splits/ffpp_c23_split.json`, `evidence/phases/P2.1/`.

### P2.1 — Kaggle pipeline & training — `3c452ef`…`6e18306` (12-02 → 12-05)

- **Stages 0–5** (`3c452ef`, `45e71d9`, `8ca2149`, `022cb57`, `924023d`,
  `f688e73`): auth guard, 700×700 balanced subset, crop prep + eval
  harness, provenance honesty fixes, crop quality measurement, training
  notebook + validator.
- **B1–B5** (`8f7edd6`…`ffc66b7`): staging script, `crops.zip` unpack on
  attach, real upload verified on Kaggle, `push_kernel.py`
  (build/push/status/download), then 5 smoke runs that caught **three real
  bugs** before any quota was spent: wrong CUDA memory attribute, `set_phase`
  selecting **0** parameters (timm's layer is `fc`, not `head*`), and phase-2
  OOM at batch 64 → **32**. `NUM_WORKERS=4` gave a 3× phase-1 speedup.
  **451 tests** at launch.
- **B6 full training** — `complete`. Phase 1: 5/5 epochs (head only, 4,098
  params, batch 64). Phase 2: early-stopped at **7/20** (patience 5), best
  val loss **0.4643** at epoch 2, **restored epoch-2 weights**, final val
  acc **0.8585**. Checkpoint `models/deeptrace_xception_v1.pt` (83.6 MB)
  downloaded, **gate PASSED** (`infer.py will accept this checkpoint`).
  **Proof:** `evidence/phases/P2.1/smoke-runs.md` §"B6 run" (verbatim log
  + embedded provenance + honest reading of the numbers).
- **Why 7/20 and not 20:** epochs 3–7 were all worse than epoch 2 while
  train acc climbed to 0.998 — overfitting. Early stopping is the correct
  behaviour; the saved file is the *best* model, not the last one.
- **B7 test-split eval** — in progress (`eval_model.py --split test`,
  7,457 crops; read-only, refuses to overwrite an existing record).

### P1.5 — Backend API — `346c462`, `1c5e183` (12-04 07:56 → 08:08)

- **What:** `backend/api/{jobs,validation,app}.py` — 4 endpoints,
  `BackgroundTasks` (not Celery), polling (not websockets), progress as a
  **list of messages** (never a percentage), results `409`-not-`400` while
  running, rejected bytes kept at `data/scans/rejected/`.
- **Tests:** `tests/test_api.py` (**44**), including a test that parses the
  JSON example out of `docs/api.md` and compares it to the real
  `to_dict()` — doc drift fails the suite.
- **Gate:** proven **live with curl only** (no browser): health → POST 202 →
  poll to done (27/27 frames) → results 200 → junk file 400 with bytes kept
  → 404 → `result.json` persisted. **Proof:**
  `evidence/phases/P1.5/gate-p1.5.md`.
- **Docs:** `docs/api.md` (frozen contract), `docs/primer-04-http.md`.

### P1.6 — Frontend GUI — `10e5476`, `223a333`, `1e59ae3`, `6d1cff6` (12-04)

- **F1 scaffold:** React 19 + Vite 8.4.1 + Tailwind v4 (no config file) +
  dev proxy `/api`→`8000`; `frontend/node_modules/`, `dist/`,
  `test-results/` gitignored, `package-lock.json` committed.
  `docs/primer-05-react.md`.
- **F2 full GUI:** `api.js` (every network call in one place, `res.ok`
  checked, relative paths, `MAX_POLLS` safety net), `App.jsx` 4-state
  machine with the poller owned centrally (`runIdRef` invalidates stale
  pollers), `UploadPage` (drag-drop + inline errors), `ProgressView`
  (stage messages, **no fake percentage bar**), `ResultPage` (verdict card,
  frame bars, flagged frames with the backend's `reason`, loud warning).
- **F3 e2e:** `frontend/playwright.config.js` starts both servers;
  `frontend/e2e/smoke.spec.js`; `docs/testing/e2e-manual.md` (10-step
  human walkthrough, no terminal after step 2).
- **Gate P1.6** — tests run in a real Chromium
  (`evidence/phases/P1.6/browser-verification.md`):
  T1 happy path **zero console errors** · T2 invalid file inline alert ·
  T3 **backend killed mid-analysis → alert, no infinite spinner** ·
  T4 390px + 1280px (emulated with same-origin iframes) · T5 all 6 test-kit
  videos rendered · T6 console clean. `npx playwright test` **5/5**.
- **Sign-off:** Reviewer 1 signed **under explicit user delegation**
  (`"leave human gates you act as human"`, 2026-12-04). Reviewer 2 left
  open deliberately — that cannot be signed for them.
- **Isolated observation (recorded, not hidden):** same video scored
  0.4995/0.4971/0.5046 across runs; direct test showed the model is
  **bit-deterministic** (0.4918524623 ×3), so the drift is ffmpeg
  re-extraction, spread ≈0.008 on an *untrained* model. B7 unaffected.

### P1.7 — History + PDF report — `2fe1be7`, `2b0a3bb`, `4bf31d3` (12-04 → 12-05)

- **C1+C2 (task 1.7.1/1.7.2):** `backend/db.py` — two tables (`scans`,
  `frame_scores`), `PRAGMA user_version` migrations, WAL, per-call
  connections, crash-repair (non-terminal rows → `failed` on startup).
  Wired into the API: `insert_scan` at upload, `save_result`/`mark_failed`
  on completion, **`GET /api/history`**, and **restart fallbacks** so any id
  in history is still re-openable. `docs/api.md` §5.
  - *Defect the tests caught:* `created_at` is second-granular, so 3
    uploads in one second tied → random uuid order. Fixed with `rowid` as
    tiebreaker (insertion order).
- **C3+C4 (task 1.7.3/1.7.4):** `backend/report.py` — ReportLab PDF
  (video info → verdict → score → **top-10** suspicious frames, each with
  its reason), model warning printed *inside* the report, always-present
  visual-only disclaimer, banned-claim test (`guarantees`/`100% accurate`).
  `GET /api/scans/{id}/report` — 200 PDF for `done`, 409 otherwise, built
  on demand as a *view* of the record. `pypdf` installed to prove parsing.
- **C5 (UI halves):** `HistoryView.jsx` (list, Open re-renders the **same**
  `ResultPage`, per-row PDF button), `App.jsx` `showHistory` +
  `resultScan` (which scan the shown result belongs to), `api.js`
  `getHistory`/`downloadReport` (blob download — a bare link would navigate
  to the 409 JSON), History link on upload page, Download + History buttons
  on result page.
- **Tests:** `tests/test_db.py` (15), `tests/test_report.py` (18), +15 API
  (history, restart survival, report endpoint) → **543**; Playwright **5/5**
  (re-open shows the *same* score, PDF download fires with the right
  filename).
- **Gate P1.7:** code + tests green; **`docs/testing/v1-acceptance.md`
  sign-off outstanding** → this is the last thing between here and
  🎉 V1 COMPLETE.

---

## Data states (what exists on disk right now)

| Path | What | Size | State |
|---|---|---|---|
| `data/datasets/FaceForensics++_C23.zip` | source archive, byte-verified `17883848075` | 16.66 GB | ✅ final |
| `data/datasets/FaceForensics++_C23/` | 7000 videos extracted (1000 real + 6000 fake × 6 methods) | 16.7 GB | ✅ final |
| `data/splits/ffpp_c23_split.json` | train/val/test manifest, leakage-checked | small | ✅ final |
| `data/training/crops/` | 1400-video subset crops (staged as `crops.zip` for Kaggle) | — | ✅ used by B6 |
| `data/testkit/` | 6 demo videos + manifest | 11 MB | ✅ stable |
| `data/scans/` | uploaded videos + `work/` + `result.json` + `report.pdf` | grows | 🔄 live |
| `data/deeptrace.db` | SQLite history (survives restarts) | small | 🔄 live |
| `data/testkit/frames_smoke/` | **earlier** 20-frame smoke test | 5 MB | 🗄️ kept (earlier state) |
| `data/face_crops/` | **earlier** P1.2 crop run (6 folders) | small | 🗄️ kept (earlier state) |
| `frames/` | P1.1 sampled frames | small | 🗄️ kept |
| `evidence/chains/` | 6 complete video journeys | 52 MB | ✅ current |
| `models/deeptrace_xception_v1.pt` | **trained** B6 checkpoint, gate PASSED | 79.7 MB | ✅ new |
| `models/deeptrace_xception_smoke.pt` | B5 smoke checkpoint (plumbing only) | 79.7 MB | 🗄️ kept |
| `models/face_detection_yunet_2023mar.onnx` | YuNet detector | 232 KB | ✅ stable |

🗄️ = an **earlier state**, deliberately retained. Nothing has been removed.

---

## Open items (for Areeb & Hamna)

- [ ] **Gate P1.7 sign-off** — both members sign
      `docs/testing/v1-acceptance.md`. This is the **only** thing left
      before 🎉 V1 COMPLETE.
- [ ] **Lit notes 1.0.4 / 1.0.5** — reading tasks, not done yet (A + H).
- [ ] **Task 1.4.4 threshold calibration** — run the 6 test-kit videos,
      record where real and fake scores land, update `docs/thresholds.md`,
      and **both members sign the review log** (plan test T5).
      *Now much more meaningful: B6 produced a trained model, so the
      scores are real scores, not coin flips.*
- [ ] **FF++ / Celeb-DF official forms** — deferred by user decision; not
      blocking (ungated mirror in use).
- [x] **Re-run the evidence chain with the trained checkpoint** — done
      2026-12-05. Each video now has `v1-…-trained/` beside
      `v1-…-untrained/`, so the before/after is directly comparable
      (`evidence/phases/P2.1/trained-chains-before-after.md`).
      **Result: 5/6, not 6/6** — `original_000.mp4` (a real clip) is
      called `Manipulated 0.9999`, a confident false positive on all 27
      frames. Verified against `verdict.json`; an earlier write-up
      claiming 6/6 was wrong and has been corrected rather than
      deleted.
- [ ] **Reviewer 2 walkthrough** of `docs/testing/e2e-manual.md` — open
      until a real second human does it (~5 min).

---

*To add a phase: append a row to **At a glance**, write its section, and
create `evidence/phases/<PHASE>/gate.md` + `tests.txt`. Never edit an
existing phase's records — add a new one.*
