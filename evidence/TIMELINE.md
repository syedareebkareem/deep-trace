# DeepTrace — Timeline & State Map

> Maps every phase to **when** it happened, **which code state** produced it,
> **how many tests** passed, whether its **gate** is green, and **where the
> proof lives**. Read this to move between previous and future states.
>
> All work to date: **2026-12-02**.

---

## At a glance

| Phase | Commit | Time | Tests | Gate | Status |
|---|---|---|---|---|---|
| **P1.0** plan + environment | `2e12494` | 18:31 | — | — | ✅ done |
| **P1.1** frame extraction | `07c4bd2` | 18:56 | 20 | ✅ | ✅ done |
| **P1.2** face detection/cropping | `fc6ae55` | 19:10 | 42 | ✅ | ✅ done |
| **P1.3** model inference | `c3f1708` | 19:33 | 82 | ✅ | ✅ done |
| **P1.4** aggregation & verdict | `0b401a0` | 19:41 | 136 | ✅ | ✅ done |
| **P2.1.3** leakage-safe split | *uncommitted* | 20:xx | **177** | partial | 🔄 in progress |
| P1.5 backend API | — | — | — | — | ⬜ not started |
| P1.6 frontend | — | — | — | — | ⬜ not started |
| P1.7 PDF reports | — | — | — | — | ⬜ not started |
| P2.1 training (Kaggle) | — | — | — | — | ⬜ blocked on `kaggle.json` |

**Tests: 177 passing, 0 failing.** Cumulative growth per phase:
`0 → 20 → 42 → 82 → 136 → 177`.

---

## Phase-by-phase

### P1.0 — Plan & environment — `2e12494` (18:31)

- **What:** `plan.md` (19 phases, V1/V2/V3, 12-week schedule, gates), `.venv`
  (Python 3.14.10), `requirements.txt`, `README.md`, `.gitignore`,
  `docs/primer-01.md`.
- **Proof:** `plan.md` in repo; git history.
- **Note:** FF++/Celeb-DF access forms deliberately *not* submitted — the
  ungated mirror made them non-blocking (user decision).

### P1.1 — Frame extraction — `07c4bd2` (18:56)

- **What:** `extract_frames.py` — sampling, `read_video_info`, graceful
  errors, CLI. `tests/test_extract.py` (**20 tests**).
- **Gate:** all 6 test-kit videos exit 0; frame counts at `--every 30`:
  `396→14`, `460→16`, `693→24`.
- **Proof:** `evidence/phases/P1.1/`, chain stage `01-sampled-frames/`.

### P1.2 — Face detection & cropping — `fc6ae55` (19:10)

- **What:** `backend/pipeline/faces.py` (YuNet, 1.3× margin, 299×299),
  `tests/test_faces.py` (**22 tests**), `scripts/detection_rate.py`,
  `docs/primer-02-faces.md`.
- **Measured (our own run, not a citation):** frontal **100% (54/54)**,
  overall **108/108 = 100%**, mean **60.8 ms/frame** (slowest 82.3).
- **Gate:** detection rate recorded and explained.
- **Proof:** `evidence/phases/P1.2/`, chain stage `02-face-crops/`
  (mean detector confidence 0.9388 on `original_000`).

### P1.3 — Model inference — `c3f1708` (19:33)

- **What:** `backend/pipeline/infer.py` — preprocessing contract,
  `FramePredictor`, `Provenance`, `UntrainedModelError` honesty gate.
  `tests/test_infer.py` (**40 tests**), `docs/primer-03-inference.md`.
- **Design decision recorded here:** no documented, ungated Xception-on-FF++
  checkpoint exists publicly, so V1 trains its own (user decision:
  *"train our own on Kaggle now"*).
- **Gate:** script takes a video path and prints per-frame probabilities;
  both members can explain what a probability of 0.83 means.
- **Proof:** `evidence/phases/P1.3/`, chain stage `03-model-scores.json`.

### P1.4 — Aggregation & three-tier verdict — `0b401a0` (19:41)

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

### P2.1.3 — Leakage-safe split — *in progress*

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

---

## Data states (what exists on disk right now)

| Path | What | Size | State |
|---|---|---|---|
| `data/datasets/FaceForensics++_C23.zip` | source archive, byte-verified `17883848075` | 16.66 GB | ✅ final |
| `data/datasets/FaceForensics++_C23/` | 7000 videos extracted (1000 real + 6000 fake × 6 methods) | 16.7 GB | ✅ final |
| `data/splits/ffpp_c23_split.json` | train/val/test manifest, leakage-checked | small | 🔄 current |
| `data/testkit/` | 6 demo videos + manifest | 11 MB | ✅ stable |
| `data/testkit/frames_smoke/` | **earlier** 20-frame smoke test | 5 MB | 🗄️ kept (earlier state) |
| `data/face_crops/` | **earlier** P1.2 crop run (6 folders) | small | 🗄️ kept (earlier state) |
| `frames/` | P1.1 sampled frames | small | 🗄️ kept |
| `evidence/chains/` | 6 complete video journeys | 52 MB | ✅ current |
| `models/face_detection_yunet_2023mar.onnx` | YuNet detector | 232 KB | ✅ stable |

🗄️ = an **earlier state**, deliberately retained. Nothing has been removed.

---

## Open items (for Areeb & Hamna)

- [ ] **`kaggle.json`** — needed before P2.1 training can start.
      Create at <https://www.kaggle.com/settings/api> → *Generate New Token*.
- [ ] **Lit notes 1.0.4 / 1.0.5** — reading tasks, not done yet (A + H).
- [ ] **Task 1.4.4 threshold calibration** — run the 6 test-kit videos,
      record where real and fake scores land, update `docs/thresholds.md`,
      and **both members sign the review log** (plan test T5).
- [ ] **FF++ / Celeb-DF official forms** — deferred by user decision; not
      blocking (ungated mirror in use).
- [ ] **Re-run the evidence chain after training** — produces `v2-…-trained`
      next to `v1-…-untrained`, making the before/after directly comparable.

---

*To add a phase: append a row to **At a glance**, write its section, and
create `evidence/phases/<PHASE>/gate.md` + `tests.txt`. Never edit an
existing phase's records — add a new one.*
