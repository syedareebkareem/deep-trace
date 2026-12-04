# DeepTrace — Master Project Plan

**AI-Powered Visual Deepfake Video Detection and Forensic Analysis System**

| | |
|---|---|
| **Team** | Areeb · Hamna |
| **Assistant** | AI engineering mentor (this repository) |
| **Duration** | 3 months / 12 weeks |
| **Scope** | **Visual analysis only** — no audio, no voice, no AV synchronisation |
| **Status** | 🟡 Stage 0 — Research & Planning |

---

## Table of Contents

1. [How to Read This Plan](#1-how-to-read-this-plan)
2. [Version Philosophy — Why V1, V2, V3](#2-version-philosophy--why-v1-v2-v3)
3. [Repository & Working Agreement](#3-repository--working-agreement)
4. [Phase Gates — Definition of Done](#4-phase-gates--definition-of-done)
5. [V1 — Basic Working System](#5-v1--basic-working-system)
6. [V2 — Improved Forensic Analysis](#6-v2--improved-forensic-analysis)
7. [V3 — Advanced Detection](#7-v3--advanced-detection)
8. [12-Week Calendar](#8-12-week-calendar)
9. [Task Division — Areeb & Hamna](#9-task-division--areeb--hamna)
10. [Testing Strategy](#10-testing-strategy)
11. [Risks & Backup Plans](#11-risks--backup-plans)
12. [Learning Path (ordered)](#12-learning-path-ordered)
13. [Change Log](#13-change-log)

---

## 1. How to Read This Plan

Every **Version** (V1/V2/V3) is split into **Phases**. Every Phase contains:

- **Why this phase exists** — the reasoning, not just the task list
- **Tasks** — assigned to Areeb, Hamna, or the Assistant
- **Deliverables** — what must physically exist when the phase ends
- **Tests** — the rigorous checks that must pass
- **Gate** — the pass/fail criteria that block progress until met

```
Version (V1)
 └── Phase (P1.1)
      ├── Task → owner → deliverable
      ├── Tests (must all pass)
      └── GATE → only then: next phase
```

**Rule: no phase starts until the previous phase's gate is green.** If a gate fails, the phase is re-entered, not skipped.

**Owner legend:** `A` = Areeb · `H` = Hamna · `AI` = AI assistant (writes scaffolding, tests, docs, reviews)

---

## 2. Version Philosophy — Why V1, V2, V3

### Why split at all?

A deepfake detector has two independent difficult problems hiding inside it:

1. **The pipeline problem** — video in, frames out, faces cropped, scores aggregated, report generated.
2. **The model problem** — is the classifier actually any good, on *unseen* data, under compression, and can we explain it?

Beginners fail FYPs by attacking both at once. The phased versioning separates them so that **a working, demonstrable system exists as early as Week 5–6**, and every later version is an *improvement on something that already works* — never a rewrite.

### V1 — Basic Working System

| | |
|---|---|
| **Why** | Prove the entire pipeline runs end-to-end with a *pretrained, untuned* model. Remove all unknowns about video decoding, face detection, API plumbing, and UI flow **before** any training consumes your limited GPU time. |
| **Core bet** | A pretrained Xception on FaceForensics++ gives usable frame-level scores immediately — so the engineering can be validated independently of the ML. |
| **Deliberately excluded** | Fine-tuning, Grad-CAM, timelines, history, metadata, LSTM. Anything that cannot be built on a broken pipeline is deferred. |
| **Success looks like** | Upload any MP4 → get a video verdict + downloadable PDF in under 60 s, on a laptop CPU. |

**Improvement path to V2:** V1 proves *the plumbing works* but says nothing about *trust* — the scores are unexplained, uncalibrated, from someone else's model, with no evidence trail. V2 attacks exactly that gap.

### V2 — Improved Forensic Analysis

| | |
|---|---|
| **Why** | Turn a demo into a **forensic tool**. A forensics product needs: (a) a model *you* trained and measured, (b) visual explanations, (c) an auditable trail (timeline, metadata, history), (d) a report a human can act on. |
| **Core bet** | Fine-tuning on FF++ c23 + Grad-CAM + proper face alignment measurably improves both accuracy and credibility. |
| **Deliberately excluded** | Temporal models, cross-dataset experiments, calibration. These are *research* work, not product work — and they need V2's trained model and evaluation harness to exist first. |
| **Success looks like** | A suspicious-frame timeline with Grad-CAM heatmaps, a full forensic PDF, and a scan history — demoable to a supervisor as a finished-looking product. |

**Improvement path to V3:** V2's model is still *frame-independent and in-domain* — it never sees frame order, never tested on a dataset it wasn't trained on, and its confidence numbers are not true probabilities. V3 attacks all three.

### V3 — Advanced Detection

| | |
|---|---|
| **Why** | Add the **scientific contribution** of the FYP. Frame-averaging ignores temporal evidence; in-domain accuracy overstates real-world readiness; raw softmax overstates confidence. |
| **Core bet** | A CNN+LSTM head captures frame-to-frame inconsistency; cross-dataset and compression experiments honestly quantify generalisation; temperature scaling fixes confidence. |
| **Success looks like** | Three defensible experiments (cross-dataset AUC, compression robustness curve, calibration/ECE) + an optional LSTM mode in the app — written up as your results chapter. |

**Why not go further (V4)?** Video transformers (ViT/VideoMAE/Swin) need data and GPU budget beyond a 3-month, 2-person, free-Colab project. Documented as *future work* instead — this is the correct scope discipline for a bachelor's FYP.

### The version chain, one line each

```
V1: does the machine run at all?        → pipeline correctness
V2: can a human trust and audit it?     → model ownership + explainability + evidence
V3: how far does the trust extend?      → temporal signal + generalisation limits + calibrated confidence
```

---

## 3. Repository & Working Agreement

### Repo layout

```
deeptrace/
├── plan.md                  ← this file (single source of truth)
├── README.md                ← project overview, built by Areeb in P1.1
├── docs/
│   ├── lit/                 ← literature notes (1 page per paper, both members)
│   ├── diagrams/            ← architecture, use-case, activity, sequence diagrams
│   └── report/              ← thesis chapters (drafts)
├── backend/
│   ├── main.py              ← FastAPI app          [owner: Areeb]
│   ├── pipeline/            ← extract, faces, infer, aggregate, gradcam [owner: Areeb]
│   ├── db.py                ← SQLite layer         [owner: Areeb]
│   └── report.py            ← ReportLab PDF        [owner: Areeb]
├── frontend/                ← React + Tailwind     [owner: Hamna]
├── notebooks/               ← training / experiments (Colab-synced) [owner: Areeb]
├── tests/                   ← pytest suite         [owner: AI, both extend]
├── models/                  ← .pt checkpoints (gitignored, downloaded)
└── data/                    ← uploads, frames, results (gitignored)
```

### Working agreement

| Rule | Detail |
|---|---|
| **Folder ownership** | Areeb never edits `frontend/`, Hamna never edits `backend/`. Prevents merge conflicts in a 2-person team. |
| **Branching** | `main` is always demoable. Work on `feat/<phase>-<name>`, merge via PR, other member reviews. |
| **Commits** | Small and frequent. Message format: `[P2.1] add face crop module` |
| **Daily sync** | 10 minutes: what I did, what I'm stuck on, what I'm doing next. |
| **Weekly cross-walkthrough** | 30 minutes: owner explains their module to the partner. Both must understand the whole system conceptually. |
| **Phase gate review** | Both members + AI review the gate checklist together before marking a phase done. |
| **Never commit** | `data/`, `models/*.pt`, `.venv/`, `__pycache__/`, API keys |

### AI assistant's responsibilities

- Writes scaffolding, boilerplate, and test harnesses for each phase before the human task begins
- Reviews every PR against the phase's gate criteria
- Maintains this `plan.md` (change log at the bottom)
- Teaches each task in the 10-step format: what → why → concept → tools → install → code → explain → run → test → common errors
- **Does not** do the learning for the team — tasks are sized so the humans write the meaningful code

---

## 4. Phase Gates — Definition of Done

A phase is **done** only when *all* of the following hold:

1. **Deliverables exist** and are committed to `main`
2. **Automated tests pass** — `pytest` green, coverage of the new module ≥ 70%
3. **Manual test script executed** — the phase's manual checks were run and results recorded in `docs/testing/phase-<id>.md`
4. **Works on both machines** — Areeb and Hamna each run it locally
5. **Cross-walkthrough done** — partner can explain the module without notes
6. **No open `blocker` issues** on the phase board

If a gate fails → the phase is **re-entered**. Scope may be cut *inside* the phase, but the gate is never waived.

---

## 5. V1 — Basic Working System

> **Rationale recap:** validate the whole pipeline with a pretrained model before spending any GPU time on training. Every V1 phase ends in a runnable artefact, so a partial V1 is still a demoable V1.

### Phase P1.0 — Environment & Research Foundation (Week 1)

**Why:** both members must share a working toolchain and a common vocabulary before any code exists. Delaying this causes the classic "works on my machine" week-3 crisis.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 1.0.1 | Install Python 3.10+, VS Code, Git, FFmpeg; create `deeptrace` venv | A + H | All tools verified on both machines |
| 1.0.2 | Apply for FaceForensics++ and Celeb-DF access (forms take days) | A | Access emails received / queued |
| 1.0.3 | Write `README.md`: project summary, setup, how to run | H | README on `main` |
| 1.0.4 | Read: FF++ paper §3–4 (datasets + baselines); write 1-page note in `docs/lit/` | A | `docs/lit/ffpp.md` |
| 1.0.5 | Read: DFDC dataset paper abstract + results blog; 1-page note | H | `docs/lit/dfdc.md` |
| 1.0.6 | AI delivers the **learning primer**: what AI/ML/DL/CV are, images-as-arrays | AI | `docs/primer-01.md` |

**Tests**
- T1: `python --version`, `ffmpeg -version`, `git --version` all return valid output on both laptops
- T2: `pip install opencv-python numpy` succeeds in the shared venv
- T3: `git clone` of this repo works for both members
- T4: Each lit note contains ≥ 3 real facts **with a source link** (no invented numbers)

**Gate P1.0:** both members can state, in one sentence each, *what the project does* and *what "frame-level vs video-level" means* — and the repo is cloned and runnable by both.

---

### Phase P1.1 — Frame Extraction from Video (Week 1–2)

**Why:** frames are the unit of work for everything downstream (face detection, inference, Grad-CAM, timeline). This phase also teaches file I/O, sampling, and the reality that videos are unreliable.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 1.1.1 | Write `extract_frames.py`: sample every k-th frame, save as JPG | A | Script runs on 3 videos |
| 1.1.2 | Write frame-count/FPS/duration metadata reader via `cv2.VideoCapture` | A | Printed metadata |
| 1.1.3 | Handle edge cases: unreadable file, 0-frame video, missing file | A | Graceful error messages |
| 1.1.4 | Build the **test video kit**: 3 real videos (self-recorded), 3 fake videos (FF++ samples) | H | `data/testkit/` (gitignored) + manifest |
| 1.1.5 | Write unit tests: sampling rate correctness, error paths | AI + A | `tests/test_extract.py` green |

**Tests**
- T1: On a 30 fps, 10 s video with `sample_every=15`, exactly ~20 frames are saved (±1 for rounding)
- T2: Running on a `.txt` file exits with a clear message, no traceback crash
- T3: Running twice produces the same output (deterministic)
- T4: All 6 test-kit videos process without exception
- T5: `pytest` green in CI/local

**Gate P1.1:** `python extract_frames.py <any testkit video>` produces correct sampled frames on **both** machines, and both members can explain *why we sample instead of using every frame* (speed vs temporal coverage).

---

### Phase P1.2 — Face Detection & Cropping (Week 2)

**Why:** FF++ evidence shows face-cropped Xception scores ~17 points higher than full-frame (99.26 vs 82.01 on raw). Face cropping is the single highest-leverage preprocessing decision in the project.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 1.2.1 | AI delivers YuNet face-detector teaching module (concept + code walkthrough) | AI | `docs/primer-02-faces.md` |
| 1.2.2 | Integrate OpenCV YuNet: detect face → bounding box → crop with 1.3× margin | A | `pipeline/faces.py` |
| 1.2.3 | Multi-face and no-face handling: pick largest face; flag frames with 0 faces | A | Decision logic + counters |
| 1.2.4 | Test: run detector over all test-kit frames; record detection rate | H | Detection-rate table in `docs/testing/` |
| 1.2.5 | Unit tests: box geometry, margin math, empty-result path | AI + A | `tests/test_faces.py` green |

**Tests**
- T1: On frontal test-kit frames, detection rate ≥ 90%
- T2: Frames with no face are counted, not silently dropped
- T3: 1.3× margin verified by pixel arithmetic on a known box
- T4: Processing speed recorded: ≤ 0.1 s/frame on CPU (YuNet is ~0.03 s/face)
- T5: Cropped output resized to model input (299×299 for Xception) with aspect preserved

**Gate P1.2:** every test-kit video produces a folder of face crops; detection-rate table exists; both members can explain *detection vs recognition* and *why the 1.3× margin matters*.

---

### Phase P1.3 — Model Inference (Week 3)

**Why:** first contact with the actual classifier. Separating *inference* from *training* lets V1 ship without a GPU.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 1.3.1 | AI delivers primer: CNN intuition, transfer learning, Xception architecture | AI | `docs/primer-03-cnn.md` |
| 1.3.2 | Load pretrained Xception (ImageNet weights) + pretrained deepfake head (FF++ checkpoint) | A | `pipeline/infer.py` loads and runs |
| 1.3.3 | Batch inference over face crops → per-frame fake probability | A | JSON: `[{frame_id, p_fake}, ...]` |
| 1.3.4 | Record model provenance: source URL, license, training data, reported metrics | H | `docs/model-card.md` |
| 1.3.5 | Unit tests: output range [0,1], batching equivalence, determinism in eval mode | AI + A | `tests/test_infer.py` green |

**Tests**
- T1: Output probabilities strictly within [0, 1]
- T2: Batch of 16 equals 16 individual runs (same tensors, same result)
- T3: `model.eval()` + `torch.no_grad()` — no gradients allocated (memory check)
- T4: Known-fake test-kit video scores higher than known-real video
- T5: Inference time measured: record frames/sec on CPU **and** Colab T4

**Gate P1.3:** a script takes a video path and prints per-frame probabilities; the model card exists with sources; both members can explain *what a probability of 0.83 actually means* (and what it does not).

---

### Phase P1.4 — Video-Level Aggregation & Verdict (Week 3–4)

**Why:** the product answers a *video* question, not a frame question. Aggregation policy is a design decision with real consequences — and it's the seed of V3's temporal work.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 1.4.1 | Implement aggregation: mean, median, top-k mean, threshold → verdict | A | `pipeline/aggregate.py` |
| 1.4.2 | Three-tier verdict: `Manipulated` / `Inconclusive` / `Likely Authentic` with documented thresholds | A | Threshold rationale in `docs/` |
| 1.4.3 | Suspicious-frame identification: frames above threshold + top decile | A | Flagged frame list |
| 1.4.4 | Threshold calibration by hand: run 10 test-kit videos, tune cutoffs, record | H + A | Threshold table + justification |
| 1.4.5 | Unit tests: aggregation math, edge cases (empty, all-1.0, single frame) | AI + A | `tests/test_aggregate.py` green |

**Tests**
- T1: Mean/median/top-k verified against hand-computed values
- T2: Empty frame list → explicit error, not `ZeroDivisionError`
- T3: On the 6-video test kit, all verdicts match ground truth **or** are marked `Inconclusive`
- T4: Re-running the same video gives an identical verdict (seed-free determinism)
- T5: Threshold rationale documented and reviewed by both members

**Gate P1.4:** `analyze_video(path) → {verdict, video_score, frame_scores, suspicious_frames}` works as one callable function; both members can explain *why mean alone is fragile* (outlier frames).

---

### Phase P1.5 — Backend API (Week 4)

**Why:** decouples the pipeline from the UI, enables progress reporting, and is the contract both members build against.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 1.5.1 | AI delivers primer: HTTP, REST, JSON, multipart, status codes | AI | `docs/primer-04-http.md` |
| 1.5.2 | `POST /api/scans` — upload video, validate (size/type/codec via ffprobe), create job | A | Endpoint + validation errors |
| 1.5.3 | `GET /api/scans/{id}` — status polling (`queued/running/done/failed`) | A | Status endpoint |
| 1.5.4 | `GET /api/scans/{id}/results` — scores, verdict, suspicious frames | A | Results endpoint |
| 1.5.5 | Background execution via FastAPI `BackgroundTasks` (no Celery — documented decision) | A | Non-blocking analysis |
| 1.5.6 | API contract document (request/response examples) for the frontend | AI + A | `docs/api.md` |
| 1.5.7 | Contract tests: valid upload, wrong type, oversized file, 404 scan | AI | `tests/test_api.py` green |

**Tests**
- T1: Valid MP4 → 202/201 with scan ID
- T2: `.exe` renamed `.mp4` → 400 with clear message (ffprobe catches it)
- T3: File > size limit → 413
- T4: `GET /api/scans/nonexistent` → 404
- T5: Status transitions monotonically: `queued → running → done`
- T6: Concurrent uploads (3 at once) don't corrupt each other's work dirs
- T7: `pytest` full suite green; Swagger UI (`/docs`) renders

**Gate P1.5:** a full analysis can be triggered and completed using **only** curl/Swagger — no frontend yet. Both members can explain *why polling, not websockets, for V1*.

---

### Phase P1.6 — Frontend: Upload → Result (Week 5)

**Why:** the first user-visible milestone. Built against the frozen API contract from P1.5 so the two tracks run in parallel.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 1.6.1 | AI delivers React primer: components, state, fetch, conditional render | AI | `docs/primer-05-react.md` |
| 1.6.2 | Scaffold Vite + React + Tailwind; dark theme base | H | Runs with `npm run dev` |
| 1.6.3 | Upload page: drag-and-drop, client-side size/type check, submit | H | Working upload |
| 1.6.4 | Progress view: poll status every 1.5 s, spinner + stage label | H | Live progress |
| 1.6.5 | Result page: verdict card, video score, frame score list | H | Result rendering |
| 1.6.6 | Error states: rejected file, failed scan, network down | H | All failure paths shown |
| 1.6.7 | E2E manual script + Playwright smoke test (upload → result) | AI + H | `tests/e2e/` green |

**Tests**
- T1: Upload a valid video → verdict appears without page reload
- T2: Upload an invalid file → inline error, no crash
- T3: Kill the backend mid-analysis → UI shows failure state, not infinite spinner
- T4: Result page renders correctly at 1280px and 390px widths
- T5: All 6 test-kit videos produce a rendered result
- T6: Browser console has **zero** errors during the happy path

**Gate P1.6:** a non-technical person can open the browser, upload a video, and read a verdict — with no terminal open. **V1 core milestone reached.**

---

### Phase P1.7 — SQLite History + PDF Report (Week 6)

**Why:** a forensic tool without an evidence trail or a report is a demo, not a product. History also enables V2's advanced reporting.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 1.7.1 | Schema design: `scans`, `frame_scores` tables; migrations-by-convention | A + H | `db.py` + schema doc |
| 1.7.2 | Persist every scan; `GET /api/history` + history page in UI | A + H | History list with re-open |
| 1.7.3 | ReportLab PDF v1: video info, verdict, score, top-10 suspicious frames | A | `report.py` → valid PDF |
| 1.7.4 | `GET /api/scans/{id}/report` download endpoint | A | Download works from UI |
| 1.7.5 | Persistence tests: restart backend, history survives; PDF parses | AI + A | `tests/test_db.py`, `test_report.py` green |

**Tests**
- T1: 10 scans → all 10 in history after full process restart
- T2: PDF opens in 2 viewers, contains verdict text, ≥ 1 image, no blank pages
- T3: Two scans with the same filename don't overwrite each other
- T4: Deleting a scan removes DB row **and** its files (no orphans)
- T5: Full regression: `pytest` + e2e smoke all green
- T6: End-to-end timing: upload → PDF download ≤ 60 s for a 30 s video on CPU

**Gate P1.7 — 🎉 V1 COMPLETE**
- [ ] Upload → analysis → verdict → history → PDF, working on both machines
- [ ] Full test suite green (unit + API + e2e)
- [ ] Both members can walk the entire pipeline end-to-end unaided
- [ ] Demo recorded / supervisor demo scheduled
- [ ] `docs/testing/v1-acceptance.md` signed off by both members

---

## 6. V2 — Improved Forensic Analysis

> **Rationale recap:** V1 works but isn't *trustworthy* — someone else's model, no explanations, no evidence trail beyond a list. V2 makes the system **ownable, explainable and auditable**. Every V2 phase builds directly on V1 code; nothing is rewritten.

### What V1 lacked → what V2 adds (explicit improvement chain)

| V1 weakness | V2 phase that fixes it |
|---|---|
| Foreign pretrained model, unknown training data | P2.1: you train it, you measure it |
| Naive full-frame / basic crop | P2.2: FF++-recipe alignment (1.3× margin, standardisation) |
| "Black box says 0.87" | P2.3: Grad-CAM heatmaps |
| No temporal context for the user | P2.4: suspicious-frame timeline |
| No metadata / provenance | P2.5: video metadata extraction |
| Thin PDF | P2.6: advanced forensic report |
| No history UX | P2.7: history + dashboard polish |

---

### Phase P2.1 — Dataset Acquisition & Fine-Tuning (Week 7)

**Why:** the model becomes *yours*. This is the first phase with real research value and the first that needs a GPU — hence it starts only after V1 removed all pipeline risk.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 2.1.1 | Download FF++ **c23** subset (e.g. 700 real + 700 fake videos) | A | Dataset on disk + manifest |
| 2.1.2 | Extract frames + face crops for the full subset (CPU job, run overnight) | A | Cropped-face dataset |
| 2.1.3 | Build train/val/test split — **split by video, never by frame** (leakage guard) | A + AI | Split files + leakage test |
| 2.1.4 | Training notebook: fine-tune Xception head then unfreeze, Colab T4 | A | `notebooks/train_xception.ipynb` |
| 2.1.5 | Log curves: train/val loss + accuracy per epoch; early stopping | A | Curves + best checkpoint |
| 2.1.6 | Evaluation harness: accuracy, precision, recall, F1, ROC-AUC, confusion matrix on held-out test | AI + A | `eval.py` + metrics JSON |
| 2.1.7 | Model card v2: *your* training data, *your* numbers, *your* limits | H | `docs/model-card.md` v2 |

**Tests**
- T1: **Leakage test** — zero frame/video IDs shared between train, val, test
- T2: Class balance verified in each split
- T3: Test ROC-AUC recorded; **target ≥ 0.95 in-domain on FF++ c23** (published Xception c23 baseline ≈ 0.99; if you land ≥0.95 with a subsample, that's acceptable — record the gap and explain it)
- T4: Confusion matrix inspected: no systematic class collapse
- T5: Re-running eval on the saved checkpoint reproduces the logged metrics exactly
- T6: Overfitting check: val loss does not diverge from train loss after epoch N (record N)

**Gate P2.1:** a checkpoint trained by you beats or matches the V1 pretrained baseline on the same held-out set; metrics JSON + curves committed; both members can explain *why splitting by video prevents leakage*.

---

### Phase P2.2 — Improved Face Preprocessing (Week 7–8)

**Why:** FF++ showed preprocessing (tracked face + 1.3× crop) is worth ~17 accuracy points. Now that you have an eval harness, you can *measure* preprocessing changes instead of guessing.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 2.2.1 | Implement FF++ recipe: detect → 1.3× margin → resize 299² → normalise | A | Updated `faces.py` |
| 2.2.2 | A/B experiment: old preprocessing vs new, same model, same test set | A | Comparison table |
| 2.2.3 | Alignment option: landmark-based eye alignment (if time allows — flagged optional) | A | Optional module |
| 2.2.4 | Regression tests for crop geometry | AI | `tests/test_faces.py` extended |

**Tests**
- T1: A/B table exists with identical eval protocol on both arms
- T2: New preprocessing ≥ old preprocessing on test AUC (or the drop is documented and explained)
- T3: Same input always produces identical crop (determinism)
- T4: Frames with no face still handled per P1.2 contract

**Gate P2.2:** preprocessing choice is now *evidence-based*, with a committed A/B table — not folklore.

---

### Phase P2.3 — Grad-CAM Visual Explanations (Week 8)

**Why:** explanations are what make this "forensic analysis" rather than "a number". Grad-CAM on a CNN is well-established and cheap — high credibility, low risk.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 2.3.1 | AI delivers Grad-CAM primer (gradients → heatmap intuition) | AI | `docs/primer-06-gradcam.md` |
| 2.3.2 | Integrate `pytorch-grad-cam` targeting the final conv layer | A | `pipeline/gradcam.py` |
| 2.3.3 | Generate heatmaps for top-N suspicious frames only (cost control) | A | Heatmap images per scan |
| 2.3.4 | Serve heatmaps via API; overlay toggle in UI | A + H | Heatmap endpoint + viewer |
| 2.3.5 | Qualitative review: heatmaps on 20 frames, do they land on the face? | H + A | Review notes + failures |

**Tests**
- T1: Heatmap dimensions match input; values normalised to [0,1]
- T2: Visual check on ≥ 20 frames: heatmaps concentrate on face region, not background (record exceptions)
- T3: Heatmap generation adds < 200 ms/frame on GPU, < 1 s on CPU
- T4: Scans with 0 faces produce no heatmaps + explanatory message, not a crash
- T5: Heatmap file appears in history and PDF inputs

**Gate P2.3:** suspicious frames show heatmaps in the UI; qualitative review documented honestly (including any failures).

---

### Phase P2.4 — Suspicious Frame Timeline (Week 8–9)

**Why:** users need to know *when* in the video the model got suspicious — this is the signature UX feature of a forensic tool and directly reuses V1's frame scores.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 2.4.1 | Timeline component: colour-coded bar over video duration (score → colour) | H | Rendered timeline |
| 2.4.2 | Click a segment → jump to that frame's thumbnail + heatmap | H | Interaction |
| 2.4.3 | Cluster detection: contiguous suspicious runs, not just isolated frames | A | Run-length grouping |
| 2.4.4 | Unit tests for clustering logic (runs, boundaries, single frames) | AI + A | `tests/test_cluster.py` green |

**Tests**
- T1: Clustering verified on synthetic score arrays (hand-checked runs)
- T2: Timeline renders correctly for 1 s and 10 min videos
- T3: Score → colour mapping is monotonic and documented
- T4: Click-through lands on the correct frame in all sampled cases

**Gate P2.4:** timeline is interactive and correct on all test-kit videos.

---

### Phase P2.5 — Video Metadata Extraction (Week 9)

**Why:** forensic reports need provenance: what file was analysed, exactly. ffprobe gives this for free and strengthens the report's credibility.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 2.5.1 | ffprobe wrapper: codec, resolution, fps, duration, bitrate, creation date, frame count | A | `pipeline/metadata.py` |
| 2.5.2 | Store metadata with the scan; expose in API | A | Metadata in results |
| 2.5.3 | Metadata panel in UI | H | Display component |
| 2.5.4 | Tests: malformed/missing fields tolerated | AI | `tests/test_metadata.py` green |

**Tests**
- T1: Metadata matches ffprobe CLI output for 3 reference files
- T2: Missing optional fields (no creation date) → nulls, not exceptions
- T3: Non-mp4 container (`.mov`, `.mkv`) handled or rejected with clear message

**Gate P2.5:** every scan shows accurate file provenance.

---

### Phase P2.6 — Advanced Forensic PDF (Week 9)

**Why:** the PDF is the artefact that leaves your system. V2's report must stand alone as a document: methodology, evidence, and — critically — limitations.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 2.6.1 | Report v2: executive summary, verdict + score, metadata block, methodology, **limitations/disclaimer** | A | `report.py` v2 |
| 2.6.2 | Embed: timeline image, top-5 heatmaps, frame-score chart | A + H | Visual evidence section |
| 2.6.3 | Scan metadata: scan ID, timestamp, model version, thresholds used | A | Auditability block |
| 2.6.4 | Report review: both members read it as a "would a court accept this?" exercise | A + H | Feedback → revisions |

**Tests**
- T1: PDF renders in Adobe + browser viewer, page breaks sane
- T2: All sections present (checklist against spec)
- T3: Images embedded at readable resolution (not pixelated)
- T4: Disclaimer text present and non-empty in every report
- T5: Two different scans → visually distinct reports (no template caching bug)

**Gate P2.6:** a stranger reading the PDF understands what was analysed, how, what the result was, and what the result does **not** prove.

---

### Phase P2.7 — History UX + Dashboard Polish (Week 10, first half)

**Why:** completes the product feel. Also consolidates all V2 features into one coherent UI before V3 turns attention back to research.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 2.7.1 | History page: filter, re-open, delete, verdict badges | H | Full history UX |
| 2.7.2 | Dashboard landing: stats (scans run, fake/authentic split, avg time) | H | Dashboard |
| 2.7.3 | Consistent cyber-forensics theme: dark palette, typography, empty states | H | Polished UI |
| 2.7.4 | Full regression pass: all V1 + V2 tests green | AI + A + H | Regression report |

**Tests**
- T1: 20 scans in history → list paginates/scrolls correctly
- T2: Delete → gone from UI **and** DB **and** disk (verified)
- T3: Cross-browser: Chrome + Firefox happy path
- T4: Full `pytest` + e2e suite green; no regression from V1
- T5: Accessibility basics: buttons have labels, contrast readable

**Gate P2.7 — 🎉 V2 COMPLETE**
- [ ] All V2 features demoable end-to-end on both machines
- [ ] Full test suite green; V1 acceptance re-run and passing
- [ ] Fine-tuned model + metrics committed with model card
- [ ] `docs/testing/v2-acceptance.md` signed off by both members

---

## 7. V3 — Advanced Detection

> **Rationale recap:** V2 is a credible product but its claims are narrow: frame-independent, in-domain, uncalibrated confidence. V3 adds the **research contribution** — temporal modelling and honest generalisation measurement. All three experiments are designed to be *runnable without large GPU budgets*.

### What V2 lacked → what V3 adds

| V2 weakness | V3 phase that fixes it |
|---|---|
| Frames scored independently (order ignored) | P3.1: CNN+LSTM over the frame sequence |
| No frame-to-frame consistency signal | P3.2: inconsistency/variance analysis |
| Only in-domain numbers | P3.3: cross-dataset eval (FF++ → Celeb-DF) |
| Compression untested (real videos are c40-like) | P3.4: compression robustness curve |
| Softmax ≠ true probability | P3.5: temperature-scaling calibration |
| Speed not characterised | P3.6: efficiency benchmark + optimisation |

---

### Phase P3.1 — CNN + LSTM Temporal Model (Week 10–11)

**Why:** the standard, well-evidenced upgrade: CNN extracts per-frame features, LSTM reads the sequence. Establishes whether temporal context adds measurable value — and gives you an honest ablation (frame-average vs LSTM) for the report.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 3.1.1 | AI delivers primer: sequences, hidden state, why order matters | AI | `docs/primer-07-lstm.md` |
| 3.1.2 | Feature-extractor mode: run frozen Xception, cache 512-d features per frame | A | Feature cache pipeline |
| 3.1.3 | BiLSTM head over T-frame sequences → video-level logit | A | `notebooks/train_lstm.ipynb` |
| 3.1.4 | Train on cached features (cheap — no image augmentation needed) | A | Checkpoint + curves |
| 3.1.5 | **Ablation:** frame-mean vs top-k mean vs LSTM on same test set | A + AI | Comparison table |
| 3.1.6 | Wire LSTM as optional "Deep Analysis" mode in the app (V1 path stays default) | A + H | Toggle in UI |

**Tests**
- T1: Feature cache verified — cached features identical to live extraction on 10 frames
- T2: Sequence padding/masking correct for videos shorter than T
- T3: Ablation table: same test videos, same metric, all three methods
- T4: LSTM mode runs end-to-end through the API without breaking V1 path
- T5: V1/V2 regression suite still green after integration

**Gate P3.1:** ablation table exists — even if LSTM *loses*, the result is recorded honestly. **A negative result is a valid FYP result.**

---

### Phase P3.2 — Frame-to-Frame Inconsistency Analysis (Week 11)

**Why:** cheap, explainable signal: manipulations often spike in bursts. Gives the timeline a second, independent evidence channel — and it's a system-level feature competitors rarely show.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 3.2.1 | Score-derivative analysis: jumps between adjacent frames, rolling variance | A | `pipeline/inconsistency.py` |
| 3.2.2 | Combine: final suspicion = blend of absolute score + inconsistency score (documented weights) | A | Fusion rule + rationale |
| 3.2.3 | Visualise inconsistency track on the timeline (second lane) | H | Timeline lane 2 |
| 3.2.4 | Tests: synthetic burst sequences detected; smooth sequences not flagged | AI + A | `tests/test_inconsistency.py` green |

**Tests**
- T1: Injected synthetic burst (frames 40–45 spike) is detected at the right index
- T2: Flat-score video produces near-zero inconsistency (no false alarm)
- T3: Fusion weights documented; changing weights changes output predictably
- T4: Timeline lane aligns with lane 1 (same time axis)

**Gate P3.2:** inconsistency channel visible in UI and covered by tests.

---

### Phase P3.3 — Cross-Dataset Evaluation (Week 11)

**Why:** *the* credibility experiment. In-domain accuracy flatters every detector; the field's own evidence (DFDC 82.56% → 65.18%; CADDM FF++ 99.7% → DFDC 71–74%) shows generalisation is the real story. You report the same honestly.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 3.3.1 | Download/prepare Celeb-DF v2 test subset (590 real / sample of fakes) | A | Test set ready |
| 3.3.2 | Run your FF++-trained model on Celeb-DF → video-level AUC, accuracy, F1 | A | Metrics JSON |
| 3.3.3 | Side-by-side: in-domain vs cross-dataset table | A + H | Results table + plot |
| 3.3.4 | Analysis: which manipulations fail most? Qualitative error review | H + A | `docs/experiments/cross-dataset.md` |

**Tests**
- T1: Eval protocol identical to P2.1 harness (same metrics code)
- T2: No Celeb-DF data used anywhere in training (verified by split records)
- T3: Numbers reproducible from the committed script
- T4: Drop magnitude contextualised against published cross-dataset results (with citations)

**Gate P3.3:** honest cross-dataset numbers exist and are written up — *whatever they are*.

---

### Phase P3.4 — Compression Robustness (Week 11–12)

**Why:** real-world videos arrive compressed. FF++ itself documents 99.26% (raw) → 95.73% (c23) → 81.00% (c40). Reproducing this curve on *your* model is a rigorous, low-cost experiment (re-encode + eval, no training).

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 3.4.1 | Re-encode test set at 3 CRF levels (e.g. CRF 18 / 28 / 40) via FFmpeg | A | Compressed variants |
| 3.4.2 | Evaluate model at each level → robustness curve | A | Curve + table |
| 3.4.3 | Plot: accuracy/AUC vs compression severity, annotated with published FF++ curve | A | `docs/experiments/compression.png` |
| 3.4.4 | Optional app feature: flag heavily-compressed inputs as lower-reliability | A + H | Reliability warning |

**Tests**
- T1: Re-encoding verified (file sizes decrease monotonically)
- T2: Same frames evaluated at each level (paired comparison)
- T3: Curve is monotonic or the anomaly is explained
- T4: Runtime of full experiment recorded (should be < 1 hour CPU)

**Gate P3.4:** compression robustness curve committed with written interpretation.

---

### Phase P3.5 — Confidence Calibration (Week 12)

**Why:** a model saying "0.92" should mean ~92% of such cases are fake. Raw softmax rarely does. Temperature scaling is a small, rigorous addition that shows real ML maturity.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 3.5.1 | Fit temperature T on validation set (single scalar, `torch.optim`) | A | Fitted T |
| 3.5.2 | Report ECE before/after + reliability diagrams | A | Diagrams + ECE table |
| 3.5.3 | Apply calibrated probabilities in the pipeline (documented as V3 behaviour) | A | Calibration applied |
| 3.5.4 | Tests: ECE after ≤ ECE before; T reasonable (0.5–5.0) | AI | `tests/test_calibration.py` green |

**Tests**
- T1: ECE computed correctly on a synthetic known case
- T2: Post-calibration ECE ≤ pre-calibration ECE on validation
- T3: Temperature fitted on validation only — **never test** (leakage guard)
- T4: Calibration does not change AUC (rank-preserving) — verified

**Gate P3.5:** calibrated vs uncalibrated numbers reported; reliability diagrams in the report.

---

### Phase P3.6 — Efficiency & Final Hardening (Week 12)

**Why:** FYPs are demoed under time pressure. Benchmark and optimise so the live demo never hangs.

| # | Task | Owner | Deliverable |
|---|---|---|---|
| 3.6.1 | Benchmark: frames/sec, end-to-end latency, CPU vs GPU, model sizes | A | Benchmark table |
| 3.6.2 | Optimisations: batching, frame sampling cap, warm model, optional half-precision | A | Measured before/after |
| 3.6.3 | Load test: 5 concurrent uploads don't crash the server | AI + A | Load test result |
| 3.6.4 | Final regression: **all** tests V1+V2+V3 green | AI + A + H | Full suite report |
| 3.6.5 | Freeze code; tag `v3.0` release; final demo rehearsal | A + H | Tagged release |

**Tests**
- T1: Full suite green (`pytest` + e2e)
- T2: 30 s video analysed in ≤ 60 s on CPU, ≤ 20 s on GPU (record actuals)
- T3: 5 concurrent uploads → all complete or fail gracefully, no 500s
- T4: Cold-start (fresh process) to first result measured
- T5: Both machines run the tagged release from a clean clone

**Gate P3.6 — 🎉 V3 COMPLETE**
- [ ] Three experiments written up: cross-dataset, compression, calibration (+ LSTM ablation)
- [ ] Full regression green; tagged release on GitHub
- [ ] `docs/testing/v3-acceptance.md` signed off
- [ ] Final demo rehearsed end-to-end

---

## 8. 12-Week Calendar

| Week | Phases | Areeb focus | Hamna focus | Milestone / Gate |
|---|---|---|---|---|
| **1** | P1.0, start P1.1 | Env setup, dataset requests, frame extraction | README, test-kit videos, DFDC lit note | 🚦 Env works on both machines |
| **2** | P1.1, P1.2 | Frame extraction done → face detection (YuNet) | Detection-rate testing, lit notes | 🚦 Frames + face crops working |
| **3** | P1.3, P1.4 | Model inference → aggregation/verdict | Model card, threshold research | 🚦 `analyze_video()` single-call pipeline |
| **4** | P1.5 | FastAPI: upload, status, results, background task | API contract review, UI mockups (Figma/paper) | 🚦 Full analysis via curl/Swagger |
| **5** | P1.6 | Support API issues, results endpoint polish | React app: upload → progress → result | 🚦 **Browser demo works** |
| **6** | P1.7 | SQLite + PDF + download | History page + PDF UI | 🎯 **V1 COMPLETE** (gate P1.7) |
| **7** | P2.1, P2.2 | FF++ download, frame extraction, **fine-tuning on Colab** | Model card v2, preprocessing A/B support | 🚦 Your own checkpoint + metrics |
| **8** | P2.3, P2.4 | Grad-CAM module → timeline backend | Heatmap viewer → timeline UI | 🚦 Heatmaps + timeline in UI |
| **9** | P2.5, P2.6 | Metadata → advanced PDF | Metadata panel, PDF review | 🚦 Forensic PDF v2 |
| **10** | P2.7, start P3.1 | Dashboard stats; LSTM feature cache begins | History UX, theme polish, regression | 🎯 **V2 COMPLETE** (gate P2.7) |
| **11** | P3.1–P3.4 | LSTM training + ablation; cross-dataset; compression | Experiment visualisation, UI toggle | 🚦 Experiments running, results in |
| **12** | P3.5, P3.6 | Calibration → efficiency → freeze | Report writing, demo rehearsal | 🎯 **V3 COMPLETE** (gate P3.6) |

**Buffer policy:** each week has ~1 day of slack. If a week slips, the order of sacrifice is: (1) optional features inside the current phase, (2) P3.1 LSTM (keep the *experiments* — they need no training), (3) UI polish. **Never sacrifice a phase gate.**

**Decision checkpoint — end of Week 6:** if V1 isn't complete by then, V3's LSTM is cut immediately and Weeks 11–12 go entirely to experiments + report.

---

## 9. Task Division — Areeb & Hamna

| | **Areeb — AI & Pipeline** | **Hamna — Platform & Product** |
|---|---|---|
| **Owns** | `backend/pipeline/`, `notebooks/`, training, experiments, evaluation | `frontend/`, UI/UX, visual design, docs/presentation |
| **W1–3** | Python/OpenCV/PyTorch learning; extract → faces → inference scripts | Git workflow; project scaffold; React+Vite+Tailwind setup; test-kit videos |
| **W4–6** | FastAPI, background tasks, aggregation, SQLite, ReportLab | API consumption, upload/progress/result/history UI, PDF download, e2e tests |
| **W7–9** | Dataset prep, Colab fine-tuning, Grad-CAM, metadata, report v2 | Heatmap viewer, timeline, metadata panel, report design review |
| **W10–12** | LSTM, all three experiments, calibration, benchmarks | History/dashboard polish, experiment plots, report writing, demo |
| **Weekly** | 1 lit note (W1,3,7,10) | 1 lit note (W1,2,8,11) |
| **Always** | PR review of Hamna's PRs | PR review of Areeb's PRs |

**Both must be able to (cross-walkthrough checklist):**
- [ ] Explain the full pipeline from upload to PDF without notes
- [ ] Explain why face cropping matters (cite the 99.26 vs 82.01 FF++ result)
- [ ] Explain frame-level vs video-level metrics
- [ ] Explain what the model does **not** prove (the disclaimer)
- [ ] Run the system from a clean clone on their own machine

---

## 10. Testing Strategy

### Test pyramid (applies at every gate)

```
        ┌──────────────────┐
        │  E2E / manual    │  Playwright + scripted manual checks
        ├──────────────────┤
        │  Integration     │  pytest: API, DB, pipeline wiring
        ├──────────────────┤
        │  Unit            │  pytest: pure functions (math, geometry, clustering)
        └──────────────────┘
```

### Testing types per phase

| Type | Tool | When |
|---|---|---|
| **Unit tests** | `pytest` | Every phase — written *with* the code, not after |
| **API tests** | `pytest` + `httpx`/`TestClient` | P1.5 onward |
| **E2E smoke** | Playwright (or scripted curl flow) | P1.6 onward, run at every gate |
| **Regression** | Full `pytest` suite | Every gate from P1.7 on |
| **Model tests** | Custom: determinism, range, leakage, reproducibility | P1.3, P2.1, P3.x |
| **Manual test scripts** | `docs/testing/phase-<id>.md` checklists | Every phase — recorded, not assumed |
| **Performance** | Benchmark scripts (frames/sec, latency) | P3.6 (+ spot checks earlier) |
| **Load** | 5 concurrent uploads | P3.6 |

### Model-evaluation rigor (non-negotiable)

1. **Split by video, never by frame** — frame-level splits leak near-identical frames across sets.
2. **Test set touched once** — tune on validation only; report test once.
3. **Always report AUC + confusion matrix**, not accuracy alone.
4. **In-domain and cross-dataset numbers reported separately**, never blended.
5. **Every reported number must be reproducible** from a committed script.
6. **No claim stronger than the evidence** — the report contains a standing disclaimer:
   > *This system estimates the probability that visual manipulation artefacts are present. It cannot guarantee that a video is authentic or fabricated, and it must not be used as sole evidence of authenticity or wrongdoing.*

### Acceptance documents

Each version ends with a signed acceptance file:

- `docs/testing/v1-acceptance.md`
- `docs/testing/v2-acceptance.md`
- `docs/testing/v3-acceptance.md`

Each contains: gate checklist, test-run outputs, known issues, both members' sign-off.

---

## 11. Risks & Backup Plans

| # | Risk | L | Impact | Mitigation / backup |
|---|---|---|---|---|
| 1 | Learning curve too steep (DL + full-stack simultaneously) | H | Critical | Strict phase gates; AI teaches one concept per task; never start UI before CLI pipeline works |
| 2 | Colab GPU quota / queues | H | High | Small runs (subsample, ≤20 epochs, early stopping); pre-extract frames locally; Kaggle (30 h/wk) as backup |
| 3 | FF++ / Celeb-DF access delayed | M | High | **Apply Week 1**; backup: Kaggle-hosted FF++ frame extracts (document as derived dataset) |
| 4 | Face detection fails (profile, occlusion, no face) | M | Medium | "N frames with no face" shown honestly; full-frame fallback with warning flag; 1.3× margin per FF++ |
| 5 | Overclaiming accuracy → viva damage | M | Critical | In-domain vs cross-dataset always separate; cite DFDC 82.56→65.18 generalisation gap in threats-to-validity |
| 6 | Compression kills real-world accuracy | H | Medium | **By design** — P3.4 turns it into a measured finding |
| 7 | React too slow to learn | M | Medium | Backup: server-rendered HTML + vanilla JS, or Streamlit for demo (documented simplification). The AI pipeline is the FYP |
| 8 | Two people, merge conflicts | M | Medium | Folder ownership, short branches, daily 10-min sync |
| 9 | LSTM fails to beat frame-mean | M | Low | **Valid negative result** — report the ablation honestly; it's still a contribution |
| 10 | Model fails on in-the-wild videos | H | Medium | Build a 20-video labelled test set (10 real self-recorded, 10 fake); report misses honestly |
| 11 | One partner falls behind | M | High | Weekly cross-walkthroughs keep both current; roles re-balanced at Week 6 checkpoint |
| 12 | Scope creep (features appearing mid-phase) | H | High | New ideas go to `docs/backlog.md`; only the phase board is worked on |

**Kill criteria (Week 6 checkpoint):** if V1 is not complete by end of Week 6 → cut P3.1 LSTM entirely; Weeks 11–12 become experiments + report only. V1 and V2 are never cut.

---

## 12. Learning Path (ordered)

**Phase A — Foundations (W1–2)**
1. Python: venvs, file I/O, functions, errors, packages
2. Git/GitHub: commit, branch, PR, `.gitignore`
3. AI vs ML vs DL vs CV; supervised learning intuition
4. Images as arrays: pixels, shape, channels (NumPy)

**Phase B — Core ML/CV (W2–4)**
5. Neural networks: weights, loss, training loop intuition
6. CNNs: filters, feature maps, pooling, classification head
7. Transfer learning: ImageNet pretraining → fine-tuning
8. Xception: depthwise-separable convolutions
9. Face detection vs recognition; bounding boxes; crop margins
10. Video basics: frames, FPS, codecs, sampling

**Phase C — System Building (W4–6)**
11. HTTP/REST: GET/POST, status codes, JSON, multipart
12. FastAPI: routes, Pydantic, background tasks
13. SQLite: tables, inserts, simple joins
14. React: components, props, state, fetch, conditional render
15. Tailwind: utility classes, dark theme, layout
16. ReportLab: paragraphs, tables, images → PDF

**Phase D — Evaluation & Rigour (W7–8)**
17. Train/val/test splits; overfitting vs underfitting
18. Loss (cross-entropy), optimiser (Adam), LR, epochs, batching
19. Metrics: accuracy, precision, recall, F1, **ROC-AUC**, confusion matrix
20. Grad-CAM: gradients → heatmaps
21. Aggregation: frame score → video score (mean/median/top-k/threshold)

**Phase E — Advanced (W10–11)**
22. RNN/LSTM: sequences, hidden state, why order matters
23. Cross-dataset evaluation; domain shift
24. Compression: CRF, c23/c40; compression fingerprints
25. Calibration: softmax ≠ probability; temperature scaling, ECE

---

## 13. Change Log

| Date | Change | By |
|---|---|---|
| 2026-12-02 | Initial plan created: V1/V2/V3 with 19 phases, 12-week calendar, test gates | AI assistant |
| 2026-12-02 | *Deviation, recorded late:* work went **P1.4 → P2.1** (19:41 → 20:23 the same evening). **P1.5, P1.6 and P1.7 were never started.** No decision to skip them was made or logged at the time — it was drift: every P2.1 batch was self-contained and could be turned green by one person running `pytest`, whereas the P1.5–P1.7 gates are human-facing (curl/Swagger, a browser demo, two members) and no automated test could fail on them. `evidence/TIMELINE.md` recorded them as "not started" on day one and was never revisited. | AI assistant |
| 2026-12-04 | **Correction, by user decision:** complete **P1 fully (P1.5 → P1.6 → P1.7)** with a proper GUI, and **pause P2 at a safe checkpoint** — B6 training finishes, its checkpoint is downloaded and evaluated, then P2 stops before P2.2. Rationale: P2.2–P2.7 all build *on the UI and PDF* (Grad-CAM in UI, timeline in UI, forensic PDF v2), so doing them first means building them twice. | User + AI assistant |
| | *Future changes logged here* | |

---

**Next action:** Phase P1.0 — environment setup + dataset applications. Both members confirm their toolchain, then AI delivers `docs/primer-01.md` and Task 1.1 (frame extraction).
