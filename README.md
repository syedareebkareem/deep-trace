# DeepTrace

**Visual-only deepfake video detection with forensic PDF reports.**

DeepTrace takes a video, samples its frames, detects and crops faces, runs a deep
learning classifier over them, and produces a written forensic report explaining the
verdict. It analyses **pixels only** — no audio, no voice, no AV-sync.

> ⚠️ **Honesty policy:** DeepTrace provides *evidence*, not proof. A score is the
> model's opinion based on what it learned from its training data — it does not
> guarantee a video is real or fake. Every report we generate says so.

---

## Project status

| Version | Scope | Status |
|---|---|---|
| **V1** | Working detector + API + frontend + PDF report (pretrained model) | 🚧 in progress |
| **V2** | Fine-tuned model, Grad-CAM explanations, timeline, metadata forensics | ⬜ planned |
| **V3** | Temporal model, cross-dataset eval, calibration, hardening | ⬜ planned |

See [`plan.md`](plan.md) for the full 19-phase plan, gates, and 12-week schedule.

---

## Requirements

- **Python 3.10+** (developed on 3.14)
- **FFmpeg** — frame extraction and video probing
- **Git**
- ~2 GB disk for the environment; ~17 GB if you download the full FF++ c23 dataset

Optional, for V2/V3 training: a GPU (Google Colab or Kaggle).

---

## Setup

```powershell
# 1. Clone
git clone https://github.com/syedareebkareem/deep-trace.git
cd deep-trace

# 2. Create an isolated environment ("venv")
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Verify FFmpeg is on PATH
ffmpeg -version
```

macOS/Linux equivalent: `source .venv/bin/activate` and `ffmpeg -version`.

---

## How to run

### Check a video's metadata (no frames written)

```powershell
.venv\Scripts\python.exe extract_frames.py data\testkit\original_000.mp4 --info
```

### Extract sampled frames

```powershell
# Default: keep every 15th frame, write to frames/<video_stem>/
.venv\Scripts\python.exe extract_frames.py data\testkit\original_000.mp4

# Custom sampling rate and output folder
.venv\Scripts\python.exe extract_frames.py data\testkit\Deepfakes_000_003.mp4 --every 30 --out frames\fake
```

### Run the tests

```powershell
.venv\Scripts\python.exe -m pytest tests\ -v
```

### Download model weights (needed for P1.2 face detection)

Weights are **not** committed — fetch them with:

```powershell
# YuNet face detector (~227 KB)
curl -L -o models\face_detection_yunet_2023mar.onnx `
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
```

`FaceCropper()` raises a clear `FileNotFoundError` with this same command if the
file is missing.

### Generate the detection-rate table

```powershell
.venv\Scripts\python.exe scripts\detection_rate.py    # → docs/testing/detection-rate.md
```

---

## Project layout

```
deep-trace/
├── plan.md                  ← master plan: 19 phases, gates, schedule, owners
├── extract_frames.py        ← P1.1 frame sampler (video → JPG frames)
├── requirements.txt         ← runtime deps (phased: commented until needed)
├── tests/
│   ├── test_extract.py      ← P1.1 unit tests (sampling, errors, determinism)
│   └── test_faces.py        ← P1.2 unit tests (margin math, aspect, counters)
├── backend/
│   └── pipeline/
│       └── faces.py         ← P1.2 YuNet detection, 1.3× margin crop, 299×299
├── scripts/
│   └── detection_rate.py    ← P1.2 generates the detection-rate table
├── docs/
│   ├── primer-01.md         ← P1.0 learning primer: what AI/ML/DL/CV are
│   ├── primer-02-faces.md   ← P1.2 face detection primer (gate Q&A)
│   ├── lit/                 ← literature notes (P1.0 reading tasks)
│   └── testing/             ← detection-rate.md and other test records
├── data/
│   ├── testkit/             ← 6 small real/fake videos (gitignored, manifest kept)
│   └── datasets/            ← full datasets (gitignored)
├── models/                  ← .onnx/.pt weights (gitignored, downloaded)
├── frontend/                ← React + Tailwind UI (P1.6+)
└── reports/                 ← generated forensic PDFs (P1.7+)
```

---

## The pipeline (how a video becomes a verdict)

```
video ──▶ 1. sample frames ──▶ 2. detect + crop faces ──▶ 3. per-frame model score
                                                                        │
report ◀── 5. write forensic PDF ◀── 4. aggregate to one verdict ◀───────┘
```

Each step is a separate phase in `plan.md` (P1.1 → P1.7), with a test gate between
them. Nothing starts until the previous gate is green.

---

## Dataset

Primary training/eval data is **FaceForensics++ c23** (7,000 videos: 1,000 real +
6,000 fake across 6 manipulation methods), with **Celeb-DF v2** reserved for
cross-dataset generalisation testing in V3.

Datasets are **not** committed to this repository — see `data/testkit/manifest.json`
for the source of the small development fixture, and `plan.md` §P2.1 for
acquisition details.

---

## Team

Areeb & Hamna — Final Year Project, 2026.
Task ownership for each phase is recorded in [`plan.md`](plan.md).
