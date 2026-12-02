# DeepTrace — Evidence Archive

> **Nothing in this folder is ever deleted or overwritten.**
> This is the project's proof of work. Every run gets its own folder so that
> earlier states stay visible next to later ones.

---

## What this folder is for

When you show your supervisor the project, you should be able to say:

> *"This was the original video. These are the frames we sampled from it.
> This is where we cropped the face. This is the score the model gave it.
> And this is the run — the date, the code version — that did all of that."*

Every one of those statements has a file behind it in here.

---

## The two things in this folder

### 1. `chains/` — one video's complete journey

This is the showpiece. Open any video's folder and follow the numbers:

```
evidence/chains/original_000/
├── LATEST.txt                  ← which version folder is current
└── v1-20261202T150914Z-untrained/
    ├── provenance.json         ← EVERY stage, timestamped (start here)
    ├── 00-original-video/      ← the source file, byte-for-byte copy
    ├── 01-sampled-frames/      ← P1.1  frames pulled from the video
    ├── 02-face-crops/          ← P1.2  the face, detected and cropped
    ├── 03-model-scores.json    ← P1.3  P(fake) for every single crop
    └── 04-video-verdict.json   ← P1.4  one verdict for the whole video
```

**Open `provenance.json` first.** It lists every stage in order, with:
the UTC timestamp, the git commit that was checked out, the exact
parameters used, and a sha256 checksum for every input and output file.

So "when did we crop it, and from what" is answerable with a file path.

#### The version folders — how previous and future states sit side by side

Each run writes a **new** `v1-…`, `v2-…`, `v3-…` folder. Nothing is
replaced. After training the model (P2.1) you re-run the chain and get
`v2-…-trained/` sitting right next to `v1-…-untrained/`, so the improvement
is directly comparable rather than described.

`LATEST.txt` always names the current one.

### 2. `phases/` — what each phase promised and delivered

One folder per phase (`P1.0`, `P1.1`, …) containing:

- `gate.md` — what the plan's gate required, whether it passed, and where
  the evidence is
- `tests.txt` — the actual pytest output from that phase
- `artifacts.json` — files produced, with checksums

---

## ⚠️ Rules for this folder

| Rule | Why |
|---|---|
| **Never delete anything here.** | It is the record of how the project was built. |
| **Never overwrite a `provenance.json`.** | `scripts/archive.py` refuses to — a record that can be silently replaced is not evidence. |
| **To record a new run, make a new version folder.** | That is how previous and future states map onto each other. |
| **Bulk binaries stay on the laptop, not GitHub.** | `.gitignore` keeps the *records* (`.json`, `.md`) in the repo and leaves the `.jpg`/`.mp4` proof on disk. Nothing is deleted — it is simply not pushed. |

---

## Where everything else lives

| What | Where | Committed? |
|---|---|---|
| Test-kit videos (6) | `data/testkit/*.mp4` | no (11 MB, gitignored) |
| Test-kit manifest | `data/testkit/manifest.json` | **yes** |
| FF++ c23 dataset (7000 videos) | `data/datasets/FaceForensics++_C23/` | no (33 GB) |
| FF++ source zip (verified 17,883,848,075 B) | `data/datasets/FaceForensics++_C23.zip` | no |
| Train/val/test split | `data/splits/ffpp_c23_split.json` | see `.gitignore` |
| P1.1 sampled frames | `frames/` and chain `01-sampled-frames/` | no (bulk) |
| P1.2 crops (earlier run) | `data/face_crops/` | no |
| Earlier smoke test | `data/testkit/frames_smoke/` | no |
| Model weights | `models/` | no (plan §repo layout) |
| This archive's records | `evidence/**/provenance.json`, `*.md` | **yes** |

The earlier `data/face_crops/` and `data/testkit/frames_smoke/` folders are
**kept as-is** — they are earlier states of the pipeline and are referenced
from `TIMELINE.md`.

---

## Rebuilding or extending the archive

```powershell
# record checksums for any file (proof of integrity)
.venv\Scripts\python.exe scripts\archive.py checksum <path>

# read a provenance record in a human-readable form
.venv\Scripts\python.exe scripts\archive.py show evidence\chains\original_000\v1-*\02-face-crops\provenance.json

# run the whole pipeline over the test kit and archive every stage
.venv\Scripts\python.exe scripts\build_evidence_chain.py
```

`build_evidence_chain.py` picks up a trained checkpoint from `models/`
automatically once P2.1 produces one, and labels the run `-trained`
instead of `-untrained`.

See `TIMELINE.md` for the phase-by-phase history.
