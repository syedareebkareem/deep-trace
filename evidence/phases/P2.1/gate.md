# Gate P2.1 (partial) — Dataset Acquisition & Leakage-Safe Split

**Phase:** P2.1 · **Tasks covered:** 2.1.1 ✅, 2.1.3 ✅ · **Date:** 2026-12-02
**Tests:** 177 passing (20 + 22 + 40 + 54 + 41) — see `tests.txt`
**Tasks still open:** 2.1.2 (crop extraction), 2.1.4–2.1.7 (training, eval, model card)

## What the plan required (task 2.1.3)

> Build train/val/test split — **split by video, never by frame**
> (leakage guard). Deliverable: split files + leakage test.

## Status: ✅ for 2.1.1 + 2.1.3 · 🔄 overall phase in progress

### 2.1.1 — Dataset on disk ✅

| Check | Result |
|---|---|
| Source zip size | **17,883,848,075 bytes** — byte-exact match to expected |
| Archive integrity | 7009 entries, **all CRCs OK** |
| Extracted | 7000 videos in 134 s |
| Composition | 1000 real + 6000 fake across **6 methods** |
| Methods | DeepFakeDetection, Deepfakes, Face2Face, FaceShifter, FaceSwap, NeuralTextures — 1000 each |

A second copy already exists on Kaggle as `xdxd003/ff-c23` (17,891,522,096 B,
141k downloads), so training can attach it directly — **no 16 GB upload
needed**.

### 2.1.3 — Split + leakage test ✅

| Plan test | Result |
|---|---|
| **T1** — zero video IDs shared between train/val/test | ✅ `problems() == []` |
| **T2** — class balance verified in each split | ✅ 66.7% fake in **every** split |

Real result (`data/splits/ffpp_c23_split.json`, seed 42):

| Split | real | fake | total | fake % |
|---|---|---|---|---|
| train | 700 | 1400 | 2100 | 66.7% |
| val | 150 | 300 | 450 | 66.7% |
| test | 150 | 300 | 450 | 66.7% |
| **total** | **1000** | **2000** | **3000** | 66.7% |

**No leakage detected.**

## The finding worth keeping

Running the *first* version of this module on the real dataset raised:

```
SplitError: duplicate video id '000_003' (from .../fake/Face2Face/000_003.mp4)
            — already seen with label 'fake'
```

The "duplicate" was real: **the same stem appears once per manipulation
method.** Measured: 6000 fake files collapse to **2000 stems** (1000 appear
in 5 methods, 1000 in 1).

Those files share source footage — same background, pose and illumination.
Assigning them independently would have put **identical content in train and
test under different filenames**, which no filename comparison would catch.

**Fix:** the assignment unit is the **stem**, and every file sharing it moves
together. `unit_files` records the grouping so training can still read files.

## Why splitting by video and not by frame — the gate answer

Neighbouring frames are nearly identical: same face, same lighting, same
compression artefacts. Split at frame level and frame 12 of video 016 can
land in train while frame 13 lands in test — the model then "recognises" a
video it has effectively already seen. Accuracy soars and measures nothing.
This is the most common way deepfake results are inflated.

## Known limitation — identity overlap (documented, not hidden)

`real/000.mp4` and `fake/*/000_003.mp4` both involve person 000, but they
are different units, so they **can** land in different splits.

We cannot group them: with 1000 identities and ~6000 pairings the graph
collapses into a **single connected component**, leaving nothing to split.
That is a property of the paired dataset, not an oversight.

**Consequence:** our numbers are **in-domain on FF++**, matching the standard
protocol used by the FF++ paper. They do **not** measure performance on
unseen identities. This will be stated in `docs/model-card.md`.

## Artefacts

- `backend/training/split.py` — grouping, ratios, determinism, validation
- `tests/test_split.py` — 41 tests (leakage, balance, determinism, grouping)
- `scripts/build_split.py` — builds the manifest from the dataset root
- `data/splits/ffpp_c23_split.json` — the manifest itself

## Open

- [ ] **2.1.2** — extract frames + face crops for the training subset
- [ ] **2.1.4–2.1.6** — training notebook (Kaggle), curves, eval harness
- [ ] **2.1.7** — model card v2 with *our* numbers
- [ ] **Blocked on:** `kaggle.json` from the user
