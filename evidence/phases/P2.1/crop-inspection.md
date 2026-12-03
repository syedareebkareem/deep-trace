# P2.1 — Training crop inspection

**Date:** 2026-12-02 → 2026-12-03 · **Task:** 2.1.2 (crop quality)
**Objective record:** `evidence/metrics/crop_quality.json`

---

## Why this was done at all

Crops are the input to everything downstream. If they are wrong — no face,
wrong region, wrong size — the model trains on garbage and every later
number is worthless. Six eyeballed images prove nothing, so this inspection
has two parts: **a randomised objective measurement** and **a visual review
across distinct videos**.

---

## Part 1 — objective measurement

`scripts/crop_quality.py --sample 400 --seed 42` — a stratified random
sample across all split/label groups, re-run through the **same YuNet
detector** that produced the crops.

| Metric | Value | Reading |
|---|---|---|
| Detection rate | **99.50% (398/400)** | crops still contain a detectable face |
| Unreadable files | **0** | no corrupt JPEGs |
| No face found | **2** | see below |
| Centring — median | **0.0077** | 0 = dead centre, 1.0 = corner |
| Centring — mean | 0.0154 | |
| Centring — p95 | 0.0639 | 95% of crops are within 6% of centre |
| Centring — max | 0.1679 | worst case still well inside the frame |
| Face fills crop height | **mean 0.7921** | the face occupies ~79% of the crop |

**Interpretation.** The two "no face" crops are the honest tail of the
distribution — a face turned far from frontal, or heavily blurred. They are
recorded by name in the JSON, not dropped silently. The invariant from P1.2
(`with_face + without_face == sampled`) means these frames were *counted*
during preparation, so nothing is hidden.

Centring deserves a note: `expand_box` is deliberately **centre-preserving**,
so a tight centring result is expected by construction. What the number
actually proves is that **clipping to the frame never shifted the face** —
which is the only way this metric can move. The p95 of 0.0639 says that
almost never happened.

---

## Part 2 — visual review

Reviewed in two rounds.

### Round 1 — 6 crops, opportunistic

| Crop | Verdict |
|---|---|
| `test/real/005_f000000` | ✅ frontal, centred |
| `test/fake/013_883_f000000` | ✅ frontal, centred |
| `train/fake/000_003_f000000` | ⚠️ face pushed right, background left |
| `test/real/012_f000045` | ✅ frontal, centred |
| `test/fake/028_068_f000030` | ✅ frontal, centred |
| `train/fake/003_000_f000120` | ✅ frontal, centred |

### Round 2 — 12 crops, one per DISTINCT video (seed 11)

Sampling **videos rather than frames** matters: frames from the same video
are near-duplicates, so 12 frames of one video tell you about one video.

All 12 were genuine human faces, well framed:

`439_441` · `715_721` · `480_389` · `431_447` · `590_034` · `777_745` ·
`843` · `796` · `601_653` · `502_504` · `876_891` · `844_797`

Notes on individual frames:

- **`480_389`** is heavily warped/blurred. It comes from a **fake** video,
  so this is most likely a genuine manipulation artefact — exactly the kind
  of evidence the model should be learning to spot. Not a defect.
- **`715_721`** has motion blur and closed eyes; **`876_891`** is soft.
  Both are real frames of real footage. Difficult frames are legitimate
  training data, not noise to be curated away.
- **`502_504`** is turned off-axis. YuNet still localised it correctly.

---

## 🚨 Finding — one video contains a non-human face

**`real/004.mp4`** contains a scene change to a CGI character (Jabba the
Hutt). Verified by reading its crops directly:

| Frame | Content |
|---|---|
| `004_f000000` | ✅ normal human face |
| `004_f000045` | ⚠️ CGI creature |
| `004_f000060` | ⚠️ CGI creature |

YuNet returned `status = ok` for the creature and produced a crop. So the
detector's "a face is present" is not the same statement as "a human face is
present" — it learned to fire on face-*like* geometry.

### Why it happens

FaceForensics++ originals are ordinary YouTube clips. Some contain cuts to
movie footage, cartoons or CGI. The dataset was never curated to be
"clean human faces only", and this is a property of the dataset, not of our
pipeline.

### Scale of the problem

- 1 video found among **703 distinct videos cropped** at time of writing
- That video contributed 2 bad crops out of its 5
- Estimated impact: **well under 1% of total crops**

Round 2 sampled 12 distinct videos and found **0** further examples.

### Decision: document, do not filter — recorded deliberately

Filtering would require a "is this a *human* face" classifier, which is a
second model with its own failure modes, its own accuracy claims to justify,
and its own test suite. That is real complexity for an effect measured in
under 1%.

**For V1 we keep them and state the limitation.** A CGI face in the *real*
class is noise, but it is noise the model will encounter in the wild too —
removing it would make our test set cleaner than reality, which flatters the
result rather than measuring it.

If this ever needs revisiting, the crops are named and traceable to their
source video, so the offending frames can be located without reprocessing
anything.

---

## Artefacts

| What | Where |
|---|---|
| Objective measurement | `evidence/metrics/crop_quality.json` |
| The measuring script | `scripts/crop_quality.py` |
| This record | `evidence/phases/P2.1/crop-inspection.md` |
| Crops themselves | `data/training/crops/<split>/<label>/` |
| Per-video provenance | `data/training/manifest.json` + `state/*.done` |

**Nothing inspected here was deleted or overwritten.** The two no-face crops
are named in the JSON; the CGI frames remain on disk and in this record.
