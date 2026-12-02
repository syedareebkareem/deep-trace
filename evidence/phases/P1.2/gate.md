# Gate P1.2 — Face Detection & Cropping

**Phase:** P1.2 · **Commit:** `fc6ae55` · **Date:** 2026-12-02 19:10
**Tests:** 42 passing (`test_extract.py` 20 + `test_faces.py` 22) — see `tests.txt`

## What the plan required

> Detect the face in each frame, expand by a margin, crop to 299×299, and
> record the detection rate honestly.

## Status: ✅ PASS

Measured on our own test-kit run (these are **our measurements**, not a
citation):

| Metric | Value |
|---|---|
| Frontal face detection | **100% (54/54)** |
| Overall detection | **108/108 = 100%** |
| Mean processing time | **60.8 ms/frame** (slowest 82.3) |
| Crops written | 108 |

On `original_000` in the evidence chain: **27/27 frames yielded a crop**,
mean detector confidence **0.9388**, frames with no face **0**.

| Requirement | Evidence |
|---|---|
| YuNet detection + 1.3× margin | `backend/pipeline/faces.py` |
| Detection rate recorded | `scripts/detection_rate.py` → `docs/testing/detection-rate.md` |
| No-face frames COUNTED, not dropped | invariant `with_face + without_face == total`, pinned by a test |
| Unit tests green | 42/42 in `tests.txt` |

## Artefacts

- `backend/pipeline/faces.py` — `FaceCropper`, `expand_box`, `DetectionStats`
- `tests/test_faces.py` — 22 tests
- `docs/primer-02-faces.md`, `docs/testing/detection-rate.md`
- Chain stage: `evidence/chains/<video>/<version>/02-face-crops/`

## Teaching note

**Detection ≠ recognition.** Detection answers *"is there a face here?"*
Recognition answers *"whose face is it?"*. We only ever detect — we do not
identify anyone, which is also the privacy-relevant choice for this project.

**Why 1.3× margin?** The FF++ paper crops the face with a margin so that
artefacts *around* the face (jawline, hair boundary, neck) stay in frame —
those are often where manipulation artefacts appear. Too tight a crop
throws the evidence away.
