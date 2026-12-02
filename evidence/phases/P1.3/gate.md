# Gate P1.3 — Model Inference

**Phase:** P1.3 · **Commit:** `c3f1708` · **Date:** 2026-12-02 19:33
**Tests:** 82 passing (20 + 22 + 40) — see `tests.txt`

## What the plan required

> A script takes a video path and prints per-frame probabilities; the model
> card exists with sources; both members can explain *what a probability of
> 0.83 actually means* (and what it does not).

## Status: ✅ PASS (with one recorded deviation)

| Requirement | Evidence |
|---|---|
| Per-frame probabilities from a video path | chain stage `03-model-scores.json` |
| Sources documented | `docs/primer-03-inference.md` + provenance gate |
| Unit tests green | 82/82 in `tests.txt` |

### ⚠️ Recorded deviation — and why it happened

The plan assumed a **pretrained Xception-on-FaceForensics++ checkpoint**
existed publicly. A search found **none that were both documented and
ungated**:

| Candidate | Problem |
|---|---|
| `faryalnimra/FaceForensics` | gated, bare `.pth`, no model card |
| `HrutikAdsare/...` | gated, ViT not Xception |
| `RamadhanZome/deepfake-xception` | good card, but trained on **StyleGAN stills**, not FF++ — its own card warns generalisation to FaceSwap "is not guaranteed" |
| `Yashexe/...` | README empty, no provenance |
| `NeuroShield/...` | repository is empty |
| `KhadijaAsehnoune12/...` | bare `.pkl`, no card |

Using any of them would have violated the project's no-invented-numbers
rule. **Decision (user, 2026-12-02): train our own on Kaggle.**
This pulls P2.1 forward; `kaggle.json` is still outstanding.

### The honesty gate

`FramePredictor.from_checkpoint()` **raises `UntrainedModelError`** when a
checkpoint carries no `Provenance` metadata. Random weights produce
confident-looking numbers that mean nothing; reporting them as detections
would be inventing a result. The `allow_untrained=True` escape hatch exists
for plumbing tests only, and even then `predictor.warning` stays non-empty.

## Artefacts

- `backend/pipeline/infer.py` — preprocessing contract, `FramePredictor`, `Provenance`
- `tests/test_infer.py` — 40 tests
- `docs/primer-03-inference.md`
- Chain stage: `evidence/chains/<video>/<version>/03-model-scores.json`

## Teaching note

**What does 0.83 mean?** It is the model's estimate — *given what it learned
from its training data* — that this face has been manipulated. It is
**not** a 83% chance the video is fake in some absolute sense, and it does
not account for manipulations unlike anything it was trained on.

**What does it NOT mean?** It is not proof, not a guarantee, and not a
statement about the video's authenticity. See `docs/model-card.md`.

## Train/serve parity

Inference applies exactly the transform training uses —
mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5), from timm's published config for
`legacy_xception`. Changing one without the other fails *silently*, which
is why `preprocess_crop()` is the single definition imported by both.
