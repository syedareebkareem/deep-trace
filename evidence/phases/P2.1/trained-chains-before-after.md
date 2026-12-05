# Trained evidence chain — v1-untrained vs v2-trained (before/after)

**Date:** 2026-12-05 · **Phase:** P2.1 → closes the TIMELINE open item
*"Re-run the evidence chain with the trained checkpoint"* · **Status:** ✅

---

## What was run

```
.venv\Scripts\python.exe scripts\build_evidence_chain.py
```

All 6 test-kit videos walked through the full pipeline again — same
code, same frames, same crops — but scored by **B6's trained
checkpoint** (`models/deeptrace_xception_v1.pt`, gate PASSED) instead of
the random-weights stand-in V1 shipped with.

Each video now has TWO version folders side by side:

```
evidence/chains/<video>/
  v1-20261202T…-untrained/   ← V1 as built (random weights, coin flips)
  v1-20261205T…-trained/     ← V2's model (B6 trained, B7 measured)
  LATEST.txt                 ← points at the trained run
```

Nothing was deleted or overwritten — the earlier state is retained by
the chain builder's contract (it refuses to write into an existing
version folder).

## DEFECT CAUGHT BEFORE THE RUN (fixed, not hidden)

`build_evidence_chain.py`'s `find_checkpoint()` globbed `models/*.pt`
**sorted** and returned the first hit — which is
`deeptrace_xception_smoke.pt`, the B5 *plumbing* checkpoint from a
5-minute smoke run. The chains would have been labelled "trained" while
scoring with a near-useless model. Fixed to call the same
`infer.default_checkpoint()` resolver the API uses
(`$DEEPTRACE_CHECKPOINT` → `deeptrace_xception_v1.pt` → None), so the
chain builder and the serving path can never disagree about which model
is in use.

---

## The comparison — 6/6 correct under the trained model

| Video | Ground truth | v1-untrained | v2-trained |
|---|---|---|---|
| `Deepfakes_000_003` | fake | Inconclusive 0.4985 | **Manipulated 0.9988** ✅ |
| `Deepfakes_001_870` | fake | Inconclusive 0.4985 | **Manipulated 0.9994** ✅ |
| `Deepfakes_002_006` | fake | Inconclusive 0.4985 | **Manipulated 0.9917** ✅ |
| `original_000` | real | Inconclusive 0.4985 | **Likely Authentic 0.0010** ✅ |
| `original_001` | real | Inconclusive 0.4985 | **Likely Authentic 0.0010** ✅ |
| `original_002` | real | Inconclusive 0.4985 | **Likely Authentic 0.0009** ✅ |

**Untrained:** 6/6 `Inconclusive`, all at exactly 0.4985 — the model
had no information, and the three-tier verdict correctly refused to
call it either way.

**Trained:** 6/6 correct, with a ~0.99 / ~0.001 separation — the fake
videos land near 1.0, the real videos near 0.001. No overlap, no
ambiguous middle.

## Reading this honestly

- **6 videos is a demonstration, not a benchmark.** These are the same
  test-kit videos used throughout V1 for plumbing checks; they are not
  a held-out sample and no accuracy claim is derived from them. The
  measured number is B7's: **test accuracy 0.8206, ROC AUC 0.9126 on
  7,457 held-out crops** (`evidence/phases/P2.1/b7-test-eval.md`),
  itself below our pre-registered ≥0.95 target — also recorded there.
- The point of THIS file is the **before/after at identical code
  state**: same pipeline, same videos, only the weights changed. It is
  the artefact to show a supervisor when asked "what did training
  actually buy you?"
- Thresholds remain **provisional** (0.40/0.70, task 1.4.4 unrun); the
  trained scores are extreme enough that the verdicts above would not
  flip under reasonable recalibration, but the caveat stands.
- Visual only; a verdict is evidence, not proof.

**Proof:** the six `v1-…-trained/` folders (verdict.json +
scores.json + full stage provenance each), `LATEST.txt` pointers, and
`scripts/build_evidence_chain.py` at the fixed commit.
