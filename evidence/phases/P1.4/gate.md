# Gate P1.4 — Video-Level Aggregation & Verdict

**Phase:** P1.4 · **Commit:** `0b401a0` · **Date:** 2026-12-02 19:41
**Tests:** 136 passing (20 + 22 + 40 + 54) — see `tests.txt`

## What the plan required

> `analyze_video(path) → {verdict, video_score, frame_scores,
> suspicious_frames}` works as one callable function; both members can
> explain *why mean alone is fragile* (outlier frames).

## Status: ✅ PASS

| Requirement | Evidence |
|---|---|
| One-call pipeline | `aggregate.analyze_video()` |
| Three-tier verdict | `Manipulated` / `Inconclusive` / `Likely Authentic` |
| Suspicious frames identified | above-threshold **or** top-decile, each with a reason |
| Aggregation math verified | hand-computed values, `tests/test_aggregate.py` |
| Empty input → explicit error | `EmptyScoreError`, never `ZeroDivisionError` (plan T2) |
| Determinism | seed-free, pinned by test (plan T4) |
| Unit tests green | 136/136 in `tests.txt` |

## ⚠️ Not yet complete

| Plan test | Status |
|---|---|
| **T3** — test-kit verdicts match ground truth or are `Inconclusive` | ⬜ **blocked**: needs trained weights (P2.1) |
| **T5** — threshold rationale reviewed by **both** members | ⬜ **pending**: `docs/thresholds.md` review log is unsigned |
| **Task 1.4.4** — hand calibration on 10 test-kit videos | ⬜ **pending** (owner: H + A) |

Until 1.4.4 runs, the thresholds **0.40 / 0.70 are provisional**.
`Thresholds.is_provisional` returns `True` and is embedded in every analysis
result, so no accuracy claim can accidentally derive from them.

## The teaching answer — why mean alone is fragile

Take a real video whose frame scores are:

```
[0.10, 0.12, 0.11, 0.09, 0.95]
```

The last frame is an outlier — motion blur, a profile pose, or a background
bystander YuNet picked up. One spurious frame moves the **mean** from
`0.105` to `0.2417` (2.3×). The **median** stays at `0.11`, because it only
cares which value sits in the middle.

This is pinned as a test: `test_outlier_does_not_move_median` asserts
`mean > 2 × median` for that input.

**But median is not the answer either.** If a manipulation is visible in
only 40% of frames, the median sits with the clean majority and can miss it
entirely. So we report **all four** aggregates (`mean`, `median`, `topk`,
`top_decile`) in `AnalysisResult.per_method` — the *disagreement* between
them is itself the story, and the report can show it.

## Artefacts

- `backend/pipeline/aggregate.py`
- `tests/test_aggregate.py` — 54 tests
- `docs/thresholds.md` — threshold rationale + calibration procedure
- Chain stage: `evidence/chains/<video>/<version>/04-video-verdict.json`
