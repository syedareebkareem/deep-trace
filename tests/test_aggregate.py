"""
tests/test_aggregate.py — Phase P1.4, Task 1.4.5

WHAT: pins aggregation math, the three-tier verdict, suspicious-frame
      selection, and the edge cases the plan calls out (T1, T2, T4).

Hand-computed expectations are written out longhand in the tests so a
reviewer can check them without running anything (T1).

Note on plan test T3 ("test-kit verdicts match ground truth"): that needs
REAL trained weights (P2.1) and is added then — see TestKitGate below,
which currently asserts the honest placeholder behaviour instead of a
number we have not measured.

Run: .venv\\Scripts\\python.exe -m pytest tests\\ -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.pipeline.aggregate import (  # noqa: E402
    AGGREGATION_METHODS,
    DEFAULT_HIGH,
    DEFAULT_LOW,
    DEFAULT_TOP_K,
    VERDICT_INCONCLUSIVE,
    VERDICT_LIKELY_AUTHENTIC,
    VERDICT_MANIPULATED,
    VERDICTS,
    AnalysisResult,
    EmptyScoreError,
    Thresholds,
    aggregate,
    aggregate_mean,
    aggregate_median,
    aggregate_top_decile,
    aggregate_topk,
    analyze_scores,
    suspicious_frames,
    verdict_from_score,
)


# --------------------------------------------------------------------------- #
# T1 — aggregation math against hand-computed values
# --------------------------------------------------------------------------- #
class TestAggregationMath:
    def test_mean_hand_computed(self):
        # [0.1, 0.2, 0.3, 0.4] sum=1.0, n=4 -> 0.25
        assert aggregate_mean([0.1, 0.2, 0.3, 0.4]) == pytest.approx(0.25)

    def test_median_even_count_hand_computed(self):
        # sorted [0.1,0.2,0.3,0.4] -> middle two (0.2,0.3) -> 0.25
        assert aggregate_median([0.4, 0.1, 0.3, 0.2]) == pytest.approx(0.25)

    def test_median_odd_count_hand_computed(self):
        # sorted [0.1,0.5,0.9] -> middle is 0.5
        assert aggregate_median([0.9, 0.1, 0.5]) == pytest.approx(0.5)

    def test_topk_hand_computed(self):
        # top 2 of [0.1,0.2,0.9,0.8] are 0.9 and 0.8 -> mean 0.85
        assert aggregate_topk([0.1, 0.2, 0.9, 0.8], k=2) == pytest.approx(0.85)

    def test_topk_ignores_low_scores(self):
        # adding a low score must not change a top-k aggregate
        a = aggregate_topk([0.9, 0.8, 0.7], k=2)
        b = aggregate_topk([0.9, 0.8, 0.7, 0.0, 0.0], k=2)
        assert a == pytest.approx(b)

    def test_top_decile_of_10_is_top_1(self):
        # 10 frames, top 10% = 1 frame -> the single highest
        scores = [0.1] * 9 + [0.95]
        assert aggregate_top_decile(scores) == pytest.approx(0.95)

    def test_top_decile_rounds_up(self):
        # 5 frames, 10% = 0.5 -> ceil to 1 frame
        scores = [0.2, 0.3, 0.4, 0.5, 0.9]
        assert aggregate_top_decile(scores) == pytest.approx(0.9)

    def test_topk_k_larger_than_n_equals_mean(self):
        # documented behaviour: no special-casing needed for short videos
        s = [0.2, 0.4, 0.6]
        assert aggregate_topk(s, k=99) == pytest.approx(aggregate_mean(s))

    def test_all_ones(self):
        s = [1.0, 1.0, 1.0]
        assert aggregate_mean(s) == pytest.approx(1.0)
        assert aggregate_median(s) == pytest.approx(1.0)
        assert aggregate_topk(s, 2) == pytest.approx(1.0)

    def test_all_zeros(self):
        s = [0.0, 0.0, 0.0]
        assert aggregate_mean(s) == pytest.approx(0.0)
        assert aggregate_median(s) == pytest.approx(0.0)

    def test_single_frame(self):
        assert aggregate_mean([0.7]) == pytest.approx(0.7)
        assert aggregate_median([0.7]) == pytest.approx(0.7)
        assert aggregate_topk([0.7], 5) == pytest.approx(0.7)

    def test_outlier_does_not_move_median(self):
        """The 'why mean alone is fragile' demonstration, as a test.

        Clean video [0.1]*5 plus one spurious 0.95 frame:
          mean   = (0.5 + 0.95)/6 = 0.2417   (2.4x the true level)
          median = 0.1                        (unmoved)
        """
        s = [0.1, 0.1, 0.1, 0.1, 0.1, 0.95]
        assert aggregate_mean(s) == pytest.approx(0.241666, abs=1e-5)
        assert aggregate_median(s) == pytest.approx(0.1)
        assert aggregate_mean(s) > 2 * aggregate_median(s)

    def test_dispatch_all_methods(self):
        s = [0.1, 0.5, 0.9]
        for m in AGGREGATION_METHODS:
            v = aggregate(s, method=m)
            assert 0.0 <= v <= 1.0

    def test_dispatch_rejects_unknown(self):
        with pytest.raises(ValueError, match="unknown aggregation method"):
            aggregate([0.5], method="geometric")

    def test_topk_rejects_k_below_1(self):
        with pytest.raises(ValueError, match="k must be >= 1"):
            aggregate_topk([0.5], k=0)

    def test_rejects_nan(self):
        with pytest.raises(ValueError, match="NaN or inf"):
            aggregate_mean([0.5, float("nan")])

    def test_rejects_out_of_range(self):
        with pytest.raises(ValueError, match="in \\[0, 1\\]"):
            aggregate_mean([0.5, 1.7])


# --------------------------------------------------------------------------- #
# T2 — empty input raises an explicit error, never ZeroDivisionError
# --------------------------------------------------------------------------- #
class TestEmptyInput:
    def test_empty_list_raises_explicit_error(self):
        with pytest.raises(EmptyScoreError, match="no frame scores"):
            aggregate_mean([])

    def test_empty_raises_for_every_method(self):
        for m in AGGREGATION_METHODS:
            with pytest.raises(EmptyScoreError):
                aggregate([], method=m)

    def test_none_raises(self):
        with pytest.raises(EmptyScoreError):
            aggregate_mean(None)   # type: ignore[arg-type]

    def test_error_is_not_zero_division(self):
        # guard the specific failure mode the plan calls out (T2)
        with pytest.raises(EmptyScoreError):
            try:
                aggregate_mean([])
            except ZeroDivisionError:      # pragma: no cover
                pytest.fail("empty input produced ZeroDivisionError")

    def test_analyze_scores_empty_raises(self):
        with pytest.raises(EmptyScoreError):
            analyze_scores([])


# --------------------------------------------------------------------------- #
# T4 — determinism: same input, identical output, every time
# --------------------------------------------------------------------------- #
class TestDeterminism:
    def test_analyze_scores_is_repeatable(self):
        s = [0.12, 0.88, 0.45, 0.91, 0.07, 0.63]
        a = analyze_scores(s).to_dict()
        b = analyze_scores(s).to_dict()
        assert a == b

    def test_suspicious_frames_order_is_stable(self):
        # equal scores must still come back in the same order
        s = [0.9, 0.9, 0.9, 0.1]
        first = suspicious_frames(s)
        second = suspicious_frames(s)
        assert first == second

    def test_no_randomness_in_module(self):
        # aggregate must not depend on any RNG state
        import random
        s = [0.3, 0.6, 0.9]
        random.seed(0)
        a = aggregate(s, method="topk", k=2)
        random.seed(999)
        b = aggregate(s, method="topk", k=2)
        assert a == b


# --------------------------------------------------------------------------- #
# three-tier verdict
# --------------------------------------------------------------------------- #
class TestVerdict:
    def test_verdict_vocabulary_is_three_tiers(self):
        assert VERDICTS == (VERDICT_MANIPULATED,
                            VERDICT_INCONCLUSIVE,
                            VERDICT_LIKELY_AUTHENTIC)

    def test_above_high_is_manipulated(self):
        assert verdict_from_score(0.70) == VERDICT_MANIPULATED
        assert verdict_from_score(0.99) == VERDICT_MANIPULATED

    def test_below_low_is_likely_authentic(self):
        assert verdict_from_score(0.40) == VERDICT_LIKELY_AUTHENTIC
        assert verdict_from_score(0.05) == VERDICT_LIKELY_AUTHENTIC

    def test_between_is_inconclusive(self):
        assert verdict_from_score(0.55) == VERDICT_INCONCLUSIVE

    def test_boundaries_are_inclusive_as_documented(self):
        # score == high -> Manipulated ; score == low -> Likely Authentic
        assert verdict_from_score(DEFAULT_HIGH) == VERDICT_MANIPULATED
        assert verdict_from_score(DEFAULT_LOW) == VERDICT_LIKELY_AUTHENTIC

    def test_custom_thresholds(self):
        th = Thresholds(low=0.2, high=0.9)
        assert verdict_from_score(0.85, th) == VERDICT_INCONCLUSIVE
        assert verdict_from_score(0.9, th) == VERDICT_MANIPULATED

    def test_thresholds_reject_inverted(self):
        with pytest.raises(ValueError, match="0 <= low < high"):
            Thresholds(low=0.9, high=0.2)

    def test_thresholds_reject_equal(self):
        with pytest.raises(ValueError):
            Thresholds(low=0.5, high=0.5)

    def test_thresholds_reject_out_of_unit(self):
        with pytest.raises(ValueError):
            Thresholds(low=-0.1, high=0.9)

    def test_rejects_non_finite_score(self):
        with pytest.raises(ValueError, match="not finite"):
            verdict_from_score(float("nan"))

    def test_thresholds_marked_provisional(self):
        # until task 1.4.4 calibration, defaults must self-report as provisional
        assert Thresholds().is_provisional is True
        assert Thresholds(low=0.2, high=0.9).is_provisional is False


# --------------------------------------------------------------------------- #
# suspicious-frame identification (1.4.3)
# --------------------------------------------------------------------------- #
class TestSuspiciousFrames:
    def test_flags_only_frames_above_high(self):
        s = [0.1, 0.2, 0.95, 0.3]     # high = 0.70
        flagged = suspicious_frames(s)
        # 0.95 is above threshold; also top decile of 4 -> ceil(0.4)=1 frame
        assert [f["frame_index"] for f in flagged] == [2]

    def test_top_decile_catches_relative_outlier(self):
        # every frame is low in absolute terms, but frame 3 stands out
        s = [0.10, 0.11, 0.12, 0.50]
        flagged = suspicious_frames(s)
        idxs = [f["frame_index"] for f in flagged]
        assert 3 in idxs, "top-decile rule must flag a relative outlier"

    def test_reason_string_names_the_rule(self):
        s = [0.95, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
        f = suspicious_frames(s)[0]
        assert "threshold" in f["reason"] or "decile" in f["reason"]

    def test_reason_quotes_the_score_to_the_same_precision(self):
        """The reason must never contradict the score beside it.

        Every other surface prints 4 decimals — the UI's frame list and
        the PDF's P(fake) column both use .toFixed(4). The reason used
        3, so a row read "Frame #14 0.9999" directly above a reason
        saying "score 1.000": a forensic document appearing to disagree
        with itself. Found by eyeballing the result page and the PDF
        (evidence/phases/P1.7/ui-shots/04-result-full.png).
        """
        import re

        s = [0.1] * 9 + [0.9999]
        f = suspicious_frames(s)[0]
        m = re.search(r"score ([0-9.]+) >=", f["reason"])
        assert m, f"reason quotes no score: {f['reason']!r}"
        # parsed back from the STRING, so a 3-decimal "1.000" fails here
        # even though the float field itself is correct
        assert float(m.group(1)) == pytest.approx(f["score"], abs=5e-5), (
            f"reason says {m.group(1)} but the score is {f['score']:.4f} "
            "— the two disagree"
        )

    def test_sorted_highest_first(self):
        s = [0.6, 0.9, 0.75, 0.2]
        flagged = suspicious_frames(s)
        scores = [f["score"] for f in flagged]
        assert scores == sorted(scores, reverse=True)

    def test_no_flags_when_all_low_and_flat(self):
        # flat low scores: top decile still picks ceil(n*0.1) frames,
        # so this asserts they are NOT above threshold
        s = [0.1] * 20
        flagged = suspicious_frames(s)
        assert all(not f["above_threshold"] for f in flagged)
        assert len(flagged) == 2      # ceil(20 * 0.1) = 2

    def test_empty_scores_raises(self):
        with pytest.raises(EmptyScoreError):
            suspicious_frames([])

    def test_rejects_bad_decile_fraction(self):
        with pytest.raises(ValueError, match="decile_fraction"):
            suspicious_frames([0.5, 0.6], decile_fraction=0.0)

    def test_indices_map_back_to_input(self):
        s = [0.1, 0.9, 0.2]
        for f in suspicious_frames(s):
            assert s[f["frame_index"]] == pytest.approx(f["score"])


# --------------------------------------------------------------------------- #
# analyze_scores — the full aggregation result
# --------------------------------------------------------------------------- #
class TestAnalyzeScores:
    def test_result_shape_matches_gate(self):
        r = analyze_scores([0.1, 0.9, 0.5])
        d = r.to_dict()
        for key in ("verdict", "video_score", "frame_scores", "suspicious_frames"):
            assert key in d, f"Gate P1.4 requires {key!r}"

    def test_verdict_comes_from_selected_method(self):
        # a single 0.95 outlier: mean is pulled up, median is not
        s = [0.1, 0.1, 0.1, 0.1, 0.95]
        by_mean = analyze_scores(s, method="mean")
        by_median = analyze_scores(s, method="median")
        assert by_mean.video_score > by_median.video_score

    def test_per_method_reported(self):
        r = analyze_scores([0.2, 0.4, 0.9])
        assert set(r.per_method) == {"mean", "median", "topk", "top_decile"}

    def test_frame_scores_roundtrip(self):
        s = [0.123456, 0.654321]
        assert analyze_scores(s).frame_scores == pytest.approx(s)

    def test_counts_recorded(self):
        r = analyze_scores([0.5, 0.6], no_face_count=3)
        assert r.n_frames_scored == 2
        assert r.n_frames_no_face == 3

    def test_warning_passes_through(self):
        r = analyze_scores([0.5], warning="MODEL IS NOT TRAINED")
        assert r.warning == "MODEL IS NOT TRAINED"

    def test_thresholds_embedded_in_result(self):
        r = analyze_scores([0.5])
        assert r.thresholds["low"] == DEFAULT_LOW
        assert r.thresholds["high"] == DEFAULT_HIGH
        assert r.thresholds["provisional"] is True

    def test_topk_method_accepted(self):
        r = analyze_scores([0.1, 0.2, 0.99], method="topk", k=1)
        assert r.method == "topk"
        assert r.video_score == pytest.approx(0.99)


# --------------------------------------------------------------------------- #
# plan test T3 — honest placeholder until P2.1 produces real weights
# --------------------------------------------------------------------------- #
class TestKitGate:
    """Plan T3: 'on the 6-video test kit, verdicts match ground truth OR
    are marked Inconclusive'.

    This CANNOT be asserted yet: it needs a trained checkpoint (P2.1).
    What we CAN assert today is the honest behaviour — an untrained model
    must carry a warning rather than emitting a confident verdict.
    """

    def test_untrained_analysis_carries_warning(self):
        r = analyze_scores([0.9], warning="MODEL IS NOT TRAINED")
        assert r.warning, "an untrained model must never report silently"

    def test_verdict_is_one_of_three(self):
        # whatever the score, the verdict vocabulary is closed
        for s in (0.0, 0.5, 1.0):
            assert analyze_scores([s]).verdict in VERDICTS
