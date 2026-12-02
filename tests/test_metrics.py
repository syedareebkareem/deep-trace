"""
tests/test_metrics.py — P2.1 task 2.1.6 (evaluation metrics)

Every expected value here is HAND-COMPUTED, not produced by running the code.
Where a value is awkward to reason about (ROC-AUC with ties), it is
cross-checked a second way: the rank formula is compared against an explicit
pairwise count and against trapezoidal integration of the ROC curve.

Run: .venv\\Scripts\\python.exe -m pytest tests\\ -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.training.metrics import (  # noqa: E402
    ConfusionMatrix,
    MetricsError,
    MetricsReport,
    accuracy,
    classification_report,
    confusion_matrix,
    f1,
    precision,
    recall,
    roc_auc,
    roc_curve,
)


# --------------------------------------------------------------------------- #
# confusion matrix
# --------------------------------------------------------------------------- #
class TestConfusionMatrix:
    def test_hand_computed_counts(self):
        #          pred: 0  1  1  1
        # actual:       0  0  1  1
        cm = confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1])
        assert (cm.tn, cm.fp, cm.fn, cm.tp) == (1, 1, 0, 2)

    def test_perfect_prediction(self):
        cm = confusion_matrix([0, 1, 0, 1], [0, 1, 0, 1])
        assert (cm.tn, cm.fp, cm.fn, cm.tp) == (2, 0, 0, 2)

    def test_all_wrong(self):
        cm = confusion_matrix([0, 1, 0, 1], [1, 0, 1, 0])
        assert (cm.tn, cm.fp, cm.fn, cm.tp) == (0, 2, 2, 0)

    def test_all_predicted_real(self):
        cm = confusion_matrix([0, 0, 1, 1], [0, 0, 0, 0])
        assert (cm.tn, cm.fp, cm.fn, cm.tp) == (2, 0, 2, 0)

    def test_total_is_sample_count(self):
        cm = confusion_matrix([0, 1, 1, 0, 1], [0, 1, 0, 0, 1])
        assert cm.total == 5

    def test_row_and_column_sums_match_reality(self):
        y_true = [0, 0, 1, 1, 0, 1]
        y_pred = [0, 1, 1, 0, 0, 1]
        cm = confusion_matrix(y_true, y_pred)
        assert cm.actual_real == y_true.count(0)
        assert cm.actual_fake == y_true.count(1)
        assert cm.predicted_real == y_pred.count(0)
        assert cm.predicted_fake == y_pred.count(1)

    def test_as_rows_layout_is_actual_by_predicted(self):
        cm = confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1])
        assert cm.as_rows() == [[1, 1], [0, 2]]

    def test_is_frozen(self):
        cm = confusion_matrix([0, 1], [0, 1])
        with pytest.raises(Exception):
            cm.tp = 99  # type: ignore[misc]

    def test_rejects_empty(self):
        with pytest.raises(MetricsError, match="no samples"):
            confusion_matrix([], [])

    def test_rejects_length_mismatch(self):
        with pytest.raises(MetricsError, match="entries"):
            confusion_matrix([0, 1], [0])

    def test_rejects_non_binary_labels(self):
        with pytest.raises(MetricsError, match="only 0 and 1"):
            confusion_matrix([0, 2], [0, 1])

    def test_rejects_non_binary_predictions(self):
        with pytest.raises(MetricsError, match="only 0 and 1"):
            confusion_matrix([0, 1], [0, 7])


# --------------------------------------------------------------------------- #
# accuracy / precision / recall / f1 — all hand-computed
# --------------------------------------------------------------------------- #
class TestHeadlineMetrics:
    # fixture: tn=1 fp=1 fn=0 tp=2  (from the hand-computed counts above)
    Y_TRUE = [0, 0, 1, 1]
    Y_PRED = [0, 1, 1, 1]

    def test_accuracy(self):
        # (1 + 2) / 4
        assert accuracy(self.Y_TRUE, self.Y_PRED) == pytest.approx(0.75)

    def test_precision(self):
        # tp / (tp + fp) = 2 / 3
        assert precision(self.Y_TRUE, self.Y_PRED) == pytest.approx(2 / 3)

    def test_recall(self):
        # tp / (tp + fn) = 2 / 2
        assert recall(self.Y_TRUE, self.Y_PRED) == pytest.approx(1.0)

    def test_f1(self):
        # P = 2/3, R = 1  ->  2*(2/3)*1 / (2/3 + 1) = (4/3) / (5/3) = 4/5
        assert f1(self.Y_TRUE, self.Y_PRED) == pytest.approx(0.8)

    def test_perfect_scores_are_all_one(self):
        for fn in (accuracy, precision, recall, f1):
            assert fn([0, 1, 0, 1], [0, 1, 0, 1]) == pytest.approx(1.0), fn.__name__

    def test_f1_is_harmonic_not_arithmetic_mean(self):
        """P=1.0, R=0.1: arithmetic mean says 0.55, harmonic says 0.18.

        The harmonic mean is dominated by the smaller value, which is the
        point — a model that is lopsided must not be flattered.
        """
        # 4 actual fakes, model catches 1 and never cries wolf on reals
        y_true = [1, 1, 1, 1, 0, 0, 0, 0]
        y_pred = [1, 0, 0, 0, 0, 0, 0, 0]
        p, r = precision(y_true, y_pred), recall(y_true, y_pred)
        assert p == pytest.approx(1.0)
        assert r == pytest.approx(0.25)
        assert f1(y_true, y_pred) == pytest.approx(2 * 1.0 * 0.25 / 1.25)
        # and it is NOT the arithmetic mean
        assert f1(y_true, y_pred) != pytest.approx((1.0 + 0.25) / 2)


class TestZeroDivision:
    def test_precision_is_zero_when_nothing_predicted_fake(self):
        y_true, y_pred = [0, 0, 1, 1], [0, 0, 0, 0]
        assert precision(y_true, y_pred) == 0.0   # not nan, not a crash

    def test_recall_is_zero_when_no_actual_fakes(self):
        y_true, y_pred = [0, 0, 0, 0], [0, 1, 0, 1]
        assert recall(y_true, y_pred) == 0.0

    def test_f1_is_zero_when_either_is_zero(self):
        assert f1([0, 0, 1, 1], [0, 0, 0, 0]) == 0.0
        assert f1([0, 0, 0, 0], [0, 1, 0, 1]) == 0.0

    def test_no_nan_ever_escapes(self):
        """A nan would silently poison any average it later joins."""
        cases = [
            ([0, 0, 1, 1], [0, 0, 0, 0]),
            ([0, 0, 0, 0], [0, 1, 0, 1]),
            ([0, 1], [0, 1]),
        ]
        for y_true, y_pred in cases:
            for fn in (accuracy, precision, recall, f1):
                v = fn(y_true, y_pred)
                assert np.isfinite(v), f"{fn.__name__} produced {v}"

    def test_f1_still_meaningful_when_precision_is_legitimately_zero(self):
        """Predicts fake on a real, catches nothing -> P=0, R=0, F1=0.

        Here precision's denominator is NOT zero (it did predict fake), so
        precision is a real 0.0, not a fallback.
        """
        y_true, y_pred = [0, 1, 1], [1, 0, 0]
        assert precision(y_true, y_pred) == 0.0
        assert recall(y_true, y_pred) == 0.0
        assert f1(y_true, y_pred) == 0.0


# --------------------------------------------------------------------------- #
# ROC-AUC
# --------------------------------------------------------------------------- #
class TestRocAuc:
    def test_perfect_separation_is_one(self):
        assert roc_auc([0, 1], [0.1, 0.9]) == pytest.approx(1.0)

    def test_inverted_separation_is_zero(self):
        assert roc_auc([0, 1], [0.9, 0.1]) == pytest.approx(0.0)

    def test_total_tie_is_half(self):
        """Both classes score identically -> no better than a coin flip."""
        assert roc_auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)

    def test_hand_computed_four_sample_case(self):
        """y_true=[0,0,1,1], scores=[0.1,0.4,0.35,0.8].

        Ranks ascending: 0.1->1, 0.35->2, 0.4->3, 0.8->4.
        Positive ranks = 2 (for 0.35) + 4 (for 0.8) = 6.
        AUC = (6 - 2*3/2) / (2*2) = 3/4 = 0.75.

        Cross-check by hand: of the 4 (negative, positive) pairs —
        0.1<0.35 yes, 0.1<0.8 yes, 0.4<0.35 no, 0.4<0.8 yes -> 3/4.
        """
        assert roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)

    def test_ties_are_averaged_not_dropped(self):
        """With a tie, each tied pair scores 0.5, not 0 or 1.

        negatives {0.2, 0.5}, positives {0.5, 0.9}:
          0.2<0.5 win, 0.2<0.9 win, 0.5 vs 0.5 tie=0.5, 0.5<0.9 win
          -> (1+1+0.5+1)/4 = 0.875
        """
        assert roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.2, 0.9]) == pytest.approx(0.875)

    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_matches_explicit_pairwise_count(self, seed):
        """Rank formula == counting pairs. Two independent derivations."""
        rng = np.random.default_rng(seed)
        y_true = rng.integers(0, 2, size=60)
        y_score = rng.normal(size=60)

        # force both classes to be present
        y_true[0], y_true[1] = 0, 1

        pos = y_score[y_true == 1]
        neg = y_score[y_true == 0]
        wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
        expected = wins / (len(pos) * len(neg))

        assert roc_auc(y_true, y_score) == pytest.approx(expected, abs=1e-12)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_matches_trapezoidal_integration_of_roc_curve(self, seed):
        """The rank identity must agree with the curve it is named after."""
        rng = np.random.default_rng(seed)
        y_true = rng.integers(0, 2, size=50)
        y_score = rng.normal(size=50)
        y_true[0], y_true[1] = 0, 1

        fpr, tpr, _ = roc_curve(y_true, y_score)
        trapz = float(np.trapezoid(tpr, fpr))

        assert roc_auc(y_true, y_score) == pytest.approx(trapz, abs=1e-12)

    def test_is_bounded_zero_to_one(self):
        rng = np.random.default_rng(7)
        for _ in range(20):
            y_true = rng.integers(0, 2, size=30)
            y_true[0], y_true[1] = 0, 1
            v = roc_auc(y_true, rng.normal(size=30))
            assert 0.0 <= v <= 1.0

    def test_rejects_single_class(self):
        with pytest.raises(MetricsError, match="both classes"):
            roc_auc([1, 1, 1], [0.2, 0.4, 0.6])

    def test_rejects_empty(self):
        with pytest.raises(MetricsError, match="empty"):
            roc_auc([], [])

    def test_rejects_nan_scores(self):
        with pytest.raises(MetricsError, match="NaN"):
            roc_auc([0, 1], [0.1, float("nan")])


# --------------------------------------------------------------------------- #
# ROC curve
# --------------------------------------------------------------------------- #
class TestRocCurve:
    def test_perfect_classifier_curve(self):
        fpr, tpr, thr = roc_curve([0, 1], [0.1, 0.9])
        assert fpr.tolist() == [0.0, 0.0, 1.0]
        assert tpr.tolist() == [0.0, 1.0, 1.0]
        assert thr[0] == np.inf          # "predict nothing positive"
        assert thr[-1] == 0.1            # lowest score still swept

    def test_starts_at_origin_and_ends_at_one(self):
        fpr, tpr, _ = roc_curve([0, 1, 0, 1], [0.2, 0.7, 0.4, 0.9])
        assert (fpr[0], tpr[0]) == (0.0, 0.0)
        assert (fpr[-1], tpr[-1]) == (1.0, 1.0)

    def test_rates_are_monotonic(self):
        """As the threshold falls, you can only ever gain TPs or FPs."""
        fpr, tpr, _ = roc_curve([0, 1, 0, 1, 0, 1],
                                [0.1, 0.9, 0.3, 0.6, 0.8, 0.4])
        assert np.all(np.diff(fpr) >= 0)
        assert np.all(np.diff(tpr) >= 0)

    def test_equal_length_arrays(self):
        fpr, tpr, thr = roc_curve([0, 1, 0, 1], [0.2, 0.7, 0.4, 0.9])
        assert len(fpr) == len(tpr) == len(thr)

    def test_tied_scores_are_swept_as_one_block(self):
        """No threshold can separate two identical scores.

        With a single distinct value there is exactly ONE operating point
        beyond the origin: predict everything positive. The phantom point
        (fpr=1, tpr=0) — "caught no fakes but flagged every real" — would
        require a threshold splitting the tie, which does not exist.
        """
        fpr, tpr, _ = roc_curve([0, 1], [0.5, 0.5])
        assert len(fpr) == 2
        assert not any(f == 1.0 and t == 0.0 for f, t in zip(fpr, tpr))

    def test_tie_block_advances_both_counters_together(self):
        """Three samples, two distinct scores -> origin + 2 steps, not 3.

        The two 0.8 scores (one fake, one real) are indistinguishable, so
        the step that first catches the fake must ALSO already have flagged
        the real. A point with tpr=1 but fpr=0 would claim we separated a
        tie — impossible.
        """
        fpr, tpr, _ = roc_curve([1, 0, 0], [0.8, 0.8, 0.1])
        assert len(fpr) == 3          # origin + 2 distinct scores
        caught = int(np.where(tpr == 1.0)[0][0])
        assert fpr[caught] > 0.0      # the tied real came along with it

    def test_rejects_single_class(self):
        with pytest.raises(MetricsError, match="both classes"):
            roc_curve([0, 0, 0], [0.1, 0.2, 0.3])


# --------------------------------------------------------------------------- #
# classification_report — the function the eval script calls
# --------------------------------------------------------------------------- #
class TestClassificationReport:
    def test_reports_every_metric(self):
        rep = classification_report([0, 0, 1, 1], [0.2, 0.8, 0.7, 0.9],
                                    threshold=0.5)
        assert rep.n_samples == 4
        assert rep.accuracy == pytest.approx(0.75)   # 0.2<0.5 ok, 0.8>= wrong,
        assert (rep.tn, rep.fp, rep.fn, rep.tp) == (1, 1, 0, 2)
        assert 0.0 <= rep.roc_auc <= 1.0

    def test_threshold_is_recorded_not_assumed(self):
        """Metrics are claims made AT a threshold — it must be visible."""
        rep = classification_report([0, 1], [0.4, 0.6], threshold=0.4)
        assert rep.threshold == pytest.approx(0.4)
        assert rep.tp == 1 and rep.fp == 1   # 0.4 >= 0.4 -> predicted fake

    def test_threshold_changes_predictions(self):
        low = classification_report([0, 1], [0.4, 0.6], threshold=0.3)
        high = classification_report([0, 1], [0.4, 0.6], threshold=0.7)
        assert low.tp == 1 and high.tp == 0

    def test_records_zero_division_flags(self):
        rep = classification_report([0, 0, 1, 1], [0.2, 0.3, 0.1, 0.4],
                                    threshold=0.9)   # predicts all real
        # precision divides by predicted fakes = 0 -> fallback
        assert "precision" in rep.zero_division
        # recall divides by ACTUAL fakes = 2, which is non-zero, so 0.0 is a
        # real answer ("caught none of the two"), not a fallback -> not flagged
        assert "recall" not in rep.zero_division
        # f1 divides by (P + R) = 0 + 0 = 0 -> fallback
        assert "f1" in rep.zero_division

    def test_recall_flag_is_reachable_through_the_standalone_function(self):
        """classification_report always has both classes (roc_auc demands
        it), so its recall flag can never fire — but recall() itself must
        still fall back safely when called on all-real data.
        """
        assert recall([0, 0, 0, 0], [0, 1, 0, 1]) == 0.0
        assert not np.isnan(recall([0, 0, 0, 0], [0, 1, 0, 1]))

    def test_no_flags_on_a_normal_report(self):
        rep = classification_report([0, 0, 1, 1], [0.2, 0.3, 0.8, 0.9])
        assert rep.zero_division == ()

    def test_to_dict_is_json_shaped(self):
        import json

        d = classification_report([0, 1], [0.2, 0.9]).to_dict()
        json.dumps(d)   # must not raise
        assert d["labels"] == {"0": "real", "1": "fake"}
        assert d["confusion_matrix"]["tp"] == 1

    def test_pretty_contains_every_headline_number(self):
        text = classification_report([0, 0, 1, 1], [0.2, 0.8, 0.7, 0.9]).pretty()
        for word in ("accuracy", "precision", "recall", "f1", "roc_auc",
                     "confusion matrix"):
            assert word in text

    def test_report_is_frozen(self):
        rep = classification_report([0, 1], [0.2, 0.9])
        with pytest.raises(Exception):
            rep.accuracy = 1.0  # type: ignore[misc]

    def test_matrix_property_matches_fields(self):
        rep = classification_report([0, 0, 1, 1], [0.2, 0.8, 0.7, 0.9])
        assert isinstance(rep.matrix, ConfusionMatrix)
        assert rep.matrix.tp == rep.tp

    def test_rejects_empty(self):
        with pytest.raises(MetricsError, match="empty"):
            classification_report([], [])

    def test_rejects_mismatched_lengths(self):
        with pytest.raises(MetricsError, match="entries"):
            classification_report([0, 1], [0.5])


# --------------------------------------------------------------------------- #
# the frozen-ness promise (a report is evidence, so it must not be editable)
# --------------------------------------------------------------------------- #
class TestReportIsEvidence:
    def test_metrics_report_is_a_dataclass(self):
        assert isinstance(classification_report([0, 1], [0.2, 0.9]),
                          MetricsReport)

    def test_two_identical_runs_produce_identical_reports(self):
        a = classification_report([0, 1, 0, 1], [0.2, 0.9, 0.4, 0.8])
        b = classification_report([0, 1, 0, 1], [0.2, 0.9, 0.4, 0.8])
        assert a == b
