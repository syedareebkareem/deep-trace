"""
backend/training/metrics.py — P2.1 task 2.1.6 (evaluation metrics).

WHAT: the numbers we report about a model, computed from scratch.

WHY FROM SCRATCH INSTEAD OF scikit-learn
    scikit-learn is a fine library, but this is an FYP: you have to be able
    to stand in front of a supervisor and say *what precision actually is*.
    Every formula below is short enough to read and check by hand, and each
    one is pinned by a test with hand-computed expected values.

    (It also keeps scikit-learn out of requirements.txt — one less thing to
    install and one less version to explain.)

TERMS, PLAINLY
    Given a binary classifier where 1 = fake and 0 = real:

        TP  model said fake, video really was fake
        FP  model said fake, video was real        <- false alarm
        FN  model said real,  video really was fake  <- missed catch
        TN  model said real,  video was real

        accuracy   = (TP + TN) / all          "how often right overall"
        precision  = TP / (TP + FP)           "when it cries fake, how often right"
        recall     = TP / (TP + FN)           "of the fakes, how many caught"
        f1         = 2 * P * R / (P + R)      "balance of the two above"

    Precision and recall pull in opposite directions: lowering the threshold
    catches more fakes (recall up) but raises false alarms (precision down).
    F1 is the harmonic mean, which punishes a model that is lopsided.

WHY THE HARMONIC MEAN AND NOT THE ORDINARY MEAN
    Ordinary mean of P=1.0, R=0.1 is 0.55 — flattering. Harmonic mean is
    0.18, which correctly says "one of these two is terrible". The harmonic
    mean is dominated by whichever value is smaller.

ZERO DIVISION
    Precision is undefined when the model never predicts fake (TP+FP == 0),
    and recall is undefined when there are no positive labels. Division by
    zero would produce `nan`, which then silently poisons any average it
    touches. We return 0.0 instead and record that it happened — 0.0 is the
    honest answer for "found nothing", and it cannot corrupt downstream math.

ROC-AUC
    The area under the Receiver Operating Characteristic curve: the
    probability that a randomly chosen FAKE gets a higher score than a
    randomly chosen REAL. 1.0 = perfect ranking, 0.5 = coin flip (i.e. no
    better than chance), 0.0 = perfectly backwards.

    We compute it with the rank formula (Mann-Whitney U) rather than by
    trapezoid integration over the curve — it handles tied scores exactly,
    needs no threshold sweep, and is the standard identity:

        AUC = (sum of ranks of positive scores - n_pos*(n_pos+1)/2)
              / (n_pos * n_neg)

    Ranks use AVERAGE ties (1, 2.5, 2.5, 4 for values 10, 20, 20, 30), so
    that a model scoring many ties doesn't get a lucky or unlucky AUC.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np

# The class we treat as "positive" — fake. Matches backend.pipeline.infer.LABELS
# where index 1 == "fake".
POS_LABEL = 1


# --------------------------------------------------------------------------- #
# errors
# --------------------------------------------------------------------------- #
class MetricsError(ValueError):
    """Inputs are not a valid classification problem."""


def _as_arrays(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    name: str = "y_score",
) -> tuple[np.ndarray, np.ndarray]:
    """Coerce inputs to 1-D arrays and check they line up.

    Accepts probabilities (0.0-1.0) for `y_score` — that is what
    `FramePredictor.predict_crop` returns.
    """
    t = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()

    if t.size == 0:
        raise MetricsError("cannot score an empty set of predictions")
    if t.size != s.size:
        raise MetricsError(
            f"y_true has {t.size} entries but {name} has {s.size} — they must "
            f"be one prediction per sample"
        )
    if not np.isin(t, (0, 1)).all():
        bad = sorted({int(v) for v in np.unique(t) if v not in (0, 1)})
        raise MetricsError(f"y_true must contain only 0 and 1; found {bad}")
    if not np.isfinite(s).all():
        raise MetricsError(f"{name} contains NaN or infinity")
    return t, s


def _threshold_to_pred(y_score: np.ndarray, threshold: float) -> np.ndarray:
    """Score >= threshold -> 1 (fake), else 0 (real)."""
    return (y_score >= threshold).astype(np.int64)


# --------------------------------------------------------------------------- #
# confusion matrix
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ConfusionMatrix:
    """Counts, frozen so a recorded matrix cannot be edited after the fact."""

    tn: int
    fp: int
    fn: int
    tp: int

    @property
    def total(self) -> int:
        return self.tn + self.fp + self.fn + self.tp

    @property
    def predicted_fake(self) -> int:
        return self.tp + self.fp

    @property
    def predicted_real(self) -> int:
        return self.tn + self.fn

    @property
    def actual_fake(self) -> int:
        return self.tp + self.fn

    @property
    def actual_real(self) -> int:
        return self.tn + self.fp

    def to_dict(self) -> dict[str, int]:
        d = asdict(self)
        d["total"] = self.total
        return d

    def as_rows(self) -> list[list[int]]:
        """[[tn, fp], [fn, tp]] — row = actual, col = predicted.

        The conventional layout, with real first because real is label 0.
        """
        return [[self.tn, self.fp], [self.fn, self.tp]]


def confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    pos_label: int = POS_LABEL,
) -> ConfusionMatrix:
    """Count TP/FP/FN/TN.

    NOTE: takes hard predictions (0/1), not scores — the matrix is about
    decisions. Thresholding a score is a separate, explicit step.
    """
    t = np.asarray(y_true, dtype=np.int64).ravel()
    p = np.asarray(y_pred, dtype=np.int64).ravel()
    if t.size == 0:
        raise MetricsError("cannot build a confusion matrix from no samples")
    if t.size != p.size:
        raise MetricsError(
            f"y_true has {t.size} entries but y_pred has {p.size}"
        )
    if not np.isin(t, (0, 1)).all() or not np.isin(p, (0, 1)).all():
        raise MetricsError("y_true and y_pred must contain only 0 and 1")

    pos = np.int64(pos_label)
    neg = np.int64(1 - pos_label)
    return ConfusionMatrix(
        tn=int(np.sum((t == neg) & (p == neg))),
        fp=int(np.sum((t == neg) & (p == pos))),
        fn=int(np.sum((t == pos) & (p == neg))),
        tp=int(np.sum((t == pos) & (p == pos))),
    )


# --------------------------------------------------------------------------- #
# the four headline numbers
# --------------------------------------------------------------------------- #
def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """(TP + TN) / all — overall fraction correct."""
    cm = confusion_matrix(y_true, y_pred)
    return (cm.tp + cm.tn) / cm.total


def precision(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    pos_label: int = POS_LABEL,
) -> float:
    """TP / (TP + FP) — of the times it said fake, how often it was right.

    Undefined (returns 0.0) when the model never predicted the positive class.
    """
    cm = confusion_matrix(y_true, y_pred, pos_label=pos_label)
    denom = cm.predicted_fake
    return cm.tp / denom if denom else 0.0


def recall(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    pos_label: int = POS_LABEL,
) -> float:
    """TP / (TP + FN) — of the actual fakes, how many were caught.

    Undefined (returns 0.0) when there are no positive samples at all.
    """
    cm = confusion_matrix(y_true, y_pred, pos_label=pos_label)
    denom = cm.actual_fake
    return cm.tp / denom if denom else 0.0


def f1(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    pos_label: int = POS_LABEL,
) -> float:
    """Harmonic mean of precision and recall.

    Returns 0.0 when either is 0.0 — the harmonic mean of anything with a
    zero is zero, which is correct: a model that catches nothing has no F1.
    """
    p = precision(y_true, y_pred, pos_label=pos_label)
    r = recall(y_true, y_pred, pos_label=pos_label)
    denom = p + r
    return 2.0 * p * r / denom if denom else 0.0


# --------------------------------------------------------------------------- #
# threshold sweep -> ROC
# --------------------------------------------------------------------------- #
def roc_curve(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    pos_label: int = POS_LABEL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """False-positive rate, true-positive rate, and the thresholds used.

    Sweeps every distinct score as a threshold, highest first (so the first
    point is "predict nothing positive" = (0, 0) and the last is "predict
    everything positive" = (1, 1)).

    Returns three equal-length arrays. `thresholds[0]` is set to `inf` because
    at that operating point nothing is predicted positive — there is no real
    threshold, and using `max(score)` would wrongly exclude the top sample.
    """
    t, s = _as_arrays(y_true, y_score)
    pos = np.int64(pos_label)

    # sort scores descending, keeping their labels aligned
    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    t_sorted = t[order]

    n_pos = int(np.sum(t == pos))
    n_neg = int(t.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise MetricsError(
            f"ROC needs both classes: {n_pos} positive, {n_neg} negative"
        )

    tp_cum = np.cumsum(t_sorted == pos)
    fp_cum = np.cumsum(t_sorted != pos)

    # keep only the LAST index of each tied score block — a threshold sits
    # between distinct values, so every tie must be included together
    distinct = np.r_[np.diff(s_sorted) != 0, True]

    tpr = np.r_[0.0, tp_cum[distinct] / n_pos]
    fpr = np.r_[0.0, fp_cum[distinct] / n_neg]
    thresholds = np.r_[np.inf, s_sorted[distinct]]
    return fpr, tpr, thresholds


def roc_auc(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    pos_label: int = POS_LABEL,
) -> float:
    """Area under the ROC curve, via the rank formula (ties averaged).

    Equivalent to trapezoidal integration of `roc_curve`, but exact for ties
    and immune to how coarsely the curve is sampled.
    """
    t, s = _as_arrays(y_true, y_score)
    pos = np.int64(pos_label)

    n_pos = int(np.sum(t == pos))
    n_neg = int(t.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise MetricsError(
            f"ROC-AUC needs both classes: {n_pos} positive, {n_neg} negative"
        )

    # average ranks, 1-based
    order = np.argsort(s, kind="stable")
    ranks = np.empty(t.size, dtype=np.float64)
    ranks[order] = np.arange(1, t.size + 1, dtype=np.float64)

    # collapse runs of equal scores to their mean rank
    s_sorted = s[order]
    i = 0
    while i < t.size:
        j = i
        while j + 1 < t.size and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            mean_rank = ranks[order[i:j + 1]].mean()
            ranks[order[i:j + 1]] = mean_rank
        i = j + 1

    rank_sum_pos = float(ranks[t == pos].sum())
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    # guard against float drift pushing a perfect score to 1.0000000002
    return float(min(1.0, max(0.0, auc)))


# --------------------------------------------------------------------------- #
# the whole report
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MetricsReport:
    """Everything we claim about a model's predictions, in one object.

    Frozen: once recorded into an evidence chain or a model card, it cannot
    be quietly altered.
    """

    n_samples: int
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    tn: int
    fp: int
    fn: int
    tp: int
    # records any metric that had to fall back to 0.0 for zero division
    zero_division: tuple[str, ...] = field(default_factory=tuple)

    @property
    def matrix(self) -> ConfusionMatrix:
        return ConfusionMatrix(tn=self.tn, fp=self.fp, fn=self.fn, tp=self.tp)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["zero_division"] = list(self.zero_division)
        d["confusion_matrix"] = self.matrix.to_dict()
        d["labels"] = {"0": "real", "1": "fake"}
        return d

    def pretty(self) -> str:
        """Human-readable block — what goes in tests.txt / a model card."""
        m = self.matrix
        lines = [
            f"samples      : {self.n_samples}",
            f"threshold    : {self.threshold:.4f}",
            f"accuracy     : {self.accuracy:.4f}",
            f"precision    : {self.precision:.4f}",
            f"recall       : {self.recall:.4f}",
            f"f1           : {self.f1:.4f}",
            f"roc_auc      : {self.roc_auc:.4f}",
            "",
            "confusion matrix (rows = actual, cols = predicted)",
            "                 pred_real  pred_fake",
            f"  actual_real      {m.tn:>6}    {m.fp:>6}",
            f"  actual_fake      {m.fn:>6}    {m.tp:>6}",
        ]
        if self.zero_division:
            lines += ["",
                      "note: zero-division fallback used for: "
                      + ", ".join(self.zero_division)]
        return "\n".join(lines)


def classification_report(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    threshold: float = 0.5,
    pos_label: int = POS_LABEL,
) -> MetricsReport:
    """Score -> threshold -> predictions -> every metric above.

    This is the one function the evaluation script calls.

    Note the two-step structure: `y_score` (a probability) becomes `y_pred`
    (a decision) only here, at an explicit threshold. Reporting metrics at a
    threshold we chose, rather than the default 0.5, is exactly what task
    1.4.4 (threshold calibration) will later justify.
    """
    t, s = _as_arrays(y_true, y_score)
    pred = _threshold_to_pred(s, threshold)
    cm = confusion_matrix(t, pred, pos_label=pos_label)

    p = precision(t, pred, pos_label=pos_label)
    r = recall(t, pred, pos_label=pos_label)

    # Record exactly which denominator was zero. Precision divides by the
    # number of fake predictions; recall by the number of actual fakes; F1
    # by (precision + recall). Each is independently checkable below.
    #
    # Note: the recall branch is unreachable THROUGH THIS FUNCTION, because
    # roc_auc below raises unless both classes are present — if there are no
    # actual fakes, roc_auc fails first. It stays because recall() is also
    # called directly, where the case is real. Keeping the check here means
    # the flag stays correct if that ordering ever changes.
    zero: list[str] = []
    if cm.predicted_fake == 0:
        zero.append("precision")
    if cm.actual_fake == 0:
        zero.append("recall")
    if p + r == 0.0:
        zero.append("f1")

    return MetricsReport(
        n_samples=int(t.size),
        threshold=float(threshold),
        accuracy=accuracy(t, pred),
        precision=p,
        recall=r,
        f1=f1(t, pred, pos_label=pos_label),
        roc_auc=roc_auc(t, s, pos_label=pos_label),
        tn=cm.tn,
        fp=cm.fp,
        fn=cm.fn,
        tp=cm.tp,
        zero_division=tuple(zero),
    )
