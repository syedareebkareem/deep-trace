"""
backend/pipeline/aggregate.py — Phase P1.4, Tasks 1.4.1 / 1.4.2 / 1.4.3

WHAT: turn a LIST of per-frame P(fake) numbers into ONE verdict for the video.

WHY:  the product answers a *video* question ("is this video manipulated?"),
      not a frame question ("was frame 47 manipulated?"). How we collapse
      20-30 frame scores into one number is a design decision with real
      consequences — get it wrong and a single bad frame decides the answer.

WHY MEAN ALONE IS FRAGILE (Gate P1.4 explanation)
    Suppose a real video gives frame scores:
        [0.10, 0.12, 0.11, 0.09, 0.95]
    The last frame is an outlier: a motion-blurred face, a profile view, or
    a background bystander that YuNet picked up. One spurious frame drags the
    mean from 0.105 up to 0.274 — a 2.6x jump caused by ONE frame.
    The median (0.11) is untouched, because it only cares about *which value
    sits in the middle*, not how extreme the extremes are.

    So we do not rely on one statistic:
      - median   -> robust baseline, ignores outliers
      - top-k    -> deliberately looks at the WORST frames (a manipulation
                    often only appears in some frames, so we want the
                    suspicious ones to be able to pull the score up)
      - mean     -> sensitive, reported alongside for transparency

    The verdict is computed from a chosen aggregate, and the threshold is
    documented — never hidden.

THRESHOLDS ARE PROVISIONAL UNTIL TASK 1.4.4
    The constants below are starting points, chosen to be conservative
    (they favour "Inconclusive" over a wrong confident call). Task 1.4.4 is
    a HAND CALIBRATION task: run the test-kit videos, record where real and
    fake scores actually land, then revise these numbers and write down why.
    Until that is done, no accuracy claim may be made from them.

HONESTY
    verdict == "Likely Authentic" does NOT mean "proven real". It means
    "the model did not find evidence above our threshold". See docs/.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

# --------------------------------------------------------------------------- #
# Verdict vocabulary (three tiers, fixed strings — the API contract)
# --------------------------------------------------------------------------- #
VERDICT_MANIPULATED = "Manipulated"
VERDICT_INCONCLUSIVE = "Inconclusive"
VERDICT_LIKELY_AUTHENTIC = "Likely Authentic"

VERDICTS = (VERDICT_MANIPULATED, VERDICT_INCONCLUSIVE, VERDICT_LIKELY_AUTHENTIC)

# --- provisional thresholds (see module docstring) -------------------------- #
# score >= HIGH  -> Manipulated
# score <= LOW   -> Likely Authentic
# otherwise      -> Inconclusive
DEFAULT_HIGH = 0.70
DEFAULT_LOW = 0.40

# top-k default: how many of the worst frames feed the aggregate.
DEFAULT_TOP_K = 5

# fraction of frames that count as "suspicious" by rank (top decile)
DEFAULT_DECILE_FRACTION = 0.10

AGGREGATION_METHODS = ("mean", "median", "topk", "top_decile")


class EmptyScoreError(ValueError):
    """Raised when there are no frame scores to aggregate.

    An explicit error, never a ZeroDivisionError or a silent 0.0 — see test T2.
    """


# --------------------------------------------------------------------------- #
# Task 1.4.1 — aggregation statistics
# --------------------------------------------------------------------------- #
def _as_array(scores: Sequence[float]) -> np.ndarray:
    """Validate + convert to a 1-D float array. Raises EmptyScoreError."""
    if scores is None:
        raise EmptyScoreError("no frame scores to aggregate (scores is None)")
    arr = np.asarray(list(scores), dtype=np.float64)
    if arr.size == 0:
        raise EmptyScoreError("no frame scores to aggregate (empty list)")
    if arr.ndim != 1:
        raise EmptyScoreError(f"expected 1-D scores, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("frame scores contain NaN or inf")
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError(
            f"frame scores must be probabilities in [0, 1]; "
            f"got min={arr.min():.4f} max={arr.max():.4f}"
        )
    return arr


def aggregate_mean(scores: Sequence[float]) -> float:
    """Arithmetic mean. Sensitive to outliers — see module docstring."""
    return float(_as_array(scores).mean())


def aggregate_median(scores: Sequence[float]) -> float:
    """Median. Robust: a single extreme frame cannot move it much."""
    return float(np.median(_as_array(scores)))


def aggregate_topk(scores: Sequence[float], k: int = DEFAULT_TOP_K) -> float:
    """Mean of the k HIGHEST scores (the most suspicious frames).

    Rationale: many manipulations are not visible in every frame (occlusion,
    pose change, compression). Averaging everything lets the clean frames
    dilute the evidence; averaging the worst k does not.

    If k >= len(scores) this equals the plain mean (documented behaviour,
    not an error) so callers never have to special-case short videos.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    arr = _as_array(scores)
    kk = min(k, arr.size)
    # np.partition puts the kk largest in the last kk slots, unsorted.
    worst = np.partition(arr, arr.size - kk)[-kk:]
    return float(worst.mean())


def aggregate_top_decile(scores: Sequence[float]) -> float:
    """Mean of the top 10% of scores (rounded up to at least 1 frame)."""
    arr = _as_array(scores)
    kk = max(1, int(np.ceil(arr.size * DEFAULT_DECILE_FRACTION)))
    return aggregate_topk(arr, kk)


def aggregate(scores: Sequence[float], method: str = "mean",
              k: int = DEFAULT_TOP_K) -> float:
    """Dispatch to a named aggregation method (validated)."""
    if method == "mean":
        return aggregate_mean(scores)
    if method == "median":
        return aggregate_median(scores)
    if method == "topk":
        return aggregate_topk(scores, k)
    if method == "top_decile":
        return aggregate_top_decile(scores)
    raise ValueError(
        f"unknown aggregation method {method!r}; "
        f"expected one of {AGGREGATION_METHODS}"
    )


# --------------------------------------------------------------------------- #
# Task 1.4.2 — three-tier verdict
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Thresholds:
    """Documented cutoffs. Frozen so a verdict's inputs can't drift mid-run."""

    low: float = DEFAULT_LOW
    high: float = DEFAULT_HIGH

    def __post_init__(self) -> None:
        if not (0.0 <= self.low < self.high <= 1.0):
            raise ValueError(
                f"need 0 <= low < high <= 1, got low={self.low} high={self.high}"
            )

    @property
    def is_provisional(self) -> bool:
        """True until task 1.4.4 calibration is recorded in docs/."""
        return (self.low, self.high) == (DEFAULT_LOW, DEFAULT_HIGH)

    def to_dict(self) -> dict[str, Any]:
        return {"low": self.low, "high": self.high,
                "provisional": self.is_provisional}


def verdict_from_score(score: float,
                       thresholds: Thresholds | None = None) -> str:
    """Map one video-level score to one of three verdicts.

        score >= high -> Manipulated
        score <= low  -> Likely Authentic
        otherwise     -> Inconclusive
    """
    th = thresholds or Thresholds()
    if not np.isfinite(score):
        raise ValueError(f"video score is not finite: {score}")
    if score >= th.high:
        return VERDICT_MANIPULATED
    if score <= th.low:
        return VERDICT_LIKELY_AUTHENTIC
    return VERDICT_INCONCLUSIVE


# --------------------------------------------------------------------------- #
# Task 1.4.3 — suspicious-frame identification
# --------------------------------------------------------------------------- #
def suspicious_frames(
    scores: Sequence[float],
    thresholds: Thresholds | None = None,
    decile_fraction: float = DEFAULT_DECILE_FRACTION,
) -> list[dict[str, Any]]:
    """Frames worth a human's attention, highest score first.

    A frame is flagged if EITHER:
      (a) its score >= threshold.high  ("above cutoff"), or
      (b) it is in the top `decile_fraction` of scores by rank
          ("top decile") — this catches a frame that is suspicious *relative
          to the rest of this video* even when the absolute score is low.

    Each entry records WHICH rule fired, so the report can explain itself.
    Indices refer to positions in the input `scores` list.
    """
    th = thresholds or Thresholds()
    arr = _as_array(scores)
    n = arr.size
    if not (0.0 < decile_fraction <= 1.0):
        raise ValueError(f"decile_fraction must be in (0, 1], got {decile_fraction}")

    # rank cut: the top ceil(n*fraction) positions by value
    n_by_rank = max(1, int(np.ceil(n * decile_fraction)))
    # argsort ascending -> last entries are highest; take from the end
    order = np.argsort(arr, kind="stable")   # stable => deterministic ties
    rank_cut_idx = set(int(i) for i in order[-n_by_rank:])

    flagged: list[dict[str, Any]] = []
    for i, s in enumerate(arr):
        above = bool(s >= th.high)
        in_decile = i in rank_cut_idx
        if not (above or in_decile):
            continue
        reasons = []
        if above:
            # .4f, NOT .3f: every other surface prints scores to 4
            # decimals (the UI's frame list, the PDF's P(fake) column), so
            # 3 decimals made a row contradict itself — "Frame #14 0.9999"
            # sat above a reason reading "score 1.000". A forensic report
            # must not appear to disagree with itself.
            reasons.append(f"score {s:.4f} >= high threshold {th.high:.2f}")
        if in_decile:
            reasons.append(f"top {decile_fraction:.0%} of this video's frames")
        flagged.append({
            "frame_index": i,
            "score": float(s),
            "above_threshold": above,
            "in_top_decile": in_decile,
            "reason": "; ".join(reasons),
        })

    flagged.sort(key=lambda d: (-d["score"], d["frame_index"]))  # deterministic
    return flagged


# --------------------------------------------------------------------------- #
# The analysis result
# --------------------------------------------------------------------------- #
@dataclass
class AnalysisResult:
    """Everything `analyze_video` returns (Gate P1.4 shape)."""

    verdict: str
    video_score: float
    frame_scores: list[float]
    suspicious_frames: list[dict[str, Any]]
    method: str = "mean"
    thresholds: dict[str, Any] = field(default_factory=lambda: Thresholds().to_dict())
    n_frames_scored: int = 0
    n_frames_no_face: int = 0
    warning: str = ""
    per_method: dict[str, float] = field(default_factory=dict)
    video_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "video_score": round(self.video_score, 6),
            "frame_scores": [round(s, 6) for s in self.frame_scores],
            "suspicious_frames": self.suspicious_frames,
            "method": self.method,
            "thresholds": self.thresholds,
            "n_frames_scored": self.n_frames_scored,
            "n_frames_no_face": self.n_frames_no_face,
            "warning": self.warning,
            "per_method": {k: round(v, 6) for k, v in self.per_method.items()},
            "video_path": self.video_path,
        }


def analyze_scores(
    scores: Sequence[float],
    *,
    method: str = "mean",
    k: int = DEFAULT_TOP_K,
    thresholds: Thresholds | None = None,
    no_face_count: int = 0,
    warning: str = "",
    video_path: str = "",
) -> AnalysisResult:
    """Pure aggregation: frame scores in -> verdict out. No I/O, no model.

    Kept separate from `analyze_video` so the math can be unit-tested
    without touching disk (and tested FAST).
    """
    th = thresholds or Thresholds()
    arr = _as_array(scores)          # raises EmptyScoreError on empty

    video_score = aggregate(arr, method=method, k=k)
    verdict = verdict_from_score(video_score, th)

    # report every method so the UI (and we) can see how much they disagree —
    # a big gap between mean and median IS the "outlier frames" story.
    per_method = {
        "mean": aggregate_mean(arr),
        "median": aggregate_median(arr),
        "topk": aggregate_topk(arr, k),
        "top_decile": aggregate_top_decile(arr),
    }

    return AnalysisResult(
        verdict=verdict,
        video_score=float(video_score),
        frame_scores=[float(s) for s in arr],
        suspicious_frames=suspicious_frames(arr, th),
        method=method,
        thresholds=th.to_dict(),
        n_frames_scored=int(arr.size),
        n_frames_no_face=int(no_face_count),
        warning=warning,
        per_method=per_method,
        video_path=str(video_path),
    )


# --------------------------------------------------------------------------- #
# Task 1.4 — the one-call pipeline (Gate P1.4)
# --------------------------------------------------------------------------- #
def analyze_video(
    video_path: str | Path,
    *,
    predictor: Any | None = None,
    cropper: Any | None = None,
    sample_every: int = 15,
    method: str = "mean",
    k: int = DEFAULT_TOP_K,
    thresholds: Thresholds | None = None,
    workdir: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> AnalysisResult:
    """Video path -> {verdict, video_score, frame_scores, suspicious_frames}.

    Wires the three prior phases together:
      P1.1 extract_frames   -> sampled frames
      P1.2 FaceCropper      -> 299x299 face crops (frames w/o a face are
                               COUNTED, never silently dropped)
      P1.3 FramePredictor   -> P(fake) per crop
      P1.4 (this module)    -> aggregate + verdict

    `predictor=None` loads the DEFAULT predictor (P2.1/B6's trained
    checkpoint when it exists, otherwise an explicitly UNTRAINED one —
    see infer.default_checkpoint()). A trained result carries an empty
    `warning`; an untrained one carries a non-empty `warning` that
    callers must surface. Scores from an untrained model are not
    detections.
    """
    from .infer import default_checkpoint, describe_predictor, load_predictor
    from .faces import FaceCropper
    from extract_frames import extract_frames

    def say(msg: str) -> None:
        if progress is not None:
            progress(msg)

    if cropper is None:
        cropper = FaceCropper()
    if predictor is None:
        predictor = load_predictor(default_checkpoint())
        say(f"model: {describe_predictor(predictor)}")

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    # --- P1.1: frames ----------------------------------------------------- #
    if workdir is None:
        import tempfile
        workdir = Path(tempfile.mkdtemp(prefix="deeptrace_"))
    workdir = Path(workdir)
    say(f"extracting frames (every {sample_every})...")
    frame_paths = extract_frames(video_path, workdir / "frames",
                                 sample_every=sample_every)

    # --- P1.2 + P1.3: face -> score --------------------------------------- #
    scores: list[float] = []
    no_face = 0
    for i, fp in enumerate(frame_paths):
        frame = _read_image(fp)
        result = cropper.process(frame, frame_index=i)
        if result.status != "ok" or result.crop is None:
            no_face += 1
            continue
        scores.append(predictor.predict_crop(result.crop))
        if (i + 1) % 10 == 0:
            say(f"scored {i + 1}/{len(frame_paths)} frames")

    if not scores:
        raise EmptyScoreError(
            f"No face could be detected in any of the {len(frame_paths)} "
            f"sampled frames of {video_path.name}, so there is nothing to "
            f"aggregate. Try a lower --sample_every, or check that the video "
            f"actually contains a face."
        )

    # --- P1.4: aggregate --------------------------------------------------- #
    say(f"aggregating {len(scores)} frame scores ({method})...")
    result = analyze_scores(
        scores,
        method=method, k=k, thresholds=thresholds,
        no_face_count=no_face,
        warning=predictor.warning,
        video_path=str(video_path),
    )
    return result


def _read_image(path: Path) -> np.ndarray:
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        raise IOError(f"could not read extracted frame: {path}")
    return img
