"""
backend/pipeline/infer.py — Phase P1.3, Tasks 1.3.1 / 1.3.2 / 1.3.3

WHAT: turn ONE 299x299 face crop into a single number — P(fake), the model's
      estimate that this face has been manipulated.

WHY:  frames are the unit of work (P1.1), faces are the unit of *evidence*
      (P1.2, +17 pts over full frames), and this is where they become a
      prediction. Everything downstream (P1.4 aggregation, P1.7 report) consumes
      the numbers produced here.

LABELS
    index 0 = "real"   index 1 = "fake"
    predict_crop() returns probs[1] — the probability of FAKE. That is the
    convention used everywhere in DeepTrace, and it is pinned by a unit test.

PREPROCESSING CONTRACT (train/serve parity — read this before changing anything)
    The model was fine-tuned from timm's `legacy_xception` ImageNet weights,
    whose published config specifies mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5).
    Inference MUST apply the identical transform, or the numbers are garbage —
    this is the classic train/serve skew bug. `preprocess_crop()` is the single
    place that defines it, and the training script imports the same constants.

HONESTY
    A score is the model's opinion given what it learned from its training
    data. It is evidence, not proof, and it never guarantees a video is real
    or fake. See docs/model-card.md.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import timm

# --------------------------------------------------------------------------- #
# Contract constants — shared with the training script
# --------------------------------------------------------------------------- #
MODEL_NAME = "legacy_xception"   # timm id == original Chollet 2017 Xception
INPUT_SIZE = 299                 # Xception's fixed input (also faces.py output)
NORMALIZE_MEAN = (0.5, 0.5, 0.5)  # from timm's published pretrained cfg
NORMALIZE_STD = (0.5, 0.5, 0.5)
LABELS = ("real", "fake")         # index 0 -> real, index 1 -> fake
META_KEY = "deeptrace_meta"       # where we stash training provenance


class UntrainedModelError(RuntimeError):
    """A checkpoint with no DeepTrace training provenance was refused.

    We raise rather than silently returning numbers, because a randomly
    initialised head produces confident-looking probabilities that mean
    nothing — and reporting those as detections would violate the project's
    no-invented-numbers rule.
    """


# --------------------------------------------------------------------------- #
# Provenance — "where did this checkpoint come from?"
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Provenance:
    """Training facts recorded INTO the checkpoint at save time.

    Frozen (immutable) so a loaded provenance can never be edited after the
    fact — a model card that can be quietly rewritten is not evidence.
    """

    dataset: str = ""
    trained_at: str = ""
    epochs: int = 0
    val_accuracy: float | None = None
    val_auc: float | None = None
    train_samples: int = 0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Provenance":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        # Ignore unknown keys so an older/newer checkpoint still loads.
        return cls(**{k: v for k, v in d.items() if k in known})

    @property
    def is_complete(self) -> bool:
        """A usable provenance names the dataset and when it was trained."""
        return bool(self.dataset) and bool(self.trained_at)


# --------------------------------------------------------------------------- #
# Task 1.3.1 — crop -> model-ready tensor
# --------------------------------------------------------------------------- #
def preprocess_crop(crop: np.ndarray, input_size: int = INPUT_SIZE) -> np.ndarray:
    """BGR HxWx3 uint8  ->  RGB CHW float32, normalised. Shape (3, S, S).

    Steps, in order:
      1. validate it is actually an image
      2. resize to the model's input size if it is not already that size
      3. BGR -> RGB  (OpenCV reads BGR; the model expects RGB)
      4. HWC -> CHW  (PyTorch wants channels first)
      5. scale to [0,1] then normalise with the training mean/std
    """
    if crop is None or getattr(crop, "size", 0) == 0:
        raise ValueError("cannot preprocess an empty crop")
    if crop.ndim != 3 or crop.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 colour image, got shape {crop.shape}")

    h, w = crop.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"invalid crop dimensions: {crop.shape}")

    if (h, w) != (input_size, input_size):
        interp = cv2.INTER_AREA if h > input_size else cv2.INTER_LINEAR
        crop = cv2.resize(crop, (input_size, input_size), interpolation=interp)

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    chw = rgb.astype(np.float32) / 255.0                   # HWC, [0,1]
    chw = np.ascontiguousarray(chw.transpose(2, 0, 1))     # -> CHW
    mean = np.asarray(NORMALIZE_MEAN, np.float32).reshape(3, 1, 1)
    std = np.asarray(NORMALIZE_STD, np.float32).reshape(3, 1, 1)
    chw = (chw - mean) / std
    return chw


# --------------------------------------------------------------------------- #
# Task 1.3.2 — build / load the model
# --------------------------------------------------------------------------- #
def build_model(num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    """Xception with a `num_classes` head.

    `pretrained=True` pulls ImageNet `tf_in1k` weights (used at TRAIN time).
    Tests and local inference use `pretrained=False` to avoid a network call.
    """
    return timm.create_model(MODEL_NAME, num_classes=num_classes, pretrained=pretrained)


def _read_checkpoint(path: Path) -> dict[str, Any]:
    """Load a .pt/.pth and return it as a dict.

    We accept two shapes:
      - our own format:  {"model_state_dict": ..., META_KEY: {...}}
      - a bare state_dict (no provenance) — treated as untrained/unknown
    """
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # weights_only=True rejects anything with custom classes; retry
        # explicitly so the error message we surface is the real one.
        obj = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(obj, dict) and "model_state_dict" in obj:
        return obj
    if isinstance(obj, dict):
        # Looks like a raw state_dict: tensor keys, no metadata.
        return {"model_state_dict": obj}
    raise ValueError(f"unsupported checkpoint format in {path}")


class FramePredictor:
    """Runs the classifier on face crops and returns P(fake).

    Construct via `from_checkpoint()` (real weights) or `random()` (explicitly
    untrained — plumbing tests only).
    """

    def __init__(
        self,
        model: nn.Module,
        provenance: Provenance | None,
        device: str | torch.device | None = None,
        *,
        allow_untrained: bool = False,
    ):
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device).eval()
        self.provenance = provenance
        self.allow_untrained = allow_untrained

    # --------------------------- construction ---------------------------- #
    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
        *,
        allow_untrained: bool = False,
    ) -> "FramePredictor":
        """Load DeepTrace weights. Refuses unknown-provenance files by default."""
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {path}\n"
                f"Train one on Kaggle (plan P2.1) or pass allow_untrained=True "
                f"for a plumbing-only test."
            )

        payload = _read_checkpoint(path)
        state = payload["model_state_dict"]

        raw_meta = payload.get(META_KEY)
        provenance = Provenance.from_dict(raw_meta) if isinstance(raw_meta, dict) else None

        # ---- the honesty gate ------------------------------------------- #
        if (provenance is None or not provenance.is_complete) and not allow_untrained:
            raise UntrainedModelError(
                f"Checkpoint {path.name} has no DeepTrace training provenance "
                f"({META_KEY} missing or incomplete), so we cannot say what it "
                f"was trained on. Refusing to produce scores from it.\n"
                f"  - If this is YOUR trained checkpoint, it was saved without "
                f"provenance — re-save it including '{META_KEY}'.\n"
                f"  - If you only want to test the plumbing, pass "
                f"allow_untrained=True and label the output as untrained."
            )

        model = build_model(num_classes=len(LABELS), pretrained=False)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError(
                f"Checkpoint has {len(unexpected)} unexpected keys "
                f"(first: {unexpected[0]}) — wrong architecture?"
            )
        if missing:
            raise ValueError(
                f"Checkpoint is missing {len(missing)} keys "
                f"(first: {missing[0]}) — wrong architecture or truncated file?"
            )

        return cls(model, provenance, device, allow_untrained=allow_untrained)

    @classmethod
    def random(cls, device: str | torch.device | None = None) -> "FramePredictor":
        """An explicitly UNTRAINED predictor for plumbing tests only.

        Its outputs are not detections and must never be reported as such.
        """
        return cls(build_model(num_classes=len(LABELS), pretrained=False),
                   None, device, allow_untrained=True)

    # ----------------------------- properties ---------------------------- #
    @property
    def is_trained(self) -> bool:
        return self.provenance is not None and self.provenance.is_complete

    @property
    def warning(self) -> str:
        """Non-empty string when scores must not be presented as detections."""
        if self.is_trained:
            return ""
        return (
            "MODEL IS NOT TRAINED — outputs are random and are NOT detections. "
            "Plumbing test only."
        )

    # ------------------------------ inference ---------------------------- #
    def _check_allowed(self) -> None:
        if not self.is_trained and not self.allow_untrained:
            raise UntrainedModelError(self.warning)

    @torch.no_grad()
    def predict_logits(self, crop: np.ndarray) -> np.ndarray:
        """Raw logits for one crop, shape (2,). Order matches LABELS."""
        self._check_allowed()
        tensor = preprocess_crop(crop)[None, ...]          # add batch dim
        tensor = torch.from_numpy(tensor).to(self.device)
        out = self.model(tensor)
        return out.squeeze(0).detach().cpu().numpy()

    @torch.no_grad()
    def predict_crop(self, crop: np.ndarray) -> float:
        """P(fake) for one 299x299 face crop — a float in [0, 1].

        Task 1.3.1: face crop -> probability.
        """
        logits = self.predict_logits(crop)
        probs = _softmax(logits)
        return float(probs[1])           # index 1 == "fake" (see LABELS)

    @torch.no_grad()
    def predict_batch(self, crops: list[np.ndarray]) -> list[float]:
        """P(fake) for many crops — task 1.3.3, batch inference over a video's frames."""
        self._check_allowed()
        if not crops:
            return []

        batch = np.stack([preprocess_crop(c) for c in crops])
        tensor = torch.from_numpy(batch).to(self.device)
        out = self.model(tensor).detach().cpu().numpy()
        probs = _softmax_rows(out)
        return [float(p) for p in probs[:, 1]]             # column 1 == "fake"


# --------------------------------------------------------------------------- #
# Numerics helpers
# --------------------------------------------------------------------------- #
def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over a 1-D array."""
    shifted = logits - logits.max()
    e = np.exp(shifted)
    return e / e.sum()


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax for a (N, C) array."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def load_predictor(checkpoint_path: str | Path | None, **kwargs: Any) -> FramePredictor:
    """Convenience wrapper used by the CLI and (later) the FastAPI service.

    Passing None returns an explicitly-untrained predictor so the pipeline can
    be exercised end-to-end before P2.1 produces real weights.
    """
    if checkpoint_path is None:
        return FramePredictor.random()
    return FramePredictor.from_checkpoint(checkpoint_path, **kwargs)


# the B6 checkpoint (P2.1). models/ is gitignored, so a fresh clone does
# not have it - see default_checkpoint() for the fallback behaviour.
TRAINED_CHECKPOINT = Path(__file__).resolve().parents[2] / "models" / "deeptrace_xception_v1.pt"


def default_checkpoint() -> Path | None:
    """The checkpoint the running system should use, or None if there isn't one.

    P1.6 shipped with `load_predictor(None)` - random weights, loudly
    labelled UNTRAINED - because V1's job was to prove the plumbing.
    P2.1/B6 produced real weights, so the default now prefers them.

    ORDER OF PRECEDENCE (explicit beats implicit, so an experiment can
    always override the shipped model without editing code):
      1. $DEEPTRACE_CHECKPOINT - if set, use exactly that path; if it is
         missing or unloadable that is a CONFIG ERROR and raises, rather
         than silently falling back to a model nobody chose
      2. models/deeptrace_xception_v1.pt - the trained B6 checkpoint
      3. None - an explicitly UNTRAINED predictor, so the pipeline still
         runs on a machine that never downloaded the weights (the
         honesty gate then forces the UNTRAINED warning onto every
         result, which is the correct thing to show)

    Never returns a path that does not exist: a typo'd path here would
    become a failed scan on every upload.
    """
    env = os.environ.get("DEEPTRACE_CHECKPOINT")
    if env:
        p = Path(env)
        if not p.exists():
            raise FileNotFoundError(
                f"DEEPTRACE_CHECKPOINT points at {p!s}, which does not exist. "
                "Unset it to fall back to models/deeptrace_xception_v1.pt."
            )
        return p
    if TRAINED_CHECKPOINT.exists():
        return TRAINED_CHECKPOINT
    return None


def describe_predictor(predictor: "FramePredictor") -> str:
    """One human line for logs/progress: which model is actually scoring."""
    if predictor.is_trained:
        prov = predictor.provenance
        return (
            f"trained checkpoint (dataset={prov.dataset!r}, "
            f"trained_at={prov.trained_at})"
        )
    return "UNTRAINED random weights - scores are NOT detections"
