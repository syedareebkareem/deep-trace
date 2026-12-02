"""
tests/test_infer.py — Phase P1.3, Task 1.3.4 (unit tests for inference)

WHAT: pins the behaviour of backend/pipeline/infer.py.

WHY:  inference is where a subtle bug becomes a wrong verdict. The three
      contracts we cannot afford to break silently are:
        1. preprocessing (train/serve parity) — wrong normalisation = garbage
        2. label order — probs[1] must mean P(fake) everywhere
        3. the honesty gate — no provenance, no scores

Run: .venv\\Scripts\\python.exe -m pytest tests\\ -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.pipeline.infer import (  # noqa: E402
    INPUT_SIZE,
    LABELS,
    META_KEY,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    Provenance,
    UntrainedModelError,
    FramePredictor,
    _softmax,
    _softmax_rows,
    build_model,
    load_predictor,
    preprocess_crop,
)


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def crop() -> np.ndarray:
    """A valid 299x299 BGR uint8 image."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)


# --------------------------------------------------------------------------- #
# Task 1.3.1 — preprocessing
# --------------------------------------------------------------------------- #
class TestPreprocess:
    def test_output_shape_and_dtype(self, crop):
        out = preprocess_crop(crop)
        assert out.shape == (3, INPUT_SIZE, INPUT_SIZE)
        assert out.dtype == np.float32

    def test_input_unchanged(self, crop):
        before = crop.copy()
        preprocess_crop(crop)
        assert np.array_equal(crop, before), "preprocess must not mutate its input"

    def test_scales_to_0_1_before_normalising(self, crop):
        out = preprocess_crop(crop)
        # with mean=std=0.5, x in [0,1] maps to [-1, 1]
        assert out.min() >= -1.0 - 1e-6
        assert out.max() <= 1.0 + 1e-6

    def test_black_image_maps_to_minus_one(self):
        black = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), np.uint8)
        out = preprocess_crop(black)
        assert np.allclose(out, -1.0, atol=1e-6)

    def test_white_image_maps_to_plus_one(self):
        white = np.full((INPUT_SIZE, INPUT_SIZE, 3), 255, np.uint8)
        out = preprocess_crop(white)
        assert np.allclose(out, 1.0, atol=1e-6)

    def test_contract_constants_match_timm_cfg(self):
        # these values come from timm's published pretrained cfg for
        # legacy_xception; changing them silently breaks train/serve parity
        assert NORMALIZE_MEAN == (0.5, 0.5, 0.5)
        assert NORMALIZE_STD == (0.5, 0.5, 0.5)
        assert INPUT_SIZE == 299

    def test_resizes_non_square_input(self):
        rect = np.zeros((75, 100, 3), np.uint8)
        assert preprocess_crop(rect).shape == (3, INPUT_SIZE, INPUT_SIZE)

    def test_resizes_tiny_input(self):
        tiny = np.zeros((10, 10, 3), np.uint8)
        assert preprocess_crop(tiny).shape == (3, INPUT_SIZE, INPUT_SIZE)

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            preprocess_crop(np.array([]))

    def test_rejects_grayscale(self):
        gray = np.zeros((INPUT_SIZE, INPUT_SIZE), np.uint8)
        with pytest.raises(ValueError):
            preprocess_crop(gray)

    def test_rejects_wrong_channel_count(self):
        four = np.zeros((INPUT_SIZE, INPUT_SIZE, 4), np.uint8)
        with pytest.raises(ValueError):
            preprocess_crop(four)

    def test_rejects_zero_dim(self):
        bad = np.zeros((0, INPUT_SIZE, 3), np.uint8)
        with pytest.raises(ValueError):
            preprocess_crop(bad)

    def test_is_deterministic(self, crop):
        assert np.array_equal(preprocess_crop(crop), preprocess_crop(crop))


# --------------------------------------------------------------------------- #
# label order — the convention the whole app depends on
# --------------------------------------------------------------------------- #
class TestLabels:
    def test_labels_order(self):
        assert LABELS == ("real", "fake")

    def test_probability_is_finite_and_bounded(self, crop):
        p = FramePredictor.random().predict_crop(crop)
        assert np.isfinite(p)
        assert 0.0 <= p <= 1.0

    def test_batch_matches_single(self, crop):
        p = FramePredictor.random()
        single = p.predict_crop(crop)
        batch = p.predict_batch([crop])
        assert batch == pytest.approx([single], abs=1e-6)

    def test_batch_empty(self):
        assert FramePredictor.random().predict_batch([]) == []

    def test_logits_length_matches_labels(self, crop):
        logits = FramePredictor.random().predict_logits(crop)
        assert logits.shape == (len(LABELS),)


# --------------------------------------------------------------------------- #
# honesty gate — no provenance, no scores
# --------------------------------------------------------------------------- #
class TestHonestyGate:
    def test_random_predictor_warns(self):
        p = FramePredictor.random()
        assert not p.is_trained
        assert p.warning, "untrained predictor must carry a warning"

    def test_trained_predictor_has_no_warning(self):
        prov = Provenance(dataset="ff_c23", trained_at="2026-12-02")
        m = build_model(len(LABELS), pretrained=False)
        p = FramePredictor(m, prov)
        assert p.is_trained
        assert p.warning == ""

    def test_incomplete_provenance_is_not_trained(self):
        # dataset present but no timestamp -> incomplete
        p = FramePredictor(build_model(2), Provenance(dataset="ff_c23"))
        assert not p.is_trained

    def test_missing_dataset_is_not_trained(self):
        p = FramePredictor(build_model(2), Provenance(trained_at="2026-12-02"))
        assert not p.is_trained

    def test_untrained_predictor_refuses_to_score(self, crop):
        p = FramePredictor(build_model(2), None)   # allow_untrained=False
        with pytest.raises(UntrainedModelError):
            p.predict_crop(crop)

    def test_untrained_predictor_refuses_batch(self, crop):
        p = FramePredictor(build_model(2), None)
        with pytest.raises(UntrainedModelError):
            p.predict_batch([crop])

    def test_allow_untrained_overrides_gate(self, crop):
        p = FramePredictor(build_model(2), None, allow_untrained=True)
        assert 0.0 <= p.predict_crop(crop) <= 1.0
        assert p.warning, "even when allowed, it must still warn"


# --------------------------------------------------------------------------- #
# checkpoint round-trip (Task 1.3.2)
# --------------------------------------------------------------------------- #
class TestCheckpoint:
    def _save(self, tmp_path, meta=None, name="m.pt"):
        m = build_model(len(LABELS), pretrained=False)
        payload = {"model_state_dict": m.state_dict()}
        if meta is not None:
            payload[META_KEY] = meta
        path = tmp_path / name
        import torch

        torch.save(payload, path)
        return path

    def test_roundtrip_preserves_provenance(self, tmp_path):
        meta = Provenance(dataset="ff_c23", trained_at="2026-12-02",
                          epochs=1, val_accuracy=0.91).to_dict()
        p = FramePredictor.from_checkpoint(self._save(tmp_path, meta))
        assert p.is_trained
        assert p.provenance.dataset == "ff_c23"
        assert p.provenance.val_accuracy == pytest.approx(0.91)

    def test_refuses_checkpoint_without_provenance(self, tmp_path):
        with pytest.raises(UntrainedModelError):
            FramePredictor.from_checkpoint(self._save(tmp_path, meta=None))

    def test_refuses_incomplete_provenance(self, tmp_path):
        with pytest.raises(UntrainedModelError):
            FramePredictor.from_checkpoint(
                self._save(tmp_path, meta={"dataset": "ff_c23"}))

    def test_allow_untrained_accepts_bare_checkpoint(self, tmp_path):
        p = FramePredictor.from_checkpoint(
            self._save(tmp_path, meta=None), allow_untrained=True)
        assert not p.is_trained
        assert p.warning

    def test_missing_file_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            FramePredictor.from_checkpoint(tmp_path / "nope.pt")

    def test_output_is_reproducible_after_load(self, tmp_path, crop):
        meta = Provenance(dataset="ff_c23", trained_at="2026-12-02").to_dict()
        path = self._save(tmp_path, meta)
        a = FramePredictor.from_checkpoint(path).predict_crop(crop)
        b = FramePredictor.from_checkpoint(path).predict_crop(crop)
        assert a == pytest.approx(b, abs=1e-6), "same weights must give same score"

    def test_load_predictor_none_returns_untrained(self):
        p = load_predictor(None)
        assert not p.is_trained
        assert p.warning


# --------------------------------------------------------------------------- #
# numerics
# --------------------------------------------------------------------------- #
class TestSoftmax:
    def test_softmax_sums_to_one(self):
        s = _softmax(np.array([1.0, 2.0, 3.0]))
        assert s.sum() == pytest.approx(1.0)
        assert np.all(s > 0)

    def test_softmax_is_order_preserving(self):
        s = _softmax(np.array([0.0, 5.0]))
        assert s[1] > s[0]

    def test_softmax_handles_large_values(self):
        s = _softmax(np.array([1000.0, 1001.0]))
        assert np.all(np.isfinite(s))
        assert s.sum() == pytest.approx(1.0)

    def test_row_softmax(self):
        s = _softmax_rows(np.array([[1.0, 2.0], [3.0, 1.0]]))
        assert s.shape == (2, 2)
        assert np.allclose(s.sum(axis=1), 1.0)


# --------------------------------------------------------------------------- #
# provenance dataclass
# --------------------------------------------------------------------------- #
class TestProvenance:
    def test_unknown_keys_ignored(self):
        p = Provenance.from_dict({"dataset": "x", "trained_at": "y",
                                  "mystery_field": 123})
        assert p.dataset == "x"

    def test_roundtrip_dict(self):
        p = Provenance(dataset="d", trained_at="t", epochs=3)
        assert Provenance.from_dict(p.to_dict()) == p

    def test_is_complete_requires_both(self):
        assert not Provenance().is_complete
        assert not Provenance(dataset="d").is_complete
        assert not Provenance(trained_at="t").is_complete
        assert Provenance(dataset="d", trained_at="t").is_complete

    def test_frozen(self):
        p = Provenance(dataset="d")
        with pytest.raises(Exception):
            p.dataset = "other"   # type: ignore[misc]
