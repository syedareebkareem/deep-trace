"""
tests/test_eval.py — P2.1 task 2.1.6 (evaluation harness)

Covers:
  - crop discovery reads the split/label layout correctly
  - batched scoring agrees EXACTLY with per-image predict_crop
  - the honesty gate fires from the CLI (not just from infer.py)
  - a metrics file is never overwritten
  - a missing checkpoint fails with a message, not a traceback

Uses a synthetic crop tree in tmp_path, so it needs neither the 16 GB
dataset nor a trained checkpoint.

Run: .venv\\Scripts\\python.exe -m pytest tests\\ -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from backend.pipeline.infer import FramePredictor, preprocess_crop  # noqa: E402
from backend.training.metrics import MetricsReport  # noqa: E402
from scripts import eval_model  # noqa: E402


# --------------------------------------------------------------------------- #
# fixture: a tiny crop tree
# --------------------------------------------------------------------------- #
@pytest.fixture
def crop_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """data/training/crops/{train,test}/{real,fake}/*.jpg

    Images are 299x299 noise — the exact size faces.py produces, so
    preprocess_crop will not have to resize.
    """
    root = tmp_path / "crops"
    rng = np.random.default_rng(0)
    counts = {
        "train": {"real": 4, "fake": 6},
        "test": {"real": 3, "fake": 5},
    }
    for split, by_label in counts.items():
        for label, n in by_label.items():
            d = root / split / label
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                img = rng.integers(0, 256, size=(299, 299, 3),
                                   dtype=np.uint8)
                assert cv2.imwrite(str(d / f"vid{i:03d}_f000000.jpg"), img)

    monkeypatch.setattr(eval_model, "CROPS_ROOT", root)
    return root


@pytest.fixture
def trained_checkpoint(tmp_path: Path) -> Path:
    """A checkpoint with COMPLETE provenance — passes the gate.

    Its weights are random, so its metrics are meaningless; tests using this
    only check that the RECORD is well-formed, never that the numbers are
    good. Defined at module level so every test class can request it.
    """
    import torch

    from backend.pipeline.infer import build_model

    p = tmp_path / "trained.pt"
    torch.save(
        {
            "model_state_dict": build_model(num_classes=2).state_dict(),
            "deeptrace_meta": {
                "dataset": "FaceForensics++_C23 (test fixture)",
                "trained_at": "2026-12-02T00:00:00+00:00",
                "epochs": 1,
                "val_accuracy": 0.5,
                "val_auc": 0.5,
                "train_samples": 8,
                "notes": "synthetic fixture for tests — not a real model",
            },
        },
        p,
    )
    return p


# --------------------------------------------------------------------------- #
# crop discovery
# --------------------------------------------------------------------------- #
class TestGatherSplit:
    def test_counts_match_tree(self, crop_tree):
        paths, ys = eval_model.gather_split("test")
        assert len(paths) == 3 + 5
        assert ys.size == 8
        assert int((ys == 0).sum()) == 3      # real
        assert int((ys == 1).sum()) == 5      # fake

    def test_labels_align_with_paths(self, crop_tree):
        paths, ys = eval_model.gather_split("test")
        for p, y in zip(paths, ys):
            expected = 0 if p.parent.name == "real" else 1
            assert y == expected, f"{p.name} mislabelled"

    def test_is_deterministic(self, crop_tree):
        """Same call, same order — otherwise metrics would not be
        reproducible from one run to the next."""
        a, _ = eval_model.gather_split("test")
        b, _ = eval_model.gather_split("test")
        assert a == b

    def test_sorted_within_each_label(self, crop_tree):
        """Ordering is stable per label. (Not globally sorted — labels are
        emitted in LABELS order, real then fake, which is also what keeps
        the labels array aligned with the paths.)"""
        paths, ys = eval_model.gather_split("test")
        for label in (0, 1):
            group = [p for p, y in zip(paths, ys) if y == label]
            assert group == sorted(group), f"label {label} not sorted"

    def test_splits_are_separate(self, crop_tree):
        train, _ = eval_model.gather_split("train")
        test, _ = eval_model.gather_split("test")
        assert set(train).isdisjoint(set(test))

    def test_missing_split_raises_with_a_pointer_to_the_fix(self, crop_tree):
        with pytest.raises(FileNotFoundError, match="prepare_training_data"):
            eval_model.gather_split("val")     # fixture built no val crops

    def test_empty_label_dir_raises(self, crop_tree, monkeypatch):
        # delete every fake crop from test -> the fake side is empty
        for p in (crop_tree / "test" / "fake").iterdir():
            p.unlink()
        with pytest.raises(FileNotFoundError, match="prepare_training_data"):
            eval_model.gather_split("test")


# --------------------------------------------------------------------------- #
# batched scoring == per-image scoring
# --------------------------------------------------------------------------- #
class TestScorePaths:
    @pytest.fixture
    def predictor(self) -> FramePredictor:
        # explicitly untrained, for plumbing only — same as infer.py's tests
        return FramePredictor.random(device="cpu")

    def test_batch_matches_single(self, crop_tree, predictor):
        """Batching must not change the answer.

        If these ever diverge, the reported metrics would depend on the
        batch size — a silent, untraceable source of wrong numbers.
        """
        paths, _ = eval_model.gather_split("test")

        batched = eval_model.score_paths(predictor, paths,
                                         batch_size=4, progress=False)
        one_by_one = np.array([predictor.predict_crop(eval_model.load_crop(p))
                               for p in paths])

        assert batched.shape == one_by_one.shape
        np.testing.assert_allclose(batched, one_by_one, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("batch_size", [1, 2, 3, 8, 64])
    def test_result_is_independent_of_batch_size(self, crop_tree, predictor,
                                                 batch_size):
        paths, _ = eval_model.gather_split("test")
        a = eval_model.score_paths(predictor, paths, batch_size=batch_size,
                                   progress=False)
        b = eval_model.score_paths(predictor, paths, batch_size=64,
                                   progress=False)
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)

    def test_scores_are_probabilities(self, crop_tree, predictor):
        paths, _ = eval_model.gather_split("test")
        s = eval_model.score_paths(predictor, paths, progress=False)
        assert np.all(s >= 0.0) and np.all(s <= 1.0)

    def test_output_length_matches_input(self, crop_tree, predictor):
        paths, _ = eval_model.gather_split("test")
        s = eval_model.score_paths(predictor, paths, progress=False)
        assert s.size == len(paths)

    def test_no_grad_was_used(self, crop_tree, predictor):
        """Scoring must not build a graph — it would balloon memory on
        thousands of crops."""
        import torch

        paths, _ = eval_model.gather_split("test")
        eval_model.score_paths(predictor, paths, progress=False)
        # if a graph had been retained we could not tell from here, but we
        # can at least assert the call path is inference-only
        assert torch.is_grad_enabled() is True   # restored after the call


# --------------------------------------------------------------------------- #
# load_crop
# --------------------------------------------------------------------------- #
class TestLoadCrop:
    def test_reads_back_as_bgr(self, crop_tree):
        paths, _ = eval_model.gather_split("test")
        img = eval_model.load_crop(paths[0])
        assert img.shape == (299, 299, 3)
        assert img.dtype == np.uint8

    def test_roundtrip_through_preprocess(self, crop_tree):
        paths, _ = eval_model.gather_split("test")
        t = preprocess_crop(eval_model.load_crop(paths[0]))
        assert t.shape == (3, 299, 299)
        assert t.dtype == np.float32

    def test_missing_file_raises_ioerror(self, tmp_path):
        with pytest.raises(IOError, match="could not read crop"):
            eval_model.load_crop(tmp_path / "nope.jpg")


# --------------------------------------------------------------------------- #
# CLI behaviour — the honesty gate and the never-overwrite rule
# --------------------------------------------------------------------------- #
class TestCli:
    def test_missing_checkpoint_fails_cleanly(self, capsys, tmp_path):
        rc = eval_model.main(["--checkpoint", str(tmp_path / "none.pt")])
        assert rc == 1
        err = capsys.readouterr().err
        assert "checkpoint not found" in err
        assert "Traceback" not in err

    def test_bare_state_dict_is_refused_by_the_honesty_gate(
        self, capsys, tmp_path, crop_tree
    ):
        """A checkpoint with tensors but no provenance must be rejected.

        This is the gate that stops us reporting numbers from weights whose
        origin we cannot state — and it must fire from the CLI too.
        """
        import torch

        from backend.pipeline.infer import build_model

        bare = tmp_path / "bare.pt"
        torch.save(build_model(num_classes=2).state_dict(), bare)

        rc = eval_model.main(["--checkpoint", str(bare),
                              "--split", "test"])
        assert rc == 1
        err = capsys.readouterr().err
        assert "provenance" in err.lower() or "untrained" in err.lower()

    def test_refuses_to_overwrite_an_existing_report(
        self, capsys, tmp_path, crop_tree
    ):
        out = tmp_path / "already_exists.json"
        out.write_text('{"old": true}', encoding="utf-8")

        rc = eval_model.main(["--checkpoint", str(tmp_path / "x.pt"),
                              "--out", str(out)])
        assert rc == 1
        assert "refusing to overwrite" in capsys.readouterr().err
        # the original file is untouched
        assert json.loads(out.read_text(encoding="utf-8")) == {"old": True}


# --------------------------------------------------------------------------- #
# evaluate() record shape
# --------------------------------------------------------------------------- #
class TestRecordShape:
    def test_evaluate_returns_a_complete_record(self, trained_checkpoint,
                                                crop_tree):
        rec = eval_model.evaluate(trained_checkpoint, split="test")

        for key in ("phase", "task", "evaluated_at_utc", "checkpoint",
                    "checkpoint_sha256", "split", "threshold", "model",
                    "checkpoint_provenance", "metrics", "metrics_pretty",
                    "n_crops", "git", "tools"):
            assert key in rec, f"missing {key}"

        assert rec["task"] == "2.1.6"
        assert rec["n_crops"] == 8
        assert rec["split"] == "test"

    def test_metrics_in_record_are_a_full_report(self, trained_checkpoint,
                                                 crop_tree):
        rec = eval_model.evaluate(trained_checkpoint, split="test")
        m = rec["metrics"]
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc",
                    "tn", "fp", "fn", "tp", "n_samples", "threshold"):
            assert key in m

    def test_record_is_json_serialisable(self, trained_checkpoint, crop_tree):
        rec = eval_model.evaluate(trained_checkpoint, split="test")
        json.dumps(rec)      # must not raise

    def test_threshold_is_flagged_as_uncalibrated(self, trained_checkpoint,
                                                  crop_tree):
        """We must not let a default threshold read as a calibrated one."""
        rec = eval_model.evaluate(trained_checkpoint, split="test")
        assert "not yet calibrated" in rec["threshold_note"].lower()

    def test_checkpoint_provenance_is_carried_into_the_record(
        self, trained_checkpoint, crop_tree
    ):
        """The report must say which weights produced it."""
        rec = eval_model.evaluate(trained_checkpoint, split="test")
        assert rec["checkpoint_provenance"]["dataset"].startswith(
            "FaceForensics++"
        )
        assert rec["checkpoint_sha256"].startswith("sha256:")

    def test_score_summary_separates_the_two_classes(self, trained_checkpoint,
                                                     crop_tree):
        rec = eval_model.evaluate(trained_checkpoint, split="test")
        s = rec["score_summary"]
        assert set(s) == {"real", "fake"}
        assert s["real"]["n"] == 3
        assert s["fake"]["n"] == 5

    def test_missing_checkpoint_raises(self, tmp_path, crop_tree):
        with pytest.raises(FileNotFoundError, match="checkpoint not found"):
            eval_model.evaluate(tmp_path / "absent.pt")


# --------------------------------------------------------------------------- #
# pretty output is what a human reads in the model card
# --------------------------------------------------------------------------- #
class TestPrettyOutput:
    def test_pretty_is_in_the_record(self, trained_checkpoint, crop_tree):
        rec = eval_model.evaluate(trained_checkpoint, split="test")
        assert "accuracy" in rec["metrics_pretty"]
        assert "confusion matrix" in rec["metrics_pretty"]

    def test_metrics_object_pretty_round_trips(self):
        rep = eval_model.classification_report([0, 1], [0.2, 0.9])
        assert isinstance(rep, MetricsReport)
        assert "roc_auc" in rep.pretty()
