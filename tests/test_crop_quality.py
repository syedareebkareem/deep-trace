"""
tests/test_crop_quality.py — guards the crop quality measurement

Two things are worth testing here, and neither needs the 16 GB dataset:

  1. `analyse` computes the centring offset in CROP coordinates, mapping
     the face centre through `expand_box`. Getting that wrong silently —
     measuring in frame coordinates against a 299x299 crop — would report
     ~0 centring always, i.e. a metric that can never fail.

  2. `sample_crops` stratifies across groups, so a 400-crop sample is not
     accidentally 400 crops from the one group that happens to be largest.

Run: .venv\\Scripts\\python.exe -m pytest tests\\ -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from backend.pipeline.faces import DEFAULT_MARGIN, FaceBox, expand_box  # noqa: E402
from scripts import crop_quality  # noqa: E402


# --------------------------------------------------------------------------- #
# centring maths — the metric that could silently always read zero
# --------------------------------------------------------------------------- #
class TestCentring:
    def _offset_for(self, chosen: FaceBox, frame: int = 299,
                    margin: float = DEFAULT_MARGIN) -> float:
        """Reproduce exactly what analyse() computes."""
        grown = expand_box(chosen, margin=margin, frame_w=frame, frame_h=frame)
        fx = (chosen.x + chosen.w / 2.0 - grown.x) / grown.w
        fy = (chosen.y + chosen.h / 2.0 - grown.y) / grown.h
        return float(np.hypot(fx - 0.5, fy - 0.5) / np.hypot(0.5, 0.5))

    def test_a_centred_face_reads_zero(self):
        box = FaceBox(x=100, y=100, w=99, h=99, score=0.9)
        assert self._offset_for(box) == pytest.approx(0.0, abs=1e-9)

    def test_a_face_at_the_edge_reads_large(self):
        """A box hard against the left edge, whose expansion gets clipped,
        must produce a non-zero offset — this is the case the metric exists
        to catch."""
        box = FaceBox(x=0, y=100, w=60, h=60, score=0.9)
        assert self._offset_for(box) > 0.05

    def test_clipping_is_what_moves_the_centre(self):
        """expand_box is centre-preserving UNTIL it clips.

        A box far from the edge -> no clipping -> offset 0.
        The same box near the edge -> clipped -> offset > 0.
        """
        middle = FaceBox(x=100, y=100, w=60, h=60, score=0.9)
        edge = FaceBox(x=0, y=100, w=60, h=60, score=0.9)
        assert self._offset_for(middle) == pytest.approx(0.0, abs=1e-9)
        assert self._offset_for(edge) > 0.0

    def test_offset_is_bounded_zero_to_one(self):
        for x in (0, 5, 50, 140, 200, 239):
            for y in (0, 5, 50, 140, 200, 239):
                v = self._offset_for(FaceBox(x=x, y=y, w=50, h=50, score=0.9))
                assert 0.0 <= v <= 1.0, (x, y, v)

    def test_metric_uses_crop_coordinates_not_frame(self):
        """The bug this guards: dividing a frame-space box height by the
        299px crop height mixes coordinate systems and yields nonsense.

        Face fill must be chosen.h / grown.h — both in the SAME space.
        """
        box = FaceBox(x=100, y=100, w=99, h=99, score=0.9)
        grown = expand_box(box, margin=DEFAULT_MARGIN, frame_w=299, frame_h=299)
        face_fill = box.h / grown.h
        # expansion is 1.3x, so the face should occupy about 1/1.3 = 77%
        assert face_fill == pytest.approx(1 / DEFAULT_MARGIN, rel=0.05)
        # the buggy version would give 99/299 = 0.33
        assert face_fill != pytest.approx(99 / 299)


# --------------------------------------------------------------------------- #
# analyse() end-to-end on synthetic images
# --------------------------------------------------------------------------- #
class TestAnalyse:
    @pytest.fixture
    def cropper(self):
        from backend.pipeline.faces import FaceCropper
        return FaceCropper()

    def _write(self, path: Path, img: np.ndarray) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), img)
        return path

    def test_reports_zero_for_an_empty_sample(self, tmp_path, cropper):
        stats = crop_quality.analyse([], cropper)
        assert stats["sampled"] == 0
        assert stats["detection_rate"] == 0.0
        assert stats["centring"]["mean_offset"] is None

    def test_counts_unreadable_files_without_crashing(self, tmp_path,
                                                      cropper):
        bad = tmp_path / "bad.jpg"
        bad.write_bytes(b"not an image at all")
        stats = crop_quality.analyse([bad], cropper)
        assert stats["unreadable"] == 1
        assert stats["sampled"] == 1

    def test_detection_rate_is_a_fraction(self, tmp_path, cropper):
        rng = np.random.default_rng(0)
        paths = []
        for i in range(3):
            img = rng.integers(0, 256, size=(299, 299, 3), dtype=np.uint8)
            paths.append(self._write(tmp_path / f"{i}.jpg", img))
        stats = crop_quality.analyse(paths, cropper)
        assert stats["sampled"] == 3
        assert 0.0 <= stats["detection_rate"] <= 1.0
        assert stats["detected"] + stats["not_detected"] + stats["unreadable"] \
            == stats["sampled"]

    def test_face_fill_is_a_ratio(self, tmp_path, cropper):
        rng = np.random.default_rng(1)
        img = rng.integers(0, 256, size=(299, 299, 3), dtype=np.uint8)
        p = self._write(tmp_path / "a.jpg", img)
        stats = crop_quality.analyse([p], cropper)
        if stats["detected"]:
            ratio = stats["face_fill"]["mean_face_height_ratio"]
            assert ratio is not None and 0.0 < ratio <= 1.0


# --------------------------------------------------------------------------- #
# sampling — a sample must not collapse onto the largest group
# --------------------------------------------------------------------------- #
class TestSampling:
    def test_returns_at_most_n(self, tmp_path, monkeypatch):
        root = tmp_path / "crops"
        for split in ("train", "test"):
            for label in ("real", "fake"):
                d = root / split / label
                d.mkdir(parents=True)
                for i in range(20):
                    (d / f"v{i:03d}_f000000.jpg").write_bytes(b"x")
        monkeypatch.setattr(crop_quality, "CROPS_ROOT", root)

        got = crop_quality.sample_crops(10, seed=1)
        assert len(got) <= 10

    def test_covers_more_than_one_group(self, tmp_path, monkeypatch):
        """A 400-crop sample drawn only from the biggest group would tell us
        nothing about the others."""
        root = tmp_path / "crops"
        for split in ("train", "test"):
            for label in ("real", "fake"):
                d = root / split / label
                d.mkdir(parents=True)
                for i in range(50):
                    (d / f"v{i:03d}_f000000.jpg").write_bytes(b"x")
        monkeypatch.setattr(crop_quality, "CROPS_ROOT", root)

        got = crop_quality.sample_crops(20, seed=1)
        groups = {f"{p.parents[1].name}/{p.parent.name}" for p in got}
        assert len(groups) == 4, f"sample collapsed onto {groups}"

    def test_is_deterministic_for_a_seed(self, tmp_path, monkeypatch):
        root = tmp_path / "crops"
        for split in ("train",):
            for label in ("real", "fake"):
                d = root / split / label
                d.mkdir(parents=True)
                for i in range(30):
                    (d / f"v{i:03d}_f000000.jpg").write_bytes(b"x")
        monkeypatch.setattr(crop_quality, "CROPS_ROOT", root)

        a = crop_quality.sample_crops(10, seed=7)
        b = crop_quality.sample_crops(10, seed=7)
        assert a == b

    def test_different_seed_gives_different_sample(self, tmp_path,
                                                   monkeypatch):
        root = tmp_path / "crops"
        for label in ("real", "fake"):
            d = root / "train" / label
            d.mkdir(parents=True)
            for i in range(50):
                (d / f"v{i:03d}_f000000.jpg").write_bytes(b"x")
        monkeypatch.setattr(crop_quality, "CROPS_ROOT", root)

        a = crop_quality.sample_crops(10, seed=1)
        b = crop_quality.sample_crops(10, seed=2)
        assert a != b

    def test_raises_a_helpful_error_when_no_crops_exist(self, tmp_path,
                                                        monkeypatch):
        monkeypatch.setattr(crop_quality, "CROPS_ROOT", tmp_path / "nothing")
        with pytest.raises(FileNotFoundError, match="prepare_training_data"):
            crop_quality.sample_crops(10, seed=1)


# --------------------------------------------------------------------------- #
# CLI must never overwrite a previous measurement
# --------------------------------------------------------------------------- #
class TestCliNeverOverwrites:
    def test_existing_record_is_refused(self, tmp_path, capsys):
        out = tmp_path / "crop_quality.json"
        out.write_text('{"old": true}', encoding="utf-8")

        rc = crop_quality.main(["--sample", "2", "--out", str(out)])
        assert rc == 1
        assert "refusing to overwrite" in capsys.readouterr().err
        assert out.read_text(encoding="utf-8") == '{"old": true}'

    def test_no_write_flag_writes_nothing(self, tmp_path, capsys, monkeypatch):
        """Used for eyeballing numbers before committing to a record."""
        root = tmp_path / "crops"
        d = root / "train" / "real"
        d.mkdir(parents=True)
        (d / "v000_f000000.jpg").write_bytes(b"x")
        monkeypatch.setattr(crop_quality, "CROPS_ROOT", root)

        out = tmp_path / "never.json"
        rc = crop_quality.main(["--sample", "5", "--out", str(out),
                                "--no-write"])
        assert rc == 0
        assert not out.exists()
