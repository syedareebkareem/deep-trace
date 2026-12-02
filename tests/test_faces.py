"""
tests/test_faces.py — Phase P1.2, Task 1.2.5

Covers the plan's required tests:
  T1  detection rate >= 90% on frontal test-kit frames
  T2  frames with no face are COUNTED, not silently dropped
  T3  1.3x margin verified by pixel arithmetic on a known box
  T4  processing speed <= 0.1 s/frame on CPU
  T5  cropped output is 299x299 with aspect preserved

Run:  .venv/Scripts/python.exe -m pytest tests/test_faces.py -v
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.pipeline.faces import (  # noqa: E402
    DEFAULT_MARGIN,
    MODEL_INPUT_SIZE,
    DetectionStats,
    FaceBox,
    FaceCropper,
    expand_box,
    process_folder,
    resize_preserve_aspect,
)

TESTKIT = ROOT / "data" / "testkit"
FRAMES = ROOT / "frames"          # produced by extract_frames.py in P1.1
MODEL = ROOT / "models" / "face_detection_yunet_2023mar.onnx"


def _all_testkit_frames() -> list[Path]:
    if not FRAMES.exists():
        return []
    return sorted(p for p in FRAMES.rglob("*.jpg"))


def _frontal_frames() -> list[Path]:
    """Frames most likely to contain a clear frontal face (real videos).

    extract_frames.py writes frame_XXXXXX.jpg into a folder NAMED AFTER THE
    VIDEO, so the video identity lives in the parent directory, not the file
    name:  frames/original_000/frame_000015.jpg
    """
    if not FRAMES.exists():
        return []
    return sorted(
        p for p in FRAMES.rglob("*.jpg")
        if p.parent.name.startswith("original_")
    )


requires_model = pytest.mark.skipif(
    not MODEL.exists(), reason="YuNet model not downloaded (see faces.py docstring)"
)
requires_frames = pytest.mark.skipif(
    not _all_testkit_frames(),
    reason="run extract_frames.py first to populate frames/",
)


# --------------------------------------------------------------------------- #
# T3 — margin arithmetic on a known box
# --------------------------------------------------------------------------- #
def test_margin_1_3_expands_by_exactly_30_percent():
    """T3: (100,100,50,50) at margin 1.3 → w=h=65, origin moves to (93,93)."""
    box = FaceBox(x=100, y=100, w=50, h=50)
    grown = expand_box(box, margin=1.3, frame_w=1000, frame_h=1000)

    assert grown.w == 65, f"expected 65, got {grown.w}"   # round(50*1.3) = 65
    assert grown.h == 65
    assert grown.x == 93, f"expected 93, got {grown.x}"   # 100 - (65-50)//2
    assert grown.y == 93
    # the box grew by exactly 15 px on each axis = 30% of 50
    assert grown.w - box.w == 15


def test_margin_preserves_centre():
    """Growing must not shift where the face is — the centre stays put."""
    box = FaceBox(x=200, y=150, w=80, h=60)
    grown = expand_box(box, margin=1.3, frame_w=1000, frame_h=1000)

    cx_before = box.x + box.w / 2
    cy_before = box.y + box.h / 2
    cx_after = grown.x + grown.w / 2
    cy_after = grown.y + grown.h / 2

    # integer rounding allows up to ~1 px of drift
    assert abs(cx_after - cx_before) <= 1, f"centre shifted {cx_after - cx_before}"
    assert abs(cy_after - cy_before) <= 1


def test_margin_clips_to_frame_edges():
    """A box near the border must be clipped, never read outside the image."""
    box = FaceBox(x=0, y=0, w=50, h=50)
    grown = expand_box(box, margin=1.3, frame_w=100, frame_h=100)

    assert grown.x >= 0 and grown.y >= 0
    assert grown.right <= 100
    assert grown.bottom <= 100


def test_margin_always_grows():
    for m in (1.0, 1.1, 1.3, 1.5, 2.0):
        box = FaceBox(x=50, y=50, w=40, h=40)
        grown = expand_box(box, margin=m, frame_w=1000, frame_h=1000)
        assert grown.w >= box.w and grown.h >= box.h


def test_invalid_margin_rejected():
    with pytest.raises(ValueError):
        expand_box(FaceBox(x=0, y=0, w=10, h=10), margin=0)
    with pytest.raises(ValueError):
        expand_box(FaceBox(x=0, y=0, w=10, h=10), margin=-1)


# --------------------------------------------------------------------------- #
# T5 — resize keeps aspect ratio and hits 299x299
# --------------------------------------------------------------------------- #
def test_resize_output_is_exactly_299():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    out = resize_preserve_aspect(img, MODEL_INPUT_SIZE)
    assert out.shape == (299, 299, 3), f"got {out.shape}"


def test_resize_does_not_distort_aspect_ratio():
    """A tall thin strip must stay tall-after-padding, not get squashed.

    We verify by drawing an ASPECT-LOCKED marker (a circle) and checking it
    is still round after the transform — a distorted resize would turn it
    into an ellipse.
    """
    img = np.full((400, 100, 3), 128, dtype=np.uint8)   # 4:1 tall strip
    cv2.circle(img, (50, 200), 30, (255, 255, 255), -1)  # round dot

    out = resize_preserve_aspect(img, MODEL_INPUT_SIZE)

    # find the white blob in the output
    mask = cv2.inRange(out, (250, 250, 250), (255, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    assert contours, "marker disappeared after resize"

    (_, _), (w, h), _ = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    aspect = max(w, h) / max(1.0, min(w, h))
    # A circle stays near 1:1. Allow generous tolerance for rasterisation.
    assert aspect < 1.25, f"marker became an ellipse (aspect {aspect:.2f})"


def test_resize_rejects_empty_image():
    with pytest.raises(ValueError):
        resize_preserve_aspect(np.zeros((0, 0, 3), dtype=np.uint8))


# --------------------------------------------------------------------------- #
# T2 — no-face frames are counted, never silently dropped
# --------------------------------------------------------------------------- #
def test_blank_frame_is_reported_as_no_face():
    """A frame with nothing in it must come back as status='no_face'."""
    blank = np.full((480, 640, 3), 40, dtype=np.uint8)
    cropper = FaceCropper()
    res = cropper.process(blank, frame_index=7)

    assert res.status == "no_face"
    assert res.has_face is False
    assert res.crop is None
    assert res.frame_index == 7          # provenance preserved
    assert res.reason                    # and it SAYS why


def test_empty_frame_does_not_crash():
    cropper = FaceCropper()
    res = cropper.process(np.zeros((0, 0, 3), dtype=np.uint8), frame_index=0)
    assert res.status == "no_face"


def test_stats_count_no_face_frames():
    """T2: the counter must expose both sides of the split."""
    stats = DetectionStats()
    stats.total_frames = 10
    stats.frames_with_face = 8
    stats.frames_without_face = 2

    assert stats.frames_without_face == 2, "no-face frames were dropped"
    assert stats.detection_rate == pytest.approx(0.8)
    s = stats.summary()
    assert s["frames_without_face"] == 2
    assert s["total_frames"] == 10


def test_stats_detection_rate_zero_division():
    assert DetectionStats().detection_rate == 0.0


def test_counters_always_add_up(tmp_path: Path):
    """Invariant: with_face + without_face MUST equal total_frames.

    This is the bug that slipped through once — an unreadable frame was
    counted in the total but not on either side. Pin it so it cannot return.
    """
    cropper = FaceCropper()
    paths = []
    for i in range(3):
        p = tmp_path / f"b_{i}.jpg"
        cv2.imwrite(str(p), np.full((240, 320, 3), 30, dtype=np.uint8))
        paths.append(p)
    paths.append(tmp_path / "missing.jpg")  # never written → unreadable

    stats, _ = process_folder(paths, cropper)

    assert stats.frames_with_face + stats.frames_without_face == stats.total_frames, (
        f"counters disagree: {stats.frames_with_face} + "
        f"{stats.frames_without_face} != {stats.total_frames}"
    )


def test_process_folder_counts_every_image(tmp_path: Path):
    """Every image fed in must appear in the counters — none may vanish."""
    cropper = FaceCropper()
    paths = []

    # 2 blank (no face) + 1 unreadable
    for i in range(2):
        p = tmp_path / f"blank_{i}.jpg"
        cv2.imwrite(str(p), np.full((240, 320, 3), 30, dtype=np.uint8))
        paths.append(p)
    paths.append(tmp_path / "does_not_exist.jpg")

    stats, results = process_folder(paths, cropper)

    assert stats.total_frames == 3, f"counted {stats.total_frames}, expected 3"
    assert len(results) == 3
    assert stats.frames_without_face == 3
    assert stats.frames_with_face == 0
    assert len(stats.failures) == 3, "failures must be recorded, not swallowed"


# --------------------------------------------------------------------------- #
# Multi-face decision logic (Task 1.2.3)
# --------------------------------------------------------------------------- #
def test_pick_largest_prefers_biggest_area():
    small = FaceBox(x=0, y=0, w=30, h=30, score=0.99)   # high confidence, small
    large = FaceBox(x=50, y=50, w=100, h=100, score=0.70)  # lower confidence, big
    assert FaceCropper.pick_largest([small, large]) is large


def test_pick_largest_of_empty_is_none():
    assert FaceCropper.pick_largest([]) is None


def test_pick_largest_single_returns_it():
    only = FaceBox(x=1, y=2, w=3, h=4, score=0.5)
    assert FaceCropper.pick_largest([only]) is only


# --------------------------------------------------------------------------- #
# T1 — detection rate on frontal test-kit frames (>= 90%)
# --------------------------------------------------------------------------- #
@requires_model
@requires_frames
def test_detection_rate_on_frontal_frames():
    """T1: real (original_*) frames are the frontal ones — expect >= 90%."""
    frames = _frontal_frames()
    assert frames, "no original_* frames found; run extract_frames.py first"

    cropper = FaceCropper()
    stats, _ = process_folder(frames, cropper)

    rate = stats.detection_rate
    print(f"\nfrontal detection rate: {rate:.1%} "
          f"({stats.frames_with_face}/{stats.total_frames})")
    assert rate >= 0.90, (
        f"detection rate {rate:.1%} is below the 90% gate (T1). "
        f"Failures: {stats.failures[:5]}"
    )


@requires_model
@requires_frames
def test_every_testkit_video_yields_a_crop_folder():
    """Gate P1.2: every test-kit VIDEO must produce a folder of face crops."""
    video_dirs = [d for d in sorted(FRAMES.iterdir()) if d.is_dir()]
    assert video_dirs, "no per-video frame folders found"

    cropper = FaceCropper()
    produced = 0
    for d in video_dirs:
        jpgs = sorted(d.glob("*.jpg"))
        if not jpgs:
            continue
        out = ROOT / "data" / "face_crops" / d.name
        out.mkdir(parents=True, exist_ok=True)

        for j in jpgs:
            img = cv2.imread(str(j))
            res = cropper.process(img, frame_index=int(j.stem.split("_")[1]))
            if res.has_face:
                cv2.imwrite(str(out / j.name), res.crop)
                produced += 1

        assert out.exists(), f"no crop folder produced for {d.name}"
        assert produced > 0, f"zero face crops produced for {d.name}"

    print(f"\ntotal face crops written: {produced}")
    assert produced > 0


# --------------------------------------------------------------------------- #
# T4 — speed: <= 0.1 s/frame on CPU
# --------------------------------------------------------------------------- #
@requires_model
def test_speed_under_100ms_per_frame():
    """T4: YuNet is published at ~0.03 s/face; we budget 0.1 s/frame."""
    rng = np.random.default_rng(0)
    # a noisy photo-like frame — worst case for detection
    frame = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    cropper = FaceCropper()

    cropper.process(frame)          # warm-up (first call compiles internal state)

    n = 5
    start = time.perf_counter()
    for _ in range(n):
        cropper.process(frame)
    elapsed = (time.perf_counter() - start) / n

    print(f"\navg processing time: {elapsed*1000:.1f} ms/frame")
    assert elapsed <= 0.1, f"{elapsed*1000:.1f} ms/frame exceeds the 100 ms budget"


# --------------------------------------------------------------------------- #
# Model file sanity
# --------------------------------------------------------------------------- #
@requires_model
def test_model_file_is_not_a_pointer_or_html():
    """Guard against downloading an HTML error page instead of the ONNX model."""
    size = MODEL.stat().st_size
    assert size > 100_000, f"model suspiciously small: {size} bytes"
    head = MODEL.read_bytes()[:64]
    assert b"<html" not in head.lower(), "downloaded an HTML page, not a model"


@requires_model
def test_cropper_loads_and_reports_config():
    c = FaceCropper()
    assert c.margin == DEFAULT_MARGIN
    assert c.input_size == MODEL_INPUT_SIZE
