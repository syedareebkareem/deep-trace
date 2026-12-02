"""
tests/test_extract.py — Phase P1.1, Task 1.1.5

Covers the plan's required tests:
  T1  sampling-rate correctness on a synthetic 30 fps / 10 s video
  T2  a non-video (.txt) file fails with a clear message, no traceback
  T3  running twice produces identical output (deterministic)
  T4  all 6 test-kit videos process without exception
  T5  pytest green

Run:  .venv/Scripts/python.exe -m pytest tests/ -v
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from extract_frames import extract_frames, read_video_info  # noqa: E402

TESTKIT = ROOT / "data" / "testkit"
SYNTH_FPS = 30
SYNTH_SECONDS = 10
SYNTH_FRAMES = SYNTH_FPS * SYNTH_SECONDS  # 300


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_synthetic_video(path: Path, fps: int = SYNTH_FPS, seconds: int = SYNTH_SECONDS) -> Path:
    """Write a real, decodable video so tests do not depend on downloads.

    Each frame is filled with a different grey level so frames are
    distinguishable, and a frame counter is drawn for debuggability.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 320, 240
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened(), f"could not create VideoWriter for {path}"

    total = fps * seconds
    for i in range(total):
        val = int((i / total) * 255)
        frame = np.full((h, w, 3), val, dtype=np.uint8)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (255, 255, 255), 2)
        cv2.rectangle(frame, (10, 10), (200, 60), (0, 0, 0), -1)
        cv2.putText(frame, str(i), (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(frame)
    writer.release()
    assert path.exists() and path.stat().st_size > 0, "synthetic video was not written"
    return path


# --------------------------------------------------------------------------- #
# T1 — sampling rate correctness
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("sample_every,expected", [(15, 20), (30, 10), (1, 300), (100, 3)])
def test_sampling_rate(tmp_path: Path, sample_every: int, expected: int):
    """T1: 300-frame video sampled every K frames yields exactly 300/K files."""
    video = make_synthetic_video(tmp_path / "synth.mp4")
    out = tmp_path / "out"
    written = extract_frames(video, out, sample_every=sample_every)

    assert len(written) == expected, (
        f"sample_every={sample_every}: expected {expected} frames, got {len(written)}"
    )
    # every saved file must actually exist and be non-empty
    for f in written:
        assert f.exists() and f.stat().st_size > 0


def test_sampling_indices_are_the_expected_ones(tmp_path: Path):
    """Saved frames must be the K-th, 2K-th, ... source frames (0, 15, 30...)."""
    video = make_synthetic_video(tmp_path / "synth.mp4")
    written = extract_frames(video, tmp_path / "out", sample_every=15)
    indices = [int(f.stem.split("_")[1]) for f in written]
    assert indices == list(range(0, 300, 15))


def test_frame_count_is_close_to_metadata(tmp_path: Path):
    """The metadata reader and the actual decode must agree (± rounding)."""
    video = make_synthetic_video(tmp_path / "synth.mp4")
    info = read_video_info(video)
    assert info.opened
    assert abs(info.frame_count - SYNTH_FRAMES) <= 2, (
        f"metadata said {info.frame_count} frames, expected ~{SYNTH_FRAMES}"
    )
    assert abs(info.fps - SYNTH_FPS) <= 1
    assert abs(info.duration_sec - SYNTH_SECONDS) <= 1


# --------------------------------------------------------------------------- #
# T2 — error paths produce clear messages, not tracebacks
# --------------------------------------------------------------------------- #
def test_missing_file_raises_clear_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError) as exc:
        extract_frames(tmp_path / "nope.mp4", tmp_path / "out")
    assert "not found" in str(exc.value).lower()


def test_txt_file_rejected_with_clear_message(tmp_path: Path):
    """T2: a .txt file must be rejected BEFORE cv2 ever sees it."""
    txt = tmp_path / "notes.txt"
    txt.write_text("this is not a video", encoding="utf-8")

    with pytest.raises(ValueError) as exc:
        extract_frames(txt, tmp_path / "out")
    assert "unsupported file type" in str(exc.value).lower()


def test_txt_file_via_cli_exits_1_without_traceback(tmp_path: Path):
    """T2 at the CLI level: exit code 1 + a readable ERROR line, no traceback."""
    txt = tmp_path / "notes.txt"
    txt.write_text("not a video", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(ROOT / "extract_frames.py"), str(txt)],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert proc.returncode == 1, f"expected exit 1, got {proc.returncode}"
    assert "ERROR" in proc.stderr
    assert "Traceback" not in proc.stderr, f"unexpected traceback:\n{proc.stderr}"


def test_missing_file_via_cli_exits_1(tmp_path: Path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "extract_frames.py"), str(tmp_path / "ghost.mp4")],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert proc.returncode == 1
    assert "does not exist" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_zero_frame_video_raises_clear_error(tmp_path: Path):
    """A video that opens but decodes to nothing must not silently 'succeed'."""
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"\x00\x00\x00\x1cftypisom")  # valid-looking header, no frames
    with pytest.raises(ValueError) as exc:
        extract_frames(empty, tmp_path / "out")
    assert "0 decodable frames" in str(exc.value) or "could not open" in str(exc.value).lower()


def test_invalid_sample_every_rejected(tmp_path: Path):
    video = make_synthetic_video(tmp_path / "synth.mp4")
    with pytest.raises(ValueError):
        extract_frames(video, tmp_path / "out", sample_every=0)


# --------------------------------------------------------------------------- #
# T3 — determinism
# --------------------------------------------------------------------------- #
def test_deterministic_output(tmp_path: Path):
    """T3: two runs over the same video produce the same file names and count."""
    video = make_synthetic_video(tmp_path / "synth.mp4")
    a = extract_frames(video, tmp_path / "a", sample_every=15)
    b = extract_frames(video, tmp_path / "b", sample_every=15)

    assert [p.name for p in a] == [p.name for p in b]
    assert [p.stat().st_size for p in a] == [p.stat().st_size for p in b]


# --------------------------------------------------------------------------- #
# T4 — every test-kit video processes without exception
# --------------------------------------------------------------------------- #
def _testkit_videos() -> list[Path]:
    if not TESTKIT.exists():
        return []
    return sorted(TESTKIT.glob("*.mp4"))


@pytest.mark.skipif(not _testkit_videos(), reason="data/testkit/ not downloaded yet")
@pytest.mark.parametrize(
    "video", _testkit_videos(), ids=lambda p: p.name
)
def test_testkit_videos_process(video: Path, tmp_path: Path):
    """T4: real and fake test-kit videos all extract without raising."""
    info = read_video_info(video)
    assert info.opened, f"could not open {video.name}"
    assert info.frame_count > 0
    assert info.fps > 0

    written = extract_frames(video, tmp_path / video.stem, sample_every=30)
    assert len(written) >= 1
    # sampled frames must be a subset of what metadata promised
    assert len(written) <= info.frame_count


def test_testkit_has_expected_pairs():
    """Guard the fixture itself: 3 real + 3 fake, as required by Task 1.1.4."""
    videos = _testkit_videos()
    if not videos:
        pytest.skip("data/testkit/ not downloaded yet")
    real = [v for v in videos if v.name.startswith("original")]
    fake = [v for v in videos if v.name.startswith("Deepfakes")]
    assert len(real) == 3, f"expected 3 real videos, found {len(real)}"
    assert len(fake) == 3, f"expected 3 fake videos, found {len(fake)}"
