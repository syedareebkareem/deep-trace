"""
extract_frames.py — DeepTrace Task 1.1.1 / 1.1.2 / 1.1.3 (Phase P1.1)

WHAT: Read a video, keep every k-th frame, save those frames as JPG images.
WHY:  Everything downstream (face detection, model inference, Grad-CAM,
      the suspicious-frame timeline) operates on *frames*, not videos.
      Storing every frame of a 30 fps, 10 s clip would be 300 images for
      information that barely changes between neighbours — so we SAMPLE.

USAGE
    python extract_frames.py <video> [--every 15] [--out DIR] [--format jpg] [--max N]

EXAMPLES
    python extract_frames.py data/testkit/original_000.mp4
    python extract_frames.py data/testkit/Deepfakes_000_003.mp4 --every 30 --out frames/fake
    python extract_frames.py data/testkit/original_001.mp4 --info     # metadata only

EXIT CODES
    0 = success
    1 = handled error (missing file, unreadable video, 0 frames, bad arguments)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #
@dataclass
class VideoInfo:
    """Metadata about a video, read with cv2.VideoCapture (Task 1.1.2)."""

    path: str
    exists: bool
    opened: bool
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Task 1.1.2 — metadata reader
# --------------------------------------------------------------------------- #
def read_video_info(path: str | Path) -> VideoInfo:
    """Open the video and report its properties WITHOUT extracting frames.

    Never raises for a bad file — instead it returns a VideoInfo with
    `opened=False` so callers can print a friendly message (Task 1.1.3).
    """
    p = Path(path)
    exists = p.is_file()

    defaults = VideoInfo(
        path=str(p), exists=exists, opened=False,
        width=0, height=0, fps=0.0, frame_count=0, duration_sec=0.0,
    )
    if not exists:
        return defaults

    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            return defaults

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = (frame_count / fps) if fps > 0 else 0.0

        return VideoInfo(
            path=str(p), exists=True, opened=True,
            width=width, height=height, fps=round(fps, 3),
            frame_count=frame_count, duration_sec=round(duration, 3),
        )
    finally:
        cap.release()


# --------------------------------------------------------------------------- #
# Task 1.1.1 — sampling
# --------------------------------------------------------------------------- #
def extract_frames(
    video_path: str | Path,
    out_dir: str | Path,
    sample_every: int = 15,
    image_format: str = "jpg",
    max_frames: int | None = None,
) -> list[Path]:
    """Save every `sample_every`-th frame of `video_path` into `out_dir`.

    Returns the list of written file paths (sorted), so tests can assert
    on exact counts. Raises ValueError/FileNotFoundError with a CLEAR
    message — never a raw traceback — for bad input (Task 1.1.3).
    """
    if sample_every < 1:
        raise ValueError(f"sample_every must be >= 1, got {sample_every}")

    p = Path(video_path)
    if not p.exists():
        raise FileNotFoundError(f"Video not found: {p}")
    if not p.is_file():
        raise ValueError(f"Not a file: {p}")
    if p.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
        raise ValueError(
            f"Unsupported file type '{p.suffix}' for {p.name}. "
            f"Expected a video (.mp4, .avi, .mov, .mkv, .webm, .m4v)."
        )

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise ValueError(f"Could not open video (corrupt or unreadable): {p}")

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    index = 0  # absolute frame number in the source video
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break  # end of video OR a decode hiccup — either way we stop

            if index % sample_every == 0:
                out_path = dest / f"frame_{index:06d}.{image_format}"
                # JPG quality 95: visually lossless, ~10x smaller than PNG.
                params = [cv2.IMWRITE_JPEG_QUALITY, 95] if image_format == "jpg" else []
                if not cv2.imwrite(str(out_path), frame, params):
                    raise IOError(f"Failed to write frame to {out_path}")
                written.append(out_path)

                if max_frames is not None and len(written) >= max_frames:
                    break
            index += 1
    finally:
        cap.release()

    if not written:
        raise ValueError(f"Video contained 0 decodable frames: {p}")

    return written


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="extract_frames.py",
        description="Sample every k-th frame from a video and save as images.",
    )
    ap.add_argument("video", help="Path to the input video file")
    ap.add_argument("--every", type=int, default=15, metavar="K",
                    help="Keep every K-th frame (default: 15)")
    ap.add_argument("--out", default=None, metavar="DIR",
                    help="Output directory (default: frames/<video_stem>)")
    ap.add_argument("--format", default="jpg", choices=["jpg", "png"],
                    help="Output image format (default: jpg)")
    ap.add_argument("--max", type=int, default=None, metavar="N",
                    help="Stop after saving N frames")
    ap.add_argument("--info", action="store_true",
                    help="Only print video metadata, extract nothing")
    ap.add_argument("--json", action="store_true",
                    help="Print metadata as JSON (for scripts/tests)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    info = read_video_info(args.video)

    # --- friendly error paths (Task 1.1.3) -------------------------------- #
    if not info.exists:
        print(f"ERROR: File does not exist: {args.video}", file=sys.stderr)
        return 1
    if not info.opened:
        print(
            f"ERROR: Could not open '{args.video}'. "
            f"The file may be corrupt, empty, or not a video.",
            file=sys.stderr,
        )
        return 1

    if args.json:
        print(json.dumps(info.to_dict(), indent=2))
    else:
        print(f"File     : {info.path}")
        print(f"Size     : {info.width}x{info.height}")
        print(f"FPS      : {info.fps}")
        print(f"Frames   : {info.frame_count}")
        print(f"Duration : {info.duration_sec:.2f} s")

    if args.info:
        return 0

    out_dir = Path(args.out) if args.out else Path("frames") / Path(args.video).stem

    try:
        written = extract_frames(
            args.video, out_dir,
            sample_every=args.every,
            image_format=args.format,
            max_frames=args.max,
        )
    except (FileNotFoundError, ValueError, IOError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"\nSaved {len(written)} frame(s) to {out_dir}/  "
          f"(every {args.every}-th frame)")
    if written:
        print(f"First: {written[0].name}   Last: {written[-1].name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
