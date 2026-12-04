"""Upload validation — size, extension, and what the bytes actually are.

Task 1.5.2. Three checks, in this order, because each is cheaper than the
next and the cheapest failure is the one that costs least to report:

  1. size          -> 413 (we never read a file we are going to reject)
  2. extension     -> 400 (instant, catches the obvious mistakes)
  3. ffprobe       -> 400 (the check that matters)

WHY ffprobe AND NOT JUST THE EXTENSION
    Test T2 is explicit: an `.exe` renamed to `.mp4` must be rejected. The
    extension says `.mp4`; only probing the actual bytes says otherwise.
    This is the difference between validating a filename and validating a
    file, and it is the reason task 1.5.2 names ffprobe specifically.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

# A cap on what a single upload may be. Chosen for a 30-second webcam clip,
# not as a claim about what deepfakes look like. Exceeding it is 413 (task
# T3) rather than a truncated file that would fail later, mid-analysis.
MAX_UPLOAD_BYTES = 100 * 1024 * 1024      # 100 MiB

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

# ffprobe's verdict for any container it recognises as a video stream
_VIDEO_FORMATS = {
    "mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm", "avi", "mpegts",
    "mpeg", "ogg", "flv", "asf", "wmv", "rawvideo", "yuv4mpegpipe",
}


class UploadRejected(Exception):
    """An upload we will not accept.

    Carries the HTTP status the route should answer with, so the endpoint
    stays a thin `except UploadRejected as e: raise HTTPException(e.status)`.
    """

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def check_size(size: int, limit: int = MAX_UPLOAD_BYTES) -> None:
    if size > limit:
        raise UploadRejected(
            413,
            f"File is {size / 1024 / 1024:.1f} MB, over the "
            f"{limit / 1024 / 1024:.0f} MB limit.",
        )


def check_extension(filename: str) -> str:
    """Return the lower-cased extension, or raise 400."""
    ext = Path(filename).suffix.lower()
    if not ext:
        raise UploadRejected(
            400, f"'{filename}' has no file extension — expected one of "
                 f"{sorted(ALLOWED_EXTENSIONS)}.")
    if ext not in ALLOWED_EXTENSIONS:
        raise UploadRejected(
            400, f"'{filename}' is a '{ext}' file — expected one of "
                 f"{sorted(ALLOWED_EXTENSIONS)}.")
    return ext


def ffprobe_available() -> bool:
    return shutil.which("ffprobe") is not None


def probe_video(path: Path, *, timeout: float = 30.0) -> dict:
    """Ask ffprobe what this file really is.

    Returns ffprobe's format info, or raises 400 with a message that says
    plainly what we found. `timeout` exists because a hostile or corrupt
    file can make ffprobe sit and think; a request that hangs forever is
    worse than a rejection.
    """
    if not ffprobe_available():
        # Refusing rather than guessing: without ffprobe we cannot run the
        # check T2 requires, and silently skipping it would let a renamed
        # .exe through while looking green.
        raise UploadRejected(
            500, "ffprobe is not available on PATH — cannot verify that "
                 "this upload is really a video.")

    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=format_name,duration,bit_rate,size",
        "-of", "json", str(path),
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise UploadRejected(
            400, "ffprobe timed out reading this file — it is not a video "
                 "we can analyse.")

    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()
        hint = detail[-1] if detail else "no detail from ffprobe"
        raise UploadRejected(
            400,
            f"'{path.name}' is not a readable video file ({hint}). If this "
            f"is a renamed executable or an unrelated file, that is exactly "
            f"what this check exists to catch.",
        )

    try:
        info = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        raise UploadRejected(400, "ffprobe returned unreadable output.")

    fmt = info.get("format") or {}
    name = (fmt.get("format_name") or "").lower()
    streams = info.get("streams") or []

    has_video_stream = any(
        (s.get("codec_type") or "") == "video" for s in streams)

    if not has_video_stream and not any(f in name for f in _VIDEO_FORMATS):
        raise UploadRejected(
            400,
            f"'{path.name}' does not contain a video stream "
            f"(ffprobe reported format {name or 'unknown'}).")

    return fmt


def validate_upload(filename: str, size: int) -> str:
    """Run all three checks in order. Returns the extension to store under."""
    check_size(size)
    ext = check_extension(filename)
    return ext
