"""
scripts/prepare_training_data.py — P2.1 task 2.1.2

WHAT: turn the 1400 selected videos into ~49,000 labelled 299x299 face
      crops, ready for a Kaggle GPU training run.

WHY CROP LOCALLY AND UPLOAD (decision recorded 2026-12-02)
    - reuses P1.1 sampling and P1.2 detection that are already tested
      (100% detection on the test kit, 60.8 ms/frame)
    - ~1 GB of crops uploads far faster than ~16 GB of video
    - crops are CACHED: P2.2's A/B preprocessing experiments re-read them
      instead of redoing hours of CPU work

OUTPUT LAYOUT (what the training notebook reads)
    data/training/crops/<split>/<label>/<stem>_f<frame>.jpg
        e.g. crops/train/fake/000_003_f000015.jpg

    The SPLIT is baked into the path, so the notebook cannot accidentally
    train on test data by pointing at the wrong folder — the leakage guard
    from task 2.1.3 is enforced by the directory structure itself.

STREAMING, NOT TWO-PHASE
    We decode -> detect -> crop -> write in one pass rather than dumping
    49,000 intermediate frame JPEGs first. That halves disk usage and
    removes a whole class of "did I clean up the temp frames?" bugs.

RESUMABLE
    Each video writes a `.done` marker only after it finishes. A crashed
    run resumes where it stopped instead of redoing 1.5 hours of work.
    Nothing is ever deleted — markers are additive.

THE P1.2 INVARIANT HOLDS HERE TOO
    frames_with_face + frames_without_face == frames_sampled
    (recorded per video in the manifest, and asserted at the end)
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.archive import git_commit, sha256, tool_versions  # noqa: E402

import cv2  # noqa: E402

from backend.pipeline.faces import FaceCropper  # noqa: E402

SUBSET_PATH = ROOT / "data" / "splits" / "train_subset_700x700.json"
DATASET_ROOT = ROOT / "data" / "datasets" / "FaceForensics++_C23"
OUT_ROOT = ROOT / "data" / "training"
CROPS_DIR = OUT_ROOT / "crops"
STATE_DIR = OUT_ROOT / "state"
MANIFEST_PATH = OUT_ROOT / "manifest.json"

SAMPLE_EVERY = 15          # matches P1.1 default and the evidence chains
JPEG_QUALITY = 95

# Hard decode timeouts. Without them a stalled stream blocks cap.read()
# indefinitely: on fake/FaceSwap/761_766.mp4 OpenCV printed its own
# "Stream timeout triggered after 216042 ms" warning and then NEVER
# returned, freezing a 1400-video job for 35 minutes at video #601.
# (ffprobe read the same file instantly, so the file was not corrupt —
# the OpenCV/ffmpeg reader simply wedged.)
OPEN_TIMEOUT_MS = 20_000
READ_TIMEOUT_MS = 20_000


def open_video(video: Path) -> cv2.VideoCapture:
    """Open a video with hard open/read timeouts.

    A timeout turns a stall into a normal failure: the read returns False,
    `process_video` raises, the file is recorded in the manifest's error
    list, and the batch moves on. Nothing is skipped silently.
    """
    try:
        return cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS,
        ])
    except (cv2.error, TypeError):
        # backend rejected the params array — fall back to the plain open
        return cv2.VideoCapture(str(video))


def log(msg: str) -> None:
    print(msg, flush=True)


def video_out_dir(split: str, label: str) -> Path:
    d = CROPS_DIR / split / label
    d.mkdir(parents=True, exist_ok=True)
    return d


def marker_path(split: str, label: str, stem: str) -> Path:
    d = STATE_DIR / f"{split}__{label}"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{stem}.done"


# --------------------------------------------------------------------------- #
def process_video(
    video: Path,
    split: str,
    label: str,
    stem: str,
    cropper: FaceCropper,
    sample_every: int = SAMPLE_EVERY,
) -> dict[str, Any]:
    """Decode -> sample -> detect -> crop -> write, in a single pass."""
    cap = open_video(video)
    if not cap.isOpened():
        raise IOError(f"could not open video: {video}")

    out_dir = video_out_dir(split, label)
    written: list[str] = []
    no_face = 0
    sampled = 0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % sample_every == 0:
                sampled += 1
                res = cropper.process(frame, frame_index=idx)
                if res.status == "ok" and res.crop is not None:
                    name = f"{stem}_f{idx:06d}.jpg"
                    path = out_dir / name
                    if not cv2.imwrite(str(path), res.crop,
                                       [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                        raise IOError(f"failed to write crop {path}")
                    written.append(name)
                else:
                    no_face += 1
            idx += 1
    finally:
        cap.release()

    if sampled == 0:
        raise ValueError(f"video yielded 0 sampled frames: {video}")
    if len(written) + no_face != sampled:
        raise AssertionError(
            f"P1.2 invariant broken for {video.name}: "
            f"{len(written)} + {no_face} != {sampled}"
        )

    return {
        "video": str(video.relative_to(DATASET_ROOT)),
        "split": split,
        "label": label,
        "stem": stem,
        "source_frames": idx,
        "frames_sampled": sampled,
        "frames_with_face": len(written),
        "frames_without_face": no_face,
        "crops": written,
    }


# --------------------------------------------------------------------------- #
def main() -> int:
    t0 = time.time()
    log("P2.1 task 2.1.2 — preparing training crops")
    log(f"  subset : {SUBSET_PATH.relative_to(ROOT)}")
    log(f"  output : {CROPS_DIR.relative_to(ROOT)}")
    log(f"  sample : every {SAMPLE_EVERY}th frame")
    log("")

    if not SUBSET_PATH.exists():
        log("  subset not built — run scripts/build_subset.py first")
        return 1
    if not DATASET_ROOT.exists():
        log(f"  dataset missing: {DATASET_ROOT}")
        return 1

    subset = json.loads(SUBSET_PATH.read_text(encoding="utf-8"))
    items = subset["items"]
    cropper = FaceCropper()

    results: list[dict[str, Any]] = []
    skipped = 0
    errors: list[str] = []

    for n, item in enumerate(items, 1):
        split, label, stem = item["split"], item["label"], item["stem"]
        marker = marker_path(split, label, stem)

        if marker.exists():
            skipped += 1
            results.append(json.loads(marker.read_text(encoding="utf-8")))
            continue

        video = DATASET_ROOT / item["path"]
        try:
            rec = process_video(video, split, label, stem, cropper)
        except Exception as exc:            # keep going: one bad file ≠ abort
            errors.append(f"{item['path']}: {type(exc).__name__}: {exc}")
            continue

        rec["source_sha256"] = sha256(video, max_bytes=8 * 1024 * 1024)
        marker.write_text(json.dumps(rec), encoding="utf-8")
        results.append(rec)

        if n % 50 == 0 or n == len(items):
            done = len(results)
            crops = sum(r["frames_with_face"] for r in results)
            rate = n / max(time.time() - t0, 1e-9)
            eta = (len(items) - n) / max(rate, 1e-9)
            log(f"  {n:>4}/{len(items)} videos | {crops:>6} crops | "
                f"{rate * 60:.1f} vid/min | eta {eta / 60:.0f} min")

    if errors:
        log(f"\n  {len(errors)} video(s) failed:")
        for e in errors[:10]:
            log(f"    - {e}")

    if not results:
        log("\n  no videos processed — aborting")
        return 1

    # ---------------- aggregate + validate -------------------------------- #
    total_sampled = sum(r["frames_sampled"] for r in results)
    total_with = sum(r["frames_with_face"] for r in results)
    total_without = sum(r["frames_without_face"] for r in results)
    assert total_with + total_without == total_sampled, "P1.2 invariant broken"

    counts: dict[str, dict[str, int]] = {}
    for r in results:
        counts.setdefault(r["split"], {}).setdefault(r["label"], 0)
        counts[r["split"]][r["label"]] += r["frames_with_face"]

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "phase": "P2.1",
        "task": "2.1.2",
        "sample_every": SAMPLE_EVERY,
        "jpeg_quality": JPEG_QUALITY,
        "crop_size": [299, 299],
        "detector": "YuNet face_detection_yunet_2023mar.onnx",
        "margin": cropper.margin,
        "output_layout": "crops/<split>/<label>/<stem>_f<frame>.jpg",
        "videos_total": len(items),
        "videos_processed": len(results),
        "videos_resumed_from_markers": skipped,
        "videos_failed": len(errors),
        "errors": errors,
        "totals": {
            "frames_sampled": total_sampled,
            "frames_with_face": total_with,
            "frames_without_face": total_without,
            "crops_written": total_with,
            "invariant_holds": True,
        },
        "crops_per_split_label": counts,
        "elapsed_seconds": round(time.time() - t0, 1),
        "git": git_commit(),
        "tools": tool_versions(),
        "per_video": results,
    }
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True),
                             encoding="utf-8")

    log("")
    log(f"  DONE in {manifest['elapsed_seconds'] / 60:.1f} min")
    log(f"  videos      : {len(results)} processed, {skipped} resumed, "
        f"{len(errors)} failed")
    log(f"  crops       : {total_with} written  "
        f"(no face in {total_without} of {total_sampled} sampled)")
    log(f"  invariant   : {total_with} + {total_without} == {total_sampled}  OK")
    log(f"  per split   : {counts}")
    log(f"  manifest    : {MANIFEST_PATH.relative_to(ROOT)}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
