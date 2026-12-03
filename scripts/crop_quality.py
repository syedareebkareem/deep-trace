"""
scripts/crop_quality.py — how good are the training crops, really?

WHY THIS EXISTS
    Eyeballing six images proves nothing. This runs the SAME YuNet detector
    used to make the crops over a large random sample and answers two
    questions with numbers:

      1. IS THERE A FACE?   If detection now fails on a crop we produced by
                            detecting a face, the crop is unusable — the
                            model would be trained on background.

      2. IS IT CENTRED?     A face pushed to the edge means the 1.3x margin
                            expansion landed badly. The model still learns,
                            but it wastes capacity on background pixels and
                            a supervisor will notice.

MEASUREMENTS
    detected      fraction of sampled crops where YuNet finds a face
    offset        distance from crop centre to detected-face centre,
                  as a fraction of the crop's half-diagonal (0 = dead
                  centre, 1.0 = at the corner)
    face_ratio    detected face height / crop height — how much of the
                  crop the face actually fills

Run:
    .venv\\Scripts\\python.exe scripts\\crop_quality.py --sample 400
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.archive import git_commit, relativise, tool_versions  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from backend.pipeline.faces import FaceCropper, expand_box  # noqa: E402

CROPS_ROOT = ROOT / "data" / "training" / "crops"
DEFAULT_OUT = ROOT / "evidence" / "metrics" / "crop_quality.json"


def sample_crops(n: int, seed: int) -> list[Path]:
    """Random sample across ALL split/label groups, so no group dominates."""
    all_files = sorted(CROPS_ROOT.rglob("*.jpg"))
    if not all_files:
        raise FileNotFoundError(
            f"no crops under {CROPS_ROOT} — run scripts/"
            f"prepare_training_data.py first"
        )
    # stratify: sample proportionally from each group
    groups: dict[str, list[Path]] = {}
    for p in all_files:
        key = f"{p.parents[1].name}/{p.parent.name}"   # split/label
        groups.setdefault(key, []).append(p)

    rng = random.Random(seed)
    out: list[Path] = []
    for key in sorted(groups):
        pool = groups[key]
        take = max(1, round(n * len(pool) / len(all_files)))
        out.extend(rng.sample(pool, min(take, len(pool))))
    rng.shuffle(out)
    return out[:n]


def analyse(paths: list[Path], cropper: FaceCropper) -> dict[str, Any]:
    t0 = time.time()
    detected = 0
    offsets: list[float] = []
    face_ratios: list[float] = []
    unreadable: list[str] = []
    failures: list[str] = []

    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            unreadable.append(relativise(p, ROOT))
            continue

        h, w = img.shape[:2]
        res = cropper.process(img, frame_index=0)
        if res.status != "ok" or res.crop is None:
            failures.append(relativise(p, ROOT))
            continue

        detected += 1
        chosen = res.chosen
        assert chosen is not None, "status ok but no chosen box"

        # The crop IS the frame here — we re-ran detection on it. expand_box
        # preserves the centre unless CLIPPING shifts it, so mapping the face
        # centre through the grown box isolates exactly that shift.
        grown = expand_box(chosen, margin=cropper.margin,
                           frame_w=w, frame_h=h)
        fx = (chosen.x + chosen.w / 2.0 - grown.x) / grown.w
        fy = (chosen.y + chosen.h / 2.0 - grown.y) / grown.h
        # 0 = dead centre of the crop, 1.0 = corner
        offset = float(np.hypot(fx - 0.5, fy - 0.5) / np.hypot(0.5, 0.5))
        offsets.append(min(offset, 1.0))
        # both boxes are in crop coordinates now, so this ratio is meaningful
        face_ratios.append(float(chosen.h / grown.h))

    n = len(paths)
    offs = np.asarray(offsets) if offsets else np.zeros(0)
    ratios = np.asarray(face_ratios) if face_ratios else np.zeros(0)

    return {
        "sampled": n,
        "detected": detected,
        "detection_rate": round(detected / n, 6) if n else 0.0,
        "unreadable": len(unreadable),
        "unreadable_files": unreadable[:20],
        "not_detected": len(failures),
        "not_detected_files": failures[:20],
        "centring": {
            "mean_offset": round(float(offs.mean()), 4) if offs.size else None,
            "median_offset": round(float(np.median(offs)), 4) if offs.size else None,
            "p95_offset": round(float(np.percentile(offs, 95)), 4) if offs.size else None,
            "max_offset": round(float(offs.max()), 4) if offs.size else None,
            "note": "0 = dead centre, 1.0 = corner of the crop",
        },
        "face_fill": {
            "mean_face_height_ratio": round(float(ratios.mean()), 4) if ratios.size else None,
            "median_face_height_ratio": round(float(np.median(ratios)), 4) if ratios.size else None,
            "note": "detected face height / crop height",
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--sample", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--no-write", action="store_true",
                    help="print only, do not write a record")
    args = ap.parse_args(argv)

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print(f"Sampling up to {args.sample} crops (seed {args.seed})...")
    try:
        paths = sample_crops(args.sample, args.seed)
    except FileNotFoundError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"  got {len(paths)} crops")

    cropper = FaceCropper()
    stats = analyse(paths, cropper)

    print(f"\n  detection rate : {stats['detection_rate'] * 100:.2f}% "
          f"({stats['detected']}/{stats['sampled']})")
    print(f"  unreadable     : {stats['unreadable']}")
    print(f"  no face found  : {stats['not_detected']}")
    c = stats["centring"]
    print(f"  centring       : mean {c['mean_offset']}  "
          f"median {c['median_offset']}  p95 {c['p95_offset']}  "
          f"max {c['max_offset']}")
    f = stats["face_fill"]
    print(f"  face fills     : mean {f['mean_face_height_ratio']}  "
          f"median {f['median_face_height_ratio']} of crop height")

    if stats["not_detected"]:
        print("\n  crops with no detectable face:")
        for p in stats["not_detected_files"][:10]:
            print(f"    - {p}")

    if args.no_write:
        return 0

    record = {
        "phase": "P2.1",
        "task": "2.1.2 (crop quality)",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sample_size": len(paths),
        "seed": args.seed,
        "detector": "YuNet face_detection_yunet_2023mar.onnx",
        "stats": stats,
        "git": git_commit(),
        "tools": tool_versions(),
    }
    out = args.out
    if out.exists():
        print(f"\nFAILED: {out} already exists — refusing to overwrite "
              f"(pass --no-write or a new --out).", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\n  written: {relativise(out, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
