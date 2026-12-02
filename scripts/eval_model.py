"""
scripts/eval_model.py — P2.1 task 2.1.6 (evaluation harness).

WHAT: scores a trained checkpoint on a held-out crop split and writes the
      metrics the model card will quote — accuracy, precision, recall, F1,
      ROC-AUC and the confusion matrix.

WHY IT IS A SCRIPT AND NOT A NOTEBOOK CELL
    A notebook cell can be re-run with a different threshold and quietly
    overwrite the previous numbers. This script takes the checkpoint and
    split as ARGUMENTS and writes a NEW timestamped JSON each time, so two
    evaluations of the same model coexist. Evidence must not be replaceable.

WHY THE SPLIT IS BAKED INTO THE DIRECTORY LAYOUT
    Crops live at data/training/crops/<split>/<label>/ — the leakage guard
    from task 2.1.3 is enforced by the filesystem. There is no flag that
    could accidentally evaluate on training data, because there is no way to
    name a different folder.

WHAT IT DELIBERATELY DOES NOT DO
    - It does not tune the threshold. 0.5 is reported as the DEFAULT, and
      task 1.4.4 (calibration) will pick a justified one afterwards.
    - It does not average over videos. These are per-crop metrics; video-level
      numbers come from aggregate.analyze_video and are reported separately.
      Conflating the two is how deepfake results get overstated.

USAGE
    .venv\\Scripts\\python.exe scripts\\eval_model.py \\
        --checkpoint models\\deeptrace_xception_v1.pt --split test

    .venv\\Scripts\\python.exe scripts\\eval_model.py --help
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.archive import git_commit, sha256, tool_versions  # noqa: E402

from backend.pipeline.infer import (  # noqa: E402
    INPUT_SIZE,
    LABELS,
    MODEL_NAME,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    FramePredictor,
    preprocess_crop,
)
from backend.training.metrics import classification_report  # noqa: E402
from backend.training.split import SPLITS  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

CROPS_ROOT = ROOT / "data" / "training" / "crops"
DEFAULT_OUT_DIR = ROOT / "evidence" / "metrics"
BATCH_SIZE = 64


def relativise(path: Path) -> str:
    """Repo-relative path when possible, absolute otherwise.

    `Path.relative_to` RAISES for a path outside the repo — and a checkpoint
    can legitimately live anywhere (a temp download, a Kaggle artifact dir).
    Recording the path must never be the thing that aborts an evaluation.
    """
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------- #
# loading crops
# --------------------------------------------------------------------------- #
def list_crops(split: str, label: str) -> list[Path]:
    """All crop files for one (split, label), sorted for determinism."""
    d = CROPS_ROOT / split / label
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir()
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def load_crop(path: Path) -> np.ndarray:
    """Read a crop as BGR — the format `preprocess_crop` expects."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"could not read crop: {path}")
    return img


def gather_split(
    split: str,
    labels: tuple[str, ...] = LABELS,
) -> tuple[list[Path], np.ndarray]:
    """Every crop in a split, with its 0/1 label.

    Returns paths and labels aligned index-for-index.
    """
    paths: list[Path] = []
    ys: list[int] = []
    for idx, label in enumerate(labels):
        found = list_crops(split, label)
        if not found:
            raise FileNotFoundError(
                f"no crops at {CROPS_ROOT / split / label}\n"
                f"  Run scripts/prepare_training_data.py first, or check "
                f"--split (one of {list(SPLITS)})."
            )
        paths.extend(found)
        ys.extend([idx] * len(found))
    return paths, np.asarray(ys, dtype=np.int64)


# --------------------------------------------------------------------------- #
# batched scoring
# --------------------------------------------------------------------------- #
def score_paths(
    predictor: FramePredictor,
    paths: list[Path],
    batch_size: int = BATCH_SIZE,
    progress: bool = True,
) -> np.ndarray:
    """P(fake) for every path, in batches. Returns shape (len(paths),).

    Batched for speed, but the result is identical to calling
    `predictor.predict_crop` per image — same preprocessing, same softmax,
    same column-1 = P(fake) convention. That equivalence is pinned by a test.
    """
    scores = np.empty(len(paths), dtype=np.float64)
    t0 = time.time()

    for start in range(0, len(paths), batch_size):
        chunk = paths[start:start + batch_size]
        batch = np.stack([preprocess_crop(load_crop(p)) for p in chunk])
        tensor = torch.from_numpy(batch).to(predictor.device)
        with torch.no_grad():
            logits = predictor.model(tensor)

        # softmax -> column 1 is P(fake), matching predict_crop()
        raw = logits.detach().cpu().numpy()
        e = np.exp(raw - raw.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        scores[start:start + len(chunk)] = probs[:, 1]

        if progress and (start // batch_size) % 10 == 0:
            done = start + len(chunk)
            rate = done / max(time.time() - t0, 1e-9)
            eta = (len(paths) - done) / max(rate, 1e-9)
            print(f"    {done:>6}/{len(paths)} crops | "
                  f"{rate:,.0f}/s | eta {eta:.0f}s", flush=True)

    return scores


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def evaluate(
    checkpoint: Path,
    split: str = "test",
    threshold: float = 0.5,
    batch_size: int = BATCH_SIZE,
) -> dict[str, Any]:
    """Run one evaluation and return the full record (not yet written)."""
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"checkpoint not found: {checkpoint}\n"
            f"  Train one on Kaggle first (plan P2.1 task 2.1.4)."
        )

    print(f"  checkpoint : {checkpoint}", flush=True)
    print(f"  split      : {split}", flush=True)

    # the honesty gate: raises UntrainedModelError if provenance is missing
    predictor = FramePredictor.from_checkpoint(checkpoint)
    prov = predictor.provenance
    print(f"  provenance : dataset={prov.dataset!r} "
          f"trained_at={prov.trained_at} epochs={prov.epochs}", flush=True)

    paths, y_true = gather_split(split)
    print(f"  crops      : {len(paths)} "
          f"({int((y_true == 0).sum())} real, "
          f"{int((y_true == 1).sum())} fake)", flush=True)

    t0 = time.time()
    y_score = score_paths(predictor, paths, batch_size=batch_size)
    elapsed = time.time() - t0
    print(f"  scored     : {len(paths)} crops in {elapsed:.1f}s "
          f"({len(paths) / max(elapsed, 1e-9):,.0f}/s)", flush=True)

    report = classification_report(y_true, y_score, threshold=threshold)

    # per-label score summary — useful for eyeballing separability
    summary = {
        label: {
            "n": int((y_true == i).sum()),
            "mean_score": float(y_score[y_true == i].mean()),
            "min_score": float(y_score[y_true == i].min()),
            "max_score": float(y_score[y_true == i].max()),
        }
        for i, label in enumerate(LABELS)
    }

    return {
        "phase": "P2.1",
        "task": "2.1.6",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": relativise(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "split": split,
        "threshold": threshold,
        "threshold_note": "default 0.5; NOT yet calibrated (task 1.4.4 open)",
        "model": {
            "architecture": MODEL_NAME,
            "input_size": INPUT_SIZE,
            "normalize_mean": list(NORMALIZE_MEAN),
            "normalize_std": list(NORMALIZE_STD),
            "labels": list(LABELS),
        },
        "checkpoint_provenance": prov.to_dict(),
        "n_crops": len(paths),
        "score_summary": summary,
        "metrics": report.to_dict(),
        "metrics_pretty": report.pretty(),
        "elapsed_seconds": round(elapsed, 2),
        "git": git_commit(),
        "tools": tool_versions(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Evaluate a DeepTrace checkpoint on a held-out crop split.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Crops must exist at data/training/crops/<split>/<label>/.\n"
               "Run scripts/prepare_training_data.py to create them.",
    )
    ap.add_argument("--checkpoint", required=True, type=Path,
                    help="path to a .pt saved WITH deeptrace_meta provenance")
    ap.add_argument("--split", default="test", choices=list(SPLITS),
                    help="which held-out split to score (default: test)")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="decision threshold for the confusion matrix "
                         "(default 0.5 — calibrated later in task 1.4.4)")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--out", type=Path, default=None,
                    help="output JSON (default: evidence/metrics/"
                         "eval_<split>_<timestamp>.json)")
    args = ap.parse_args(argv)

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # Check this FIRST: refusing to write after minutes of scoring would
    # waste the whole run. Fail fast, before any work starts.
    out = args.out
    if out is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = DEFAULT_OUT_DIR / f"eval_{args.split}_{stamp}.json"
    if out.exists():
        print(f"\nFAILED: {out} already exists — refusing to overwrite it. "
              f"Pass --out for a new file.", file=sys.stderr)
        return 1

    try:
        record = evaluate(args.checkpoint, split=args.split,
                          threshold=args.threshold,
                          batch_size=args.batch_size)
    except FileNotFoundError as exc:
        print(f"\nFAILED: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # UntrainedModelError lands here with its full explanation
        print(f"\nFAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, sort_keys=True),
                   encoding="utf-8")

    print()
    print(record["metrics_pretty"])
    print(f"\n  written: {relativise(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
