"""
scripts/build_subset.py — P2.1 task 2.1.1 (subset) feeding task 2.1.2 (crops).

WHAT: pick 700 real + 700 fake videos OUT OF the existing leakage-safe
      split, so training uses a balanced, method-diverse sample.

WHY NOT JUST USE EVERYTHING
    The natural dataset is 1000 real : 2000 fake — a 1:2 imbalance. Training
    on that teaches the model to lean toward "fake" because it sees more of
    it, which distorts the decision threshold we later calibrate against
    (task 1.4.4). A 700:700 sample is balanced 50:50.

    The plan also specifies 700+700 for the first run: a small, cheap first
    attempt surfaces bugs before we spend Kaggle GPU quota.

THREE RULES, ALL ENFORCED AND TESTED
  1. SPLIT IS INHERITED, NEVER REDRAWN
     Selection only picks WITHIN the splits that `ffpp_c23_split.json`
     already assigned. Re-drawing here would undo the leakage guard from
     task 2.1.3.
  2. ONE FILE PER STEM
     A fake stem like `000_003` has up to 5 files (one per method). We take
     exactly one, so identical source footage never appears twice in the
     sample.
  3. METHODS SPREAD EVENLY
     FF++ has 6 manipulation methods. If we took whichever files came first,
     the sample could be dominated by one or two methods — and the model
     would then fail on the methods it barely saw. We target ~117 per method
     (700 / 6).

DETERMINISM
    Sorted inputs + a seeded RNG => byte-identical selection every run.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.archive import git_commit  # noqa: E402

from backend.training.split import (  # noqa: E402
    LABELS,
    LABEL_FAKE,
    LABEL_REAL,
    SPLITS,
    SplitManifest,
)

SPLIT_PATH = ROOT / "data" / "splits" / "ffpp_c23_split.json"
OUT_PATH = ROOT / "data" / "splits" / "train_subset_700x700.json"
DATASET_ROOT = ROOT / "data" / "datasets" / "FaceForensics++_C23"

N_REAL = 700
N_FAKE = 700
SEED = 42
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


class SubsetError(ValueError):
    """Raised when a valid subset cannot be produced."""


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def method_of(relpath: str) -> str:
    """'fake/Deepfakes/000_003.mp4' -> 'Deepfakes'."""
    parts = Path(relpath).parts
    if len(parts) < 3 or parts[0].lower() != LABEL_FAKE:
        raise SubsetError(f"not a fake path: {relpath}")
    return parts[1]


def allocate(total: int, ratios: dict[str, float]) -> dict[str, int]:
    """Cut `total` across splits at the ratios, remainder to the last split.

    Two guards, both learned from failing tests:
      - `round()` can starve a later split (0.15*3 rounds to 0), so each cut
        is clamped to leave >= 1 item for this split and >= 1 for each split
        still to come. Only possible when total >= len(SPLITS).
      - `acc*total` is a CUMULATIVE cut point, so parts are taken as
        differences — never as the raw cumulative (that gave val 595 of 700).
    """
    if total < len(SPLITS):
        raise SubsetError(f"cannot spread {total} items over {len(SPLITS)} splits")

    n = len(SPLITS)
    bounds = [0]
    acc = 0.0
    for idx in range(n - 1):
        acc += ratios[SPLITS[idx]]
        cut = int(round(acc * total))
        min_cut = bounds[-1] + 1
        max_cut = total - (n - idx - 1)
        cut = max(min_cut, min(cut, max_cut))
        bounds.append(cut)
    bounds.append(total)

    out = {SPLITS[i]: bounds[i + 1] - bounds[i] for i in range(n)}
    for s, v in out.items():
        if v < 1:
            raise SubsetError(f"allocation starved split {s!r}: {out}")
    return out


def spread_evenly(count: int, items: list[str]) -> dict[str, int]:
    """Distribute `count` slots across `items` as evenly as possible."""
    if not items:
        raise SubsetError("cannot spread across an empty item list")
    base, rem = divmod(count, len(items))
    return {k: base + (1 if i < rem else 0) for i, k in enumerate(items)}


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #
def build_subset(
    manifest: SplitManifest,
    n_real: int = N_REAL,
    n_fake: int = N_FAKE,
    seed: int = SEED,
    dataset_root: Path = DATASET_ROOT,
) -> dict[str, Any]:
    rng = random.Random(seed)
    real_targets = allocate(n_real, RATIOS)
    fake_targets = allocate(n_fake, RATIOS)

    chosen: list[dict[str, str]] = []

    # ---------------- real: one file per stem, 1:1 with real units -------- #
    for split in SPLITS:
        stems = sorted(manifest.ids(split, LABEL_REAL))
        if len(stems) < real_targets[split]:
            raise SubsetError(
                f"{split}: need {real_targets[split]} real, only "
                f"{len(stems)} available in the inherited split"
            )
        rng.shuffle(stems)
        for stem in stems[:real_targets[split]]:
            files = manifest.unit_files.get(stem, [])
            if len(files) != 1:
                raise SubsetError(
                    f"real unit {stem!r} should have exactly 1 file, "
                    f"got {len(files)}"
                )
            chosen.append({"split": split, "label": LABEL_REAL,
                           "stem": stem, "method": "", "path": files[0]})

    # ---------------- fake: one file per stem, methods spread evenly ------ #
    for split_idx, split in enumerate(SPLITS):
        split_stems = sorted(manifest.ids(split, LABEL_FAKE))
        # stem -> methods it offers, within THIS split only
        stem_methods: dict[str, list[str]] = {}
        for stem in split_stems:
            files = manifest.unit_files.get(stem, [])
            if not files:
                raise SubsetError(f"fake unit {stem!r} has no files")
            stem_methods[stem] = sorted(method_of(f) for f in files)

        all_methods = sorted({m for ms in stem_methods.values() for m in ms})
        # Rotate which methods come first. Without this, every split gives
        # its remainder slots to the alphabetically-first methods, so they
        # accumulate and the tail methods end up with far fewer videos.
        offset = split_idx * len(all_methods) // len(SPLITS)
        order = all_methods[offset:] + all_methods[:offset]
        targets = spread_evenly(fake_targets[split], order)

        used: set[str] = set()
        for method in all_methods:
            # stems that offer this method and are still free
            pool = sorted(s for s, ms in stem_methods.items()
                          if method in ms and s not in used)
            need = targets[method]
            if len(pool) < need:
                raise SubsetError(
                    f"{split}/{method}: need {need} stems, only {len(pool)} "
                    f"available without reusing a stem"
                )
            rng.shuffle(pool)
            for stem in pool[:need]:
                used.add(stem)
                # the specific file for this method
                fp = next(f for f in manifest.unit_files[stem]
                          if method_of(f) == method)
                chosen.append({"split": split, "label": LABEL_FAKE,
                               "stem": stem, "method": method, "path": fp})

    # ---------------- validation ------------------------------------------ #
    _validate(chosen, manifest, real_targets, fake_targets, dataset_root)

    by_split_label = Counter((c["split"], c["label"]) for c in chosen)
    method_counts = Counter(c["method"] for c in chosen if c["label"] == LABEL_FAKE)

    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "n_real": n_real,
        "n_fake": n_fake,
        "ratios": RATIOS,
        "targets": {"real": real_targets, "fake": fake_targets},
        "counts": {f"{s}/{l}": by_split_label[(s, l)]
                   for s in SPLITS for l in LABELS},
        "method_distribution": dict(sorted(method_counts.items())),
        "git": git_commit(),
        "source_split": str(SPLIT_PATH.relative_to(ROOT)),
        "items": sorted(chosen, key=lambda c: (c["split"], c["label"],
                                               c["method"], c["stem"])),
    }


def _validate(chosen: list[dict[str, str]], manifest: SplitManifest,
              real_targets: dict[str, int],
              fake_targets: dict[str, int],
              dataset_root: Path = DATASET_ROOT) -> None:
    issues: list[str] = []

    # R1: every pick must already belong to that split in the inherited split
    for c in chosen:
        if c["stem"] not in manifest.ids(c["split"], c["label"]):
            issues.append(
                f"SPLIT OVERRIDE: {c['stem']!r} picked for {c['split']} but "
                f"the leakage-safe split says otherwise"
            )

    # R2: one file per fake stem across the WHOLE sample
    fake_stems = [c["stem"] for c in chosen if c["label"] == LABEL_FAKE]
    dupes = [s for s, n in Counter(fake_stems).items() if n > 1]
    for d in sorted(dupes):
        issues.append(f"DUPLICATE STEM: {d!r} appears {fake_stems.count(d)}x")

    # R3: counts match targets exactly
    got = Counter((c["split"], c["label"]) for c in chosen)
    for s in SPLITS:
        if got[(s, LABEL_REAL)] != real_targets[s]:
            issues.append(f"real count mismatch in {s}: "
                          f"{got[(s, LABEL_REAL)]} != {real_targets[s]}")
        if got[(s, LABEL_FAKE)] != fake_targets[s]:
            issues.append(f"fake count mismatch in {s}: "
                          f"{got[(s, LABEL_FAKE)]} != {fake_targets[s]}")

    # R4: methods present
    methods = {c["method"] for c in chosen if c["label"] == LABEL_FAKE}
    if len(methods) < 6:
        issues.append(f"only {len(methods)} manipulation methods present: "
                      f"{sorted(methods)}")

    # R5: every referenced file exists
    for c in chosen:
        if not (dataset_root / c["path"]).exists():
            issues.append(f"MISSING FILE: {c['path']}")

    if issues:
        raise SubsetError("subset failed validation:\n  " + "\n  ".join(issues))


# --------------------------------------------------------------------------- #
def main() -> int:
    print("Building training subset (P2.1 task 2.1.1)", flush=True)
    manifest = SplitManifest.load(SPLIT_PATH)
    print(f"  inherited split: {manifest.total()} units, "
          f"problems={manifest.problems() or 'none'}", flush=True)

    sub = build_subset(manifest)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(sub, indent=2, sort_keys=True),
                        encoding="utf-8")

    print(f"\n  saved: {OUT_PATH.relative_to(ROOT)}")
    print(f"  real={sub['n_real']}  fake={sub['n_fake']}  "
          f"total={len(sub['items'])}")
    print(f"  per split/label: {sub['counts']}")
    print(f"  method spread:   {sub['method_distribution']}")
    print(f"  validation:      PASSED (split inherited, one file per stem, "
          f"all 6 methods, all files exist)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SubsetError as exc:
        print(f"\nFAILED:\n{exc}", file=sys.stderr)
        raise SystemExit(1)
