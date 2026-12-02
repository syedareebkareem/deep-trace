"""
backend/training/split.py — Phase P2.1, Task 2.1.3

WHAT: divide the FaceForensics++ videos into train / val / test, and prove
      afterwards that the division leaked nothing.

WHY SPLIT BY VIDEO AND NEVER BY FRAME
    A deepfake video yields ~20-40 sampled frames, and neighbouring frames
    are nearly identical — same face, same lighting, same compression
    artefacts, often the same pose.

    If you split at the FRAME level, frame 12 of video 016 can land in train
    while frame 13 lands in test. The model then "recognises" the test video
    it has effectively already seen. Accuracy soars — and measures nothing.
    This is the single most common way deepfake results are inflated.

    So the unit of assignment is the VIDEO: every frame from one video goes
    to exactly one split. `check_leakage()` enforces this after the fact,
    because a guarantee you cannot test is not a guarantee.

WHY THE UNIT IS THE STEM, NOT THE FILE  (learned the hard way — see below)
    FF++ stores the same source footage once per manipulation method:

        fake/Deepfakes/000_003.mp4
        fake/FaceSwap/000_003.mp4
        fake/Face2Face/000_003.mp4      <- all three derive from videos
        fake/NeuralTextures/000_003.mp4     {000, 003}: same background,
        fake/FaceShifter/000_003.mp4          same pose, same illumination.

    Assigning these FILES independently would put the same footage in train
    and test under different filenames — content leakage that no filename
    comparison would catch. (Our first version of this module raised on the
    duplicate instead of grouping it; running it on the real dataset is what
    surfaced the issue.)

    So the assignment unit is the STEM `000_003`, and every file sharing
    that stem moves together. Measured on the real dataset: 6000 fake files
    collapse to 2000 stems (1000 appear in 5 methods, 1000 in 1).

KNOWN LIMITATION — IDENTITY OVERLAP (read this before citing results)
    `real/000.mp4` and `fake/*/000_003.mp4` both involve person 000, but
    they are different stems, so they CAN land in different splits.

    We cannot group them: with 1000 identities and ~6000 pairings, that
    graph collapses into a single connected component, leaving nothing to
    split. This is a property of the paired dataset, not an oversight.

    Consequence: our numbers are IN-DOMAIN on FF++, matching the standard
    protocol used by the FF++ paper. They do NOT measure how the model
    performs on unseen identities — that is a separate, harder question,
    and we do not claim to answer it here. See docs/model-card.md.

DETERMINISM
    Given the same input list and the same seed, the split is identical
    every time (inputs are sorted before shuffling). Re-running produces
    byte-identical manifests — required for reproducible experiments.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

# label vocabulary — index 0 = real, index 1 = fake (matches infer.LABELS)
LABEL_REAL = "real"
LABEL_FAKE = "fake"
LABELS = (LABEL_REAL, LABEL_FAKE)

SPLIT_TRAIN = "train"
SPLIT_VAL = "val"
SPLIT_TEST = "test"
SPLITS = (SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST)

# plan task 2.1.1 suggests a ~700+700 subset; ratios are the general form
DEFAULT_RATIOS: dict[str, float] = {SPLIT_TRAIN: 0.70,
                                    SPLIT_VAL: 0.15,
                                    SPLIT_TEST: 0.15}
DEFAULT_SEED = 42


class SplitError(ValueError):
    """Raised when a split cannot be built or would be invalid."""


# --------------------------------------------------------------------------- #
# path -> (unit stem, label)
# --------------------------------------------------------------------------- #
def video_id(path: str | Path) -> str:
    """Stem of the video file: the ASSIGNMENT UNIT.

        'real/999.mp4'                  -> '999'
        'fake/Deepfakes/000_003.mp4'     -> '000_003'
        'fake/FaceSwap/000_003.mp4'      -> '000_003'  (same unit!)

    Files sharing a stem share source footage and must never straddle a split.
    """
    return Path(path).stem


def label_from_path(path: str | Path) -> str:
    """Infer the class from the FF++ folder layout.

        FaceForensics++_C23/real/999.mp4              -> 'real'
        FaceForensics++_C23/fake/Deepfakes/016_209.mp4 -> 'fake'

    Raises SplitError for anything that does not sit under a real/ or fake/
    directory — we never guess a label from a filename.
    """
    parts = [p.lower() for p in Path(path).parts]
    if LABEL_FAKE in parts and LABEL_REAL in parts:
        raise SplitError(f"path contains both real/ and fake/: {path}")
    if LABEL_FAKE in parts:
        return LABEL_FAKE
    if LABEL_REAL in parts:
        return LABEL_REAL
    raise SplitError(
        f"cannot infer label from {path!r}: expected a 'real/' or 'fake/' "
        f"directory in the path"
    )


# --------------------------------------------------------------------------- #
# manifest
# --------------------------------------------------------------------------- #
@dataclass
class SplitManifest:
    """Which video belongs to which split — the artifact tests read."""

    ratios: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_RATIOS))
    seed: int = DEFAULT_SEED
    # split -> label -> sorted list of UNIT STEMS
    assignments: dict[str, dict[str, list[str]]] = field(
        default_factory=lambda: {s: {l: [] for l in LABELS} for s in SPLITS}
    )
    # unit stem -> every file belonging to it (grouped, see module docstring)
    unit_files: dict[str, list[str]] = field(default_factory=dict)

    # ---------------------------- queries ------------------------------- #
    def ids(self, split: str, label: str | None = None) -> list[str]:
        """Unit stems assigned to `split` (optionally one label)."""
        if split not in self.assignments:
            raise SplitError(f"unknown split {split!r}; expected one of {SPLITS}")
        if label is None:
            out: list[str] = []
            for l in LABELS:
                out.extend(self.assignments[split][l])
            return sorted(out)
        if label not in LABELS:
            raise SplitError(f"unknown label {label!r}; expected one of {LABELS}")
        return list(self.assignments[split][label])

    def all_ids(self) -> list[str]:
        out: list[str] = []
        for s in SPLITS:
            out.extend(self.ids(s))
        return sorted(out)

    def files_in(self, split: str, label: str | None = None) -> list[str]:
        """Every FILE assigned to `split`, via its unit stem."""
        out: list[str] = []
        for stem in self.ids(split, label):
            out.extend(self.unit_files.get(stem, []))
        return sorted(out)

    def counts(self) -> dict[str, dict[str, int]]:
        """Unit counts per split/label."""
        return {s: {l: len(self.assignments[s][l]) for l in LABELS}
                for s in SPLITS}

    def file_counts(self) -> dict[str, dict[str, int]]:
        """FILE counts per split/label (what training actually reads)."""
        return {s: {l: len(self.files_in(s, l)) for l in LABELS}
                for s in SPLITS}

    def total(self) -> int:
        """Total unit stems across all splits."""
        return sum(len(v) for s in self.assignments.values()
                   for v in s.values())

    # --------------------------- validation ---------------------------- #
    def problems(self) -> list[str]:
        """Every violation found. EMPTY LIST == clean (this is the leakage test)."""
        issues: list[str] = []

        # 1. no UNIT may appear in more than one split (THE leakage rule)
        seen: dict[str, str] = {}
        for s in SPLITS:
            for l in LABELS:
                for vid in self.assignments[s][l]:
                    if vid in seen and seen[vid] != s:
                        issues.append(
                            f"LEAKAGE: unit {vid!r} appears in both "
                            f"{seen[vid]!r} and {s!r}"
                        )
                    seen[vid] = s

        # 2. no duplicate within a split
        for s in SPLITS:
            for l in LABELS:
                lst = self.assignments[s][l]
                dupes = {v for v in lst if lst.count(v) > 1}
                for d in sorted(dupes):
                    issues.append(f"DUPLICATE: {d!r} listed {lst.count(d)}x "
                                  f"in {s}/{l}")

        # 3. every unit referenced by unit_files must be assigned somewhere
        assigned = set(self.all_ids())
        for stem in sorted(self.unit_files):
            if stem not in assigned:
                issues.append(f"ORPHAN: unit {stem!r} has files but no split")

        # 4. a class with enough units to reach every split must reach every
        #    split. Stratified splitting pools EACH CLASS separately, so a
        #    class with 2 units cannot fill 3 splits — that is arithmetic,
        #    not an error. We only flag when the pool was large enough.
        n_splits = len(SPLITS)
        for l in LABELS:
            pool = sum(len(self.assignments[s][l]) for s in SPLITS)
            if pool < n_splits:
                continue          # too few units of this class to fill all splits
            for s in SPLITS:
                if not self.assignments[s][l]:
                    issues.append(
                        f"EMPTY SPLIT: {s!r} has no {l!r} videos, though "
                        f"{pool} {l!r} units existed to distribute"
                    )

        return issues

    def assert_clean(self) -> None:
        issues = self.problems()
        if issues:
            raise SplitError("split failed validation:\n  " +
                             "\n  ".join(issues))

    def class_balance(self) -> dict[str, dict[str, float]]:
        """Fraction of each split that is fake — plan test T2 checks this."""
        out: dict[str, dict[str, float]] = {}
        for s in SPLITS:
            n_real = len(self.assignments[s][LABEL_REAL])
            n_fake = len(self.assignments[s][LABEL_FAKE])
            n = n_real + n_fake
            out[s] = {
                "real": (n_real / n) if n else 0.0,
                "fake": (n_fake / n) if n else 0.0,
                "n": n,
            }
        return out

    # ------------------------- (de)serialisation ------------------------ #
    def to_dict(self) -> dict[str, Any]:
        return {
            "ratios": self.ratios,
            "seed": self.seed,
            "assignments": self.assignments,
            "unit_files": self.unit_files,
            "counts": self.counts(),
            "file_counts": self.file_counts(),
            "class_balance": self.class_balance(),
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True),
                     encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "SplitManifest":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(ratios=d.get("ratios", dict(DEFAULT_RATIOS)),
                   seed=int(d.get("seed", DEFAULT_SEED)),
                   assignments=d["assignments"],
                   unit_files=d.get("unit_files", {}))


# --------------------------------------------------------------------------- #
# Task 2.1.3 — build the split
# --------------------------------------------------------------------------- #
def build_split(
    paths: Iterable[str | Path],
    ratios: dict[str, float] | None = None,
    seed: int = DEFAULT_SEED,
    stratify: bool = True,
    root: str | Path | None = None,
) -> SplitManifest:
    """Assign every video to exactly one split.

    Algorithm
      1. group files by STEM — all method variants of one source footage
         become a single unit (see module docstring)
      2. reject a stem that carries two different labels (ambiguous)
      3. sort units (so input order never changes the result)
      4. if stratifying, split EACH CLASS separately so class balance holds
      5. shuffle each class with a seeded RNG, then cut at the ratios

    `root` is only used to store portable relative paths in `unit_files`.
    """
    ratios = dict(ratios or DEFAULT_RATIOS)

    # --- validate ratios -------------------------------------------------- #
    unknown = set(ratios) - set(SPLITS)
    if unknown:
        raise SplitError(f"unknown splits in ratios: {sorted(unknown)}")
    missing = set(SPLITS) - set(ratios)
    if missing:
        raise SplitError(f"ratios missing splits: {sorted(missing)}")
    total_ratio = sum(ratios.values())
    if abs(total_ratio - 1.0) > 1e-6:
        raise SplitError(f"ratios must sum to 1.0, got {total_ratio:.6f}")
    if any(v <= 0 for v in ratios.values()):
        raise SplitError(f"every ratio must be > 0, got {ratios}")

    # --- group by stem ---------------------------------------------------- #
    root_path = Path(root) if root is not None else None
    groups: dict[str, dict[str, Any]] = {}
    for p in paths:
        p = Path(p)
        stem = video_id(p)
        lab = label_from_path(p)
        stored = str(p.relative_to(root_path)) if root_path else str(p)

        if stem in groups:
            if groups[stem]["label"] != lab:
                raise SplitError(
                    f"duplicate video id {stem!r} (from {p}) — already seen "
                    f"with label {groups[stem]['label']!r}. Two files with the "
                    f"same stem would make the split ambiguous; rename or "
                    f"de-duplicate first."
                )
            groups[stem]["files"].append(stored)
        else:
            groups[stem] = {"label": lab, "files": [stored]}

    if not groups:
        raise SplitError("no videos provided to split")

    # --- assign ----------------------------------------------------------- #
    manifest = SplitManifest(ratios=ratios, seed=seed)
    for stem, g in groups.items():
        manifest.unit_files[stem] = sorted(g["files"])

    rng = random.Random(seed)

    if not stratify:
        pool = sorted(groups)                       # sort -> order-independent
        lab_of = {s: groups[s]["label"] for s in groups}
        _assign(manifest, pool, lab_of, ratios, rng)
    else:
        for lab in LABELS:
            pool = sorted(s for s in groups if groups[s]["label"] == lab)
            rng.shuffle(pool)
            _assign(manifest, pool, {s: lab for s in pool}, ratios, rng)

    manifest.assert_clean()
    return manifest


def _assign(
    manifest: SplitManifest,
    ordered_ids: list[str],
    lab_of: dict[str, str],
    ratios: dict[str, float],
    rng: random.Random,
) -> None:
    """Cut one ordered pool at the ratios and record it in the manifest."""
    if not ordered_ids:
        return
    rng.shuffle(ordered_ids)

    n = len(ordered_ids)
    n_splits = len(SPLITS)
    # Cumulative cut points. Two guards, both learned from small-input tests:
    #   - round() can starve a later split (0.15 * 3 rounds to 0), so each cut
    #     is clamped to leave >= 1 unit for THIS split and >= 1 for each split
    #     still to come. Only possible when n >= n_splits; when there are fewer
    #     units than splits, some split must be empty and that is not an error
    #     (the EMPTY SPLIT check below is conditional on n >= n_splits).
    #   - the last split absorbs the remainder so nothing is lost.
    bounds = [0]
    acc = 0.0
    for idx in range(n_splits - 1):
        acc += ratios[SPLITS[idx]]
        cut = int(round(acc * n))
        min_cut = bounds[-1] + 1
        max_cut = n - (n_splits - idx - 1)
        cut = max(min_cut, min(cut, max_cut)) if n >= n_splits else cut
        bounds.append(cut)
    bounds.append(n)
    for i, s in enumerate(SPLITS):
        chunk = ordered_ids[bounds[i]:bounds[i + 1]]
        for vid in chunk:
            manifest.assignments[s][lab_of[vid]].append(vid)

    for s in SPLITS:
        for l in LABELS:
            manifest.assignments[s][l].sort()


# --------------------------------------------------------------------------- #
# convenience: walk the FF++ tree
# --------------------------------------------------------------------------- #
def find_videos(root: str | Path) -> list[Path]:
    """All .mp4 files under root, sorted — deterministic by construction."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"dataset root not found: {root}")
    vids = sorted(p for p in root.rglob("*.mp4"))
    if not vids:
        raise SplitError(f"no .mp4 files found under {root}")
    return vids


def build_split_from_root(
    root: str | Path,
    ratios: dict[str, float] | None = None,
    seed: int = DEFAULT_SEED,
    stratify: bool = True,
) -> SplitManifest:
    """find_videos(root) + build_split() in one call, with relative paths."""
    root = Path(root)
    return build_split(find_videos(root), ratios=ratios, seed=seed,
                       stratify=stratify, root=root)
