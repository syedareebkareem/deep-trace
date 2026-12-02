"""
tests/test_subset.py — P2.1 task 2.1.1 (training subset)

WHAT: pins the subset builder's three rules:
        R1  the inherited split is never overridden
        R2  one file per fake stem (no duplicated source footage)
        R3  counts hit their targets exactly
        R4  all 6 manipulation methods are represented
        R5  every referenced file actually exists

Why R1 matters most: the leakage guard from task 2.1.3 is only worth
anything if later stages RESPECT it. A subset builder that quietly
re-assigned videos would undo it silently.

Tests build a synthetic dataset in tmp_path so they need no download.

Run: .venv\\Scripts\\python.exe -m pytest tests\\ -q
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_subset import (  # noqa: E402
    N_FAKE,
    N_REAL,
    RATIOS,
    SubsetError,
    allocate,
    build_subset,
    method_of,
    spread_evenly,
)
from backend.training.split import (  # noqa: E402
    LABEL_FAKE,
    LABEL_REAL,
    SPLITS,
    build_split,
)

METHODS = ["DeepFakeDetection", "Deepfakes", "Face2Face",
           "FaceShifter", "FaceSwap", "NeuralTextures"]


# --------------------------------------------------------------------------- #
# allocate — pure arithmetic (this is where the real bug was found)
# --------------------------------------------------------------------------- #
class TestAllocate:
    def test_seven_hundred_splits_exactly(self):
        """The bug this catches: round(0.85*700)=595 is the CUMULATIVE
        cut, not val's share. Getting that wrong gives val 595 and test -385."""
        got = allocate(700, RATIOS)
        assert got == {"train": 490, "val": 105, "test": 105}

    def test_parts_sum_to_total(self):
        for total in (3, 6, 12, 100, 700, 1400):
            got = allocate(total, RATIOS)
            assert sum(got.values()) == total, f"total {total} not preserved"

    def test_no_negative_or_zero_parts(self):
        for total in (3, 7, 13, 99, 700):
            got = allocate(total, RATIOS)
            assert all(v >= 1 for v in got.values()), f"{total} -> {got}"

    def test_first_split_equals_its_ratio(self):
        assert allocate(100, RATIOS)["train"] == 70

    def test_val_is_the_gap_not_the_cumulative(self):
        # val must be 15% of the total, NOT train+val (85%)
        assert allocate(100, RATIOS)["val"] == 15
        assert allocate(100, RATIOS)["test"] == 15

    def test_rejects_too_few_items(self):
        with pytest.raises(SubsetError, match="cannot spread"):
            allocate(2, RATIOS)


# --------------------------------------------------------------------------- #
# spread_evenly
# --------------------------------------------------------------------------- #
class TestSpreadEvenly:
    def test_exact_division(self):
        assert spread_evenly(6, list("abc")) == {"a": 2, "b": 2, "c": 2}

    def test_remainder_goes_to_early_items(self):
        got = spread_evenly(8, list("abc"))
        assert sum(got.values()) == 8
        assert got == {"a": 3, "b": 3, "c": 2}

    def test_fewer_slots_than_items(self):
        got = spread_evenly(3, list("abcdef"))
        assert sum(got.values()) == 3
        assert sorted(got.values()) == [0, 0, 0, 1, 1, 1]

    def test_rejects_empty(self):
        with pytest.raises(SubsetError, match="empty item list"):
            spread_evenly(3, [])


# --------------------------------------------------------------------------- #
# method_of
# --------------------------------------------------------------------------- #
class TestMethodOf:
    def test_extracts_method(self):
        assert method_of("fake/Deepfakes/000_003.mp4") == "Deepfakes"

    def test_rejects_real_path(self):
        with pytest.raises(SubsetError, match="not a fake path"):
            method_of("real/000.mp4")

    def test_rejects_too_shallow(self):
        with pytest.raises(SubsetError, match="not a fake path"):
            method_of("fake/000_003.mp4")


# --------------------------------------------------------------------------- #
# synthetic dataset fixture
# --------------------------------------------------------------------------- #
def _make_dataset(root: Path, n_real: int, n_fake: int) -> list[Path]:
    """Create an FF++-shaped tree: every fake stem offers all 6 methods."""
    paths: list[Path] = []
    (root / "real").mkdir(parents=True, exist_ok=True)
    for i in range(n_real):
        p = root / "real" / f"{i:03d}.mp4"
        p.write_bytes(b"")
        paths.append(p)

    for i in range(n_fake):
        stem = f"{i:03d}_{(i + 3) % n_fake:03d}"
        for m in METHODS:
            d = root / "fake" / m
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"{stem}.mp4"
            p.write_bytes(b"")
            paths.append(p)
    return paths


@pytest.fixture
def tiny(tmp_path: Path) -> tuple[Path, object]:
    """12 real + 12 fake stems, each fake with all 6 methods, pre-split."""
    root = tmp_path / "ds"
    paths = _make_dataset(root, n_real=12, n_fake=12)
    manifest = build_split(paths, root=root, seed=42)
    return root, manifest


# --------------------------------------------------------------------------- #
# build_subset — the three rules
# --------------------------------------------------------------------------- #
class TestBuildSubset:
    def test_counts_hit_targets(self, tiny):
        root, manifest = tiny
        sub = build_subset(manifest, n_real=12, n_fake=12,
                           dataset_root=root)
        got = Counter((c["split"], c["label"]) for c in sub["items"])
        assert got[("train", LABEL_REAL)] == 8     # 70% of 12
        assert got[("train", LABEL_FAKE)] == 8
        assert sum(v for k, v in got.items() if k[1] == LABEL_REAL) == 12
        assert sum(v for k, v in got.items() if k[1] == LABEL_FAKE) == 12

    def test_r1_split_is_inherited_never_overridden(self, tiny):
        """The leakage guard must survive subsetting."""
        root, manifest = tiny
        sub = build_subset(manifest, n_real=12, n_fake=12,
                           dataset_root=root)
        for c in sub["items"]:
            assert c["stem"] in manifest.ids(c["split"], c["label"]), \
                f"{c['stem']} was moved into {c['split']} — split overridden"

    def test_r2_one_file_per_fake_stem(self, tiny):
        root, manifest = tiny
        sub = build_subset(manifest, n_real=12, n_fake=12,
                           dataset_root=root)
        fake_stems = [c["stem"] for c in sub["items"]
                      if c["label"] == LABEL_FAKE]
        dupes = [s for s, n in Counter(fake_stems).items() if n > 1]
        assert dupes == [], f"stem used twice: {dupes}"

    def test_r3_real_files_are_one_to_one(self, tiny):
        root, manifest = tiny
        sub = build_subset(manifest, n_real=12, n_fake=12,
                           dataset_root=root)
        for c in sub["items"]:
            if c["label"] == LABEL_REAL:
                assert len(manifest.unit_files[c["stem"]]) == 1

    def test_r4_all_six_methods_present(self, tiny):
        root, manifest = tiny
        sub = build_subset(manifest, n_real=12, n_fake=12,
                           dataset_root=root)
        got = {c["method"] for c in sub["items"]
               if c["label"] == LABEL_FAKE}
        assert got == set(METHODS), f"methods missing: {set(METHODS) - got}"

    def test_r5_every_file_exists(self, tiny):
        root, manifest = tiny
        sub = build_subset(manifest, n_real=12, n_fake=12,
                           dataset_root=root)
        for c in sub["items"]:
            assert (root / c["path"]).exists(), c["path"]

    def test_method_spread_is_balanced(self, tiny):
        root, manifest = tiny
        sub = build_subset(manifest, n_real=12, n_fake=12,
                           dataset_root=root)
        counts = Counter(c["method"] for c in sub["items"]
                         if c["label"] == LABEL_FAKE)
        assert max(counts.values()) - min(counts.values()) <= 1, \
            f"unbalanced method spread: {dict(counts)}"

    def test_deterministic(self, tiny):
        root, manifest = tiny
        a = build_subset(manifest, n_real=12, n_fake=12, seed=42,
                         dataset_root=root)
        b = build_subset(manifest, n_real=12, n_fake=12, seed=42,
                         dataset_root=root)
        assert a["items"] == b["items"]

    def test_different_seed_changes_selection(self, tiny):
        root, manifest = tiny
        a = build_subset(manifest, n_real=12, n_fake=12, seed=1,
                         dataset_root=root)
        b = build_subset(manifest, n_real=12, n_fake=12, seed=2,
                         dataset_root=root)
        assert a["items"] != b["items"]

    def test_rejects_more_real_than_available(self, tiny):
        root, manifest = tiny
        with pytest.raises(SubsetError, match="only"):
            build_subset(manifest, n_real=9999, n_fake=12,
                         dataset_root=root)


# --------------------------------------------------------------------------- #
# the REAL subset, if it has been built (integration)
# --------------------------------------------------------------------------- #
class TestRealSubset:
    PATH = Path(__file__).resolve().parents[1] / \
        "data" / "splits" / "train_subset_700x700.json"

    @pytest.mark.skipif(not PATH.exists(),
                        reason="subset not built yet")
    def test_real_subset_is_700_by_700(self):
        import json
        sub = json.loads(self.PATH.read_text(encoding="utf-8"))
        assert sub["n_real"] == N_REAL
        assert sub["n_fake"] == N_FAKE
        assert len(sub["items"]) == N_REAL + N_FAKE

    @pytest.mark.skipif(not PATH.exists(),
                        reason="subset not built yet")
    def test_real_subset_rules_hold(self):
        import json
        from scripts.build_subset import DATASET_ROOT
        sub = json.loads(self.PATH.read_text(encoding="utf-8"))

        fake_stems = [c["stem"] for c in sub["items"]
                      if c["label"] == LABEL_FAKE]
        assert len(fake_stems) == len(set(fake_stems)), "duplicate fake stem"

        methods = {c["method"] for c in sub["items"]
                   if c["label"] == LABEL_FAKE}
        assert len(methods) == 6, f"only {len(methods)} methods: {methods}"

        for c in sub["items"]:
            assert (DATASET_ROOT / c["path"]).exists(), c["path"]
