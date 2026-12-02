"""
tests/test_split.py — Phase P2.1, Task 2.1.3 / test T1 + T2

WHAT: proves the train/val/test split cannot leak.

Why these tests matter more than the others in this repo:
    A leaky split does not crash. It produces a HIGH accuracy that is
    entirely fake — the model has already seen the test videos. Nothing
    downstream (training, eval, the report) can detect it after the fact.
    The only defence is asserting it structurally, which is what T1 does.

    T1: zero video IDs shared between train, val, test
    T2: class balance verified in each split

Tests build SYNTHETIC paths (no dataset needed) so they run in <1s.

Run: .venv\\Scripts\\python.exe -m pytest tests\\ -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.training.split import (  # noqa: E402
    DEFAULT_RATIOS,
    LABEL_FAKE,
    LABEL_REAL,
    SPLITS,
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    SplitError,
    SplitManifest,
    build_split,
    build_split_from_root,
    find_videos,
    label_from_path,
    video_id,
)


# --------------------------------------------------------------------------- #
# helpers — synthetic FF++-shaped paths
# --------------------------------------------------------------------------- #
def fake_ffpp_path(vid: str, label: str = LABEL_REAL, method: str = "Deepfakes") -> Path:
    """Build a path shaped like the real dataset, without needing it."""
    root = Path("data/datasets/FaceForensics++_C23")
    if label == LABEL_REAL:
        return root / "real" / f"{vid}.mp4"
    return root / "fake" / method / f"{vid}.mp4"


def synthetic_dataset(n_real: int = 40, n_fake: int = 40) -> list[Path]:
    paths = [fake_ffpp_path(f"{i:03d}", LABEL_REAL) for i in range(n_real)]
    # fakes use the X_Y naming so we exercise that stem too
    paths += [fake_ffpp_path(f"{i:03d}_{(i + 7) % n_real:03d}", LABEL_FAKE)
              for i in range(n_fake)]
    return paths


# --------------------------------------------------------------------------- #
# path parsing
# --------------------------------------------------------------------------- #
class TestPathParsing:
    def test_video_id_strips_extension(self):
        assert video_id("a/b/999.mp4") == "999"
        assert video_id("016_209.mp4") == "016_209"

    def test_label_real(self):
        assert label_from_path("x/real/999.mp4") == LABEL_REAL

    def test_label_fake(self):
        assert label_from_path("x/fake/Deepfakes/016_209.mp4") == LABEL_FAKE

    def test_label_case_insensitive(self):
        assert label_from_path("x/FAKE/Deepfakes/a_b.mp4") == LABEL_FAKE

    def test_label_unknown_path_raises(self):
        with pytest.raises(SplitError, match="cannot infer label"):
            label_from_path("somewhere/else/999.mp4")

    def test_ambiguous_path_raises(self):
        with pytest.raises(SplitError, match="both real/ and fake/"):
            label_from_path("real/fake/999.mp4")


# --------------------------------------------------------------------------- #
# T1 — THE leakage test
# --------------------------------------------------------------------------- #
class TestLeakage:
    def test_no_video_id_shared_across_splits(self, ):
        """Plan T1: zero frame/video IDs shared between train, val, test."""
        m = build_split(synthetic_dataset(), seed=42)
        assert m.problems() == [], f"leakage detected: {m.problems()}"

        train, val, test = (set(m.ids(s)) for s in SPLITS)
        assert train & val == set(), "train/val overlap"
        assert train & test == set(), "train/test overlap"
        assert val & test == set(), "val/test overlap"

    def test_every_video_assigned_exactly_once(self):
        paths = synthetic_dataset(n_real=30, n_fake=30)
        m = build_split(paths, seed=1)
        expected = {video_id(p) for p in paths}
        assert set(m.all_ids()) == expected
        assert m.total() == len(expected)

    def test_assert_clean_passes_on_good_split(self):
        build_split(synthetic_dataset()).assert_clean()

    def test_detects_leakage_in_a_hand_built_manifest(self):
        """The checker itself must catch a real violation."""
        m = SplitManifest()
        m.assignments[SPLIT_TRAIN][LABEL_REAL] = ["001", "002"]
        m.assignments[SPLIT_TEST][LABEL_REAL] = ["002"]      # deliberate leak
        issues = m.problems()
        assert any("LEAKAGE" in i and "002" in i for i in issues)
        with pytest.raises(SplitError, match="LEAKAGE"):
            m.assert_clean()

    def test_detects_duplicate_within_split(self):
        m = SplitManifest()
        m.assignments[SPLIT_TRAIN][LABEL_REAL] = ["001", "001"]
        assert any("DUPLICATE" in i for i in m.problems())

    def test_detects_empty_split(self):
        # only flagged when there WERE enough units to fill every split
        m = SplitManifest()
        m.assignments[SPLIT_TRAIN][LABEL_REAL] = ["001", "002", "003"]
        assert any("EMPTY SPLIT" in i for i in m.problems())

    def test_empty_split_tolerated_when_too_few_units(self):
        # 1 unit, 3 splits -> two splits must be empty; that is arithmetic
        m = SplitManifest()
        m.assignments[SPLIT_TRAIN][LABEL_REAL] = ["001"]
        assert not any("EMPTY SPLIT" in i for i in m.problems())

    def test_duplicate_video_id_in_input_rejected(self):
        paths = [fake_ffpp_path("001", LABEL_REAL),
                 fake_ffpp_path("001", LABEL_FAKE)]      # same stem, 2 labels
        with pytest.raises(SplitError, match="duplicate video id"):
            build_split(paths)


# --------------------------------------------------------------------------- #
# stem grouping — the same source footage must never straddle a split
# --------------------------------------------------------------------------- #
class TestStemGrouping:
    """Learned by running v1 of this module on the real dataset: the same
    stem appears once per manipulation method, and assigning those files
    independently would leak content across splits."""

    def _multi_method_paths(self) -> list[Path]:
        # one stem, five methods -> five files, one unit
        return [fake_ffpp_path("000_003", LABEL_FAKE, method=m)
                for m in ("Deepfakes", "FaceSwap", "Face2Face",
                          "NeuralTextures", "FaceShifter")]

    def test_same_stem_across_methods_is_one_unit(self):
        m = build_split(self._multi_method_paths(), seed=42)
        assert m.total() == 1, "five files with one stem = ONE unit"
        assert len(m.all_ids()) == 1

    def test_all_method_variants_land_in_the_same_split(self):
        m = build_split(self._multi_method_paths(), seed=42)
        stem = "000_003"
        homes = [s for s in SPLITS if stem in m.ids(s)]
        assert len(homes) == 1, f"stem split across {homes}"

    def test_unit_files_keeps_every_variant(self):
        m = build_split(self._multi_method_paths(), seed=42)
        home = [s for s in SPLITS if "000_003" in m.ids(s)][0]
        files = m.files_in(home, LABEL_FAKE)
        assert len(files) == 5, "all five method variants must be retrievable"

    def test_grouping_does_not_break_leakage_check(self):
        paths = (self._multi_method_paths() +
                 [fake_ffpp_path("010_020", LABEL_FAKE, method="FaceSwap"),
                  fake_ffpp_path("050", LABEL_REAL)])
        m = build_split(paths, seed=42)
        assert m.problems() == []

    def test_stored_paths_are_relative_when_root_given(self, tmp_path):
        root = tmp_path / "ds"
        (root / "fake" / "FaceSwap").mkdir(parents=True)
        (root / "fake" / "Deepfakes").mkdir(parents=True)
        (root / "real").mkdir(parents=True)
        p1 = root / "fake" / "FaceSwap" / "000_003.mp4"
        p2 = root / "fake" / "Deepfakes" / "000_003.mp4"
        p3 = root / "real" / "000.mp4"
        for p in (p1, p2, p3):
            p.write_bytes(b"")
        m = build_split([p1, p2, p3], root=root, seed=1)
        for files in m.unit_files.values():
            for f in files:
                assert not Path(f).is_absolute(), f"not relative: {f}"

    def test_stem_grouping_matches_real_dataset_shape(self):
        """6000 fake files -> 2000 stems (measured on the real download)."""
        # 6 methods sharing 100 stems + 100 method-exclusive stems
        shared = [fake_ffpp_path(f"{i:03d}_{(i + 5) % 100:03d}", LABEL_FAKE,
                                 method=m)
                  for i in range(100)
                  for m in ("Deepfakes", "FaceSwap", "Face2Face",
                            "NeuralTextures", "FaceShifter")]
        exclusive = [fake_ffpp_path(f"1{i:03d}_2{i:03d}", LABEL_FAKE,
                                    method="DeepFakeDetection")
                     for i in range(100)]
        m = build_split(shared + exclusive, seed=42)
        assert len(shared) + len(exclusive) == 600
        assert m.total() == 200, "100 shared stems + 100 exclusive stems"


# --------------------------------------------------------------------------- #
# T2 — class balance
# --------------------------------------------------------------------------- #
class TestClassBalance:
    def test_balance_roughly_preserved_in_each_split(self):
        # 50/50 dataset -> each split should be close to 50/50
        m = build_split(synthetic_dataset(60, 60), seed=42)
        bal = m.class_balance()
        for s in SPLITS:
            n = bal[s]["n"]
            assert n > 0, f"{s} is empty"
            assert 0.35 <= bal[s]["fake"] <= 0.65, \
                f"{s} balance out of range: {bal[s]}"

    def test_counts_sum_to_total(self):
        m = build_split(synthetic_dataset(40, 40))
        counts = m.counts()
        total = sum(counts[s][l] for s in SPLITS for l in (LABEL_REAL, LABEL_FAKE))
        assert total == m.total() == 80

    def test_extreme_imbalance_still_assigns_everything(self):
        # 90 real / 10 fake — the minority class must not vanish
        m = build_split(synthetic_dataset(90, 10), seed=3)
        fake_ids = [v for s in SPLITS for v in m.ids(s, LABEL_FAKE)]
        assert len(fake_ids) == 10, "minority class videos were lost"

    def test_unstratified_mode_still_no_leakage(self):
        m = build_split(synthetic_dataset(), stratify=False, seed=7)
        assert m.problems() == []


# --------------------------------------------------------------------------- #
# determinism / reproducibility
# --------------------------------------------------------------------------- #
class TestDeterminism:
    def test_same_seed_same_split(self):
        p = synthetic_dataset()
        a = build_split(p, seed=42).to_dict()
        b = build_split(p, seed=42).to_dict()
        assert a == b

    def test_input_order_does_not_change_split(self):
        p = synthetic_dataset()
        shuffled = list(reversed(p))
        a = build_split(p, seed=42).to_dict()
        b = build_split(shuffled, seed=42).to_dict()
        assert a == b, "split must not depend on directory walk order"

    def test_different_seed_changes_split(self):
        p = synthetic_dataset(60, 60)
        a = build_split(p, seed=1)
        b = build_split(p, seed=2)
        assert a.to_dict()["assignments"] != b.to_dict()["assignments"]

    def test_manifest_roundtrip_through_json(self, tmp_path):
        m = build_split(synthetic_dataset(), seed=42)
        path = m.save(tmp_path / "split.json")
        loaded = SplitManifest.load(path)
        assert loaded.assignments == m.assignments
        assert loaded.seed == m.seed

    def test_saved_manifest_is_valid_json_with_counts(self, tmp_path):
        m = build_split(synthetic_dataset())
        d = json.loads(m.save(tmp_path / "s.json").read_text(encoding="utf-8"))
        assert set(d["counts"]) == set(SPLITS)
        assert "class_balance" in d


# --------------------------------------------------------------------------- #
# ratio validation
# --------------------------------------------------------------------------- #
class TestRatios:
    def test_default_ratios_sum_to_one(self):
        assert sum(DEFAULT_RATIOS.values()) == pytest.approx(1.0)

    def test_ratios_must_sum_to_one(self):
        with pytest.raises(SplitError, match="sum to 1.0"):
            build_split(synthetic_dataset(), ratios={"train": 0.5,
                                                     "val": 0.2,
                                                     "test": 0.2})

    def test_unknown_split_rejected(self):
        with pytest.raises(SplitError, match="unknown splits"):
            build_split(synthetic_dataset(),
                        ratios={"train": 0.7, "val": 0.15,
                                "test": 0.1, "holdout": 0.05})

    def test_missing_split_rejected(self):
        with pytest.raises(SplitError, match="missing splits"):
            build_split(synthetic_dataset(),
                        ratios={"train": 0.8, "val": 0.2})

    def test_zero_ratio_rejected(self):
        with pytest.raises(SplitError, match="must be > 0"):
            build_split(synthetic_dataset(),
                        ratios={"train": 1.0, "val": 0.0, "test": 0.0})

    def test_no_videos_rejected(self):
        with pytest.raises(SplitError, match="no videos"):
            build_split([])


# --------------------------------------------------------------------------- #
# ratio actually honoured (approximate, on a large sample)
# --------------------------------------------------------------------------- #
class TestRatiosHonoured:
    def test_split_sizes_match_ratios(self):
        m = build_split(synthetic_dataset(200, 200), seed=42)
        counts = m.counts()
        n = m.total()
        for s, r in DEFAULT_RATIOS.items():
            got = sum(counts[s].values())
            assert abs(got / n - r) < 0.05, \
                f"{s}: expected ~{r:.0%}, got {got / n:.1%}"


# --------------------------------------------------------------------------- #
# filesystem helpers
# --------------------------------------------------------------------------- #
class TestFindVideos:
    def test_missing_root_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            find_videos(tmp_path / "nope")

    def test_empty_root_raises(self, tmp_path):
        with pytest.raises(SplitError, match="no .mp4"):
            find_videos(tmp_path)

    def test_finds_and_sorts(self, tmp_path):
        for name in ("b.mp4", "a.mp4", "c.mp4"):
            (tmp_path / name).write_bytes(b"")
        (tmp_path / "ignore.txt").write_text("x")
        found = find_videos(tmp_path)
        assert [p.name for p in found] == ["a.mp4", "b.mp4", "c.mp4"]

    def test_build_split_from_root(self, tmp_path):
        real = tmp_path / "real"
        fake = tmp_path / "fake" / "Deepfakes"
        real.mkdir(parents=True)
        fake.mkdir(parents=True)
        for i in range(10):
            (real / f"{i:03d}.mp4").write_bytes(b"")
            (fake / f"{i:03d}_{(i + 3) % 10:03d}.mp4").write_bytes(b"")
        m = build_split_from_root(tmp_path, seed=5)
        assert m.problems() == []
        assert m.total() == 20


# --------------------------------------------------------------------------- #
# explainability — the gate requires both members to explain WHY
# --------------------------------------------------------------------------- #
class TestExplainability:
    def test_frames_of_one_video_never_straddle_splits(self):
        """The core rule, stated as behaviour rather than a slogan."""
        # simulate: 6 videos, each yielding 5 frames
        paths = synthetic_dataset(6, 6)
        m = build_split(paths, seed=42)
        for p in paths:
            vid = video_id(p)
            home = [s for s in SPLITS if vid in m.ids(s)]
            assert len(home) == 1, f"{vid} is split across {home}"
