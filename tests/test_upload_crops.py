"""
tests/test_upload_crops.py — guards the Kaggle staging step

BATCH B1. Everything here runs on a synthetic 6-file crop tree in tmp_path:
no network, no credentials, no 48,000-file dataset.

The tests exist because staging is the last checkpoint before bytes leave
the machine. Three failure modes are worth more than the others:

  1. a zip that does not match the tree on disk (built from a half-finished
     crop job, or verified against the wrong directory) — silently ships
     the wrong training data;
  2. arcnames carrying backslashes — zipfile preserves whatever separators
     you give it, and the Kaggle notebook runs on Linux, where a
     `crops\\train\\real\\x.jpg` entry extracts as ONE file with backslashes
     in its name;
  3. an overwrite of a previous staging run or evidence record — the user
     asked for proofs to be kept, so "refuse" must be the default.

Run: .venv\\Scripts\\python.exe -m pytest tests\\ -q
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import upload_crops  # noqa: E402


# --------------------------------------------------------------------------- #
# a fake crop tree, in the real layout: crops/<split>/<label>/*.jpg
# --------------------------------------------------------------------------- #
def make_tree(root: Path, per_group: int = 1) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for split in upload_crops.SPLITS:
        counts[split] = {}
        for label in upload_crops.LABELS:
            d = root / split / label
            d.mkdir(parents=True, exist_ok=True)
            for i in range(per_group):
                # JPEG magic bytes are enough: nothing here decodes images
                (d / f"vid{i:03d}_f000000.jpg").write_bytes(b"\xff\xd8\xff\xe0")
            counts[split][label] = per_group
    return counts


def make_manifest(crops: dict[str, dict[str, int]], path: Path,
                  videos: int = upload_crops.EXPECTED_VIDEOS,
                  failed: int = 0) -> dict:
    total = sum(sum(g.values()) for g in crops.values())
    doc = {
        "videos_processed": videos,
        "videos_failed": failed,
        "totals": {"crops_written": total},
        "crops_per_split_label": crops,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return doc


@pytest.fixture()
def staged(tmp_path, monkeypatch):
    """Point the module at a synthetic tree and stage it once."""
    crops_root = tmp_path / "crops"
    counts = make_tree(crops_root, per_group=2)
    manifest_path = tmp_path / "manifest.json"
    make_manifest(counts, manifest_path)

    stage_dir = tmp_path / "kaggle_upload"
    monkeypatch.setattr(upload_crops, "CROPS_ROOT", crops_root)
    monkeypatch.setattr(upload_crops, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(upload_crops, "SUBSET_PATH", tmp_path / "no-subset.json")
    monkeypatch.setattr(upload_crops, "STAGE_DIR", stage_dir)
    monkeypatch.setattr(upload_crops, "ZIP_PATH", stage_dir / "crops.zip")
    monkeypatch.setattr(upload_crops, "META_PATH",
                        stage_dir / "dataset-metadata.json")
    monkeypatch.setattr(upload_crops, "EVIDENCE_PATH",
                        tmp_path / "evidence" / "kaggle_staging.json")
    return counts


# --------------------------------------------------------------------------- #
# gates — staging must refuse rather than ship something wrong
# --------------------------------------------------------------------------- #
class TestPreconditions:
    def test_refuses_without_a_manifest(self, tmp_path, monkeypatch):
        monkeypatch.setattr(upload_crops, "MANIFEST_PATH",
                            tmp_path / "absent.json")
        monkeypatch.setattr(upload_crops, "CROPS_ROOT", tmp_path / "crops")
        (tmp_path / "crops").mkdir()
        manifest, problems = upload_crops.check_ready()
        assert manifest is None
        assert any("manifest missing" in p for p in problems)

    def test_refuses_when_the_job_is_incomplete(self, tmp_path, monkeypatch):
        """A manifest covering 600 of 1400 videos is a crop job still
        running — staging now would ship a partial training set."""
        crops = make_tree(tmp_path / "crops", per_group=1)
        make_manifest(crops, tmp_path / "m.json", videos=600)
        monkeypatch.setattr(upload_crops, "CROPS_ROOT", tmp_path / "crops")
        monkeypatch.setattr(upload_crops, "MANIFEST_PATH",
                            tmp_path / "m.json")
        _, problems = upload_crops.check_ready()
        assert any("600" in p for p in problems), problems

    def test_refuses_when_disk_has_more_crops_than_the_manifest(
            self, tmp_path, monkeypatch):
        """A stray file on disk would be zipped and shipped without ever
        having been measured."""
        crops = make_tree(tmp_path / "crops", per_group=2)
        make_manifest(crops, tmp_path / "m.json")          # claims 2/group
        extra = tmp_path / "crops" / "train" / "real" / "stray.jpg"
        extra.write_bytes(b"\xff\xd8\xff\xe0")             # disk now has 3
        monkeypatch.setattr(upload_crops, "CROPS_ROOT", tmp_path / "crops")
        monkeypatch.setattr(upload_crops, "MANIFEST_PATH",
                            tmp_path / "m.json")
        _, problems = upload_crops.check_ready()
        assert any("stray" in p or "train/real" in p for p in problems), \
            problems

    def test_refuses_when_disk_has_fewer_crops_than_the_manifest(
            self, tmp_path, monkeypatch):
        """The other direction: a half-copied crop tree."""
        crops = make_tree(tmp_path / "crops", per_group=2)
        make_manifest(crops, tmp_path / "m.json")
        (tmp_path / "crops" / "val" / "fake" / "vid001_f000000.jpg").unlink()
        monkeypatch.setattr(upload_crops, "CROPS_ROOT", tmp_path / "crops")
        monkeypatch.setattr(upload_crops, "MANIFEST_PATH",
                            tmp_path / "m.json")
        _, problems = upload_crops.check_ready()
        assert any("val/fake" in p for p in problems), problems

    def test_accepts_a_complete_tree(self, staged):
        manifest, problems = upload_crops.check_ready()
        assert problems == []
        assert manifest is not None


# --------------------------------------------------------------------------- #
# the zip itself
# --------------------------------------------------------------------------- #
class TestZip:
    def test_stage_produces_a_zip_and_metadata(self, staged, capsys):
        rc = upload_crops.main(["stage"])
        assert rc == 0
        assert upload_crops.ZIP_PATH.exists()
        assert upload_crops.META_PATH.exists()
        assert "staged" in capsys.readouterr().out

    def test_arcnames_use_forward_slashes(self, staged):
        """The Linux-extraction bug: backslashes in an arcname are kept
        verbatim by zipfile and become part of ONE filename on Kaggle."""
        upload_crops.main(["stage"])
        with zipfile.ZipFile(upload_crops.ZIP_PATH) as zf:
            for name in zf.namelist():
                assert "\\" not in name, name
                assert not name.startswith("/"), name

    def test_every_entry_lives_under_crops_split_label(self, staged):
        upload_crops.main(["stage"])
        with zipfile.ZipFile(upload_crops.ZIP_PATH) as zf:
            names = zf.namelist()
        assert len(names) == 6 * 2          # 6 groups x 2 files
        for name in names:
            parts = name.split("/")
            assert len(parts) == 4, name
            assert parts[0] == "crops"
            assert parts[1] in upload_crops.SPLITS, name
            assert parts[2] in upload_crops.LABELS, name

    def test_zip_matches_disk_group_by_group(self, staged):
        upload_crops.main(["stage"])
        v = upload_crops.verify_zip(upload_crops.ZIP_PATH)
        assert v["problems"] == []
        assert v["entries"] == v["disk_files"] == 12

    def test_verify_detects_a_zip_missing_entries(self, staged):
        """Rebuild a deliberately short zip; verify must notice."""
        upload_crops.main(["stage"])
        short = upload_crops.STAGE_DIR / "short.zip"
        with zipfile.ZipFile(upload_crops.ZIP_PATH) as src:
            with zipfile.ZipFile(short, "w") as dst:
                for info in src.infolist()[:5]:     # 5 of 12
                    dst.writestr(info, src.read(info))
        v = upload_crops.verify_zip(short)
        assert v["problems"], "a zip missing 7 entries verified clean"

    def test_verify_detects_corruption(self, staged):
        upload_crops.main(["stage"])
        raw = bytearray(upload_crops.ZIP_PATH.read_bytes())
        raw[len(raw) // 2] ^= 0xFF               # flip a byte mid-file
        corrupt = upload_crops.STAGE_DIR / "corrupt.zip"
        corrupt.write_bytes(bytes(raw))
        v = upload_crops.verify_zip(corrupt)
        # either the CRC check or the count check must object
        assert v["problems"], "a bit-flipped zip verified clean"

    def test_restage_reuses_and_verifies_the_existing_zip(self, staged,
                                                          capsys):
        upload_crops.main(["stage"])
        first_mtime = upload_crops.ZIP_PATH.stat().st_mtime_ns
        rc = upload_crops.main(["stage"])
        assert rc == 0
        assert "verifying instead of rebuilding" in capsys.readouterr().out
        assert upload_crops.ZIP_PATH.stat().st_mtime_ns == first_mtime, \
            "second stage rebuilt a zip that was already correct"

    def test_stage_refuses_a_zip_that_disagrees_with_disk(self, staged):
        """Existing zip claims 12 files; delete one from disk and staging
        must refuse rather than quietly keep the stale zip."""
        upload_crops.main(["stage"])
        (staged and upload_crops.CROPS_ROOT / "train" / "real"
         / "vid000_f000000.jpg").unlink()
        rc = upload_crops.main(["stage"])
        assert rc == 1
        # nothing deleted
        assert upload_crops.ZIP_PATH.exists()


# --------------------------------------------------------------------------- #
# metadata — rejected by Kaggle AFTER the zip is built if wrong, so assert
# the constraints locally
# --------------------------------------------------------------------------- #
class TestMetadata:
    def test_document_satisfies_kaggle_limits(self):
        meta = upload_crops.metadata_document()
        assert 6 <= len(meta["title"]) <= 50
        slug = meta["id"].split("/")[1]
        assert 6 <= len(slug) <= 50
        assert meta["id"].startswith(upload_crops.OWNER + "/")
        assert 20 <= len(meta["subtitle"]) <= 80
        assert len(meta["licenses"]) == 1
        assert meta["licenses"][0]["name"]

    def test_document_is_deterministic(self):
        """If it drifts between runs, the 'identical content' guard in
        stage() would start refusing valid restages."""
        assert upload_crops.metadata_document() == \
            upload_crops.metadata_document()

    def test_description_says_the_dataset_is_derived(self):
        """Honesty: FF++ videos are not redistributed, and the reader has
        to be told, not left to infer it."""
        meta = upload_crops.metadata_document()
        assert "DERIVED" in meta["description"]
        assert "FaceForensics++" in meta["description"]

    def test_metadata_file_is_written_and_stable(self, staged):
        upload_crops.main(["stage"])
        first = upload_crops.META_PATH.read_bytes()
        assert json.loads(first.decode("utf-8"))["id"] == \
            f"{upload_crops.OWNER}/{upload_crops.SLUG}"
        upload_crops.main(["stage"])
        assert upload_crops.META_PATH.read_bytes() == first


# --------------------------------------------------------------------------- #
# evidence — recorded once, never overwritten
# --------------------------------------------------------------------------- #
class TestEvidence:
    def test_first_stage_writes_a_record(self, staged):
        rc = upload_crops.main(["stage"])
        assert rc == 0
        rec = json.loads(upload_crops.EVIDENCE_PATH.read_text("utf-8"))
        assert rec["network_used"] is False
        assert rec["zip"]["entries"] == 12
        assert rec["files"]["crops.zip"]["sha256"].startswith("sha256:")
        assert "git" in rec and "tools" in rec

    def test_second_stage_leaves_the_record_untouched(self, staged):
        upload_crops.main(["stage"])
        before = upload_crops.EVIDENCE_PATH.read_bytes()
        upload_crops.main(["stage"])
        assert upload_crops.EVIDENCE_PATH.read_bytes() == before

    def test_staging_produces_no_credentials_anywhere(self, staged):
        """The record travels to GitHub. It must never carry a token."""
        upload_crops.main(["stage"])
        text = upload_crops.EVIDENCE_PATH.read_text("utf-8")
        for needle in ("KGAT", "access_token", "KAGGLE_API_TOKEN"):
            assert needle not in text


# --------------------------------------------------------------------------- #
# the zip must be reusable as a zip — round-trip extraction
# --------------------------------------------------------------------------- #
class TestRoundTrip:
    def test_extracting_reproduces_the_tree(self, staged, tmp_path):
        upload_crops.main(["stage"])
        out = tmp_path / "extracted"
        with zipfile.ZipFile(upload_crops.ZIP_PATH) as zf:
            zf.extractall(out)
        for split in upload_crops.SPLITS:
            for label in upload_crops.LABELS:
                got = sorted(p.name for p in
                             (out / "crops" / split / label).glob("*.jpg"))
                want = sorted(p.name for p in
                              (upload_crops.CROPS_ROOT / split / label)
                              .glob("*.jpg"))
                assert got == want, f"{split}/{label} differs after extract"

    def test_bytes_survive_the_round_trip(self, staged, tmp_path):
        upload_crops.main(["stage"])
        out = tmp_path / "extracted"
        with zipfile.ZipFile(upload_crops.ZIP_PATH) as zf:
            zf.extractall(out)
        src = upload_crops.CROPS_ROOT / "train" / "real" / "vid000_f000000.jpg"
        dst = out / "crops" / "train" / "real" / "vid000_f000000.jpg"
        assert dst.read_bytes() == src.read_bytes()
