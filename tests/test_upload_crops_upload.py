"""
tests/test_upload_crops_upload.py — guards the Kaggle upload step

BATCH B4. Everything here runs against a FAKE api object: no network, no
credentials, no 829 MiB leaving the machine. The real upload is one
command run by a human after these are green.

What is worth testing, in order of how expensive a miss would be:

  1. uploading when the target dataset already exists — Kaggle answers
     403 (not 404) for an absent dataset, and reading any other error as
     'absent' would mean creating blind;
  2. uploading bytes that changed after staging — the whole claim is
     'these are the exact bytes we verified';
  3. trusting an upload Kaggle does not list back — verification is the
     only thing standing between 'the API returned success' and 'the
     data is actually there';
  4. writing an evidence record after a failure, which would block the
     retry that the failure makes necessary.

Run: .venv\\Scripts\\python.exe -m pytest tests\\ -q
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from requests.exceptions import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import upload_crops  # noqa: E402

# arcnames inside the fixture's crops.zip, mirroring the real one:
# a top-level crops/ folder, then split/label/file.jpg
ZIP_ENTRIES = {
    "crops/train/real/a.jpg": b"r" * 10,
    "crops/train/fake/b.jpg": b"f" * 20,
    "crops/val/real/c.jpg": b"v" * 30,
}


# --------------------------------------------------------------------------- #
# a fake Kaggle API — records every call it receives
# --------------------------------------------------------------------------- #
class FakeApi:
    """Stands in for kaggle.api.kaggle_api_extended.KaggleApi."""

    def __init__(self, *, exists: bool = False, status_code: int = 403,
                 create_error: str = "", remote: dict[str, int] | None = None,
                 create_raises: Exception | None = None,
                 status_raises: Exception | None = None):
        self.exists = exists
        self.status_code = status_code
        self.create_error = create_error
        self.remote = remote if remote is not None else {}
        self.create_raises = create_raises
        self.status_raises = status_raises
        self.calls: list[tuple] = []

    def dataset_status(self, ref: str):
        self.calls.append(("dataset_status", ref))
        if self.status_raises is not None:
            raise self.status_raises
        if self.exists:
            return "active"
        # what the real API does for a dataset that is not there
        raise HTTPError(
            f"{self.status_code} Client Error: Forbidden for url: ...",
            response=SimpleNamespace(status_code=self.status_code),
        )

    def dataset_create_new(self, folder: str, **kwargs):
        self.calls.append(("dataset_create_new", folder, kwargs))
        if self.create_raises is not None:
            raise self.create_raises
        return SimpleNamespace(error=self.create_error or None)

    def dataset_list_files(self, ref: str, page_token=None, page_size=20):
        self.calls.append(("dataset_list_files", ref, page_token))
        files = [SimpleNamespace(name=n, total_bytes=b)
                 for n, b in self.remote.items()]
        return SimpleNamespace(dataset_files=files, next_page_token="")


@pytest.fixture()
def staged(tmp_path, monkeypatch):
    """A staged folder + matching evidence record, as `stage` would leave."""
    stage_dir = tmp_path / "kaggle_upload"
    stage_dir.mkdir()
    with zipfile.ZipFile(stage_dir / "crops.zip", "w") as zf:
        for arcname, payload in ZIP_ENTRIES.items():
            zf.writestr(arcname, payload)
    (stage_dir / "manifest.json").write_bytes(b"{}")
    (stage_dir / "train_subset_700x700.json").write_bytes(b"[]")
    (stage_dir / "dataset-metadata.json").write_bytes(b"{}")

    from scripts.archive import sha256

    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
             for p in stage_dir.iterdir()}
    ev = tmp_path / "evidence" / "kaggle_staging.json"
    ev.parent.mkdir(parents=True)
    ev.write_text(json.dumps({"files": files}), encoding="utf-8")

    monkeypatch.setattr(upload_crops, "STAGE_DIR", stage_dir)
    monkeypatch.setattr(upload_crops, "EVIDENCE_PATH", ev)
    monkeypatch.setattr(upload_crops, "UPLOAD_EVIDENCE_PATH",
                        tmp_path / "evidence" / "kaggle_upload.json")
    return stage_dir


def local_sizes(stage_dir: Path) -> dict[str, int]:
    return {p.name: p.stat().st_size for p in stage_dir.iterdir()}


def kaggle_sizes(stage_dir: Path) -> dict[str, int]:
    """What Kaggle actually lists back.

    Two behaviours observed against the real API and reproduced here:

      * dataset-metadata.json is consumed by the API when building the
        create request and is never stored as a data file, so it is
        absent remotely;
      * Kaggle stores a dataset EXPANDED — we uploaded crops.zip and the
        listing came back as individual .jpg paths under a folder named
        after the zip (crops/crops/test/...). crops.zip itself never
        appears. Verified against the live dataset: six entry sizes
        matched our local zip byte-for-byte.
    """
    remote = {n: b for n, b in local_sizes(stage_dir).items()
              if n not in ("dataset-metadata.json", "crops.zip")}
    with zipfile.ZipFile(stage_dir / "crops.zip") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            remote[f"crops/{info.filename}"] = info.file_size
    return remote


# --------------------------------------------------------------------------- #
# gate 1 — the bytes must be the bytes we staged
# --------------------------------------------------------------------------- #
class TestVerifyStaged:
    def test_clean_staging_passes(self, staged):
        record, problems = upload_crops.verify_staged()
        assert problems == []
        assert record is not None and "files" in record

    def test_missing_staging_record_refuses(self, tmp_path, monkeypatch):
        monkeypatch.setattr(upload_crops, "EVIDENCE_PATH",
                            tmp_path / "absent.json")
        monkeypatch.setattr(upload_crops, "STAGE_DIR", tmp_path)
        record, problems = upload_crops.verify_staged()
        assert record is None
        assert any("stage first" in p for p in problems)

    def test_changed_file_is_caught(self, staged):
        """Someone re-zips after staging: same size is not enough,
        the hash must move too."""
        target = staged / "manifest.json"
        target.write_bytes(b"[]" + b"x" * (len(target.read_bytes()) - 2))
        _, problems = upload_crops.verify_staged()
        assert any("manifest.json" in p for p in problems), problems

    def test_resized_file_is_caught(self, staged):
        (staged / "manifest.json").write_bytes(b"much longer than before")
        _, problems = upload_crops.verify_staged()
        assert any("size changed" in p for p in problems), problems

    def test_deleted_file_is_caught(self, staged):
        (staged / "manifest.json").unlink()
        _, problems = upload_crops.verify_staged()
        assert any("missing now" in p for p in problems), problems

    def test_stranger_file_is_caught(self, staged):
        """A file added after staging would be uploaded without ever
        having been verified."""
        (staged / "surprise.txt").write_bytes(b"hello")
        _, problems = upload_crops.verify_staged()
        assert any("surprise.txt" in p for p in problems), problems


# --------------------------------------------------------------------------- #
# gate 2 — do not create over something that already exists
# --------------------------------------------------------------------------- #
class TestDatasetAbsence:
    def test_403_means_absent(self):
        """The real API answers 403 for a dataset that does not exist."""
        api = FakeApi(exists=False, status_code=403)
        absent, why = upload_crops.dataset_absent(api, "u/slug")
        assert absent is True
        assert "403" in why

    def test_404_means_absent(self):
        api = FakeApi(exists=False, status_code=404)
        absent, _ = upload_crops.dataset_absent(api, "u/slug")
        assert absent is True

    @pytest.mark.parametrize("code", [401, 429, 500, 503])
    def test_other_errors_do_NOT_mean_absent(self, code):
        """Reading a rate limit or an auth failure as 'absent' would
        create blind — the exact failure this check exists to prevent."""
        api = FakeApi(exists=False, status_code=code)
        absent, why = upload_crops.dataset_absent(api, "u/slug")
        assert absent is False
        assert str(code) in why

    def test_existing_dataset_means_not_absent(self):
        api = FakeApi(exists=True)
        absent, why = upload_crops.dataset_absent(api, "u/slug")
        assert absent is False
        assert "already exists" in why

    def test_unexpected_exception_means_not_absent(self):
        api = FakeApi(status_raises=RuntimeError("boom"))
        absent, why = upload_crops.dataset_absent(api, "u/slug")
        assert absent is False
        assert "boom" in why


# --------------------------------------------------------------------------- #
# gate 3 — read the upload back and compare
# --------------------------------------------------------------------------- #
class TestCompareWithKaggle:
    """compare_with_kaggle(zip_path, staged_files, remote).

    The subtlety this exists to encode: Kaggle EXPANDS an uploaded zip,
    so crops.zip is absent remotely and its entries appear under a prefix
    we do not control. Exact-name matching would fail forever; suffix
    matching must still be one-to-one so nothing is dropped or doubled.
    """

    def _call(self, staged, remote):
        files = local_sizes(staged)
        return upload_crops.compare_with_kaggle(staged / "crops.zip",
                                                files, remote)

    def test_expanded_zip_with_prefix_passes(self, staged):
        """The layout actually observed on Kaggle: no crops.zip, entries
        under crops/<arcname>."""
        assert self._call(staged, kaggle_sizes(staged)) == []

    def test_zip_present_verbatim_also_passes(self, staged):
        """Tolerate Kaggle changing its mind and keeping the zip as-is."""
        remote = local_sizes(staged)
        remote.pop("dataset-metadata.json")
        assert self._call(staged, remote) == []

    def test_metadata_file_is_allowed_to_be_absent_remotely(self, tmp_path):
        """dataset-metadata.json is consumed by the API when building the
        create request and never stored as a data file."""
        zip_path = tmp_path / "empty.zip"
        with zipfile.ZipFile(zip_path, "w"):
            pass
        staged_files = {"dataset-metadata.json": 9}
        assert upload_crops.compare_with_kaggle(zip_path, staged_files,
                                                {}) == []

    def test_missing_sidecar_is_caught(self, staged):
        remote = kaggle_sizes(staged)
        del remote["manifest.json"]
        problems = self._call(staged, remote)
        assert any("manifest.json" in p for p in problems), problems

    def test_sidecar_size_mismatch_is_caught(self, staged):
        remote = kaggle_sizes(staged)
        remote["manifest.json"] += 1
        problems = self._call(staged, remote)
        assert any("manifest.json" in p and "size differs" in p
                   for p in problems), problems

    def test_missing_zip_entry_is_caught(self, staged):
        """A crop that did not survive the upload."""
        remote = kaggle_sizes(staged)
        del remote["crops/crops/train/fake/b.jpg"]
        problems = self._call(staged, remote)
        assert any("b.jpg" in p and "does not list" in p
                   for p in problems), problems

    def test_zip_entry_size_mismatch_is_caught(self, staged):
        """A truncated crop must not pass on name alone."""
        remote = kaggle_sizes(staged)
        remote["crops/crops/val/real/c.jpg"] += 1
        problems = self._call(staged, remote)
        assert any("c.jpg" in p and "size differs" in p
                   for p in problems), problems

    def test_unexpected_remote_file_is_caught(self, staged):
        remote = kaggle_sizes(staged)
        remote["evil.csv"] = 3
        problems = self._call(staged, remote)
        assert any("evil.csv" in p for p in problems), problems

    def test_duplicate_suffix_is_caught(self, staged):
        """Two remote paths ending in the same arcname: an ambiguous match
        must be reported, not silently resolved to the first one."""
        remote = kaggle_sizes(staged)
        remote["other/crops/train/fake/b.jpg"] = remote[
            "crops/crops/train/fake/b.jpg"]
        problems = self._call(staged, remote)
        assert any("matched more than once" in p
                   for p in problems), problems

    def test_reports_at_most_twenty_of_each_problem(self, staged):
        """48,274 failures must not produce 48,274 lines of output."""
        remote = kaggle_sizes(staged)
        for i in range(60):
            remote[f"junk/{i}.jpg"] = 1
        problems = self._call(staged, remote)
        extras = [p for p in problems if "never staged by us" in p]
        assert len(extras) == 20, len(extras)
        assert any("and 40 more unexpected files" in p for p in problems)


# --------------------------------------------------------------------------- #
# the upload command end to end, against the fake API
# --------------------------------------------------------------------------- #
class TestUploadCommand:
    def _factory(self, api):
        return lambda: api

    def test_dry_run_uploads_nothing(self, staged, capsys):
        api = FakeApi(exists=False)
        rc = upload_crops.upload(dry_run=True,
                                 api_factory=self._factory(api))
        assert rc == 0
        assert not any(c[0] == "dataset_create_new" for c in api.calls), \
            "dry run must never call create"
        assert "DRY RUN" in capsys.readouterr().out
        assert not upload_crops.UPLOAD_EVIDENCE_PATH.exists(), \
            "a dry run must not write an evidence record"

    def test_refuses_when_dataset_already_exists(self, staged, capsys):
        api = FakeApi(exists=True, status_code=200)
        rc = upload_crops.upload(api_factory=self._factory(api))
        assert rc == 1
        assert not any(c[0] == "dataset_create_new" for c in api.calls)
        assert "already exists" in capsys.readouterr().err

    def test_refuses_on_rate_limit_without_creating(self, staged):
        """429 must abort, not be read as 'absent'."""
        api = FakeApi(exists=False, status_code=429)
        rc = upload_crops.upload(api_factory=self._factory(api))
        assert rc == 1
        assert not any(c[0] == "dataset_create_new" for c in api.calls)

    def test_refuses_before_api_when_staging_changed(self, staged):
        (staged / "manifest.json").write_bytes(b"tampered")
        api = FakeApi(exists=False)
        rc = upload_crops.upload(api_factory=self._factory(api))
        assert rc == 1
        assert api.calls == [], "must not touch the network at all"

    def test_happy_path_verifies_and_records(self, staged, capsys):
        api = FakeApi(exists=False, remote=kaggle_sizes(staged))
        rc = upload_crops.upload(api_factory=self._factory(api))
        assert rc == 0
        assert any(c[0] == "dataset_create_new" for c in api.calls)
        # create must be private and must not convert our bytes
        create = next(c for c in api.calls if c[0] == "dataset_create_new")
        assert create[2]["public"] is False
        assert create[2]["convert_to_csv"] is False
        rec = json.loads(upload_crops.UPLOAD_EVIDENCE_PATH.read_text("utf-8"))
        assert rec["private"] is True
        assert rec["dataset_ref"] == "syedareebkareem/deeptrace-crops"
        assert "one-to-one" in rec["verification"]
        assert rec["kaggle_file_count"] == len(kaggle_sizes(staged))

    def test_create_requested_public_is_refused(self, staged):
        """A regression guard: if `public=False` ever becomes True, this
        test fails. FF++ crops must not be published."""
        api = FakeApi(exists=False, remote=kaggle_sizes(staged))
        upload_crops.upload(api_factory=self._factory(api))
        create = next(c for c in api.calls if c[0] == "dataset_create_new")
        assert create[2]["public"] is False

    def test_verification_failure_returns_1_and_records_nothing(
            self, staged, capsys):
        """Kaggle lists nothing back -> the upload cannot be trusted, and
        no evidence record may block the retry."""
        api = FakeApi(exists=False, remote={})
        rc = upload_crops.upload(api_factory=self._factory(api))
        assert rc == 1
        assert "VERIFICATION FAILED" in capsys.readouterr().err
        assert not upload_crops.UPLOAD_EVIDENCE_PATH.exists()

    def test_partial_remote_listing_is_caught(self, staged, capsys):
        """crops.zip arrived, the sidecars did not."""
        sizes = local_sizes(staged)
        api = FakeApi(exists=False,
                      remote={"crops.zip": sizes["crops.zip"]})
        rc = upload_crops.upload(api_factory=self._factory(api))
        assert rc == 1
        assert not upload_crops.UPLOAD_EVIDENCE_PATH.exists()

    def test_create_exception_writes_no_record(self, staged, capsys):
        """A retry must be possible after a network failure."""
        api = FakeApi(exists=False,
                      create_raises=ConnectionError("link down"))
        rc = upload_crops.upload(api_factory=self._factory(api))
        assert rc == 1
        assert "FAILED" in capsys.readouterr().err
        assert not upload_crops.UPLOAD_EVIDENCE_PATH.exists()

    def test_kaggle_error_string_writes_no_record(self, staged, capsys):
        api = FakeApi(exists=False, create_error="slug already in use")
        rc = upload_crops.upload(api_factory=self._factory(api))
        assert rc == 1
        assert "slug already in use" in capsys.readouterr().err
        assert not upload_crops.UPLOAD_EVIDENCE_PATH.exists()

    def test_success_record_is_never_overwritten(self, staged, capsys):
        api = FakeApi(exists=False, remote=kaggle_sizes(staged))
        assert upload_crops.upload(api_factory=self._factory(api)) == 0
        first = upload_crops.UPLOAD_EVIDENCE_PATH.read_bytes()
        # second run: dataset now exists -> refused before any create
        api2 = FakeApi(exists=True)
        rc = upload_crops.upload(api_factory=self._factory(api2))
        assert rc == 1
        assert upload_crops.UPLOAD_EVIDENCE_PATH.read_bytes() == first

    def test_record_carries_no_credentials(self, staged):
        api = FakeApi(exists=False, remote=kaggle_sizes(staged))
        upload_crops.upload(api_factory=self._factory(api))
        text = upload_crops.UPLOAD_EVIDENCE_PATH.read_text("utf-8")
        for needle in ("KGAT", "access_token", "KAGGLE_API_TOKEN"):
            assert needle not in text
