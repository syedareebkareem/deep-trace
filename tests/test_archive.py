"""
tests/test_archive.py — the shared provenance helpers

`scripts/archive.py` is imported by every other script in the project: it
produces the checksums, git state and timestamps that make an artifact
evidence rather than a file. If it is wrong, every record built on it is
wrong.

The centrepiece is `relativise`. It exists because `Path.relative_to`
RAISES for a path outside the root, and that exact bug was written twice —
in `eval_model.py` and again in `crop_quality.py` — before a test caught
it. Both times, recording a path would have aborted the whole operation
for a path that is perfectly legal (a pytest tmp_path, a Kaggle artifact
dir, a downloaded checkpoint).

Run: .venv\\Scripts\\python.exe -m pytest tests\\ -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.archive import describe, relativise, sha256  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# relativise — the helper that replaced two copies of the same bug
# --------------------------------------------------------------------------- #
class TestRelativise:
    def test_path_inside_root_is_made_relative(self):
        p = REPO / "plan.md"
        assert relativise(p, REPO) == "plan.md"

    def test_nested_path_inside_root(self):
        p = REPO / "backend" / "pipeline" / "infer.py"
        assert relativise(p, REPO) == str(Path("backend/pipeline/infer.py"))

    def test_path_OUTSIDE_root_does_not_raise(self):
        """The whole reason this helper exists.

        Path.relative_to raises ValueError here; a record must not be
        aborted because of where a legal file happens to live.
        """
        outside = Path("/tmp/somewhere/else/file.pt")
        got = relativise(outside, REPO)
        assert got == str(outside)          # falls back to absolute

    def test_tmp_path_style_outside_root(self):
        """Exactly the shape pytest tmp_path takes on Windows."""
        p = Path("C:/Users/x/AppData/Local/Temp/pytest-99/test_a/file.json")
        assert relativise(p, REPO) == str(p)

    def test_root_defaults_to_cwd(self):
        p = Path.cwd() / "somefile.txt"
        assert relativise(p) == "somefile.txt"

    def test_returns_a_string_not_a_path(self):
        assert isinstance(relativise(REPO / "plan.md", REPO), str)

    def test_does_not_require_the_file_to_exist(self):
        """Recording a path must not depend on the file still being there."""
        p = REPO / "definitely_not_a_real_file.xyz"
        assert isinstance(relativise(p, REPO), str)

    def test_sibling_of_root_is_not_made_relative(self):
        """`/a/b` must not relativise `/a/b-other` into `../b-other`."""
        p = Path("/a/b-other/file.txt")
        assert relativise(p, Path("/a/b")) == str(p)


# --------------------------------------------------------------------------- #
# describe — the proof record
# --------------------------------------------------------------------------- #
class TestDescribe:
    def test_contains_the_four_fields_a_proof_needs(self, tmp_path):
        f = tmp_path / "artifact.bin"
        f.write_bytes(b"hello")
        d = describe(f)
        for key in ("path", "size_bytes", "sha256", "mtime_utc"):
            assert key in d, f"missing {key}"
        assert d["size_bytes"] == 5

    def test_sha256_is_prefixed_with_its_algorithm(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_bytes(b"abc")
        assert describe(f)["sha256"].startswith("sha256:")

    def test_works_for_a_file_outside_the_root(self, tmp_path):
        """describe(root=...) used to raise for a tmp_path file."""
        f = tmp_path / "outside.txt"
        f.write_bytes(b"x")
        d = describe(f, root=REPO)
        assert d["path"] == str(f)          # absolute fallback, no exception
        assert d["size_bytes"] == 1

    def test_mtime_is_an_iso_utc_timestamp(self, tmp_path):
        import re

        f = tmp_path / "t.txt"
        f.write_bytes(b"x")
        stamp = describe(f)["mtime_utc"]
        assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", stamp)


# --------------------------------------------------------------------------- #
# sha256
# --------------------------------------------------------------------------- #
class TestSha256:
    def test_known_value(self, tmp_path):
        """sha256('abc') is a published constant — a real external check."""
        f = tmp_path / "abc.txt"
        f.write_bytes(b"abc")
        assert sha256(f) == (
            "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61"
            "f20015ad"
        )

    def test_empty_file(self, tmp_path):
        f = tmp_path / "empty.txt"
        f.write_bytes(b"")
        assert sha256(f) == (
            "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b"
            "7852b855"
        )

    def test_max_bytes_truncates_and_says_so(self, tmp_path):
        f = tmp_path / "big.bin"
        f.write_bytes(b"x" * 1000)
        got = sha256(f, max_bytes=10)
        assert "partial(10)" in got

    def test_hash_covers_exactly_max_bytes(self, tmp_path):
        """The '+partial(10)' label must be TRUE.

        Chunked reads used to overshoot the cap (one big read against a
        10-byte limit hashed far more than 10 bytes), so the label
        described a different quantity than the number it carried.
        """
        import hashlib as _hashlib

        data = bytes(range(256)) * 20        # 5120 bytes
        f = tmp_path / "big.bin"
        f.write_bytes(data)

        got = sha256(f, max_bytes=10)
        expected = "sha256:" + _hashlib.sha256(data[:10]).hexdigest()
        assert got == expected + "+partial(10)"

    def test_cap_larger_than_file_reads_everything(self, tmp_path):
        data = b"y" * 5000
        f = tmp_path / "mid.bin"
        f.write_bytes(data)
        got = sha256(f, max_bytes=1_000_000)
        expected = "sha256:" + __import__("hashlib").sha256(data).hexdigest()
        assert got == expected          # complete hash, no partial marker

    def test_max_bytes_full_read_omits_the_marker(self, tmp_path):
        f = tmp_path / "small.bin"
        f.write_bytes(b"x" * 10)
        assert "partial" not in sha256(f, max_bytes=100)
