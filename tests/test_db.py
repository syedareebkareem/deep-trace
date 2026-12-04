"""
tests/test_db.py — Phase P1.7, task 1.7.5 (persistence tests)

WHAT: pins the SQLite layer that makes history survive a restart.

WHY each test exists (map to plan test ids):
  T1  10 scans -> all 10 in history after a FULL process restart
  T3  two scans with the same filename do not overwrite each other
  T4  deleting a scan removes the DB row AND its frame scores
      (no orphans) — enforced by SQLite's ON DELETE CASCADE, and this
      test proves the pragma actually fires
  +   a scan interrupted by a crash must not show as "running" forever
  +   concurrent writes from threads (FastAPI's threadpool is real)
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.db import SCHEMA_VERSION, Database  # noqa: E402


class StubScan:
    """Duck-typed stand-in for ScanJob — db.py must not import the API."""

    def __init__(self, scan_id="abc123", filename="clip.mp4",
                 status="queued", created="2026-12-04T10:00:00+00:00"):
        self.id = scan_id
        self.filename = filename
        self.video_path = f"data/scans/{scan_id}/video.mp4"
        self.status = status
        self.error = ""
        self.created_at = created
        self.updated_at = created


def sample_result(n=5):
    """A miniature AnalysisResult.to_dict() shape."""
    scores = [0.1 * (i + 1) for i in range(n)]     # 0.1 .. 0.5
    return {
        "verdict": "Inconclusive",
        "video_score": 0.3,
        "frame_scores": scores,
        "suspicious_frames": [
            {"frame_index": 4, "score": 0.5,
             "above_threshold": False, "in_top_decile": True,
             "reason": "top 10% of this video's frames"},
        ],
        "method": "mean",
        "thresholds": {"low": 0.4, "high": 0.7, "provisional": True},
        "n_frames_scored": n,
        "n_frames_no_face": 1,
        "warning": "MODEL IS NOT TRAINED",
    }


@pytest.fixture()
def db(tmp_path):
    return Database(tmp_path / "test.db")


# --------------------------------------------------------------------------- #
# schema (task 1.7.1)
# --------------------------------------------------------------------------- #
class TestSchema:
    def test_creates_both_tables_and_versions_the_schema(self, db):
        import sqlite3
        db.init_schema()
        with sqlite3.connect(db.path) as conn:
            tables = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            version = conn.execute("PRAGMA user_version").fetchone()[0]
        assert {"scans", "frame_scores"} <= tables
        assert version == SCHEMA_VERSION

    def test_init_schema_is_idempotent(self, db):
        db.init_schema()
        db.init_schema()          # twice must not raise or duplicate
        assert db.list_scans() == []

    def test_frame_scores_cascade_on_delete(self, db):
        """T4 half 1: deleting the scan MUST delete its frames.

        SQLite has foreign keys OFF by default — if _connect() ever
        stops issuing PRAGMA foreign_keys=ON, this test fails while
        everything else keeps passing. That is exactly the bug class
        this test exists for.
        """
        db.insert_scan(StubScan())
        db.save_result("abc123", sample_result())
        assert len(db.get_frame_scores("abc123")) == 5

        assert db.delete_scan("abc123") is True
        assert db.get_scan("abc123") is None
        assert db.get_frame_scores("abc123") == [], \
            "frame scores orphaned by delete (CASCADE not firing)"


# --------------------------------------------------------------------------- #
# round trips
# --------------------------------------------------------------------------- #
class TestRoundTrip:
    def test_insert_then_get(self, db):
        db.insert_scan(StubScan())
        row = db.get_scan("abc123")
        assert row["filename"] == "clip.mp4"
        assert row["status"] == "queued"
        assert row["verdict"] is None          # no result yet

    def test_save_result_stores_outcome_and_every_frame(self, db):
        db.insert_scan(StubScan())
        db.save_result("abc123", sample_result())

        row = db.get_scan("abc123")
        assert row["status"] == "done"
        assert row["verdict"] == "Inconclusive"
        assert row["video_score"] == 0.3
        assert row["n_frames_scored"] == 5

        frames = db.get_frame_scores("abc123")
        assert [f["frame_index"] for f in frames] == [0, 1, 2, 3, 4]
        assert [f["score"] for f in frames] == pytest.approx(
            [0.1, 0.2, 0.3, 0.4, 0.5])
        # only frame 4 was flagged, and it carries the reason
        assert [f["flagged"] for f in frames] == [0, 0, 0, 0, 1]
        assert frames[4]["reason"] == "top 10% of this video's frames"

    def test_save_result_replaces_scores_on_rerun(self, db):
        db.insert_scan(StubScan())
        db.save_result("abc123", sample_result(n=5))
        db.save_result("abc123", sample_result(n=3))     # re-analysed
        assert len(db.get_frame_scores("abc123")) == 3, \
            "re-running an analysis must replace, not append"

    def test_mark_failed(self, db):
        db.insert_scan(StubScan())
        db.mark_failed("abc123", "no face found")
        row = db.get_scan("abc123")
        assert row["status"] == "failed"
        assert row["error"] == "no face found"


# --------------------------------------------------------------------------- #
# T1 — history survives a FULL restart (new object, same file)
# --------------------------------------------------------------------------- #
class TestRestartSurvival:
    def test_ten_scans_survive_restart(self, tmp_path):
        path = tmp_path / "history.db"

        first = Database(path)
        for i in range(10):
            scan = StubScan(scan_id=f"scan{i:02d}", filename=f"v{i}.mp4",
                            created=f"2026-12-04T10:{i:02d}:00+00:00")
            first.insert_scan(scan)
            first.save_result(scan.id, sample_result())

        # brand-new object = a process restart; nothing carried in memory
        second = Database(path)
        history = second.list_scans()

        assert len(history) == 10, f"T1: expected 10, got {len(history)}"
        assert all(r["status"] == "done" for r in history)
        assert all(r["verdict"] == "Inconclusive" for r in history)
        # frame scores survived too
        assert len(second.get_frame_scores("scan00")) == 5

    def test_history_is_newest_first(self, tmp_path):
        db = Database(tmp_path / "h.db")
        for i, minute in enumerate(("00", "30", "15")):
            db.insert_scan(StubScan(scan_id=f"s{i}",
                                    created=f"2026-12-04T10:{minute}:00+00:00"))
        ids = [r["id"] for r in db.list_scans()]
        assert ids == ["s1", "s2", "s0"]     # 15 > 00 ... newest first

    def test_interrupted_scan_is_marked_failed_on_restart(self, tmp_path):
        """A crash mid-analysis must not leave 'running' in history."""
        path = tmp_path / "c.db"
        db = Database(path)
        db.insert_scan(StubScan(status="running"))

        restarted = Database(path)            # same init_schema path
        row = restarted.get_scan("abc123")
        assert row["status"] == "failed"
        assert "restarted" in row["error"]


# --------------------------------------------------------------------------- #
# T3 — same filename, no overwrite
# --------------------------------------------------------------------------- #
class TestIdentity:
    def test_same_filename_different_ids_both_kept(self, db):
        db.insert_scan(StubScan(scan_id="first", filename="clip.mp4"))
        db.insert_scan(StubScan(scan_id="second", filename="clip.mp4"))
        history = db.list_scans()
        assert len(history) == 2, "T3: second scan overwrote the first"
        assert {r["id"] for r in history} == {"first", "second"}

    def test_insert_same_id_twice_replaces_cleanly(self, db):
        """INSERT OR REPLACE: a retried upload of one id is not a dup."""
        db.insert_scan(StubScan(scan_id="x", filename="a.mp4"))
        db.insert_scan(StubScan(scan_id="x", filename="b.mp4"))
        assert len(db.list_scans()) == 1
        assert db.get_scan("x")["filename"] == "b.mp4"

    def test_delete_unknown_id_returns_false_not_error(self, db):
        assert db.delete_scan("nope") is False
        assert db.get_scan("nope") is None


# --------------------------------------------------------------------------- #
# concurrency — FastAPI really does call this from threads
# --------------------------------------------------------------------------- #
class TestConcurrency:
    def test_parallel_inserts_do_not_corrupt(self, db):
        errors: list[Exception] = []

        def writer(i: int) -> None:
            try:
                for j in range(5):
                    db.insert_scan(StubScan(scan_id=f"t{i}-{j}",
                                            filename=f"f{i}{j}.mp4"))
            except Exception as exc:          # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        assert not errors, errors
        assert len(db.list_scans()) == 20, \
            f"expected 20 rows, got {len(db.list_scans())}"

    def test_read_during_write(self, db):
        """WAL mode: history can be read while a result is committed."""
        db.insert_scan(StubScan(scan_id="stable"))
        db.save_result("stable", sample_result())
        seen: list[int] = []
        stop = threading.Event()

        def reader() -> None:
            while not stop.is_set():
                seen.append(len(db.list_scans()))

        t = threading.Thread(target=reader)
        t.start()
        for i in range(20):
            db.insert_scan(StubScan(scan_id=f"w{i}"))
            db.save_result(f"w{i}", sample_result())
        stop.set()
        t.join(timeout=10)

        assert seen, "reader never ran"
        assert all(isinstance(n, int) and n >= 1 for n in seen)
