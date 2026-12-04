"""SQLite persistence for scans — Phase P1.7, task 1.7.1.

WHY SQLite
    V1 keeps history in memory (backend/api/jobs.py), so one restart
    erases every past analysis. A forensic tool without an evidence
    trail is a demo: the whole point of a report is that it survives.
    SQLite is one file, zero servers, and stdlib — for a 2-person
    project on laptops it is the correct amount of database.

SCHEMA-BY-CONVENTION (task 1.7.1)
    `PRAGMA user_version` holds the schema version. It starts at 1;
    when the schema changes, append a numbered migration step to
    `MIGRATIONS` and bump the constant. Never edit an old step — a
    database created by last week's code must still open today.

        MIGRATIONS = {1: ["CREATE TABLE ...", ...]}

    `CREATE TABLE IF NOT EXISTS` everywhere, so re-running is safe.

TWO TABLES, not one
    scans         one row per uploaded video (identity + outcome)
    frame_scores  one row per scored frame, keyed (scan_id, frame_index)

    Split because a 30-minute video has thousands of frame scores;
    stuffing them into a JSON column would make "which frames were
    flagged?" a table scan of blobs instead of an indexed query.

THREAD SAFETY
    FastAPI runs endpoints and BackgroundTasks in a threadpool, so
    methods here can be called concurrently. Each method opens its OWN
    connection (short-lived, closes on exit) — no shared connection to
    race over. WAL mode lets a history read happen while a result is
    being written.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any

# ---- schema version -------------------------------------------------------
# bump ONLY by adding a new entry; never modify an existing one
SCHEMA_VERSION = 1

MIGRATIONS: dict[int, list[str]] = {
    1: [
        """
        CREATE TABLE IF NOT EXISTS scans (
            id               TEXT PRIMARY KEY,
            filename         TEXT NOT NULL,
            video_path       TEXT NOT NULL,
            status           TEXT NOT NULL DEFAULT 'queued',
            error            TEXT NOT NULL DEFAULT '',
            created_at       TEXT NOT NULL,
            updated_at       TEXT NOT NULL,
            verdict          TEXT,
            video_score      REAL,
            method           TEXT,
            warning          TEXT,
            n_frames_scored  INTEGER,
            n_frames_no_face INTEGER
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS frame_scores (
            scan_id      TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
            frame_index  INTEGER NOT NULL,
            score        REAL NOT NULL,
            flagged      INTEGER NOT NULL DEFAULT 0,
            reason       TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (scan_id, frame_index)
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_frame_scores_scan "
        "ON frame_scores(scan_id)",
        "CREATE INDEX IF NOT EXISTS idx_scans_created "
        "ON scans(created_at DESC)",
    ],
}

# columns a result payload (AnalysisResult.to_dict) writes into `scans`
_RESULT_COLUMNS = (
    "verdict", "video_score", "method", "warning",
    "n_frames_scored", "n_frames_no_face",
)


class Database:
    """Thin, dependency-free data layer. No ORM — a viva can read it."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._init_lock = threading.Lock()
        self._initialised = False

    # ------------------------- connection helper -------------------------- #
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        # WAL: concurrent readers while a writer commits; foreign keys ON
        # so ON DELETE CASCADE actually fires (SQLite defaults them OFF)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    # --------------------------- migrations ------------------------------ #
    def init_schema(self) -> int:
        """Apply any missing migrations. Returns the schema version.

        Idempotent and thread-safe: called lazily by every method, but
        only one thread ever does the work.
        """
        with self._init_lock:
            if self._initialised:
                return SCHEMA_VERSION
            with self._connect() as conn:
                current = conn.execute("PRAGMA user_version").fetchone()[0]
                for version in range(current + 1, SCHEMA_VERSION + 1):
                    for statement in MIGRATIONS[version]:
                        conn.execute(statement)
                    conn.execute(f"PRAGMA user_version = {version}")
                # a scan left non-terminal by a crash/restart must not
                # pollute history as "running" forever
                conn.execute(
                    "UPDATE scans SET status='failed', "
                    "error='server restarted during analysis', "
                    "updated_at=datetime('now') "
                    "WHERE status NOT IN ('done','failed')"
                )
            self._initialised = True
            return SCHEMA_VERSION

    # ------------------------------ writes -------------------------------- #
    def insert_scan(self, scan: Any) -> None:
        """Record a newly accepted upload (status=queued).

        Takes anything with the ScanJob attributes (duck-typed) so tests
        can pass a stub without importing the API.
        """
        self.init_schema()
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO scans
                   (id, filename, video_path, status, error,
                    created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (scan.id, scan.filename, scan.video_path, scan.status,
                 scan.error, scan.created_at, scan.updated_at),
            )

    def save_result(self, scan_id: str, result: dict[str, Any],
                    *, status: str = "done", error: str = "",
                    updated_at: str = "") -> None:
        """Persist a finished AnalysisResult: outcome + every frame score.

        The frame rows are replaced wholesale — a scan's scores are
        computed once, and re-running the analysis should overwrite them
        rather than duplicate them.
        """
        self.init_schema()
        flagged = {f["frame_index"]: f.get("reason", "")
                   for f in result.get("suspicious_frames", [])}
        with self._connect() as conn:
            conn.execute(
                """UPDATE scans SET status=?, error=?, updated_at=?,
                       verdict=?, video_score=?, method=?, warning=?,
                       n_frames_scored=?, n_frames_no_face=?
                   WHERE id=?""",
                (status, error, updated_at,
                 result.get("verdict"),
                 result.get("video_score"),
                 result.get("method"),
                 result.get("warning"),
                 result.get("n_frames_scored"),
                 result.get("n_frames_no_face"),
                 scan_id),
            )
            conn.execute("DELETE FROM frame_scores WHERE scan_id=?", (scan_id,))
            conn.executemany(
                """INSERT INTO frame_scores
                   (scan_id, frame_index, score, flagged, reason)
                   VALUES (?, ?, ?, ?, ?)""",
                [(scan_id, i, float(s), 1 if i in flagged else 0,
                  flagged.get(i, ""))
                 for i, s in enumerate(result.get("frame_scores", []))],
            )

    def mark_failed(self, scan_id: str, error: str,
                    updated_at: str = "") -> None:
        self.init_schema()
        with self._connect() as conn:
            conn.execute(
                "UPDATE scans SET status='failed', error=?, updated_at=? "
                "WHERE id=?",
                (error, updated_at, scan_id),
            )

    def delete_scan(self, scan_id: str) -> bool:
        """Remove a scan AND its frame scores (cascade). T4: no orphans.

        Returns False when the id was unknown — deleting nothing is not
        an error, but the caller should know.
        """
        self.init_schema()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM scans WHERE id=?", (scan_id,))
            return cur.rowcount > 0

    # ------------------------------ reads --------------------------------- #
    def get_scan(self, scan_id: str) -> dict[str, Any] | None:
        self.init_schema()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM scans WHERE id=?", (scan_id,)).fetchone()
            return dict(row) if row else None

    def list_scans(self, limit: int = 100) -> list[dict[str, Any]]:
        """History, newest first. Completed scans only carry scores;
        queued/running rows still appear so a restart shows the work
        that was in flight (as failed, see init_schema).

        `created_at` has second granularity, so several uploads in one
        second would tie; `rowid` is SQLite's insertion order and breaks
        the tie the way a person expects (the last one uploaded is on
        top). Random uuids as a tiebreaker would shuffle history.
        """
        self.init_schema()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scans ORDER BY created_at DESC, rowid DESC "
                "LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def get_frame_scores(self, scan_id: str) -> list[dict[str, Any]]:
        self.init_schema()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT frame_index, score, flagged, reason "
                "FROM frame_scores WHERE scan_id=? ORDER BY frame_index",
                (scan_id,)).fetchall()
            return [dict(r) for r in rows]
