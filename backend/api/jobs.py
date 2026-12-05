"""Scan job registry — state and status transitions.

Tasks 1.5.3 and 1.5.5. Holds the record for one uploaded video from the
moment it is accepted until the result is fetched.

WHY IN-MEMORY FOR V1
    P1.7 (task 1.7.1) moves this to SQLite so history survives a restart.
    Doing it in a dict first is not laziness — it keeps the API contract
    (the thing the frontend is built against in P1.6) independent of the
    storage choice, so the two phases cannot block each other.

WHY A LOCK
    FastAPI runs sync endpoints *and* `BackgroundTasks` in a threadpool, so
    two requests really can touch this dict simultaneously. Without a lock
    the status write in `finish()` could be lost behind a concurrent
    `progress()` update — a scan that reports `running` forever.

STATUS MACHINE (task T5 requires this to be monotonic)
        queued -> running -> done
                     `----> failed

    Nothing ever moves backwards, and `done`/`failed` are terminal. The
    legal transitions are the table below rather than a free-form string,
    so an illegal one raises instead of silently corrupting the record the
    UI is polling.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

# terminal states never change again
TERMINAL = frozenset({"done", "failed"})

# allowed: from -> set of states it may move to
_TRANSITIONS: dict[str, frozenset[str]] = {
    "queued": frozenset({"running", "failed"}),
    "running": frozenset({"done", "failed"}),
    "done": frozenset(),
    "failed": frozenset(),
}


class IllegalTransition(RuntimeError):
    """A status change the machine does not permit — always a bug."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ScanJob:
    """One uploaded video and everything known about it so far."""

    id: str
    filename: str                       # name the user actually uploaded
    video_path: str                     # where we stored it
    status: str = "queued"
    stage: str = "queued"               # human-readable, for the progress UI
    error: str = ""
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    # progress is a count of pipeline messages, not a percentage: the
    # pipeline reports stages ("extracting frames...", "scored 10/45..."),
    # and inventing a percentage from them would be a made-up number.
    progress: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL

    def to_dict(self) -> dict[str, Any]:
        """The JSON shape returned by GET /api/scans/{id}.

        `result` is deliberately NOT included: results have their own
        endpoint (task 1.5.4) and the polling UI should not have to fetch
        the whole score array on every tick.
        """
        return {
            "id": self.id,
            "filename": self.filename,
            "status": self.status,
            "stage": self.stage,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "progress": self.progress,
        }


class JobStore:
    """Thread-safe collection of ScanJobs."""

    def __init__(self) -> None:
        self._jobs: dict[str, ScanJob] = {}
        self._lock = threading.Lock()

    def create(self, job: ScanJob) -> ScanJob:
        with self._lock:
            if job.id in self._jobs:
                raise IllegalTransition(f"scan id already exists: {job.id}")
            self._jobs[job.id] = job
        return job

    def get(self, scan_id: str) -> ScanJob | None:
        with self._lock:
            return self._jobs.get(scan_id)

    def transition(self, scan_id: str, new_status: str, *, stage: str = "",
                   error: str = "") -> ScanJob:
        """Move a scan to `new_status`, refusing anything illegal."""
        with self._lock:
            job = self._jobs.get(scan_id)
            if job is None:
                raise KeyError(scan_id)

            allowed = _TRANSITIONS.get(job.status)
            if allowed is None:
                raise IllegalTransition(f"unknown status {job.status!r}")
            if new_status not in allowed:
                options = ", ".join(sorted(allowed)) or "none (terminal)"
                raise IllegalTransition(
                    f"scan {scan_id}: cannot go {job.status!r} -> "
                    f"{new_status!r} (allowed: {options})")

            job.status = new_status
            if stage:
                job.stage = stage
            if error:
                job.error = error
            job.updated_at = _now()
            return job

    def note(self, scan_id: str, message: str) -> None:
        """Append a pipeline progress message. Never changes status."""
        with self._lock:
            job = self._jobs.get(scan_id)
            if job is None:
                raise KeyError(scan_id)
            job.progress.append(message)
            job.stage = message
            job.updated_at = _now()

    def set_result(self, scan_id: str, result: dict[str, Any]) -> ScanJob:
        """Attach a finished AnalysisResult and mark the scan done."""
        with self._lock:
            job = self._jobs.get(scan_id)
            if job is None:
                raise KeyError(scan_id)
            allowed = _TRANSITIONS.get(job.status, frozenset())
            if "done" not in allowed:
                raise IllegalTransition(
                    f"scan {scan_id}: cannot attach a result from "
                    f"{job.status!r}")
            job.result = result
            job.status = "done"
            job.stage = "complete"
            job.updated_at = _now()
            return job

    def all(self) -> list[ScanJob]:
        with self._lock:
            return list(self._jobs.values())

    def remove(self, scan_id: str) -> bool:
        """Drop a scan from the LIVE registry (P1.7, plan test T4).

        Only ever called for terminal scans — the delete endpoint refuses
        queued/running ones first. Returns False for an unknown id, which
        is not an error: the DB row may be the only record left (e.g.
        after a restart), and deleting it must still succeed.
        """
        with self._lock:
            return self._jobs.pop(scan_id, None) is not None
