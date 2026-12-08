"""DeepTrace HTTP API (Phase P1.5).

Tasks 1.5.2 – 1.5.5. This layer exists to decouple the pipeline from the
UI: P1.6 builds a frontend against `docs/api.md` and never imports
`backend.pipeline` directly. That is the whole point — it lets the two
tracks run in parallel and lets the contract be tested without a browser.

DESIGN DECISIONS, AND WHY
    * BackgroundTasks, not Celery. The plan (task 1.5.5) calls this out
      explicitly. Celery needs a broker process; for one analysis at a time
      on a laptop that is infrastructure without a payoff. A background
      threadpool task gives non-blocking responses with zero moving parts.
    * Polling, not websockets. Gate P1.5 requires both members to be able
      to explain this: the client asks "is it done yet" every 1.5 s. It is
      simpler, it survives a proxy or a dropped connection, and a scan that
      takes 30 s does not justify a persistent channel.
    * Progress is a list of messages, not a percentage. The pipeline
      reports stages ("extracting frames...", "scored 10/45 frames...").
      Deriving a percentage from those would be an invented number.

Run:  .venv\\Scripts\\python.exe -m uvicorn backend.api.app:app --reload
"""

from __future__ import annotations

import shutil
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.api.jobs import JobStore, IllegalTransition, ScanJob  # noqa: E402
from backend.api.validation import (  # noqa: E402
    MAX_UPLOAD_BYTES,
    UploadRejected,
    probe_video,
    validate_upload,
)
from backend.db import Database  # noqa: E402

# how many bytes we read at once while saving an upload
_CHUNK = 1024 * 1024


@dataclass
class Settings:
    """Everything the routes need that is not a request."""

    storage_dir: Path = field(default_factory=lambda: ROOT / "data" / "scans")
    max_upload_bytes: int = MAX_UPLOAD_BYTES
    # the pipeline needs the repo root on sys.path (extract_frames.py lives
    # there); tests override this with a fake so no GPU/model is ever built
    run_analysis: bool = True
    # None -> one level above storage_dir (data/deeptrace.db in production,
    # a scratch dir in tests). Explicit so a test can point at tmp_path.
    db_path: Path | None = None

    def scan_dir(self, scan_id: str) -> Path:
        return self.storage_dir / scan_id

    def resolve_db_path(self) -> Path:
        if self.db_path is not None:
            return self.db_path
        return self.storage_dir.parent / "deeptrace.db"


def _save_upload(upload: UploadFile, dest: Path, limit: int) -> int:
    """Stream an upload to disk, aborting as soon as it exceeds `limit`.

    Reads in chunks rather than `await upload.read()` because the whole
    point of task T3 is to reject an oversized file — reading it into
    memory first would mean allocating exactly what we intend to refuse.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with dest.open("wb") as fh:
        while True:
            chunk = upload.file.read(_CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                fh.close()
                raise UploadRejected(
                    413,
                    f"File is larger than the "
                    f"{limit / 1024 / 1024:.0f} MB limit.")
            fh.write(chunk)
    return total


def _scan_row_to_dict(row: dict) -> dict:
    """A `scans` table row -> the shape GET /api/scans/{id} returns.

    The DB does not store `stage`/`progress` (they are live-polling
    concerns); for a finished scan the stage is derived from status so
    the response keeps the exact contract the frontend already parses.
    """
    status = row["status"]
    stage = {"done": "complete", "failed": "failed"}.get(status, status)
    return {
        "id": row["id"],
        "filename": row["filename"],
        "status": status,
        "stage": stage,
        "error": row["error"] or "",
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "progress": [],
    }


def _result_from_row(row: dict) -> dict:
    """Rebuild a results payload from the DB when result.json is gone.

    Same keys as AnalysisResult.to_dict() — the contract test in
    tests/test_api.py compares against this shape, so any drift shows
    up there. Frame scores come back as a plain list (index = position),
    and suspicious frames carry the `reason` saved at analysis time.
    """
    from backend.pipeline.aggregate import (
        Thresholds,
        aggregate_mean,
        aggregate_median,
        aggregate_top_decile,
        aggregate_topk,
    )

    frames = row.get("_frame_scores") or []
    scores = [f["score"] for f in frames]
    suspicious = [
        {
            "frame_index": f["frame_index"],
            "score": f["score"],
            "above_threshold": False,   # recomputed below from thresholds
            "in_top_decile": bool(f["flagged"]),
            "reason": f["reason"],
        }
        for f in frames
        if f["flagged"]
    ]
    thresholds = Thresholds()
    for entry in suspicious:
        entry["above_threshold"] = (
            entry["score"] >= thresholds.high
            or entry["score"] <= thresholds.low
        )

    # `per_method` and `video_path` were MISSING from this fallback, so
    # /results quietly returned a SHORTER payload after a server restart
    # than it did before one — two keys the contract (docs/api.md) and
    # AnalysisResult.to_dict() both promise. Nothing caught it because the
    # contract test compares the doc against to_dict(), never against this
    # hand-built reconstruction.
    #
    # per_method is not stored in SQLite, but it is a pure function of the
    # frame scores, so it is recomputed from the same numbers rather than
    # dropped. Scores come back ORDER BY frame_index (db.get_frame_scores),
    # which is the order the original aggregation saw.
    per_method: dict[str, float] = {}
    if scores:
        per_method = {
            "mean": aggregate_mean(scores),
            "median": aggregate_median(scores),
            "topk": aggregate_topk(scores),
            "top_decile": aggregate_top_decile(scores),
        }

    return {
        "verdict": row["verdict"],
        "video_score": row["video_score"],
        "frame_scores": scores,
        "suspicious_frames": suspicious,
        "method": row["method"],
        "thresholds": thresholds.to_dict(),
        "n_frames_scored": row["n_frames_scored"],
        "n_frames_no_face": row["n_frames_no_face"],
        "warning": row["warning"] or "",
        "per_method": per_method,
        "video_path": row.get("video_path", ""),
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    """App factory. Tests build one per test with a temp storage_dir."""
    st = settings or Settings()
    st.storage_dir.mkdir(parents=True, exist_ok=True)

    app = FastAPI(
        title="DeepTrace API",
        version="0.1.0",
        description=(
            "Upload a video, poll its status, fetch the result.\n\n"
            "DeepTrace is a VISUAL-only deepfake detector: it scores face "
            "crops and aggregates them into a video verdict. It does not "
            "analyse audio, and a verdict is never proof of authenticity."
        ),
    )
    app.state.settings = st
    app.state.jobs = JobStore()
    # SQLite is the durable copy of history (task 1.7.1/1.7.2). The
    # JobStore above stays the LIVE record for polling; the DB is what
    # survives a restart, so GET /api/history reads it and the status
    # endpoints fall back to it when the process that made them is gone.
    app.state.db = Database(st.resolve_db_path())
    app.state.db.init_schema()

    # The P1.6 dev server runs on a different port from this API, so the
    # browser would block every request without this. Restricted to local
    # dev origins — the production build serves the UI from this same app.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",   # Vite dev server
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------ #
    # background execution (task 1.5.5)
    # ------------------------------------------------------------------ #
    def _write_result_file(scan_dir: Path, payload: dict) -> None:
        """Persist the result beside the video so P1.7 can read it back."""
        import json

        scan_dir.mkdir(parents=True, exist_ok=True)
        (scan_dir / "result.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8")

    def run(scan_id: str) -> None:
        """Execute the analysis for one scan. Runs in a worker thread."""
        from backend.pipeline.aggregate import analyze_video

        job = app.state.jobs.get(scan_id)
        if job is None:
            return

        try:
            app.state.jobs.transition(scan_id, "running", stage="starting")

            def say(msg: str) -> None:
                app.state.jobs.note(scan_id, msg)

            result = analyze_video(
                job.video_path,
                workdir=st.scan_dir(scan_id) / "work",
                progress=say,
            )
            payload = result.to_dict()
            app.state.jobs.set_result(scan_id, payload)
            _write_result_file(st.scan_dir(scan_id), payload)
            # durable copy: history must outlive this process (1.7.2)
            app.state.db.save_result(
                scan_id, payload, status="done",
                error="", updated_at=app.state.jobs.get(scan_id).updated_at,
            )
        except Exception as exc:      # noqa: BLE001 — surface, never swallow
            # A failed scan must END, not hang. The UI polls until it sees
            # a terminal state, so anything that escapes here without
            # `failed` leaves an infinite spinner on screen (P1.6, T3).
            message = f"{type(exc).__name__}: {exc}"
            app.state.jobs.transition(
                scan_id, "failed", stage="failed", error=message)
            app.state.db.mark_failed(
                scan_id, message,
                updated_at=app.state.jobs.get(scan_id).updated_at)

    app.state.run_scan = run

    # ------------------------------------------------------------------ #
    # routes
    # ------------------------------------------------------------------ #
    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "service": "deeptrace", "version": "0.1.0"}

    @app.post("/api/scans", status_code=202)
    async def create_scan(
        background: BackgroundTasks,
        video: UploadFile = File(...),
    ) -> JSONResponse:
        """Upload a video, start the analysis, return immediately (1.5.2)."""
        filename = video.filename or "upload"
        ext = Path(filename).suffix.lower()

        # a fresh id per request, so two concurrent uploads can never share
        # a work directory (task T6)
        scan_id = uuid.uuid4().hex[:16]
        dest = st.scan_dir(scan_id) / f"video{ext or '.bin'}"

        try:
            size = _save_upload(video, dest, st.max_upload_bytes)
            # the extension was only used to name the file; the real check
            # is whether ffprobe recognises these bytes as a video (T2)
            validate_upload(filename, size)
            probe_video(dest)
        except UploadRejected as exc:
            # Keep the rejected bytes: this project records its failures as
            # evidence, and a renamed .exe is exactly the proof T2 wants.
            rejected = st.storage_dir / "rejected"
            rejected.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                shutil.move(str(dest), str(rejected / f"{scan_id}_{dest.name}"))
            raise HTTPException(status_code=exc.status, detail=exc.message)

        job = ScanJob(id=scan_id, filename=filename, video_path=str(dest))
        app.state.jobs.create(job)
        # row exists from the first second, so a crash mid-analysis still
        # leaves a trace of the upload in history (1.7.2)
        app.state.db.insert_scan(job)

        if st.run_analysis:
            background.add_task(run, scan_id)

        return JSONResponse(status_code=202, content=job.to_dict())

    @app.get("/api/scans/{scan_id}")
    def get_scan(scan_id: str) -> dict:
        """Status polling endpoint (task 1.5.3).

        Falls back to SQLite when the in-memory job is gone (server
        restarted since the upload) — history must be re-openable (1.7.2).
        """
        job = app.state.jobs.get(scan_id)
        if job is None:
            row = app.state.db.get_scan(scan_id)
            if row is None:
                raise HTTPException(
                    status_code=404, detail=f"Unknown scan: {scan_id}")
            return _scan_row_to_dict(row)
        return job.to_dict()

    @app.get("/api/scans/{scan_id}/results")
    def get_results(scan_id: str) -> dict:
        """Scores, verdict and suspicious frames (task 1.5.4)."""
        job = app.state.jobs.get(scan_id)
        if job is None:
            # restarted server: rebuild the result from the DB + the
            # result.json this process wrote before it died
            row = app.state.db.get_scan(scan_id)
            if row is None:
                raise HTTPException(
                    status_code=404, detail=f"Unknown scan: {scan_id}")
            if row["status"] == "failed":
                raise HTTPException(
                    status_code=409, detail=f"Scan failed: {row['error']}")
            stored = st.scan_dir(scan_id) / "result.json"
            if row["status"] != "done":
                raise HTTPException(
                    status_code=409,
                    detail=f"Scan is {row['status']} — not finished yet.")
            if stored.exists():
                import json
                return json.loads(stored.read_text(encoding="utf-8"))
            # result.json lost but the DB has the scores: reconstruct
            row["_frame_scores"] = app.state.db.get_frame_scores(scan_id)
            return _result_from_row(row)

        if job.status in ("queued", "running"):
            # 409, not 400: the request is well-formed, the *state* is not
            # ready yet. The client should keep polling, not correct itself.
            raise HTTPException(
                status_code=409,
                detail=f"Scan is {job.status} — not finished yet.")

        if job.status == "failed":
            raise HTTPException(status_code=409, detail=f"Scan failed: {job.error}")

        assert job.result is not None      # done implies a result
        return job.result

    @app.get("/api/history")
    def get_history(limit: int = 100) -> dict:
        """Past scans, newest first (task 1.7.2).

        Reads SQLite, not the JobStore: the point of history is that it
        survives the process that created it. `limit` caps the payload;
        the UI shows a page of rows, not the whole table.
        """
        if limit < 1 or limit > 500:
            raise HTTPException(
                status_code=400,
                detail="limit must be between 1 and 500")
        rows = app.state.db.list_scans(limit=limit)
        return {
            "scans": [_scan_row_to_dict(r) for r in rows],
            "count": len(rows),
        }

    @app.get("/api/scans/{scan_id}/report")
    def get_report(scan_id: str):
        """Forensic PDF for a FINISHED scan (task 1.7.4).

        Only `done` scans get a report: there is nothing forensic to
        write about a queued or failed analysis, and inventing a
        placeholder would be exactly the kind of fake artefact this
        project refuses to produce. 409 keeps the contract consistent
        with /results (state problem, not request problem).

        Built on demand rather than stored: the PDF is derived data —
        the DB row and result.json are the record, the report is a view
        of them, so a regenerated report can never disagree with the
        result it came from.
        """
        from backend.report import build_report

        job = app.state.jobs.get(scan_id)
        row = app.state.db.get_scan(scan_id)
        if job is None and row is None:
            raise HTTPException(
                status_code=404, detail=f"Unknown scan: {scan_id}")

        status = job.status if job is not None else row["status"]
        if status != "done":
            detail = (f"Scan is {status} — no report available."
                      if status != "failed"
                      else f"Scan failed: {row['error'] if row else job.error}")
            raise HTTPException(status_code=409, detail=detail)

        # the payload: live result if we have it, else the persisted copy
        if job is not None and job.result is not None:
            result = job.result
            filename = job.filename
            analysed_at = job.updated_at
        else:
            stored = st.scan_dir(scan_id) / "result.json"
            if stored.exists():
                import json
                result = json.loads(stored.read_text(encoding="utf-8"))
            else:
                row["_frame_scores"] = app.state.db.get_frame_scores(scan_id)
                result = _result_from_row(row)
            filename = row["filename"]
            analysed_at = row["updated_at"]

        pdf = build_report(
            result,
            {"filename": filename, "scan_id": scan_id,
             "analysed_at": (row or job.__dict__)["updated_at"]
             if row else job.updated_at},
            st.scan_dir(scan_id) / "report.pdf",
        )
        # download attribute = the browser saves it instead of navigating
        return FileResponse(
            pdf,
            media_type="application/pdf",
            filename=f"deeptrace_{scan_id}.pdf",
        )

    @app.delete("/api/scans/{scan_id}")
    def delete_scan(scan_id: str) -> dict:
        """Remove a scan: DB row AND its files on disk (plan test T4).

        T4 asks for exactly this and for NO ORPHANS, so the order is
        deliberate:

          1. refuse anything still queued/running (409) — the worker is
             writing into that directory right now; deleting it mid-run
             would crash the analysis and lose the scan anyway
          2. delete the FILES first — if this fails we abort with the row
             still intact, so history never lists a scan whose evidence
             is gone (a missing-files row is the worse orphan: it looks
             re-openable and isn't)
          3. then the DB row, then the live registry entry

        Unknown id is 404, consistent with every other scan route.
        """
        job = app.state.jobs.get(scan_id)
        row = app.state.db.get_scan(scan_id)
        if job is None and row is None:
            raise HTTPException(
                status_code=404, detail=f"Unknown scan: {scan_id}")

        status = job.status if job is not None else row["status"]
        if status in ("queued", "running"):
            raise HTTPException(
                status_code=409,
                detail=f"Scan is {status} — wait for it to finish "
                       "before deleting it.")

        scan_dir = st.scan_dir(scan_id)
        if scan_dir.exists():
            try:
                shutil.rmtree(scan_dir)
            except OSError as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Could not remove files for {scan_id}: {exc}. "
                           "The scan was NOT deleted.") from exc

        app.state.db.delete_scan(scan_id)
        app.state.jobs.remove(scan_id)   # no-op after a restart (T4 path)
        return {"deleted": scan_id, "files_removed": True}

    return app


# module-level app for `uvicorn backend.api.app:app`
app = create_app()
