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
from fastapi.responses import JSONResponse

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

    def scan_dir(self, scan_id: str) -> Path:
        return self.storage_dir / scan_id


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
        except Exception as exc:      # noqa: BLE001 — surface, never swallow
            # A failed scan must END, not hang. The UI polls until it sees
            # a terminal state, so anything that escapes here without
            # `failed` leaves an infinite spinner on screen (P1.6, T3).
            app.state.jobs.transition(
                scan_id, "failed", stage="failed", error=f"{type(exc).__name__}: {exc}")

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

        if st.run_analysis:
            background.add_task(run, scan_id)

        return JSONResponse(status_code=202, content=job.to_dict())

    @app.get("/api/scans/{scan_id}")
    def get_scan(scan_id: str) -> dict:
        """Status polling endpoint (task 1.5.3)."""
        job = app.state.jobs.get(scan_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Unknown scan: {scan_id}")
        return job.to_dict()

    @app.get("/api/scans/{scan_id}/results")
    def get_results(scan_id: str) -> dict:
        """Scores, verdict and suspicious frames (task 1.5.4)."""
        job = app.state.jobs.get(scan_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Unknown scan: {scan_id}")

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

    return app


# module-level app for `uvicorn backend.api.app:app`
app = create_app()
