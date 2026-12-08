"""
tests/test_api.py — Phase P1.5, Task 1.5.7 (API contract tests)

WHAT: pins the HTTP contract in docs/api.md, which P1.6 builds against.

WHY: the frontend can only be as reliable as this contract. Every failure
     mode below compiles happily and only shows up as a broken UI later:

       T1  valid upload      -> 202 + scan id
       T2  .exe renamed .mp4 -> 400  (ffprobe, not the extension)
       T3  oversized         -> 413
       T4  unknown scan      -> 404
       T5  status monotonic  -> queued -> running -> done/failed only
       T6  3 concurrent uploads do not share work dirs
       T7  Swagger UI renders

     `run_analysis=False` in most tests: they are testing the CONTRACT,
     not the model. Building Xception for an upload test would make the
     suite slow and would couple HTTP behaviour to GPU availability.

Run: .venv\\Scripts\\python.exe -m pytest tests\\ -q
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from backend.api.app import Settings, create_app  # noqa: E402
from backend.api.jobs import (  # noqa: E402
    IllegalTransition,
    JobStore,
    ScanJob,
)
from backend.api.validation import (  # noqa: E402
    MAX_UPLOAD_BYTES,
    UploadRejected,
    check_extension,
    check_size,
    probe_video,
    validate_upload,
)
from tests.test_extract import make_synthetic_video  # noqa: E402


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture()
def app(tmp_path):
    """An app writing to a scratch dir, with analysis switched OFF.

    Tests drive the status machine by hand so a scan can be put into any
    state without running the pipeline.
    """
    return create_app(Settings(storage_dir=tmp_path / "scans",
                               run_analysis=False))


@pytest.fixture()
def client(app):
    return TestClient(app)


@pytest.fixture(scope="module")
def tiny_video(tmp_path_factory) -> Path:
    """A real, ffprobe-readable mp4. 1 second is enough to be valid."""
    p = tmp_path_factory.mktemp("vid") / "sample.mp4"
    return make_synthetic_video(p, fps=10, seconds=1)


def _upload(client, name: str, data: bytes):
    return client.post("/api/scans",
                       files={"video": (name, data, "video/mp4")})


# --------------------------------------------------------------------------- #
# T1 — valid upload is accepted
# --------------------------------------------------------------------------- #
class TestValidUpload:
    def test_returns_202_with_scan_id(self, client, tiny_video):
        r = _upload(client, "sample.mp4", tiny_video.read_bytes())
        assert r.status_code == 202, r.text
        body = r.json()
        assert body["id"], "response must carry a scan id"
        assert body["status"] == "queued"
        assert body["filename"] == "sample.mp4"

    def test_scan_is_pollable_after_upload(self, client, tiny_video):
        r = _upload(client, "sample.mp4", tiny_video.read_bytes())
        scan_id = r.json()["id"]

        poll = client.get(f"/api/scans/{scan_id}")
        assert poll.status_code == 200
        assert poll.json()["id"] == scan_id
        assert poll.json()["status"] in ("queued", "running", "done")

    def test_video_file_is_stored(self, client, tiny_video, app):
        r = _upload(client, "sample.mp4", tiny_video.read_bytes())
        scan_id = r.json()["id"]
        stored = list((app.state.settings.storage_dir / scan_id).glob("video*"))
        assert len(stored) == 1, "exactly one stored video per scan"
        assert stored[0].stat().st_size == tiny_video.stat().st_size

    def test_health_endpoint(self, client):
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


# --------------------------------------------------------------------------- #
# T2 — a renamed executable must be rejected
# --------------------------------------------------------------------------- #
class TestWrongType:
    def test_exe_renamed_mp4_is_400(self, client):
        """The extension says .mp4; only probing the bytes says otherwise."""
        fake = b"MZ" + b"\x90" * 64 + b"This is not a video at all." * 8
        r = _upload(client, "totally_a_video.mp4", fake)
        assert r.status_code == 400, r.text
        detail = r.json()["detail"].lower()
        assert "not a readable video" in detail or "video stream" in detail

    def test_rejected_bytes_are_kept_as_evidence(self, client, app):
        """We record our failures rather than deleting them."""
        fake = b"MZ" + b"\x00" * 128
        r = _upload(client, "malware.mp4", fake)
        assert r.status_code == 400
        rejected = app.state.settings.storage_dir / "rejected"
        assert rejected.exists(), "rejected uploads must be preserved"
        assert any(rejected.iterdir())

    def test_wrong_extension_is_400(self, client):
        r = _upload(client, "notes.txt", b"hello")
        assert r.status_code == 400
        assert ".txt" in r.json()["detail"]

    def test_no_extension_is_400(self, client):
        r = _upload(client, "README", b"hello")
        assert r.status_code == 400
        assert "extension" in r.json()["detail"]


# --------------------------------------------------------------------------- #
# T3 — oversized uploads
# --------------------------------------------------------------------------- #
class TestOversize:
    def test_limit_is_enforced_with_413(self, tmp_path):
        """Tested against a small limit so the test does not have to write
        100 MB — the code path is identical."""
        app = create_app(Settings(storage_dir=tmp_path / "s",
                                  max_upload_bytes=1024,
                                  run_analysis=False))
        c = TestClient(app)
        r = _upload(c, "big.mp4", b"x" * 4096)
        assert r.status_code == 413, r.text

    def test_at_the_limit_is_accepted(self, tmp_path):
        app = create_app(Settings(storage_dir=tmp_path / "s",
                                  max_upload_bytes=1024,
                                  run_analysis=False))
        c = TestClient(app)
        # exactly at the limit, one byte over is not
        r = c.post("/api/scans",
                   files={"video": ("ok.mp4", b"x" * 1024, "video/mp4")})
        assert r.status_code in (202, 400), r.text

    def test_real_constant_is_100mb(self):
        assert MAX_UPLOAD_BYTES == 100 * 1024 * 1024

    def test_check_size_raises_413(self):
        with pytest.raises(UploadRejected) as exc:
            check_size(MAX_UPLOAD_BYTES + 1)
        assert exc.value.status == 413


# --------------------------------------------------------------------------- #
# T4 — unknown scan
# --------------------------------------------------------------------------- #
class TestUnknownScan:
    def test_status_is_404(self, client):
        assert client.get("/api/scans/nope").status_code == 404

    def test_results_is_404(self, client):
        assert client.get("/api/scans/nope/results").status_code == 404

    def test_404_message_names_the_id(self, client):
        detail = client.get("/api/scans/xyz").json()["detail"]
        assert "xyz" in detail


# --------------------------------------------------------------------------- #
# T5 — status transitions are monotonic
# --------------------------------------------------------------------------- #
class TestStatusMachine:
    def test_happy_path_is_monotonic(self):
        store = JobStore()
        store.create(ScanJob(id="a", filename="v.mp4", video_path="/v.mp4"))
        seen = [store.get("a").status]
        store.transition("a", "running")
        seen.append(store.get("a").status)
        store.set_result("a", {"verdict": "real"})
        seen.append(store.get("a").status)

        assert seen == ["queued", "running", "done"]

    def test_cannot_go_backwards(self):
        store = JobStore()
        store.create(ScanJob(id="a", filename="v.mp4", video_path="/v.mp4"))
        store.transition("a", "running")
        with pytest.raises(IllegalTransition):
            store.transition("a", "queued")

    def test_done_is_terminal(self):
        store = JobStore()
        store.create(ScanJob(id="a", filename="v.mp4", video_path="/v.mp4"))
        store.transition("a", "running")
        store.set_result("a", {})
        for bad in ("queued", "running", "failed"):
            with pytest.raises(IllegalTransition):
                store.transition("a", bad)

    def test_failed_is_terminal(self):
        store = JobStore()
        store.create(ScanJob(id="a", filename="v.mp4", video_path="/v.mp4"))
        store.transition("a", "running")
        store.transition("a", "failed", error="boom")
        with pytest.raises(IllegalTransition):
            store.transition("a", "done")

    def test_cannot_skip_running_to_done(self):
        """A result must not be attachable before the work started."""
        store = JobStore()
        store.create(ScanJob(id="a", filename="v.mp4", video_path="/v.mp4"))
        with pytest.raises(IllegalTransition):
            store.set_result("a", {})

    def test_results_endpoint_conflicts_while_not_done(self, client, tiny_video):
        """409, not 400: the request is fine, the STATE is not ready."""
        scan_id = _upload(client, "s.mp4", tiny_video.read_bytes()).json()["id"]
        r = client.get(f"/api/scans/{scan_id}/results")
        assert r.status_code == 409
        assert "not finished" in r.json()["detail"]

    def test_results_endpoint_serves_a_finished_scan(self, client, app):
        store = app.state.jobs
        store.create(ScanJob(id="z", filename="v.mp4", video_path="/v.mp4"))
        store.transition("z", "running")
        store.set_result("z", {"verdict": "fake", "video_score": 0.9})

        r = client.get("/api/scans/z/results")
        assert r.status_code == 200
        assert r.json()["verdict"] == "fake"

    def test_results_endpoint_reports_failure(self, client, app):
        store = app.state.jobs
        store.create(ScanJob(id="f", filename="v.mp4", video_path="/v.mp4"))
        store.transition("f", "running")
        store.transition("f", "failed", error="no face found")

        r = client.get("/api/scans/f/results")
        assert r.status_code == 409
        assert "no face found" in r.json()["detail"]


# --------------------------------------------------------------------------- #
# T6 — concurrent uploads stay isolated
# --------------------------------------------------------------------------- #
class TestConcurrency:
    def test_three_concurrent_uploads_get_their_own_dirs(self, client, app,
                                                         tiny_video):
        """Each upload must land in its own directory — a shared one would
        mean one scan overwriting another's video (and results)."""
        payload = tiny_video.read_bytes()
        results: list = []
        errors: list = []

        def post():
            try:
                results.append(_upload(client, "same_name.mp4", payload))
            except Exception as exc:      # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=post) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

        assert not errors, errors
        assert len(results) == 3, [r.status_code for r in results]
        assert all(r.status_code == 202 for r in results), \
            [r.text for r in results]

        ids = {r.json()["id"] for r in results}
        assert len(ids) == 3, "scan ids must be unique"

        # every id has its own directory, each holding exactly one video,
        # and all three filenames were identical
        storage = app.state.settings.storage_dir
        for scan_id in ids:
            files = list((storage / scan_id).glob("video*"))
            assert len(files) == 1, f"{scan_id} has {len(files)} videos"


# --------------------------------------------------------------------------- #
# T7 — Swagger renders
# --------------------------------------------------------------------------- #
class TestDocs:
    def test_swagger_ui_renders(self, client):
        r = client.get("/docs")
        assert r.status_code == 200
        assert "swagger" in r.text.lower()

    def test_openapi_schema_lists_the_contract(self, client):
        r = client.get("/openapi.json")
        assert r.status_code == 200
        paths = r.json()["paths"]
        for expected in ("/api/scans", "/api/scans/{scan_id}",
                         "/api/scans/{scan_id}/results"):
            assert expected in paths, f"missing {expected} from the schema"


# --------------------------------------------------------------------------- #
# validation unit tests (task 1.5.2)
# --------------------------------------------------------------------------- #
class TestValidation:
    @pytest.mark.parametrize("ext", [".mp4", ".MP4", ".mov", ".mkv", ".webm"])
    def test_accepted_extensions(self, ext):
        assert check_extension(f"clip{ext}") == ext.lower()

    @pytest.mark.parametrize("ext", [".exe", ".txt", ".zip", ".py"])
    def test_rejected_extensions(self, ext):
        with pytest.raises(UploadRejected) as exc:
            check_extension(f"clip{ext}")
        assert exc.value.status == 400

    def test_validate_upload_returns_extension(self):
        assert validate_upload("a.mp4", 10) == ".mp4"

    def test_probe_rejects_non_video_bytes(self, tmp_path):
        p = tmp_path / "notvideo.mp4"
        p.write_bytes(b"MZ" + b"\x00" * 512)
        with pytest.raises(UploadRejected) as exc:
            probe_video(p)
        assert exc.value.status == 400

    def test_probe_accepts_a_real_video(self, tiny_video):
        info = probe_video(tiny_video)
        assert info.get("format_name")

# --------------------------------------------------------------------------- #
# docs/api.md is the contract P1.6 builds against - so it must not drift
# from what the code actually returns. Parse the example JSON out of the
# doc and compare its KEYS with a real AnalysisResult.to_dict().
# --------------------------------------------------------------------------- #
class TestContractDocMatchesReality:
    def _results_example(self) -> dict:
        doc = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
        # the doc uses an em dash after **200**
        start = doc.index("AnalysisResult.to_dict()")
        first = doc.index("```json", start) + len("```json\n")
        end = doc.index("```", first)
        return json.loads(doc[first:end])

    def test_results_example_parses_and_has_the_real_keys(self):
        from backend.pipeline.aggregate import analyze_scores

        documented = self._results_example()
        real = analyze_scores([0.1, 0.6, 0.9], warning="w").to_dict()

        assert set(documented) == set(real), (
            f"docs/api.md documents {sorted(documented)} but the code "
            f"returns {sorted(real)} - the frontend would break")

    def test_verdict_values_in_doc_are_the_real_ones(self):
        doc = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
        from backend.pipeline.aggregate import (
            VERDICT_INCONCLUSIVE, VERDICT_LIKELY_AUTHENTIC,
            VERDICT_MANIPULATED)
        for v in (VERDICT_MANIPULATED, VERDICT_LIKELY_AUTHENTIC,
                  VERDICT_INCONCLUSIVE):
            assert v in doc, f"docs/api.md never mentions verdict {v!r}"

    def test_threshold_keys_in_doc_are_the_real_ones(self):
        from backend.pipeline.aggregate import Thresholds
        documented = self._results_example()["thresholds"]
        assert set(documented) == set(Thresholds().to_dict()), (
            "threshold shape in docs/api.md has drifted from Thresholds.to_dict()")

    def test_suspicious_frame_keys_in_doc_are_the_real_ones(self):
        from backend.pipeline.aggregate import suspicious_frames
        real_entry = suspicious_frames([0.1, 0.9])[0]
        documented = self._results_example()["suspicious_frames"][0]
        assert set(documented) == set(real_entry), (
            "suspicious_frames shape in docs/api.md has drifted")

    def test_error_shape_is_documented(self):
        """Every error body is {"detail": ...}; the doc must say so."""
        doc = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
        assert '"detail"' in doc

    def test_history_example_matches_the_real_endpoint(self, tmp_path, tiny_video):
        """docs/api.md section 5 must be the actual /api/history shape."""
        doc = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
        start = doc.index("GET /api/history")
        first = doc.index("```json", start) + len("```json\n")
        end = doc.index("```", first)
        documented = json.loads(doc[first:end])

        client = TestClient(create_app(Settings(
            storage_dir=tmp_path / "scans", run_analysis=False)))
        # a real row, so the row shape (not just the envelope) is compared
        client.post("/api/scans",
                    files={"video": ("clip.mp4", tiny_video.read_bytes(),
                                     "video/mp4")})
        real = client.get("/api/history").json()

        assert set(documented) == set(real), (
            f"doc says {sorted(documented)}, endpoint returns {sorted(real)}")
        assert set(documented["scans"][0]) == set(real["scans"][0]), (
            "history row shape in docs/api.md has drifted from the endpoint")


# --------------------------------------------------------------------------- #
# /results has TWO builders: AnalysisResult.to_dict() while the job is in
# memory, and _result_from_row() from SQLite after a restart. The doc
# contract test only checks the FIRST against the doc, so the second could
# (and did) return a shorter payload with no test noticing.
# --------------------------------------------------------------------------- #
class TestDbFallbackMatchesTheContract:
    SCORES = [0.1, 0.6, 0.9, 0.35]

    @staticmethod
    def _row(scores) -> dict:
        return {
            "id": "a1b2c3d4e5f60718",
            "filename": "clip.mp4",
            "video_path": "data/scans/a1b2c3d4e5f60718/video.mp4",
            "verdict": "Inconclusive",
            "video_score": 0.4875,
            "method": "mean",
            "warning": "",
            "n_frames_scored": len(scores),
            "n_frames_no_face": 0,
            "_frame_scores": [
                {"frame_index": i, "score": s, "flagged": 0, "reason": ""}
                for i, s in enumerate(scores)
            ],
        }

    def test_rebuilt_payload_has_every_contract_key(self):
        from backend.api.app import _result_from_row
        from backend.pipeline.aggregate import analyze_scores

        rebuilt = _result_from_row(self._row(self.SCORES))
        real = analyze_scores(self.SCORES).to_dict()

        assert set(rebuilt) == set(real), (
            "the restarted-server /results payload is missing "
            f"{sorted(set(real) - set(rebuilt))} or has extra "
            f"{sorted(set(rebuilt) - set(real))} compared with "
            "AnalysisResult.to_dict() — a client would see a different "
            "shape depending on whether the server had been restarted")

    def test_per_method_is_recomputed_not_silently_dropped(self):
        from backend.api.app import _result_from_row
        from backend.pipeline.aggregate import analyze_scores

        rebuilt = _result_from_row(self._row(self.SCORES))
        real = analyze_scores(self.SCORES).to_dict()

        assert rebuilt["per_method"], "per_method came back empty"
        assert set(rebuilt["per_method"]) == set(real["per_method"])
        for name, value in real["per_method"].items():
            assert rebuilt["per_method"][name] == pytest.approx(value, abs=1e-5), (
                f"recomputed {name} disagrees with the value the original "
                "analysis produced"
            )

    def test_video_path_survives_the_rebuild(self):
        from backend.api.app import _result_from_row

        rebuilt = _result_from_row(self._row(self.SCORES))
        assert rebuilt["video_path"] == "data/scans/a1b2c3d4e5f60718/video.mp4"

    def test_empty_scores_do_not_crash_the_rebuild(self):
        from backend.api.app import _result_from_row

        row = self._row([])
        row["n_frames_scored"] = 0
        rebuilt = _result_from_row(row)
        assert rebuilt["frame_scores"] == []
        assert rebuilt["per_method"] == {}      # nothing to aggregate


# --------------------------------------------------------------------------- #
# Gate P1.5 needs a full analysis triggerable with NO frontend. The gate is
# demonstrated by running the real server against a real testkit video and
# polling to a terminal state - here as an automated proof that the wiring
# (upload -> background task -> analyze_video -> results) actually works.
# --------------------------------------------------------------------------- #
class TestEndToEndWiring:
    def test_upload_reaches_done_and_serves_results(self, tmp_path):
        """The whole P1.5 contract in one test, with the REAL pipeline
        behind it but analysis replaced by a stub that records it was
        called - so the test stays fast while proving the wiring.
        """
        from backend.pipeline.aggregate import AnalysisResult

        called = {}

        app = create_app(Settings(storage_dir=tmp_path / "scans",
                                  run_analysis=False))
        c = TestClient(app)

        real_analyze = None

        def fake_analyze(video_path, **kwargs):
            called["video_path"] = video_path
            called["progress"] = kwargs.get("progress")
            if kwargs.get("progress"):
                kwargs["progress"]("extracting frames...")
                kwargs["progress"]("scored 1/1 frames")
            return AnalysisResult(
                verdict="Inconclusive", video_score=0.5,
                frame_scores=[0.5],
                suspicious_frames=[],
                warning="stub")

        # swap the pipeline function the background task imports
        import backend.pipeline.aggregate as agg
        real_analyze = agg.analyze_video
        agg.analyze_video = fake_analyze
        try:
            # a real video so validation passes
            video = make_synthetic_video(tmp_path / "e2e.mp4",
                                         fps=10, seconds=1)
            r = c.post("/api/scans",
                       files={"video": ("e2e.mp4", video.read_bytes(),
                                        "video/mp4")})
            assert r.status_code == 202, r.text
            scan_id = r.json()["id"]

            # TestClient runs BackgroundTasks synchronously after response
            status = c.get(f"/api/scans/{scan_id}").json()
            assert status["status"] in ("queued", "running", "done")

            # drive it to done exactly as the background task would
            app.state.run_scan(scan_id)

            status = c.get(f"/api/scans/{scan_id}").json()
            assert status["status"] == "done", status
            assert status["progress"], "progress messages must be recorded"

            res = c.get(f"/api/scans/{scan_id}/results")
            assert res.status_code == 200, res.text
            assert res.json()["verdict"] == "Inconclusive"

            # the result file is persisted beside the video (P1.7 reads it)
            stored = tmp_path / "scans" / scan_id / "result.json"
            assert stored.exists(), "result.json must be written to disk"

            # progress callback actually forwarded pipeline messages
            assert called["progress"] is not None
        finally:
            agg.analyze_video = real_analyze


# --------------------------------------------------------------------------- #
# P1.7 / task 1.7.2 - persistence: history in SQLite, survives a restart.
# "Restart" here means a BRAND-NEW app object over the same storage dir:
# a fresh JobStore (the in-memory dict is empty) + the same DB file,
# which is exactly what happens when uvicorn is stopped and started.
# --------------------------------------------------------------------------- #
class TestHistoryPersistence:
    @staticmethod
    def _app(tmp_path):
        return create_app(Settings(storage_dir=tmp_path / "scans",
                                   run_analysis=False))

    @staticmethod
    def _upload(c, tiny_video, name="clip.mp4"):
        r = c.post("/api/scans",
                   files={"video": (name, tiny_video.read_bytes(),
                                    "video/mp4")})
        assert r.status_code == 202, r.text
        return r.json()["id"]

    @staticmethod
    def _finish(app, scan_id):
        """Drive a scan to done exactly as the background task would."""
        from backend.pipeline.aggregate import AnalysisResult
        import backend.pipeline.aggregate as agg

        real = agg.analyze_video
        agg.analyze_video = lambda *a, **k: AnalysisResult(
            verdict="Inconclusive", video_score=0.5,
            frame_scores=[0.5, 0.6],
            suspicious_frames=[{"frame_index": 1, "score": 0.6,
                                "above_threshold": False,
                                "in_top_decile": True,
                                "reason": "top 10% of this video's frames"}],
            warning="stub")
        try:
            app.state.run_scan(scan_id)
        finally:
            agg.analyze_video = real

    # --------------------------- task 1.7.2 ----------------------------- #
    def test_upload_appears_in_history_immediately(self, tmp_path, tiny_video):
        app = self._app(tmp_path)
        c = TestClient(app)
        scan_id = self._upload(c, tiny_video)

        hist = c.get("/api/history")
        assert hist.status_code == 200, hist.text
        body = hist.json()
        assert body["count"] == 1
        row = body["scans"][0]
        assert row["id"] == scan_id
        assert row["filename"] == "clip.mp4"
        assert row["status"] in ("queued", "running")
        assert set(row) == {"id", "filename", "status", "stage", "error",
                            "created_at", "updated_at", "progress"}

    def test_finished_scan_shows_verdict_in_history(self, tmp_path, tiny_video):
        app = self._app(tmp_path)
        c = TestClient(app)
        scan_id = self._upload(c, tiny_video)
        self._finish(app, scan_id)

        row = c.get("/api/history").json()["scans"][0]
        assert row["status"] == "done"
        assert row["stage"] == "complete"

    def test_history_is_newest_first(self, tmp_path, tiny_video):
        app = self._app(tmp_path)
        c = TestClient(app)
        ids = [self._upload(c, tiny_video, name=f"v{i}.mp4")
               for i in range(3)]
        got = [r["id"] for r in c.get("/api/history").json()["scans"]]
        assert got == list(reversed(ids)), "history must be newest first"

    def test_limit_is_validated(self, tmp_path, tiny_video):
        app = self._app(tmp_path)
        c = TestClient(app)
        self._upload(c, tiny_video)
        assert c.get("/api/history?limit=0").status_code == 400
        assert c.get("/api/history?limit=501").status_code == 400
        assert c.get("/api/history?limit=1").status_code == 200
        assert c.get("/api/history?limit=1").json()["count"] == 1

    def test_empty_history_is_200_not_404(self, tmp_path):
        c = TestClient(self._app(tmp_path))
        body = c.get("/api/history").json()
        assert body == {"scans": [], "count": 0}

    # ------------------- restart survival (the point) ------------------- #
    def test_history_survives_a_restart(self, tmp_path, tiny_video):
        first = self._app(tmp_path)
        c1 = TestClient(first)
        scan_id = self._upload(c1, tiny_video)
        self._finish(first, scan_id)

        # RESTART: new app = empty JobStore, same storage dir + DB file
        second = self._app(tmp_path)
        c2 = TestClient(second)
        assert second.state.jobs.get(scan_id) is None, \
            "sanity: the in-memory store really is empty after restart"

        hist = c2.get("/api/history").json()
        assert hist["count"] == 1, "history lost across restart"
        assert hist["scans"][0]["id"] == scan_id
        assert hist["scans"][0]["status"] == "done"

        # the scan can be re-opened, not just listed
        status = c2.get(f"/api/scans/{scan_id}")
        assert status.status_code == 200, status.text
        assert status.json()["status"] == "done"

        res = c2.get(f"/api/scans/{scan_id}/results")
        assert res.status_code == 200, res.text
        assert res.json()["verdict"] == "Inconclusive"

    def test_results_rebuilt_from_db_when_result_json_is_gone(
            self, tmp_path, tiny_video):
        """result.json is a convenience; the DB is the record of truth."""
        first = self._app(tmp_path)
        c1 = TestClient(first)
        scan_id = self._upload(c1, tiny_video)
        self._finish(first, scan_id)

        stored = tmp_path / "scans" / scan_id / "result.json"
        assert stored.exists()
        stored.unlink()                      # simulate losing the file

        c2 = TestClient(self._app(tmp_path))
        res = c2.get(f"/api/scans/{scan_id}/results")
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["verdict"] == "Inconclusive"
        assert body["frame_scores"] == [0.5, 0.6]
        # flagged frame comes back WITH its reason
        assert body["suspicious_frames"][0]["frame_index"] == 1
        assert "top 10%" in body["suspicious_frames"][0]["reason"]
        # same top-level keys as the on-disk result had (contract shape)
        assert {"verdict", "video_score", "frame_scores",
                "suspicious_frames", "method", "thresholds",
                "n_frames_scored", "n_frames_no_face",
                "warning"} <= set(body)

    def test_failed_scan_stays_failed_after_restart(self, tmp_path, tiny_video):
        first = self._app(tmp_path)
        c1 = TestClient(first)
        scan_id = self._upload(c1, tiny_video)

        import backend.pipeline.aggregate as agg
        real = agg.analyze_video

        def boom(*a, **k):
            raise RuntimeError("pipeline exploded")
        agg.analyze_video = boom
        try:
            first.state.run_scan(scan_id)
        finally:
            agg.analyze_video = real

        assert c1.get(f"/api/scans/{scan_id}").json()["status"] == "failed"

        c2 = TestClient(self._app(tmp_path))
        assert c2.get("/api/history").json()["scans"][0]["status"] == "failed"
        # results of a failed scan are a 409 with the error, after restart
        r = c2.get(f"/api/scans/{scan_id}/results")
        assert r.status_code == 409
        assert "pipeline exploded" in r.json()["detail"]

    def test_unknown_scan_is_still_404_after_restart(self, tmp_path):
        c = TestClient(self._app(tmp_path))
        assert c.get("/api/scans/nope").status_code == 404
        assert c.get("/api/scans/nope/results").status_code == 404


# --------------------------------------------------------------------------- #
# P1.7 / task 1.7.4 - GET /api/scans/{id}/report (PDF download)
# --------------------------------------------------------------------------- #
class TestReportEndpoint:
    @staticmethod
    def _app(tmp_path):
        return create_app(Settings(storage_dir=tmp_path / "scans",
                                   run_analysis=False))

    @staticmethod
    def _done_scan(tmp_path, tiny_video):
        """Upload + drive to done; returns (client, scan_id)."""
        from backend.pipeline.aggregate import AnalysisResult
        import backend.pipeline.aggregate as agg

        app = TestReportEndpoint._app(tmp_path)
        c = TestClient(app)
        r = c.post("/api/scans",
                   files={"video": ("clip.mp4", tiny_video.read_bytes(),
                                    "video/mp4")})
        assert r.status_code == 202, r.text
        scan_id = r.json()["id"]

        real = agg.analyze_video
        agg.analyze_video = lambda *a, **k: AnalysisResult(
            verdict="Inconclusive", video_score=0.5,
            frame_scores=[0.5, 0.6],
            suspicious_frames=[{"frame_index": 1, "score": 0.6,
                                "above_threshold": False,
                                "in_top_decile": True,
                                "reason": "top 10% of this video's frames"}],
            warning="Model is UNTRAINED - scores are not detections.")
        try:
            app.state.run_scan(scan_id)
        finally:
            agg.analyze_video = real
        return c, scan_id

    def test_report_downloads_for_a_finished_scan(self, tmp_path, tiny_video):
        from pypdf import PdfReader

        c, scan_id = self._done_scan(tmp_path, tiny_video)
        r = c.get(f"/api/scans/{scan_id}/report")
        assert r.status_code == 200, r.text
        assert r.headers["content-type"] == "application/pdf"
        assert scan_id in r.headers["content-disposition"]
        # the bytes really are a parseable PDF, not just a header
        pdf = tmp_path / "dl.pdf"
        pdf.write_bytes(r.content)
        assert pdf.read_bytes()[:5] == b"%PDF-"
        text = "\n".join((p.extract_text() or "")
                         for p in PdfReader(str(pdf)).pages)
        assert "Inconclusive" in text
        assert "clip.mp4" in text

    def test_report_survives_a_restart(self, tmp_path, tiny_video):
        """History row exists -> report still builds after 'restart'."""
        from pypdf import PdfReader

        c, scan_id = self._done_scan(tmp_path, tiny_video)
        c2 = TestClient(self._app(tmp_path))     # fresh app, empty jobs
        assert c2.get("/api/history").json()["count"] == 1

        r = c2.get(f"/api/scans/{scan_id}/report")
        assert r.status_code == 200, r.text
        pdf = tmp_path / "dl2.pdf"
        pdf.write_bytes(r.content)
        text = "\n".join((p.extract_text() or "")
                         for p in PdfReader(str(pdf)).pages)
        assert "Inconclusive" in text

    def test_queued_scan_is_409_not_a_fake_report(self, tmp_path, tiny_video):
        c = TestClient(self._app(tmp_path))
        r = c.post("/api/scans",
                   files={"video": ("clip.mp4", tiny_video.read_bytes(),
                                    "video/mp4")})
        scan_id = r.json()["id"]
        rep = c.get(f"/api/scans/{scan_id}/report")
        assert rep.status_code == 409
        assert "no report available" in rep.json()["detail"]

    def test_failed_scan_is_409_with_the_error(self, tmp_path, tiny_video):
        from backend.pipeline.aggregate import AnalysisResult
        import backend.pipeline.aggregate as agg

        app = self._app(tmp_path)
        c = TestClient(app)
        r = c.post("/api/scans",
                   files={"video": ("clip.mp4", tiny_video.read_bytes(),
                                    "video/mp4")})
        scan_id = r.json()["id"]

        real = agg.analyze_video

        def boom(*a, **k):
            raise RuntimeError("pipeline exploded")
        agg.analyze_video = boom
        try:
            app.state.run_scan(scan_id)
        finally:
            agg.analyze_video = real

        rep = c.get(f"/api/scans/{scan_id}/report")
        assert rep.status_code == 409
        assert "pipeline exploded" in rep.json()["detail"]

    def test_unknown_scan_report_is_404(self, tmp_path):
        c = TestClient(self._app(tmp_path))
        r = c.get("/api/scans/nope/report")
        assert r.status_code == 404
        assert "nope" in r.json()["detail"]


# --------------------------------------------------------------------------- #
# P1.7 plan test T4: "Deleting a scan removes DB row AND its files (no
# orphans)". The endpoint refuses to delete anything still in flight, and
# deletes FILES FIRST so a failure can never leave history pointing at
# evidence that is gone.
# --------------------------------------------------------------------------- #
class TestDeleteScan:
    @staticmethod
    def _app(tmp_path):
        return create_app(Settings(storage_dir=tmp_path / "scans",
                                   run_analysis=False))

    @staticmethod
    def _upload(c, tiny_video, name="clip.mp4"):
        r = c.post("/api/scans",
                   files={"video": (name, tiny_video.read_bytes(),
                                    "video/mp4")})
        assert r.status_code == 202, r.text
        return r.json()["id"]

    @staticmethod
    def _finish(app, scan_id):
        from backend.pipeline.aggregate import AnalysisResult
        import backend.pipeline.aggregate as agg

        real = agg.analyze_video
        agg.analyze_video = lambda *a, **k: AnalysisResult(
            verdict="Inconclusive", video_score=0.5,
            frame_scores=[0.5, 0.6], suspicious_frames=[], warning="stub")
        try:
            app.state.run_scan(scan_id)
        finally:
            agg.analyze_video = real

    def test_delete_removes_row_and_files_no_orphans(self, tmp_path,
                                                     tiny_video):
        """The T4 core: after DELETE, neither the row nor the files exist."""
        app = self._app(tmp_path)
        c = TestClient(app)
        scan_id = self._upload(c, tiny_video)
        self._finish(app, scan_id)

        scan_dir = tmp_path / "scans" / scan_id
        assert scan_dir.exists(), "sanity: files exist before delete"
        assert (scan_dir / "result.json").exists()
        assert app.state.db.get_scan(scan_id) is not None

        r = c.delete(f"/api/scans/{scan_id}")
        assert r.status_code == 200, r.text
        assert r.json() == {"deleted": scan_id, "files_removed": True}

        assert not scan_dir.exists(), "files must be gone (no orphans)"
        assert app.state.db.get_scan(scan_id) is None, "row must be gone"
        # the live registry too, so the id cannot be re-polled into life
        assert app.state.jobs.get(scan_id) is None

        # every read route now says 404 - nothing half-alive remains
        assert c.get(f"/api/scans/{scan_id}").status_code == 404
        assert c.get(f"/api/scans/{scan_id}/results").status_code == 404
        assert c.get(f"/api/scans/{scan_id}/report").status_code == 404
        assert c.get("/api/history").json()["count"] == 0

    def test_delete_frame_scores_leave_no_orphan_rows(self, tmp_path,
                                                      tiny_video):
        """The DB half of T4: frame_scores cascade with the scan row."""
        app = self._app(tmp_path)
        c = TestClient(app)
        scan_id = self._upload(c, tiny_video)
        self._finish(app, scan_id)      # saves 2 frame scores

        with app.state.db._connect() as conn:      # noqa: SLF001 - white-box
            n = conn.execute(
                "SELECT COUNT(*) FROM frame_scores WHERE scan_id=?",
                (scan_id,)).fetchone()[0]
        assert n == 2, "sanity: scores exist before delete"

        c.delete(f"/api/scans/{scan_id}")
        with app.state.db._connect() as conn:      # noqa: SLF001
            n = conn.execute(
                "SELECT COUNT(*) FROM frame_scores WHERE scan_id=?",
                (scan_id,)).fetchone()[0]
        assert n == 0, "frame_scores orphaned by delete (CASCADE not firing)"

    def test_delete_in_flight_scan_is_refused(self, tmp_path, tiny_video):
        """A queued scan is being written to right now - 409, keep all."""
        app = self._app(tmp_path)
        c = TestClient(app)
        scan_id = self._upload(c, tiny_video)      # run_analysis=False -> queued
        scan_dir = tmp_path / "scans" / scan_id

        r = c.delete(f"/api/scans/{scan_id}")
        assert r.status_code == 409, r.text
        assert "wait for it to finish" in r.json()["detail"]

        assert scan_dir.exists(), "refused delete must touch nothing"
        assert app.state.db.get_scan(scan_id) is not None

    def test_delete_unknown_id_is_404(self, tmp_path):
        c = TestClient(self._app(tmp_path))
        r = c.delete("/api/scans/nope")
        assert r.status_code == 404
        assert "nope" in r.json()["detail"]

    def test_delete_twice_second_is_404(self, tmp_path, tiny_video):
        """Deleting nothing twice must not be a server error (T4 path)."""
        app = self._app(tmp_path)
        c = TestClient(app)
        scan_id = self._upload(c, tiny_video)
        self._finish(app, scan_id)
        assert c.delete(f"/api/scans/{scan_id}").status_code == 200
        assert c.delete(f"/api/scans/{scan_id}").status_code == 404

    def test_delete_works_after_restart_row_only(self, tmp_path, tiny_video):
        """The restarted-server path: job gone, only the DB row remains."""
        first = self._app(tmp_path)
        c1 = TestClient(first)
        scan_id = self._upload(c1, tiny_video)
        self._finish(first, scan_id)

        second = self._app(tmp_path)           # fresh JobStore, same DB
        c2 = TestClient(second)
        assert second.state.jobs.get(scan_id) is None, \
            "sanity: in-memory job really is gone"

        r = c2.delete(f"/api/scans/{scan_id}")
        assert r.status_code == 200, r.text
        assert not (tmp_path / "scans" / scan_id).exists()
        assert second.state.db.get_scan(scan_id) is None
        assert c2.get("/api/history").json()["count"] == 0


# --------------------------------------------------------------------------- #
# P1.7 plan test T1: "10 scans -> all 10 in history after full process
# restart". The persistence test above proves ONE scan survives; the plan
# asks for ten, which also exercises ordering and the limit window.
# --------------------------------------------------------------------------- #
class TestTenScansSurviveRestart:
    def test_ten_scans_all_present_after_restart(self, tmp_path, tiny_video):
        from backend.pipeline.aggregate import AnalysisResult
        import backend.pipeline.aggregate as agg

        def make_app():
            return create_app(Settings(storage_dir=tmp_path / "scans",
                                       run_analysis=False))

        first = make_app()
        c1 = TestClient(first)
        real = agg.analyze_video
        agg.analyze_video = lambda *a, **k: AnalysisResult(
            verdict="Inconclusive", video_score=0.5,
            frame_scores=[0.5], suspicious_frames=[], warning="stub")
        try:
            ids = []
            for i in range(10):
                r = c1.post("/api/scans",
                            files={"video": (f"clip{i}.mp4",
                                             tiny_video.read_bytes(),
                                             "video/mp4")})
                assert r.status_code == 202, r.text
                ids.append(r.json()["id"])
                first.state.run_scan(r.json()["id"])
        finally:
            agg.analyze_video = real

        assert c1.get("/api/history").json()["count"] == 10

        # FULL restart: brand-new app, empty JobStore, same DB file
        second = make_app()
        c2 = TestClient(second)
        assert all(second.state.jobs.get(i) is None for i in ids), \
            "sanity: in-memory store empty after restart"

        body = c2.get("/api/history").json()
        assert body["count"] == 10, "a scan was lost across the restart"
        got = [row["id"] for row in body["scans"]]
        assert got == list(reversed(ids)), "history must be newest first"
        assert all(row["status"] == "done" for row in body["scans"])
        # all ten are re-openable, not just listed
        for i in ids:
            assert c2.get(f"/api/scans/{i}/results").status_code == 200
