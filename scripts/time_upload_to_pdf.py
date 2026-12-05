"""Phase P1.7, plan test T6 — end-to-end timing, upload -> PDF.

WHAT IT MEASURES
    Wall-clock seconds from POST /api/scans to a downloaded report.pdf,
    for a 30 s video, on CPU, with the REAL pipeline (no stubs). The plan
    sets the bar at <= 60 s (plan.md line 361).

WHY A LIVE SERVER AND NOT TestClient
    TestClient runs the app in-process and shares the test's thread pool;
    it would measure Python, not the system. This starts uvicorn the same
    way the README tells a human to, so the number includes upload,
    frame extraction, face detection, inference, aggregation and PDF
    build — everything the supervisor will wait for.

WHY THE NUMBER IS RECORDED, NOT ASSERTED
    A timing test that fails on a busy laptop teaches nothing and gets
    deleted. This script prints the measurement and writes it to
    evidence/; the pass/fail judgement is recorded next to it by hand,
    with the machine stated. Do not silently tighten or loosen the 60 s.

USAGE
    .venv\\Scripts\\python.exe scripts\\time_upload_to_pdf.py \\
        [--video data\\testkit\\timing_30s.mp4] [--port 8137]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def wait_http(url: str, timeout_s: float = 30.0) -> None:
    """Block until the dev server answers, or raise."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status < 500:
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(0.25)
    raise RuntimeError(f"server never came up at {url}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", default="data/testkit/timing_30s.mp4")
    ap.add_argument("--port", type=int, default=8137)
    ap.add_argument("--out", default="evidence/phases/P1.7/t6-upload-to-pdf.json")
    args = ap.parse_args()

    video = ROOT / args.video
    if not video.exists():
        print(f"MISSING video: {video}", file=sys.stderr)
        return 2

    # probe the input so the record states what was actually timed
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
        capture_output=True, text=True, check=True)
    duration_s = float(probe.stdout.strip())

    port = args.port
    base = f"http://127.0.0.1:{port}"
    log_path = ROOT / "evidence" / "phases" / "P1.7" / "t6-server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    with open(log_path, "w", encoding="utf-8") as log:
        server = subprocess.Popen(
            [str(ROOT / ".venv" / "Scripts" / "python.exe"), "-m", "uvicorn",
             "backend.api.app:app", "--host", "127.0.0.1",
             "--port", str(port), "--log-level", "warning"],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)

    scan_id = None
    try:
        wait_http(f"{base}/openapi.json")

        # ---- 1. upload, clock starts -------------------------------- #
        t0 = time.perf_counter()
        boundary = "----deeptraceT6"
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="video"; '
            f'filename="{video.name}"\r\n'
            "Content-Type: video/mp4\r\n\r\n"
        ).encode() + video.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(
            f"{base}/api/scans", data=body, method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            scan_id = json.loads(r.read())["id"]
        t_upload = time.perf_counter() - t0
        print(f"upload accepted in {t_upload:.2f}s  id={scan_id}")

        # ---- 2. poll to terminal ------------------------------------ #
        t_poll0 = time.perf_counter()
        status, last_stage = "queued", ""
        while status not in ("done", "failed"):
            time.sleep(1.0)
            with urllib.request.urlopen(
                    f"{base}/api/scans/{scan_id}", timeout=10) as r:
                j = json.loads(r.read())
            status = j["status"]
            if j.get("stage") and j["stage"] != last_stage:
                last_stage = j["stage"]
                print(f"  [{time.perf_counter() - t_poll0:6.2f}s] {last_stage}")
        t_poll = time.perf_counter() - t_poll0
        if status == "failed":
            print(f"FAILED: {j.get('error')}", file=sys.stderr)
            return 1

        # ---- 3. fetch the PDF, clock stops --------------------------- #
        t1 = time.perf_counter()
        with urllib.request.urlopen(
                f"{base}/api/scans/{scan_id}/report", timeout=60) as r:
            pdf = r.read()
        t_pdf = time.perf_counter() - t1
        total = time.perf_counter() - t0

        if not pdf.startswith(b"%PDF"):
            print("report is not a PDF", file=sys.stderr)
            return 1

        record = {
            "test": "P1.7 T6 — upload -> PDF <= 60s for a 30s video on CPU",
            "video": args.video,
            "video_duration_s": duration_s,
            "upload_s": round(t_upload, 2),
            "analysis_s": round(t_poll, 2),
            "pdf_s": round(t_pdf, 2),
            "total_s": round(total, 2),
            "budget_s": 60,
            "passed": total <= 60,
            "pdf_bytes": len(pdf),
            "scan_id": scan_id,
            "cpu_only": True,
            "python": sys.version.split()[0],
            "note": "measured, not asserted — see scripts/time_upload_to_pdf.py",
        }
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            # never overwrite a measurement: suffix with a timestamp
            out = out.with_name(out.stem + f"_{int(time.time())}" + out.suffix)
        out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

        print()
        print(f"  upload   {t_upload:6.2f}s")
        print(f"  analyse  {t_poll:6.2f}s")
        print(f"  pdf      {t_pdf:6.2f}s")
        print(f"  TOTAL    {total:6.2f}s   (budget 60s)  "
              f"{'PASS' if total <= 60 else 'OVER BUDGET'}")
        print(f"  written: {out.relative_to(ROOT)}")
        return 0 if total <= 60 else 1
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
        # The scan's files stay on disk under data/scans/<id>/ as proof of
        # the run; data/* is gitignored, so only the JSON record is committed.


if __name__ == "__main__":
    raise SystemExit(main())
