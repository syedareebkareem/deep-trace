# DeepTrace API Contract

> **Phase P1.5 · Task 1.5.6**
> This is the **frozen contract** the frontend (P1.6) builds against.
> If a response shape changes, this file and `tests/test_api.py` change
> in the same commit — the tests are executable statements of this doc.

- Base URL (dev): `http://localhost:8000`
- Content type: `application/json` (except the upload, which is multipart)
- Interactive docs: `http://localhost:8000/docs` (Swagger UI)
- Machine schema: `http://localhost:8000/openapi.json`

Run the server:

```powershell
.venv\Scripts\python.exe -m uvicorn backend.api.app:app --reload
```

---

## Conventions

| Rule | Detail |
|---|---|
| Statuses | `queued → running → done` or `queued → running → failed`. Never backwards; `done`/`failed` are terminal. |
| Errors | always `{"detail": "<human sentence>"}` with a 4xx/5xx code |
| Progress | a **list of messages**, not a percentage — the pipeline reports stages, and inventing a percentage would be an invented number |
| Ids | 16 hex chars, unique per upload, own work directory per id |
| Results | fetched from their own endpoint, never embedded in the status response (keeps polling cheap) |

---

## 1. `GET /api/health`

Liveness check. No parameters.

**200**

```json
{"status": "ok", "service": "deeptrace", "version": "0.1.0"}
```

---

## 2. `POST /api/scans` — upload a video

`multipart/form-data`, one field:

| Field | Type | Required | Notes |
|---|---|---|---|
| `video` | file | yes | `.mp4 .mov .avi .mkv .webm .m4v`, ≤ 100 MB, must probe as a real video |

```powershell
curl -X POST http://localhost:8000/api/scans -F "video=@clip.mp4"
```

**202 Accepted** — accepted and queued; the analysis runs in the
background. Poll `GET /api/scans/{id}` for progress.

```json
{
  "id": "a1b2c3d4e5f60718",
  "filename": "clip.mp4",
  "status": "queued",
  "stage": "queued",
  "error": "",
  "created_at": "2026-12-04T09:15:00+00:00",
  "updated_at": "2026-12-04T09:15:00+00:00",
  "progress": []
}
```

**Failure modes** (each keeps the rejected bytes under
`data/scans/rejected/` as evidence):

| Status | When | `detail` contains |
|---|---|---|
| `400` | extension not allowed | `'.txt' is a '.txt' file — expected one of [...]` |
| `400` | bytes are not a video (T2: `.exe` renamed `.mp4`) | `'x.mp4' is not a readable video (…)` |
| `413` | over 100 MB (T3) | `File is larger than the 100 MB limit.` |
| `500` | `ffprobe` missing from PATH | `ffprobe is not available on PATH…` |

> The `filename` the client sends is only used to name the stored file
> and to pick the extension check. **The bytes are what's verified** —
> ffprobe is the authority, never the name.

---

## 3. `GET /api/scans/{id}` — status polling

Poll every **1.5 s** until `status` is `done` or `failed`.

```powershell
curl http://localhost:8000/api/scans/a1b2c3d4e5f60718
```

**200**

```json
{
  "id": "a1b2c3d4e5f60718",
  "filename": "clip.mp4",
  "status": "running",
  "stage": "scored 12/45 frames",
  "error": "",
  "created_at": "2026-12-04T09:15:00+00:00",
  "updated_at": "2026-12-04T09:15:07+00:00",
  "progress": [
    "extracting frames...",
    "detected face in 45/45 frames",
    "scored 12/45 frames"
  ]
}
```

| Field | Meaning |
|---|---|
| `status` | `queued` \| `running` \| `done` \| `failed` — poll until terminal |
| `stage` | latest message, for the spinner label |
| `progress` | every message so far, in order |

**404** — `{"detail": "Unknown scan: a1b2c3d4e5f60718"}`

> **Note:** `result` is deliberately absent. Results have their own
> endpoint so a 1.5-second poll never downloads the whole score array.

---

## 4. `GET /api/scans/{id}/results` — scores and verdict

Call **only after** `status` is `done`.

```powershell
curl http://localhost:8000/api/scans/a1b2c3d4e5f60718/results
```

**200** — the `AnalysisResult.to_dict()` shape from P1.4:

```json
{
  "verdict": "Manipulated",
  "video_score": 0.713402,
  "frame_scores": [0.11, 0.64, 0.72, 0.81],
  "suspicious_frames": [
    {
      "frame_index": 3,
      "score": 0.81,
      "above_threshold": true,
      "in_top_decile": true,
      "reason": "score 0.8100 >= high threshold 0.70; top 10% of this video's frames"
    },
    {
      "frame_index": 2,
      "score": 0.72,
      "above_threshold": true,
      "in_top_decile": true,
      "reason": "score 0.7200 >= high threshold 0.70; top 10% of this video's frames"
    }
  ],
  "method": "mean",
  "thresholds": {"low": 0.4, "high": 0.7, "provisional": true},
  "n_frames_scored": 4,
  "n_frames_no_face": 1,
  "warning": "Model is UNTRAINED — scores are not detections.",
  "per_method": {"mean": 0.713402, "median": 0.68, "topk": 0.76, "top_decile": 0.765},
  "video_path": "data/scans/a1b2c3d4e5f60718/video.mp4"
}
```

| Field | Meaning |
|---|---|
| `verdict` | `"Likely Authentic"` (score ≤ `low`) \| `"Inconclusive"` \| `"Manipulated"` (score ≥ `high`) |
| `video_score` | aggregate of all frame scores, `method` chosen in P1.4 |
| `frame_scores` | one `P(fake)` per scored frame, in frame order |
| `suspicious_frames` | frames above `high` **or** in this video's top decile, sorted by score desc; each carries `reason` so the report can explain itself |
| `thresholds` | `low`/`high` cutoffs plus `provisional: true` until task 1.4.4 calibration |
| `warning` | **non-empty ⇒ surface it in the UI.** An untrained model's numbers are not detections |

**409** while `queued`/`running`:

```json
{"detail": "Scan is running — not finished yet."}
```

**409** if `failed`:

```json
{"detail": "Scan failed: RuntimeError: no face found"}
```

**404** for an unknown id.

> **Why 409, not 400:** the request is well-formed; the *state* isn't
> ready. 400 tells the client to fix its request; 409 tells it to poll
> again. The frontend's polling loop depends on that difference.

---

## 5. `GET /api/history` — past scans (P1.7, task 1.7.2)

Newest first. Reads **SQLite** (`data/deeptrace.db`), so the list is
identical before and after a server restart — this is what makes a
finished analysis re-openable instead of evaporating on shutdown.

```powershell
curl "http://localhost:8000/api/history?limit=50"
```

| Parameter | Type | Default | Bounds |
|---|---|---|---|
| `limit` | int (query) | `100` | 1–500, else `400` |

**200**

```json
{
  "scans": [
    {
      "id": "a1b2c3d4e5f60718",
      "filename": "clip.mp4",
      "status": "done",
      "stage": "complete",
      "error": "",
      "created_at": "2026-12-04T09:15:00+00:00",
      "updated_at": "2026-12-04T09:15:31+00:00",
      "progress": []
    }
  ],
  "count": 1
}
```

Each entry is the **same shape** as `GET /api/scans/{id}` (the frontend
re-uses one renderer for both), with two differences:

- `progress` is always `[]` — progress messages are live-polling state
  and are not part of the durable record;
- `stage` is derived from `status` (`done → "complete"`,
  `failed → "failed"`).

Empty history is `200` with `{"scans": [], "count": 0}`, never `404`.

**Re-opening a scan after a restart:** `GET /api/scans/{id}` and
`GET /api/scans/{id}/results` fall back to the database when the
in-memory job is gone, so any id in this list still answers. Results are
served from `result.json` when present, else rebuilt from the stored
frame scores (same keys as section 4).

---

## 6. `GET /api/scans/{id}/report` — forensic PDF (P1.7, task 1.7.4)

Downloads a PDF report for a **finished** scan. Built on demand from
the stored result — a derived view, never a second source of truth, so
a regenerated report cannot disagree with the result it came from.

```powershell
curl -OJ http://localhost:8000/api/scans/a1b2c3d4e5f60718/report
```

**200** — `application/pdf`, saved as `deeptrace_<id>.pdf`
(`Content-Disposition` carries the filename).

Contents (task 1.7.3): verdict + video score, video info (file, scan
id, analysed at, frames scored/no-face, method, thresholds), the
**frame-score chart** (one bar per sampled frame, colour-coded by the
verdict thresholds — this is the report's embedded image, plan test
T2), the **top 10** suspicious frames each with its `reason`, the model
`warning` whenever the result carries one, and a standing disclaimer
that the analysis is visual-only and a verdict is evidence, not proof.

| Status | When |
|---|---|
| `409` | scan is `queued`/`running` → `{"detail": "Scan is running — no report available."}` |
| `409` | scan `failed` → `{"detail": "Scan failed: <error>"}` |
| `404` | unknown id |

> **Why no report for unfinished scans:** there is nothing forensic to
> write yet, and a placeholder page would be a fake artefact.

---

## 7. `DELETE /api/scans/{id}` — remove a scan (P1.7, plan test T4)

Deletes a finished scan **completely**: the SQLite row (with its
`frame_scores`, via `ON DELETE CASCADE`) *and* `data/scans/<id>/` on
disk. Nothing is left behind in either place — no orphans in the DB,
no directories without a record.

```powershell
curl -X DELETE http://localhost:8000/api/scans/a1b2c3d4e5f60718
```

**200**

```json
{"deleted": "a1b2c3d4e5f60718", "files_removed": true}
```

| Status | When |
|---|---|
| `409` | scan is `queued`/`running` → `{"detail": "Scan is running — wait for it to finish before deleting it."}` (the worker is writing into that directory right now) |
| `404` | unknown id (deleting twice: first `200`, second `404`) |
| `500` | files could not be removed → the scan is **not** deleted (the row stays, so history never lists a scan whose evidence is gone) |

Order of operations is part of the contract: **files first, row
second**, so a failure can only ever leave files-without-a-row (retry-
able), never a row pointing at deleted evidence.

---

## 8. Typical client flow

```
POST /api/scans            → 202 {id, status:"queued"}
        │
        └─ every 1.5 s: GET /api/scans/{id}
                         → 200 status:"running", stage:"..."
                         → 200 status:"done"          ← stop polling
        │
        └─ GET /api/scans/{id}/results → 200 {verdict, video_score, ...}
```

Terminal states: `done` (fetch results) and `failed` (show `error` from
the status response; there are no results). **A client must always reach
a terminal state or give up on its own** — the backend guarantees a
failed analysis ends in `failed`, never in an endless `running`.

---

## 9. Storage layout (server-side, for reference)

```
data/
  deeptrace.db      ← SQLite history (scans + frame_scores); survives restarts
  scans/
    <scan_id>/
      video.mp4        ← as uploaded
      work/            ← frames + crops (pipeline workdir)
      result.json      ← result persisted beside the video (read by P1.7)
      report.pdf       ← generated on demand by GET .../report
    rejected/
      <scan_id>_video.mp4   ← bytes of rejected uploads, kept as evidence
```

---

*Contract enforced by `tests/test_api.py` (T1–T7 + P1.7 history and
restart-survival tests). Changes to this file must land with matching
test changes in the same commit.*
