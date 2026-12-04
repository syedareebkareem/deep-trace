# Gate P1.5 — full analysis via curl only, no frontend

**Date:** 2026-12-04
**Gate requirement:** *"a full analysis can be triggered and completed
using only curl/Swagger — no frontend yet. Both members can explain why
polling, not websockets, for V1."*

Server under test:

```powershell
.venv\Scripts\python.exe -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000
```

Video: `data/testkit/original_000.mp4` (873 KB, part of the committed
test kit). Predictor: **UNTRAINED** — see the warning in the result.

---

## 1. Health

```
$ curl -s http://127.0.0.1:8000/api/health
{"status":"ok","service":"deeptrace","version":"0.1.0"}
```

## 2. Upload — 202 Accepted (task 1.5.2)

```
$ curl -s -X POST http://127.0.0.1:8000/api/scans -F "video=@data\testkit\original_000.mp4"
{"id":"1d2f4d153bb94161","filename":"original_000.mp4","status":"queued",
 "stage":"queued","error":"","created_at":"2026-12-04T03:02:30+00:00",
 "updated_at":"2026-12-04T03:02:30+00:00","progress":[]}
```

Accepted immediately; the analysis ran in a background thread
(`BackgroundTasks`) while the response was already delivered.

## 3. Polling — `queued → running → done` (task 1.5.3)

Polled `GET /api/scans/1d2f4d153bb94161` every 3 s. Terminal state
reached; progress messages recorded in order:

```
extracting frames (every 15)...
scored 10/27 frames
scored 20/27 frames
aggregating 27 frame scores (mean)...
```

**27 frames sampled, 27 scored, 0 without a face** — matching what the
P1.1–P1.4 pipeline reports directly, so the API layer forwards the
real pipeline's work rather than a parallel implementation.

## 4. Results — task 1.5.4

```
$ curl -s http://127.0.0.1:8000/api/scans/1d2f4d153bb94161/results
```

```json
{
  "verdict": "Inconclusive",
  "video_score": 0.50294,
  "frame_scores": [0.502939, 0.502939, ... 27 values ...],
  "suspicious_frames": [
    {"frame_index": 24, "score": 0.5029422640800476,
     "above_threshold": false, "in_top_decile": true,
     "reason": "top 10% of this video's frames"},
    {"frame_index": 26, "score": 0.5029420256614685, ...},
    {"frame_index": 3,  "score": 0.5029417872428894, ...}
  ],
  "method": "mean",
  "thresholds": {"low": 0.4, "high": 0.7, "provisional": true},
  "n_frames_scored": 27,
  "n_frames_no_face": 0,
  "warning": "MODEL IS NOT TRAINED — outputs are random and are NOT
              detections. Plumbing test only.",
  "per_method": {"mean": 0.50294, "median": 0.50294,
                 "topk": 0.502942, "top_decile": 0.502942},
  "video_path": "...\\data\\scans\\1d2f4d153bb94161\\video.mp4"
}
```

**Reading this honestly:** every frame scores ≈ 0.50294 — the model is
**untrained**, so this is a coin flip, exactly as the `warning` says.
The number proves the *plumbing* (video → frames → crops → scores →
aggregate → JSON), not detection ability. A real number arrives in B7
once P2.1's checkpoint exists.

Note the suspicious frames are flagged by the **top-decile rule only**
(`above_threshold: false`) — with all scores tied at ~0.503, the top
decile is arbitrary. That is correct behaviour, and it shows why
`reason` matters: the report can explain *why* a frame was listed.

## 5. Rejections (T2, T4)

```
$ curl -s -X POST ... -F "video=@fake.mp4"        # "NOT_A_VIDEO" text file
HTTP 400
{"detail":"'video.mp4' is not a readable video file (Invalid data found
 when processing input). If this is a renamed executable or an unrelated
 file, that is exactly what this check exists to catch."}

$ curl -s http://127.0.0.1:8000/api/scans/doesnotexist
HTTP 404
{"detail":"Unknown scan: doesnotexist"}
```

The rejected bytes were **kept**, not deleted:

```
data/scans/rejected/dabbc30a0ad9490d_video.mp4   (proof for T2)
```

## 6. What is on disk after the run

```
data/scans/1d2f4d153bb94161/
  video.mp4          ← as uploaded
  result.json        ← persisted beside the video (P1.7 reads this)
  work/frames/       ← 27 sampled frames, every 15th
```

---

## Verdict

| Requirement | Status |
|---|---|
| `POST /api/scans` accepts a real video, 202 | ✅ |
| background analysis, non-blocking | ✅ |
| `GET /api/scans/{id}` polls to a terminal state | ✅ |
| `GET /api/scans/{id}/results` serves the P1.4 shape | ✅ |
| `.exe`-style junk → 400 with a clear message | ✅ |
| unknown scan → 404 | ✅ |
| rejected bytes preserved as evidence | ✅ |
| `result.json` persisted for P1.7 | ✅ |
| contract pinned by `tests/test_api.py` | ✅ 44 tests |
| **Gate: full analysis via curl only, no frontend** | ✅ |

**Polling vs websockets (both members must be able to state this):**
the analysis takes seconds-to-minutes and the client only needs the
final answer plus a stage label. Polling costs one HTTP request every
1.5 s, survives proxies and dropped connections, needs no server-side
socket state, and its failure mode is a single retried request —
whereas a half-open websocket looks exactly like a scan that is still
running. Latency added: ≤ 1.5 s on a ~20 s analysis. Not worth the
extra failure modes in V1.
