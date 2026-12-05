# P1.7 · T6 — upload → PDF timing (measured)

> Plan test: *"End-to-end timing: upload → PDF download ≤ 60 s for a 30 s
> video on CPU"* — `plan.md` line 361.

## Result: **PASS — 46.91 s** (budget 60 s, 13.09 s of headroom)

Machine: this laptop, CPU only, no GPU used. Python 3.14.10.
Measured 2026-12-05 by `scripts/time_upload_to_pdf.py` against a real
`uvicorn` server running the real pipeline (no stubs).

| Stage | Seconds |
|---|---|
| `POST /api/scans` accepted | 0.16 |
| analysis (`queued → done`) | 46.40 |
| `GET …/report` → PDF bytes | 0.35 |
| **total** | **46.91** |

Budget: 60 s. Passed: `true`.

Raw record: [`t6-upload-to-pdf.json`](t6-upload-to-pdf.json)
Server log: `t6-server.log` (same folder)

## What the 46.4 s was spent on

Progress messages as the server reported them:

```
[ 1.00s] starting
[ 8.20s] extracting frames (every 15)...
[19.27s] scored 10/60 frames
[23.28s] scored 20/60 frames
[27.29s] scored 30/60 frames
[32.31s] scored 40/60 frames
[38.37s] scored 50/60 frames
[46.40s] complete
```

Two observations, stated because they bound what this number means:

1. **Frame extraction ≈ 11 s** (1 s → 8.2 s → the scoring loop starts),
   **inference ≈ 27 s** for 60 frames ≈ 0.45 s/frame on CPU.
2. The sample is **60 frames** because `sample_every=15` on a 900-frame
   clip. Cost scales linearly with sampled frames, so a 60 s video would
   land near 90 s and **break the 60 s budget**. This is a real limit of
   the current V1 setting, not a measurement error — recorded here so V2
   can address it rather than discover it during the supervisor demo.

## The fixture

`data/testkit/timing_30s.mp4` — built for this test because the test kit
tops out at 23.1 s (`original_002.mp4`), short of the 30 s the plan asks
for:

```powershell
ffmpeg -y -stream_loop 1 -i data\testkit\original_002.mp4 -t 30 `
  -c:v libx264 -crf 20 -preset veryfast -an data\testkit\timing_30s.mp4
```

Verified `duration=30.000000`, `r_frame_rate=30/1`, `nb_frames=900`.
It is derived from a test-kit video, so it is gitignored like the rest of
`data/*`; the command above is the proof of how it was made.

## Honesty notes

- **Measured, not asserted.** The script writes JSON and prints a
  verdict; no test in `tests/` asserts on wall-clock time, because a
  timing test that fails on a busy laptop gets deleted rather than
  diagnosed. The judgement is recorded here, by hand, with the machine
  stated.
- This is **one run**, not a distribution. It is comfortably inside the
  budget (13 s), but a single sample on an idle machine is an upper-bound
  claim at best — treat 46.91 s as "V1 fits in the budget", not as a
  typical latency.
- The video is a loop of a real FF++ clip. Timing does not depend on
  content, but detection quality on it was not measured and is not
  claimed.
