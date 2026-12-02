# Gate P1.1 — Frame Extraction

**Phase:** P1.1 · **Commit:** `07c4bd2` · **Date:** 2026-12-02 18:56
**Tests:** 20 passing (`tests/test_extract.py`) — see `tests.txt`

## What the plan required

> A script takes a video path and writes every Nth frame to disk, with
> graceful errors for bad input.

## Status: ✅ PASS

| Requirement | Evidence |
|---|---|
| Sampling every Nth frame works | `extract_frames.py`, `sample_every` param |
| Frame counts verified on real videos | 396→14, 460→16, 693→24 at `--every 30` |
| Graceful errors (not raw tracebacks) | `ValueError` / `FileNotFoundError` with clear messages |
| Unit tests green | 20/20 in `tests.txt` |
| Test-kit documented | `data/testkit/manifest.json` (committed) |

## Artefacts

- `extract_frames.py` — the sampler + CLI
- `tests/test_extract.py` — 20 tests
- `docs/primer-01.md` — the teaching primer for this phase
- Chain stage: `evidence/chains/<video>/<version>/01-sampled-frames/`

## Teaching note (plan requires both members to explain this)

**Why sample every Nth frame instead of using all of them?**
A 30-second video at 30 fps is 900 frames. Adjacent frames are nearly
identical, so using all of them adds cost without adding information —
and later risks splitting near-duplicates across train/test. Sampling
every 15th frame gives ~2 frames per second, enough to catch a
manipulation that appears in part of the video.
