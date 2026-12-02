# Gate P1.0 — Plan & Environment

**Phase:** P1.0 · **Commits:** `2e12494` (plan) + `07c4bd2` (environment)
**Date:** 2026-12-02 18:31 / 18:56

## What the plan required

> A committed master plan covering V1/V2/V3, a working Python environment,
> and a documented test fixture.

## Status: ✅ PASS

| Requirement | Evidence |
|---|---|
| Master plan committed | `plan.md` — 19 phases, 12-week schedule, gates |
| Working environment | `.venv` — Python 3.14.10, opencv 5.1.0, numpy 2.5.5, pytest 9.2.0 |
| Dependencies recorded | `requirements.txt` |
| Test fixture documented | `data/testkit/manifest.json` (**committed**) |
| Ignore rules | `.gitignore` — datasets/weights never committed |
| Repo live | <https://github.com/syedareebkareem/deep-trace> `main` |

## Test fixture (6 videos, 3 real / 3 fake)

| Video | Kind | Frames | Duration |
|---|---|---|---|
| `original_000.mp4` | real | 396 | — |
| `original_001.mp4` | real | 460 | — |
| `original_002.mp4` | real | 693 | — |
| `Deepfakes_000_003.mp4` | fake | 396 | matches `original_000` |
| `Deepfakes_001_870.mp4` | fake | 460 | matches `original_001` |
| `Deepfakes_002_006.mp4` | fake | 693 | matches `original_002` |

Real/fake pairs were verified to match in resolution, frame count and
duration — they are genuine FF++ pairs, which is what makes them a fair test.

## Decisions recorded at this phase

1. **Repo renamed to `deep-trace`** (user delegated the choice).
2. **FF++ c23 via ungated HF mirror** `bitmind/FaceForensicsC23` — the
   official access form was **deferred by user decision** and is explicitly
   *not blocking*.
3. **No invented numbers**: published results are cited with source;
   our own measurements are labelled as ours; nothing is claimed that has
   not been measured.

## Known outstanding (carried forward)

- [ ] FF++ / Celeb-DF official forms — deferred, non-blocking
- [ ] Lit notes 1.0.4 / 1.0.5 — reading tasks for Areeb & Hamna
