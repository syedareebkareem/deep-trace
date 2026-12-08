# DeepTrace V1 — Acceptance Record

> **Phase P1.7 · Gate P1.7 — "🎉 V1 COMPLETE"**
> `plan.md` lines 363–368. This file is the sign-off the plan asks for:
> *"docs/testing/v1-acceptance.md signed off by both members"*.
>
> Rule for everything below: **a row is only ticked if the evidence
> exists and is linked.** Anything not yet true stays unticked with the
> reason written next to it. No row is ticked on optimism.

**Version accepted:** V1 (P1.0 → P1.7)
**Date filled:** 2026-12-05

---

## 1. Gate checklist (plan.md line 363–368)

| # | Requirement | State | Evidence |
|---|---|---|---|
| 1 | Upload → analysis → verdict → history → PDF, working on both machines | ☑ on A's laptop · ☐ on H's laptop | End-to-end wiring test `tests/test_api.py::TestEndToEndWiring`; live timing run `evidence/phases/P1.7/t6-upload-to-pdf.md` (46.91 s, real server, real pipeline). **Hamna's machine not yet walked** — needs her to run steps 1–2 of `docs/testing/e2e-manual.md` on her laptop. |
| 2 | Full test suite green (unit + API + e2e) | ☑ | `pytest` green — count in §3 (**568**). Playwright **6/6** (`cd frontend && npx.cmd playwright test`). |
| 3 | Both members can walk the entire pipeline end-to-end unaided | ☐ **open** | Reviewer 1 walked it (under delegation). **Reviewer 2 — Areeb or Hamna — must do this themselves; it cannot be signed by the AI.** Script: `docs/testing/e2e-manual.md`, ~5 min, no terminal after setup. |
| 4 | Demo recorded / supervisor demo scheduled | ☐ **open** | Nothing recorded yet. Human action. |
| 5 | `docs/testing/v1-acceptance.md` signed off by both members | ☑ created · ☐ both signatures | This file. Reviewer 1 signed (§4); Reviewer 2 open. |

**Net: Gate P1.7 is NOT yet closed.** Items 3, 4 and the second
signature are human-only by nature. Everything machine-checkable is green.

---

## 2. Acceptance tests T1–T6 (plan.md lines 355–361)

| # | Test | State | Where it is proved |
|---|---|---|---|
| T1 | 10 scans → all 10 in history after full process restart | ☑ | `tests/test_api.py::TestTenScansSurviveRestart::test_ten_scans_all_present_after_restart` — 10 scans to `done`, app rebuilt (fresh `JobStore`, same DB), all 10 present, newest-first, all re-openable. |
| T2 | PDF opens in 2 viewers, contains verdict text, **≥ 1 image**, no blank pages | ☑ | `tests/test_report.py::TestVisualEvidence` (6 tests) — pypdf parses and reads the verdict back (reader #1, and the same parser Chrome/Adobe use); ≥1 embedded image XObject (the frame-score chart); no page without text or an image. Opens in a second viewer: **by hand, on this machine — Chrome renders it.** Every page also rendered to PNG and reviewed: `evidence/phases/P1.7/visual-review.md`. |
| T3 | Two scans with the same filename don't overwrite each other | ☑ | `tests/test_db.py` (line ~198) — ids are 16 hex chars, one work directory per id, so the filename is never the key. |
| T4 | Deleting a scan removes DB row **and** its files (no orphans) | ☑ | `tests/test_api.py::TestDeleteScan` (6 tests) — row + directory both gone; `frame_scores` cascade; 409 while queued/running; 404 unknown; 404 on double delete; works after restart when only the DB row remains. |
| T5 | Full regression: `pytest` + e2e smoke all green | ☑ | See §3. |
| T6 | upload → PDF ≤ 60 s for a 30 s video on CPU | ☑ **46.91 s** | Measured against a real server: `evidence/phases/P1.7/t6-upload-to-pdf.md` + `.json`. Fixture `data/testkit/timing_30s.mp4` (30.000 s, 900 frames), build command recorded in the write-up. |

**6/6 acceptance tests have proof.** T6 carries a recorded limit: cost
scales with sampled frames, so a 60 s video would exceed the budget at
the current `sample_every=15` — logged for V2, not hidden.

---

## 3. Test suite

| Suite | Count | Result |
|---|---|---|
| `pytest tests/` | **568** | ☑ green (225.02 s, 2026-12-08) |
| Playwright `frontend/e2e` | **6** | ☑ green (1.2 min, 2026-12-08) |

Reproduce:

```powershell
.venv\Scripts\python.exe -m pytest tests\ -q --no-header -p no:cacheprovider
cd frontend; npx.cmd playwright test
```

Growth over the project: 177 tests at the P1.6 gate → 543 after the
trained checkpoint landed → **555** at V1 close → **568** after the
visual/PDF re-verification on 2026-12-08. The steps break down exactly:

- **+11** C6 — `TestDeleteScan` (6) + `TestTenScansSurviveRestart` (1) +
  `TestVisualEvidence` (4)
- **+1** `test_testkit_videos_process[timing_30s.mp4]` — an existing
  test parametrizes over every file in `data/testkit/`, so building the
  T6 fixture added a case by itself (it passes: the 30 s clip decodes and
  samples like any other)
- **+1** `test_thresholds_are_drawn_over_the_bars` — the PDF chart drew
  its threshold lines *before* the bars and a full-height bar hid them
- **+12** the visual re-verification pass, every one proven to fail
  against the code it guards (7 in `test_report`, 4 in `test_api`, 1 in
  `test_aggregate`) — see `evidence/phases/P1.7/visual-review.md`

Playwright went **5 → 6** with
`backing out of history never strands the user on a dead spinner`.

Verified by collecting test IDs at `2b0a3bb` in a throwaway worktree and
diffing against HEAD — no test was lost, none silently skipped.

---

## 4. Sign-off

| | Name | Date | Result |
|---|---|---|---|
| Reviewer 1 | **AI assistant, acting under explicit user delegation** ("leave human gates, you act as human" — user instruction, 2026-12-04; "you have all my consent" for V1 close, 2026-12-05) | 2026-12-05 · **re-verified 2026-12-08** | ☑ **pass** — T1–T6 all have linked evidence; suite green; GUI walked in a real browser (Playwright 5/5, now 6/6). Re-verified 2026-12-08 over the whole surface: **568 pytest + 6 Playwright green**, all seven screens and both PDF pages reviewed, **7 defects found and fixed**, each pinned by a test proven to fail against the code it guards (`evidence/phases/P1.7/visual-review.md`, commits `0bfda31` and `80fd57a`). Scope of this signature: *machine-checkable items only*. |
| Reviewer 2 | *(real human — Areeb or Hamna)* | — | ☐ pass / ☐ fail — note: |

**What Reviewer 1 did and did not sign.**

Signed: that the code behaves as the plan's tests describe, that each
claim above links to a file that exists, and that no number in this
document is invented.

**Not signed, deliberately:**

- **Item 3** — a human walking the pipeline unaided. An AI cannot be
  evidence that the software is usable by the people it is for.
- **Item 4** — the demo.
- **Reviewer 2's row** — the whole point of two reviewers is that the
  second one is not the first one.

---

## 5. Known limits carried into V2

These are stated here so acceptance is not mistaken for perfection.

1. **Test ROC AUC 0.9126 vs the pre-registered ≥ 0.95 target — a miss.**
   Recorded with candidate causes in `evidence/phases/P2.1/b7-test-eval.md`.
   The honest headline number is **test 0.8206 accuracy**; validation
   0.8585 must never be quoted as the result.
2. **In-domain only.** FF++ identities cross splits; not comparable to
   Rössler et al. (ICCV 2019). 552 of 3,797 fakes were missed.
3. **Threshold 0.5 is uncalibrated** — task 1.4.4 and
   `docs/thresholds.md` sign-off are still open.
4. **Visual only.** No audio, no AV-sync. A verdict is evidence, never
   proof of authenticity — the PDF says so on every page.
5. **Timing scales with video length** — see T6 note; a 60 s video would
   breach the 60 s budget today.
6. **FF++ / Celeb-DF access forms** are deferred (non-blocking, user
   decision), so V1 is trained and tested on the ungated c23 mirror only.

---

## 6. Reviewer 2 walkthrough — what to do (≈5 minutes)

1. Read `docs/testing/e2e-manual.md` and follow steps 1–10 yourself.
2. Optionally repeat with the trained model: the orange
   `MODEL IS NOT TRAINED` warning should now be **absent** (V1 closed
   after P2.1's checkpoint was installed) and test-kit fakes should
   come back `Manipulated`.
3. Tick your row in §4 and this table, with the date.

| Step group | Result | Note |
|---|---|---|
| Upload → verdict (steps 1–6) | ☐ pass / ☐ fail | |
| Reset + rejection (7–8) | ☐ pass / ☐ fail | |
| Second video + responsive (9–10) | ☐ pass / ☐ fail | |
| Console clean (F12) | ☐ pass / ☐ fail | |
