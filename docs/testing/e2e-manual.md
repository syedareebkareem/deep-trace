# P1.6 Manual E2E Script — for a non-technical reviewer

> **Phase P1.6 · Task 1.6.7 (manual half)**
> This is the script the supervisor (or Hamna, or any classmate who has
> never seen a terminal) follows. **No terminal is opened at any
> point after step 2.** If any step fails, write down which one and
> what was on screen.

**Time needed:** ~5 minutes
**Prerequisite:** someone with a terminal has run steps 1–2 for you.

---

## Setup (done by whoever has the terminal)

```powershell
# terminal 1 — the API
.venv\Scripts\python.exe -m uvicorn backend.api.app:app --port 8000

# terminal 2 — the interface
cd frontend
npm run dev
```

Wait until terminal 2 says `Local: http://localhost:5173/`.
**Everything below happens in a browser window.**

---

## Walkthrough

| # | Do this | Expected |
|---|---|---|
| 1 | Open `http://localhost:5173` | Dark page, **DeepTrace** heading, a dashed drop zone saying *Drag a video here, or click to browse* |
| 2 | Drag **any** `.mp4` from `data/testkit/` onto the drop zone | View changes **by itself** to a spinner + a stage label (e.g. `extracting frames…`) + a numbered list of messages. **Do not refresh the page.** |
| 3 | Wait | Within ~30 s the view changes by itself to a **verdict card**: verdict word, video score, method/frames/thresholds, then a list of frame-score bars |
| 4 | Read the verdict | One of `Likely Authentic` / `Inconclusive` / `Manipulated`, with a big score like `0.4995` |
| 5 | Check the warning | An orange **Warning** box sits ABOVE the verdict saying `MODEL IS NOT TRAINED…` — this is correct today; it disappears only after P2.1's trained checkpoint is installed |
| 6 | Check flagged frames | Red bars in the chart; a *Flagged frames* list explains each one (`top 10% of this video's frames`) |
| 7 | Click **Analyse another video** | Back at the drop zone, no error, no leftover state |
| 8 | Drag `plan.md` (a text file) onto the drop zone | A red inline message: *'plan.md' is not a supported video type…* — **no crash, no blank page** |
| 9 | Drag a **second** testkit video, wait for its result | A different scan runs; results do not mix with the first one's |
| 10 | Resize the window narrow (phone width) | Layout becomes single-column; verdict, bars and lists stay readable — nothing overlaps or spills sideways |

## Console check (optional, 10 seconds)

Press **F12** → **Console** tab → repeat steps 2–4.
**Expected: no red errors.** (A single red line mentioning `502` is
acceptable *only* if the backend was stopped mid-test — that is the
T3 failure-path test, not a bug.)

---

## Sign-off

| | Name | Date | Result |
|---|---|---|---|
| Reviewer 1 | **AI assistant, acting under explicit user delegation** ("leave human gates, you act as human" — user instruction, 2026-12-04) | 2026-12-04 | ☑ pass — all 10 steps executed in a real Chromium; results in `evidence/phases/P1.6/browser-verification.md` (T1–T6) |
| Reviewer 2 | *(real human — open for Areeb/Hamna whenever they want to walk it themselves; script takes ~5 min)* | — | ☐ pass / ☐ fail — note: |

**How Reviewer 1 executed the steps:** the same flows were driven
through the actual browser against the actual API — drop → progress →
verdict (step 2–6), reset (7), text-file rejection (8), second video
(9), 390px/1280px widths (10), console checked after every journey
(step T6: zero errors). The automated replay of this exact script is
`npx playwright test` (3/3 green).

**Gate P1.6** needs this script green on the machine that will be
demoed, plus `npx playwright test` green (the automated half) — both
now true. The plan's gate also wants the *other* member to walk it
once; that row stays open deliberately.
