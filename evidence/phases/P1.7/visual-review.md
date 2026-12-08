# V1 visual & PDF re-verification (P1.7)

**Date:** 2026-12-08
**Verdict:** V1 visually verified. 7 defects found and fixed, 12 new tests,
every new test proven to FAIL against the pre-fix code before it was kept.

---

## How this was reviewed

Three passes, because none of them alone is enough:

| Pass | What it catches | Tool |
|---|---|---|
| Automated | contract drift, regressions | `pytest` (568), `playwright` (6) |
| Pixel-level | things that are *present but wrong* — a line hidden behind a bar | assertions on rendered PNGs |
| Eyeball | things no assertion was written for | rendered pages + screenshots |

The eyeball pass is the one that found most of this. Every defect below was
first *seen*, then pinned with a test that fails on the old code.

### Reproducing the review

```powershell
# 1. the seven screens + the PDF, straight out of the running UI
cd frontend && node scripts/capture-ui-shots.mjs

# 2. every PDF page as a PNG, so it can be looked at
.venv\Scripts\python.exe scripts\render_pdf_pages.py `
    evidence\phases\P1.7\ui-shots\07-ui-download.pdf `
    evidence\phases\P1.7\pdf-review --dpi 150
```

Both write into `evidence/`, so a re-run replaces its own output and
nothing else. `pymupdf` is an inspection tool only — it is deliberately
**not** in `requirements.txt`, because the app never imports it.

---

## Defects found and fixed

### 1. `requirements.txt` could not install the app it belongs to

`fastapi`, `uvicorn`, `python-multipart` (P1.5) and `reportlab`, `pypdf`
(P1.7) were still carrying their `# (uncomment in P1.x)` markers long
after those phases shipped. A fresh clone following the file's own
install line would get an app that cannot start and cannot make a PDF.

**Fix:** uncommented with the versions actually installed.
**Proof:** `pip install -r requirements.txt` → exit 0.

### 2. The reason text contradicted the score beside it

`aggregate.py` formatted the reason to **3** decimals while the UI's frame
list and the PDF's `P(fake)` column both use **4**. A row therefore read:

```
Frame #14 0.9999
score 1.000 >= high threshold 0.70
```

on screen and on paper — a forensic document appearing to disagree with
itself.

**Fix:** `.3f` → `.4f`.
**Proof:** `tests/test_aggregate.py::test_reason_quotes_the_score_to_the_same_precision`
parses the number back out of the *string*, so a 3-decimal `"1.000"` fails
it even though the float field is correct.

### 3. The chart fused every frame into one solid block

`gap = 1` looked like it separated the bars, but PIL's `rectangle()` is
inclusive of both endpoints — so `x0 .. x0 + bar_w - 1` covered the whole
bar and **no pixel was ever left empty**. A video scoring ~1.0 rendered as
one red rectangle:

* you could not see that there were 27 frames, and
* the 0.5 and 1.0 gridlines, drawn underneath, vanished behind the red.

Measured, from the chart PNG itself, at a row inside the bars:

| | red runs | bar width |
|---|---|---|
| **before** (commit `0bfda31`) | **1** | 918 px |
| **after** | **27** | 27 px |

**Fix:** `gap = min(max(1, bar_w // 4), max(0, bar_w - 1))` — sized to the
bar, not a constant.
**Proof:** `tests/test_report.py::test_every_scored_frame_gets_its_own_bar`
— **fails on `0bfda31` with `only 0/26 bar boundaries are separated`**.

Side effect: the gridlines now show through the gaps, so the scale is
readable again without drawing anything on top of the data.

**Before/after:** `evidence/phases/P1.7/pdf-review/before-after-chart.png`
(rendered from the committed code and the working tree with identical
inputs, so the only difference is the code).

### 4. The PDF and the screen used different words for the verdict

`ResultPage.jsx` renders the API value `"Manipulated"` as
**"Likely Manipulated"** — deliberately, because an uncalibrated 0.70
threshold does not prove manipulation. `report.py` printed the raw value,
so the paper said `VERDICT: Manipulated` while the screen beside it said
`Likely Manipulated`.

`report.py`'s own comment already promised "the paper and the screen say
the same thing"; they did not.

**Fix:** `report.py` gained `VERDICT_LABELS`, used for the verdict line.
**Proof:** `tests/test_report.py::TestVerdictLabelMatchesTheUi` parses
`ResultPage.jsx` **and** `smoke.spec.js` and pins all three copies of the
wording together. Drift between them has already bitten once — that is
exactly why the Playwright assertion was written against API values and
only passed while the model returned `Inconclusive` for everything.

### 5. Page 2 of a printed report did not know which scan it belonged to

Footer existed nowhere. Once stapled into a stack, page 2 of 3 was
orphaned.

**Fix:** rule + `DeepTrace V1 · scan <id>` + `page N` on **every** page.
**Proof:** both pages carry `scan` and their page number.

### 6. `/results` came back shorter after a server restart (contract drift)

Two builders produce the results payload: `AnalysisResult.to_dict()` while
the job is in memory, and `_result_from_row()` from SQLite after a
restart. The doc-contract test compares `docs/api.md` against the **first**
only — so the second was free to differ, and it did: it was missing
`per_method` and `video_path`.

Nothing in the app broke, because nothing used those keys. That is
precisely the kind of drift that surfaces later, on someone else's client.

**Fix:** `video_path` read from the `scans` column (it was stored all
along); `per_method` recomputed from the stored frame scores — it is a
pure function of them, and `get_frame_scores` returns them
`ORDER BY frame_index`, the order the original aggregation saw.
**Proof:** `tests/test_api.py::TestDbFallbackMatchesTheContract` (4 tests)
— **all 4 fail on `0bfda31`**, naming the missing keys.

### 7. The report computed `per_method` and then never showed it

Every analysis produces mean / median / topk / top_decile, and the API
returns them, but the PDF printed only the one number the verdict came
from. For a forensic document the interesting question is *"how much does
the answer depend on the rule you picked?"* — and the paper did not let a
reviewer ask it.

**Fix:** a new **Agreement between aggregation methods** table plus the
span between the four rules, with the rule that produced the verdict
marked `used for this verdict`.

Honest framing, deliberately: a wide span is given as a reason to read the
verdict *more cautiously*, never as evidence for it. When the payload has
no `per_method` (older stored results) the section is **omitted**, not
filled with invented rows.

**Proof:** `tests/test_report.py::TestMethodAgreement` (3 tests) — the
section appears with all four rules, states the span, and is absent when
the data is.

---

## What the review did *not* find

Recorded so a later reader knows what was looked at and passed:

* **All seven screens render clean** — upload, progress, result (top and
  full), history, re-opened result, and the post-history recovery. Zero
  console errors on every one.
* **The dead-spinner fix holds**: result → History → "← New analysis"
  lands on a usable upload page with no spinner, then runs a second
  analysis end to end.
* **The threshold-line fix holds**: `high 0.70` / `low 0.40` are readable
  on their white plates over a full-height red bar.
* **No banned phrasing** in the report (`guarantees`, `100% accurate`,
  `definitively proves`).
* **Both PDF pages carry text and/or an image** — no blank pages.

---

## Results on this tree

| Suite | Result |
|---|---|
| `pytest tests\` | **568 passed** (was 556), exit 0, 225 s |
| `playwright test` | **6 passed**, exit 0 |
| `pip install -r requirements.txt` | exit 0 |
| capture script | 7 screens + UI-downloaded PDF, 0 console errors |

Every new test was additionally run against the pre-fix code and observed
to fail, so none of them is a test that cannot fail.

## Artifacts

| Path | State it records |
|---|---|
| `evidence/phases/P1.7/ui-shots/01…08` | the seven screens, in order |
| `evidence/phases/P1.7/ui-shots/07-ui-download.pdf` | PDF **as downloaded from the UI button**, not from disk |
| `evidence/phases/P1.7/pdf-review/before-after-chart.png` | defect 3, before vs after |
| `evidence/phases/P1.7/pdf-review/zoom-chart.png` | defect 3, zoomed |
| `evidence/phases/P1.7/pdf-review-v2/` | intermediate re-render, byte-identical to `pdf-review/` — kept, not deleted |
| `evidence/phases/P1.7/pdf-review-final/` | every page of the final report |
| `evidence/phases/P1.7/ui-download-sample.pdf` | the earlier report that revealed the hidden thresholds |

Nothing was deleted; superseded renders are kept next to their
replacements so the sequence stays legible.
