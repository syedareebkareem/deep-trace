# Threshold Rationale — Three-Tier Verdict

> **Phase P1.4, Task 1.4.2**
> Status: **PROVISIONAL** — pending task 1.4.4 hand calibration.
> Owners: Areeb (A) + Hamna (H)

---

## 1. Why three tiers and not two?

The obvious design is a binary call: real or fake. We rejected it.

A binary system **must** be confident even when it has no basis for
confidence. A video where the model scores 0.51 and one where it scores
0.99 would both be labelled "FAKE" — but those are completely different
situations. The first is a coin flip; the second is strong evidence.

Deepfake detection is genuinely uncertain at the margins. Forcing a binary
answer there does not create information — it just hides the uncertainty
from the user.

So we expose the uncertainty instead:

| Score | Verdict | What it means |
|---|---|---|
| `score >= 0.70` | **Manipulated** | The model found consistent evidence of manipulation across frames. |
| `0.40 < score < 0.70` | **Inconclusive** | Evidence is mixed or weak. **A human should look at the flagged frames.** |
| `score <= 0.40` | **Likely Authentic** | The model did not find evidence above our threshold. |

**"Likely Authentic" does not mean "proven real."** It means exactly what
it says: *likely*, given what the model learned from its training data. A
model can be wrong, and a sophisticated manipulation may not resemble
anything it was trained on. No verdict from DeepTrace is a guarantee.

---

## 2. Why 0.70 and 0.40? (and why they are provisional)

These two numbers are **starting points chosen to be conservative** — they
are biased toward `Inconclusive` rather than toward a confident call.

Reasoning:

- **We have not measured our own model's score distribution yet.**
  Choosing a threshold without knowing where real and fake scores
  actually land would be guessing. Task 1.4.4 is precisely the work of
  finding out: run the test-kit videos, record the scores, and put the
  cutoffs where the two distributions separate.
- **The asymmetry is deliberate.** The gap between 0.40 and 0.70 is wide
  (0.30 of the available range). A wide inconclusive band is the honest
  expression of "we are not sure yet." As calibration data accumulates,
  this band should *narrow* — but only where the data supports narrowing
  it.
- **0.70 rather than 0.50 for "Manipulated."** A score of 0.50 is what an
  untrained or poorly-calibrated model produces by default. Calling that
  "manipulated" would label noise as evidence. We require the model to be
  clearly past the midpoint before we make a positive claim.

**Until task 1.4.4 is complete and this document is updated with measured
numbers, no accuracy claim may be derived from these thresholds.** The
`Thresholds` dataclass reports `is_provisional == True` while the defaults
are in use, and that flag is embedded in every analysis result.

---

## 3. Which score does the threshold apply to?

`analyze_video()` can aggregate frame scores four different ways:

| Method | Formula | Behaviour |
|---|---|---|
| `mean` | arithmetic average | **Default.** Sensitive to outliers — one bad frame moves it. |
| `median` | middle value | Robust. A single spurious frame cannot move it. |
| `topk` | mean of the *k* highest (default k=5) | Looks only at the most suspicious frames. |
| `top_decile` | mean of the top 10% | Like `topk`, but scales with video length. |

**Why the default is `mean`, not `median`:**

The median has a real weakness for this problem. If a manipulation is
visible in only *some* frames (occlusion, pose change, compression), the
median sits with the *majority* — which may be the clean frames. A
manipulation present in 40% of frames can be invisible to the median
entirely.

The mean lets the suspicious frames pull the score up, which is what we
want when the question is "is *any* part of this video fake?"

**Why we still report all four:** the *disagreement* between them is
information. If `mean = 0.65` but `median = 0.15`, that gap is the story
— a few frames are driving the result. `AnalysisResult.per_method`
carries all four so the report can show this, and so a reviewer can see
when a verdict rests on outliers.

---

## 4. Suspicious frames — two rules, both recorded

A frame is flagged if **either** rule fires:

1. **Above threshold:** `score >= 0.70` — absolutely suspicious.
2. **Top decile of *this* video:** the highest-scoring 10% of frames —
   *relatively* suspicious even if the absolute score is low.

Rule 2 matters because the two rules catch different things. Consider a
genuine video where every frame scores ~0.10 except one that scores 0.45.
Rule 1 never fires (0.45 < 0.70), but rule 2 flags that frame as the one
worth inspecting. In a video where *everything* is elevated, rule 1 does
the work.

Each flagged frame records **which rule fired and why**, so the PDF report
can explain itself rather than presenting an unexplained list.

---

## 5. Calibration procedure (task 1.4.4 — H + A)

This is the work that replaces the provisional numbers above.

1. Run `analyze_video()` on all 6 test-kit videos (3 real, 3 fake).
2. Record, for each: `per_method` scores, verdict, and the frame-score
   distribution (min, median, max).
3. Plot or tabulate where real scores end and fake scores begin.
4. Choose cutoffs at the separation point — **or record that no clean
   separation exists**, which is itself an important finding.
5. Update this document with the measured numbers and the reasoning.
6. Re-run and confirm every test-kit verdict matches ground truth **or**
   is marked `Inconclusive` (plan test T3).

If step 4 finds no separation, we say so. We do not move the thresholds
until the verdicts look right — that would be fitting the threshold to
the answer.

---

## 6. Where the numbers live

```python
# backend/pipeline/aggregate.py
DEFAULT_LOW  = 0.40   # <= this -> Likely Authentic
DEFAULT_HIGH = 0.70   # >= this -> Manipulated

@dataclass(frozen=True)
class Thresholds:
    low: float = DEFAULT_LOW
    high: float = DEFAULT_HIGH
    # frozen: a verdict's inputs cannot drift mid-run
```

Frozen on purpose. A threshold that can be edited while an analysis is in
flight is not a documented threshold.

---

## 7. Review log

| Date | Reviewer | Change |
|---|---|---|
| 2026-12-02 | AI (initial) | Provisional 0.40 / 0.70 set; rationale written |
| _pending_ | Areeb + Hamna | Task 1.4.4 calibration — both members must sign off (plan T5) |

**Plan test T5 requires both members to review and agree with this
rationale.** It is not complete until both names are in the table above.
