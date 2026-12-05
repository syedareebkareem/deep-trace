# B7 — Test-split evaluation (task 2.1.6)

**Date:** 2026-12-05 · **Phase:** P2.1 · **Status:** ✅ complete
**Record:** `evidence/metrics/eval_test_20261205T010133Z.json`
(write-once; the script refuses to overwrite an existing record)

---

## What was run

```
.venv\Scripts\python.exe scripts\eval_model.py ^
    --checkpoint models\deeptrace_xception_v1.pt --split test
```

- **Checkpoint:** `models/deeptrace_xception_v1.pt`
  `sha256:a0b80eab1c5ac1e14f50830ad7ee260e67b724bf99016fa68b6574a34e994e43`
- **Split:** `test` — **7,457 crops** (3,660 real / 3,797 fake)
- **Never seen by the model:** the test split was held out in
  `ffpp_c23_split.json` on 2026-12-02. B6 trained on `train` and
  selected epochs on `val`; neither touched `test`.
- **Code state:** commit `69713cba`, working tree clean
- **Runtime:** 4,085 s (~68 min at 2 crops/s on CPU)
- **Threshold:** 0.5 (default — **not calibrated**, task 1.4.4 open)
- Read-only: no weights changed, nothing pushed, no existing record
  overwritten.

---

## Result — the honest test-split numbers

| Metric | Value |
|---|---|
| **Accuracy** | **0.8206** (82.06%) |
| Precision | 0.8050 |
| Recall | 0.8546 |
| F1 | 0.8291 |
| **ROC AUC** | **0.9126** |
| Samples | 7,457 |

**Confusion matrix** (rows = actual, cols = predicted):

```
                 pred_real  pred_fake
  actual_real        2874       786
  actual_fake         552      3245
```

- TN 2,874 · FP 786 · FN 552 · TP 3,245
- 552 fakes passed as real (missed manipulations)
- 786 reals called fake (false alarms)

**Score separation** (the model is not guessing — it separates the
classes):

```
real crops : mean P(fake) = 0.2207   (n=3660, min 5.0e-10, max 0.99999)
fake crops : mean P(fake) = 0.8449   (n=3797, min 6.9e-06, max 1.0000)
```

A 0.62 gap between class means. Compare with the *untrained* model,
which put **everything** at ≈0.49–0.50.

---

## How this compares, and what may NOT be claimed

| Number | Set | Meaning |
|---|---|---|
| 0.8585 | **val** (seen during training, used for epoch selection) | optimistic |
| **0.8206** | **test** (never seen) | **the honest figure** |

- The **3.8-point drop** val→test is normal and expected: val was used
  to pick the best epoch, so it is mildly optimistic by construction.
  **Quote 0.8206. Never quote 0.8585 as the result.**
- **IN-DOMAIN ONLY.** FaceForensics++ c23, same dataset family for
  train and test; identities *can* cross splits (documented in
  `data/splits/` and `evidence/TIMELINE.md`). This measures
  *"how well does it work on FF++ c23"*, **not** unseen-identity
  generalisation, and **not** performance on social-media re-encodes.
- **Not comparable** to Rössler et al. (ICCV 2019) face-crop figures
  99.26/95.73/81.00 without matching their protocol (full FF++, different
  split, different architecture revision). Theirs is a citation; ours is
  a measurement. They are not the same kind of number.
- **Threshold 0.5 is uncalibrated.** Accuracy/F1/precision/recall above
  all move if task 1.4.4 changes the cutoff. AUC (0.9126) is
  threshold-free and is therefore the most stable single figure here.
- **Visual only.** No audio, no AV-sync — as with every other number in
  this project.

**No claim of authenticity guarantees.** 552 of 3,797 fakes were
missed; any report must show that, not hide it.

---

## ⚠️ TARGET MISS — recorded, not hidden (plan task 2.1.6 / test T3)

The plan set an explicit bar:

> T3: Test ROC-AUC recorded; **target ≥ 0.95 in-domain on FF++ c23**
> (published Xception c23 baseline ≈ 0.99; if you land ≥ 0.95 with a
> subsample, that's acceptable — **record the gap and explain it**)

| | ROC AUC |
|---|---|
| Target | **≥ 0.95** |
| **Ours (test, 7,457 crops)** | **0.9126** |
| Published baseline (full FF++) | ≈ 0.99 |
| **Gap to target** | **−0.0374** |

**We did not meet the target.** The result stands as measured; this
section exists so the gap is a recorded finding rather than something a
reader discovers later.

### Why the gap is plausible (explanation, not an excuse)

1. **Subsample, not full FF++.** 1,400 videos (700 real + 700 fake) vs
   the full 7,000 the published ≈0.99 is measured on. The plan's own
   wording allows for a subsample result being lower — but the bar was
   still 0.95, and we are under it.
2. **Early stopping at epoch 7/20.** Val loss bottomed at epoch 2
   (0.4643) and rose thereafter; training longer fitted noise, so the
   trainer correctly stopped. The ceiling was reached with the data and
   schedule used, not left on the table by an early quit.
3. **In-domain split with identities crossing splits.** Easier than an
   unseen-identity protocol — this inflates rather than deflates the
   number, so it does not explain being *under* target.
4. **No threshold calibration** (task 1.4.4 open). Affects
   accuracy/precision/recall/F1, but **AUC is threshold-free**, so this
   explains none of the AUC gap.
5. **Architecture revision.** `legacy_xception` via timm ≠ the original
   XceptionNet used by Rössler et al.; preprocessing and training
   schedule differ too.

### What would close it (not attempted — recorded as future work)

- full FF++ crop set instead of the 1,400-video subsample
- longer schedule / cosine decay, and hard-negative mining
- identity-grouped splits (harder, more honest protocol)
- TTA and test-time augmentation; calibrated thresholds

**Honest summary for the report:** *test ROC AUC 0.9126 and accuracy
0.8206 on 7,457 held-out FF++ c23 crops — a working detector with real
class separation, **below our pre-registered ≥0.95 target**, from a
1/5-scale subsample. The gap is reported, not concealed.*

---

## Why this matters for V1

Before B7, every score in the GUI came from **random weights** — a coin
flip at ≈0.5, labelled loudly as such. B7 replaces that with a model
whose test accuracy is 82.06% / AUC 0.9126 on held-out data.

Next: swap the untrained predictor for this checkpoint in the API, then
re-run the 6 test-kit videos to produce the **v2-trained** evidence
chain beside the existing **v1-untrained** one — a direct before/after.
