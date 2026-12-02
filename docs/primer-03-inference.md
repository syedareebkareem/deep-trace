# Primer 03 — From Face Crop to Number: How a Neural Network Says "Fake"

> **Phase P1.3 · Task 1.3.0**
> Prerequisite: Primer 02 (faces). Read that first if "crop" is still fuzzy.

---

## 1. What we are doing in this phase

P1.1 gave us **frames** (images sampled from a video).
P1.2 gave us **face crops** (the part of the frame that matters).

P1.3 turns **one face crop into one number**:

```
299×299 face image  ──▶  [ model ]  ──▶  0.87
                                      = P(fake)
```

That number is the model's estimate that this face has been manipulated.
Everything after this — averaging over frames, writing the PDF report —
is built on top of it.

---

## 2. Why 299×299?

Xception (Chollet, 2017) — the architecture the FaceForensics++ paper used —
has a fixed input size of **299×299 pixels**. Three reasons this matters:

1. **The network's shape is fixed at construction.** The final layer expects
   a specific number of inputs. Feed it a different size and it crashes, or
   (worse) silently produces nonsense.
2. **Our face cropper already outputs 299×299.** In P1.2 we chose that size
   deliberately, so crops arrive at the model already correct.
3. **Non-square images must be resized.** `preprocess_crop()` handles this,
   stretching to a square if needed.

> **Remember:** resizing a 75×100 face to 299×299 *distorts* it slightly.
> We accept that trade — a slightly squashed face still contains the
> artefacts we care about, and consistency matters more than perfect aspect.

---

## 3. The preprocessing contract (the most important section)

A neural network does not see "an image". It sees **numbers in a specific
range, arranged in a specific order**. Get any part wrong and the model
outputs confident garbage.

Our contract, defined once in `preprocess_crop()`:

| Step | What | Why |
|---|---|---|
| 1 | Validate it is HxWx3 | Catch bugs early with a clear error |
| 2 | Resize to 299×299 | Xception's fixed input |
| 3 | **BGR → RGB** | OpenCV reads BGR; the model expects RGB |
| 4 | **HWC → CHW** | PyTorch wants channels-first: (3, 299, 299) |
| 5 | Scale to [0, 1] | Divide by 255 |
| 6 | Normalise with mean/std | `(x - 0.5) / 0.5` → range [-1, 1] |

Steps 3–6 are where beginners' inference code usually breaks. Two classic
failures:

- **Skipping the BGR→RGB swap.** The model was trained on RGB. Feeding it
  BGR swaps the red and blue channels — the model sees a slightly
  wrong-coloured face and its confidence drops or, worse, it locks onto
  the wrong features.
- **Forgetting to normalise.** The model expects inputs centred around 0.
  Feed it raw [0, 255] values and the activations explode.

### Why mean=(0.5, 0.5, 0.5) and std=(0.5, 0.5, 0.5)?

These are **not** our invention. They come from the published configuration
of the pretrained weights we start from (timm's `legacy_xception`,
ImageNet `tf_in1k`). The rule:

> **Whatever transform you train with, you must infer with.**
> This is called *train/serve parity*. Changing one without the other is
> the single most common way to turn an accurate model into an inaccurate
> one — and it fails *silently*.

`preprocess_crop()` is the **only** place this transform is defined. The
training script imports the same constants. One source of truth.

---

## 4. What the model actually outputs

Feed a preprocessed crop into Xception and you get **two logits** — raw,
unbounded scores, one per class:

```
logits = [ -1.2 ,  2.4 ]
           ▲       ▲
         real     fake
```

Logits are not probabilities (they don't sum to 1, they can be negative).
We convert them with **softmax**:

```
softmax([−1.2, 2.4]) = [0.026, 0.974]
```

Now they sum to 1 and can be read as probabilities.

**The convention, pinned by unit test:**

```
index 0 = "real"     index 1 = "fake"
predict_crop() returns probs[1]  →  P(fake)
```

So `0.974` means "the model estimates a 97.4% chance this face is fake."
Every number DeepTrace displays comes from `probs[1]`.

---

## 5. Batch inference — why it matters

A 30-second video at 1 fps gives ~30 face crops. We could loop and call
the model 30 times, but that is slow: each call has fixed overhead.

Instead we **stack** the crops into one tensor of shape `(30, 3, 299, 299)`
and call the model once. This is `predict_batch()`.

On CPU the speed-up is real but modest; on GPU (Kaggle, P2.1) batching is
where most of the speed comes from — the GPU processes all 30 images in
roughly the time it takes to do one.

---

## 6. The honesty gate — refusing to guess

Here is a failure mode we designed against on purpose.

If you build the architecture but **never train it**, the weights are
random. Feeding an image through it still produces a number like `0.61`.
It looks exactly like a real prediction. **It is not.** It is noise.

Reporting that as a detection would be inventing a result — which this
project does not do.

So `infer.py` records **provenance** *inside* the checkpoint at save time:

```python
Provenance(
    dataset="ff_c23",          # what it was trained on
    trained_at="2026-12-02",   # when
    epochs=..., val_accuracy=...,
)
```

On load, if that metadata is missing or incomplete, `FramePredictor`
**raises `UntrainedModelError` instead of returning scores.**

There is an escape hatch — `allow_untrained=True` — for testing the
plumbing before real weights exist. But even then, `predictor.warning`
returns a non-empty string, and anything that displays a score is
required to show that warning.

```
MODEL IS NOT TRAINED — outputs are random and are NOT detections.
```

**Rule for the whole project:** a number without provenance is not a
measurement.

---

## 7. What the code looks like

```python
from backend.pipeline.infer import FramePredictor

# real weights (after P2.1 training on Kaggle)
predictor = FramePredictor.from_checkpoint("models/xception_ffpp.pt")

p_fake = predictor.predict_crop(face_crop)        # one face  -> 0.87
scores = predictor.predict_batch(face_crops)      # many faces -> [0.9, 0.1, ...]
```

And the refusal path:

```python
>>> FramePredictor.from_checkpoint("random_weights.pt")
UntrainedModelError: Checkpoint random_weights.pt has no DeepTrace training
provenance (deeptrace_meta missing or incomplete), so we cannot say what it
was trained on. Refusing to produce scores from it.
```

---

## 8. Key terms

| Term | Meaning |
|---|---|
| **logit** | Raw, unbounded model output, one per class |
| **softmax** | Converts logits to probabilities that sum to 1 |
| **P(fake)** | `probs[1]` — our standing convention |
| **preprocessing contract** | The exact transform applied at inference; must match training |
| **train/serve parity** | Training and inference use identical preprocessing |
| **provenance** | Metadata recording what a checkpoint was trained on |
| **batch inference** | Stacking inputs to run the model once on many images |
| **honesty gate** | Refusing to score with a checkpoint of unknown origin |

---

## 9. Check yourself

1. Why must inference apply *exactly* the same normalisation as training?
2. OpenCV gives you an image in BGR order. What happens if you skip the
   conversion to RGB?
3. The model outputs `logits = [3.0, 1.0]`. Which class wins, and what is
   `P(fake)` after softmax? *(≈ 0.12)*
4. Why does `predict_batch([c1, c2, c3])` produce the same values as
   calling `predict_crop` three times?
5. Someone hands you a `.pt` file with no provenance. What does
   `FramePredictor.from_checkpoint` do, and **why** is that the right
   behaviour?

---

## 10. Honest limits

- The model's score is an **estimate conditioned on its training data**,
  not a truth detector. A model trained on FaceSwap artefacts may score a
  FaceForensics++ video poorly.
- We do **not** report accuracy numbers for our own model until we have
  measured them on a held-out test set (P2.2/P2.3). Any number shown in
  the app comes with its provenance, or it is not shown at all.
- Nothing in DeepTrace guarantees a video is authentic. See
  `docs/model-card.md` (once written) for the full disclaimer.

---

*Next: Task 1.3.4 tests (done — `tests/test_infer.py`, 40 tests), then
P1.4 — aggregating per-frame scores into one video verdict.*
