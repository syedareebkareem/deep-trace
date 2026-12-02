# Primer 01 — From Pixels to Predictions

> **Phase P1.0, Task 1.0.6 (Owner: AI)**
> **Audience:** you have never written an ML model. You can run a terminal command.
> **Goal:** by the end you can explain, in your own words, what our project actually
> does mechanically — and you understand why a video is just a stack of images.

---

## 1. The one-sentence version of our project

> **DeepTrace looks at the *pixels* of a video and estimates how likely they are to
> have been manipulated by a face-swap model.**

That's it. No audio. No voice. No "is the lip-sync wrong?" We are deliberately doing
**visual-only** analysis (see `plan.md` §1). Every idea in this primer exists to make
that one sentence concrete.

---

## 2. The vocabulary ladder

These five words are nested inside each other. Learn them in this order and never
mix them up again — interviews, reports, and your own code all depend on the
distinction.

```
Artificial Intelligence  (AI)      ← machines that behave "intelligently"
 └── Machine Learning   (ML)      ← they LEARN from examples instead of being hand-coded
      └── Deep Learning (DL)      ← ML using neural networks with many layers
           └── Computer Vision (CV) ← DL applied to images/video
                └── DeepTrace          ← our project, a CV system
```

### 2.1 Artificial Intelligence (AI)
The umbrella. Any system that appears to reason, perceive, or decide. A chess engine
is AI. It is *not* machine learning — its rules were hand-written by humans.

### 2.2 Machine Learning (ML)
The key shift: **instead of writing rules, we show the program thousands of examples
and let it discover the rules.**

| Hand-coded (old way) | Machine learning (our way) |
|---|---|
| `if pixels_near_mouth_move_weirdly: fake` | Show it 7,000 real + 7,000 fake videos → it *infers* what distinguishes them |
| We must know the answer in advance | The system finds patterns we could never articulate |
| Breaks on anything we didn't anticipate | Breaks on anything *dissimilar to its training data* ← this is why generalization matters |

**This is the single most important idea in the project.** We cannot write a rule that
detects a face swap, because *we don't know what a face swap looks like at the pixel
level.* Only the model, trained on enough examples, can learn that.

### 2.3 Deep Learning (DL)
"Deep" = the neural network has **many layers**, each transforming its input into
something more abstract.

```
Layer 1   sees: edges, colour gradients, pixel noise
Layer 2   sees: textures, corners, small shapes
Layer 3   sees: eyes, nostrils, teeth, hair boundaries
Layer 4   sees: faces, lighting consistency, skin-blend seams
Layer 5   sees: "does this look like a real human face?"
```

Nobody designs these layers by hand — training discovers them. This is why deep
learning dominates vision: **the features are learned, not engineered.**

### 2.4 Computer Vision (CV)
DL applied to visual data. Our sub-field. Everything in DeepTrace is CV.

---

## 3. Images are arrays of numbers

This is the fact that makes everything else click, so let's prove it rather than
assert it.

### 3.1 A grayscale image = a 2-D grid of numbers

```
  0   = pure black      255 = pure white      values between = shades of grey

   ┌────┬────┬────┬────┐
   │  0 │ 12 │255│200 │      4 pixels wide, 3 tall
   ├────┼────┼────┼────┤      → an array of shape (3, 4)
   │ 50 │ 60 │ 70 │ 80 │      → 12 numbers total
   ├────┼────┼────┼────┤
   │255│250 │  5 │  0 │
   └────┴────┴────┴────┘
```

### 3.2 A colour image = three of those stacked

Real images are **RGB**: three channels, Red/Green/Blue.

```
shape = (height, width, channels)      e.g. (480, 640, 3)
                              └─ 3 for colour, 1 for grayscale
```

So a 640×480 colour frame is `480 × 640 × 3 = 921,600` numbers.
**That is all an image is: a big block of numbers.** Neural networks can only eat
numbers, which is why this matters.

### 3.3 A video = a sequence of these arrays

| Concept | What it is | FF++ test-kit example |
|---|---|---|
| **Frame** | One image — one array of numbers | `frame_000015.jpg` |
| **FPS** | Frames shown per second (temporal density) | 30 fps |
| **Duration** | How long it plays | 15.84 s |
| **Frame count** | `fps × duration` (approximately) | 396 frames |

A video file is just **frames + compression + timing**. Strip the audio, decode the
compression, and you are left with a stack of images. *This is precisely why
visual-only analysis is a coherent project* — the visual signal is complete in the
frames.

### 3.4 Verify it yourself (2 minutes)

```powershell
# What does the video's metadata say?
.venv\Scripts\python.exe extract_frames.py data\testkit\original_000.mp4 --info

# Now actually turn it into numbers
.venv\Scripts\python.exe -c "import cv2; c=cv2.VideoCapture('data/testkit/original_000.mp4'); ok,f=c.read(); print('shape:', f.shape, 'dtype:', f.dtype); print('top-left 3x3 red channel:\n', f[:3,:3,0])"
```

You should see something like `shape: (480, 640, 3) dtype: uint8` — the array we
just drew on paper. **You have now looked at a video as a mathematician sees it.**

---

## 4. Two words you will use every single day

### 4.1 Inference
Running a trained model on new data to get a prediction. Not training — *asking.*

```
video → frames → face crops → model → 0.83
```

### 4.2 Probability / score
The model outputs a number in `[0, 1]`. By our convention in DeepTrace:

| Score | We label it | Honest meaning |
|---|---|---|
| ≥ 0.50 | `LIKELY MANIPULATED` | the model saw patterns it associates with fakes |
| < 0.50 | `LIKELY REAL` | the model saw patterns it associates with genuine video |

> ⚠️ **Read the honest column, not the label.** A score of 0.83 does **not** mean
> "83% chance this is fake" in a courtroom sense. It means *the model, which was
> trained on FF++, finds these pixels consistent with its learned notion of
> manipulation.* If the video came from a source unlike its training data, that
> number can be confidently wrong.
>
> **We never claim DeepTrace guarantees authenticity.** Every report we produce says
> so. This is a requirement, not a disclaimer — see `plan.md` §1.

### 4.3 Frame-level vs video-level — the Gate P1.0 question

Your gate requires you to state this in one sentence. Here is the mental model:

```
FRAME-LEVEL    →  "this one image looks off"          →  a score per frame
VIDEO-LEVEL    →  "overall, this video looks off"     →  one verdict per video
```

**They are different questions and they can disagree.** A 300-frame video might have
5 suspicious frames out of 300. Is the video fake?

- Naive mean: `295×0.1 + 5×0.95 = 0.132` → "real" — the 5 strong signals drown.
- That is exactly why **Phase P1.4 exists**: aggregation beyond a plain mean, because
  mean alone is fragile to outliers.

**Your one-sentence answers (memorise these):**
- *What the project does:* "DeepTrace analyses the pixels of a video with a deep
  learning model to estimate how likely it is to have been face-swapped, and
  produces a forensic PDF report of that evidence."
- *Frame vs video level:* "Frame-level asks whether an individual image looks
  manipulated; video-level aggregates those answers into one verdict for the whole
  clip — and the aggregation method matters because a few strong frames can be
  hidden by a plain average."

---

## 5. Where our numbers come from (citation discipline)

Rule for this project: **no invented numbers, ever.** Every figure is either
(a) *published* by someone else and cited, or (b) *measured by us* and labelled as
our measurement.

The claim you will hear most often in this project:

> Rössler et al. (ICCV 2019) reported Xception trained on FaceForensics++ at
> **99.26%** on raw videos, **95.73%** on c23 (light compression), and
> **81.00%** on c40 (heavy compression) — using **face crops**.
> Using **full frames** instead, the same setup gave **82.01% / 74.78% / 70.52%**.
> — *[FaceForensics++ paper](https://arxiv.org/abs/1901.06723)*

Two lessons hide in there, and both drive our architecture:

1. **Face cropping is worth ~17 points.** That is why Phase P1.2 (face detection)
   is not optional decoration — it is the highest-leverage preprocessing decision
   we make.
2. **Compression costs a lot.** 99.26 → 81.00 is a real-world warning: a model that
   looks perfect in a paper can degrade badly on messier data. Keep this in mind
   whenever a result seems too good.

*(Published results ≠ our results. We will re-measure everything ourselves in
P2.1/P3.3 and report our own numbers as ours.)*

---

## 6. Glossary you should be able to define cold

| Term | Your definition |
|---|---|
| **AI** | Machines behaving intelligently; the umbrella category |
| **ML** | Learning rules from examples instead of hand-coding them |
| **DL** | ML with many-layered neural networks; features are learned, not engineered |
| **CV** | DL applied to images and video |
| **Frame** | One image from a video; an array of numbers |
| **FPS** | Frames per second — how densely a video samples time |
| **Inference** | Running a trained model on new data to get a prediction |
| **Score** | The model's output in [0,1]; evidence, not proof |
| **Frame-level** | A judgement about one image |
| **Video-level** | A judgement about the whole clip, aggregated from frames |
| **Face crop** | Cutting out just the face region before inference (~+17 pts) |
| **Generalisation** | How well a model performs on data unlike its training set |

---

## 7. Check yourself (Gate P1.0 practice)

Answer without looking back up. If you stumble, re-read §2 and §4.

1. Why can't we write a hand-coded `if` statement to detect face swaps?
2. A 1920×1080 colour frame — how many numbers is that?
3. What is the difference between training and inference?
4. A model outputs 0.91. State what that does **not** mean.
5. Why does using full frames instead of face crops cost ~17 accuracy points?
6. Why is a plain mean over frame scores a risky way to decide a video's verdict?
7. Name one thing DeepTrace deliberately does **not** analyse, and why.

<details>
<summary><b>Answers</b></summary>

1. Because we don't know what manipulation looks like at pixel level — the patterns
   are too subtle and too many to enumerate by hand. ML discovers them from examples.
2. `1920 × 1080 × 3 = 6,220,800` numbers.
3. Training = adjusting the model's internal parameters from examples. Inference =
   using the finished model to predict on new data. We only do the second locally.
4. It does not mean "91% probability a court would accept this as fake", nor that
   the video *is* fake. It means these pixels resemble what the model learned to
   associate with manipulation — and it can be confidently wrong on unfamiliar data.
5. The face occupies a small fraction of the frame; the rest is background the model
   can latch onto spuriously. Cropping forces it to look at the face itself.
6. Because a handful of strongly-suspicious frames get diluted by hundreds of
   ordinary ones (5×0.95 among 300 frames averages to ~0.13 → "real").
   Phase P1.4 exists to handle this.
7. Audio / voice / AV-sync. We chose visual-only to keep scope achievable for a
   3-month beginner project — all the evidence we need lives in the pixels.

</details>

---

**Next:** Task 1.1 — turn these arrays into files on disk with `extract_frames.py`.
