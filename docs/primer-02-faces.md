# Primer 02 — Teaching a Computer to Find Faces

> **Phase P1.2, Task 1.2.1 (Owner: AI)**
> **Prerequisite:** [primer-01.md](primer-01.md) — you know an image is an array of numbers.
> **Goal:** understand *how* we locate a face, *why* we crop it with a margin,
> and be able to answer the Gate P1.2 questions from memory.

---

## 1. Why this phase exists at all

From [primer-01 §5](primer-01.md), the FF++ numbers:

| Input given to Xception | raw | c23 | c40 |
|---|---:|---:|---:|
| **Face crop** | **99.26%** | **95.73%** | **81.00%** |
| Full frame | 82.01% | 74.78% | 70.52% |
| *Difference* | *+17.25* | *+20.95* | *+10.48* |

> Source: Rössler et al., *FaceForensics++: Learning to Detect Manipulated Facial Images*, ICCV 2019 — [arXiv:1901.06723](https://arxiv.org/abs/1901.06723)

**A ~17-point gap from one preprocessing decision.** Nothing else we do in this
project has that much leverage. So: before the model sees anything, we find the
face and cut it out.

### Why does cropping help so much?

```
FULL FRAME                          FACE CROP
┌──────────────────────────┐        ┌────────────┐
│  🪟 window  🌳 tree      │        │            │
│                          │        │   face     │
│      ┌────────┐          │   →    │  (the only │
│      │  FACE  │          │        │  signal    │
│      └────────┘          │        │  that      │
│  🛋️ couch  📺 tv         │        │  matters)  │
└──────────────────────────┘        └────────────┘
 pixels: 90% irrelevant              pixels: 100% relevant
```

A face swap only alters the *face*. Everything else — the couch, the window, the
video's compression grain — is **irrelevant context the model can memorise**.
Worse, it can learn spurious shortcuts: *"videos with this particular living room
are fake."* That works until you meet a different living room, and then it fails
catastrophically. Cropping removes the escape route.

---

## 2. Detection vs Recognition — **Gate question #1**

This distinction gets asked in every viva. Get it exactly right:

| | **Detection** | **Recognition** |
|---|---|---|
| Question | *Where* is a face? | *Who* is this face? |
| Output | A box `(x, y, w, h)` | An identity / name |
| Example | "there is a face at (120, 80), 90×90 px" | "this is person #42 from the training set" |
| Harder? | Moderate | Much harder — needs a gallery of known people |
| Used in DeepTrace? | ✅ **Yes — that's all we do** | ❌ **No** |

**DeepTrace performs detection only.** We locate faces purely to crop them.
We never identify, recognise, or fingerprint who someone is — that would raise
privacy problems we do not need for this project, and it buys us nothing
analytically.

> **Your one-sentence answer:** *"Detection finds where a face is and returns a
> box; recognition determines whose face it is. We only detect, because we need
> the box purely to crop the face for the classifier — we never identify anyone."*

---

## 3. How YuNet finds a face

We use **YuNet**, a small face detector shipped inside OpenCV
(`cv2.FaceDetectorYN`). Published at ~0.03 s per face on CPU — fast enough that
we can run it on every frame without a GPU.

### 3.1 The mental model

YuNet is a tiny convolutional neural network (from primer-01 §2.3) that slides
over the image and, for each of thousands of anchor positions, answers two
questions:

1. **"Is there a face here?"** → a confidence score, `0.0 … 1.0`
2. **"Exactly where is it?"** → corrections to the box `(Δx, Δy, Δw, Δh)`

```
image ──▶ YuNet ──▶ [ (box₁, 0.97), (box₂, 0.88), (box₃, 0.41), … ]
                          │
                          ▼
              keep those with score ≥ 0.6   ← our threshold
                          │
                          ▼
              suppress overlapping duplicates (NMS)
                          │
                          ▼
              sort by confidence, pick the LARGEST   ← task 1.2.3
```

### 3.2 Two settings you should be able to explain

| Setting | Value we use | What it does |
|---|---|---|
| **Score threshold** | `0.6` | Below this, we don't believe a face is there. Raise it → fewer false positives, more missed faces. Lower it → the opposite. |
| **NMS threshold** | `0.3` | *Non-Maximum Suppression*. YuNet often proposes several overlapping boxes for one face. NMS keeps the best one and throws away boxes that overlap it too much. Without it, one face yields 5 boxes. |

### 3.3 Why `setInputSize` matters (a real gotcha)

YuNet must be told the frame's dimensions **before** it runs, because its anchor
boxes are laid out relative to image size. Forget this and you get garbage
detections or a crash. Our code does it per frame:

```python
h, w = frame.shape[:2]
self._detector.setInputSize((w, h))   # ← before detect()
```

---

## 4. The 1.3× margin — **Gate question #2**

### The problem

A detector's box is *tight* — it aims to cover the face and nothing more:

```
tight box (what YuNet gives)        with 1.3× margin (what we use)
┌────────────────┐                  ┌──────────────────────┐
│  forehead CUT │                  │  forehead            │
│  ╭──────────╮  │                  │  ╭──────────────╮    │
│  │  eyes    │  │        →         │  │    eyes      │    │
│  │  nose    │  │                  │  │    nose       │   │
│  │  mouth   │  │                  │  │    mouth      │   │
│  ╰──────────╯  │                  │  ╰──────────────╯    │
│  chin CUT      │                  │  chin + jaw          │
└────────────────┘                  │  + hairline          │
                                    └──────────────────────┘
```

Chin, jawline, forehead and hairline are **exactly where face-swap artefacts
show up** — blending seams, mismatched skin texture, odd hair boundaries. A box
that cuts them off throws away our best evidence.

### The arithmetic (this is plan test T3 — verify it by hand)

Grow the box by **30%**, keeping the **centre fixed**:

```
box      = (x=100, y=100, w=50, h=50)
margin   = 1.3

new_w    = round(50 × 1.3)   = 65
dx       = (65 − 50) // 2    = 7      ← growth split evenly around the centre
new_x    = 100 − 7           = 93

result   = (x=93, y=93, w=65, h=65)
```

Check the centre stayed put: before `100 + 25 = 125`; after `93 + 32.5 = 125.5`.
Within 1 px (integer rounding) — **the face doesn't move, the box just breathes.**

Finally, **clip to the frame**: a face at the edge would otherwise produce a box
reading outside the image, which crashes the crop. `expand_box` clamps to
`[0, width]` / `[0, height]`.

### Why 1.3 and not 2.0?

- **Too tight (1.0):** lose chin/hairline evidence.
- **Too loose (2.0):** drag background back in — undoing the benefit of §1.
- **1.3 (+30%)** keeps facial context while staying mostly on-face. It's a
  judgement call, not a law of nature; if our tests later show it's suboptimal,
  we change it and re-measure. *That's what experiments are for.*

> **Your one-sentence answer:** *"The detector's box clips the chin and hairline,
> which is exactly where swap artefacts appear, so we grow it 30% about its
> centre to keep that evidence — but not so much that we drag background back in."*

---

## 5. Three practical problems and how we handle them

### 5.1 Several faces in one frame
**15 of 16 frames** in `original_001` contain more than one face (see
[detection-rate.md](../testing/detection-rate.md)). What do we do?

→ **Crop the largest face.** In a talking-head video the person addressing the
camera is the largest face; bystanders and TV screens in the background are
smaller and irrelevant. Largest = biggest pixel area, tie-broken by confidence.

### 5.2 No face at all
Some frames genuinely contain no face — the subject turned away, walked off
camera, or the detector missed.

→ **We count it, we don't hide it.** This is plan test T2, and it matters:
a pipeline that silently skips failures will happily report "100% success" while
having processed half the data. Our `DetectionStats` keeps both counters and the
invariant

```
frames_with_face + frames_without_face == total_frames
```

is asserted by a unit test, because **I got this wrong once** — an unreadable
frame was counted in the total but on neither side. The test now pins it.

### 5.3 The crop must be 299×299
Xception (our V1 model) eats exactly `299×299×3`. But faces aren't square —
resizing a tall face into a square **stretches it**, and a stretched face is a
*different image* to the model than the one it trained on.

→ **Pad to square first, then resize.** The padding uses the image's own mean
colour so it doesn't introduce a hard black border. Aspect ratio survives.

```
tall face (100×160)  →  pad to (160×160)  →  resize to (299×299)
      │                        │                      │
   distorted if            no stretching            model input
   resized directly
```

---

## 6. Reading our own numbers

From [detection-rate.md](../testing/detection-rate.md) — **our measurements, not
published figures**, on a 6-video development fixture:

| Metric | Value | Plan requirement | Verdict |
|---|---|---|---|
| Overall detection rate | **100.0%** (108/108) | — | — |
| Frontal (real) detection rate | **100.0%** (54/54) | ≥ 90% (T1) | ✅ |
| Mean speed | **60.8 ms/frame** | ≤ 100 ms (T4) | ✅ |
| Slowest video | 82.3 ms/frame | ≤ 100 ms | ✅ |
| Face crops written | **108** | every video yields crops (Gate) | ✅ |

**Honest caveats you must state if asked:**
1. 100% on 108 frames from 6 videos is a **sanity check, not a benchmark**. The
   sample is tiny and all fakes are from one manipulation method (`Deepfakes`).
2. These frames are **frontal talking heads** — the easy case. Real-world
   detection rates drop with profile views, heavy occlusion, and low resolution.
3. Speed was measured on this machine, single-threaded, CPU only.

---

## 7. Check yourself (Gate P1.2 practice)

1. Detection vs recognition — one sentence each, and which one does DeepTrace do?
2. Why does giving the model the whole frame instead of the face cost ~17 points?
3. A box is `(100, 100, 50, 50)`. With margin 1.3, what is the new box? Show your arithmetic.
4. Why must the box be clipped to the frame boundary?
5. A frame has 3 faces. Which do we crop, and why?
6. A frame has 0 faces. What happens to it in the stats, and why does that matter?
7. Why pad to square before resizing to 299×299 instead of resizing directly?
8. What does a score threshold of 0.6 mean? What happens if we set it to 0.95?

<details>
<summary><b>Answers</b></summary>

1. Detection = *where* is a face → a box. Recognition = *who* is it → an identity.
   DeepTrace does **detection only**; we never identify anyone.
2. The rest of the frame is irrelevant context the model can memorise as
   spurious shortcuts ("this living room = fake"), which collapse on new data.
   Cropping forces attention onto the face.
3. `new_w = round(50×1.3) = 65`; `dx = (65−50)//2 = 7`; `new_x = 100−7 = 93`.
   Result `(93, 93, 65, 65)` — centre preserved at ~125.
4. Otherwise a face near the edge produces a box reading outside the image,
   which gives an empty/crashing crop.
5. The **largest** — the subject addressing the camera; background faces are smaller.
6. It's counted in `frames_without_face` and its reason is recorded. Otherwise the
   pipeline could silently drop data and still claim a high success rate.
7. Direct resizing squashes a non-square face into a square, changing its shape —
   a different image than the model trained on. Padding absorbs the difference.
8. Detections scoring below 0.6 are discarded as noise. At 0.95 we'd keep only
   near-certain detections: fewer false positives, but many real faces missed.

</details>

---

**Next:** P1.3 — feeding these 299×299 crops into Xception to get a probability
per frame.
