# P2.1 — GPU smoke runs (batch B5)

**Why this file exists.** Batch B5 was planned as a cheap end-to-end run on
Kaggle *before* spending the weekly GPU quota on full training. It caught two
bugs that would otherwise have surfaced at the start of, or during, the real
run. This record is the proof of what each attempt did and what it cost.

GPU: **Tesla T4** (confirmed from run logs). Torch 2.11.0+cu130, timm 1.0.30,
opencv 4.14.0, Python 3.13 on the Kaggle image.

Kernel: `syedareebkareem/deeptrace-xception-smoke` (private)
<https://www.kaggle.com/code/syedareebkareem/deeptrace-xception-smoke>

---

## Run 1 — failed in 30 s, before any data was touched

```
AttributeError: 'torch._C._CudaDeviceProperties' object has no attribute 'total_mem'
  cell 2, line 21
```

The VRAM print used `total_mem`; PyTorch's attribute is `total_memory`.
Purely informational line, but it sat inside `if torch.cuda.is_available():`
and so aborted the whole notebook.

**Fixed by:** reading `total_memory`, falling back to `total_mem`, and
printing `unknown` rather than raising — a diagnostic must never be able to
abort a training run.

**Proved by this run:** GPU attaches, CUDA visible, torch/timm/opencv import.

---

## Run 2 — failed in 33 s, after the data path worked

Everything up to phase 1 succeeded:

```
OK — matches the inference contract
train=33508 val=7309 test=7457
SMOKE subsampled -> train=512 val=512 test=512
train balance: 256 real / 256 fake (50.0% fake)
Downloading ... xception-43020ad28.pth          <- internet enabled, weights OK
architecture : legacy_xception
parameters   : 20,811,050 total, 20,811,050 trainable
keys ours=276  reference=276 / missing 0 / unexpected 0
OK — a checkpoint saved from this model will load in infer.py
```

then:

```
phase 1: 0 trainable parameters
ValueError: optimizer got an empty parameter list
  cell 16, smoke block -> torch.optim.Adam(filter(... requires_grad ...))
```

**Root cause.** `set_phase` selected parameters whose names start with
`head`. timm's `legacy_xception` ends in `fc` (`fc.weight`, `fc.bias`), not
`head.fc` — the comment claiming otherwise was simply wrong, so phase 1
trained **nothing**.

Measured locally, no GPU needed:

| logic | trainable params |
|---|---|
| old (`name.startswith("head")`) | **0** |
| new (`name.split(".")[0] in {fc, head, classifier}`) | **4,098** → `fc.weight`, `fc.bias` |

**Fixed by:** matching the first path segment, plus `assert n > 0` so a
future rename fails immediately and legibly instead of inside the optimiser.

**Proved by this run:** the whole data path on real Kaggle storage — the
structure-based crops root finder found the expanded dataset, counts match
`data/training/manifest.json` exactly (33,508 + 7,309 + 7,457 = 48,274),
smoke subsampling kept both classes, and the preprocessing contract plus the
train/serve architecture contract both held on GPU.

### Why this was worth two failed runs

Both failures happened in the first 35 seconds. Run 2 in particular would
have been the *first* thing the full training run hit — after queueing for a
GPU and unpacking 829 MiB. The smoke batch cost two short attempts instead.

### The test that now prevents run 2 forever

`tests/test_validate_notebook.py::TestSetPhase` executes the notebook's **own**
`set_phase` against a real `timm.create_model("legacy_xception", ...)` and
asserts phase 1 selects `fc.weight`/`fc.bias` and strictly fewer parameters
than phase 2. No GPU, no network — it runs on every commit.

---

## Run 3 — failed at 157 s, in phase 2

Run 3 proved the **entire phase-1 path on real Kaggle storage**, which is
the bulk of what B5 existed to check:

```
no crops.zip attached - expecting pre-expanded crops
using: /kaggle/input/datasets/syedareebkareem/deeptrace-crops/crops/crops
  train  real=16772  fake=16736  total=33508  (49.9% fake)
  val    real= 3755  fake= 3554  total= 7309  (48.6% fake)
  test   real= 3660  fake= 3797  total= 7457  (50.9% fake)
file        : 000_003_f000000.jpg
shape       : (3, 299, 299) float32
value range : -0.992 to 1.0
OK — matches the inference contract
SMOKE subsampled -> train=512 val=512 test=512
train balance: 256 real / 256 fake (50.0% fake)
keys ours=276  reference=276 / missing 0 / unexpected 0
OK — a checkpoint saved from this model will load in infer.py
phase 1: 4,098 trainable parameters
smoke test OK — batch (64, 3, 299, 299), loss 0.6719
phase1 epoch 1/1  train loss 0.6305 acc 0.6953  |  val loss 0.7245 acc 0.4941  |  84s
phase 2: 20,811,050 trainable parameters
```

then, 4 seconds later:

```
OutOfMemoryError: CUDA out of memory. Tried to allocate 66.00 MiB.
GPU 0 has a total capacity of 14.56 GiB of which 26.81 MiB is free.
Of the allocated memory 14.17 GiB is allocated by PyTorch
  raised inside timm/models/xception.py forward -> conv2d
```

**Proved by this run:**

- the structure-based crops root finder works against Kaggle's real
  expanded layout — `/kaggle/input/datasets/.../crops/crops` — and the
  counts match `data/training/manifest.json` exactly (33,508 + 7,309 +
  7,457 = 48,274);
- the preprocessing contract holds on GPU, not just locally;
- the train/serve architecture contract holds (276/276 keys);
- ImageNet weights download (internet enabled);
- **phase 1 trains**: 4,098 params selected, one real epoch completed with
  a falling loss.

**Root cause.** Phase 2 unfreezes all 20,811,050 parameters, so PyTorch
must retain every intermediate activation for backpropagation. Phase 1
survived `BATCH_SIZE = 64` only because the backbone is frozen and its
activations are discarded rather than saved. Activation memory scales
**linearly** with batch size.

**Fixed by:** `BATCH_SIZE_PHASE2 = 32`, rebuilding the loaders in cell 20 —
~14.2 GiB down to roughly 7 GiB. Phase 1 keeps 64, because it is measured
to fit.

**Also changed:** train and val are now timed separately in both phase
prints. The full train set is **65×** the smoke subset, so those two
numbers are what allow the 5 + 20 epoch schedule to be projected against
Kaggle's 12-hour session limit *before* queueing for a GPU.

---

## Run 4 — **COMPLETE** (134 s)

The whole pipeline, end to end, on a real T4:

```
phase 2 batch size: 32 (phase 1 used 64)
phase1 epoch 1/1  train loss 0.6305 acc 0.6953 (15s) | val loss 0.7245 acc 0.4941 (27s) | 42s
phase2 epoch 1/1* train loss 0.2667 acc 0.9492 (15s) | val loss 0.8763 acc 0.5762 (5s)  | lr 0.000100 | 20s
restored best weights (val loss 0.8763)
saved: deeptrace_xception_smoke.pt (83.6 MB)
architecture + provenance OK — infer.py will accept this checkpoint
crop       : 013_883_f000000.jpg
P(real)    : 0.5859
P(fake)    : 0.4141   <- this is what predict_crop returns
```

**Proved by this run (the whole of B5):**

| Step | Result |
|---|---|
| unpack / locate crops on Kaggle | ✅ structure-based finder |
| counts match `manifest.json` | ✅ 33,508 / 7,309 / 7,457 |
| preprocessing contract | ✅ |
| architecture contract | ✅ 276/276 keys |
| ImageNet weights (internet) | ✅ |
| phase 1 trains | ✅ 4,098 params, 84s → 42s |
| phase 2 at batch 32 | ✅ **no OOM** |
| checkpoint written with provenance | ✅ 83.6 MB |
| honesty gate accepts it | ✅ |
| `predict_crop` returns a probability | ✅ |

The smoke numbers (val acc 0.5762) are **not a result** — 512 crops, one
epoch each phase. They exist only to prove the machinery.

### Timing measured, and what it implies for B6

Both phases ran at **34 images/sec** — identical, even though phase 1's
backward stops at `fc` while phase 2 backprops the whole network. Batch
times were exactly 2:1 (1.875 s for 64 vs 0.94 s for 32), the signature of
a **data-bound** run. Local `preprocess()` measures 3.3 ms/item
(305 img/s), so the cost is Kaggle's read-only FUSE mount, not the code.

Projecting to the full 33,508-crop train set at 34 img/s:

- phase 1 (5 epochs): ≈ 1.5 h
- phase 2 (20 epochs, no early stop): ≈ 5.9 h
- **total ≈ 7.4 h**, well inside Kaggle's 12 h limit

But run-to-run variance on identical work was **2×** (run 3's phase-1
epoch took 84 s, run 4's took 42 s), so the pessimistic case is ~15 h —
**over** the limit. Two changes follow from that, both tested before B6:

1. `NUM_WORKERS` 2 → 4, because the run is data-bound.
2. a **safety-net save** inside `if improved:` in phase 2, because the
   official checkpoint is written only *after* the loop — a timeout would
   otherwise destroy every epoch. `best_so_far.pt` carries full provenance
   (so the gate accepts it) but its notes say `INTERMEDIATE`.

---

## Run 5 — pending

*(NUM_WORKERS=4 + safety-net save; updated once the run completes)*
