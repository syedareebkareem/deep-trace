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

## Run 5 — **COMPLETE** (87.7 s) — `NUM_WORKERS=4` + safety net verified

```
smoke test OK — batch (64, 3, 299, 299), loss 0.6719
phase1 epoch 1/1  train loss 0.6305 acc 0.6953 (5s)   | val loss 0.7245 acc 0.4941 (11s) | 16s
phase 2 batch size: 32 (phase 1 used 64)
phase2 epoch 1/1* train loss 0.2667 acc 0.9492 (15s)  | val loss 0.8752 acc 0.5781 (5s)  | lr 0.000100 | 20s
saved: deeptrace_xception_smoke.pt (83.6 MB)
architecture + provenance OK — infer.py will accept this checkpoint
P(fake)    : 0.4144
```

### Effect of `NUM_WORKERS` 2 → 4

| | run 4 (2 workers) | run 5 (4 workers) |
|---|---|---|
| phase 1 epoch | 42 s (train 15 s) | **16 s (train 5 s)** |
| phase 2 epoch | 20 s (train 15 s) | 20 s (train 15 s) |
| whole notebook | 134 s | **87.7 s** |

Phase 1 — which was data-bound — went **3× faster**. Phase 2 did not move,
because it is now **compute-bound**: forward-only runs at 102 img/s and
forward+backward at 34 img/s, a ratio of exactly 3×, which is the textbook
expectation that backpropagation costs about twice the forward pass. The
pipeline is now limited by the GPU rather than the FUSE mount, which is
the healthy state.

### Revised B6 projection (full 33,508-crop train set)

| Phase | Rate | Per epoch | × epochs | Total |
|---|---|---|---|---|
| 1 (batch 64, head only) | 102 img/s | 400 s | 5 | **33 min** |
| 2 (batch 32, full net) | 34 img/s | 1,057 s | 20 | **5.9 h** |

**≈ 6.4 h worst case** — no early stopping assumed — against Kaggle's
12 h session limit. With `PATIENCE = 5` the realistic figure is lower.
The safety net below covers the remainder of the risk.

### Safety net — verified live

The kernel's output listing contained **both** files:

```
_list\best_so_far.pt
_list\deeptrace-xception-smoke.log
_list\deeptrace_xception_smoke.pt
```

`best_so_far.pt` was written inside `if improved:` during phase 2 and
passes `infer.py`'s honesty gate:

```json
{
  "dataset": "FaceForensics++ c23, 700 real + 700 fake subset ...",
  "trained_at": "2026-12-04T02:23:54+00:00",
  "epochs": 2,
  "val_accuracy": 0.578125,
  "notes": "INTERMEDIATE save at phase 2 epoch 1 - training may not
            have completed. The finished artifact is
            deeptrace_xception_v1.pt."
}
```

So a session cut off at the 12-hour limit still leaves a model we can use,
and its notes make clear it is not the finished artifact.

### `download` subcommand — verified live

```
downloading checkpoint — variant: smoke
  staged    : data\training\kernel_output\smoke\deeptrace_xception_smoke.pt (83.6 MB)
  saved     : models\deeptrace_xception_smoke.pt (83.6 MB)
  gate      : PASSED — infer.py will accept this checkpoint
```

Fetch → validate through `FramePredictor.from_checkpoint` → only then copy
into `models/`. This is the exact path B6 will use for
`deeptrace_xception_v1.pt`.

---

## Verdict

**B5 complete.** The pipeline is proven on a real T4 from unpack through
to a probability out of `predict_crop`. Three real bugs were found and
fixed before any quota was spent on full training:

1. `total_mem` → `total_memory` (30 s in)
2. `set_phase` matched `head*` but timm's layer is `fc` → **0** trainable parameters (33 s in)
3. phase 2 OOM at batch 64 → batch 32 (157 s in)

plus a data bottleneck worth 3× in throughput. Every failure is recorded
above with its log excerpt and its fix.

**Ready for B6.**


---

## B6 run (full training) — COMPLETE

- **Kernel:** `syedareebkareem/deeptrace-xception-train`
- **Pushed:** 2026-12-04 07:29 (local) · **State:** `complete`
- **GPU:** Tesla T4 · wall time in-kernel ≈ 10,500 s (~2.9 h compute;
  queue + startup account for the rest of the elapsed time)
- **Checkpoint:** `models/deeptrace_xception_v1.pt` (83.6 MB) —
  downloaded via `push_kernel.py download`, **gate PASSED**
  (`infer.py will accept this checkpoint`)

### Log excerpt (verbatim)

```
phase 1: 4,098 trainable parameters
phase1 epoch 1/5  train loss 0.5940 acc 0.6738 (658s)  |  val loss 0.6244 acc 0.6406 (153s)  |  810s
phase1 epoch 2/5  train loss 0.5465 acc 0.7181 (326s)  |  val loss 0.6370 acc 0.6350 (66s)  |  391s
phase1 epoch 3/5  train loss 0.5239 acc 0.7361 (325s)  |  val loss 0.6366 acc 0.6352 (66s)  |  390s
phase1 epoch 4/5  train loss 0.5088 acc 0.7482 (325s)  |  val loss 0.6530 acc 0.6340 (65s)  |  391s
phase1 epoch 5/5  train loss 0.5034 acc 0.7490 (325s)  |  val loss 0.6564 acc 0.6276 (66s)  |  390s
phase 2 batch size: 32 (phase 1 used 64)
phase 2: 20,811,050 trainable parameters
phase2 epoch  1/20*  train loss 0.1426 acc 0.9420 (1068s)  |  val loss 0.5151 acc 0.8120 (74s)  |  lr 0.000100  |  1142s
phase2 epoch  2/20*  train loss 0.0384 acc 0.9866 (1068s)  |  val loss 0.4643 acc 0.8585 (73s)  |  lr 0.000100  |  1141s
phase2 epoch  3/20   train loss 0.0274 acc 0.9898 (1067s)  |  val loss 0.6024 acc 0.8498 (73s)  |  lr 0.000100  |  1140s
phase2 epoch  4/20   train loss 0.0210 acc 0.9921 (1070s)  |  val loss 0.8119 acc 0.8329 (74s)  |  lr 0.000100  |  1143s
phase2 epoch  5/20   train loss 0.0197 acc 0.9933 (1069s)  |  val loss 0.6713 acc 0.8338 (74s)  |  lr 0.000050  |  1142s
phase2 epoch  6/20   train loss 0.0086 acc 0.9971 (1071s)  |  val loss 0.7892 acc 0.8424 (74s)  |  lr 0.000050  |  1145s
phase2 epoch  7/20   train loss 0.0052 acc 0.9982 (1067s)  |  val loss 0.8085 acc 0.8414 (74s)  |  lr 0.000050  |  1141s
early stopping after 7 epochs (5 without improvement)
restored best weights (val loss 0.4643)
final val accuracy: 0.8414
saved: deeptrace_xception_v1.pt (83.6 MB)
val loss 0.4643  val acc 0.8585
architecture + provenance OK — infer.py will accept this checkpoint
crop       : 013_883_f000000.jpg
P(fake)    : 0.9976   <- this is what predict_crop returns
```

### Provenance (embedded in the checkpoint)

```json
{
  "dataset": "FaceForensics++ c23, 700 real + 700 fake subset (train crops only; split inherited from ffpp_c23_split.json)",
  "trained_at": "2026-12-04T05:24:43+00:00",
  "epochs": 12,
  "val_accuracy": 0.858531,
  "val_auc": null,
  "train_samples": 33508,
  "notes": "Xception (legacy_xception) fine-tuned in two phases: head only at 1e-3, then full network at 1e-4 with early stopping. Preprocessing mean=std=0.5, 299x299, matching infer.py exactly. IN-DOMAIN numbers on FF++ — identities can cross splits, so this does not measure unseen-identity generalisation."
}
```

Run summary: `epochs_run 12`, `best_val_loss 0.46432`,
`final_val_accuracy 0.841428`, `train_crops 33508`, `val_crops 7309`,
`test_crops 7457`, `gpu Tesla T4`.

### Reading these numbers honestly

- **Phase 2 stopped at 7/20 on purpose.** Best val loss was epoch 2
  (0.4643); epochs 3-7 were all worse while train acc climbed to 0.998
  — textbook overfitting. Early stopping (patience 5) halted it and
  **restored epoch 2's weights**, so the saved file is the BEST model,
  not the last one. Running the full 20 would only have fitted noise.
- **val_acc 0.8585 is IN-DOMAIN** on FF++ c23: identities can cross
  splits, so this does NOT measure unseen-identity generalisation.
  It is not comparable to the Rössler et al. face-crop figures
  (99.26/95.73/81.00) without matching their protocol.
- **val_auc is null** — AUC was not computed in this run; no AUC
  claim is made anywhere.
- These are **validation** numbers. The **test** split number comes
  from B7 (`eval_model.py --split test`) and is recorded separately —
  never quote val as test.

**Next: B7** — `scripts/eval_model.py --checkpoint
models/deeptrace_xception_v1.pt --split test`.
