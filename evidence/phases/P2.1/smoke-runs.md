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

## Run 3 — pending

*(updated once the run completes)*
