"""Ad-hoc smoke test for scripts/prepare_training_data.py — run before the full job.

Not a unit test: it touches the real 16 GB dataset, so it lives here rather
than in tests/ where `pytest` would pick it up on every run.
"""
import json
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.prepare_training_data import (  # noqa: E402
    DATASET_ROOT,
    SUBSET_PATH,
    process_video,
)
from backend.pipeline.faces import FaceCropper  # noqa: E402

subset = json.loads(SUBSET_PATH.read_text(encoding="utf-8"))
picks = ([i for i in subset["items"] if i["label"] == "real"][:1]
         + [i for i in subset["items"] if i["label"] == "fake"][:1])
cropper = FaceCropper()

for it in picks:
    t = time.time()
    rec = process_video(DATASET_ROOT / it["path"], it["split"],
                        it["label"], it["stem"], cropper)
    print(f"{it['label']:4} {it['path']}")
    print(f"     frames={rec['source_frames']} sampled={rec['frames_sampled']} "
          f"crop={rec['frames_with_face']} noface={rec['frames_without_face']} "
          f"{time.time() - t:.1f}s")
    assert rec["frames_with_face"] + rec["frames_without_face"] == rec["frames_sampled"]
    print(f"     first crop: {rec['crops'][0] if rec['crops'] else 'NONE'}")

print("SMOKE OK")
