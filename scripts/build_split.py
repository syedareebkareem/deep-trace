"""Build the FF++ c23 train/val/test split manifest (P2.1 task 2.1.3)."""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.training.split import build_split_from_root, SPLITS

ROOT = Path(__file__).resolve().parents[1] / "data" / "datasets" / "FaceForensics++_C23"
OUT = Path(__file__).resolve().parents[1] / "data" / "splits" / "ffpp_c23_split.json"

m = build_split_from_root(ROOT, seed=42)
m.save(OUT)

print(f"saved: {OUT}")
print(f"problems: {m.problems() or 'NONE (no leakage)'}")
print(f"total: {m.total()}")
print()
print(f"{'split':<6} {'real':>6} {'fake':>6} {'total':>7}  {'fake%':>7}")
for s in SPLITS:
    c = m.counts()[s]
    n = c["real"] + c["fake"]
    pct = 100.0 * c["fake"] / n if n else 0.0
    print(f"{s:<6} {c['real']:>6} {c['fake']:>6} {n:>7}  {pct:>6.1f}%")

print()
print("class balance per split:")
for s, bal in m.class_balance().items():
    print(f"  {s}: real={bal['real']:.3f} fake={bal['fake']:.3f} n={int(bal['n'])}")
