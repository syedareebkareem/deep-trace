"""
scripts/upload_crops.py — package the training crops for Kaggle.

WHY A ZIP AT ALL
    The subset is ~48,000 JPEGs. The Kaggle API uploads files one HTTP
    request at a time, so shipping them loose would take hours and die
    halfway. One zip is one request. The notebook unzips it on attach
    (see notebooks/train_xception.ipynb).

TWO SUBCOMMANDS, DELIBERATELY SPLIT
    stage    Build data/training/kaggle_upload/{crops.zip, manifest.json,
             dataset-metadata.json}. NO NETWORK. Safe to run repeatedly.

    upload   Push the staged folder to Kaggle as a private dataset.
             Network + credentials. Added in a later batch, after staging
             has been verified — see the batch plan in plan.md P2.1.

    Splitting them is the point: every mistake that can be made locally
    is caught by `stage` (and its tests) before a single byte leaves the
    machine, because a bad Kaggle run costs GPU queue time we cannot get
    back this week.

INTEGRITY GATES (all must pass, or the script refuses)
    1. the crop manifest exists  -> the crop job finished
    2. every crop file on disk is accounted for by the manifest, per
       split/label group -> nothing was added or removed after the run
    3. the zip, once written, is RE-OPENED and counted against disk

NEVER OVERWRITES
    An existing crops.zip is verified, not replaced. An existing
    evidence record is refused. Nothing is deleted, ever — if staging
    must be redone, the old artifacts stay on disk to be inspected.

Run:
    .venv\\Scripts\\python.exe scripts\\upload_crops.py stage
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.archive import git_commit, relativise, sha256, tool_versions  # noqa: E402

CROPS_ROOT = ROOT / "data" / "training" / "crops"
MANIFEST_PATH = ROOT / "data" / "training" / "manifest.json"
SUBSET_PATH = ROOT / "data" / "splits" / "train_subset_700x700.json"
STAGE_DIR = ROOT / "data" / "training" / "kaggle_upload"
ZIP_PATH = STAGE_DIR / "crops.zip"
META_PATH = STAGE_DIR / "dataset-metadata.json"
EVIDENCE_PATH = ROOT / "evidence" / "metrics" / "kaggle_staging.json"

EXPECTED_VIDEOS = 1400          # 700 real + 700 fake, from build_subset
OWNER = "syedareebkareem"
SLUG = "deeptrace-crops"
SPLITS = ("train", "val", "test")
LABELS = ("real", "fake")


# --------------------------------------------------------------------------- #
# preconditions
# --------------------------------------------------------------------------- #
def count_disk_crops() -> dict[str, dict[str, int]]:
    """Actual JPEGs on disk, per split/label group."""
    counts: dict[str, dict[str, int]] = {s: {l: 0 for l in LABELS}
                                         for s in SPLITS}
    if not CROPS_ROOT.exists():
        return counts
    for split in SPLITS:
        for label in LABELS:
            d = CROPS_ROOT / split / label
            if d.is_dir():
                counts[split][label] = sum(1 for _ in d.glob("*.jpg"))
    return counts


def check_ready() -> tuple[dict[str, Any] | None, list[str]]:
    """Gates that must pass before anything is packaged.

    Returns (manifest, problems). A non-empty `problems` list means STOP.
    """
    problems: list[str] = []

    if not MANIFEST_PATH.exists():
        problems.append(
            f"crop manifest missing: {relativise(MANIFEST_PATH, ROOT)}\n"
            "    -> the crop job has not finished; run "
            "scripts/prepare_training_data.py first"
        )
        return None, problems

    if not CROPS_ROOT.exists():
        problems.append(f"crops missing: {relativise(CROPS_ROOT, ROOT)}")
        return None, problems

    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        problems.append(f"manifest is not valid JSON: {exc}")
        return None, problems

    # Gate 1: the run actually covered the whole subset.
    processed = manifest.get("videos_processed", 0)
    if processed < EXPECTED_VIDEOS:
        problems.append(
            f"manifest covers {processed} videos, expected {EXPECTED_VIDEOS}"
        )

    # Gate 2: disk matches manifest, group by group. This is the check that
    # catches a half-copied crop tree or a stray file — the zip would
    # otherwise silently contain something other than what was measured.
    disk = count_disk_crops()
    claimed = manifest.get("crops_per_split_label", {})
    for split in SPLITS:
        for label in LABELS:
            want = int(claimed.get(split, {}).get(label, 0))
            have = disk[split][label]
            if want != have:
                problems.append(
                    f"{split}/{label}: manifest claims {want} crops, "
                    f"disk has {have}"
                )

    total_disk = sum(sum(g.values()) for g in disk.values())
    if total_disk == 0:
        problems.append("no crop files found on disk")

    return manifest, problems


# --------------------------------------------------------------------------- #
# staging
# --------------------------------------------------------------------------- #
def build_zip(dest: Path) -> dict[str, Any]:
    """Stream every crop into `dest`.

    Entries are named `crops/<split>/<label>/<file>` with FORWARD slashes
    regardless of platform — zipfile keeps whatever separators the arcname
    carries, and backslashes would extract as one absurd filename on the
    Linux machine that runs the notebook.

    JPEGs are already compressed, so ZIP_STORED: deflate would burn CPU
    for ~0% size win across 48k files.
    """
    files = sorted(CROPS_ROOT.rglob("*.jpg"))
    if not files:
        raise FileNotFoundError(f"no crops under {CROPS_ROOT}")

    # A timestamped scratch name means a crashed run can never leave a
    # truncated crops.zip that blocks the next one, and two runs can never
    # collide. The scratch file is renamed, not deleted.
    scratch = dest.with_name(f"{dest.name}.part-{int(time.time())}")
    per_group: dict[str, dict[str, int]] = {s: {l: 0 for l in LABELS}
                                            for s in SPLITS}
    written = 0
    with zipfile.ZipFile(scratch, "w", compression=zipfile.ZIP_STORED,
                         allowZip64=True) as zf:
        for p in files:
            split = p.parents[1].name
            label = p.parent.name
            arcname = f"crops/{split}/{label}/{p.name}"
            zf.write(p, arcname)
            per_group[split][label] += 1
            written += 1
    scratch.rename(dest)

    return {"entries": written, "per_split_label": per_group,
            "bytes": dest.stat().st_size}


def verify_zip(zip_path: Path) -> dict[str, Any]:
    """Re-open the zip and count it against the tree on disk.

    Writing a zip is not proof that it is right; reading it back is.
    """
    disk = count_disk_crops()
    seen: dict[str, dict[str, int]] = {s: {l: 0 for l in LABELS}
                                       for s in SPLITS}
    names: list[str] = []
    problems: list[str] = []
    try:
        with zipfile.ZipFile(zip_path) as zf:
            bad = zf.testzip()      # first corrupt entry, or None
            for info in zf.infolist():
                names.append(info.filename)
                parts = info.filename.split("/")
                if len(parts) == 4 and parts[0] == "crops":
                    _, split, label, _ = parts
                    if split in seen and label in seen[split]:
                        seen[split][label] += 1
    except (zipfile.BadZipFile, OSError) as exc:
        # A damaged archive must be REPORTED, not raised: this function is
        # called from a CLI that should exit 1 with a message, not a
        # traceback. Caught by tests/test_upload_crops.py.
        return {
            "entries": 0,
            "disk_files": sum(sum(g.values()) for g in disk.values()),
            "per_split_label": seen,
            "problems": [f"zip cannot be read: {type(exc).__name__}: {exc}"],
        }

    if bad is not None:
        problems.append(f"zip is corrupt at entry: {bad}")
    for split in SPLITS:
        for label in LABELS:
            if seen[split][label] != disk[split][label]:
                problems.append(
                    f"zip {split}/{label}: {seen[split][label]} entries, "
                    f"disk has {disk[split][label]}"
                )
    strays = [n for n in names
              if not (n.startswith("crops/") and n.count("/") == 3)]
    if strays:
        problems.append(f"unexpected zip entries: {strays[:5]}")

    total_disk = sum(sum(g.values()) for g in disk.values())
    total_zip = sum(sum(g.values()) for g in seen.values())
    return {
        "entries": total_zip,
        "disk_files": total_disk,
        "per_split_label": seen,
        "problems": problems,
    }


def metadata_document() -> dict[str, Any]:
    """dataset-metadata.json — deterministic, so re-staging is comparable.

    Lengths are not arbitrary: the Kaggle API rejects titles/slugs outside
    6-50 characters and subtitles outside 20-80, and requires EXACTLY one
    license. Getting these wrong fails at upload time, after the zip is
    already built, so they are asserted here instead.
    """
    meta = {
        "title": "DeepTrace face crops FF++ c23",
        "id": f"{OWNER}/{SLUG}",
        "subtitle": "299x299 YuNet face crops from a leakage-safe "
                    "FaceForensics++ subset",
        "description": (
            "Face crops extracted from FaceForensics++ (c23 compression) "
            "for the DeepTrace final-year-project deepfake detector.\n\n"
            "Selection: 700 real + 700 fake source videos, chosen by video "
            "stem so no footage appears in more than one split (no "
            "frame-level leakage). Sampling: every 15th frame. Cropping: "
            "YuNet face detection with a 1.3x margin expansion, resized to "
            "299x299.\n\n"
            "This is a DERIVED dataset: the original FaceForensics++ "
            "videos are not included. For research and education only; "
            "consult the original FaceForensics++ terms before any other "
            "use."
        ),
        "licenses": [{"name": "other"}],
        "keywords": ["deepfake", "face-forensics", "forensics",
                     "face-detection"],
        "expectedUpdateFrequency": "never",
    }
    # fail locally, not on Kaggle
    assert 6 <= len(meta["title"]) <= 50, len(meta["title"])
    slug = meta["id"].split("/")[1]
    assert 6 <= len(slug) <= 50, len(slug)
    assert 20 <= len(meta["subtitle"]) <= 80, len(meta["subtitle"])
    assert len(meta["licenses"]) == 1
    return meta


def stage() -> int:
    print("P2.1 — staging crops for Kaggle (no network used)")

    manifest, problems = check_ready()
    if problems:
        print("\n  REFUSING to stage:", file=sys.stderr)
        for p in problems:
            print(f"    - {p}", file=sys.stderr)
        return 1

    assert manifest is not None
    failed = manifest.get("videos_failed", 0)
    if failed:
        print(f"\n  WARNING: {failed} video(s) failed during cropping; "
              f"their crops are simply absent. Recorded in the manifest.")

    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    # --- zip -------------------------------------------------------------- #
    if ZIP_PATH.exists():
        print(f"  crops.zip already present — verifying instead of "
              f"rebuilding")
        v = verify_zip(ZIP_PATH)
        if v["problems"]:
            print("\n  REFUSING: existing crops.zip does not match disk:",
                  file=sys.stderr)
            for p in v["problems"]:
                print(f"    - {p}", file=sys.stderr)
            print("    (left in place, nothing deleted — inspect it, then "
                  "move it aside yourself to restage)", file=sys.stderr)
            return 1
        zip_info = {"entries": v["entries"], "bytes": ZIP_PATH.stat().st_size,
                    "per_split_label": v["per_split_label"],
                    "reused_existing": True}
    else:
        print(f"  building {relativise(ZIP_PATH, ROOT)} ...")
        built = build_zip(ZIP_PATH)
        print(f"    {built['entries']} files, "
              f"{built['bytes'] / 1024 ** 2:.1f} MiB")
        v = verify_zip(ZIP_PATH)
        if v["problems"]:
            print("\n  FAILED verification:", file=sys.stderr)
            for p in v["problems"]:
                print(f"    - {p}", file=sys.stderr)
            return 1
        zip_info = {**built, "reused_existing": False}

    # --- sidecar provenance files ---------------------------------------- #
    # Uploaded as plain files next to the zip so anyone browsing the Kaggle
    # dataset can see exactly which videos produced it.
    for src, dest_name in ((MANIFEST_PATH, "manifest.json"),
                           (SUBSET_PATH, "train_subset_700x700.json")):
        dest = STAGE_DIR / dest_name
        if not src.exists():
            print(f"  NOTE: {relativise(src, ROOT)} missing — skipped")
            continue
        if dest.exists():
            same = dest.read_bytes() == src.read_bytes()
            if not same:
                print(f"\n  REFUSING: {dest_name} in the staging folder "
                      f"differs from its source", file=sys.stderr)
                return 1
        else:
            shutil.copy2(src, dest)

    # --- metadata --------------------------------------------------------- #
    meta = metadata_document()
    meta_text = json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False)
    if META_PATH.exists():
        if META_PATH.read_text(encoding="utf-8") != meta_text:
            print("\n  REFUSING: dataset-metadata.json exists with different "
                  "content", file=sys.stderr)
            return 1
    else:
        META_PATH.write_text(meta_text, encoding="utf-8")

    staged = sorted(p.name for p in STAGE_DIR.iterdir() if p.is_file())
    print(f"\n  staged in {relativise(STAGE_DIR, ROOT)}:")
    for name in staged:
        p = STAGE_DIR / name
        print(f"    {name:<28} {p.stat().st_size:>12,} bytes")
    print(f"\n  zip entries : {zip_info['entries']:,}")
    print(f"  private     : yes (upload subcommand passes public=False)")

    # --- evidence --------------------------------------------------------- #
    if EVIDENCE_PATH.exists():
        print(f"\n  evidence record already exists: "
              f"{relativise(EVIDENCE_PATH, ROOT)} (left untouched)")
        return 0

    record = {
        "phase": "P2.1",
        "task": "2.1.4 (stage crops for Kaggle)",
        "staged_at_utc": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "network_used": False,
        "stage_dir": relativise(STAGE_DIR, ROOT),
        "files": {name: {
            "bytes": (STAGE_DIR / name).stat().st_size,
            "sha256": sha256(STAGE_DIR / name),
        } for name in staged},
        "zip": zip_info,
        "manifest_summary": {
            "videos_processed": manifest.get("videos_processed"),
            "videos_failed": manifest.get("videos_failed"),
            "crops_written": manifest.get("totals", {}).get("crops_written"),
            "crops_per_split_label": manifest.get("crops_per_split_label"),
        },
        "git": git_commit(),
        "tools": tool_versions(),
    }
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_text(json.dumps(record, indent=2, sort_keys=True),
                             encoding="utf-8")
    print(f"  evidence    : {relativise(EVIDENCE_PATH, ROOT)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Package training crops for Kaggle")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("stage", help="build zip + metadata (no network)")
    args = ap.parse_args(argv)

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.command == "stage":
        return stage()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
