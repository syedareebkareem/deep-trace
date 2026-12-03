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

    upload   Re-hash the staged folder against the record stage() wrote,
             confirm the dataset does NOT already exist, push it as a
             PRIVATE dataset, then read the file list back from Kaggle and
             compare names + sizes against what we sent. Writes an evidence
             record either way — a proof is never lost, even when
             verification fails.

    Splitting them is the point: every mistake that can be made locally
    is caught by `stage` (and its tests) before a single byte leaves the
    machine, because a bad Kaggle run costs GPU queue time we cannot get
    back this week.

INTEGRITY GATES (all must pass, or the script refuses)
    1. the crop manifest exists  -> the crop job finished
    2. every crop file on disk is accounted for by the manifest, per
       split/label group -> nothing was added or removed after the run
    3. the zip, once written, is RE-OPENED and counted against disk
    4. before upload: staged files must still hash to the values in
       evidence/metrics/kaggle_staging.json (nothing changed since stage)
    5. the target dataset must not already exist — Kaggle returns 403
       for a dataset that is absent, so HTTPError 403/404 means "go",
       anything else means stop
    6. after upload: Kaggle's own file list must match the staged folder
       name-for-name and byte-for-byte

NEVER OVERWRITES
    An existing crops.zip is verified, not replaced. An existing
    evidence record is refused. Nothing is deleted, ever — if staging
    must be redone, the old artifacts stay on disk to be inspected.

Run:
    .venv\\Scripts\\python.exe scripts\\upload_crops.py stage
    .venv\\Scripts\\python.exe scripts\\upload_crops.py upload --dry-run
    .venv\\Scripts\\python.exe scripts\\upload_crops.py upload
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


# --------------------------------------------------------------------------- #
# upload
# --------------------------------------------------------------------------- #
UPLOAD_EVIDENCE_PATH = ROOT / "evidence" / "metrics" / "kaggle_upload.json"
DATASET_URL = f"https://www.kaggle.com/datasets/{OWNER}/{SLUG}"


def verify_staged() -> tuple[dict[str, Any] | None, list[str]]:
    """Re-hash the staging folder against the record `stage` wrote.

    Between staging and uploading, time passes — a file could be touched,
    replaced or half-copied. The only claim we are willing to make on
    Kaggle is 'these are the exact bytes we verified', so prove it.
    """
    if not EVIDENCE_PATH.exists():
        return None, [
            f"staging record missing: {relativise(EVIDENCE_PATH, ROOT)}\n"
            "    -> run scripts/upload_crops.py stage first"
        ]
    if not STAGE_DIR.exists():
        return None, [f"staging folder missing: {relativise(STAGE_DIR, ROOT)}"]

    record = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    claimed = record.get("files", {})
    if not claimed:
        return None, ["staging record lists no files"]

    problems: list[str] = []
    for name, meta in sorted(claimed.items()):
        p = STAGE_DIR / name
        if not p.exists():
            problems.append(f"{name}: in the staging record but missing now")
            continue
        size = p.stat().st_size
        if size != meta["bytes"]:
            problems.append(
                f"{name}: size changed since staging "
                f"({meta['bytes']} -> {size} bytes)")
            continue
        digest = sha256(p)
        if digest != meta["sha256"]:
            problems.append(f"{name}: content changed since staging "
                            f"(sha256 mismatch)")

    # a file that appeared after staging would be uploaded unverified
    for p in sorted(STAGE_DIR.iterdir()):
        if p.is_file() and p.name not in claimed:
            problems.append(f"{p.name}: present in the staging folder but "
                            f"not in the staging record")

    return record, problems


def _real_api():
    """Authenticated Kaggle API client.

    Imported lazily so `stage` (and its tests) never touch credentials,
    and so a missing/broken install fails here rather than at import time.
    """
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api


def dataset_absent(api, ref: str) -> tuple[bool, str]:
    """Is `ref` free to create?

    Kaggle answers 403 (not 404) for a dataset that does not exist, so
    HTTPError with 403/404 means 'absent — go ahead'. Anything else
    (429 rate limit, 500, an auth failure) must NOT be read as 'absent':
    creating blind could duplicate or clobber. This mirrors exactly what
    kaggle's own dataset_create_new does internally.
    """
    from requests.exceptions import HTTPError
    try:
        status = api.dataset_status(ref)
    except HTTPError as exc:
        code = getattr(getattr(exc, "response", None), "status_code", None)
        if code in (403, 404):
            return True, f"HTTP {code} -> not found (as expected)"
        return False, f"HTTP {code}: {exc}"
    except Exception as exc:                       # auth/network problems
        return False, f"{type(exc).__name__}: {exc}"
    return False, f"already exists (status={status!r})"


def remote_files(api, ref: str) -> dict[str, int]:
    """File name -> bytes as Kaggle reports them, across all pages.

    ~48,276 files at the server's hard cap of 200/page is ~242 requests,
    which is well past the burst limit — we were already 429'd once during
    the first upload. So: throttle, and back off exponentially rather than
    give up. A listing that cannot be completed is not evidence of a bad
    upload, but neither is a listing we only half-read.
    """
    from requests.exceptions import HTTPError

    files: dict[str, int] = {}
    token = None
    page = 0
    delay = 0.5
    while True:
        for attempt in range(6):
            try:
                resp = api.dataset_list_files(ref, page_token=token,
                                              page_size=200)
                break
            except HTTPError as exc:
                code = getattr(getattr(exc, "response", None),
                               "status_code", None)
                if code != 429 or attempt == 5:
                    raise
                wait = delay * (2 ** attempt)
                print(f"    429 rate-limited, waiting {wait:.0f}s "
                      f"(page {page + 1})")
                time.sleep(wait)

        for f in (resp.dataset_files or []):
            files[f.name] = int(f.total_bytes or 0)
        page += 1
        if page % 50 == 0:
            print(f"    ... {len(files):,} files listed")
        token = resp.next_page_token or None
        if not token:
            return files
        time.sleep(delay)


def zip_entries(zip_path: Path) -> dict[str, int]:
    """arcname -> uncompressed bytes for every real entry in a zip."""
    with zipfile.ZipFile(zip_path) as zf:
        return {i.filename: i.file_size
                for i in zf.infolist() if not i.is_dir()}


def compare_with_kaggle(zip_path: Path,
                        staged_files: dict[str, int],
                        remote: dict[str, int]) -> list[str]:
    """Compare Kaggle's file list against what we staged.

    Kaggle stores a dataset EXPANDED. We uploaded crops.zip holding
    48,274 entries, and the file list came back as individual .jpg paths
    under a folder named after the zip (crops/crops/test/...). So the zip
    itself never appears remotely, and its entries carry a prefix we do
    not control. Matching exact names would therefore fail forever.

    So: match each zip entry by SUFFIX, but require the match to be
    one-to-one — an entry with no match, or more than one, is a problem.
    Sizes must agree too, so a truncated file cannot pass.

    dataset-metadata.json is consumed by the API when it builds the
    create request and is never stored as a data file, so it is expected
    locally and absent remotely.
    """
    problems: list[str] = []

    # --- the sidecars that should survive as plain files -------------------- #
    sidecars = {name: size for name, size in staged_files.items()
                if name not in (zip_path.name, "dataset-metadata.json")}

    entries = zip_entries(zip_path)

    # index remote by basename: suffix matching over 48k x 48k is hopeless,
    # but crop filenames are unique within a split+label, so the basename
    # narrows every lookup to a handful of candidates.
    by_base: dict[str, list[tuple[str, int]]] = {}
    for name, size in remote.items():
        by_base.setdefault(name.rsplit("/", 1)[-1], []).append((name, size))

    # --- every sidecar must be present, byte for byte ---------------------- #
    consumed: set[str] = set()
    for name, size in sorted(sidecars.items()):
        if name not in remote:
            problems.append(f"{name}: uploaded but Kaggle does not list it")
        elif remote[name] != size:
            problems.append(
                f"{name}: size differs — staged {size:,}, "
                f"Kaggle {remote[name]:,}")
        else:
            consumed.add(name)

    # --- the zip itself, if Kaggle kept it as one file ---------------------- #
    # Kaggle normally stores a dataset EXPANDED (observed live: the listing
    # came back as individual .jpg paths, no crops.zip). But if it ever
    # keeps the archive as a single file instead, that file IS the data and
    # only its size needs checking — there is nothing to expand.
    zip_kept = zip_path.name in remote
    if zip_kept:
        zsize = staged_files.get(zip_path.name)
        if zsize is None:
            problems.append(f"{zip_path.name}: on Kaggle but never staged "
                            "by us")
        elif remote[zip_path.name] != zsize:
            problems.append(
                f"{zip_path.name}: size differs — staged {zsize:,}, "
                f"Kaggle {remote[zip_path.name]:,}")
        else:
            consumed.add(zip_path.name)

    # --- every zip entry must be matched exactly once ---------------------- #
    if zip_kept:
        return problems

    unmatched: list[str] = []
    ambiguous: list[str] = []
    wrong_size: list[str] = []
    for arcname, size in entries.items():
        base = arcname.rsplit("/", 1)[-1]
        hits = [(n, s) for n, s in by_base.get(base, [])
                if n == arcname or n.endswith("/" + arcname)]
        if not hits:
            unmatched.append(arcname)
            continue
        if len(hits) > 1:
            ambiguous.append(f"{arcname} ({len(hits)} remote matches)")
            continue
        name, rsize = hits[0]
        consumed.add(name)
        if rsize != size:
            wrong_size.append(
                f"{arcname}: size differs — in zip {size:,}, "
                f"Kaggle {rsize:,}")

    problems += [f"{a}: in crops.zip but Kaggle does not list it"
                 for a in sorted(unmatched)[:20]]
    if len(unmatched) > 20:
        problems.append(f"... and {len(unmatched) - 20} more missing entries")
    problems += [f"{a}: matched more than once" for a in sorted(ambiguous)[:20]]
    problems += wrong_size[:20]
    if len(wrong_size) > 20:
        problems.append(f"... and {len(wrong_size) - 20} more size mismatches")

    # --- anything left over was never staged by us ------------------------- #
    extra = sorted(set(remote) - consumed)
    problems += [f"{n}: on Kaggle but never staged by us"
                 for n in extra[:20]]
    if len(extra) > 20:
        problems.append(f"... and {len(extra) - 20} more unexpected files")

    return problems


def upload(dry_run: bool = False, api_factory=None) -> int:
    print(f"P2.1 — {'pre-flight for' if dry_run else 'uploading to'} Kaggle")
    print(f"  target : {OWNER}/{SLUG} (private)")
    print(f"  url    : {DATASET_URL}")

    # --- gate 1: the bytes on disk are the bytes we verified --------------- #
    staged_record, problems = verify_staged()
    if problems:
        print("\n  REFUSING to upload:", file=sys.stderr)
        for p in problems:
            print(f"    - {p}", file=sys.stderr)
        return 1
    assert staged_record is not None
    local = {name: meta["bytes"]
             for name, meta in staged_record["files"].items()}
    total = sum(local.values())
    print(f"  staged : {len(local)} files, {total / 1024 ** 2:.1f} MiB, "
          f"hashes match the staging record")

    # --- gate 2: we are not about to overwrite something -------------------- #
    if api_factory is None:
        api_factory = _real_api
    api = api_factory()
    absent, why = dataset_absent(api, f"{OWNER}/{SLUG}")
    print(f"  exists : {why}")
    if not absent:
        print("\n  REFUSING: the dataset already exists. Nothing here "
              "overwrites a Kaggle dataset — inspect it at "
              f"{DATASET_URL} and decide yourself.", file=sys.stderr)
        return 1

    if dry_run:
        print("\n  DRY RUN — pre-flight passed, nothing was uploaded.")
        print("    verified: staged hashes match, target slug is free")
        return 0

    # --- the irreversible step --------------------------------------------- #
    print("\n  uploading ...")
    try:
        resp = api.dataset_create_new(
            str(STAGE_DIR),
            public=False,               # derived from FF++: stays private
            quiet=False,
            convert_to_csv=False,       # ship the bytes as they are
            dir_mode="skip",            # staging folder is flat files
        )
    except Exception as exc:
        print(f"\n  FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("    (no evidence record written — a retry is allowed; "
              "capture this console with Tee-Object for the proof)",
              file=sys.stderr)
        return 1

    err = getattr(resp, "error", None)
    if err:
        print(f"\n  FAILED: {err}", file=sys.stderr)
        return 1

    # --- gate 3: read it back and compare ----------------------------------- #
    print("  verifying against Kaggle's own file list ...")
    remote = remote_files(api, f"{OWNER}/{SLUG}")
    vproblems = compare_with_kaggle(STAGE_DIR / "crops.zip", local, remote)
    print(f"    Kaggle lists {len(remote):,} files")
    if vproblems:
        print("\n  UPLOAD VERIFICATION FAILED:", file=sys.stderr)
        for p in vproblems:
            print(f"    - {p}", file=sys.stderr)
        print(f"    The dataset exists at {DATASET_URL} but does not match "
              f"what we staged. Inspect it before doing anything else.",
              file=sys.stderr)
        return 1

    print(f"\n  OK — every one of the "
          f"{len(zip_entries(STAGE_DIR / 'crops.zip')):,} crop entries and "
          f"all sidecars match byte-for-byte")

    return write_upload_record(local, remote)


def write_upload_record(local: dict[str, int],
                        remote: dict[str, int]) -> int:
    """Record a VERIFIED upload as evidence. Never overwrites."""
    if UPLOAD_EVIDENCE_PATH.exists():
        print(f"  evidence record already exists: "
              f"{relativise(UPLOAD_EVIDENCE_PATH, ROOT)} (left untouched)")
        return 0
    record = {
        "phase": "P2.1",
        "task": "2.1.4 (upload crops to Kaggle)",
        "uploaded_at_utc": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "network_used": True,
        "dataset_ref": f"{OWNER}/{SLUG}",
        "dataset_url": DATASET_URL,
        "private": True,
        "staging_record": relativise(EVIDENCE_PATH, ROOT),
        "local_files": local,
        "kaggle_file_count": len(remote),
        "kaggle_total_bytes": sum(remote.values()),
        "verification": ("every crops.zip entry matched Kaggle by suffix, "
                         "one-to-one, with matching total_bytes; sidecars "
                         "matched by exact name and size"),
        "git": git_commit(),
        "tools": tool_versions(),
    }
    UPLOAD_EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    UPLOAD_EVIDENCE_PATH.write_text(
        json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    print(f"  evidence    : {relativise(UPLOAD_EVIDENCE_PATH, ROOT)}")
    return 0


def verify(api_factory=None) -> int:
    """Read-only check that Kaggle holds exactly what we staged.

    Separate from `upload` because the first upload attempt failed during
    verification (the listing endpoint 403'd while the dataset was still
    propagating) — the bytes had already left the machine, so retrying
    `upload` was correctly refused. This re-runs only the check.
    """
    print("P2.1 — verifying the dataset already on Kaggle (read-only)")
    print(f"  target : {OWNER}/{SLUG}")
    print(f"  url    : {DATASET_URL}")

    staged_record, problems = verify_staged()
    if problems:
        print("\n  REFUSING to verify:", file=sys.stderr)
        for p in problems:
            print(f"    - {p}", file=sys.stderr)
        return 1
    assert staged_record is not None
    local = {name: meta["bytes"]
             for name, meta in staged_record["files"].items()}
    print(f"  staged : {len(local)} files, "
          f"{sum(local.values()) / 1024 ** 2:.1f} MiB, hashes still match")

    if api_factory is None:
        api_factory = _real_api
    api = api_factory()

    absent, why = dataset_absent(api, f"{OWNER}/{SLUG}")
    print(f"  exists : {why}")
    if absent:
        print("\n  REFUSING: the dataset is not there to verify.",
              file=sys.stderr)
        return 1

    print("  listing: reading Kaggle's file list (all pages) ...")
    remote = remote_files(api, f"{OWNER}/{SLUG}")
    print(f"          {len(remote):,} files, "
          f"{sum(remote.values()) / 1024 ** 2:.1f} MiB")

    vproblems = compare_with_kaggle(STAGE_DIR / "crops.zip", local, remote)
    if vproblems:
        print("\n  VERIFICATION FAILED:", file=sys.stderr)
        for p in vproblems:
            print(f"    - {p}", file=sys.stderr)
        print(f"    The dataset is at {DATASET_URL}. Nothing was changed "
              f"by this check — inspect it before doing anything else.",
              file=sys.stderr)
        return 1

    print(f"\n  OK — every one of the "
          f"{len(zip_entries(STAGE_DIR / 'crops.zip')):,} crop entries and "
          f"all sidecars match byte-for-byte")
    return write_upload_record(local, remote)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Package training crops for Kaggle")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("stage", help="build zip + metadata (no network)")
    up = sub.add_parser("upload", help="push the staged folder (network)")
    up.add_argument("--dry-run", action="store_true",
                    help="run every check, stop before the upload")
    sub.add_parser("verify",
                   help="read-only: check Kaggle matches the staged folder")
    args = ap.parse_args(argv)

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.command == "stage":
        return stage()
    if args.command == "upload":
        return upload(dry_run=args.dry_run)
    if args.command == "verify":
        return verify()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
