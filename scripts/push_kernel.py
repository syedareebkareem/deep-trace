"""Push the training notebook to Kaggle as a GPU kernel.

Same two-step shape as upload_crops.py, for the same reason: pushing a
kernel RUNS it, and a GPU session costs quota we get back only next week.
So every mistake that can be made locally is caught by `build` first.

    build   Assemble data/training/kaggle_kernel/{<variant>/} with the
            notebook + kernel-metadata.json, then re-run the notebook
            validator over the ASSEMBLED copy. NO NETWORK.

    push    Re-check the assembled folder, then kernels_push() it and
            report status. Network + GPU quota.

    status  Read-only: poll one kernel's state and print its logs.

    download Pull a finished kernel's checkpoint into models/, and refuse
            it unless infer.py's honesty gate accepts it. Network.

WHY A SMOKE VARIANT EXISTS
    The canonical notebook trains for 5 + up to 20 epochs over 33k crops.
    Batch B5 must prove the plumbing works (unpack -> dataset -> train ->
    checkpoint -> honesty gate) before spending that. `--smoke` rewrites
    exactly one line, SMOKE = True, in a COPY of the notebook — the
    canonical file is never modified, so B6 pushes the real run from the
    same single source of truth and the two can never drift apart.

Run:
    .venv\\Scripts\\python.exe scripts\\push_kernel.py build --smoke
    .venv\\Scripts\\python.exe scripts\\push_kernel.py push --smoke --dry-run
    .venv\\Scripts\\python.exe scripts\\push_kernel.py push --smoke
    .venv\\Scripts\\python.exe scripts\\push_kernel.py status
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.archive import relativise  # noqa: E402
NOTEBOOK = ROOT / "notebooks" / "train_xception.ipynb"
BUILD_DIR = ROOT / "data" / "training" / "kaggle_kernel"
VALIDATOR = ROOT / "scripts" / "validate_notebook.py"
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"

# the exact line cell 2 defines; smoke mode flips it to a literal True
SMOKE_LINE = 'SMOKE = os.environ.get("DEEPTRACE_SMOKE", "0") == "1"'
SMOKE_LINE_FORCED = "SMOKE = True"

# derived from FF++: the dataset stays private, and so does the kernel
OWNER = "syedareebkareem"
DATASET = "syedareebkareem/deeptrace-crops"
SLUGS = {
    "full": "deeptrace-xception-train",
    "smoke": "deeptrace-xception-smoke",
}
# Kaggle derives the kernel slug from the TITLE and warns when it does not
# match `id` — our first push landed on deeptrace-xception-pipeline-smoke-
# test instead of deeptrace-xception-smoke. So the title must slugify back
# to the id: lowercase, drop punctuation, spaces become hyphens.
TITLES = {
    "full": "DeepTrace Xception Train",
    "smoke": "DeepTrace Xception Smoke",
}

CODE_FILE = "train_xception.ipynb"

# what each variant saves (cell 23 picks by SMOKE) and where it lands
OUT_NAMES = {
    "full": "deeptrace_xception_v1.pt",
    "smoke": "deeptrace_xception_smoke.pt",
}
OUTPUT_DIR = ROOT / "data" / "training" / "kernel_output"
MODELS_DIR = ROOT / "models"


def kernel_metadata(variant: str) -> dict:
    """The kernel-metadata.json Kaggle's own template asks for.

    enable_internet is NOT optional: cell 11 builds the model with
    pretrained=True, so timm downloads the ImageNet weights from the Hugging
    Face hub at run time. With internet off the first cell that matters
    would fail.
    """
    return {
        "id": f"{OWNER}/{SLUGS[variant]}",
        "title": TITLES[variant],
        "code_file": CODE_FILE,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "machine_shape": "",
        "dataset_sources": [DATASET],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def assemble(variant: str) -> tuple[Path, list[str]]:
    """Write the kernel folder. Returns (folder, notes). No network."""
    notes: list[str] = []
    if not NOTEBOOK.exists():
        raise FileNotFoundError(f"missing notebook: {NOTEBOOK}")

    src = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in src["cells"]]

    if variant == "smoke":
        hits = sum(s.count(SMOKE_LINE) for s in sources)
        if hits != 1:
            raise AssertionError(
                f"expected exactly 1 occurrence of the SMOKE line in the "
                f"canonical notebook, found {hits}. The notebook changed "
                f"shape - update SMOKE_LINE rather than guessing.")
        for cell in src["cells"]:
            text = "".join(cell["source"])
            if SMOKE_LINE in text:
                cell["source"] = text.replace(
                    SMOKE_LINE, SMOKE_LINE_FORCED).splitlines(keepends=True)
        notes.append("SMOKE forced True (copy only; canonical untouched)")
    else:
        if SMOKE_LINE_FORCED in "\n".join(sources):
            raise AssertionError(
                "canonical notebook has SMOKE forced True - it must stay "
                "env-driven or the full run would train on 256 crops")
        notes.append("SMOKE left env-driven (defaults to False)")

    folder = BUILD_DIR / variant
    # the folder is disposable build output; it is never evidence, and
    # nothing in it is committed (data/ is gitignored)
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    (folder / CODE_FILE).write_text(
        json.dumps(src, indent=1, ensure_ascii=False), encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(
        json.dumps(kernel_metadata(variant), indent=2, sort_keys=True),
        encoding="utf-8")
    notes.append(f"wrote {relativise(folder, ROOT)}")
    return folder, notes


def validate(folder: Path) -> list[str]:
    """Re-run the notebook validator over the ASSEMBLED copy."""
    proc = subprocess.run([str(VENV_PY), str(VALIDATOR),
                           str(folder / CODE_FILE)],
                          capture_output=True, text=True, cwd=str(ROOT))
    out = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        raise AssertionError(f"assembled notebook failed validation:\n{out}")
    return [f"validator OK: {out.strip().splitlines()[0].strip()}"]


def build(variant: str) -> int:
    print(f"assembling Kaggle kernel — variant: {variant}")
    folder, notes = assemble(variant)
    for n in notes:
        print(f"  {n}")
    for n in validate(folder):
        print(f"  {n}")

    meta = json.loads((folder / "kernel-metadata.json").read_text("utf-8"))
    print(f"\n  kernel     : {meta['id']}")
    print(f"  title      : {meta['title']}")
    print(f"  gpu        : {meta['enable_gpu']}   "
          f"internet: {meta['enable_internet']}")
    print(f"  data       : {', '.join(meta['dataset_sources'])}")
    print(f"  private    : {meta['is_private']}")
    print("\n  BUILD OK — nothing was pushed (no network, no GPU used)")
    return 0


def _api():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api


def push(variant: str, dry_run: bool = False) -> int:
    folder = BUILD_DIR / variant
    print(f"pushing Kaggle kernel — variant: {variant}"
          f"{' (dry run)' if dry_run else ''}")

    # re-validate immediately before the irreversible step: the folder may
    # have been edited since `build`, and a push RUNS whatever is there
    if not (folder / "kernel-metadata.json").exists():
        print(f"\n  REFUSING: nothing assembled at "
              f"{relativise(folder, ROOT)}\n"
              f"    -> run: scripts/push_kernel.py build --{variant}",
              file=sys.stderr)
        return 1
    for n in validate(folder):
        print(f"  {n}")

    meta = json.loads((folder / "kernel-metadata.json").read_text("utf-8"))
    print(f"  kernel     : {meta['id']}")
    print(f"  data       : {', '.join(meta['dataset_sources'])}")

    if dry_run:
        print("\n  DRY RUN — pre-flight passed, nothing was pushed.")
        return 0

    api = _api()
    print("\n  pushing ...")
    try:
        resp = api.kernels_push(str(folder), acc="gpu")
    except Exception as exc:
        print(f"\n  FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    ref = getattr(resp, "ref", None) or meta["id"]
    # the API returns refs like "/code/owner/slug"; the URL already has
    # /code/ in it, so a naive join produced .../code//code/owner/slug
    clean = str(ref).lstrip("/").removeprefix("code/").strip("/")
    print(f"  pushed: {clean}")
    print(f"  watch: https://www.kaggle.com/code/{clean}")
    print(f"  NOTE: the real ref is {clean} — Kaggle derives it from the "
          f"title, not from kernel-metadata.json's id.")
    print("\n  NOTE: pushing RUNS the notebook. Poll with:\n"
          f"    scripts/push_kernel.py status {clean}")
    return 0


def _state_of(state) -> str:
    """Normalise kernels_status's answer.

    The API returns a JSON *string* — '{"status": "RUNNING", ...}' — not a
    plain state word, so comparing str(state) against "complete" would
    never match and status would report 'still running' forever.
    """
    if isinstance(state, dict):
        return str(state.get("status", "")).strip().lower()
    text = str(state).strip()
    if text.startswith("{"):
        try:
            return str(json.loads(text).get("status", "")).strip().lower()
        except (json.JSONDecodeError, AttributeError):
            pass
    return text.lower()


def status(ref: str) -> int:
    """Read-only: state + tail of the logs for a kernel we pushed."""
    api = _api()
    raw = api.kernels_status(ref)
    state = _state_of(raw)
    print(f"{ref}: {state or raw}")

    if state not in ("complete", "error", "cancelled"):
        print("(still running — not fetching logs yet)")
        return 0

    print("\n--- last 60 log lines ---")
    # kernels_logs returns the whole log as ONE string; kernels_logs_stream
    # yields dicts. Only the latter is an iterable of lines.
    try:
        text = api.kernels_logs(ref)
    except Exception:
        chunks = api.kernels_logs_stream(ref)
        text = "\n".join(c.get("log", str(c)) if isinstance(c, dict)
                         else str(c) for c in chunks)
    if not isinstance(text, str):
        text = json.dumps(text, indent=2)
    for line in text.splitlines()[-60:]:
        print(line)
    return 0 if state == "complete" else 1


def validate_checkpoint(path: Path) -> dict:
    """Load a checkpoint through infer.py's honesty gate; return its meta.

    This is deliberately the SAME call the local pipeline makes, not a
    parallel re-implementation: a checkpoint that passes here is one the
    app will accept, and one that fails is rejected before it ever reaches
    `models/` — where it would otherwise sit looking like a finished model.
    """
    import torch

    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in payload:
        raise AssertionError(
            f"{path.name} has no model_state_dict — not a DeepTrace "
            f"checkpoint (found keys: {sorted(payload)[:5]})")

    meta = payload.get("deeptrace_meta")
    if (not isinstance(meta, dict) or not meta.get("dataset")
            or not meta.get("trained_at")):
        raise AssertionError(
            f"{path.name} has incomplete provenance — infer.py's gate would "
            f"refuse it. Required: dataset + trained_at.")

    # the gate itself
    from backend.pipeline.infer import FramePredictor

    FramePredictor.from_checkpoint(path)
    return meta


def download(variant: str, force: bool = False) -> int:
    """Fetch a finished kernel's checkpoint and gate it before storing it.

    Downloads to data/training/kernel_output/ first, validates THERE, and
    only then copies into models/. A file that fails validation never
    reaches the place the rest of the project reads from.
    """
    import re

    ref = f"{OWNER}/{SLUGS[variant]}"
    out_name = OUT_NAMES[variant]
    dest = MODELS_DIR / out_name
    stage = OUTPUT_DIR / variant

    print(f"downloading checkpoint — variant: {variant}")
    print(f"  kernel     : {ref}")
    print(f"  looking for: {out_name}")

    if dest.exists() and not force:
        print(f"\n  REFUSING: {relativise(dest, ROOT)} already exists.\n"
              f"    A trained checkpoint is never overwritten — it is the "
              f"artifact every\n"
              f"    number in this project traces back to.\n"
              f"    Pass --force only if you mean to replace it.",
              file=sys.stderr)
        return 1

    stage.mkdir(parents=True, exist_ok=True)
    api = _api()
    print("  fetching output ...")
    try:
        files, _ = api.kernels_output(ref, str(stage),
                                      file_pattern=re.escape(out_name))
    except Exception as exc:
        print(f"\n  FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    got = [Path(f) for f in files if Path(f).name == out_name]
    if not got:
        print(f"\n  REFUSING: {out_name} is not in that kernel's output.\n"
              f"    Either the run has not finished or it failed before "
              f"saving.\n"
              f"    -> scripts/push_kernel.py status {ref}",
              file=sys.stderr)
        return 1

    src = got[0]
    print(f"  staged    : {relativise(src, ROOT)} "
          f"({src.stat().st_size / 1e6:.1f} MB)")

    try:
        meta = validate_checkpoint(src)
    except Exception as exc:
        print(f"\n  REFUSING: the downloaded checkpoint failed the honesty "
              f"gate:\n    {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    print(f"  saved     : {relativise(dest, ROOT)} "
          f"({dest.stat().st_size / 1e6:.1f} MB)")
    print("  gate      : PASSED — infer.py will accept this checkpoint")
    print("\n" + json.dumps(meta, indent=2))
    print("\nnext: .venv\\Scripts\\python.exe scripts\\eval_model.py "
          f"--checkpoint {relativise(dest, ROOT)} --split test")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Push the training notebook "
                                             "to Kaggle")
    sub = ap.add_subparsers(dest="command", required=True)

    for name, help_ in (("build", "assemble + validate (no network)"),
                        ("push", "push the assembled kernel (runs it)")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--smoke", action="store_true",
                       help="pipeline smoke test (1 epoch, 256 crops)")
        if name == "push":
            p.add_argument("--dry-run", action="store_true",
                           help="validate and print, do not push")

    st = sub.add_parser("status", help="read-only: state + logs")
    st.add_argument("ref", nargs="?",
                    default=f"{OWNER}/{SLUGS['smoke']}")

    dl = sub.add_parser("download",
                        help="fetch the checkpoint + run the honesty gate")
    dl.add_argument("--smoke", action="store_true",
                    help="fetch the smoke checkpoint instead of the real one")
    dl.add_argument("--force", action="store_true",
                    help="overwrite an existing models/ checkpoint")

    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    variant = "smoke" if getattr(args, "smoke", False) else "full"
    if args.command == "download":
        return download(variant, force=args.force)
    if args.command == "build":
        return build(variant)
    if args.command == "push":
        return push(variant, dry_run=args.dry_run)
    if args.command == "status":
        return status(args.ref)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
