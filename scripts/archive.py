"""
scripts/archive.py — the "never lose a proof" tool.

PURPOSE
    Every artifact DeepTrace produces gets recorded with:
      - which phase/task produced it
      - WHEN (UTC timestamp)
      - WHICH git commit was checked out at the time
      - what it was made FROM (inputs, with sha256 checksums)
      - the exact parameters used
      - a note a human can read

    That is what lets you say to a supervisor: "this was the video, and this
    is the run where we cropped it" — and point at a file that proves it.

RULES THIS TOOL ENFORCES
    1. NOTHING IS EVER DELETED OR OVERWRITTEN. Writing a stage that already
       exists raises, rather than silently replacing it. To record a new
       version, use a new stage number or a new run directory.
    2. Every record is plain JSON, human-readable, committed to the repo
       where small enough, so it survives alongside the code that made it.

Usage (library):
    from scripts.archive import sha256, record_stage, new_run

Usage (CLI):
    python scripts/archive.py checksum <path> [<path> ...]
    python scripts/archive.py show <provenance.json>
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

# --------------------------------------------------------------------------- #
# checksums
# --------------------------------------------------------------------------- #
_CHUNK = 1024 * 1024


def sha256(path: str | Path, max_bytes: int | None = None) -> str:
    """sha256 of a file. `max_bytes` caps reads for very large files.

    Returns 'sha256:<hex>' so the algorithm is never ambiguous later.

    Two details that matter for an evidence tool:

      - the read honours `max_bytes` EXACTLY. Chunked reads used to
        overshoot it (one 1 MiB chunk against a 10-byte cap hashed all
        1 MiB), so '+partial(10)' labelled a hash of a different number
        of bytes than it claimed.
      - '+partial(N)' appears ONLY when bytes were genuinely left unread.
        Marking a complete hash as partial would be a false claim in a
        record whose whole purpose is to be trusted.
    """
    p = Path(path)
    h = hashlib.sha256()
    read = 0
    truncated = False
    with p.open("rb") as f:
        while True:
            if max_bytes is not None:
                want = min(_CHUNK, max_bytes - read)
                if want <= 0:
                    # cap reached exactly — is there anything beyond it?
                    truncated = bool(f.read(1))
                    break
            else:
                want = _CHUNK
            block = f.read(want)
            if not block:
                break
            h.update(block)
            read += len(block)
    suffix = f"+partial({max_bytes})" if truncated else ""
    return f"sha256:{h.hexdigest()}{suffix}"


def relativise(path: str | Path, root: str | Path | None = None) -> str:
    """Repo-relative path when possible, absolute otherwise.

    `Path.relative_to` RAISES for a path outside `root` — and artifacts can
    legitimately live anywhere (a temp download, a Kaggle artifact dir, a
    pytest tmp_path). Recording a path must never be the thing that aborts
    an operation.

    This helper exists because that exact bug was written twice, in two
    different scripts, before a test caught it. One implementation, used
    everywhere.
    """
    p = Path(path)
    base = Path(root) if root is not None else Path.cwd()
    try:
        return str(p.relative_to(base))
    except ValueError:
        return str(p)


def describe(path: str | Path, root: str | Path | None = None) -> dict[str, Any]:
    """File -> {path, size_bytes, sha256, mtime_utc} — the proof record."""
    p = Path(path)
    stat = p.stat()
    return {
        "path": relativise(p, root),
        "size_bytes": stat.st_size,
        "sha256": sha256(p),
        "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc)
                                .isoformat(timespec="seconds"),
    }


# --------------------------------------------------------------------------- #
# environment capture
# --------------------------------------------------------------------------- #
def git_commit(cwd: str | Path | None = None) -> dict[str, str]:
    """Current commit + dirty flag, so an artifact maps to a code state."""
    def run(*args: str) -> str:
        try:
            out = subprocess.run(["git", *args], capture_output=True,
                                 text=True, cwd=cwd, timeout=20)
            return out.stdout.strip() if out.returncode == 0 else ""
        except Exception:
            return ""

    sha = run("rev-parse", "HEAD")
    return {
        "commit": sha,
        "short": sha[:12] if sha else "unknown",
        "branch": run("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
        "dirty": "yes" if run("status", "--porcelain") else "no",
    }


def tool_versions() -> dict[str, str]:
    """Versions of the libraries that produced the artifact."""
    out: dict[str, str] = {"python": sys.version.split()[0]}
    for mod in ("cv2", "numpy", "torch", "timm", "pytest"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            out[mod] = "not installed"
    return out


# --------------------------------------------------------------------------- #
# recording
# --------------------------------------------------------------------------- #
def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record_stage(
    stage_dir: str | Path,
    *,
    phase: str,
    task: str,
    title: str,
    inputs: Iterable[str | Path] = (),
    outputs: Iterable[str | Path] = (),
    params: dict[str, Any] | None = None,
    note: str = "",
    root: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write `<stage_dir>/provenance.json` describing how its contents arose.

    RAISES if the file already exists — this tool never overwrites a proof.
    """
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    target = stage_dir / "provenance.json"
    if target.exists():
        raise FileExistsError(
            f"refusing to overwrite an existing proof:\n  {target}\n"
            f"A record that can be silently replaced is not evidence. "
            f"Record a new stage number or a new run directory instead."
        )

    record = {
        "phase": phase,
        "task": task,
        "title": title,
        "recorded_at_utc": now_utc(),
        "note": note,
        "params": params or {},
        "inputs": [describe(p, root) for p in inputs],
        "outputs": [describe(p, root) for p in outputs],
        "git": git_commit(),
        "tools": tool_versions(),
    }
    if extra:
        record["extra"] = extra

    target.write_text(json.dumps(record, indent=2, sort_keys=True),
                      encoding="utf-8")
    return target


def new_run(runs_dir: str | Path, label: str) -> Path:
    """Create a timestamped, never-colliding run directory.

    Timestamps are what let two runs of the same phase coexist — the whole
    point of 'map to previous and future states'.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = Path(runs_dir) / f"{stamp}-{label}"
    candidate, n = base, 1
    while candidate.exists():
        candidate = Path(f"{base}-{n}")
        n += 1
    candidate.mkdir(parents=True)
    return candidate


def read_provenance(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 2

    cmd, rest = argv[0], argv[1:]
    if cmd == "checksum":
        for a in rest:
            print(f"{sha256(a)}  {a}")
        return 0
    if cmd == "show":
        if not rest:
            print("usage: archive.py show <provenance.json>")
            return 2
        rec = read_provenance(rest[0])
        print(f"{rec['phase']} / {rec['task']} — {rec['title']}")
        print(f"  recorded: {rec['recorded_at_utc']}")
        print(f"  commit:   {rec['git'].get('short')} "
              f"(branch {rec['git'].get('branch')}, "
              f"dirty={rec['git'].get('dirty')})")
        print(f"  note:     {rec.get('note', '')}")
        print(f"  inputs:   {len(rec['inputs'])}   outputs: {len(rec['outputs'])}")
        for o in rec["outputs"][:5]:
            print(f"    - {o['path']} ({o['size_bytes']} B)")
        return 0

    print(f"unknown command {cmd!r}; try 'checksum' or 'show'")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
