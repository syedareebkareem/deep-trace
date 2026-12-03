"""Validate a .ipynb: valid JSON, and every code cell must COMPILE.

A notebook whose cells do not parse is discovered only when someone runs it
— usually at 2am on Kaggle, after waiting for a GPU session. Checking here
costs a second.

Run: .venv\\Scripts\\python.exe scripts\\validate_notebook.py <path.ipynb>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Modules the notebook legitimately uses that are NOT installed in the local
# .venv but ARE preinstalled on Kaggle. Anything else that fails to import is
# a real problem and is reported.
KAGGLE_ONLY = {
    "matplotlib": "preinstalled on Kaggle; not needed locally",
    "seaborn": "preinstalled on Kaggle",
    "pandas": "preinstalled on Kaggle",
}


def _check_imports(path: Path, index: int, source: str) -> list[str]:
    """Every `import X` in the cell must actually resolve.

    A misspelled module name compiles without complaint and only raises when
    the cell runs — on Kaggle, after waiting in the GPU queue.
    """
    import ast

    errors: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []   # already reported by compile()

    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:      # skip relative imports
                names = [node.module.split(".")[0]]

        for name in names:
            if name in KAGGLE_ONLY:
                continue
            try:
                __import__(name)
            except ImportError:
                errors.append(
                    f"cell {index}: `import {name}` does not resolve — it "
                    f"would raise only when the cell is run"
                )
    return errors


def validate(path: Path) -> list[str]:
    errors: list[str] = []

    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"invalid JSON: {exc}"]

    if nb.get("nbformat") != 4:
        errors.append(f"unexpected nbformat: {nb.get('nbformat')}")

    cells = nb.get("cells", [])
    if not cells:
        errors.append("notebook has no cells")

    n_code = n_md = 0
    for i, cell in enumerate(cells):
        ctype = cell.get("cell_type")
        source = "".join(cell.get("source", []))

        if ctype == "markdown":
            n_md += 1
            continue
        if ctype != "code":
            errors.append(f"cell {i}: unknown cell_type {ctype!r}")
            continue

        n_code += 1
        if not source.strip():
            errors.append(f"cell {i}: empty code cell")
            continue

        # every code cell must at least parse
        try:
            compile(source, f"{path.name}:cell{i}", "exec")
        except SyntaxError as exc:
            errors.append(
                f"cell {i}: SyntaxError line {exc.lineno}: {exc.msg}\n"
                f"    {exc.text.rstrip() if exc.text else ''}"
            )
            continue

        # imports must resolve. A typo like `import backend_probe` compiles
        # perfectly and only explodes when the cell is run — on Kaggle, after
        # queueing for a GPU. Flag anything we cannot import right here.
        errors.extend(_check_imports(path, i, source))

        # a code cell must not carry stale outputs/execution counts
        if cell.get("outputs"):
            errors.append(f"cell {i}: has stored outputs (should be cleared)")

    print(f"  {path.name}: {len(cells)} cells ({n_code} code, {n_md} markdown)")
    return errors


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: validate_notebook.py <notebook.ipynb> [...]")
        return 2

    failed = False
    for arg in argv[1:]:
        path = Path(arg)
        if not path.exists():
            print(f"  MISSING: {path}")
            failed = True
            continue
        errs = validate(path)
        if errs:
            failed = True
            print(f"  FAILED ({len(errs)} problem(s)):")
            for e in errs:
                print(f"    - {e}")
        else:
            print("  OK")

    print("\nRESULT:", "FAILED" if failed else "all notebooks valid")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
