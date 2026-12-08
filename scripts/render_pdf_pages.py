"""Render a DeepTrace PDF report to PNG, one file per page.

WHY
    A PDF is the artefact the project is *for*, but nothing in the test
    suite looks at what it actually looks like. pytest can assert "there
    is an image" and "the text contains X" — it cannot see that a table
    overflows, that a chart is illegible, or that a heading orphans at
    the bottom of a page. This turns every page into a picture so a
    human (or an agent acting as one) can review the layout.

    Evidence of that review lives next to the output, e.g.
    evidence/phases/P1.7/pdf-review/.

REQUIREMENT
    pymupdf is an inspection tool, NOT a runtime dependency — the app
    never imports it, so it is deliberately absent from
    requirements.txt. Install it only when you want to look:
        .venv/Scripts/python.exe -m pip install pymupdf

USAGE
    .venv/Scripts/python.exe scripts/render_pdf_pages.py INPUT.pdf [OUTDIR]
    .venv/Scripts/python.exe scripts/render_pdf_pages.py INPUT.pdf --dpi 200

Exit code 0 on success; 1 if the PDF cannot be opened or has no pages.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# console encoding: the report uses non-ASCII and Windows defaults to
# cp1252, which raises on the very glyphs we print
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pdf", type=Path, help="input PDF")
    ap.add_argument("outdir", nargs="?", type=Path, default=None,
                    help="where to write PNGs (default: <pdf>_pages)")
    ap.add_argument("--dpi", type=int, default=144,
                    help="render resolution, 72 = 1x (default 144 = 2x)")
    args = ap.parse_args()

    try:
        import pymupdf
    except ImportError:
        print("pymupdf is not installed. Run:\n"
              "  .venv/Scripts/python.exe -m pip install pymupdf",
              file=sys.stderr)
        return 1

    if not args.pdf.is_file():
        print(f"no such file: {args.pdf}", file=sys.stderr)
        return 1

    try:
        doc = pymupdf.open(args.pdf)
    except Exception as exc:                     # noqa: BLE001 - report, don't crash
        print(f"cannot open {args.pdf}: {exc}", file=sys.stderr)
        return 1

    if doc.page_count == 0:
        print(f"{args.pdf} has no pages", file=sys.stderr)
        return 1

    out = args.outdir or args.pdf.with_suffix("").parent / f"{args.pdf.stem}_pages"
    out.mkdir(parents=True, exist_ok=True)

    zoom = args.dpi / 72
    matrix = pymupdf.Matrix(zoom, zoom)
    written: list[Path] = []
    for i, page in enumerate(doc, start=1):
        target = out / f"page-{i:02d}.png"
        page.get_pixmap(matrix=matrix).save(target)
        written.append(target)

    print(f"{args.pdf.name}: {doc.page_count} page(s) -> {out}")
    for p in written:
        print(f"  {p}")
    print(f"  metadata: title={doc.metadata.get('title')!r} "
          f"author={doc.metadata.get('author')!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
