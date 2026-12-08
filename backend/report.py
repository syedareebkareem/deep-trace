"""Forensic PDF report — Phase P1.7, task 1.7.3.

WHY A PDF
    A verdict that lives only in a browser tab cannot be handed to a
    supervisor, attached to an email, or compared six months later. The
    report is the artefact the project is *for*: something a person can
    print, sign, and keep.

WHAT IT CONTAINS (task 1.7.3 scope + plan test T2)
    video info → frame-score chart → video score → top-10 suspicious
    frames. Exactly what the plan asks for, plus the two honesty items
    the rest of V1 insists on:

      1. the model WARNING is printed inside the report whenever the
         result carries one (an untrained model's numbers must never
         travel alone on paper);
      2. a standing disclaimer — a verdict is evidence, not proof, and
         DeepTrace reads pixels only (no audio, no AV-sync).

DESIGN
    One function, `build_report(result, meta, out_path)`. It takes the
    *dict* form of AnalysisResult (what the API returns) plus a small
    `meta` dict — so the API, the tests and a future CLI all call the
    same code, and no report ever needs a live database handle.

    reportlab's platypus (flowables) rather than a raw canvas: tables
    and paragraphs paginate themselves when the frame list is long.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# top-N frames listed in the report (task 1.7.3 says top-10)
TOP_FRAMES = 10

# Verdict colours — matched to the three real verdict values so the
# paper and the screen say the same thing in the same colour.
VERDICT_COLORS = {
    "Likely Authentic": colors.HexColor("#166534"),   # green-800
    "Inconclusive": colors.HexColor("#92400e"),       # amber-800
    "Manipulated": colors.HexColor("#991b1b"),        # red-800
}

DISCLAIMER = (
    "DeepTrace performs VISUAL analysis only (face crops and frame "
    "artefacts). It does not examine audio or audio/visual synchronisation. "
    "A verdict is evidence for a human reviewer, not proof of authenticity "
    "or manipulation. Review the flagged frames before drawing conclusions."
)


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "DtTitle", parent=base["Title"],
            fontSize=20, spaceAfter=2 * mm, alignment=TA_LEFT,
            textColor=colors.HexColor("#0f172a"),
        ),
        "sub": ParagraphStyle(
            "DtSub", parent=base["Normal"],
            fontSize=9, textColor=colors.HexColor("#475569"),
            spaceAfter=4 * mm,
        ),
        "h2": ParagraphStyle(
            "DtH2", parent=base["Heading2"],
            fontSize=12, spaceBefore=5 * mm, spaceAfter=2 * mm,
            textColor=colors.HexColor("#0f172a"),
        ),
        "body": ParagraphStyle(
            "DtBody", parent=base["Normal"], fontSize=9, leading=12,
        ),
        "warn": ParagraphStyle(
            "DtWarn", parent=base["Normal"], fontSize=9, leading=12,
            textColor=colors.HexColor("#92400e"),
        ),
        "disclaim": ParagraphStyle(
            "DtDisclaim", parent=base["Normal"], fontSize=8, leading=11,
            textColor=colors.HexColor("#475569"),
        ),
    }


def _meta_rows(meta: dict[str, Any], result: dict[str, Any]) -> list[list[str]]:
    """Video info block: what was scanned, when, and how."""
    return [
        ["File", str(meta.get("filename", "—"))],
        ["Scan id", str(meta.get("scan_id", "—"))],
        ["Analysed at", str(meta.get("analysed_at", "—"))],
        ["Frames scored", str(result.get("n_frames_scored", "—"))],
        ["Frames with no face", str(result.get("n_frames_no_face", "—"))],
        ["Aggregation method", str(result.get("method", "—"))],
        ["Thresholds", _thresholds_text(result.get("thresholds") or {})],
    ]


def _thresholds_text(t: dict[str, Any]) -> str:
    if not t:
        return "—"
    text = f"low {t.get('low')} / high {t.get('high')}"
    if t.get("provisional"):
        text += " (provisional — not yet calibrated, see docs/thresholds.md)"
    return text


def _frame_rows(result: dict[str, Any]) -> list[list[str]]:
    """Top suspicious frames, highest score first, capped at TOP_FRAMES."""
    suspicious = list(result.get("suspicious_frames") or [])
    suspicious.sort(key=lambda f: f.get("score", 0.0), reverse=True)
    rows: list[list[str]] = [["#", "Frame", "P(fake)", "Why flagged"]]
    for i, f in enumerate(suspicious[:TOP_FRAMES], start=1):
        rows.append([
            str(i),
            str(f.get("frame_index", "?")),
            f"{f.get('score', 0.0):.4f}",
            str(f.get("reason", "")),
        ])
    if len(rows) == 1:      # header only — nothing was flagged
        rows.append(["—", "—", "—", "no frame crossed a flag condition"])
    return rows


def _score_chart(result: dict[str, Any]) -> BytesIO | None:
    """PNG bar chart of per-frame P(fake) — the report's visual evidence.

    WHY AN IMAGE AT ALL
        Plan P1.7 test T2 requires the PDF to contain >= 1 image, and a
        forensic report that only lists numbers makes a reviewer do the
        pattern-matching in their head. One look at the chart shows
        whether suspicion is spread across the video or concentrated.

    DRAWN WITH PIL, NOT A CHART LIBRARY
        matplotlib is a heavy dependency for one figure (and is listed
        under "V2/V3, Colab only" in requirements.txt). PIL is already
        installed (torchvision depends on it), so the chart costs
        nothing new.

    COLOURS follow the report's verdict palette: red >= high threshold,
    green <= low, amber between — the same colours as the UI, so paper
    and screen never disagree.

    Returns None when there are no scores to plot (caller skips it —
    an empty chart would be a fabricated artefact).
    """
    from PIL import Image as PILImage, ImageDraw

    scores = [float(s) for s in (result.get("frame_scores") or [])]
    if not scores:
        return None
    thresholds = result.get("thresholds") or {}
    low = float(thresholds.get("low", 0.4))
    high = float(thresholds.get("high", 0.7))

    W, H = 1000, 320
    pad_l, pad_r, pad_t, pad_b = 56, 16, 34, 44
    plot_w, plot_h = W - pad_l - pad_r, H - pad_t - pad_b

    img = PILImage.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    def y_of(v: float) -> int:
        """Score 0..1 -> pixel row (0.0 at the bottom of the plot)."""
        return pad_t + plot_h - int(max(0.0, min(1.0, v)) * plot_h)

    # gridlines + y labels at 0.0 / 0.5 / 1.0
    for v in (0.0, 0.5, 1.0):
        y = y_of(v)
        d.line([(pad_l, y), (W - pad_r, y)], fill="#e2e8f0", width=1)
        d.text((8, y - 6), f"{v:.1f}", fill="#475569")

    # bars, one per sampled frame, coloured by zone
    n = len(scores)
    gap = 1 if n <= 120 else 0
    bar_w = max(1, plot_w // n)
    for i, s in enumerate(scores):
        x0 = pad_l + i * bar_w
        if x0 >= W - pad_r:
            break
        colour = ("#991b1b" if s >= high
                  else "#166534" if s <= low else "#92400e")
        d.rectangle([x0, y_of(s), min(x0 + bar_w - gap, W - pad_r),
                     y_of(0.0)], fill=colour)

    # Threshold lines: the same provisional 0.40 / 0.70 the verdict uses.
    #
    # DRAWN AFTER THE BARS, ON PURPOSE. When these were drawn first, a
    # video whose scores sit near 1.0 painted solid bars across the whole
    # plot and hid both the lines and their labels — the reader could not
    # see the very thresholds the verdict was based on. Found by eyeballing
    # the generated PDF (evidence/phases/P1.7/ui-download-sample.pdf),
    # not by a test: no assertion looked at the pixels.
    #
    # Each line gets a dark base (visible on the white background) with
    # white dashes over it (visible on a dark bar), so one or the other
    # always shows. Labels sit on a white plate so dark red/green text
    # stays readable on top of a dark red bar.
    for v, colour, label in ((low, "#166534", f"low {low:.2f}"),
                             (high, "#991b1b", f"high {high:.2f}")):
        y = y_of(v)
        d.line([(pad_l, y), (W - pad_r, y)], fill=colour, width=2)
        for x in range(pad_l, W - pad_r, 12):     # white dashes on top
            d.line([(x, y), (min(x + 6, W - pad_r), y)],
                   fill="white", width=2)
        tw = d.textlength(label)
        tx, ty = W - pad_r - tw, y - 15
        d.rectangle([tx - 4, ty - 3, W - pad_r + 2, ty + 11], fill="white")
        d.text((tx, ty), label, fill=colour)

    # frame axis label + title (ASCII only: PIL's default font is 1-bit)
    d.line([(pad_l, y_of(0.0)), (W - pad_r, y_of(0.0))],
           fill="#94a3b8", width=1)
    d.text((pad_l, 10), "P(fake) per sampled frame (left = start of video, "
                        "right = end)", fill="#0f172a")
    d.text((pad_l, H - 30), f"frame index 0..{n - 1}", fill="#475569")
    legend_y = H - 30
    for label, colour in (("authentic", "#166534"), ("mid", "#92400e"),
                          ("manipulated", "#991b1b")):
        d.rectangle([(W - pad_r - 330 + ["authentic", "mid", "manipulated"]
                      .index(label) * 110, legend_y),
                     (W - pad_r - 330 + ["authentic", "mid", "manipulated"]
                      .index(label) * 110 + 10, legend_y + 10)],
                    fill=colour)
        d.text((W - pad_r - 330 + ["authentic", "mid", "manipulated"]
                .index(label) * 110 + 14, legend_y - 1),
               label, fill="#475569")

    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def build_report(result: dict[str, Any], meta: dict[str, Any],
                 out_path: str | Path) -> Path:
    """Write a one-or-more-page PDF and return its path.

    `result`  — AnalysisResult.to_dict() (the API's results payload).
    `meta`    — {filename, scan_id, analysed_at}.
    `out_path`— where to write; parent dirs are created.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    s = _styles()

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=16 * mm,
        title="DeepTrace analysis report",
        author="DeepTrace",
    )

    verdict = str(result.get("verdict", "—"))
    score = result.get("video_score")
    story: list[Any] = []

    # ---- header -------------------------------------------------------- #
    story.append(Paragraph("DeepTrace — Analysis Report", s["title"]))
    story.append(Paragraph(
        "Visual-only deepfake detection · forensic evidence sheet",
        s["sub"]))

    # ---- verdict, big and colour-coded (same colours as the UI) -------- #
    verdict_color = VERDICT_COLORS.get(verdict, colors.HexColor("#0f172a"))
    verdict_style = ParagraphStyle(
        "DtVerdict", parent=s["body"], fontSize=16, leading=20,
        textColor=verdict_color,
    )
    score_text = f"{score:.4f}" if isinstance(score, (int, float)) else "—"
    story.append(Paragraph(f"VERDICT: {verdict}", verdict_style))
    story.append(Paragraph(f"Video score P(fake) = {score_text}", s["body"]))
    story.append(Spacer(1, 3 * mm))

    # ---- the model warning travels WITH the numbers -------------------- #
    warning = str(result.get("warning") or "").strip()
    if warning:
        story.append(Paragraph(f"<b>Warning:</b> {warning}", s["warn"]))
        story.append(Spacer(1, 2 * mm))

    # ---- video info ---------------------------------------------------- #
    story.append(Paragraph("Video information", s["h2"]))
    info = Table(_meta_rows(meta, result), colWidths=[45 * mm, 125 * mm])
    info.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("LINEBELOW", (0, 0), (-1, -2), 0.25, colors.HexColor("#e2e8f0")),
    ]))
    story.append(info)

    # ---- frame-score chart: the visual evidence (plan T2: >= 1 image) --- #
    chart = _score_chart(result)
    if chart is not None:
        story.append(Paragraph("Frame scores", s["h2"]))
        # 1000x320 px -> 170 mm wide keeps text legible when printed
        story.append(Image(chart, width=170 * mm, height=170 * mm * 320 / 1000))
        story.append(Paragraph(
            "One bar per sampled frame, coloured by the same thresholds "
            "used for the verdict. Red bars are frames that look "
            "manipulated; green bars look authentic.",
            s["disclaim"]))
        story.append(Spacer(1, 2 * mm))

    # ---- top suspicious frames ----------------------------------------- #
    story.append(Paragraph(
        f"Top {TOP_FRAMES} suspicious frames", s["h2"]))
    rows = _frame_rows(result)
    frames = Table(rows, colWidths=[10 * mm, 20 * mm, 22 * mm, 118 * mm],
                   repeatRows=1)
    frames.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#e2e8f0")),
    ]))
    story.append(frames)

    # ---- standing disclaimer ------------------------------------------- #
    story.append(Paragraph("Scope and limitations", s["h2"]))
    story.append(Paragraph(DISCLAIMER, s["disclaim"]))
    story.append(Spacer(1, 2 * mm))
    story.append(Paragraph(
        "Generated by DeepTrace (V1) · report is a snapshot of one "
        "analysis and does not by itself certify any video.",
        s["disclaim"]))

    doc.build(story)
    return out_path
