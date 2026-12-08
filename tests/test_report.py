"""
tests/test_report.py — Phase P1.7, task 1.7.5 (PDF tests)

WHAT: pins the forensic PDF — the artefact the whole project exists to
produce. A report that opens in no reader is worse than no report.

WHY pypdf and not just "file starts with %PDF":
    a truncated or malformed PDF can still carry the right header.
    Actually PARSING it and reading text back proves a reader (the
    supervisor's Adobe/Chrome) will open it too.

Checks, mapped to task 1.7.3's required contents:
  * valid PDF, parses, has >= 1 page
  * video info present (filename, scan id, frames scored)
  * verdict + video score printed
  * top-10 suspicious frames (and not 11 — the cap is part of the spec)
  * the model WARNING travels with the report when present
  * the visual-only disclaimer is always present
  * a result with zero flagged frames still produces a readable table

Run: .venv\\Scripts\\python.exe -m pytest tests\\test_report.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.report import TOP_FRAMES, build_report  # noqa: E402

from pypdf import PdfReader  # noqa: E402


# --------------------------------------------------------------------------- #
# fixtures — a realistic result payload (the API's results shape)
# --------------------------------------------------------------------------- #
def make_result(n_frames: int = 30, n_flagged: int = 14,
                warning: str = "Model is UNTRAINED — scores are not "
                               "detections.") -> dict:
    scores = [0.1 + 0.05 * (i % 15) for i in range(n_frames)]
    suspicious = []
    for i in range(n_flagged):
        idx = n_frames - 1 - i              # highest-ish first
        suspicious.append({
            "frame_index": idx,
            "score": scores[idx],
            "above_threshold": scores[idx] >= 0.7,
            "in_top_decile": True,
            "reason": (f"score {scores[idx]:.4f} >= high threshold 0.70; "
                       f"top 10% of this video's frames"),
        })
    suspicious.sort(key=lambda f: f["score"], reverse=True)
    return {
        "verdict": "Inconclusive",
        "video_score": 0.4995,
        "frame_scores": scores,
        "suspicious_frames": suspicious,
        "method": "mean",
        "thresholds": {"low": 0.4, "high": 0.7, "provisional": True},
        "n_frames_scored": n_frames,
        "n_frames_no_face": 2,
        "warning": warning,
    }


META = {
    "filename": "suspect_clip.mp4",
    "scan_id": "a1b2c3d4e5f60718",
    "analysed_at": "2026-12-04T10:00:00+00:00",
}


@pytest.fixture()
def pdf(tmp_path) -> Path:
    return build_report(make_result(), META, tmp_path / "report.pdf")


@pytest.fixture()
def reader(pdf) -> PdfReader:
    return PdfReader(str(pdf))


def all_text(reader: PdfReader) -> str:
    return "\n".join((page.extract_text() or "") for page in reader.pages)


# --------------------------------------------------------------------------- #
# it is a real PDF
# --------------------------------------------------------------------------- #
class TestIsValidPdf:
    def test_file_exists_and_has_pdf_header(self, pdf):
        assert pdf.exists()
        assert pdf.read_bytes()[:5] == b"%PDF-"

    def test_parses_and_has_a_page(self, reader):
        assert len(reader.pages) >= 1

    def test_header_claim_matches_reality(self, reader):
        """reportlab writes a version; pypdf must agree it is readable."""
        assert reader.metadata is not None

    def test_not_truncated(self, pdf):
        """A cut-off PDF still starts with %PDF- but has no EOF marker."""
        assert b"%%EOF" in pdf.read_bytes()[-1024:]


# --------------------------------------------------------------------------- #
# task 1.7.3 contents: video info, verdict, score, top-10 frames
# --------------------------------------------------------------------------- #
class TestContents:
    def test_video_info_is_present(self, reader):
        text = all_text(reader)
        assert "suspect_clip.mp4" in text
        assert "a1b2c3d4e5f60718" in text
        assert "30" in text                    # frames scored

    def test_verdict_and_score_are_printed(self, reader):
        text = all_text(reader)
        assert "Inconclusive" in text
        assert "0.4995" in text

    def test_exactly_top_ten_frames_listed(self, reader):
        """The spec says top-10; 14 were flagged. Cap must hold.

        pypdf renders each table row on one line:
            "1 29 0.8000 score 0.8000 >= high threshold ..."
        so a row is '<n> <frame> <score>' at the start of a line.
        """
        text = all_text(reader)
        rows = [line for line in text.splitlines()
                if line[:1].isdigit() and line.split()[0].isdigit()]
        numbers = [int(line.split()[0]) for line in rows]
        assert numbers == list(range(1, TOP_FRAMES + 1)), (
            f"expected rows 1..{TOP_FRAMES}, got {numbers}")

    def test_frame_reasons_are_explained(self, reader):
        assert "top 10% of this video's frames" in all_text(reader)

    def test_thresholds_marked_provisional(self, reader):
        assert "provisional" in all_text(reader)


# --------------------------------------------------------------------------- #
# the aggregation-agreement table (report detail a reviewer can act on)
# --------------------------------------------------------------------------- #
class TestMethodAgreement:
    @staticmethod
    def _with_methods() -> dict:
        r = make_result(n_frames=30, n_flagged=4)
        r["per_method"] = {"mean": 0.4995, "median": 0.4500,
                           "topk": 0.7200, "top_decile": 0.7900}
        r["method"] = "mean"
        return r

    def test_section_is_printed_with_all_four_rules(self, tmp_path):
        out = build_report(self._with_methods(), META, tmp_path / "m.pdf")
        text = all_text(PdfReader(str(out)))
        assert "Agreement between aggregation methods" in text
        for name in ("mean", "median", "topk", "top_decile"):
            assert name in text, f"{name} rule missing from the report"
        # the rule that produced the verdict is called out, not hidden
        assert "used for this verdict" in text

    def test_the_span_between_rules_is_stated(self, tmp_path):
        """0.7900 - 0.4500 = 0.3400 — a reviewer should see the spread."""
        out = build_report(self._with_methods(), META, tmp_path / "s.pdf")
        text = all_text(PdfReader(str(out)))
        assert "0.3400" in text
        assert "read the verdict more cautiously" in text

    def test_section_is_omitted_not_faked_when_data_is_absent(self, tmp_path):
        """An older stored result has no per_method — skip the section.

        Fabricating four empty rows would be inventing evidence, which is
        the one thing this report must never do.
        """
        out = build_report(make_result(), META, tmp_path / "none.pdf")
        text = all_text(PdfReader(str(out)))
        assert "Agreement between aggregation methods" not in text
        assert "used for this verdict" not in text
        # everything else still renders
        assert "Inconclusive" in text
        assert "Top 10 suspicious frames" in text


# --------------------------------------------------------------------------- #
# honesty items — the report must not travel without them
# --------------------------------------------------------------------------- #
class TestHonesty:
    def test_model_warning_is_in_the_report(self, reader):
        assert "UNTRAINED" in all_text(reader)

    def test_warning_omitted_only_when_result_has_none(self, tmp_path):
        result = make_result(warning="")
        out = build_report(result, META, tmp_path / "clean.pdf")
        text = all_text(PdfReader(str(out)))
        assert "UNTRAINED" not in text
        # but the scope disclaimer never goes away
        assert "VISUAL analysis only" in text

    def test_visual_only_disclaimer_always_present(self, reader):
        text = all_text(reader)
        assert "VISUAL analysis only" in text
        assert "not proof of authenticity" in text

    def test_no_claim_of_guarantee(self, reader):
        """The report must never say it guarantees detection."""
        text = all_text(reader).lower()
        for banned in ("guarantees", "guaranteed", "100% accurate",
                       "definitively proves"):
            assert banned not in text, f"report claims '{banned}'"


# --------------------------------------------------------------------------- #
# paper and screen must say the SAME thing
# --------------------------------------------------------------------------- #
class TestVerdictLabelMatchesTheUi:
    """Three files each state how a verdict is worded; they must agree.

      * backend/report.py  VERDICT_LABELS      -> what the PDF prints
      * frontend/src/components/ResultPage.jsx VERDICT_STYLE -> the UI
      * frontend/e2e/smoke.spec.js VERDICT_LABELS -> Playwright's assertion

    They are three copies of one fact. The API value "Manipulated" is
    deliberately shown as "Likely Manipulated" — an uncalibrated 0.70
    threshold does not prove manipulation — but the report used to print
    the raw value, so the screen and the paper on the same desk read
    differently. Drift between these copies has already bitten once: the
    Playwright verdict assertion only passed while the model returned
    "Inconclusive" for everything, because it matched the API value
    rather than the rendered label. Pinning all three here makes that
    class of bug a test failure instead of a surprise.
    """

    JSX = ROOT / "frontend" / "src" / "components" / "ResultPage.jsx"
    SPEC = ROOT / "frontend" / "e2e" / "smoke.spec.js"

    @staticmethod
    def _ui_labels() -> dict[str, str]:
        """Parse VERDICT_STYLE out of the React component."""
        import re

        text = TestVerdictLabelMatchesTheUi.JSX.read_text(encoding="utf-8")
        pairs = re.findall(
            r'"([^"]+)"\s*:\s*\{[^}]*?\blabel:\s*"([^"]+)"', text)
        assert pairs, "could not parse VERDICT_STYLE from ResultPage.jsx"
        return dict(pairs)

    @staticmethod
    def _playwright_labels() -> list[str]:
        """Parse VERDICT_LABELS out of the Playwright spec."""
        import re

        text = TestVerdictLabelMatchesTheUi.SPEC.read_text(encoding="utf-8")
        m = re.search(r"VERDICT_LABELS\s*=\s*\[([^\]]*)\]", text)
        assert m, "smoke.spec.js no longer defines VERDICT_LABELS"
        return re.findall(r'"([^"]+)"', m.group(1))

    def test_ui_and_report_word_it_identically(self):
        from backend.report import VERDICT_LABELS

        assert self._ui_labels() == VERDICT_LABELS, (
            "ResultPage.jsx and report.py disagree about what a verdict "
            "is called — the screen and the PDF would say different words")

    def test_playwright_asserts_the_labels_actually_rendered(self):
        from backend.report import VERDICT_LABELS

        assert set(self._playwright_labels()) == set(VERDICT_LABELS.values()), (
            "smoke.spec.js VERDICT_LABELS does not match the strings the "
            "UI renders — the e2e verdict assertion would pass or fail "
            "for the wrong reason")

    def test_every_real_verdict_constant_is_covered(self):
        """No verdict value may fall through to a bare, unhedged word."""
        from backend.pipeline.aggregate import (
            VERDICT_INCONCLUSIVE,
            VERDICT_LIKELY_AUTHENTIC,
            VERDICT_MANIPULATED,
        )
        from backend.report import VERDICT_COLORS, VERDICT_LABELS

        real = {VERDICT_LIKELY_AUTHENTIC, VERDICT_INCONCLUSIVE,
                VERDICT_MANIPULATED}
        assert set(VERDICT_LABELS) == real
        assert set(VERDICT_COLORS) == real
        # and the UI must know all of them too
        assert set(self._ui_labels()) == real
        for value, label in VERDICT_LABELS.items():
            assert label, f"verdict {value!r} has an empty display label"


# --------------------------------------------------------------------------- #
# plan test T2: "PDF ... contains verdict text, >= 1 image, no blank pages"
# --------------------------------------------------------------------------- #
class TestVisualEvidence:
    def test_report_contains_at_least_one_image(self, reader):
        """T2's >= 1 image: the frame-score chart is a real XObject."""
        images = [im for page in reader.pages for im in page.images]
        assert len(images) >= 1, "PDF must embed at least one image"
        assert len(images[0].data) > 0, "image XObject must carry bytes"

    def test_chart_is_absent_only_when_there_are_no_scores(self, tmp_path):
        """No scores -> no chart, but the report still builds (never a
        fabricated empty chart)."""
        result = make_result()
        result["frame_scores"] = []
        result["suspicious_frames"] = []
        out = build_report(result, META, tmp_path / "noscores.pdf")
        reader = PdfReader(str(out))
        images = [im for page in reader.pages for im in page.images]
        assert images == []
        assert "Inconclusive" in all_text(reader)

    def test_no_blank_pages(self, reader):
        """Every page must carry text or an image — nothing empty."""
        for i, page in enumerate(reader.pages):
            has_text = bool((page.extract_text() or "").strip())
            has_image = len(list(page.images)) > 0
            assert has_text or has_image, f"page {i + 1} is blank"

    def test_chart_renders_for_extreme_scores(self, tmp_path):
        """All-high and all-low score arrays must not crash the drawing."""
        for fill in (0.95, 0.05):
            result = make_result(n_frames=12, n_flagged=0)
            result["frame_scores"] = [fill] * 12
            out = build_report(result, META, tmp_path / f"c{fill}.pdf")
            assert PdfReader(str(out)).pages

    def test_thresholds_are_drawn_over_the_bars(self):
        """Plan T2's image must actually communicate the thresholds.

        The chart originally drew its 0.40/0.70 threshold lines BEFORE
        the bars. A video scoring near 1.0 then painted solid bars over
        the whole plot and hid the lines and their labels completely —
        so the report showed a verdict while hiding the thresholds it
        was based on. No test caught it; eyeballing the PDF did
        (evidence/phases/P1.7/pdf-review/).

        This pins the fix at pixel level: with every score above the
        high threshold, the row the high threshold sits on must contain
        white pixels (the dashes/label plate drawn on top of the bar).

        COUNTING RULE — inside BAR INTERIORS ONLY, not the whole row.
        Two things would otherwise let this pass against the buggy code:
          * the margins outside the plot are always white (the original
            bug in this test), and
          * the chart now leaves a gap between bars so frames stay
            individually visible — those gaps are white background too.
        So the scan is restricted to the x-range each bar actually
        covers, where only a line drawn ON TOP can be white.
        """
        from io import BytesIO

        from PIL import Image

        from backend.report import _score_chart

        result = make_result(n_frames=30, n_flagged=0)
        result["frame_scores"] = [0.98] * 30      # every bar is tall + red
        result["thresholds"] = {"low": 0.4, "high": 0.7, "provisional": True}

        buf = _score_chart(result)
        assert buf is not None, "chart must be produced"
        img = Image.open(BytesIO(buf.getvalue())).convert("RGB")

        # mirror the chart's own geometry (see _score_chart): the test
        # must not silently keep testing yesterday's layout
        n = 30
        pad_l, pad_r, W = 56, 16, 1000
        plot_w = W - pad_l - pad_r
        bar_w = max(1, plot_w // n)
        gap = min(max(1, bar_w // 4), max(0, bar_w - 1))
        interior = []
        for i in range(n):
            x0 = pad_l + i * bar_w
            if x0 >= W - pad_r:
                break
            interior.extend(range(x0, min(x0 + bar_w - gap, W - pad_r)))
        assert interior, "no bar interiors to inspect"
        # sanity: the gaps really are excluded (otherwise this test is
        # back to counting background white and cannot fail)
        assert len(interior) < plot_w

        # y of the high threshold: pad_t=34, plot_h = 320-34-44 = 242
        y_high = 34 + 242 - int(0.7 * 242)
        white_high = sum(1 for x in interior
                         if img.getpixel((x, y_high)) == (255, 255, 255))
        # dashed line: ~6 of every 12 px are white, across the plot
        assert white_high > 30, (
            f"high-threshold row has only {white_high} white px INSIDE the "
            "bars — the line is hidden behind them (drawn before them "
            "again?)"
        )

        y_low = 34 + 242 - int(0.4 * 242)
        white_low = sum(1 for x in interior
                        if img.getpixel((x, y_low)) == (255, 255, 255))
        assert white_low > 30, (
            f"low-threshold row has only {white_low} white px INSIDE the "
            "bars — hidden behind them"
        )

    def test_every_scored_frame_gets_its_own_bar(self):
        """The chart must not merge frames into one solid block.

        With gap=1 the 27 bars of a near-1.0 video fused into a single
        red rectangle: you could not see that there were 27 frames, and
        the 0.5/1.0 gridlines drawn underneath vanished behind the red.
        Found by zooming into the rendered page
        (evidence/phases/P1.7/pdf-review/zoom-chart.png).

        Between two adjacent bars, at a row inside the bars, there must
        be background — i.e. the frames are separately drawn.
        """
        from io import BytesIO

        from PIL import Image

        from backend.report import _score_chart

        n = 27
        result = make_result(n_frames=n, n_flagged=0)
        result["frame_scores"] = [0.98] * n
        result["thresholds"] = {"low": 0.4, "high": 0.7, "provisional": True}

        img = Image.open(BytesIO(_score_chart(result).getvalue())).convert("RGB")

        pad_l, pad_r, W = 56, 16, 1000
        plot_w = W - pad_l - pad_r
        bar_w = max(1, plot_w // n)
        gap = min(max(1, bar_w // 4), max(0, bar_w - 1))
        assert gap >= 1, "bars must be separated by at least one pixel"

        # a row well inside the bars, below the threshold lines
        y = 34 + 242 - int(0.9 * 242)
        gaps_seen = 0
        for i in range(n - 1):
            x_gap = pad_l + (i + 1) * bar_w - 1     # last px of the gap
            if x_gap >= W - pad_r:
                break
            if img.getpixel((x_gap, y)) != (255, 255, 255):
                continue
            gaps_seen += 1
        assert gaps_seen >= n - 2, (
            f"only {gaps_seen}/{n - 1} bar boundaries are separated — "
            "the chart is drawing a solid block, not one bar per frame"
        )


# --------------------------------------------------------------------------- #
# edge cases
# --------------------------------------------------------------------------- #
class TestEdgeCases:
    def test_no_flagged_frames_still_renders(self, tmp_path):
        result = make_result(n_flagged=0)
        out = build_report(result, META, tmp_path / "none.pdf")
        text = all_text(PdfReader(str(out)))
        assert "no frame crossed a flag condition" in text
        assert "Inconclusive" in text

    def test_missing_meta_does_not_crash(self, tmp_path):
        out = build_report(make_result(), {}, tmp_path / "meta.pdf")
        text = all_text(PdfReader(str(out)))
        assert "—" in text or "-" in text      # placeholders render
        assert "Inconclusive" in text

    def test_manipulated_verdict_renders(self, tmp_path):
        result = make_result()
        result["verdict"] = "Manipulated"
        result["video_score"] = 0.8123
        out = build_report(result, META, tmp_path / "man.pdf")
        text = all_text(PdfReader(str(out)))
        assert "Manipulated" in text
        assert "0.8123" in text

    def test_long_reason_text_paginates_not_clips(self, tmp_path):
        """A 400-char reason must not truncate the table silently."""
        result = make_result(n_flagged=1)
        result["suspicious_frames"][0]["reason"] = "because " * 50
        out = build_report(result, META, tmp_path / "long.pdf")
        reader = PdfReader(str(out))
        assert len(reader.pages) >= 1
        assert "because" in all_text(reader)

    def test_output_parent_dirs_are_created(self, tmp_path):
        out = tmp_path / "nested" / "deeper" / "r.pdf"
        build_report(make_result(), META, out)
        assert out.exists()
