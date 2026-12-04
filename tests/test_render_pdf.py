"""B8: printing the light report to PDF with headless Chrome (bfcv.render.pdf)."""

from __future__ import annotations

from pathlib import Path

import pytest

from bfcv.render.pdf import chrome_binary, find_overflow, parse_overflow, pdf_command, print_pdf

CHROME = chrome_binary()
needs_chrome = pytest.mark.skipif(CHROME is None, reason="no Chrome; set CHROME_BIN")
PAGE = (
    "<html><head><style>body{margin:0}"
    ".page{width:297mm;height:210mm;overflow:hidden;}</style></head>"
    '<body><section class="page">BODY</section></body></html>'
)


def test_chrome_from_env_wins(tmp_path: Path) -> None:
    fake = tmp_path / "chrome"
    fake.write_text("")
    fake.chmod(0o755)
    assert chrome_binary({"CHROME_BIN": str(fake)}) == fake


def test_a_chrome_bin_that_does_not_exist_is_no_chrome(tmp_path: Path) -> None:
    assert chrome_binary({"CHROME_BIN": str(tmp_path / "missing")}, default=None) is None


def test_no_chrome_means_no_pdf_and_no_error(tmp_path: Path) -> None:
    html = tmp_path / "r.html"
    html.write_text("<html></html>")
    assert print_pdf(html, tmp_path / "r.pdf", None) is False
    assert not (tmp_path / "r.pdf").exists()


def test_a_failing_chrome_gives_no_pdf_and_no_error(tmp_path: Path) -> None:
    html = tmp_path / "r.html"
    html.write_text("<html></html>")
    broken = tmp_path / "chrome"
    broken.write_text("#!/bin/sh\nexit 3\n")
    broken.chmod(0o755)
    assert print_pdf(html, tmp_path / "r.pdf", broken) is False


def test_pdf_command_prints_without_header_and_footer(tmp_path: Path) -> None:
    cmd = pdf_command(Path("/x/chrome"), tmp_path / "r.html", tmp_path / "r.pdf")
    assert cmd[0] == "/x/chrome" and "--headless=new" in cmd
    assert "--no-pdf-header-footer" in cmd and f"--print-to-pdf={tmp_path / 'r.pdf'}" in cmd
    assert cmd[-1].startswith("file://")


def test_a_skipped_pdf_leaves_no_stale_pdf_behind(tmp_path: Path) -> None:
    html = tmp_path / "r.html"
    html.write_text("<html></html>")
    stale = tmp_path / "r.pdf"
    stale.write_bytes(b"%PDF from an earlier render")
    assert print_pdf(html, stale, None) is False and not stale.exists()


# Rendered overflow ----------------------------------------------------------------


def test_parse_overflow_reads_the_marker() -> None:
    dom = (
        '<html><body><pre id="bfcv-overflow">[{"page": 2, "element": "div.clip", '
        '"text": "From the left", "bottom_px": 47.0, "right_px": 0}]</pre></body></html>'
    )
    [o] = parse_overflow(dom)
    assert (o.page, o.element, o.text) == (2, "div.clip", "From the left")
    assert o.bottom_mm == pytest.approx(47.0 * 25.4 / 96) and o.right_mm == 0
    assert "page 2" in o.describe() and "div.clip" in o.describe()
    assert "past the bottom" in o.describe()


def test_parse_overflow_unescapes_the_dumped_text() -> None:
    dom = (
        '<pre id="bfcv-overflow">[{"page": 1, "element": "td", "text": "A &amp; B &lt;2&gt;", '
        '"bottom_px": 0, "right_px": 9.6}]</pre>'
    )
    [o] = parse_overflow(dom)
    assert o.text == "A & B <2>" and "past the right" in o.describe()


def test_parse_overflow_empty_list_means_it_fits() -> None:
    assert parse_overflow('<pre id="bfcv-overflow">[]</pre>') == []


def test_parse_overflow_without_marker_means_not_checked() -> None:
    assert parse_overflow("<html><body></body></html>") is None
    assert parse_overflow('<pre id="bfcv-overflow">not json</pre>') is None


def test_no_chrome_means_not_checked(tmp_path: Path) -> None:
    html = tmp_path / "r.html"
    html.write_text("<html></html>")
    assert find_overflow(html, None) is None


def test_a_failing_chrome_means_not_checked_and_leaves_no_copy(tmp_path: Path) -> None:
    html = tmp_path / "r.html"
    html.write_text("<html><body></body></html>")
    broken = tmp_path / "chrome"
    broken.write_text("#!/bin/sh\nexit 3\n")
    broken.chmod(0o755)
    assert find_overflow(html, broken) is None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["chrome", "r.html"]


@needs_chrome
def test_a_block_taller_than_the_page_is_reported_once(tmp_path: Path) -> None:
    html = tmp_path / "r.html"
    rows = "<tr><td>row</td></tr>" * 400
    html.write_text(PAGE.replace("BODY", f'<table class="grid">{rows}</table>'))
    found = find_overflow(html, CHROME)
    assert found is not None and len(found) == 1  # the table, not every row
    assert found[0].page == 1 and found[0].element == "table.grid"
    assert found[0].bottom_mm > 0


@needs_chrome
def test_a_page_that_fits_reports_nothing(tmp_path: Path) -> None:
    html = tmp_path / "r.html"
    html.write_text(PAGE.replace("BODY", '<div style="height:210mm">flush</div>'))
    assert find_overflow(html, CHROME) == []


@needs_chrome
def test_drawing_an_svg_clips_itself_is_not_cut_by_the_page(tmp_path: Path) -> None:
    # The pilot report's top views draw markers outside their viewBox; the svg clips
    # them, so nothing reaches past the page (seen on all three real reports).
    svg = (
        '<div style="height:150mm"></div><svg viewBox="0 0 74 43" style="width:60mm">'
        '<g class="markers"><circle cx="10" cy="200" r="1"/></g></svg>'
    )
    html = tmp_path / "r.html"
    html.write_text(PAGE.replace("BODY", svg))
    assert find_overflow(html, CHROME) == []


@needs_chrome
def test_an_svg_that_itself_reaches_past_the_page_is_reported(tmp_path: Path) -> None:
    svg = (
        '<div style="height:190mm"></div><svg class="topview" viewBox="0 0 74 43" '
        'style="width:100mm"><rect width="74" height="43"/></svg>'
    )
    html = tmp_path / "r.html"
    html.write_text(PAGE.replace("BODY", svg))
    [o] = find_overflow(html, CHROME)
    assert o.element == "svg.topview" and o.bottom_mm > 0


@needs_chrome
def test_content_drawn_over_the_footer_is_reported(tmp_path: Path) -> None:
    # Review finding: .page-body (flex: 1; min-height: 0) shrinks and its content is
    # painted over .page-foot, still inside the page; rows there are unreadable in print.
    page = (
        "<html><head><style>body{margin:0}"
        ".page{width:297mm;height:210mm;overflow:hidden;display:flex;"
        "flex-direction:column;padding:13mm 16mm 11mm;box-sizing:border-box}"
        ".page-body{flex:1;min-height:0}.page-foot{height:8mm}</style></head><body>"
        '<section class="page"><div class="page-head" style="height:10mm">head</div>'
        '<div class="page-body"><div class="filler" style="height:175mm">rows</div></div>'
        '<div class="page-foot">foot</div></section></body></html>'
    )
    html = tmp_path / "r.html"
    html.write_text(page)
    [o] = find_overflow(html, CHROME)
    assert o.element == "div.filler" and o.bottom_mm > 0


@needs_chrome
def test_a_generated_pilot_report_fits_its_pages(tmp_path: Path) -> None:
    # Every report-path test mocks find_overflow; the svg false positive came from the
    # report's top views, so one real report goes through Chrome.
    import json

    from test_pilot_report import _report_doc

    from bfcv.pilot.report import write_report_html
    from bfcv.render.report import doc_from_json

    _report_doc(tmp_path)
    write_report_html(doc_from_json(json.loads((tmp_path / "report_doc.json").read_text())),
                      tmp_path)  # fmt: skip
    assert find_overflow(tmp_path / "report_print.html", CHROME) == []
