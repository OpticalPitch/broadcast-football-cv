"""B8: printing the light report to PDF with headless Chrome (bfcv.render.pdf)."""

from __future__ import annotations

from pathlib import Path

from bfcv.render.pdf import chrome_binary, pdf_command, print_pdf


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
