"""The light report printed to PDF by headless Chrome (B8).

The page sets its own size (``@page { size: A4 landscape; margin: 0 }``), so Chrome
prints it as laid out. Chrome comes from ``CHROME_BIN``, else the macOS default; without
one the PDF is skipped and the HTML stays the report.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

MAC_CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
TIMEOUT_S = 180


def chrome_binary(
    env: Mapping[str, str] = os.environ, default: Path | None = MAC_CHROME
) -> Path | None:
    """The Chrome or Chromium binary: ``CHROME_BIN`` if set, else ``default``; None if
    the chosen path is not an executable file."""
    path = Path(env["CHROME_BIN"]) if env.get("CHROME_BIN") else default
    if path is None or not path.is_file() or not os.access(path, os.X_OK):
        return None
    return path


def pdf_command(chrome: Path, html: Path, pdf: Path) -> list[str]:
    """The headless Chrome call that prints ``html`` to ``pdf``."""
    return [
        str(chrome),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf}",
        "--virtual-time-budget=5000",
        html.resolve().as_uri(),
    ]


def print_pdf(html: Path, pdf: Path, chrome: Path | None) -> bool:
    """Print ``html`` to ``pdf``; False (and no file, not even an earlier one) without
    Chrome or when it fails."""
    pdf.unlink(missing_ok=True)
    if chrome is None:
        return False
    try:
        done = subprocess.run(
            pdf_command(chrome, html, pdf), capture_output=True, timeout=TIMEOUT_S, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if done.returncode != 0 or not pdf.is_file():
        pdf.unlink(missing_ok=True)
        return False
    return True
