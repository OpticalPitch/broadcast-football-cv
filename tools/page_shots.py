"""Screenshots of a rendered report, one PNG per page, for review (B8; not product code).

    uv run python tools/page_shots.py outputs/<run>/report.html outputs/<run>/review/dark

Uses headless Chrome (``CHROME_BIN`` or the macOS default). A page is 297 x 210 mm with
12 mm between pages on screen, at 96 dpi times SCALE.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

MM = 96 / 25.4
PAGE_W, PAGE_H, GAP = round(297 * MM), 210 * MM, 12 * MM
SCALE = 2  # device pixels per CSS pixel, as a retina screen


def main(html: Path, prefix: Path) -> None:
    chrome = os.environ.get(
        "CHROME_BIN", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    )
    n = html.read_text().count('<section class="page')
    height = int(n * (PAGE_H + GAP)) + 20
    with tempfile.TemporaryDirectory() as tmp:
        shot = Path(tmp) / "all.png"
        subprocess.run(
            [chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars",
             f"--force-device-scale-factor={SCALE}", f"--window-size={PAGE_W},{height}",
             f"--screenshot={shot}", html.resolve().as_uri()],
            check=True, capture_output=True,
        )  # fmt: skip
        image = cv2.imread(str(shot))
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        top = round(i * (PAGE_H + GAP) * SCALE)
        page = image[top : top + round(PAGE_H * SCALE), : PAGE_W * SCALE]
        cv2.imwrite(f"{prefix}_{i + 1:02d}.png", page)
    print(f"{n} pages -> {prefix}_NN.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
