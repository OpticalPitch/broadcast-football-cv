"""The light report printed to PDF by headless Chrome (B8).

The page sets its own size (``@page { size: A4 landscape; margin: 0 }``), so Chrome
prints it as laid out. Chrome comes from ``CHROME_BIN``, else the macOS default; without
one the PDF is skipped and the HTML stays the report.

Every ``.page`` is a fixed A4 box that clips what does not fit, on screen and in print
alike, so ``find_overflow`` measures the screen layout of the same page in headless
Chrome: anything reaching past a page's edge would be cut from the print.
"""

from __future__ import annotations

import html as html_text
import json
import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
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


# Rendered overflow ---------------------------------------------------------------

OVERFLOW_MARKER = "bfcv-overflow"
MM_PER_PX = 25.4 / 96

# Appended before </body>: once the fonts are in, every element of a .page that reaches
# more than 0.5 px past the page's border box, outermost only (an element whose parent
# already reaches past is not listed again), as JSON in a <pre id="bfcv-overflow">. An
# element is first cut to every ancestor below the page that clips (overflow other than
# visible, as every inline svg does): what such an ancestor hides is not cut by the page.
# Inside .page-body the bottom limit is the body's own bottom: below it, content would
# be painted over the page footer (.page-body shrinks, min-height: 0), still unreadable.
OVERFLOW_SCRIPT = (
    """<script>
document.fonts.ready.then(() => {
  const out = [], over = new Set();
  document.querySelectorAll('.page').forEach((page, i) => {
    const p = page.getBoundingClientRect();
    const pageBody = page.querySelector('.page-body');
    const bodyBottom = pageBody ? pageBody.getBoundingClientRect().bottom : p.bottom;
    const clips = new Map([[page, {bottom: Infinity, right: Infinity}]]);
    const clipOf = el => {
      if (clips.has(el)) return clips.get(el);
      const up = clipOf(el.parentElement), cs = getComputedStyle(el);
      let c = up;
      if (cs.overflowX !== 'visible' || cs.overflowY !== 'visible') {
        const r = el.getBoundingClientRect();
        c = {bottom: Math.min(up.bottom, r.bottom), right: Math.min(up.right, r.right)};
      }
      clips.set(el, c);
      return c;
    };
    page.querySelectorAll('*').forEach(el => {
      const r = el.getBoundingClientRect();
      if (r.width === 0 && r.height === 0) return;
      const c = clipOf(el.parentElement);
      const limit = pageBody && pageBody !== el && pageBody.contains(el) ? bodyBottom : p.bottom;
      const bottom = Math.min(r.bottom, c.bottom) - limit;
      const right = Math.min(r.right, c.right) - p.right;
      if (bottom <= 0.5 && right <= 0.5) return;
      over.add(el);
      if (over.has(el.parentElement)) return;
      const cls = el.getAttribute('class') || '';
      out.push({page: i + 1,
                element: [el.tagName.toLowerCase(), ...cls.split(/\\s+/).filter(Boolean)].join('.'),
                text: (el.textContent || '').replace(/\\s+/g, ' ').trim().slice(0, 60),
                bottom_px: Math.max(bottom, 0), right_px: Math.max(right, 0)});
    });
  });
  const m = document.createElement('pre');
  m.id = '"""
    + OVERFLOW_MARKER
    + """';
  m.textContent = JSON.stringify(out);
  document.body.appendChild(m);
});
</script>"""
)


@dataclass(frozen=True)
class Overflow:
    """An element cut from print: its page (from 1), ``tag.class``, the start of its
    text, and how far it reaches past the page's bottom and right edge."""

    page: int
    element: str
    text: str
    bottom_mm: float
    right_mm: float

    def describe(self) -> str:
        edge, mm = ("bottom", self.bottom_mm) if self.bottom_mm >= self.right_mm else (
            "right", self.right_mm)  # fmt: skip
        return f"page {self.page}: {self.element} {self.text!r} {mm:.1f} mm past the {edge}"


def overflow_command(chrome: Path, html: Path) -> list[str]:
    """The headless Chrome call that dumps ``html``'s DOM after its scripts ran."""
    return [
        str(chrome),
        "--headless=new",
        "--disable-gpu",
        "--dump-dom",
        "--virtual-time-budget=5000",
        html.resolve().as_uri(),
    ]


def parse_overflow(dom: str) -> list[Overflow] | None:
    """The overflowing elements the measuring script wrote into ``dom``; None without
    its marker or with a marker that does not read as JSON (not checked)."""
    m = re.search(rf'<pre id="{OVERFLOW_MARKER}">(.*?)</pre>', dom, flags=re.S)
    if m is None:
        return None
    try:
        rows = json.loads(html_text.unescape(m.group(1)))
        return [
            Overflow(int(r["page"]), str(r["element"]), str(r["text"]),
                     float(r["bottom_px"]) * MM_PER_PX, float(r["right_px"]) * MM_PER_PX)
            for r in rows
        ]  # fmt: skip
    except (ValueError, KeyError, TypeError):
        return None


def find_overflow(html: Path, chrome: Path | None) -> list[Overflow] | None:
    """What headless Chrome would cut from the printed pages of ``html``; None when not
    checked (no Chrome, or Chrome failed). The page is measured as a copy next to it, so
    its relative links resolve; the copy is always removed."""
    if chrome is None:
        return None
    page = html.read_text(encoding="utf-8")
    at = page.rfind("</body>")
    page = page + OVERFLOW_SCRIPT if at < 0 else page[:at] + OVERFLOW_SCRIPT + page[at:]
    copy = html.with_name(f".{html.stem}.overflow.html")
    copy.write_text(page, encoding="utf-8")
    try:
        done = subprocess.run(overflow_command(chrome, copy), capture_output=True, text=True,
                              timeout=TIMEOUT_S, check=False)  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return None
    finally:
        copy.unlink(missing_ok=True)
    return parse_overflow(done.stdout) if done.returncode == 0 else None


def print_check_text(found: list[Overflow] | None, chrome: Path | None) -> str:
    """What the overflow check said, for run cards: ``ok`` when nothing is cut off, else
    why it did not run. The caller raises on a non-empty ``found``."""
    if found is not None:
        return "ok"
    return "skipped (no Chrome)" if chrome is None else "skipped (Chrome failed)"


def overflow_message(name: str, found: list[Overflow], most: int = 10) -> str:
    """The error for content cut from print: up to ``most`` elements, then a count."""
    lines = [o.describe() for o in found[:most]]
    if len(found) > most:
        lines.append(f"... and {len(found) - most} more")
    return f"{name}: content cut off in print: " + "; ".join(lines)
