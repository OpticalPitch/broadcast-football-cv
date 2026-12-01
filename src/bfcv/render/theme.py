"""The OpticalPitch brand for rendered pages (B8; docs/specs/2026-12-01-report-and-demo-design.md).

Brand tokens from the website (``opticalpitch-frontend``, ``src/styles/main.css``): ink
``#100f16``, paper ``#f2f2f2``, accent green ``#067f38`` (box control only). Team colours
are the owner's exception (2026-12-01): Okabe-Ito amber and sky blue, darker partners on
light. Saira and Manrope (SIL OFL 1.1, ``assets/OFL-*.txt``) are embedded as base64, so a
page needs no request to anywhere.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from importlib import resources

INK = "#100f16"
PAPER = "#f2f2f2"
ACCENT = "#067f38"


@dataclass(frozen=True)
class Theme:
    """Colours of one theme. ``muted``, ``hairline`` and ``grid`` are the text colour at
    reduced opacity; ``team`` maps ``A`` and ``B`` to their colours; ``logo`` is the logo
    file in ``assets/`` (its wordmark takes ``text``); ``band_opacity`` the green's opacity
    for the weakest and the strongest box-control band."""

    name: str
    background: str
    text: str
    muted: str
    hairline: str
    grid: str
    accent: str
    team: Mapping[str, str]
    ball: str
    logo: str
    band_opacity: tuple[float, float]


DARK = Theme(
    name="dark",
    background=INK,
    text=PAPER,
    muted="rgba(242, 242, 242, 0.62)",
    hairline="rgba(242, 242, 242, 0.14)",
    grid="rgba(242, 242, 242, 0.05)",
    accent=ACCENT,
    team={"A": "#E69F00", "B": "#56B4E9"},
    ball=PAPER,
    logo="logo-color.svg",
    band_opacity=(0.55, 0.95),
)
LIGHT = Theme(
    name="light",
    background="#ffffff",
    text=INK,
    muted="rgba(16, 15, 22, 0.62)",
    hairline="rgba(16, 15, 22, 0.16)",
    grid="rgba(16, 15, 22, 0.035)",
    accent=ACCENT,
    team={"A": "#B86E00", "B": "#0072B2"},
    ball=INK,
    logo="logo-color.svg",
    band_opacity=(0.38, 0.8),
)


def _asset(name: str) -> bytes:
    return resources.files("bfcv.render").joinpath("assets", name).read_bytes()


@cache
def font_css() -> str:
    """The two ``@font-face`` rules, fonts as base64 woff2."""
    faces = (
        ("Saira", "saira-latin-wdth-normal.woff2", "100 900", "50% 125%"),
        ("Manrope", "manrope-latin-wght-normal.woff2", "200 800", "100%"),
    )
    out = []
    for family, file, weight, stretch in faces:
        data = base64.b64encode(_asset(file)).decode("ascii")
        out.append(
            f'@font-face{{font-family:"{family}";font-style:normal;font-display:block;'
            f"font-weight:{weight};font-stretch:{stretch};"
            f'src:url(data:font/woff2;base64,{data}) format("woff2");}}'
        )
    return "\n".join(out)


def logo_svg(theme: Theme) -> str:
    """The logo as inline SVG: no namespace attributes, no fixed size, the wordmark in
    the theme's text colour, the pitch mark in green."""
    svg = _asset(theme.logo).decode("utf-8").strip()
    svg = re.sub(r'\s+xmlns(:\w+)?="[^"]*"', "", svg)
    svg = re.sub(r'\s(width|height)="[^"]*"', "", svg, count=2)
    svg = svg.replace('fill="#f2f2f2"', f'fill="{theme.text}"')
    return svg.replace("<svg", '<svg class="logo" role="img" aria-label="OpticalPitch"', 1)


def base_css(theme: Theme) -> str:
    """Custom properties of the theme, type scale and the shared blocks (eyebrow, big
    number, stat row, hairline rule, note, page footer), and A4 landscape print pages."""
    return f"""
:root {{
  --bg: {theme.background}; --text: {theme.text}; --muted: {theme.muted};
  --hairline: {theme.hairline}; --grid: {theme.grid}; --accent: {theme.accent};
  --team-a: {theme.team["A"]}; --team-b: {theme.team["B"]}; --ball: {theme.ball};
}}
@page {{ size: A4 landscape; margin: 0; }}
* {{ box-sizing: border-box; }}
html {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
body {{ margin: 0; background: var(--bg); color: var(--text);
  font-family: "Manrope", system-ui, sans-serif; font-size: 15px; line-height: 1.5;
  -webkit-font-smoothing: antialiased; }}
h1, h2, h3, .display {{ font-family: "Saira", system-ui, sans-serif; font-weight: 300;
  letter-spacing: -0.01em; line-height: 1.05; margin: 0; }}
.eyebrow {{ font-family: "Saira", sans-serif; font-stretch: 112%; font-weight: 500;
  font-size: 11px; letter-spacing: 0.22em; text-transform: uppercase; color: var(--muted); }}
.muted {{ color: var(--muted); }}
.num {{ font-family: "Saira", sans-serif; font-weight: 300; font-variant-numeric: tabular-nums;
  line-height: 1; }}
.rule {{ border: 0; border-top: 1px solid var(--hairline); margin: 0; }}
.logo {{ height: 22px; width: auto; display: block; }}
.team-a {{ color: var(--team-a); }} .team-b {{ color: var(--team-b); }}
.chip {{ display: inline-flex; align-items: center; gap: 8px; padding: 3px 12px;
  border: 1px solid var(--hairline); border-radius: 999px; font-family: "Saira", sans-serif;
  font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase; }}
.dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
.stat {{ padding: 14px 0; border-top: 1px solid var(--hairline); }}
.stat .num {{ font-size: 40px; }}
.stat .label {{ font-size: 13px; color: var(--muted); margin-top: 6px; }}
.note {{ font-size: 12.5px; color: var(--muted); border-top: 1px solid var(--hairline);
  padding-top: 12px; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 12px;
  color: var(--muted); }}
.legend span {{ display: inline-flex; align-items: center; gap: 7px; }}
"""
