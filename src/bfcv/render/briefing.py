"""The opponent corner briefing as one HTML document of A4 landscape pages (light theme
for print), in the pilot report's style (``bfcv.render.report``).

Pages: the summary (matches, coverage and the findings per corner side), the starting
shapes per side (top views at the kick), the analyst's clips, the corner inventory and the
definitions. Clips are linked relative to the briefing's folder, stills are embedded.
"""

from __future__ import annotations

import base64
import html
from collections.abc import Sequence
from pathlib import Path

from bfcv.pilot.briefing import (
    SIDES,
    UNKNOWN,
    Briefing,
    Corner,
    Finding,
    SideSummary,
    relative_link,
)
from bfcv.render.report import REPORT_CSS
from bfcv.render.theme import Theme, base_css, font_css, logo_svg
from bfcv.render.topview import box_view_svg

e = html.escape

SHAPES_PER_PAGE = 8
# What fits on one A4 page (.page clips the rest): rows wrap to two lines.
INVENTORY_ROWS_PER_PAGE = 9
CLIPS_PER_PAGE = 3
EMPTY_LIST = (
    '<div class="missing">No corner by either team in this list: check the kick list.</div>'
)
SIDE_HEADINGS = {"left": "From the left", "right": "From the right", UNKNOWN: "Side unknown"}

BRIEFING_CSS = """
table.grid { width: 100%; border-collapse: collapse; font-size: 11.5px; margin-top: 3mm; }
table.grid th { font-family: "Saira", sans-serif; font-weight: 500; font-size: 9.5px;
  letter-spacing: 0.16em; text-transform: uppercase; color: var(--muted); text-align: left;
  padding: 0 2mm 1.5mm 0; border-bottom: 1px solid var(--hairline); vertical-align: bottom; }
table.grid td { padding: 1.2mm 2mm 1.2mm 0; border-bottom: 1px solid var(--hairline);
  vertical-align: top; font-variant-numeric: tabular-nums; }
table.grid td.k { color: var(--muted); white-space: nowrap; }
table.grid td.n { white-space: nowrap; }
.small { font-size: 9.5px; color: var(--muted); }
.flag { display: inline-block; font-size: 9px; letter-spacing: 0.08em; text-transform: uppercase;
  padding: 0 1.4mm; border: 1px solid var(--hairline); border-radius: 1mm; color: var(--muted); }
.flag.cross { border-color: var(--accent); color: var(--accent); }
.missing { color: #b00020; }
.shapes { display: grid; grid-template-columns: repeat(4, 1fr); gap: 5mm 6mm; margin-top: 2mm; }
.shapes svg { width: 100%; height: auto; display: block; }
.shapes .caption { margin-top: 1mm; line-height: 1.35; }
.shapes .none { border: 1px dashed var(--hairline); border-radius: 2mm; padding: 6mm 3mm;
  font-size: 10.5px; color: var(--muted); }
.clips { display: grid; gap: 4mm; margin-top: 2mm; }
.clip { display: grid; grid-template-columns: 62mm 1fr; gap: 6mm; align-items: start;
  border-top: 1px solid var(--hairline); padding-top: 3mm; }
.clip img { width: 100%; aspect-ratio: 16 / 9; object-fit: cover; border-radius: 2mm;
  display: block; }
.clip .noimg { aspect-ratio: 16 / 9; border: 1px dashed var(--hairline); border-radius: 2mm; }
.clip h3 { font-size: 17px; font-weight: 400; margin-bottom: 1mm; }
.clip a { color: var(--accent); }
.keys { margin-top: 2mm; font-size: 10.5px; display: flex; gap: 6mm; color: var(--muted); }
.keys span { display: inline-flex; align-items: center; gap: 1.5mm; }
.defs { columns: 2; column-gap: 12mm; margin-top: 4mm; font-size: 11.5px; }
.defs section { break-inside: avoid; margin-bottom: 3.5mm; }
.defs h3 { font-size: 15px; font-weight: 400; margin-bottom: 1mm; }
.defs p { margin: 0; color: var(--muted); }
"""


def _page(theme: Theme, b: Briefing, n: int, total: int, body: str) -> str:
    sources = ", ".join(m.report for m in b.matches)
    return (
        '<section class="page">'
        f'<header class="page-head">{logo_svg(theme)}<div class="meta">'
        f'<span class="eyebrow">{e(b.title)}</span>'
        f'<span class="counter">{n} / {total}</span></div></header>'
        f'<div class="page-body">{body}</div>'
        f'<footer class="page-foot"><span>From the pilot reports {e(sources)}; teams checked '
        "by an analyst.</span><span>A measurement aid, not validated statistics. "
        "opticalpitch.com</span></footer></section>"
    )


def _num(v: float, model: bool) -> str:
    return f"{100 * v:.0f}%" if model else f"{v:.0f}"


def _finding_cell(f: Finding) -> str:
    if not f.n:
        return f'<span class="small">no usable corner (n = 0 of {f.denominator})</span>'
    lines = "".join(
        f"<div>{', '.join(_num(v, f.model) for v in vals)} "
        f'<span class="small">{e(label)}</span></div>'
        for label, vals in f.values
    )
    span = "over " + str(len(f.values)) + " matches" if len(f.values) > 1 else "1 match only"
    return f'{lines}<div class="small">n = {f.n} of {f.denominator} usable; {span}</div>'


def _tag_cell(s: SideSummary) -> str:
    if not s.tags:
        return '<span class="small">no analyst tags</span>'
    out = []
    for t in s.tags:
        cls = "flag cross" if t.span == "across matches" else "flag"
        where = f"{len(t.matches)} matches" if len(t.matches) > 1 else e(t.matches[0])
        out.append(
            f"<div>{e(t.tag)}: {t.count} of {t.denominator} "
            f'<span class="{cls}">{e(t.span)}</span> <span class="small">{where}</span></div>'
        )
    return "".join(out)


def _summary(theme: Theme, b: Briefing) -> str:
    opp = b.opponent_corners
    head = (
        f'<p class="eyebrow">Opponent corner briefing</p><h1 class="title">{e(b.title)}</h1>'
        f'<p class="subheading">{e(b.opponent)} taking corners in {len(b.matches)} '
        f"match{'es' if len(b.matches) > 1 else ''}: {len(opp)} {e(b.count_label)}, "
        f"{sum(c.usable for c in opp)} with a usable setup. Left and right as {e(b.opponent)} "
        "sees it, facing the goal it attacks.</p>"
    )
    rows = "".join(
        f"<tr><td>{e(m.label)}<div class='small'>match {e(m.match)}, report {e(m.report)}"
        f"</div></td><td>{e(m.opponent)}</td><td>{m.recorded}</td><td>{m.reported}</td>"
        f"<td>{m.usable}</td><td>{m.other_team}</td><td>{m.unknown_taker}</td>"
        f"<td>{'confirmed complete' if m.complete else 'not verified'}"
        f"{EMPTY_LIST if m.empty else ''}"
        f"{'<div class=small>' + e(m.note) + '</div>' if m.note else ''}</td></tr>"
        for m in b.matches
    )
    matches = (
        '<table class="grid"><tr><th>Match</th><th>Opponent label</th>'
        f"<th>{e(b.count_label.capitalize())}</th><th>Reported</th><th>Usable</th>"
        "<th>By the other team</th><th>Taker unknown</th><th>Corner list</th></tr>"
        f"{rows}</table>"
    )
    return head + matches


def _side_summary(b: Briefing) -> str:
    """The findings by corner side, on a page of their own: with the match table they
    overflow the A4 page."""
    head = (
        '<p class="eyebrow">Summary</p><h2 class="heading">Findings by side</h2>'
        f'<p class="subheading">{e(b.opponent)}\'s {e(b.count_label)} by the side taken from, '
        f"as {e(b.opponent)} sees it.</p>"
    )
    sides = b.sides
    cells = lambda fn: "".join(f"<td>{fn(s)}</td>" for s in sides)  # noqa: E731
    body = [
        f"<tr><td class='k'>{e(b.count_label.capitalize())}</td>{cells(lambda s: s.recorded)}</tr>",
        "<tr><td class='k'>Usable setups</td>"
        + cells(lambda s: f"{s.usable} of {s.recorded}")
        + "</tr>",
    ]
    for i, f in enumerate(sides[0].findings):
        body.append(
            f"<tr><td class='k'>{e(f.label)}</td>"
            + cells(lambda s, i=i: _finding_cell(s.findings[i]))
            + "</tr>"
        )
    side_table = (
        '<table class="grid"><tr><th></th>'
        + "".join(f"<th>{SIDE_HEADINGS[s.side]}</th>" for s in sides)
        + "</tr>"
        + "".join(body)
        + "</table>"
        '<p class="small" style="margin-top:2mm">Every finding counts the usable corners from '
        "that side. A finding from one match is a repeat within that match, not yet a pattern; "
        '"across matches" needs at least two corners from that side in each of two or more '
        "matches.</p>"
    )
    return head + side_table


def _tags_page(b: Briefing) -> str:
    """The analyst tags by side, on a page of their own: under the counts they overflow."""
    sides = b.sides
    return (
        '<p class="eyebrow">Summary</p><h2 class="heading">Analyst tags by side</h2>'
        '<p class="subheading">Tags the analyst confirmed on the clips, counted over the '
        "usable corners from each side.</p>"
        '<table class="grid"><tr>'
        + "".join(f"<th>{SIDE_HEADINGS[s.side]}</th>" for s in sides)
        + "</tr><tr>"
        + "".join(f"<td>{_tag_cell(s)}</td>" for s in sides)
        + "</tr></table>"
        '<p class="small" style="margin-top:2mm">"Across matches" needs at least two corners '
        "from that side in each of two or more matches; once in each reads as seen in those "
        "matches.</p>"
    )


def _shape_cell(theme: Theme, c: Corner) -> str:
    lines = [f"{e(c.match_label)} &middot; {e(c.when)}"]
    if c.attackers_box is not None:
        lines.append(
            f"{c.attackers_box} v {c.defenders_box} in the box, "
            f"{c.attackers_six} v {c.defenders_six} six-yard"
        )
    if c.tags:
        lines.append("Tags: " + e(", ".join(c.tags)))
    if not c.usable:
        lines.append(f'<span class="missing">Not usable: {e(c.usable_note)}</span>')
    caption = f'<p class="caption">{"<br>".join(lines)}</p>'
    if c.scene is None:
        why = "not reported" if c.status != "reported" else "no top view in the report"
        return f'<div><div class="none">No starting shape ({why}).</div>{caption}</div>'
    return f"<div>{box_view_svg(c.scene, theme, depth_m=30.0)}{caption}</div>"


def _keys(theme: Theme, opponent: str) -> str:
    a, b = theme.team["A"], theme.team["B"]
    return (
        '<div class="keys">'
        f'<span><svg width="11" height="11"><circle cx="5.5" cy="5.5" r="4.5" fill="{a}"/></svg>'
        f"{e(opponent)}</span>"
        f'<span><svg width="11" height="11"><circle cx="5.5" cy="5.5" r="4" fill="none" '
        f'stroke="{b}" stroke-width="1.6"/></svg>Defending team</span>'
        f'<span><svg width="11" height="11"><rect x="1.5" y="1.5" width="8" height="8" rx="1" '
        f'fill="none" stroke="{theme.text}" stroke-width="1.4"/></svg>Goalkeeper</span>'
        "<span>Goal at the top; positions at the kick, no ball position.</span></div>"
    )


def _chunks(items: Sequence, n: int) -> list[Sequence]:
    return [items[i : i + n] for i in range(0, len(items), n)] or [items]


def _shape_pages(theme: Theme, b: Briefing) -> list[str]:
    pages = []
    for side in (*SIDES, UNKNOWN):
        here = [c for c in b.opponent_corners if c.side == side]
        if not here:
            continue
        chunks = _chunks(here, SHAPES_PER_PAGE)
        for i, chunk in enumerate(chunks):
            more = f" ({i + 1} of {len(chunks)})" if len(chunks) > 1 else ""
            heading = (
                f"Corners {SIDE_HEADINGS[side].lower()}{more}"
                if side != UNKNOWN
                else f"Corners from an unknown side{more}"
            )
            usable = sum(c.usable for c in here)
            pages.append(
                f'<p class="eyebrow">Starting shapes</p><h2 class="heading">{heading}</h2>'
                f'<p class="subheading">{len(here)} {e(b.count_label)} by {e(b.opponent)}, '
                f"{usable} usable. Top view at the kick, {e(b.opponent)} attacking the goal at "
                "the top.</p>"
                f'<div class="shapes">{"".join(_shape_cell(theme, c) for c in chunk)}</div>'
                + _keys(theme, b.opponent)
            )
    return pages


def _still(path: Path | None) -> str:
    if path is None or not path.is_file():
        return '<div class="noimg"></div>'
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img alt="The kick" src="data:image/jpeg;base64,{data}">'


def _clip_link(c: Corner, out: Path) -> str:
    if c.clip is None:
        return '<span class="missing">No clip: the corner is not in the report.</span>'
    link = relative_link(c.clip, out)
    if not c.clip_exists:
        return f'<span class="missing">Clip missing: {e(link)}</span>'
    return f'<a href="{e(link)}">Open the clip</a> <span class="small">{e(link)}</span>'


def _clips_pages(b: Briefing, out: Path) -> list[str]:
    if not b.clips:
        return [
            (
                '<p class="eyebrow">Clips</p><h2 class="heading">Clips for the coach</h2>'
                '<p class="subheading">No clip selected by the analyst yet (corners.&lt;half&gt;/'
                "&lt;set_piece&gt;.clip in the briefing config). Every corner's clip is linked in "
                "the inventory.</p>"
            )
        ]
    items = []
    for i, c in enumerate(b.clips, start=1):
        side = f"from the {c.side}" if c.side != UNKNOWN else "side unknown"
        items.append(
            f'<div class="clip">{_still(c.still)}<div>'
            f"<h3>{i}. {e(c.match_label)}, {e(c.when)}, {side}</h3>"
            f"<p>{e(c.observation)}</p>"
            f'<p class="small">{e(c.key)}'
            f"{'' if c.usable else ' &middot; not usable for the counts: ' + e(c.usable_note)}"
            f"</p><p>{_clip_link(c, out)}</p></div></div>"
        )
    chunks = _chunks(items, CLIPS_PER_PAGE)
    return [
        '<p class="eyebrow">Clips</p><h2 class="heading">Clips for the coach'
        f"{f' ({i} of {len(chunks)})' if len(chunks) > 1 else ''}</h2>"
        f'<p class="subheading">{len(b.clips)} selected by the analyst; each runs from 3 s '
        "before the kick to 7 s after, and opens from this file's folder.</p>"
        f'<div class="clips">{"".join(chunk)}</div>'
        for i, chunk in enumerate(chunks, 1)
    ]


def _side_text(c: Corner) -> str:
    if c.side_source == "analyst":
        extra = "analyst"
        if c.derived_side not in (UNKNOWN, c.side):
            extra += f"; positions say {c.derived_side}"
        return f"{c.side} <span class='small'>({extra})</span>"
    if c.side_source == "positions":
        return f"{c.side} <span class='small'>(positions)</span>"
    return "unknown"


def _clip_cell(c: Corner, out: Path) -> str:
    if c.clip is None:
        return "<span class='small'>none</span>"
    link = relative_link(c.clip, out)
    if not c.clip_exists:
        return "<span class='missing'>missing</span>"
    return f'<a href="{e(link)}">clip</a>{" &#9733;" if c.selected else ""}'


def _inventory_row(c: Corner, out: Path) -> str:
    status = c.status if not c.status_note else f"{c.status}: {c.status_note}"
    usable = "yes" if c.usable else f"no <span class='small'>({e(c.usable_note)})</span>"
    box = "" if c.attackers_box is None else f"{c.attackers_box} v {c.defenders_box}"
    six = "" if c.attackers_six is None else f"{c.attackers_six} v {c.defenders_six}"
    ctrl = "" if c.box_control is None else f"{100 * c.box_control:.0f}%"
    return (
        f"<tr><td>{e(c.key)}</td><td>{e(c.match_label)}</td><td>{e(c.when)}</td>"
        f"<td>{e(c.taking)}</td><td>{_side_text(c)}</td><td>{e(status)}</td><td>{usable}</td>"
        f"<td class='n'>{box}</td><td class='n'>{six}</td><td class='n'>{ctrl}</td>"
        f"<td>{e(', '.join(c.tags))}</td>"
        f"<td>{_clip_cell(c, out)}</td></tr>"
    )


DEFINITIONS = (
    (
        "Corner side",
        "Left or right as the attacking team sees it, facing the goal it attacks. From the "
        "analyst where confirmed; else from the positions at the kick: the attacking outfield "
        "player within 3 m of a corner flag of the attacked goal line. Unknown otherwise.",
    ),
    (
        "Counts",
        "Recorded corners: every corner in each match's review list (the analyst's kick list "
        "or the dataset's events), whether or not the report could use it. Unless the analyst "
        "confirmed the list complete, a match can have corners the list misses.",
    ),
    (
        "Usable setup",
        "In the report with analyst-checked teams at the kick, no team counted with more than "
        "11 players, not excluded by the analyst. Every finding counts usable corners only.",
    ),
    (
        "Starting shape",
        "Players at the kick from our detector and the camera calibration, teams checked by an "
        "analyst; good to about 1 m near the goal. Players hidden behind others can be missing.",
    ),
    (
        "Box control (model estimate)",
        "The share of the box the attacking side would reach first from where the players "
        "stand (a time-to-intercept model). An estimate, not an observation.",
    ),
    (
        "Patterns",
        "Tags are the analyst's, confirmed on the clips. A tag or value from one match is a "
        "repeat within that match. Across matches needs at least two corners from the side "
        "in each of two or more matches; once per match reads as seen in those matches.",
    ),
)


def _inventory_pages(b: Briefing, out: Path) -> list[str]:
    rows = [*b.opponent_corners, *b.unknown_taker]
    head = (
        "<tr><th>Key</th><th>Match</th><th>Time</th><th>Taker</th><th>Side</th><th>Status</th>"
        "<th>Usable</th><th>Box</th><th>Six-yard</th><th>Control (model)</th><th>Tags</th>"
        "<th>Clip</th></tr>"
    )
    pages = []
    chunks = _chunks(rows, INVENTORY_ROWS_PER_PAGE)
    for i, chunk in enumerate(chunks):
        body = "".join(_inventory_row(c, out) for c in chunk) or (
            '<tr><td colspan="12" class="small">No recorded corner by the opponent.</td></tr>'
        )
        more = f" ({i + 1} of {len(chunks)})" if len(chunks) > 1 else ""
        pages.append(
            f'<p class="eyebrow">Inventory</p><h2 class="heading">Every recorded corner{more}</h2>'
            f'<p class="subheading">The {e(b.count_label)} by {e(b.opponent)}, and any whose '
            "taker is unknown (Taker: the match-local label). Time: the half's video clock. "
            "&#9733; a clip selected for the coach.</p>"
            f'<table class="grid">{head}{body}</table>'
        )
    defs = "".join(f"<section><h3>{e(h)}</h3><p>{e(t)}</p></section>" for h, t in DEFINITIONS)
    pages.append(
        '<p class="eyebrow">Method</p><h2 class="heading">How to read this briefing</h2>'
        f'<div class="defs">{defs}</div>'
    )
    return pages


def briefing_html(b: Briefing, theme: Theme, out: Path) -> str:
    """The briefing as one HTML file in ``theme``; clip links relative to ``out`` (the
    folder the file is written to)."""
    bodies = [
        _summary(theme, b),
        _side_summary(b),
        _tags_page(b),
        *_shape_pages(theme, b),
        *_clips_pages(b, out),
        *_inventory_pages(b, out),
    ]
    pages = "".join(_page(theme, b, i, len(bodies), body) for i, body in enumerate(bodies, 1))
    return (
        f'<!doctype html><html lang="en" class="theme-{theme.name}"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{e(b.title)}</title>"
        f"<style>{font_css()}{base_css(theme)}{REPORT_CSS}{BRIEFING_CSS}</style></head>"
        f"<body>{pages}</body></html>"
    )
