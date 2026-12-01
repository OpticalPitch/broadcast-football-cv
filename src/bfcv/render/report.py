"""The pilot report as one HTML document, dark for the screen and light for print (B8).

``build_report_doc`` turns the report run's table and analyses into a ``ReportDoc``,
plain data that round-trips through JSON (``report_doc.json``), so ``bfcv render`` can
redraw the report without the pipeline. ``report_html`` lays it out as A4 landscape
pages: a cover with the key figures and each team's numbers, one page per set piece near
the box (two when both a still and the seconds after the kick are there), and the method.
"""

from __future__ import annotations

import base64
import html
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv.pilot_report import HALF_NAMES, KIND_NAMES, METHOD, AfterKick, KickAnalysis, shape_lines
from bfcv.render.charts import control_curve_svg
from bfcv.render.theme import Theme, base_css, font_css, logo_svg
from bfcv.render.topview import (
    BoxScene,
    Marker,
    box_view_svg,
    scene_from_analysis,
    view_depth,
)

COVER_ROWS_MAX = 6  # more set pieces near the box: their list gets a page of its own
KIND_PLURAL = {"free_kick": ("free kick", "free kicks"), "corner": ("corner", "corners")}


@dataclass(frozen=True)
class AfterPart:
    """The seconds after the kick: the curve and the snapshots ``(t_s, label, scene)``."""

    t_s: tuple[float, ...]
    control: tuple[float, ...]
    attackers: tuple[int, ...]
    defenders: tuple[int, ...]
    snapshots: tuple[tuple[float, str, BoxScene], ...]
    tracked_share: float


@dataclass(frozen=True)
class SetPiecePage:
    """One set piece near the box. ``key`` ``<half>_<set_piece>``; ``stats`` as
    ``(value, label)``; ``still`` a JPEG path relative to the report folder, or None."""

    key: str
    heading: str
    subheading: str
    taking: str
    stats: tuple[tuple[str, str], ...]
    scene: BoxScene
    still: str | None
    after: AfterPart | None


@dataclass(frozen=True)
class TeamSummary:
    """One team's numbers over the set pieces near the box, as ``(label, value)``."""

    team: str
    attacking: tuple[tuple[str, str], ...]
    defending: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ReportDoc:
    """Everything the report shows, as plain data."""

    title: str
    subtitle: str
    note: str
    team_names: Mapping[str, str]
    summary: tuple[tuple[str, str], ...]
    teams: tuple[TeamSummary, ...]
    rows: tuple[Mapping[str, str], ...]
    deep: str
    pages: tuple[SetPiecePage, ...]
    method: tuple[tuple[str, str], ...]


# ---- the document ------------------------------------------------------------------------


def _mean(values: pd.Series, fmt: str) -> str:
    v = pd.to_numeric(values, errors="coerce").dropna()
    return "n/a" if v.empty else fmt.format(float(v.mean()))


def _side_numbers(rows: pd.DataFrame) -> tuple[tuple[str, str], ...]:
    """Set pieces, mean counts in the box, mean box control of the attacking side and the
    marked share over ``rows`` (the same labels for a team attacking and defending)."""
    att, marked = rows["attackers_box"].sum(), rows["attackers_marked"].sum()
    return (
        ("Set pieces", str(len(rows))),
        (
            "In the box, attackers v defenders",
            "n/a"
            if rows.empty
            else f"{rows['attackers_box'].mean():.1f} v {rows['defenders_box'].mean():.1f}",
        ),
        ("Box control of the attacking side", _mean(100 * rows["box_control"], "{:.0f}%")),
        ("Attackers marked", "n/a" if att == 0 else f"{100 * marked / att:.0f}%"),
    )


def _deep_line(deep: pd.DataFrame) -> str:
    if deep.empty:
        return ""
    parts = []
    for kind, g in deep.groupby("kind", sort=False):
        one, many = KIND_PLURAL.get(str(kind), (str(kind), str(kind)))
        parts.append(f"{len(g)} {one if len(g) == 1 else many} from deep")
    return ", ".join(parts) + ": no box numbers, no player stood in the attacked box at the kick."


def _after_part(ak: AfterKick) -> AfterPart:
    c = ak.curve
    snaps = []
    for t, a in ak.snapshots:
        label = (
            f"+{t:.1f} s: {a.shape.attackers_box} v {a.shape.defenders_box} in the box, "
            f"control {100 * a.box_control:.0f}%"
        )
        snaps.append((float(t), label, scene_from_analysis(a, "A")))
    return AfterPart(
        tuple(float(v) for v in c["t_s"]),
        tuple(float(v) for v in c["box_control"]),
        tuple(int(v) for v in c["attackers_box"]),
        tuple(int(v) for v in c["defenders_box"]),
        tuple(snaps),
        float(ak.tracked_share),
    )


def build_report_doc(
    title: str,
    subtitle: str,
    note: str,
    table: pd.DataFrame,
    analyses: Mapping[tuple[str, str], KickAnalysis],
    after: Mapping[tuple[str, str], AfterKick] | None,
    stills: Mapping[tuple[str, str], str] | None,
    team_names: Mapping[str, str] | None = None,
) -> ReportDoc:
    """The report of one match from the report run's ``table`` (``SET_PIECE_COLUMNS``),
    its kick analyses, the seconds after the kick and the still paths."""
    names = dict(team_names or {"A": "Team A", "B": "Team B"})
    after, stills = after or {}, stills or {}
    near = table[table["near_box"].astype(bool)]
    deep = table[~table["near_box"].astype(bool)]
    summary = (
        ("Set pieces", str(len(table))),
        ("Corners", str(int((table["kind"] == "corner").sum()))),
        ("Free kicks near the box", str(int((near["kind"] == "free_kick").sum()))),
        ("Free kicks from deep", str(int((deep["kind"] == "free_kick").sum()))),
    )
    teams = tuple(
        TeamSummary(
            t,
            _side_numbers(near[near["taking"] == t]),
            _side_numbers(near[near["taking"] != t]),
        )
        for t in ("A", "B")
    )
    pages, rows = [], []
    for r in near.itertuples(index=False):
        key = (str(r.half), str(r.set_piece))
        row = r._asdict()
        heading = (
            f"{KIND_NAMES.get(r.kind, r.kind)}, {HALF_NAMES.get(r.half, r.half)} {r.game_time}"
        )
        sub = f"{names[r.taking]} attacks the {r.attacks} goal (as seen in the camera)."
        if bool(r.team_over_11):
            sub += " A team counts more than 11 players here: read the counts with care."
        ak = after.get(key)
        # the snapshots of the seconds after the kick are coloured by the taking team
        part = None
        if ak is not None and not ak.curve.empty:
            part = _after_part(ak)
            part = AfterPart(
                part.t_s, part.control, part.attackers, part.defenders,
                tuple((t, lab, _recolour(s, r.taking)) for t, lab, s in part.snapshots),
                part.tracked_share,
            )  # fmt: skip
        pages.append(
            SetPiecePage(
                key=f"{key[0]}_{key[1]}",
                heading=heading,
                subheading=sub,
                taking=str(r.taking),
                stats=tuple(shape_lines(row)),
                scene=scene_from_analysis(analyses[key], str(r.taking)),
                still=stills.get(key),
                after=part,
            )
        )
        rows.append(
            {
                "time": f"{HALF_NAMES.get(r.half, r.half)} {r.game_time}",
                "kind": KIND_NAMES.get(r.kind, r.kind),
                "team": str(r.taking),
                "box": f"{r.attackers_box} v {r.defenders_box}",
                "six": f"{r.attackers_six} v {r.defenders_six}",
                "line": "n/a" if not np.isfinite(r.line_height_m) else f"{r.line_height_m:.1f} m",
                "marked": f"{r.attackers_marked} of {r.attackers_box}",
                "control": f"{100 * r.box_control:.0f}%",
            }
        )
    return ReportDoc(
        title=title,
        subtitle=subtitle,
        note=note,
        team_names=names,
        summary=summary,
        teams=teams,
        rows=tuple(rows),
        deep=_deep_line(deep),
        pages=tuple(pages),
        method=tuple(METHOD),
    )


def _recolour(scene: BoxScene, taking: str) -> BoxScene:
    other = "B" if taking == "A" else "A"
    markers = tuple(
        Marker(m.u, m.v, taking if m.attacking else other, m.attacking, m.keeper)
        for m in scene.markers
    )
    return BoxScene(markers, scene.bands, scene.marks, scene.ball)


# ---- JSON ---------------------------------------------------------------------------------


def _pairs(v: Any) -> tuple[tuple[Any, ...], ...]:
    return tuple(tuple(x) for x in v)


def _scene(d: Mapping[str, Any]) -> BoxScene:
    return BoxScene(
        tuple(Marker(**m) for m in d["markers"]),
        tuple((float(k), str(p)) for k, p in d["bands"]),
        tuple((int(a), int(b)) for a, b in d["marks"]),
        None if d["ball"] is None else (float(d["ball"][0]), float(d["ball"][1])),
    )


def doc_to_json(doc: ReportDoc) -> dict[str, Any]:
    """The document as JSON-ready data."""
    return asdict(doc)


def doc_from_json(d: Mapping[str, Any]) -> ReportDoc:
    """The document back from ``doc_to_json``'s data."""
    pages = []
    for p in d["pages"]:
        a = p["after"]
        after = None
        if a is not None:
            after = AfterPart(
                tuple(a["t_s"]), tuple(a["control"]), tuple(a["attackers"]),
                tuple(a["defenders"]),
                tuple((float(t), str(lab), _scene(s)) for t, lab, s in a["snapshots"]),
                float(a["tracked_share"]),
            )  # fmt: skip
        pages.append(
            SetPiecePage(
                p["key"],
                p["heading"],
                p["subheading"],
                p["taking"],
                _pairs(p["stats"]),
                _scene(p["scene"]),
                p["still"],
                after,
            )  # fmt: skip
        )
    return ReportDoc(
        title=d["title"],
        subtitle=d["subtitle"],
        note=d["note"],
        team_names=dict(d["team_names"]),
        summary=_pairs(d["summary"]),
        teams=tuple(
            TeamSummary(t["team"], _pairs(t["attacking"]), _pairs(t["defending"]))
            for t in d["teams"]
        ),
        rows=tuple(dict(r) for r in d["rows"]),
        deep=d["deep"],
        pages=tuple(pages),
        method=_pairs(d["method"]),
    )


# ---- the pages ----------------------------------------------------------------------------

e = html.escape

REPORT_CSS = """
body { background: var(--bg); }
.page { position: relative; width: 297mm; height: 210mm; padding: 13mm 16mm 11mm;
  margin: 0 auto 12mm; overflow: hidden; display: flex; flex-direction: column;
  background: var(--bg); background-image:
    linear-gradient(var(--grid) 1px, transparent 1px),
    linear-gradient(90deg, var(--grid) 1px, transparent 1px);
  background-size: 10mm 10mm; background-position: -1px -1px; }
.theme-dark .page { box-shadow: 0 0 0 1px var(--hairline); }
.theme-light body, .theme-light .page { background-color: #fff; }
.theme-light .page { box-shadow: 0 1px 0 var(--hairline); }
@media print { .page { margin: 0; box-shadow: none !important; page-break-after: always;
  break-after: page; } body { background: none; } }
.page-head { display: flex; align-items: center; justify-content: space-between;
  padding-bottom: 6mm; }
.page-head .logo { height: 6.2mm; }
.page-head .meta { display: flex; gap: 10mm; align-items: baseline; }
.counter { font-family: "Saira", sans-serif; font-stretch: 112%; font-size: 12px;
  letter-spacing: 0.3em; color: var(--muted); }
.page-body { flex: 1; min-height: 0; display: flex; flex-direction: column; }
.page-foot { display: flex; justify-content: space-between; gap: 10mm; padding-top: 4mm;
  border-top: 1px solid var(--hairline); font-size: 9.5px; color: var(--muted); }
h1.title { font-size: 44px; font-stretch: 105%; }
h2.heading { font-size: 34px; font-stretch: 105%; }
.subheading { color: var(--muted); font-size: 14px; margin: 3mm 0 6mm; max-width: 200mm; }
.figures { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0 8mm; margin: 4mm 0 6mm; }
.figure { border-top: 1px solid var(--hairline); padding-top: 3mm; }
.figure .num { font-size: 38px; }
.figure .label { font-size: 12px; color: var(--muted); margin-top: 2mm; }
.teams { display: grid; grid-template-columns: 1fr 1fr; gap: 0 12mm; }
.team h3 { font-size: 20px; font-weight: 400; display: flex; align-items: center; gap: 3mm;
  margin-bottom: 2mm; }
.team .swatch { width: 3.4mm; height: 3.4mm; border-radius: 50%; display: inline-block; }
.team table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
.team th { text-align: right; font-family: "Saira", sans-serif; font-weight: 500;
  font-size: 10px; letter-spacing: 0.18em; text-transform: uppercase; color: var(--muted);
  padding: 1.5mm 0; border-bottom: 1px solid var(--hairline); }
.team th:first-child, .team td:first-child { text-align: left; }
.team td { text-align: right; padding: 1.1mm 0; border-bottom: 1px solid var(--hairline);
  font-variant-numeric: tabular-nums; }
table.list { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 6mm; }
table.list th { font-family: "Saira", sans-serif; font-weight: 500; font-size: 10px;
  letter-spacing: 0.18em; text-transform: uppercase; color: var(--muted); text-align: left;
  padding: 0 0 2mm; border-bottom: 1px solid var(--hairline); }
table.list td { padding: 1.3mm 0; border-bottom: 1px solid var(--hairline);
  font-variant-numeric: tabular-nums; }
table.list td.n, table.list th.n { text-align: right; }
.deep { margin-top: 5mm; font-size: 12.5px; color: var(--muted); }
.sp { display: grid; grid-template-columns: 1.7fr 1fr; gap: 0 11mm; flex: 1; min-height: 0; }
.sp .view > svg { width: 100%; height: auto; display: block; }
.stats { display: grid; grid-template-columns: 1fr 1fr; gap: 0 6mm; align-content: start; }
.stats .stat { padding: 2.4mm 0; }
.stats .stat .num { font-size: 28px; }
.stats .stat .label { font-size: 11.5px; margin-top: 1mm; }
.stats .stat.wide { grid-column: 1 / -1; }
.legend { margin-top: 3mm; font-size: 11px; display: flex; flex-wrap: wrap; gap: 1.8mm 6mm; }
.legend .key { display: inline-flex; align-items: center; gap: 2mm; white-space: nowrap; }
.legend .key svg { flex: none; }
.still { margin-top: 4mm; position: relative; }
.still .caption { position: absolute; left: 3mm; bottom: 2mm; margin: 0; padding: 0.6mm 2mm;
  border-radius: 1.5mm; background: rgba(16, 15, 22, 0.72); color: #f2f2f2; }
.still img { width: 100%; aspect-ratio: 16 / 9; object-fit: cover; border-radius: 2.5mm;
  display: block; }
.caption { font-size: 10.5px; color: var(--muted); margin-top: 2mm; }
.after .chart { width: 100%; height: auto; display: block; }
.after .key { font-size: 11px; color: var(--muted); margin: 1mm 0 2mm; }
.snaps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 4mm; margin-top: 2mm; }
.snaps svg { width: 100%; height: auto; display: block; }
.snaps .caption { margin-top: 1mm; }
.after-page .snaps { margin-top: 4mm; gap: 8mm; }
.method { columns: 2; column-gap: 14mm; margin-top: 8mm; font-size: 13px; }
.method section { break-inside: avoid; margin-bottom: 6mm; }
.method h3 { font-size: 18px; font-weight: 400; margin-bottom: 2mm; }
.method p { margin: 0; color: var(--muted); }
"""


def _swatch(theme: Theme, team: str) -> str:
    return f'<span class="swatch" style="background:{theme.team[team]}"></span>'


def _legend(theme: Theme, doc: ReportDoc) -> str:
    t, a, b = theme.text, theme.team["A"], theme.team["B"]
    icons = [
        (f'<svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="{t}"/></svg>',
         "Attacking side"),
        (f'<svg width="12" height="12"><circle cx="6" cy="6" r="4.4" fill="none" stroke="{t}" '
         'stroke-width="1.6"/></svg>', "Defending side"),
        (f'<svg width="12" height="12"><rect x="1.5" y="1.5" width="9" height="9" rx="1" '
         f'fill="none" stroke="{t}" stroke-width="1.6"/></svg>', "Goalkeeper"),
        (f'<svg width="18" height="12"><line x1="1" y1="6" x2="17" y2="6" stroke="{t}" '
         'stroke-width="1.2" stroke-dasharray="3 2.5"/></svg>', "Marked"),
        (f'<svg width="14" height="12"><rect width="14" height="12" rx="2" '
         f'fill="{theme.accent}"/></svg>', "Space the attacking side reaches first"),
        (f'<svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="{a}"/></svg>',
         doc.team_names["A"]),
        (f'<svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="{b}"/></svg>',
         doc.team_names["B"]),
    ]  # fmt: skip
    items = [f'<span class="key">{icon}<span>{e(label)}</span></span>' for icon, label in icons]
    return f'<div class="legend">{"".join(items)}</div>'


def _page(theme: Theme, doc: ReportDoc, n: int, total: int, body: str, cls: str = "") -> str:
    return (
        f'<section class="page{(" " + cls) if cls else ""}">'
        f'<header class="page-head">{logo_svg(theme)}<div class="meta">'
        f'<span class="eyebrow">{e(doc.title)}</span>'
        f'<span class="counter">{n} / {total}</span></div></header>'
        f'<div class="page-body">{body}</div>'
        f'<footer class="page-foot"><span>{e(doc.note)}</span>'
        "<span>A measurement aid, not validated statistics. opticalpitch.com</span></footer>"
        "</section>"
    )


def _cover(theme: Theme, doc: ReportDoc, list_here: bool, pages: Mapping[str, int]) -> str:
    figures = "".join(
        f'<div class="figure"><div class="num">{e(v)}</div><div class="label">{e(k)}</div></div>'
        for k, v in doc.summary
    )
    teams = []
    for t in doc.teams:
        rows = "".join(
            f"<tr><td>{e(k1)}</td><td>{e(v1)}</td><td>{e(v2)}</td></tr>"
            for (k1, v1), (_, v2) in zip(t.attacking, t.defending, strict=True)
        )
        teams.append(
            f'<div class="team"><h3>{_swatch(theme, t.team)}{e(doc.team_names[t.team])}</h3>'
            "<table><tr><th></th><th>Attacking</th><th>Defending</th></tr>"
            f"{rows}</table></div>"
        )
    body = (
        f'<h1 class="title">{e(doc.title)}</h1>'
        f'<p class="subheading">{e(doc.subtitle)}</p>'
        f'<div class="figures">{figures}</div><div class="teams">{"".join(teams)}</div>'
    )
    if list_here:
        body += _list(theme, doc, pages)
    return body


def _list(theme: Theme, doc: ReportDoc, pages: Mapping[str, int]) -> str:
    if not doc.rows:
        rows = '<tr><td colspan="9" class="muted">No set piece near the box.</td></tr>'
    else:
        rows = "".join(
            f"<tr><td>{e(r['time'])}</td><td>{e(r['kind'])}</td>"
            f"<td>{_swatch(theme, r['team']).replace('swatch', 'dot')} "
            f"{e(doc.team_names[r['team']])}</td>"
            f'<td class="n">{e(r["box"])}</td><td class="n">{e(r["six"])}</td>'
            f'<td class="n">{e(r["line"])}</td><td class="n">{e(r["marked"])}</td>'
            f'<td class="n">{e(r["control"])}</td><td class="n">{pages[p.key]}</td></tr>'
            for r, p in zip(doc.rows, doc.pages, strict=True)
        )
    head = (
        "<tr><th>Time</th><th>Set piece</th><th>Attacking</th><th class=n>Box</th>"
        "<th class=n>Six-yard</th><th class=n>Line</th><th class=n>Marked</th>"
        "<th class=n>Control</th><th class=n>Page</th></tr>"
    )
    deep = f'<p class="deep">{e(doc.deep)}</p>' if doc.deep else ""
    return f'<table class="list">{head}{rows}</table>{deep}'


def _still_html(page: SetPiecePage, base: Path | None) -> str:
    if page.still is None or base is None:
        return ""
    path = base / page.still
    if not path.is_file():
        return ""
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        f'<div class="still"><img alt="The kick" src="data:image/jpeg;base64,{data}">'
        '<p class="caption">The kick, from the match video.</p></div>'
    )


def _after_html(theme: Theme, page: SetPiecePage) -> str:
    a = page.after
    assert a is not None
    other = "B" if page.taking == "A" else "A"
    chart = control_curve_svg(
        a.t_s, a.control, a.attackers, a.defenders, theme,
        attack_colour=theme.team[page.taking], defence_colour=theme.team[other],
        height=205, marks_s=tuple(t for t, _, _ in a.snapshots),
    )  # fmt: skip
    snaps = "".join(
        f"<div>{box_view_svg(s, theme, depth_m=27.0)}<p class='caption'>{e(lab)}</p></div>"
        for _, lab, s in a.snapshots
    )
    return (
        f'<div class="after"><p class="eyebrow">The seconds after the kick: box control '
        f"(green) and players in the box ({100 * a.tracked_share:.0f}% of the checked players "
        f"tracked)</p>{chart}"
        '<p class="key">Green: box control of the attacking side. Solid: attackers in the box. '
        "Dashed: defenders in the box. Lines: the moments shown below.</p>"
        f'<div class="snaps">{snaps}</div></div>'
    )


def _set_piece(theme: Theme, doc: ReportDoc, page: SetPiecePage, still: str) -> str:
    stats = "".join(
        f'<div class="stat{" wide" if i == len(page.stats) - 1 and len(page.stats) % 2 else ""}">'
        f'<div class="num">{e(v)}</div><div class="label">{e(k)}</div></div>'
        for i, (v, k) in enumerate(page.stats)
    )
    return (
        f'<p class="eyebrow">{e(doc.team_names[page.taking])} attacking</p>'
        f'<h2 class="heading">{e(page.heading)}</h2><p class="subheading">{e(page.subheading)}</p>'
        f'<div class="sp"><div class="view">'
        f"{box_view_svg(page.scene, theme, depth_m=view_depth(page.scene))}"
        f"{_legend(theme, doc)}</div>"
        f'<div><div class="stats">{stats}</div>{still}</div></div>'
    )


def report_html(doc: ReportDoc, theme: Theme, base: Path | None = None) -> str:
    """The report as one self-contained HTML file in ``theme``; stills are read from
    ``base`` (the report folder) and embedded."""
    plan: list[tuple[str, Any]] = []  # (kind, payload) per printed page
    list_here = len(doc.rows) <= COVER_ROWS_MAX
    plan.append(("cover", None))
    if not list_here:
        plan.append(("list", None))
    stills = {p.key: _still_html(p, base) for p in doc.pages}
    for p in doc.pages:  # the seconds after the kick always take a page of their own
        plan.append(("sp", (p, stills[p.key])))
        if p.after is not None:
            plan.append(("after", p))
    plan.append(("method", None))
    total = len(plan)
    first_page = {}
    for i, (kind, payload) in enumerate(plan, start=1):
        if kind == "sp":
            first_page.setdefault(payload[0].key, i)
    out = []
    for i, (kind, payload) in enumerate(plan, start=1):
        if kind == "cover":
            out.append(_page(theme, doc, i, total, _cover(theme, doc, list_here, first_page)))
        elif kind == "list":
            body = '<h2 class="heading">Set pieces near the box</h2>' + _list(
                theme, doc, first_page
            )
            out.append(_page(theme, doc, i, total, body))
        elif kind == "sp":
            p, still = payload
            out.append(_page(theme, doc, i, total, _set_piece(theme, doc, p, still)))
        elif kind == "after":
            p = payload
            body = (
                f'<p class="eyebrow">{e(doc.team_names[p.taking])} attacking</p>'
                f'<h2 class="heading">{e(p.heading)}: the seconds after the kick</h2>'
                '<p class="subheading">Players followed by tracking from the kick on, each with '
                "the team checked at the kick. In a crowd a track can jump to another player; "
                "trust the first seconds most.</p>" + _after_html(theme, p)
            )
            out.append(_page(theme, doc, i, total, body, "after-page"))
        else:
            sections = "".join(
                f"<section><h3>{e(h)}</h3><p>{e(t)}</p></section>" for h, t in doc.method
            )
            body = (
                '<p class="eyebrow">Method</p><h2 class="heading">How the numbers are made</h2>'
                f'<div class="method">{sections}</div>'
            )
            out.append(_page(theme, doc, i, total, body))
    return (
        f'<!doctype html><html lang="en" class="theme-{theme.name}"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{e(doc.title)}: {e(doc.subtitle)}</title>"
        f"<style>{font_css()}{base_css(theme)}{REPORT_CSS}</style></head>"
        f"<body>{''.join(out)}</body></html>"
    )
