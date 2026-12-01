"""The attacked box from above, goal at the top, as SVG in the brand (B8).

Coordinates are the still's frame (``soccertrack_demo.to_still``): ``u`` across the
pitch, 0 to 68 m, ``v`` metres from the attacked goal line into the pitch. The SVG's
user units are metres, so a marker at ``(u, v)`` has ``cx=u, cy=v``. Drawing as on the
website's still: attackers filled discs, defenders rings, goalkeepers squares, all in
their team colour; box control as green bands; marking dashed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bfcv.pilot_report import ATTACK, KickAnalysis
from bfcv.render.theme import Theme
from bfcv.soccertrack_demo import BOX_DEPTH_M, BOX_WIDTH_M, PITCH_M, _svg_path

WIDTH_M = PITCH_M[1]
MID_M = WIDTH_M / 2
SIX_DEPTH_M, SIX_WIDTH_M = 5.5, 18.32
GOAL_WIDTH_M, GOAL_DEPTH_M = 7.32, 2.0
SPOT_M, ARC_R_M = 11.0, 9.15
MARGIN_M = 3.0
RADIUS_M = 0.9


@dataclass(frozen=True)
class Marker:
    """One player: ``u``, ``v`` in the still's frame (metres), ``team`` ``A`` or ``B``,
    on the ``attacking`` side or not, a goalkeeper or not."""

    u: float
    v: float
    team: str
    attacking: bool
    keeper: bool


@dataclass(frozen=True)
class BoxScene:
    """What one top view shows: the players, the control bands as ``(strength, path d)``
    (strength 0 for the lowest band to 1 for the highest; the theme turns it into the
    green's opacity), the marks as index pairs ``(attacker, defender)`` into
    ``markers``, and the ball, or None."""

    markers: tuple[Marker, ...]
    bands: tuple[tuple[float, str], ...]
    marks: tuple[tuple[int, int], ...]
    ball: tuple[float, float] | None


def band_strengths(n: int) -> list[float]:
    """Strength of each of ``n`` bands, 0 for the lowest level to 1 for the highest."""
    if n <= 1:
        return [1.0] * n
    return [float(v) for v in np.linspace(0.0, 1.0, n)]


def scene_from_analysis(a: KickAnalysis, taking: str) -> BoxScene:
    """The scene of a kick analysis (``pilot_report.analyse_kick``), the taking team
    ``A`` or ``B`` on the attacking side."""
    other = "B" if taking == "A" else "A"
    markers = tuple(
        Marker(
            float(p.u),
            float(p.v),
            taking if p.side == ATTACK else other,
            p.side == ATTACK,
            p.role == "goalkeeper",
        )
        for p in a.players.itertuples(index=False)
    )
    bands = []
    for (_, _, polys), strength in zip(a.bands, band_strengths(len(a.bands)), strict=True):
        d = "".join(_svg_path(pts, codes) for pts, codes in polys)
        if d:
            bands.append((strength, d))
    return BoxScene(markers, tuple(bands), tuple(a.marks), None)


def view_depth(scene: BoxScene, least_m: float = 32.0, most_m: float = 40.0) -> float:
    """A depth that shows every player (2.5 m beyond the deepest), within the bounds;
    ``box_view_svg`` counts the players beyond it at the view's edge."""
    deepest = max((m.v for m in scene.markers), default=0.0)
    return float(min(max(least_m, deepest + 2.5), most_m))


def _f(v: float) -> str:
    return f"{v:.2f}"


def pitch_lines(depth_m: float) -> str:
    """Goal line, touch lines down to ``depth_m``, goal, six-yard box, penalty box, spot,
    the arc outside the box and both corner arcs, as one group of paths."""
    left, right = MID_M - BOX_WIDTH_M / 2, MID_M + BOX_WIDTH_M / 2
    s_left, s_right = MID_M - SIX_WIDTH_M / 2, MID_M + SIX_WIDTH_M / 2
    g_left, g_right = MID_M - GOAL_WIDTH_M / 2, MID_M + GOAL_WIDTH_M / 2
    dv = BOX_DEPTH_M - SPOT_M
    du = float(np.sqrt(ARC_R_M**2 - dv**2))
    paths = [
        f"M0 {_f(depth_m)}V0H{_f(WIDTH_M)}V{_f(depth_m)}",
        f"M{_f(left)} 0V{_f(BOX_DEPTH_M)}H{_f(right)}V0",
        f"M{_f(s_left)} 0V{SIX_DEPTH_M}H{_f(s_right)}V0",
        f"M{_f(g_left)} 0V{-GOAL_DEPTH_M}H{_f(g_right)}V0",
        f"M{_f(MID_M - du)} {BOX_DEPTH_M}A{ARC_R_M} {ARC_R_M} 0 0 0 {_f(MID_M + du)} {BOX_DEPTH_M}",
        "M1 0A1 1 0 0 1 0 1",
        f"M{_f(WIDTH_M - 1)} 0A1 1 0 0 0 {_f(WIDTH_M)} 1",
    ]
    return "".join(f'<path d="{d}"/>' for d in paths)


def _grid(theme: Theme, depth_m: float) -> str:
    us = np.arange(0.0, WIDTH_M + 0.01, 5.0)
    vs = np.arange(0.0, depth_m + 0.01, 5.0)
    d = "".join(f"M{_f(u)} 0V{_f(depth_m)}" for u in us) + "".join(
        f"M0 {_f(v)}H{_f(WIDTH_M)}" for v in vs
    )
    return f'<path class="grid" d="{d}" stroke="{theme.grid}" stroke-width="0.08" fill="none"/>'


def _opacity(theme: Theme, strength: float) -> float:
    lo, hi = theme.band_opacity
    return lo + (hi - lo) * strength


def _marker(i: int, m: Marker, theme: Theme) -> str:
    colour = theme.team[m.team]
    if m.attacking:
        paint = f'fill="{colour}" stroke="{theme.background}" stroke-width="0.22"'
    else:
        paint = f'fill="none" stroke="{colour}" stroke-width="0.38"'
    if m.keeper:
        s = 2 * RADIUS_M
        return (
            f'<rect data-i="{i}" x="{_f(m.u - RADIUS_M)}" y="{_f(m.v - RADIUS_M)}" '
            f'width="{_f(s)}" height="{_f(s)}" rx="0.15" {paint}/>'
        )
    return f'<circle data-i="{i}" cx="{_f(m.u)}" cy="{_f(m.v)}" r="{RADIUS_M}" {paint}/>'


def box_view_svg(
    scene: BoxScene, theme: Theme, depth_m: float = 32.0, element_id: str | None = None
) -> str:
    """The scene from above, goal at the top: grid, bands, lines, marks, players
    (defenders, then attackers, goalkeepers last), ball. The view runs ``MARGIN_M``
    beyond both touch lines and behind the goal line, so a taker at a flag is inside."""
    x0, y0 = -MARGIN_M, -MARGIN_M
    w, h = WIDTH_M + 2 * MARGIN_M, depth_m + MARGIN_M
    ident = f' id="{element_id}"' if element_id else ""
    parts = [
        f'<svg{ident} class="topview" viewBox="{_f(x0)} {_f(y0)} {_f(w)} {_f(h)}" '
        'preserveAspectRatio="xMidYMin meet" role="img" aria-label="Top view of the box">',
        _grid(theme, depth_m),
        '<g class="bands">'
        + "".join(
            f'<path d="{d}" fill="{theme.accent}" fill-opacity="{_opacity(theme, k):.2f}"/>'
            for k, d in scene.bands
        )
        + "</g>",
        f'<g class="lines" fill="none" stroke="{theme.text}" stroke-opacity="0.55" '
        f'stroke-width="0.16" stroke-linejoin="round">{pitch_lines(depth_m)}</g>',
        f'<circle cx="{_f(MID_M)}" cy="{SPOT_M}" r="0.22" fill="{theme.text}" '
        'fill-opacity="0.55"/>',
    ]
    marks = []
    for a, d in scene.marks:
        p, q = scene.markers[a], scene.markers[d]
        marks.append(
            f'<line data-a="{a}" data-d="{d}" x1="{_f(p.u)}" y1="{_f(p.v)}" '
            f'x2="{_f(q.u)}" y2="{_f(q.v)}"/>'
        )
    parts.append(
        f'<g class="marks" stroke="{theme.text}" stroke-opacity="0.6" stroke-width="0.14" '
        f'stroke-dasharray="0.5 0.4">{"".join(marks)}</g>'
    )
    order = sorted(
        range(len(scene.markers)),
        key=lambda i: (scene.markers[i].keeper, scene.markers[i].attacking),
    )
    parts.append(
        '<g class="markers">' + "".join(_marker(i, scene.markers[i], theme) for i in order) + "</g>"
    )
    beyond = sum(m.v > depth_m for m in scene.markers)
    if beyond:
        word = "player" if beyond == 1 else "players"
        parts.append(
            f'<text x="{_f(WIDTH_M)}" y="{_f(depth_m - 0.6)}" text-anchor="end" '
            f'font-family="Manrope, sans-serif" font-size="1.5" fill="{theme.text}" '
            f'fill-opacity="0.62">{beyond} {word} further out \u2193</text>'
        )
    if scene.ball is not None:
        parts.append(
            f'<circle class="ball" cx="{_f(scene.ball[0])}" cy="{_f(scene.ball[1])}" '
            f'r="0.45" fill="{theme.ball}"/>'
        )
    parts.append("</svg>")
    return "".join(parts)
