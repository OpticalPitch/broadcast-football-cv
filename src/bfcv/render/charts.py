"""Box control and the counts in the box over the seconds after the kick, as SVG (B8).

The control is the attacking side's share of the box (0 to 1, left axis, green, the
brand's one use of the accent); the counts are the attackers and defenders in the box
(right axis, 0 to 12, thin step lines in the team colours). A cursor line
(``data-cursor``) starts hidden; the demo page's script moves it with the video.
"""

from __future__ import annotations

from collections.abc import Sequence

from bfcv.render.theme import Theme

PAD_LEFT, PAD_RIGHT, PAD_TOP, PAD_BOTTOM = 46, 40, 14, 30
COUNT_MAX = 12


def _steps(xs: Sequence[float], ys: Sequence[float]) -> list[tuple[float, float]]:
    """Points of a step line: each value holds until the next time."""
    out: list[tuple[float, float]] = []
    for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
        if i:
            out.append((x, out[-1][1]))
        out.append((x, y))
    return out


def _points(pts: Sequence[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def control_curve_svg(
    t_s: Sequence[float],
    control: Sequence[float],
    attackers: Sequence[int] | None,
    defenders: Sequence[int] | None,
    theme: Theme,
    attack_colour: str | None = None,
    defence_colour: str | None = None,
    width: int = 960,
    height: int = 220,
    marks_s: Sequence[float] = (),
    element_id: str | None = None,
) -> str:
    """The chart over ``t_s`` (seconds from the kick): ``control`` as a green line,
    ``attackers`` and ``defenders`` as step lines when given, a dashed 50% reference,
    hairlines at ``marks_s`` and a hidden cursor."""
    x0, x1 = PAD_LEFT, width - PAD_RIGHT
    y0, y1 = PAD_TOP, height - PAD_BOTTOM
    t_max = max(float(max(t_s)), 1.0) if len(t_s) else 6.0

    def x(t: float) -> float:
        return x0 + (x1 - x0) * float(t) / t_max

    def y_share(v: float) -> float:
        return y1 - (y1 - y0) * float(v)

    def y_count(n: float) -> float:
        return y1 - (y1 - y0) * min(float(n), COUNT_MAX) / COUNT_MAX

    text = (
        f'font-family="Saira, sans-serif" font-size="11" fill="{theme.muted}" '
        'letter-spacing="0.04em"'
    )
    ident = f' id="{element_id}"' if element_id else ""
    parts = [
        f'<svg{ident} class="chart" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Box control and players in the box after the kick">',
        f'<g stroke="{theme.hairline}" stroke-width="1">'
        f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}"/>'
        f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}"/></g>',
        f'<line x1="{x0}" y1="{y_share(0.5):.1f}" x2="{x1}" y2="{y_share(0.5):.1f}" '
        f'stroke="{theme.muted}" stroke-width="1" stroke-dasharray="3 4"/>',
        f'<text x="{x0 - 8}" y="{y_share(1) + 4:.1f}" text-anchor="end" {text}>100%</text>'
        f'<text x="{x0 - 8}" y="{y_share(0.5) + 4:.1f}" text-anchor="end" {text}>50%</text>'
        f'<text x="{x0 - 8}" y="{y_share(0) + 4:.1f}" text-anchor="end" {text}>0%</text>',
    ]
    for s in range(int(t_max) + 1):
        parts.append(
            f'<text x="{x(s):.1f}" y="{height - 10}" text-anchor="middle" {text}>{s} s</text>'
        )
    for m in marks_s:
        parts.append(
            f'<line class="mark" x1="{x(m):.1f}" y1="{y0}" x2="{x(m):.1f}" y2="{y1}" '
            f'stroke="{theme.hairline}" stroke-width="1"/>'
        )
    if attackers is not None and defenders is not None and len(t_s):
        parts.append(
            f'<text x="{x1 + 8}" y="{y_count(COUNT_MAX) + 4:.1f}" {text}>{COUNT_MAX}</text>'
            f'<text x="{x1 + 8}" y="{y_count(0) + 4:.1f}" {text}>0</text>'
        )
        for counts, colour, dash in (
            (defenders, defence_colour or theme.muted, ' stroke-dasharray="4 3"'),
            (attackers, attack_colour or theme.text, ""),
        ):
            pts = _steps([x(t) for t in t_s], [y_count(n) for n in counts])
            parts.append(
                f'<polyline points="{_points(pts)}" fill="none" stroke="{colour}" '
                f'stroke-width="1.4"{dash}/>'
            )
    if len(t_s):
        pts = [(x(t), y_share(v)) for t, v in zip(t_s, control, strict=True)]
        parts.append(
            f'<polyline points="{_points(pts)}" fill="none" stroke="{theme.accent}" '
            'stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>'
        )
    parts.append(
        f'<line data-cursor="1" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" '
        f'stroke="{theme.text}" stroke-width="1" opacity="0"/>'
    )
    parts.append("</svg>")
    return "".join(parts)
