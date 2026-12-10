"""The demo page: per set piece near the box, the real clip and the animated top view in
sync, with the box control curve and the box numbers (B8).

One page, dark like the website, to send and to show live (owner 2026-12-01: the real
video may go to clubs; not on the website or in public posts). The top view is SVG; a
small inline script moves the players (one marker per GSR track, fixed index), the ball
and the control bands with the video's clock. A click on the clip or the top view plays
and pauses, and the speed can be slowed to 0.5x or 0.25x for analysis. ``DemoDoc``
round-trips through JSON (``demo_doc.json``) so the page can be redrawn without the
pipeline.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from bfcv.render.charts import PAD_LEFT, PAD_RIGHT, control_curve_svg
from bfcv.render.theme import Theme, base_css, font_css, logo_svg
from bfcv.render.topview import BoxScene, Marker, box_view_svg, view_depth
from bfcv.soccertrack_demo import to_still

CHART_WIDTH = 960
SPEEDS = ("0.25", "0.5", "1")  # playback rates offered; 1 is the default
e = html.escape


@dataclass(frozen=True)
class DemoSetPiece:
    """One set piece near the box.

    Attributes:
        key: the set piece id (``03_corner``).
        heading: ``Corner, 1st half 12:36``.
        taking: the team taking it, ``A`` or ``B``.
        clip: the panorama clip, relative to the page (``clips/03_corner.mp4``).
        fps: animation frames per second (video frame rate over the sampling step).
        scene: the kick: one marker per track in a fixed order (a track absent at the
            kick at its first position), the bands, the marks and the ball.
        positions: per animation frame, per track ``(u, v)`` in the still's frame, or None
            where the track is not there.
        ball: per animation frame the ball's ``(u, v)``, or None.
        bands_fps: band frames per second.
        band_frames: per band frame the bands as ``(strength, path d)``.
        curve_t_s, curve: the box control of the taking side over the window.
        stats: the box numbers at the kick as ``(value, label)``.
    """

    key: str
    heading: str
    taking: str
    clip: str
    fps: float
    scene: BoxScene
    positions: tuple[tuple[tuple[float, float] | None, ...], ...]
    ball: tuple[tuple[float, float] | None, ...]
    bands_fps: float
    band_frames: tuple[tuple[tuple[float, str], ...], ...]
    curve_t_s: tuple[float, ...]
    curve: tuple[float, ...]
    stats: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class DemoDoc:
    """Everything the demo page shows; ``deep`` lists the set pieces away from the box as
    ``(time, kind, taking team)``."""

    title: str
    eyebrow: str
    intro: str
    note: str
    attribution: str
    team_names: Mapping[str, str]
    key_figures: tuple[tuple[str, str], ...]
    near: tuple[DemoSetPiece, ...]
    deep: tuple[tuple[str, str, str], ...]


def track_positions(
    by_frame: Mapping[int, pd.DataFrame], frames: Sequence[int], goal: str
) -> tuple[tuple[int, ...], tuple[tuple[tuple[float, float] | None, ...], ...]]:
    """The GSR tracks seen on ``frames`` (sorted ids) and, per frame, each track's
    ``(u, v)`` (``to_still`` towards ``goal``) or None where it is not on that frame."""
    ids = sorted({int(t) for f in frames if f in by_frame for t in by_frame[f]["track_id"]})
    index = {t: i for i, t in enumerate(ids)}
    out = []
    for f in frames:
        row: list[tuple[float, float] | None] = [None] * len(ids)
        g = by_frame.get(f)
        if g is not None and len(g):
            uv = to_still(g[["x_m", "y_m"]].to_numpy(float), goal)
            for t, (u, v) in zip(g["track_id"], uv, strict=True):
                row[index[int(t)]] = (round(float(u), 2), round(float(v), 2))
        out.append(tuple(row))
    return tuple(ids), tuple(out)


# ---- JSON ---------------------------------------------------------------------------------


def _pt(p: Any) -> tuple[float, float] | None:
    return None if p is None else (float(p[0]), float(p[1]))


def _bands(b: Any) -> tuple[tuple[float, str], ...]:
    return tuple((float(k), str(d)) for k, d in b)


def doc_to_json(doc: DemoDoc) -> dict[str, Any]:
    return asdict(doc)


def doc_from_json(d: Mapping[str, Any]) -> DemoDoc:
    near = []
    for s in d["near"]:
        sc = s["scene"]
        scene = BoxScene(
            tuple(Marker(**m) for m in sc["markers"]),
            _bands(sc["bands"]),
            tuple((int(a), int(b)) for a, b in sc["marks"]),
            _pt(sc["ball"]),
        )
        near.append(
            DemoSetPiece(
                key=s["key"],
                heading=s["heading"],
                taking=s["taking"],
                clip=s["clip"],
                fps=float(s["fps"]),
                scene=scene,
                positions=tuple(tuple(_pt(p) for p in row) for row in s["positions"]),
                ball=tuple(_pt(p) for p in s["ball"]),
                bands_fps=float(s["bands_fps"]),
                band_frames=tuple(_bands(b) for b in s["band_frames"]),
                curve_t_s=tuple(float(v) for v in s["curve_t_s"]),
                curve=tuple(float(v) for v in s["curve"]),
                stats=tuple((str(a), str(b)) for a, b in s["stats"]),
            )  # fmt: skip
        )
    return DemoDoc(
        title=d["title"], eyebrow=d["eyebrow"], intro=d["intro"], note=d["note"],
        attribution=d["attribution"], team_names=dict(d["team_names"]),
        key_figures=tuple((str(a), str(b)) for a, b in d["key_figures"]),
        near=tuple(near), deep=tuple((str(a), str(b), str(c)) for a, b, c in d["deep"]),
    )  # fmt: skip


# ---- the page -----------------------------------------------------------------------------

DEMO_CSS = """
body { background-color: var(--bg); background-image:
  linear-gradient(var(--grid) 1px, transparent 1px),
  linear-gradient(90deg, var(--grid) 1px, transparent 1px);
  background-size: 48px 48px; }
main { max-width: 1240px; margin: 0 auto; padding: 36px 40px 64px; }
.top { display: flex; justify-content: space-between; align-items: center; }
.top .logo { height: 26px; }
.hero { padding: 72px 0 40px; }
.hero h1 { font-size: 64px; margin-top: 18px; }
.hero .lead { color: var(--muted); font-size: 18px; max-width: 760px; margin-top: 18px; }
.figures { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0 28px; margin: 8px 0 56px; }
.figure { border-top: 1px solid var(--hairline); padding-top: 14px; }
.figure .num { font-size: 52px; }
.figure .label { color: var(--muted); font-size: 13px; margin-top: 8px; }
section.sp { border-top: 1px solid var(--hairline); padding: 36px 0 48px; }
section.sp h2 { font-size: 40px; margin-top: 10px; }
.media { display: grid; grid-template-columns: 1.15fr 1fr; gap: 24px; margin-top: 24px;
  align-items: start; }
.media video { width: 100%; aspect-ratio: 16 / 9; object-fit: cover; display: block;
  border-radius: 14px; background: #000;
  border: 1px solid var(--hairline); }
.media .clip { position: relative; cursor: pointer; }
.media .overlay { position: absolute; inset: 0; display: flex; align-items: center;
  justify-content: center; pointer-events: none; transition: opacity 0.15s; }
.media .overlay span { width: 72px; height: 72px; border-radius: 50%;
  background: rgba(0, 0, 0, 0.55); border: 2px solid rgba(242, 242, 242, 0.85);
  display: flex; align-items: center; justify-content: center; }
.media .overlay span::after { content: ""; margin-left: 6px; border-style: solid;
  border-width: 14px 0 14px 22px; border-color: transparent transparent transparent #f2f2f2; }
.media .clip:hover .overlay span { background: var(--accent); }
section.sp.playing .overlay { opacity: 0; }
.media .view { border: 1px solid var(--hairline); border-radius: 14px; padding: 14px 10px 6px;
  cursor: pointer; }
.media .view svg { width: 100%; height: auto; display: block; }
.controls { display: flex; align-items: center; gap: 16px; margin-top: 16px; }
.controls button { font-family: "Saira", sans-serif; font-size: 14px; letter-spacing: 0.08em;
  text-transform: uppercase; color: #f2f2f2; background: var(--accent); border: 0;
  border-radius: 999px; padding: 9px 22px; cursor: pointer; min-width: 104px; }
.controls button:hover { background: #056b2f; }
.controls .speed { display: flex; gap: 4px; }
.controls .speed button { min-width: 0; padding: 7px 12px; font-size: 13px;
  background: transparent; color: var(--muted); border: 1px solid var(--hairline);
  text-transform: none; letter-spacing: 0.02em; }
.controls .speed button:hover { background: transparent; color: var(--text);
  border-color: var(--text); }
.controls .speed button[aria-pressed=true] { color: var(--text); border-color: var(--accent);
  background: rgba(6, 125, 55, 0.25); }
.controls input[type=range] { flex: 1; -webkit-appearance: none; appearance: none;
  height: 2px; background: var(--hairline); border-radius: 2px; outline: none; }
.controls input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 14px;
  height: 14px; border-radius: 50%; background: var(--accent); border: 2px solid var(--text);
  cursor: pointer; }
.controls input[type=range]::-moz-range-thumb { width: 12px; height: 12px; border-radius: 50%;
  background: var(--accent); border: 2px solid var(--text); cursor: pointer; }
.controls .time { font-family: "Saira", sans-serif; font-variant-numeric: tabular-nums;
  color: var(--muted); min-width: 64px; text-align: right; }
.lower { display: grid; grid-template-columns: 1.15fr 1fr; gap: 24px; margin-top: 20px; }
.lower .chart { width: 100%; height: auto; display: block; }
.stats { display: grid; grid-template-columns: 1fr 1fr; gap: 0 20px; align-content: start; }
.stats .stat { padding: 10px 0; }
.stats .stat .num { font-size: 32px; }
.stats .stat .label { font-size: 13px; margin-top: 4px; }
.legend { margin-top: 12px; font-size: 13px; display: flex; flex-wrap: wrap; gap: 8px 20px; }
.legend .key { display: inline-flex; align-items: center; gap: 8px; white-space: nowrap; }
.deep { border-top: 1px solid var(--hairline); padding-top: 28px; }
.deep h2 { font-size: 28px; }
.deep table { width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 14px; }
.deep td { padding: 9px 0; border-bottom: 1px solid var(--hairline); }
.deep td.muted { color: var(--muted); }
.note { margin-top: 40px; max-width: 900px; }
footer { margin-top: 28px; font-size: 12px; color: var(--muted); }
@media (max-width: 1100px) { .media, .lower { grid-template-columns: 1fr; }
  .hero h1 { font-size: 48px; } }
"""

DEMO_JS = """
document.querySelectorAll('section.sp').forEach(function (sec) {
  var d = JSON.parse(sec.querySelector('script.data').textContent);
  var video = sec.querySelector('video'), svg = sec.querySelector('svg.topview');
  var range = sec.querySelector('input[type=range]'), btn = sec.querySelector('button.play');
  var out = sec.querySelector('.time'), cursor = sec.querySelector('[data-cursor]');
  var bands = svg.querySelector('g.bands'), marks = svg.querySelector('g.marks');
  var ball = svg.querySelector('.ball'), els = [];
  svg.querySelectorAll('[data-i]').forEach(function (el) { els[+el.dataset.i] = el; });
  var duration = d.positions.length / d.fps, lastBand = -1;
  var playing = false, t0 = 0, s0 = 0, useVideo = true, rate = 1;
  video.addEventListener('error', function () { useVideo = false; });
  function place(el, p) {
    if (!p) { el.style.display = 'none'; return; }
    el.style.display = '';
    if (el.tagName === 'rect') {
      el.setAttribute('x', p[0] - 0.9); el.setAttribute('y', p[1] - 0.9);
    } else {
      el.setAttribute('cx', p[0]); el.setAttribute('cy', p[1]);
    }
  }
  function draw(t) {
    var f = Math.max(0, Math.min(d.positions.length - 1, Math.round(t * d.fps)));
    els.forEach(function (el, i) { place(el, d.positions[f][i]); });
    if (ball) { place(ball, d.ball[f]); }
    var bf = Math.max(0, Math.min(d.bands.length - 1, Math.floor(t * d.bands_fps)));
    if (bf !== lastBand) { bands.innerHTML = d.bands[bf]; lastBand = bf; }
    if (marks) { marks.style.opacity = t < 0.08 ? 1 : 0; }
    if (cursor) {
      var c = d.chart, x = c.x0 + (c.x1 - c.x0) * Math.min(t, c.tmax) / c.tmax;
      cursor.setAttribute('x1', x); cursor.setAttribute('x2', x);
      cursor.setAttribute('opacity', t > 0 ? 0.8 : 0);
    }
    range.value = t; out.textContent = '+' + t.toFixed(1) + ' s';
  }
  function now() {
    if (useVideo && video.readyState > 0) { return video.currentTime; }
    return s0 + (performance.now() - t0) / 1000 * rate;
  }
  function stop(t) {
    playing = false; video.pause(); btn.textContent = 'Play';
    sec.classList.remove('playing'); draw(t);
  }
  function loop() {
    if (!playing) { return; }
    var t = now();
    if (t >= duration - 0.02 || (useVideo && video.ended)) { stop(Math.min(t, duration)); return; }
    draw(t); requestAnimationFrame(loop);
  }
  function toggle() {
    if (playing) { stop(now()); return; }
    var t = +range.value >= duration - 0.05 ? 0 : +range.value;
    video.currentTime = t; video.playbackRate = rate; s0 = t; t0 = performance.now();
    playing = true; btn.textContent = 'Pause'; sec.classList.add('playing');
    var p = video.play();
    if (p && p.catch) { p.catch(function () { useVideo = false; }); }
    requestAnimationFrame(loop);
  }
  btn.addEventListener('click', toggle);
  sec.querySelector('.clip').addEventListener('click', toggle);
  sec.querySelector('.view').addEventListener('click', toggle);
  sec.querySelectorAll('.speed button').forEach(function (b) {
    b.addEventListener('click', function () {
      var t = now(); rate = +b.dataset.rate; video.playbackRate = rate;
      s0 = t; t0 = performance.now();
      sec.querySelectorAll('.speed button').forEach(function (o) {
        o.setAttribute('aria-pressed', o === b ? 'true' : 'false');
      });
    });
  });
  range.max = duration;
  range.addEventListener('input', function () {
    var t = +range.value; video.currentTime = t; s0 = t; t0 = performance.now(); draw(t);
  });
  draw(0);
});
"""


def _legend(theme: Theme, doc: DemoDoc) -> str:
    t, a, b = theme.text, theme.team["A"], theme.team["B"]
    icons = [
        (f'<svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="{t}"/></svg>',
         "Attacking side"),
        (f'<svg width="12" height="12"><circle cx="6" cy="6" r="4.4" fill="none" stroke="{t}" '
         'stroke-width="1.6"/></svg>', "Defending side"),
        (f'<svg width="12" height="12"><rect x="1.5" y="1.5" width="9" height="9" rx="1" '
         f'fill="none" stroke="{t}" stroke-width="1.6"/></svg>', "Goalkeeper"),
        (f'<svg width="14" height="12"><rect width="14" height="12" rx="2" '
         f'fill="{theme.accent}"/></svg>', "Space the attacking side reaches first"),
        (f'<svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="{a}"/></svg>',
         doc.team_names["A"]),
        (f'<svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="{b}"/></svg>',
         doc.team_names["B"]),
    ]  # fmt: skip
    keys = "".join(
        f'<span class="key">{icon}<span>{e(label)}</span></span>' for icon, label in icons
    )
    return f'<div class="legend muted">{keys}</div>'


def _band_html(bands: Sequence[tuple[float, str]], theme: Theme) -> str:
    lo, hi = theme.band_opacity
    return "".join(
        f'<path d="{d}" fill="{theme.accent}" fill-opacity="{lo + (hi - lo) * k:.2f}"/>'
        for k, d in bands
    )


def _section(s: DemoSetPiece, doc: DemoDoc, theme: Theme) -> str:
    other = "B" if s.taking == "A" else "A"
    depth = max(view_depth(s.scene), *(view_depth(BoxScene(tuple(
        Marker(p[0], p[1], "A", True, False) for p in row if p is not None), (), (), None))
        for row in s.positions[:: max(1, len(s.positions) // 10)]))  # fmt: skip
    tmax = max(s.curve_t_s) if s.curve_t_s else 1.0
    chart = control_curve_svg(
        s.curve_t_s, s.curve, None, None, theme, attack_colour=theme.team[s.taking],
        defence_colour=theme.team[other], width=CHART_WIDTH, height=190,
    )  # fmt: skip
    data = {
        "fps": s.fps,
        "positions": [[None if p is None else [p[0], p[1]] for p in row] for row in s.positions],
        "ball": [None if p is None else [p[0], p[1]] for p in s.ball],
        "bands_fps": s.bands_fps,
        "bands": [_band_html(b, theme) for b in s.band_frames] or [""],
        "chart": {"x0": PAD_LEFT, "x1": CHART_WIDTH - PAD_RIGHT, "tmax": max(tmax, 1.0)},
    }
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    stats = "".join(
        f'<div class="stat"><div class="num">{e(v)}</div>'
        f'<div class="label muted">{e(k)}</div></div>'
        for v, k in s.stats
    )
    speed = "".join(
        f'<button type="button" data-rate="{r}" aria-pressed="{"true" if r == "1" else "false"}">'
        f"{r}x</button>"
        for r in SPEEDS
    )
    speed = f'<div class="speed" role="group" aria-label="Playback speed">{speed}</div>'
    return (
        f'<section class="sp" id="sp-{e(s.key)}">'
        f'<p class="eyebrow">{e(doc.team_names[s.taking])} attacking</p>'
        f"<h2>{e(s.heading)}</h2>"
        '<div class="media">'
        f'<div class="clip"><video src="{e(s.clip)}" muted playsinline preload="auto"></video>'
        '<div class="overlay" aria-hidden="true"><span></span></div></div>'
        f'<div class="view">{box_view_svg(s.scene, theme, depth_m=depth)}</div></div>'
        '<div class="controls"><button type="button" class="play">Play</button>'
        '<input type="range" min="0" max="10" step="0.04" value="0" '
        'aria-label="Time after the kick">'
        f'<span class="time">+0.0 s</span>{speed}</div>'
        f'<div class="lower"><div><p class="eyebrow">Box control of the attacking side, '
        f"seconds after the kick</p>{chart}{_legend(theme, doc)}</div>"
        f'<div class="stats">{stats}</div></div>'
        f'<script type="application/json" class="data">{payload}</script></section>'
    )


def demo_html(doc: DemoDoc, theme: Theme) -> str:
    """The demo page as one HTML file (the clips are files next to it)."""
    figures = "".join(
        f'<div class="figure"><div class="num">{e(v)}</div><div class="label">{e(k)}</div></div>'
        for v, k in doc.key_figures
    )
    sections = "".join(_section(s, doc, theme) for s in doc.near)
    if not doc.near:
        sections = '<p class="muted">No set piece of the half near the box.</p>'
    deep = ""
    if doc.deep:
        rows = "".join(
            f"<tr><td>{e(t)}</td><td>{e(k)}</td>"
            f'<td class="muted">{e(doc.team_names[team])}</td></tr>'
            for t, k, team in doc.deep
        )
        deep = (
            f'<section class="deep"><h2>Away from the box ({len(doc.deep)})</h2>'
            f'<p class="muted">The ball was not near the box at the kick: no box numbers.</p>'
            f"<table>{rows}</table></section>"
        )
    return (
        f'<!doctype html><html lang="en" class="theme-{theme.name}"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{e(doc.title)}: OpticalPitch</title>"
        f"<style>{font_css()}{base_css(theme)}{DEMO_CSS}</style></head><body><main>"
        f'<div class="top">{logo_svg(theme)}<span class="eyebrow">{e(doc.eyebrow)}</span></div>'
        f'<div class="hero"><p class="eyebrow">Set-piece analysis</p><h1>{e(doc.title)}</h1>'
        f'<p class="lead">{e(doc.intro)}</p></div>'
        f'<div class="figures">{figures}</div>{sections}{deep}'
        f'<p class="note">{e(doc.note)}</p><footer>{e(doc.attribution)}</footer>'
        f"</main><script>{DEMO_JS}</script></body></html>"
    )


def stats_lines(
    shape: Any, box_control: float, marked_within_m: float
) -> tuple[tuple[str, str], ...]:
    """The box numbers at the kick as ``(value, label)``, from a ``KickShape``."""
    line = shape.line_height_m
    return (
        (f"{shape.attackers_box} v {shape.defenders_box}", "attackers v defenders in the box"),
        (f"{shape.attackers_six} v {shape.defenders_six}", "in the six-yard box"),
        ("n/a" if line is None or not np.isfinite(line) else f"{line:.1f} m",
         "defensive line from the goal line"),
        (f"{shape.attackers_marked} of {shape.attackers_box}",
         f"attackers marked (defender within {marked_within_m:g} m)"),
        (f"{100 * box_control:.0f}%", "box control of the attacking side"),
    )  # fmt: skip
