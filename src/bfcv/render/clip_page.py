"""The clip viewer's page: the annotated MP4 with a top view of the whole pitch, a
timeline and a quality strip kept in step with it (``docs/plans/ACTIVE.md``, step 2.5,
section 5.14).

One HTML file, fonts embedded, no network request; the MP4 sits next to it. The payload
has one row per MP4 frame: row k is processed frame ``first + k``, and the page shows row
``floor(t * fps + 1e-6)`` for the video's media time t (``requestVideoFrameCallback``
where the browser has it). The top view shows people only where they have pitch metres
and the ball only where its projection is reliable. The timeline's rows are runs of one
value inside one shot, so its possession row is the spans export clipped to the range.
The totals come from the exports and describe the whole run, not the range shown.

Core dependencies only.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from typing import Any

from bfcv.render.clip_view import FrameOverlay, RunView
from bfcv.render.theme import Theme, base_css, font_css, logo_svg

e = html.escape
SPEEDS = ("0.25", "0.5", "1")
TL_WIDTH = 1100
TL_LABEL = 100
ROW_H, ROW_GAP = 16, 6
PITCH = (105.0, 68.0)
TEAM_CODE = {"A": "A", "B": "B", "referee": "R", "unknown": "U"}
# Timeline colours by row value (theme team colours are filled in per theme).
EMPTY = "#2b2a33"
COLOURS = {
    "main_wide": "#6b6b78",
    "close": EMPTY,
    "other": EMPTY,
    "unknown_view": EMPTY,
    "contested": "#CC79A7",
    "unattributed": "#9a9a9a",
    "unknown": "#4a4955",
    "stopped": "#6b6b78",
    "not_live": EMPTY,
    "not_run": EMPTY,
    "observed": "#f2f2f2",
    "bridged": "#9a9a9a",
    "missing": "#4a4955",
    "rejected": "#D55E00",
    "valid": "#067f38",
    "invalid": "#4a4955",
    "spatial": "#067f38",
    "image": "#F0E442",
    "none": "#4a4955",
}
LABELS = {
    "main_wide": "main camera",
    "close": "close-up",
    "other": "other camera",
    "unknown_view": "unknown view",
    "A": "team A",
    "B": "team B",
    "contested": "contested",
    "unattributed": "unattributed",
    "unknown": "unknown",
    "stopped": "stopped",
    "not_live": "not live view",
    "not_run": "not run",
    "observed": "observed",
    "bridged": "bridged",
    "missing": "missing",
    "rejected": "rejected",
    "valid": "valid",
    "invalid": "invalid",
    "spatial": "spatial",
    "image": "image",
    "none": "none",
}


def _r(v: float, nd: int = 2) -> float:
    return round(float(v), nd)


def _row_values(ovs: Sequence[FrameOverlay]) -> dict[str, list[str]]:
    view = [o.shot_type if o.shot_type != "unknown" else "unknown_view" for o in ovs]
    poss = []
    for o in ovs:
        if o.team_possession is None:
            poss.append("not_run")
        elif o.view_state != "live":
            poss.append("not_live")
        elif o.team_possession == "none":
            poss.append("stopped")
        else:
            poss.append(o.team_possession)
    ball = [o.ball_obs or o.ball_state or "not_run" for o in ovs]
    calib = ["not_run" if o.calib_valid is None else ("valid" if o.calib_valid else "invalid")
             for o in ovs]  # fmt: skip
    evidence = [o.evidence or "not_run" for o in ovs]
    return {"View": view, "Possession": poss, "Ball": ball, "Calibration": calib,
            "Evidence": evidence}  # fmt: skip


def runs(values: Sequence[str], shots: Sequence[int]) -> list[list[Any]]:
    """Maximal runs ``[k0, k1, value]`` (``k1`` exclusive) of one value inside one shot."""
    out: list[list[Any]] = []
    for k, (v, s) in enumerate(zip(values, shots, strict=True)):
        if out and out[-1][2] == v and shots[k - 1] == s:
            out[-1][1] = k + 1
        else:
            out.append([k, k + 1, v])
    return out


def page_payload(view: RunView, ovs: Sequence[FrameOverlay]) -> dict[str, Any]:
    """Everything the page's script needs, one row per MP4 frame (row k is frame
    ``first + k``)."""
    shots = [o.shot_id for o in ovs]
    people = [
        [[p.track_id, TEAM_CODE.get(p.team, "U"), _r(p.pitch_x), _r(p.pitch_y)]
         for p in o.people if p.pitch_x is not None and p.pitch_y is not None]
        for o in ovs
    ]  # fmt: skip
    return {
        "fps": view.fps,
        "first": ovs[0].frame,
        "n": len(ovs),
        "frames": [o.frame for o in ovs],
        "t": [_r(o.t_s, 3) for o in ovs],
        "shot": shots,
        "people": people,
        "ball": [
            None if o.ball_pitch is None else [_r(o.ball_pitch[0]), _r(o.ball_pitch[1])]
            for o in ovs
        ],  # fmt: skip
        "calib": [None if o.calib_valid is None else int(o.calib_valid) for o in ovs],
        "ctrl": [o.controller for o in ovs],
        "rows": [{"name": k, "runs": runs(v, shots)} for k, v in _row_values(ovs).items()],
        "cuts": [k for k in range(1, len(ovs)) if shots[k] != shots[k - 1]],
    }


# ---------------------------------------------------------------------------------------
# SVG


def _colour(value: str, theme: Theme) -> str:
    return theme.team.get(value, COLOURS.get(value, EMPTY))


def pitch_svg(theme: Theme) -> str:
    """The whole pitch, metres as user units, x along the touchline, y across (stored
    coordinates, not turned to an attacking direction)."""
    L, W = PITCH  # noqa: N806
    box_w, six_w = 40.32, 18.32
    paths = [
        f"M0 0H{L}V{W}H0Z",
        f"M{L / 2} 0V{W}",
        f"M0 {(W - box_w) / 2}H16.5V{(W + box_w) / 2}H0",
        f"M{L} {(W - box_w) / 2}H{L - 16.5}V{(W + box_w) / 2}H{L}",
        f"M0 {(W - six_w) / 2}H5.5V{(W + six_w) / 2}H0",
        f"M{L} {(W - six_w) / 2}H{L - 5.5}V{(W + six_w) / 2}H{L}",
        f"M0 {W / 2 - 3.66}H-1.5V{W / 2 + 3.66}H0",
        f"M{L} {W / 2 - 3.66}H{L + 1.5}V{W / 2 + 3.66}H{L}",
        f"M16.5 {W / 2 - 7.31}A9.15 9.15 0 0 1 16.5 {W / 2 + 7.31}",
        f"M{L - 16.5} {W / 2 - 7.31}A9.15 9.15 0 0 0 {L - 16.5} {W / 2 + 7.31}",
    ]
    lines = "".join(f'<path d="{d}"/>' for d in paths)
    return (
        f'<svg id="topview" viewBox="-4 -4 {L + 8} {W + 8}" role="img" '
        'aria-label="Pitch from above">'
        f'<rect x="-4" y="-4" width="{L + 8}" height="{W + 8}" fill="#0f2418"/>'
        f'<g fill="none" stroke="{theme.muted}" stroke-width="0.25">{lines}'
        f'<circle cx="{L / 2}" cy="{W / 2}" r="9.15"/></g>'
        f'<g fill="{theme.muted}"><circle cx="{L / 2}" cy="{W / 2}" r="0.35"/>'
        f'<circle cx="11" cy="{W / 2}" r="0.35"/><circle cx="{L - 11}" cy="{W / 2}" r="0.35"/></g>'
        '<g id="players"></g>'
        f'<text id="nocal" x="{L / 2}" y="{W / 2 - 12}" text-anchor="middle" font-size="4" '
        f'fill="{theme.text}" style="display:none">no calibration on this frame</text>'
        "</svg>"
    )


def timeline_svg(d: Mapping[str, Any], theme: Theme) -> str:
    """The timeline and quality strip: one row per entry of ``d["rows"]``, cut lines,
    and the cursor."""
    n = d["n"]
    x0, x1 = TL_LABEL, TL_WIDTH
    height = len(d["rows"]) * (ROW_H + ROW_GAP) + ROW_GAP

    def x(k: float) -> float:
        return round(x0 + (x1 - x0) * k / n, 2)

    parts = []
    for i, row in enumerate(d["rows"]):
        y = ROW_GAP + i * (ROW_H + ROW_GAP)
        parts.append(
            f'<text x="{x0 - 10}" y="{y + ROW_H - 4}" text-anchor="end" font-size="12" '
            f'fill="{theme.muted}">{e(row["name"])}</text>'
        )
        for a, b, v in row["runs"]:
            parts.append(
                f'<rect x="{x(a)}" y="{y}" width="{max(x(b) - x(a), 0.3):.2f}" height="{ROW_H}" '
                f'fill="{_colour(v, theme)}"><title>{e(LABELS.get(v, v))}</title></rect>'
            )
    for k in d["cuts"]:
        parts.append(
            f'<line x1="{x(k)}" x2="{x(k)}" y1="0" y2="{height}" stroke="{theme.text}" '
            'stroke-width="1" stroke-dasharray="3 2"/>'
        )
    parts.append(
        f'<line id="cursor" x1="{x0}" x2="{x0}" y1="0" y2="{height}" stroke="{theme.accent}" '
        'stroke-width="2"/>'
    )
    return (
        f'<svg id="timeline" viewBox="0 0 {TL_WIDTH} {height}" role="img" '
        f'aria-label="Timeline: click to seek">{"".join(parts)}</svg>'
    )


# ---------------------------------------------------------------------------------------
# The page


CSS = """
main { max-width: 1480px; margin: 0 auto; padding: 28px 36px 56px; }
.top { display: flex; justify-content: space-between; align-items: center; gap: 24px; }
h1 { font-size: 40px; margin-top: 18px; }
.lead { color: var(--muted); margin: 8px 0 0; max-width: 1100px; }
.notice { margin-top: 12px; font-size: 13px; color: var(--text); border-left: 3px solid
  var(--accent); padding-left: 10px; }
.media { display: grid; grid-template-columns: 1.6fr 1fr; gap: 22px; margin-top: 22px;
  align-items: start; }
video { width: 100%; display: block; background: #000; border-radius: 10px;
  border: 1px solid var(--hairline); }
#topview { width: 100%; height: auto; display: block; border-radius: 10px;
  border: 1px solid var(--hairline); }
.controls { display: flex; align-items: center; gap: 10px; margin-top: 12px;
  flex-wrap: wrap; }
.controls button { font-family: "Saira", sans-serif; font-size: 13px; color: var(--text);
  background: transparent; border: 1px solid var(--hairline); border-radius: 999px;
  padding: 6px 14px; cursor: pointer; }
.controls button:hover { border-color: var(--text); }
.controls button.play { background: var(--accent); border-color: var(--accent);
  min-width: 84px; }
.controls button[aria-pressed=true] { border-color: var(--accent); }
#readout { font-family: "Saira", sans-serif; font-variant-numeric: tabular-nums;
  color: var(--muted); margin-left: auto; }
#timeline { width: 100%; height: auto; display: block; margin-top: 18px; cursor: pointer; }
.legend { margin-top: 10px; }
.totals { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0 24px;
  margin-top: 26px; }
.totals .stat .num { font-size: 30px; }
.note { margin-top: 26px; }
"""

JS = """
(function () {
  var d = JSON.parse(document.getElementById('data').textContent);
  var video = document.getElementById('video');
  var layer = document.getElementById('players'), nocal = document.getElementById('nocal');
  var cursor = document.getElementById('cursor'), readout = document.getElementById('readout');
  var timeline = document.getElementById('timeline'), play = document.querySelector('.play');
  var last = -1;
  function kOf(t) {
    var k = Math.floor(t * d.fps + 1e-6);
    return Math.max(0, Math.min(d.n - 1, k));
  }
  function x(k) { return d.tl.x0 + (d.tl.x1 - d.tl.x0) * k / d.n; }
  function draw(k) {
    if (k === last) { return; }
    last = k;
    var h = '', ppl = d.people[k], ctrl = d.ctrl[k];
    for (var i = 0; i < ppl.length; i++) {
      var p = ppl[i], c = d.team[p[1]] || d.team.U;
      h += '<circle cx="' + p[2] + '" cy="' + p[3] + '" r="1.1" fill="' + c + '"/>';
      if (ctrl !== null && p[0] === ctrl) {
        h += '<circle cx="' + p[2] + '" cy="' + p[3] + '" r="2.3" fill="none" stroke="' + c +
          '" stroke-width="0.45"/>';
      }
    }
    var b = d.ball[k];
    if (b) {
      h += '<circle cx="' + b[0] + '" cy="' + b[1] + '" r="0.75" fill="#f2f2f2" ' +
        'stroke="#100f16" stroke-width="0.25"/>';
    }
    layer.innerHTML = h;
    nocal.style.display = d.calib[k] === 0 ? '' : 'none';
    var cx = x(k + 0.5);
    cursor.setAttribute('x1', cx); cursor.setAttribute('x2', cx);
    readout.textContent = 'frame ' + d.frames[k] + '   ' + d.t[k].toFixed(2) + ' s   shot ' +
      d.shot[k];
  }
  function tick() { draw(kOf(video.currentTime)); }
  function seek(k) {
    k = Math.max(0, Math.min(d.n - 1, k));
    video.currentTime = (k + 0.5) / d.fps;
    draw(k);
  }
  if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) {
    var onFrame = function (now, meta) {
      draw(kOf(meta.mediaTime));
      video.requestVideoFrameCallback(onFrame);
    };
    video.requestVideoFrameCallback(onFrame);
  } else {
    (function loop() { tick(); requestAnimationFrame(loop); })();
  }
  video.addEventListener('seeked', tick);
  video.addEventListener('loadeddata', tick);
  // A link to one frame: index.html#frame=<processed frame number>.
  var wanted = /frame=(\d+)/.exec(location.hash);
  if (wanted) {
    video.addEventListener('loadedmetadata', function () { seek(Number(wanted[1]) - d.first); });
  }
  video.addEventListener('play', function () { play.textContent = 'Pause'; });
  video.addEventListener('pause', function () { play.textContent = 'Play'; });
  function toggle() { if (video.paused) { video.play(); } else { video.pause(); } }
  play.addEventListener('click', toggle);
  video.addEventListener('click', toggle);
  document.querySelectorAll('[data-step]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      video.pause(); seek(kOf(video.currentTime) + Number(btn.dataset.step));
    });
  });
  document.querySelectorAll('[data-rate]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      video.playbackRate = Number(btn.dataset.rate);
      document.querySelectorAll('[data-rate]').forEach(function (o) {
        o.setAttribute('aria-pressed', o === btn ? 'true' : 'false');
      });
    });
  });
  timeline.addEventListener('click', function (ev) {
    var r = timeline.getBoundingClientRect();
    var ux = (ev.clientX - r.left) / r.width * d.tl.width;
    if (ux < d.tl.x0) { return; }
    seek(Math.floor((ux - d.tl.x0) / (d.tl.x1 - d.tl.x0) * d.n));
  });
  document.addEventListener('keydown', function (ev) {
    if (ev.key === ' ') { ev.preventDefault(); toggle(); }
    if (ev.key === 'ArrowRight' || ev.key === 'ArrowLeft') {
      ev.preventDefault(); video.pause();
      seek(kOf(video.currentTime) + (ev.key === 'ArrowRight' ? 1 : -1));
    }
  });
  draw(0);
})();
"""


def _pct(share: Mapping[str, Any] | None, key: str = "value") -> str:
    v = None if share is None else share.get(key)
    return "n/a" if v is None else f"{100 * v:.1f}%"


def _totals(view: RunView) -> str:
    if view.stats is None or view.quality is None:
        return '<p class="muted">Possession not run: no exports for this run.</p>'
    s, q = view.stats, view.quality
    shares = s["shares"]
    cover = q.get("ball_observation", {}).get("observed")
    items = [
        (_pct(shares["team_a"]), "team A share of A + B time"),
        (_pct(shares["team_b"]), "team B share of A + B time"),
        (_pct(shares["known_team_of_live_view"]), "live view with a known team"),
        (f"{s['derived_s']['live_view']:.1f} s", "live view"),
        (_pct(cover, "share_of_live_view"), "live view with the ball observed"),
        (_pct(q["calibration_valid"], "share_of_live_view"), "live view with calibration"),
        (_pct(q["evidence"]["spatial"], "share_of_live_view"), "live view decided in metres"),
        (f"{q['unknown_after_cuts']['seconds']:.1f} s", "unknown after cuts"),
    ]
    stats = "".join(
        f'<div class="stat"><div class="num">{e(v)}</div><div class="label">{e(k)}</div></div>'
        for v, k in items
    )
    frames = s["time"]["frames"]
    return (
        f'<p class="eyebrow" style="margin-top:28px">Whole run, all {frames} frames '
        f'(not only the range shown)</p><div class="totals">{stats}</div>'
    )


def _legend(theme: Theme) -> str:
    keys = ["A", "B", "contested", "unattributed", "unknown", "stopped", "not_live",
            "observed", "bridged", "missing", "rejected", "valid", "spatial", "image"]  # fmt: skip
    return (
        '<div class="legend">'
        + "".join(
            f'<span><i class="dot" style="background:{_colour(k, theme)}"></i>{e(LABELS[k])}</span>'
            for k in keys
        )
        + "</div>"
    )


def page_html(view: RunView, ovs: Sequence[FrameOverlay], clip_name: str, theme: Theme) -> str:
    """The page for ``ovs``, playing ``clip_name`` (relative to the page)."""
    d = page_payload(view, ovs)
    d["tl"] = {"x0": TL_LABEL, "x1": TL_WIDTH, "width": TL_WIDTH}
    d["team"] = {"A": theme.team["A"], "B": theme.team["B"], "R": "#9a9a9a", "U": "#f2f2f2"}
    payload = json.dumps(d, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    notice = f"Commercial status: {e(view.commercial_status)}."
    if view.redistribution != "yes-written":
        notice += (
            f" Footage redistribution permission: {e(view.redistribution)}; this page and "
            "its video are not for redistribution."
        )
    first, last = ovs[0], ovs[-1]
    speeds = "".join(
        f'<button type="button" data-rate="{r}" aria-pressed="{"true" if r == "1" else "false"}">'
        f"{r}x</button>"
        for r in SPEEDS
    )
    poss_note = "" if view.possession is not None else (
        '<p class="notice">Possession not run: this run has no possession stage.</p>'
    )  # fmt: skip
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{e(view.run_id)}: OpticalPitch viewer</title>"
        f"<style>{font_css()}{base_css(theme)}{CSS}</style></head><body><main>"
        f'<div class="top">{logo_svg(theme)}<span class="eyebrow">Engine run viewer</span></div>'
        f"<h1>{e(view.run_id)}</h1>"
        f'<p class="lead">{e(str(view.source.get("path", "")))}: frames {first.frame} to '
        f"{last.frame} ({first.t_s:.2f} to {last.t_s:.2f} s), {len(ovs)} frames at "
        f"{view.fps:g} fps.</p>"
        f'<p class="notice">{notice}</p>{poss_note}'
        '<div class="media"><div>'
        f'<video id="video" src="{e(clip_name)}" muted playsinline preload="auto"></video>'
        '<div class="controls"><button type="button" class="play">Play</button>'
        '<button type="button" data-step="-1">Frame back</button>'
        '<button type="button" data-step="1">Frame on</button>'
        f'{speeds}<span id="readout"></span></div></div>'
        f"<div>{pitch_svg(theme)}"
        '<p class="muted" style="font-size:12.5px">From above, stored pitch coordinates '
        "(x along the touchline, y across), not turned to an attacking direction. People "
        "only where their position is in pitch metres; the ball only where its projection is "
        "reliable; a ring marks the player in control.</p></div></div>"
        f"{timeline_svg(d, theme)}{_legend(theme)}"
        '<p class="note">On the video: an ellipse and number per track; a track id is never a '
        "player identity. A dashed ellipse is an interpolated position, a triangle the "
        "player in control, a ring the ball (dashed when bridged), a cross a ball the "
        "possession stage rejected. Dashed lines on the timeline are cuts. Space plays and "
        "pauses; the arrow keys step one frame; <code>#frame=N</code> after the address opens "
        "processed frame N.</p>"
        f"{_totals(view)}"
        f'<script type="application/json" id="data">{payload}</script>'
        f"<script>{JS}</script></main></body></html>"
    )
