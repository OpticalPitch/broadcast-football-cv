"""Whether a calibration puts the pitch's painted lines where the video shows them.

Every painted straight line (touchlines, goal lines, halfway line, penalty and goal areas)
is sampled every metre on the pitch, away from where other marks cross it. At each sample
the calibration's pitch-to-video mapping gives a short profile across the line, in pitch
metres; along it, a painted line is a pixel brighter and whiter than the pixels about
0.3 m to each side, which are grass. Within a stretch of about 8 m of one line, the offset
that most samples agree on is where the line really is; the supported offset nearest the
calibration's line is taken, so another marking farther off (multi-use pitches carry
several) is not mistaken for it.

A half's offsets are the median over its kick frames, per stretch; a line's is the median
over its stretches. A calibration fitted to points that sit off the visible lines in some
part of the image (132831's released keypoints, 2026-12-03) shows there as a line several
metres from where the calibration puts it.

Pure functions of an image and a mapping; reading frames and logging stay with the caller.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator

from bfcv.pitch import PITCH_LENGTH_M, PITCH_WIDTH_M

ToPitch = Callable[[np.ndarray], np.ndarray]
ToVideo = Callable[[np.ndarray], np.ndarray]

# Marks of a 105 x 68 m pitch (IFAB), metres from the far-left corner.
BOX_DEPTH_M, BOX_HALF_M = 16.5, 20.16
AREA_DEPTH_M, AREA_HALF_M = 5.5, 9.16
CIRCLE_M, SPOT_M = 9.15, 11.0

OFFSETS_M = np.round(np.arange(-12.0, 12.0 + 1e-9, 0.1), 1)  # across a line, metres
MAX_WINDOW_M = 12.0  # a profile reaches at most this far to each side of the line
MIN_WINDOW_M = 1.0  # a sample whose profile would be shorter is not taken
CLEAR_M = 2.0  # samples this close to another mark are not taken
STRETCH_M = 8.0
SIDE_M, MIN_SIDE_PX = 0.3, 3.0  # where the grass either side of a line is looked at
RIDGE_MIN = 12.0  # brightness plus whiteness over the grass from which a pixel is a line
MIN_SUPPORT = 0.4  # share of a stretch's samples that must agree on an offset
GRASS_HUE, GRASS_MIN_SAT = (30, 100), 20  # OpenCV hue (0 to 180) and saturation of grass


@dataclass(frozen=True)
class LineCheck:
    """``team_review.calibration.line_check``.

    Attributes:
        max_m: a half is flagged when a line sits farther than this (median over its
            stretches) from where the calibration puts it.
        min_stretches: a line found in fewer stretches is not judged.
    """

    max_m: float = 3.0
    min_stretches: int = 3

    KEYS = frozenset({"max_m", "min_stretches"})

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> LineCheck:
        d = d or {}
        if unknown := sorted(set(d) - cls.KEYS):
            raise ValueError(f"calibration.line_check: unknown keys {unknown}")
        cfg = cls(float(d.get("max_m", 3.0)), int(d.get("min_stretches", 3)))
        if cfg.max_m <= 0 or cfg.min_stretches < 1:
            raise ValueError("calibration.line_check: max_m > 0, min_stretches >= 1")
        return cfg


class Segment(NamedTuple):
    """A painted straight line: ``axis`` is the coordinate it holds at ``at`` (``"x"``:
    a line across the pitch), from ``lo`` to ``hi`` along the other."""

    name: str
    axis: str
    at: float
    lo: float
    hi: float


class Arc(NamedTuple):
    """A painted arc: centre, radius, and the side of ``x = keep_x`` it is drawn on
    (+1 beyond, -1 short of, 0 the whole circle)."""

    cx: float
    cy: float
    r: float
    keep_x: float
    side: int


class Sample(NamedTuple):
    """A point of a painted line: ``t`` along it, profile ``window`` metres each side."""

    line: str
    axis: str
    at: float
    t: float
    window: float


def painted_lines(
    length: float = PITCH_LENGTH_M, width: float = PITCH_WIDTH_M
) -> tuple[list[Segment], list[Arc]]:
    """The straight lines (named) and arcs of a pitch."""
    mid = width / 2
    box, area = (mid - BOX_HALF_M, mid + BOX_HALF_M), (mid - AREA_HALF_M, mid + AREA_HALF_M)
    segments = [
        Segment("far touchline", "y", 0.0, 0.0, length),
        Segment("near touchline", "y", width, 0.0, length),
        Segment("left goal line", "x", 0.0, 0.0, width),
        Segment("right goal line", "x", length, 0.0, width),
        Segment("halfway line", "x", length / 2, 0.0, width),
        Segment("left box", "x", BOX_DEPTH_M, *box),
        Segment("right box", "x", length - BOX_DEPTH_M, *box),
        Segment("left box far", "y", box[0], 0.0, BOX_DEPTH_M),
        Segment("left box near", "y", box[1], 0.0, BOX_DEPTH_M),
        Segment("right box far", "y", box[0], length - BOX_DEPTH_M, length),
        Segment("right box near", "y", box[1], length - BOX_DEPTH_M, length),
        Segment("left area", "x", AREA_DEPTH_M, *area),
        Segment("right area", "x", length - AREA_DEPTH_M, *area),
        Segment("left area far", "y", area[0], 0.0, AREA_DEPTH_M),
        Segment("left area near", "y", area[1], 0.0, AREA_DEPTH_M),
        Segment("right area far", "y", area[0], length - AREA_DEPTH_M, length),
        Segment("right area near", "y", area[1], length - AREA_DEPTH_M, length),
    ]
    arcs = [
        Arc(length / 2, mid, CIRCLE_M, 0.0, 0),
        Arc(SPOT_M, mid, CIRCLE_M, BOX_DEPTH_M, 1),
        Arc(length - SPOT_M, mid, CIRCLE_M, length - BOX_DEPTH_M, -1),
    ]
    return segments, arcs


def _points(axis: str, at: float, t: float, d: np.ndarray) -> np.ndarray:
    """(n, 2) pitch points ``d`` metres across the line ``axis = at`` at ``t``."""
    if axis == "x":
        return np.c_[at + d, np.full_like(d, t)]
    return np.c_[np.full_like(d, t), at + d]


def _distance(points: np.ndarray, segment: Segment) -> np.ndarray:
    along = 1 if segment.axis == "x" else 0
    across = 1 - along
    t = np.clip(points[:, along], segment.lo, segment.hi)
    return np.hypot(points[:, along] - t, points[:, across] - segment.at)


def _arc_distance(points: np.ndarray, arc: Arc) -> np.ndarray:
    angle = np.arctan2(points[:, 1] - arc.cy, points[:, 0] - arc.cx)
    near = np.c_[arc.cx + arc.r * np.cos(angle), arc.cy + arc.r * np.sin(angle)]
    dist = np.hypot(*(points - near).T)
    if arc.side:
        dist[(near[:, 0] - arc.keep_x) * arc.side <= 0] = np.inf  # inside the box: not drawn
    return dist


def line_samples(
    length: float = PITCH_LENGTH_M, width: float = PITCH_WIDTH_M, step_m: float = 1.0
) -> list[Sample]:
    """The samples of every straight line, each with its profile's half length: half the
    distance across to the nearest other mark, less 0.3 m, at most ``MAX_WINDOW_M``. A
    sample within ``CLEAR_M`` of another mark, or whose window is under ``MIN_WINDOW_M``,
    is not taken."""
    segments, arcs = painted_lines(length, width)
    reach = 2 * (MAX_WINDOW_M + 0.3)  # a mark farther across leaves the window at its cap
    d = np.round(np.arange(-reach, reach + 1e-9, 0.1), 1)
    out = []
    for s in segments:
        others = [o for o in segments if not (o.axis == s.axis and o.at == s.at)]
        for t in np.arange(s.lo + CLEAR_M, s.hi - CLEAR_M + 1e-9, step_m):
            pts = _points(s.axis, s.at, float(t), d)
            near = [_distance(pts, o) for o in others] + [_arc_distance(pts, a) for a in arcs]
            dist = np.min(near, axis=0)
            if dist[np.abs(d) < 1e-9][0] < CLEAR_M:
                continue
            crossed = np.abs(d[dist < 0.15])
            window = min(MAX_WINDOW_M, crossed.min() / 2 - 0.3) if len(crossed) else MAX_WINDOW_M
            if window >= MIN_WINDOW_M:
                out.append(Sample(s.name, s.axis, s.at, float(t), float(window)))
    return out


def stretches(samples: Sequence[Sample]) -> list[list[int]]:
    """Indices of ``samples`` in runs along one line, each at most ``STRETCH_M`` long and
    without a gap of more than 1.5 m."""
    groups: list[list[int]] = []
    for k, s in enumerate(samples):
        cur = groups[-1] if groups else None
        if (
            cur is None
            or samples[cur[0]].line != s.line
            or s.t - samples[cur[0]].t >= STRETCH_M
            or s.t - samples[cur[-1]].t > 1.5
        ):
            groups.append([k])
        else:
            cur.append(k)
    return groups


def video_lookup(
    to_pitch: ToPitch,
    shape: tuple[int, ...],
    step_px: int = 6,
    length: float = PITCH_LENGTH_M,
    width: float = PITCH_WIDTH_M,
    margin_m: float = MAX_WINDOW_M + 3.0,
) -> ToVideo:
    """Pitch metres to video pixels, by inverting ``to_pitch`` over a pixel grid of the
    frame (``shape``); NaN outside what the grid covers. Grid rows the mapping refuses
    (a non-finite position far outside the pitch) are left out."""
    h, w = shape[:2]
    us = np.arange(0, w, step_px, dtype=np.float64)
    px_rows, xy_rows = [], []
    for v in np.arange(0, h, step_px, dtype=np.float64):
        row = np.c_[us, np.full_like(us, v)]
        with np.errstate(all="ignore"):
            try:
                xy = np.asarray(to_pitch(row), dtype=np.float64)
            except ValueError:
                continue
        px_rows.append(row)
        xy_rows.append(xy)
    px, xy = np.concatenate(px_rows), np.concatenate(xy_rows)
    keep = (
        np.isfinite(xy).all(1)
        & (xy[:, 0] > -margin_m)
        & (xy[:, 0] < length + margin_m)
        & (xy[:, 1] > -margin_m)
        & (xy[:, 1] < width + margin_m)
    )
    return LinearNDInterpolator(xy[keep], px[keep])


def ridge_profiles(image: np.ndarray, to_video: ToVideo, samples: Sequence[Sample]) -> np.ndarray:
    """(samples, ``OFFSETS_M``) how much each point across each sample's line looks like
    a painted line: its brightness and whiteness over the grass ``SIDE_M`` to each side
    (at least ``MIN_SIDE_PX``), 0 where either side is not grass or the point is not
    brighter and whiter; NaN outside the sample's window, or for a whole profile that
    leaves the frame."""
    h, w = image.shape[:2]
    out = np.full((len(samples), len(OFFSETS_M)), np.nan)
    for k, s in enumerate(samples):
        sel = np.abs(OFFSETS_M) <= s.window + 1e-9
        d = OFFSETS_M[sel]
        px = np.asarray(to_video(_points(s.axis, s.at, s.t, d)), dtype=np.float64)
        inside = np.isfinite(px).all(1)
        if not (inside.all() and (px >= 0).all() and (px[:, 0] < w - 1).all()
                and (px[:, 1] < h - 1).all()):  # fmt: skip
            continue
        maps = px.astype(np.float32).reshape(-1, 1, 2)
        bgr = cv2.remap(image, maps[..., 0], maps[..., 1], cv2.INTER_LINEAR)
        hue, sat, val = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float).T
        along_px = np.r_[0.0, np.cumsum(np.hypot(*np.diff(px, axis=0).T))]
        side = np.maximum(MIN_SIDE_PX, SIDE_M * np.gradient(along_px, d))
        lo = np.searchsorted(along_px, along_px - side, side="right") - 1
        hi = np.searchsorted(along_px, along_px + side, side="left")
        both = (lo >= 0) & (hi < len(d))
        lo, hi = np.clip(lo, 0, len(d) - 1), np.clip(hi, 0, len(d) - 1)
        is_grass = (hue >= GRASS_HUE[0]) & (hue <= GRASS_HUE[1]) & (sat >= GRASS_MIN_SAT)
        brighter = val - np.maximum(val[lo], val[hi])
        whiter = np.minimum(sat[lo], sat[hi]) - sat
        line = both & is_grass[lo] & is_grass[hi] & (brighter > 0) & (whiter > 0)
        out[k, sel] = np.where(line, brighter + whiter, 0.0)
    return out


def stretch_offsets(
    profiles: np.ndarray, samples: Sequence[Sample], groups: Sequence[Sequence[int]]
) -> np.ndarray:
    """Per stretch of one frame, the offset (metres; positive toward larger ``x`` or
    ``y``) of the line nearest the calibration's that at least ``MIN_SUPPORT`` of its
    samples agree on within 0.2 m; NaN where none do or under half its samples have a
    profile there. A line is a run of offsets so supported; it lies where its support
    peaks (the middle of a tie), so a line some pixels wide is not pulled toward 0."""
    out = np.full(len(groups), np.nan)
    for i, g in enumerate(groups):
        block = profiles[list(g)]
        n = np.isfinite(block).sum(0)
        hits = np.nansum(block >= RIDGE_MIN, 0)
        support = np.where(n >= 0.5 * len(g), hits / np.maximum(n, 1), 0.0)
        padded = np.pad(support, 2)
        agreed = np.max([padded[k : k + len(support)] for k in range(5)], axis=0) >= MIN_SUPPORT
        edges = np.flatnonzero(np.diff(np.r_[0, agreed.astype(int), 0]))
        lines = []
        for start, stop in zip(edges[::2], edges[1::2], strict=True):
            run = np.arange(start, stop)
            top = run[support[run] >= support[run].max() - 1e-9]
            lines.append(float(OFFSETS_M[top].mean()))
        if lines:
            out[i] = min(lines, key=abs)
    return out


def frame_offsets(image: np.ndarray, to_video: ToVideo, samples: Sequence[Sample]) -> np.ndarray:
    """``stretch_offsets`` of one frame."""
    return stretch_offsets(ridge_profiles(image, to_video, samples), samples, stretches(samples))


def line_offsets(
    frames: np.ndarray, samples: Sequence[Sample], min_stretches: int
) -> dict[str, float]:
    """Per line, how far (metres, median over its stretches of their median over the
    (frames, stretches) ``frames``) the visible line sits from the calibration's; NaN
    for a line found in fewer than ``min_stretches`` stretches."""
    groups = stretches(samples)
    names = np.array([samples[g[0]].line for g in groups])
    with np.errstate(all="ignore"):
        found = np.isfinite(frames).any(0)
        per = np.full(len(groups), np.nan)
        per[found] = np.nanmedian(frames[:, found], axis=0)
    out = {}
    for name in dict.fromkeys(names):
        here = np.abs(per[names == name])
        here = here[np.isfinite(here)]
        out[str(name)] = float(np.median(here)) if len(here) >= min_stretches else float("nan")
    return out


def worst_m(lines: Mapping[str, float]) -> float:
    """The largest of ``lines`` that was judged; NaN if none was."""
    judged = [v for v in lines.values() if np.isfinite(v)]
    return max(judged) if judged else float("nan")


def line_flags(lines: Mapping[str, float], check: LineCheck) -> list[str]:
    """``"<line> <offset> m"`` for each judged line farther than ``check.max_m``."""
    return [f"{name} {v:.1f} m" for name, v in lines.items() if np.isfinite(v) and v > check.max_m]
