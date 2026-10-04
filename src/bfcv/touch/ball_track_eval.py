"""Score a per-frame ball position in image pixels against the ground-truth ball boxes (B3).

A position is a hit if it lies within one ball diameter (the longer side of the
ground-truth box) of the ground-truth ball centre. Counts are taken per clip and pooled
before any ratio. Frame indices are 1-based.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields

import numpy as np
from numpy.typing import NDArray

from bfcv.io import ClipInfo
from bfcv.touch.config import TrackPassRule
from bfcv.touch.gt_boxes import GtBall


@dataclass
class TrackCounts:
    """Counts of one clip, or pooled over clips.

    Window counts cover the labelled window; "GT frames" are window frames with a
    ground-truth ball box. The dicts are keyed by the touch radius in frames.

    Attributes:
        n_frames: window frames the positions cover.
        n_tracked: of those, frames with a position.
        n_gt: GT frames.
        n_hit: GT frames with the position on the ball.
        n_off: GT frames with a position off the ball.
        n_observed, n_observed_hit: GT frames with a measured position, and its hits.
        n_bridged, n_bridged_hit: GT frames with a bridged position, and its hits.
        n_lost_run: window frames in runs without a position longer than ``lost_run``.
        errors_px: distance to the ground-truth centre on every GT frame with a position.
        n_touch: labelled touches.
        n_near: frames within the radius of a touch (frames near two touches count twice).
        n_near_tracked: of those, frames with a position.
        n_both_tracked: touches with a position both before and after within the radius.
        n_both_hit: touches with a hit both before and after within the radius.
    """

    n_frames: int = 0
    n_tracked: int = 0
    n_gt: int = 0
    n_hit: int = 0
    n_off: int = 0
    n_observed: int = 0
    n_observed_hit: int = 0
    n_bridged: int = 0
    n_bridged_hit: int = 0
    n_lost_run: int = 0
    errors_px: list[float] = field(default_factory=list)
    n_touch: int = 0
    n_near: dict[int, int] = field(default_factory=dict)
    n_near_tracked: dict[int, int] = field(default_factory=dict)
    n_both_tracked: dict[int, int] = field(default_factory=dict)
    n_both_hit: dict[int, int] = field(default_factory=dict)


def pool(counts: Sequence[TrackCounts]) -> TrackCounts:
    """The sum of the counts of several clips."""
    out = TrackCounts()
    for c in counts:
        for f in fields(TrackCounts):
            value, total = getattr(c, f.name), getattr(out, f.name)
            if isinstance(value, dict):
                for radius, n in value.items():
                    total[radius] = total.get(radius, 0) + n
            elif isinstance(value, list):
                total.extend(value)
            else:
                setattr(out, f.name, total + value)
    return out


def count_clip(
    window: tuple[int, int],
    frame_idx: NDArray[np.int64],
    xy_px: NDArray[np.float64],
    observed: NDArray[np.bool_],
    gt: Mapping[int, GtBall],
    touches: Sequence[int],
    lost_run: int,
    touch_radii: Sequence[int],
) -> TrackCounts:
    """Counts of one clip.

    Args:
        window: first and last labelled frame, inclusive.
        frame_idx: (T,) frames the positions cover, ascending; they may reach past the
            window, so a touch at its edge has frames on both sides.
        xy_px: (T, 2) ball position in image pixels, NaN where there is none.
        observed: (T,) True where the position is a measured box, False where bridged.
        gt: ground-truth ball per frame.
        touches: touch frames.
        lost_run: runs without a position longer than this count as lost-run frames.
        touch_radii: frame radii around a touch.
    """
    tracked: set[int] = set()
    hit: set[int] = set()
    c = TrackCounts(n_touch=len(touches))
    for frame, xy, obs in zip(frame_idx.tolist(), xy_px, observed.tolist(), strict=True):
        if np.isnan(xy).any():
            continue
        tracked.add(frame)
        ball = gt.get(frame)
        if ball is None:
            continue
        cx, cy = ball.centre_px
        error = float(np.hypot(xy[0] - cx, xy[1] - cy))
        on_ball = error <= ball.diameter_px
        if on_ball:
            hit.add(frame)
        if not window[0] <= frame <= window[1]:
            continue
        c.errors_px.append(error)
        if obs:
            c.n_observed += 1
            c.n_observed_hit += on_ball
        else:
            c.n_bridged += 1
            c.n_bridged_hit += on_ball

    in_window = [f for f in frame_idx.tolist() if window[0] <= f <= window[1]]
    gt_frames = [f for f in in_window if f in gt]
    c.n_frames = len(in_window)
    c.n_tracked = sum(f in tracked for f in in_window)
    c.n_gt = len(gt_frames)
    c.n_hit = sum(f in hit for f in gt_frames)
    c.n_off = sum(f in tracked and f not in hit for f in gt_frames)

    run = 0
    for f in [*in_window, None]:
        if f is not None and f not in tracked:
            run += 1
            continue
        if run > lost_run:
            c.n_lost_run += run
        run = 0

    covered = set(frame_idx.tolist())
    for k in touch_radii:
        near = [f for t in touches for f in range(t - k, t + k + 1) if f in covered]
        c.n_near[k] = len(near)
        c.n_near_tracked[k] = sum(f in tracked for f in near)
        for counts, frames in ((c.n_both_tracked, tracked), (c.n_both_hit, hit)):
            counts[k] = sum(
                any(f in frames for f in range(t - k, t))
                and any(f in frames for f in range(t + 1, t + k + 1))
                for t in touches
            )
    return c


def _pct(a: int, b: int) -> str:
    return "   n/a" if b == 0 else f"{100 * a / b:5.1f}%"


def _header(touch_radii: Sequence[int]) -> str:
    names = ["frames", "track", "n_gt", "hit", "off", "err_px", "obshit", "brhit", "brdgd", "lost"]
    for prefix in ("near", "both", "bhit"):
        names += [f"{prefix}{k}" for k in touch_radii]
    return f"{'scope':24s} " + " ".join(f"{n:>6s}" for n in [*names, "touch"])


def _row(scope: str, c: TrackCounts, touch_radii: Sequence[int]) -> str:
    err = f"{np.median(c.errors_px):6.1f}" if c.errors_px else "   n/a"
    cells = [
        f"{c.n_frames:6d}",
        _pct(c.n_tracked, c.n_frames),
        f"{c.n_gt:6d}",
        _pct(c.n_hit, c.n_gt),
        _pct(c.n_off, c.n_gt),
        err,
        _pct(c.n_observed_hit, c.n_observed),
        _pct(c.n_bridged_hit, c.n_bridged),
        _pct(c.n_bridged, c.n_gt),
        _pct(c.n_lost_run, c.n_frames),
        *(_pct(c.n_near_tracked.get(k, 0), c.n_near.get(k, 0)) for k in touch_radii),
        *(_pct(c.n_both_tracked.get(k, 0), c.n_touch) for k in touch_radii),
        *(_pct(c.n_both_hit.get(k, 0), c.n_touch) for k in touch_radii),
        f"{c.n_touch:6d}",
    ]
    return f"{scope:24s} " + " ".join(cells)


def pass_rule_line(scope: str, c: TrackCounts, rule: TrackPassRule) -> str:
    """One line with the three conditions of the pass rule and the verdict."""
    k = rule.touch_radius
    name = f"hit both sides of the touch +-{k}"
    checks = [
        ("hit", c.n_hit, c.n_gt, ">=", rule.min_hit_rate),
        (name, c.n_both_hit.get(k, 0), c.n_touch, ">=", rule.min_touch_hit_both_sides),
        ("off the ball", c.n_off, c.n_gt, "<=", rule.max_off_rate),
    ]
    parts, met = [], True
    for name, a, b, op, bound in checks:
        ratio = a / b if b else float("nan")
        ok = bool(ratio >= bound) if op == ">=" else bool(ratio <= bound)
        met = met and ok
        verdict = "yes" if ok else "no"
        parts.append(f"{name} {100 * ratio:.1f}% ({op} {100 * bound:.0f}%: {verdict})")
    return f"pass rule {scope}: {', '.join(parts)} -> {'met' if met else 'NOT met'}"


def summary_lines(
    runs: Sequence[tuple[ClipInfo, TrackCounts]],
    touch_radii: Sequence[int],
    rule: TrackPassRule,
) -> list[str]:
    """A row per clip, per action class and over all clips, then the pass rule per action.

    Columns: window frames, frames with a position, GT frames, hit and off (of GT
    frames), median error, hit rate of measured and of bridged positions, bridged share
    of GT frames, frames in long lost runs, then per touch radius: frames near a touch
    with a position, touches with a position on both sides, touches with a hit on both.
    """
    lines = [_header(touch_radii)]
    for clip, counts in runs:
        lines.append(_row(f"{clip.clip_id} {clip.action_class[:12]}", counts, touch_radii))
    actions = sorted({clip.action_class for clip, _ in runs})
    pooled = {a: pool([c for clip, c in runs if clip.action_class == a]) for a in actions}
    for action in actions:
        lines.append(_row(f"ALL {action}", pooled[action], touch_radii))
    lines.append(_row("ALL", pool([c for _, c in runs]), touch_radii))
    lines += [pass_rule_line(action, pooled[action], rule) for action in actions]
    return lines
