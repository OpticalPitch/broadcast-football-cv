"""B3 contact rule: where the ball's trajectory changes, and who is at the ball there.

A touch changes the ball's velocity. The trajectory change of a frame is the difference
between the straight-line velocity fitted to the ball positions just before it and just
after it, with the camera's motion taken out, in ball diameters per frame. Candidate
touch frames are its peaks. The baseline takes every candidate as a touch of the player
whose box is nearest the ball. The rule keeps a candidate only if a foot or the head of
a posed player is at the ball, and attributes it to that player and body point. Frame
indices are 1-based.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.interfaces import FrameMotion
from bfcv.io import ClipInfo
from bfcv.touch.ball_series import BallSeries
from bfcv.touch.camera_motion import stabilise
from bfcv.touch.config import ContactConfig, ProximityConfig
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.pose import (
    HEAD,
    L_BIG_TOE,
    L_HEEL,
    N_KEYPOINTS,
    NECK,
    R_BIG_TOE,
    R_HEEL,
    nearest_players,
)

# One row per detected touch. track_id is empty where the frame has no player box;
# body_point and dist_norm are empty for the baseline, which uses no pose.
TOUCH_COLUMNS = [
    "split",
    "clip_id",
    "action_class",
    "frame_idx",
    "track_id",
    "body_point",
    "dist_norm",
    "change_diam_per_frame",
]

# Body points of the rule: a segment between two Halpe26 keypoints each.
BODY_POINTS = {
    "left_foot": (L_HEEL, L_BIG_TOE),
    "right_foot": (R_HEEL, R_BIG_TOE),
    "head": (HEAD, NECK),
}
_KP_XY = [f"kp{i}_{axis}_px" for i in range(N_KEYPOINTS) for axis in ("x", "y")]
_KP_SCORE = [f"kp{i}_score" for i in range(N_KEYPOINTS)]


def _slope(frames: NDArray[np.int64], xy: NDArray[np.float64]) -> NDArray[np.float64]:
    """(2,) least-squares velocity in pixels per frame of positions (N, 2) at ``frames``."""
    t = frames - frames.mean()
    return (t[:, None] * (xy - xy.mean(axis=0))).sum(axis=0) / (t * t).sum()


def trajectory_change(
    series: BallSeries, motion: FrameMotion | None, cfg: ContactConfig
) -> NDArray[np.float64]:
    """Velocity change of the ball at every frame, in ball diameters per frame.

    Only observed positions enter the fits: a bridge is a straight line and would put a
    kink at each of its ends. The positions of a window are mapped into the pixels of
    its first observed frame (``stabilise``), so a camera pan is no velocity change;
    where the motion is not valid over the window, image pixels are used as they are.

    Args:
        series: ball positions of a clip.
        motion: camera motion of the clip, None for image pixels throughout.
        cfg: settings.

    Returns:
        (T,) norm of velocity after minus velocity before, divided by the median
        observed ball diameter of the window; NaN where either side has fewer than
        ``cfg.min_samples`` observed positions.
    """
    change = np.full(len(series), np.nan)
    obs = np.flatnonzero(series.observed)
    obs_frames = series.frame_idx[obs]
    for i, frame in enumerate(series.frame_idx.tolist()):
        lo, hi = np.searchsorted(obs_frames, [frame - cfg.half_window, frame + cfg.half_window + 1])
        idx = obs[lo:hi]
        frames = series.frame_idx[idx]
        before, after = frames <= frame, frames >= frame
        if before.sum() < cfg.min_samples or after.sum() < cfg.min_samples:
            continue
        xy = series.xy_px[idx]
        if motion is not None:
            stable = stabilise(xy, frames, motion)
            xy = xy if stable is None else stable
        dv = _slope(frames[after], xy[after]) - _slope(frames[before], xy[before])
        change[i] = float(np.hypot(*dv)) / float(np.median(series.diameter_px[idx]))
    return change


def candidate_frames(
    frame_idx: NDArray[np.int64], change: NDArray[np.float64], cfg: ContactConfig
) -> NDArray[np.int64]:
    """Indices into ``frame_idx`` of the trajectory change peaks, ascending.

    A peak is a frame at ``cfg.min_change`` or more with no larger value within
    ``cfg.nms_radius`` frames. A run of consecutive frames sharing the peak value (a gap
    at the touch) counts as its middle frame.
    """
    value = np.nan_to_num(change, nan=-np.inf)
    peaks: list[int] = []
    for i in np.flatnonzero(value >= cfg.min_change).tolist():
        near = np.abs(frame_idx - frame_idx[i]) <= cfg.nms_radius
        if value[i] >= value[near].max() or np.isclose(value[i], value[near].max()):
            peaks.append(i)
    middles: list[int] = []
    run: list[int] = []
    for i in peaks:
        if run and i != run[-1] + 1:
            middles.append(run[(len(run) - 1) // 2])
            run = []
        run.append(i)
    if run:
        middles.append(run[(len(run) - 1) // 2])
    return np.array(middles, dtype=np.int64)


def baseline_touches(
    clip: ClipInfo,
    series: BallSeries,
    change: NDArray[np.float64],
    boxes: Mapping[int, Sequence[GtBox]],
    cfg: ContactConfig,
) -> pd.DataFrame:
    """Every candidate frame as a touch of the player whose box is nearest the ball.

    Args:
        clip: the clip.
        series: its ball positions.
        change: (T,) ``trajectory_change`` of the series.
        boxes: player boxes per frame.
        cfg: settings.

    Returns:
        ``TOUCH_COLUMNS`` rows by frame.
    """
    rows = []
    for i in candidate_frames(series.frame_idx, change, cfg).tolist():
        frame = int(series.frame_idx[i])
        x, y = series.xy_px[i]
        picked = (
            [] if np.isnan(x) else nearest_players((float(x), float(y)), boxes.get(frame, ()), 1)
        )
        rows.append(
            {
                "split": clip.split,
                "clip_id": clip.clip_id,
                "action_class": clip.action_class,
                "frame_idx": frame,
                "track_id": picked[0][0].track_id if picked else pd.NA,
                "body_point": pd.NA,
                "dist_norm": np.nan,
                "change_diam_per_frame": float(change[i]),
            }
        )
    return touch_table(rows)


def touch_table(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """``TOUCH_COLUMNS`` with fixed dtypes, also for no row."""
    df = pd.DataFrame(list(rows), columns=TOUCH_COLUMNS)
    return df.astype(
        {
            "split": "string",
            "clip_id": "string",
            "action_class": "string",
            "frame_idx": "int64",
            "track_id": "Int64",
            "body_point": "string",
            "dist_norm": "float64",
            "change_diam_per_frame": "float64",
        }
    )


def segment_distance_px(
    point: NDArray[np.float64], a: NDArray[np.float64], b: NDArray[np.float64]
) -> float:
    """Distance in pixels from ``point`` (2,) to the segment from ``a`` to ``b``."""
    ab = b - a
    length2 = float(ab @ ab)
    w = 0.0 if length2 == 0.0 else float(np.clip((point - a) @ ab / length2, 0.0, 1.0))
    return float(np.linalg.norm(point - (a + w * ab)))


def body_distance_norm(
    ball_xy_px: NDArray[np.float64],
    keypoints_px: NDArray[np.float64],
    score: NDArray[np.float64],
    height_px: float,
    box: GtBox | None,
    cfg: ProximityConfig,
) -> tuple[str, float] | None:
    """The body point of one posed player nearest the ball, and its distance.

    Args:
        ball_xy_px: (2,) ball centre, image pixels.
        keypoints_px: (26, 2) Halpe26 keypoints of the player, image pixels.
        score: (26,) keypoint scores.
        height_px: the player's keypoint height in pixels (``keypoint_height_px``).
        box: the player's box on that frame.
        cfg: settings.

    Returns:
        ``(body point, distance in player heights)``, or None if the height is missing
        or outside ``cfg``'s ratio to the longer box side, or no body point is scored.
    """
    if box is None or np.isnan(height_px):
        return None
    side = max(box.x2_px - box.x1_px, box.y2_px - box.y1_px)
    if side <= 0 or not cfg.min_height_ratio <= height_px / side <= cfg.max_height_ratio:
        return None
    best: tuple[str, float] | None = None
    for name, (i, j) in BODY_POINTS.items():
        if min(score[i], score[j]) < cfg.min_keypoint_score:
            continue
        dist = segment_distance_px(ball_xy_px, keypoints_px[i], keypoints_px[j]) / height_px
        if best is None or dist < best[1]:
            best = (name, dist)
    return best


def contact_candidates(
    clip: ClipInfo,
    series: BallSeries,
    change: NDArray[np.float64],
    pose: pd.DataFrame,
    boxes: Mapping[int, Sequence[GtBox]],
    cfg: ContactConfig,
    proximity: ProximityConfig,
) -> pd.DataFrame:
    """Every candidate frame with the posed player and body point nearest the ball.

    The distance is the smallest over the candidate frame and ``proximity.frame_radius``
    frames before and after it, each with the ball position and the poses of that frame.

    Args:
        clip: the clip.
        series: its ball positions.
        change: (T,) ``trajectory_change`` of the series.
        pose: the clip's rows of a pose table (``bfcv.touch.run.POSE_COLUMNS``).
        boxes: player boxes per frame, for the height bound.
        cfg: trajectory change settings; ``min_change`` is the floor of the candidates.
        proximity: distance settings.

    Returns:
        ``TOUCH_COLUMNS`` rows by frame; ``track_id``, ``body_point`` and ``dist_norm``
        are empty where no usable pose is near the candidate frame.
    """
    row_of = {int(f): i for i, f in enumerate(series.frame_idx)}
    pose_of = {int(f): rows for f, rows in pose.groupby("frame_idx")}
    rows = []
    for i in candidate_frames(series.frame_idx, change, cfg).tolist():
        frame = int(series.frame_idx[i])
        best: tuple[float, int, str] | None = None
        for f in range(frame - proximity.frame_radius, frame + proximity.frame_radius + 1):
            if f not in row_of or f not in pose_of or np.isnan(series.xy_px[row_of[f]]).any():
                continue
            box_of = {b.track_id: b for b in boxes.get(f, ())}
            players = pose_of[f]
            keypoints = players[_KP_XY].to_numpy(dtype=np.float64).reshape(-1, N_KEYPOINTS, 2)
            scores = players[_KP_SCORE].to_numpy(dtype=np.float64)
            heights = players["keypoint_height_px"].to_numpy(dtype=np.float64)
            for k, track_id in enumerate(players["track_id"].tolist()):
                found = body_distance_norm(
                    series.xy_px[row_of[f]],
                    keypoints[k],
                    scores[k],
                    float(heights[k]),
                    box_of.get(int(track_id)),
                    proximity,
                )
                if found is not None and (best is None or found[1] < best[0]):
                    best = (found[1], int(track_id), found[0])
        rows.append(
            {
                "split": clip.split,
                "clip_id": clip.clip_id,
                "action_class": clip.action_class,
                "frame_idx": frame,
                "track_id": pd.NA if best is None else best[1],
                "body_point": pd.NA if best is None else best[2],
                "dist_norm": np.nan if best is None else best[0],
                "change_diam_per_frame": float(change[i]),
            }
        )
    return touch_table(rows)


def select_touches(candidates: pd.DataFrame, min_change: float, max_dist: float) -> pd.DataFrame:
    """The rule: candidates at ``min_change`` or more with a body point within ``max_dist``."""
    keep = (candidates["change_diam_per_frame"] >= min_change) & (
        candidates["dist_norm"] <= max_dist
    )
    return candidates[keep].reset_index(drop=True)
