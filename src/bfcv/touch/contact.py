"""B3 contact rule: where the ball's trajectory changes, and who is at the ball there.

A touch changes the ball's velocity. The trajectory change of a frame is the difference
between the straight-line velocity fitted to the ball positions just before it and just
after it, with the camera's motion taken out, in ball diameters per frame. Candidate
touch frames are its peaks. The baseline takes every candidate as a touch of the player
whose box is nearest the ball. Frame indices are 1-based.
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
from bfcv.touch.config import ContactConfig
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.pose import nearest_players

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
