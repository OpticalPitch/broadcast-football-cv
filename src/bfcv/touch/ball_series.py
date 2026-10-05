"""One ball position per frame in image pixels, from the labels or from the ball track (B3).

The contact rule runs the same code on the ground-truth ball boxes and on the pipeline
ball track; this is the form both are brought into. Frame indices are 1-based.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.interfaces import _check_shape
from bfcv.touch.gt_boxes import GtBall


@dataclass(frozen=True)
class BallSeries:
    """Ball positions of one clip over consecutive frames.

    Attributes:
        clip_id: clip identifier.
        frame_idx: (T,) int64, consecutive frames, ascending.
        xy_px: (T, 2) float64, ball centre in image pixels, NaN where there is none.
        diameter_px: (T,) float64, longer side of the ball box, NaN where not observed.
        observed: (T,) bool, True where the position is a measured box, False where it
            is bridged, interpolated or missing.
    """

    clip_id: str
    frame_idx: NDArray[np.int64]
    xy_px: NDArray[np.float64]
    diameter_px: NDArray[np.float64]
    observed: NDArray[np.bool_]

    def __post_init__(self) -> None:
        t = len(self.frame_idx)
        _check_shape("xy_px", self.xy_px, (t, 2))
        _check_shape("diameter_px", self.diameter_px, (t,))
        _check_shape("observed", self.observed, (t,))

    def __len__(self) -> int:
        return len(self.frame_idx)


def fill_gaps(
    frame_idx: NDArray[np.int64], xy_px: NDArray[np.float64], max_bridge: int
) -> NDArray[np.float64]:
    """Positions with the short runs of missing frames filled on a straight line.

    Args:
        frame_idx: (T,) frames, ascending.
        xy_px: (T, 2) positions, NaN where missing.
        max_bridge: a run of up to this many missing frames between two positions is
            filled; longer runs and runs at either end stay NaN.

    Returns:
        (T, 2) positions; the given ones are unchanged.
    """
    out = xy_px.copy()
    have = np.flatnonzero(~np.isnan(xy_px).any(axis=1))
    for a, b in zip(have[:-1], have[1:], strict=True):
        if b - a < 2 or frame_idx[b] - frame_idx[a] - 1 > max_bridge:
            continue
        w = (frame_idx[a + 1 : b] - frame_idx[a]) / (frame_idx[b] - frame_idx[a])
        out[a + 1 : b] = xy_px[a] + w[:, None] * (xy_px[b] - xy_px[a])
    return out


def from_gt(
    clip_id: str, balls: Mapping[int, GtBall], frame_idx: NDArray[np.int64], max_bridge: int
) -> BallSeries:
    """The ground-truth ball boxes as a series over ``frame_idx``.

    Args:
        clip_id: clip identifier.
        balls: ground-truth ball per frame (``gt_ball_by_frame``).
        frame_idx: (T,) consecutive frames to cover, ascending.
        max_bridge: runs of up to this many frames without a ball box are interpolated
            and marked not observed.
    """
    xy = np.full((len(frame_idx), 2), np.nan)
    diameter = np.full(len(frame_idx), np.nan)
    for i, frame in enumerate(frame_idx.tolist()):
        ball = balls.get(frame)
        if ball is not None:
            xy[i] = ball.centre_px
            diameter[i] = ball.diameter_px
    observed = ~np.isnan(diameter)
    return BallSeries(clip_id, frame_idx, fill_gaps(frame_idx, xy, max_bridge), diameter, observed)


def from_track_rows(clip_id: str, rows: pd.DataFrame, max_bridge: int) -> BallSeries:
    """One clip's rows of a ball track table (``bfcv.touch.ball_track.TRACK_COLUMNS``).

    The track's own bridged positions are kept and stay not observed; lost runs of up
    to ``max_bridge`` frames between two positions are interpolated as well.
    """
    rows = rows.sort_values("frame_idx")
    frame_idx = rows["frame_idx"].to_numpy(dtype=np.int64)
    xy = rows[["x_px", "y_px"]].to_numpy(dtype=np.float64)
    observed = rows["observed"].to_numpy(dtype=bool)
    diameter = np.where(observed, rows["diameter_px"].to_numpy(dtype=np.float64), np.nan)
    return BallSeries(clip_id, frame_idx, fill_gaps(frame_idx, xy, max_bridge), diameter, observed)
