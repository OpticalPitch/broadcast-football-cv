"""Player velocity from smoothed positions (A3).

Velocity of a row is the slope of a straight line fitted by least squares to its
track's pitch positions within ``window_s`` around the row's frame: a
Savitzky-Golay filter of order 1 that also takes tracks with missing frames (the
missing frames are simply absent samples, not interpolated). The window is
centred where the track allows and one-sided at its ends.

A3 measured this on frames 1 to 31 against GT velocities (plan doc, A3
diagnosis): players at a set piece hardly move, and pipeline velocity is further
from GT than zero for players below 1 m/s, so pitch control keeps zero velocity.
This module is built for the Project 2 handover, where players move.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.interfaces import _check_shape

TRACK_KEYS = ["split", "clip_id", "track_id"]


@dataclass(frozen=True)
class VelocityConfig:
    """Velocity estimation settings.

    Attributes:
        fps: clip frame rate in frames per second; one frame is ``1 / fps`` seconds.
        window_s: seconds, full width of the fit window, centred on the row.
        min_samples: fewer rows of the track inside the window give no velocity.
        max_speed_mps: m/s, a faster fit is taken as a tracking error (an id
            switch or a projection jump) and gives no velocity.
    """

    fps: float
    window_s: float
    min_samples: int
    max_speed_mps: float

    def __post_init__(self) -> None:
        if self.fps <= 0 or self.window_s <= 0 or self.max_speed_mps <= 0:
            raise ValueError("fps, window_s and max_speed_mps must be positive")
        if self.half_window_frames < 1:
            raise ValueError(f"window_s {self.window_s} is under one frame each side")
        if self.min_samples < 2:
            raise ValueError("min_samples must be at least 2 to fit a line")

    @property
    def half_window_frames(self) -> int:
        """Frames each side of the row: ``window_s * fps / 2``, rounded half to even."""
        return round(self.window_s * self.fps / 2)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> VelocityConfig:
        return cls(
            fps=float(d["fps"]),
            window_s=float(d["window_s"]),
            min_samples=int(d["min_samples"]),
            max_speed_mps=float(d["max_speed_mps"]),
        )


@dataclass(frozen=True)
class Velocities:
    """Per-row velocity, in the row order of the input table.

    Attributes:
        v_mps: (N, 2) float64, ``(vx, vy)`` in pitch metres per second; 0 where
            ``valid`` is False, so a consumer that ignores ``valid`` falls back to
            a player at rest.
        valid: (N,) bool, False for rows with too few samples in the window, a
            speed above ``max_speed_mps`` or a negative ``track_id`` (referees
            share ``track_id`` -2 and are not one track).
    """

    v_mps: NDArray[np.float64]
    valid: NDArray[np.bool_]

    def __post_init__(self) -> None:
        n = len(self.valid)
        _check_shape("v_mps", self.v_mps, (n, 2))
        _check_shape("valid", self.valid, (n,))

    def __len__(self) -> int:
        return len(self.valid)


def track_velocity(
    frame_idx: NDArray[np.int64], xy_m: NDArray[np.float64], cfg: VelocityConfig
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Velocity of every row of one track.

    Args:
        frame_idx: (n,) frame index of each row; any order, repeats allowed.
        xy_m: (n, 2) positions in pitch metres.
        cfg: window, frame rate and limits.

    Returns:
        ``(v_mps, valid)``: (n, 2) m/s and (n,) bool, as in ``Velocities``.
    """
    t = np.asarray(frame_idx, dtype=np.float64)
    xy = np.asarray(xy_m, dtype=np.float64)
    # (n, n): row j of each matrix is the fit for row j over the samples k.
    in_window = np.abs(t[None, :] - t[:, None]) <= cfg.half_window_frames
    count = in_window.sum(axis=1)
    t_mean = (in_window * t[None, :]).sum(axis=1) / count
    t_centred = (t[None, :] - t_mean[:, None]) * in_window
    denom = (t_centred**2).sum(axis=1)
    valid = (count >= cfg.min_samples) & (denom > 0)
    slope = np.zeros_like(xy)
    # The centred times sum to 0 per row, so the position mean drops out.
    slope[valid] = (t_centred[valid] @ xy) / denom[valid, None]
    v = slope * cfg.fps
    valid &= np.hypot(v[:, 0], v[:, 1]) <= cfg.max_speed_mps
    v[~valid] = 0.0
    return v, valid


def estimate_velocity(rows: pd.DataFrame, cfg: VelocityConfig) -> Velocities:
    """Velocity of every row, fitted per ``(split, clip_id, track_id)``.

    Args:
        rows: per-frame positions with ``split, clip_id, track_id, frame_idx,
            x_m, y_m`` (pipeline detections or GT detections); the index is not used.
        cfg: window, frame rate and limits.
    """
    n = len(rows)
    v = np.zeros((n, 2))
    valid = np.zeros(n, dtype=bool)
    if n == 0:
        return Velocities(v_mps=v, valid=valid)
    positions = pd.Series(np.arange(n))
    frame_idx = rows["frame_idx"].to_numpy(dtype=np.int64)
    xy = rows[["x_m", "y_m"]].to_numpy(dtype=np.float64)
    keys = rows[TRACK_KEYS].reset_index(drop=True)
    for (_, _, track_id), idx in positions.groupby([keys[k] for k in TRACK_KEYS]):
        if track_id < 0:
            continue
        i = idx.to_numpy()
        v[i], valid[i] = track_velocity(frame_idx[i], xy[i], cfg)
    return Velocities(v_mps=v, valid=valid)
