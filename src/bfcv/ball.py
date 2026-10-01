"""Ball localisation behind `bfcv.interfaces.BallTracker`.

Ported in Step 0, cut point 3, from phase 4 of the thesis ``run_optimized_clip``
(``scripts/run_optimized_pipeline.py`` @ ``v1.0-thesis``) and the helpers it calls in
``scripts/_pipeline_core.py``: ``detect_ball_frame`` (box centre), ``filter_pitch_bounds``,
``interpolate_ball_gaps`` and ``compute_setpiece_ball_position``. The result is one
resting ball position per clip, the row of ``ball_positions.parquet``.

``GatedBallLocator`` (A2) is not a port: it gates every candidate box by a pitch margin
and, for corners, by the distance to a pitch corner before it takes the best box.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.calibration import (
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    on_pitch,
    project_points,
    valid_by_frame,
)
from bfcv.interfaces import BallPosition, Detections, Homographies


@dataclass(frozen=True)
class BallConfig:
    """Thesis resting-ball rules, all in frames.

    Attributes:
        max_interp_gap: gaps of at most this many missing frames are filled linearly.
        rest_frame: the frame taken as is when it has a detection (thesis: frame 1,
            the resting ball at the start of the set piece).
        rest_window_end: otherwise the median over frames ``rest_frame..rest_window_end``;
            if that is empty too, the median over all frames.
    """

    max_interp_gap: int
    rest_frame: int
    rest_window_end: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BallConfig:
        return cls(
            max_interp_gap=int(d["max_interp_gap"]),
            rest_frame=int(d["rest_frame"]),
            rest_window_end=int(d["rest_window_end"]),
        )


def box_centre(bbox_xyxy_px: NDArray[np.float64]) -> NDArray[np.float32]:
    """(N, 2) float32 box centres in pixels, computed in float32 as the thesis did.

    Args:
        bbox_xyxy_px: (N, 4) float64 holding float32 detector values (lossless).
    """
    b = bbox_xyxy_px.astype(np.float32)
    return np.column_stack([(b[:, 0] + b[:, 2]) / 2.0, (b[:, 1] + b[:, 3]) / 2.0])


def interpolate_gaps(ball: pd.DataFrame, max_gap: int) -> pd.DataFrame:
    """Linearly fill gaps of at most ``max_gap`` missing frames.

    Args:
        ball: columns ``frame_idx, x_pitch, y_pitch``, one row per detected frame.
        max_gap: largest number of consecutive missing frames that is filled.

    Returns:
        The rows plus the filled ones, sorted by frame, with a boolean
        ``interpolated`` column.
    """
    if ball.empty:
        return ball.assign(interpolated=pd.Series(dtype=bool))

    df = ball.sort_values("frame_idx").reset_index(drop=True)
    df["interpolated"] = False

    filled: list[dict[str, Any]] = []
    for i in range(len(df) - 1):
        frame_a = int(df.loc[i, "frame_idx"])
        frame_b = int(df.loc[i + 1, "frame_idx"])
        gap = frame_b - frame_a - 1
        if gap < 1 or gap > max_gap:
            continue

        x_a, y_a = df.loc[i, "x_pitch"], df.loc[i, "y_pitch"]
        x_b, y_b = df.loc[i + 1, "x_pitch"], df.loc[i + 1, "y_pitch"]
        for j in range(1, gap + 1):
            t = j / (gap + 1)
            filled.append(
                {
                    "frame_idx": frame_a + j,
                    "x_pitch": x_a + t * (x_b - x_a),
                    "y_pitch": y_a + t * (y_b - y_a),
                    "interpolated": True,
                }
            )

    if filled:
        df = pd.concat([df, pd.DataFrame(filled)], ignore_index=True)
    return df.sort_values("frame_idx").reset_index(drop=True)


def resting_position(ball: pd.DataFrame, cfg: BallConfig) -> tuple[float, float]:
    """Resting ball position in pitch metres, by the thesis frame-priority rule.

    Args:
        ball: columns ``frame_idx, x_pitch, y_pitch``, on-pitch rows only.
        cfg: which frames take priority.

    Raises:
        ValueError: if ``ball`` is empty.
    """
    if ball.empty:
        raise ValueError("No valid ball detections to compute set-piece position.")

    rest = ball[ball["frame_idx"] == cfg.rest_frame]
    if not rest.empty:
        row = rest.iloc[0]
        return float(row["x_pitch"]), float(row["y_pitch"])

    window = ball[ball["frame_idx"].between(cfg.rest_frame, cfg.rest_window_end)]
    if not window.empty:
        return float(window["x_pitch"].median()), float(window["y_pitch"].median())

    return float(ball["x_pitch"].median()), float(ball["y_pitch"].median())


class ThesisBallLocator:
    """``BallTracker`` port: best box per frame, projected, gap-filled, frame priority."""

    def __init__(self, config: BallConfig) -> None:
        self._config = config

    def locate(
        self, clip_id: str, detections: Detections, homographies: Homographies
    ) -> BallPosition | None:
        """Resting ball position, or None if no ball box lands on the pitch.

        Per frame with a valid homography, the highest-scoring box (first on ties)
        is projected by its centre and kept if it lands on the pitch.
        """
        H_by_frame = valid_by_frame(homographies)
        raw: list[dict[str, Any]] = []
        for frame_idx in np.unique(detections.frame_idx):
            H = H_by_frame.get(int(frame_idx))
            if H is None:
                continue
            idx = np.flatnonzero(detections.frame_idx == frame_idx)
            best = idx[detections.score[idx].argmax()]
            # One point per call, as the thesis projected it.
            xy = project_points(H, box_centre(detections.bbox_xyxy_px[best : best + 1]))
            x_m, y_m = float(xy[0, 0]), float(xy[0, 1])
            if on_pitch(x_m, y_m):
                raw.append({"frame_idx": int(frame_idx), "x_pitch": x_m, "y_pitch": y_m})

        if not raw:
            return None
        ball = interpolate_gaps(pd.DataFrame(raw), self._config.max_interp_gap)
        x_m, y_m = resting_position(ball, self._config)
        # No frame_idx: the position is often a median over frames, not a real frame.
        return BallPosition(
            clip_id=clip_id,
            x_m=x_m,
            y_m=y_m,
            n_raw_detections=len(raw),
            n_interpolated=int(ball["interpolated"].sum()),
            autonomous=True,
        )


PITCH_CORNERS_M = np.array(
    [[0.0, 0.0], [PITCH_LENGTH_M, 0.0], [0.0, PITCH_WIDTH_M], [PITCH_LENGTH_M, PITCH_WIDTH_M]]
)


class GatedBallLocator:
    """``BallTracker`` for A2: gate all boxes of a frame, then take the best one.

    Unlike ``ThesisBallLocator``, which takes the best box first and drops the frame
    if that box lands off the pitch, every box is projected and gated, and the
    highest-scoring survivor is the frame's ball. Gap filling and the resting
    position use the thesis rules unchanged.
    """

    def __init__(
        self, config: BallConfig, pitch_margin_m: float, corner_radius_m: float | None
    ) -> None:
        """
        Args:
            config: rest frame rules, as for the thesis locator.
            pitch_margin_m: keep candidates up to this far outside the pitch (a ball
                on the line plus calibration error lands just outside).
            corner_radius_m: if set, keep only candidates within this distance of a
                pitch corner (corner kicks); None turns the gate off.
        """
        self._config = config
        self._margin = pitch_margin_m
        self._corner_radius = corner_radius_m

    def _gate(self, xy_m: NDArray[np.float64]) -> NDArray[np.bool_]:
        """(N,) True for (N, 2) pitch points that pass the margin and corner gates."""
        m = self._margin
        ok = (
            (xy_m[:, 0] >= -m)
            & (xy_m[:, 0] <= PITCH_LENGTH_M + m)
            & (xy_m[:, 1] >= -m)
            & (xy_m[:, 1] <= PITCH_WIDTH_M + m)
        )
        if self._corner_radius is not None:
            dist = np.linalg.norm(xy_m[:, None, :] - PITCH_CORNERS_M[None, :, :], axis=2)
            ok &= dist.min(axis=1) <= self._corner_radius
        return ok

    def locate(
        self, clip_id: str, detections: Detections, homographies: Homographies
    ) -> BallPosition | None:
        """Resting ball position, or None if no box passes the gates in any frame."""
        H_by_frame = valid_by_frame(homographies)
        raw: list[dict[str, Any]] = []
        for frame_idx in np.unique(detections.frame_idx):
            H = H_by_frame.get(int(frame_idx))
            if H is None:
                continue
            idx = np.flatnonzero(detections.frame_idx == frame_idx)
            xy = project_points(H, box_centre(detections.bbox_xyxy_px[idx]))
            ok = self._gate(xy)
            if not ok.any():
                continue
            scores = np.where(ok, detections.score[idx], -np.inf)
            best = int(scores.argmax())
            raw.append(
                {
                    "frame_idx": int(frame_idx),
                    "x_pitch": float(xy[best, 0]),
                    "y_pitch": float(xy[best, 1]),
                }
            )

        if not raw:
            return None
        ball = interpolate_gaps(pd.DataFrame(raw), self._config.max_interp_gap)
        x_m, y_m = resting_position(ball, self._config)
        return BallPosition(
            clip_id=clip_id,
            x_m=x_m,
            y_m=y_m,
            n_raw_detections=len(raw),
            n_interpolated=int(ball["interpolated"].sum()),
            autonomous=True,
        )
