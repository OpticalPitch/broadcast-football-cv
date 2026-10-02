"""Ball localisation behind `bfcv.interfaces.BallTracker`.

Ported in Step 0, cut point 3, from phase 4 of the thesis ``run_optimized_clip``
(``scripts/run_optimized_pipeline.py`` @ ``v1.0-thesis``) and the helpers it calls in
``scripts/_pipeline_core.py``: ``detect_ball_frame`` (box centre), ``filter_pitch_bounds``,
``interpolate_ball_gaps`` and ``compute_setpiece_ball_position``. The result is one
resting ball position per clip, the row of ``ball_positions.parquet``.

``GatedBallLocator`` (A2) is not a port: it gates every candidate box by a pitch margin
and, for corners, by the distance to a pitch corner before it takes the best box.

``ClickFallbackLocator`` (A2) wraps a locator: where it finds no ball, the analyst's
click on the resting ball is projected instead, flagged as not autonomous.

``KalmanBallTracker`` (A2) is not a port either: a per-frame ball track with velocity
and acceleration, next to the resting position, which it does not change.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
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
from bfcv.interfaces import BallPosition, BallTrack, BallTracker, Detections, Homographies
from bfcv.io import BallClick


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


def pitch_gate(
    xy_m: NDArray[np.float64], margin_m: float, corner_radius_m: float | None
) -> NDArray[np.bool_]:
    """(N,) True for (N, 2) pitch points within ``margin_m`` of the pitch and, if
    ``corner_radius_m`` is set, within that distance of a pitch corner."""
    m = margin_m
    ok = (
        (xy_m[:, 0] >= -m)
        & (xy_m[:, 0] <= PITCH_LENGTH_M + m)
        & (xy_m[:, 1] >= -m)
        & (xy_m[:, 1] <= PITCH_WIDTH_M + m)
    )
    if corner_radius_m is not None:
        dist = np.linalg.norm(xy_m[:, None, :] - PITCH_CORNERS_M[None, :, :], axis=2)
        ok &= dist.min(axis=1) <= corner_radius_m
    return ok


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
        return pitch_gate(xy_m, self._margin, self._corner_radius)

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


class ClickFallbackLocator:
    """``BallTracker`` for A2: the wrapped locator, else the analyst's click.

    A clip keeps the wrapped locator's result whenever there is one, so autonomous
    clips are unchanged. Otherwise a click on the clip, if any, is projected with
    the homography of the frame it was made on and returned with
    ``autonomous=False``.
    """

    def __init__(self, inner: BallTracker, clicks: Mapping[str, BallClick]) -> None:
        self._inner = inner
        self._clicks = clicks

    def locate(
        self, clip_id: str, detections: Detections, homographies: Homographies
    ) -> BallPosition | None:
        """The wrapped locator's position, else the click's, else None.

        Raises:
            ValueError: if the click's frame has no valid homography.
        """
        ball = self._inner.locate(clip_id, detections, homographies)
        click = self._clicks.get(clip_id)
        if ball is not None or click is None:
            return ball
        H = valid_by_frame(homographies).get(click.frame_idx)
        if H is None:
            raise ValueError(
                f"{clip_id}: ball click on frame {click.frame_idx}, which has no valid homography"
            )
        xy = project_points(H, np.array([[click.x_px, click.y_px]], dtype=np.float64))
        return BallPosition(
            clip_id=clip_id,
            x_m=float(xy[0, 0]),
            y_m=float(xy[0, 1]),
            n_raw_detections=0,
            n_interpolated=0,
            autonomous=False,
        )


@dataclass(frozen=True)
class KalmanBallConfig:
    """A2 per-frame ball track: Kalman filter (Singer model) and RTS smoother.

    Attributes:
        fps: clip frame rate in frames per second; one frame is ``1 / fps`` seconds.
        meas_std_m: std of a projected ball box centre per axis, metres.
        jerk_std_mps3: process noise, std of the jerk held constant over one frame, m/s^3.
        acc_tau_s: time constant in seconds of the decay of the acceleration to 0.
        init_vel_std_mps: std of the velocity when a segment starts (it starts at 0).
        init_acc_std_mps2: std of the acceleration when a segment starts (starts at 0).
        gate_chi2: a candidate is accepted if its squared Mahalanobis distance to the
            predicted position is at most this (2 degrees of freedom).
        max_gap: a segment ends once more than this many consecutive frames have no
            accepted candidate; shorter gaps are filled by the smoother.
    """

    fps: float
    meas_std_m: float
    jerk_std_mps3: float
    acc_tau_s: float
    init_vel_std_mps: float
    init_acc_std_mps2: float
    gate_chi2: float
    max_gap: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> KalmanBallConfig:
        return cls(
            fps=float(d["fps"]),
            meas_std_m=float(d["meas_std_m"]),
            jerk_std_mps3=float(d["jerk_std_mps3"]),
            acc_tau_s=float(d["acc_tau_s"]),
            init_vel_std_mps=float(d["init_vel_std_mps"]),
            init_acc_std_mps2=float(d["init_acc_std_mps2"]),
            gate_chi2=float(d["gate_chi2"]),
            max_gap=int(d["max_gap"]),
        )


# State (6,): [x, vx, ax, y, vy, ay] in m, m/s, m/s^2; the measurement is (x, y) in m.
_H = np.zeros((2, 6))
_H[0, 0] = _H[1, 3] = 1.0


def singer_model(
    dt: float, jerk_std: float, acc_tau: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(6, 6) transition F and process noise Q of one step of ``dt`` seconds.

    Singer model per axis: constant acceleration that decays to 0 with time constant
    ``acc_tau`` (s), so a kick's acceleration does not persist into the flight. Q
    treats the noise as a jerk held constant over the step with std ``jerk_std``
    (m/s^3), independent per axis.
    """
    alpha = 1.0 / acc_tau
    rho = np.exp(-alpha * dt)
    f = np.array(
        [
            [1.0, dt, (alpha * dt - 1.0 + rho) / alpha**2],
            [0.0, 1.0, (1.0 - rho) / alpha],
            [0.0, 0.0, rho],
        ]
    )
    g = np.array([dt**3 / 6.0, dt**2 / 2.0, dt])
    q = np.outer(g, g) * jerk_std**2
    eye = np.eye(2)
    return np.kron(eye, f), np.kron(eye, q)


def rts_smooth(
    x_pred: NDArray[np.float64],
    P_pred: NDArray[np.float64],
    x_filt: NDArray[np.float64],
    P_filt: NDArray[np.float64],
    F: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Rauch-Tung-Striebel smoothed states of one filtered sequence.

    Args:
        x_pred, P_pred: (M, 6), (M, 6, 6) predicted state and covariance per step.
        x_filt, P_filt: (M, 6), (M, 6, 6) filtered state and covariance per step.
        F: (M, 6, 6), ``F[i]`` maps step ``i - 1`` to step ``i`` (``F[0]`` unused).

    Returns:
        (M, 6) smoothed states.
    """
    xs = x_filt.copy()
    for i in range(len(xs) - 2, -1, -1):
        # G = P_filt F^T P_pred^-1, with both covariances symmetric.
        G = np.linalg.solve(P_pred[i + 1], F[i + 1] @ P_filt[i]).T
        xs[i] = x_filt[i] + G @ (xs[i + 1] - x_pred[i + 1])
    return xs


@dataclass
class _Segment:
    """Forward-filter record of one track segment, one entry per frame row."""

    rows: list[int] = field(default_factory=list)
    x_pred: list[NDArray[np.float64]] = field(default_factory=list)
    P_pred: list[NDArray[np.float64]] = field(default_factory=list)
    x_filt: list[NDArray[np.float64]] = field(default_factory=list)
    P_filt: list[NDArray[np.float64]] = field(default_factory=list)
    F: list[NDArray[np.float64]] = field(default_factory=list)
    n_observed: int = 0  # entries up to the last accepted candidate

    def append(
        self,
        row: int,
        x_pred: NDArray[np.float64],
        P_pred: NDArray[np.float64],
        x_filt: NDArray[np.float64],
        P_filt: NDArray[np.float64],
        F: NDArray[np.float64],
        *,
        observed: bool,
    ) -> None:
        self.rows.append(row)
        self.x_pred.append(x_pred)
        self.P_pred.append(P_pred)
        self.x_filt.append(x_filt)
        self.P_filt.append(P_filt)
        self.F.append(F)
        if observed:
            self.n_observed = len(self.rows)

    def smoothed(self) -> tuple[list[int], NDArray[np.float64]]:
        """Rows and smoothed states up to the last observed frame (no extrapolation)."""
        n = self.n_observed
        xs = rts_smooth(
            np.array(self.x_pred[:n]),
            np.array(self.P_pred[:n]),
            np.array(self.x_filt[:n]),
            np.array(self.P_filt[:n]),
            np.array(self.F[:n]),
        )
        return self.rows[:n], xs


class KalmanBallTracker:
    """``BallTrackFilter`` for A2: per-frame ball track with velocity and acceleration.

    Candidates are all ball boxes of a frame with a valid homography, projected by
    their centre and kept within the pitch margin. A segment starts at the
    highest-scoring candidate that also passes the corner gate (the same pick as
    ``GatedBallLocator``), at rest. Afterwards the corner gate is off, since the
    kicked ball leaves the corner, and each frame takes the candidate closest to the
    prediction (Mahalanobis) inside ``gate_chi2``, or none. A segment ends after more
    than ``max_gap`` frames without a candidate; the next start opens a new one. Each
    segment is smoothed (RTS) from its first to its last accepted candidate; frames
    outside every segment are lost.

    Positions are projected on the ground plane, so the speed of a ball in the air
    is its apparent ground-plane speed.
    """

    def __init__(
        self, config: KalmanBallConfig, pitch_margin_m: float, corner_radius_m: float | None
    ) -> None:
        """
        Args:
            config: filter settings.
            pitch_margin_m: keep candidates up to this far outside the pitch.
            corner_radius_m: if set, a segment only starts within this distance of a
                pitch corner (corner kicks); None turns the start gate off.
        """
        self._config = config
        self._margin = pitch_margin_m
        self._corner_radius = corner_radius_m
        self._R = np.eye(2) * config.meas_std_m**2
        self._F1, self._Q1 = singer_model(1.0 / config.fps, config.jerk_std_mps3, config.acc_tau_s)

    def _candidates(
        self, detections: Detections, homographies: Homographies
    ) -> dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """frame_idx -> ((K, 2) pitch metres, (K,) scores) of the margin-gated boxes."""
        H_by_frame = valid_by_frame(homographies)
        out = {}
        for frame_idx in np.unique(detections.frame_idx):
            H = H_by_frame.get(int(frame_idx))
            if H is None:
                continue
            idx = np.flatnonzero(detections.frame_idx == frame_idx)
            xy = project_points(H, box_centre(detections.bbox_xyxy_px[idx]))
            ok = pitch_gate(xy, self._margin, None)
            if ok.any():
                out[int(frame_idx)] = (xy[ok], detections.score[idx][ok])
        return out

    def _predict(
        self, x: NDArray[np.float64], P: NDArray[np.float64], n_steps: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """State and covariance ``n_steps`` frames ahead, and the composite transition."""
        F = np.eye(6)
        for _ in range(n_steps):
            x = self._F1 @ x
            P = self._F1 @ P @ self._F1.T + self._Q1
            F = self._F1 @ F
        return x, P, F

    def _start(
        self, xy: NDArray[np.float64], score: NDArray[np.float64]
    ) -> NDArray[np.float64] | None:
        """(2,) start position: the best candidate past the corner gate, or None."""
        ok = pitch_gate(xy, self._margin, self._corner_radius)
        if not ok.any():
            return None
        return xy[int(np.where(ok, score, -np.inf).argmax())]

    def track(
        self,
        clip_id: str,
        detections: Detections,
        homographies: Homographies,
        frames: NDArray[np.int64],
    ) -> BallTrack:
        """Smoothed per-frame track over ``frames`` (sorted and deduplicated here)."""
        cfg = self._config
        frames = np.unique(np.asarray(frames, dtype=np.int64))
        candidates = self._candidates(detections, homographies)
        observed = np.zeros(len(frames), dtype=bool)
        P0 = np.diag(
            np.tile([cfg.meas_std_m**2, cfg.init_vel_std_mps**2, cfg.init_acc_std_mps2**2], 2)
        )

        segments: list[_Segment] = []
        seg: _Segment | None = None
        last_obs = 0  # frame_idx of the active segment's last accepted candidate
        for i, frame in enumerate(frames):
            cand = candidates.get(int(frame))
            # Frames missing since the last accepted candidate, before this one; frames
            # without an image are not in ``frames`` but count here too.
            if seg is not None and int(frame) - last_obs - 1 > cfg.max_gap:
                segments.append(seg)
                seg = None
            if seg is not None:
                prev = int(frames[seg.rows[-1]])
                x, P, F = self._predict(seg.x_filt[-1], seg.P_filt[-1], int(frame) - prev)
                S = _H @ P @ _H.T + self._R
                z = None
                if cand is not None:
                    innov = cand[0] - (_H @ x)[None, :]
                    d2 = np.einsum("ki,ij,kj->k", innov, np.linalg.inv(S), innov)
                    j = int(d2.argmin())
                    if d2[j] <= cfg.gate_chi2:
                        z = cand[0][j]
                if z is not None:
                    K = np.linalg.solve(S, _H @ P).T  # P H^T S^-1, P and S symmetric
                    x_f = x + K @ (z - _H @ x)
                    A = np.eye(6) - K @ _H
                    P_f = A @ P @ A.T + K @ self._R @ K.T  # Joseph form
                    seg.append(i, x, P, x_f, P_f, F, observed=True)
                    observed[i] = True
                    last_obs = int(frame)
                    continue
                if int(frame) - last_obs <= cfg.max_gap:
                    seg.append(i, x, P, x, P, F, observed=False)
                    continue
                segments.append(seg)
                seg = None
            if cand is None:
                continue
            start = self._start(*cand)
            if start is None:
                continue
            x0 = np.array([start[0], 0.0, 0.0, start[1], 0.0, 0.0])
            seg = _Segment()
            seg.append(i, x0, P0, x0, P0, np.eye(6), observed=True)
            observed[i] = True
            last_obs = int(frame)
        if seg is not None:
            segments.append(seg)

        state = np.full((len(frames), 6), np.nan)
        for s in segments:
            rows, xs = s.smoothed()
            state[rows] = xs
        return BallTrack(
            clip_id=clip_id,
            frame_idx=frames,
            xy_m=state[:, [0, 3]],
            v_mps=state[:, [1, 4]],
            a_mps2=state[:, [2, 5]],
            observed=observed,
            lost=np.isnan(state[:, 0]),
        )
