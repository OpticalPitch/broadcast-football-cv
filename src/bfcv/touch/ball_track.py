"""B3 ball track in image pixels: tracklets, a global chain, smoothing and bridging.

The track runs offline over the cached ball boxes of a clip. Three steps:

1. Tracklets. A Kalman filter (Singer model, as the Project 1 tracker, here in pixels)
   follows every ball-like object in parallel, each taking the nearest box in its gate.
2. Chain. A dynamic program over the boxes of all tracklets picks the sequence with the
   highest total score, one box per frame at most; it may leave a tracklet before its
   end and enter another after its start.
3. Smoothing. Each piece of the chain (consecutive boxes of one tracklet) is filtered
   and RTS-smoothed; the frames between two linked pieces are bridged on a straight line.

Positions are image pixels, so a ball in flight needs no projection, and the camera's
motion is part of the velocity. Frame indices are 1-based.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.ball import rts_smooth, singer_model
from bfcv.calibration import project_points, valid_by_frame
from bfcv.interfaces import BallTrackPx, Detections, Homographies
from bfcv.io import ClipInfo


@dataclass(frozen=True)
class ChainBallConfig:
    """Settings of ``ChainBallTracker``.

    Attributes:
        fps: clip frame rate in frames per second.
        min_score: boxes below this score are ignored.
        start_score: a box no tracklet claims opens a new tracklet from this score.
        meas_std_px: std of a ball box centre per axis, pixels.
        jerk_std_pxps3: process noise, std of the jerk held constant over one frame.
        acc_tau_s: time constant in seconds of the decay of the acceleration to 0.
        init_vel_std_pxps: std of the velocity when a tracklet starts (it starts at 0).
        init_acc_std_pxps2: std of the acceleration when a tracklet starts.
        gate_chi2: a box is accepted if its squared Mahalanobis distance to the
            predicted position is at most this (2 degrees of freedom).
        max_gap: a tracklet ends once more than this many consecutive frames have no
            accepted box.
        min_tracklet_len: tracklets with fewer boxes are dropped.
        max_speed_diam_per_frame: two tracklets link only if the ball could cover the
            distance between them, in ball diameters per frame.
        max_bridge: two tracklets link only if at most this many frames lie between
            them; those frames are bridged.
        switch_penalty: cost in score units of a step from one tracklet to a box of
            another that links.
        break_penalty: cost in score units of a jump between boxes that do not link;
            the frames between them are lost.
        static_extent_diam: a tracklet whose path stays within this many ball
            diameters counts as static.
        static_weight: weight factor of a static tracklet.
        static_speed_mps: with homographies, a tracklet whose net speed on the pitch
            plane is below this counts as static instead; None keeps the pixel rule.
        static_min_boxes: boxes with a valid homography the pitch-plane test needs;
            a tracklet with fewer falls back to the pixel rule.
    """

    fps: float
    min_score: float
    start_score: float
    meas_std_px: float
    jerk_std_pxps3: float
    acc_tau_s: float
    init_vel_std_pxps: float
    init_acc_std_pxps2: float
    gate_chi2: float
    max_gap: int
    min_tracklet_len: int
    max_speed_diam_per_frame: float
    max_bridge: int
    switch_penalty: float
    break_penalty: float
    static_extent_diam: float
    static_weight: float
    static_speed_mps: float | None = None
    static_min_boxes: int = 6

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ChainBallConfig:
        speed = d.get("static_speed_mps")
        return cls(
            fps=float(d["fps"]),
            min_score=float(d["min_score"]),
            start_score=float(d["start_score"]),
            meas_std_px=float(d["meas_std_px"]),
            jerk_std_pxps3=float(d["jerk_std_pxps3"]),
            acc_tau_s=float(d["acc_tau_s"]),
            init_vel_std_pxps=float(d["init_vel_std_pxps"]),
            init_acc_std_pxps2=float(d["init_acc_std_pxps2"]),
            gate_chi2=float(d["gate_chi2"]),
            max_gap=int(d["max_gap"]),
            min_tracklet_len=int(d["min_tracklet_len"]),
            max_speed_diam_per_frame=float(d["max_speed_diam_per_frame"]),
            max_bridge=int(d["max_bridge"]),
            switch_penalty=float(d["switch_penalty"]),
            break_penalty=float(d["break_penalty"]),
            static_extent_diam=float(d["static_extent_diam"]),
            static_weight=float(d["static_weight"]),
            static_speed_mps=None if speed is None else float(speed),
            static_min_boxes=int(d.get("static_min_boxes", 6)),
        )


# One row per clip and frame the detector ran on; lost frames have NaN in the state columns.
TRACK_COLUMNS = [
    "split",
    "clip_id",
    "action_class",
    "frame_idx",
    "x_px",
    "y_px",
    "vx_pxps",
    "vy_pxps",
    "ax_pxps2",
    "ay_pxps2",
    "diameter_px",
    "observed",
    "lost",
]

# State (6,): [x, vx, ax, y, vy, ay] in px, px/s, px/s^2; the measurement is (x, y) in px.
_H = np.zeros((2, 6))
_H[0, 0] = _H[1, 3] = 1.0


@dataclass
class Tracklet:
    """The boxes one filter accepted, in frame order.

    Attributes:
        frames: frame index of each box.
        xy_px: (x, y) box centre of each box.
        score: detector score of each box.
        diameter_px: longer side of each box.
    """

    frames: list[int] = field(default_factory=list)
    xy_px: list[NDArray[np.float64]] = field(default_factory=list)
    score: list[float] = field(default_factory=list)
    diameter_px: list[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.frames)

    @property
    def median_diameter_px(self) -> float:
        return float(np.median(self.diameter_px))

    @property
    def extent_px(self) -> float:
        """Diagonal of the bounding box of the path."""
        xy = np.array(self.xy_px)
        return float(np.hypot(*(xy.max(axis=0) - xy.min(axis=0))))


@dataclass
class _Live:
    """A tracklet still being extended, with its filter state at ``frame``."""

    tracklet: Tracklet
    x: NDArray[np.float64]
    P: NDArray[np.float64]
    frame: int


class ChainBallTracker:
    """``ImageBallTracker`` for B3: tracklets, the best chain of them, RTS smoothing."""

    def __init__(self, config: ChainBallConfig) -> None:
        self._config = config
        self._R = np.eye(2) * config.meas_std_px**2
        self._F1, self._Q1 = singer_model(1.0 / config.fps, config.jerk_std_pxps3, config.acc_tau_s)
        self._P0 = np.diag(
            np.tile(
                [config.meas_std_px**2, config.init_vel_std_pxps**2, config.init_acc_std_pxps2**2],
                2,
            )
        )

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

    def _update(
        self, x: NDArray[np.float64], P: NDArray[np.float64], z: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        S = _H @ P @ _H.T + self._R
        K = np.linalg.solve(S, _H @ P).T  # P H^T S^-1, P and S symmetric
        A = np.eye(6) - K @ _H
        return x + K @ (z - _H @ x), A @ P @ A.T + K @ self._R @ K.T  # Joseph form

    def _start(self, frame: int, xy: NDArray[np.float64], score: float, diam: float) -> _Live:
        x0 = np.array([xy[0], 0.0, 0.0, xy[1], 0.0, 0.0])
        return _Live(Tracklet([frame], [xy], [score], [diam]), x0, self._P0.copy(), frame)

    def tracklets(self, detections: Detections, frames: NDArray[np.int64]) -> list[Tracklet]:
        """Step 1: every tracklet of at least ``min_tracklet_len`` boxes, by start frame.

        On each frame the live tracklets take boxes in order of the squared Mahalanobis
        distance to their prediction, one box per tracklet and one tracklet per box.
        """
        cfg = self._config
        keep = detections.score >= cfg.min_score
        frame_of = detections.frame_idx[keep]
        box = detections.bbox_xyxy_px[keep]
        centre = (box[:, :2] + box[:, 2:]) / 2
        diam = (box[:, 2:] - box[:, :2]).max(axis=1) if len(box) else np.zeros(0)
        score = detections.score[keep]

        live: list[_Live] = []
        done: list[Tracklet] = []
        for frame in np.unique(np.asarray(frames, dtype=np.int64)).tolist():
            still: list[_Live] = []
            for t in live:
                if frame - t.tracklet.frames[-1] - 1 > cfg.max_gap:
                    done.append(t.tracklet)
                    continue
                t.x, t.P, _ = self._predict(t.x, t.P, frame - t.frame)
                t.frame = frame
                still.append(t)
            live = still
            idx = np.flatnonzero(frame_of == frame)
            claimed: set[int] = set()
            if len(idx) and live:
                pairs = []
                for ti, t in enumerate(live):
                    S_inv = np.linalg.inv(_H @ t.P @ _H.T + self._R)
                    innov = centre[idx] - (_H @ t.x)[None, :]
                    d2 = np.einsum("ki,ij,kj->k", innov, S_inv, innov)
                    # No box further than the ball can fly since the tracklet's last box.
                    last = centre[idx] - t.tracklet.xy_px[-1][None, :]
                    reach = cfg.max_speed_diam_per_frame * (frame - t.tracklet.frames[-1])
                    d2[np.hypot(last[:, 0], last[:, 1]) > reach * t.tracklet.diameter_px[-1]] = (
                        np.inf
                    )
                    pairs += [(float(d), ti, int(j)) for d, j in zip(d2, idx, strict=True)]
                updated: set[int] = set()
                for d, ti, j in sorted(pairs):
                    if d > cfg.gate_chi2 or ti in updated or j in claimed:
                        continue
                    t = live[ti]
                    t.x, t.P = self._update(t.x, t.P, centre[j])
                    t.tracklet.frames.append(frame)
                    t.tracklet.xy_px.append(centre[j])
                    t.tracklet.score.append(float(score[j]))
                    t.tracklet.diameter_px.append(float(diam[j]))
                    updated.add(ti)
                    claimed.add(j)
            for j in idx.tolist():
                if j not in claimed and score[j] >= cfg.start_score:
                    live.append(self._start(frame, centre[j], float(score[j]), float(diam[j])))
        done += [t.tracklet for t in live]
        done = [t for t in done if len(t) >= cfg.min_tracklet_len]
        return sorted(done, key=lambda t: (t.frames[0], t.frames[-1], float(t.xy_px[0][0])))

    def pitch_speed_mps(
        self, tracklet: Tracklet, H_by_frame: Mapping[int, NDArray[np.float64]]
    ) -> float | None:
        """Net speed of a tracklet on the pitch plane in metres per second.

        The box centres are projected with the homography of their frame. The speed is
        the distance between the median position of the first third and of the last
        third of the projected boxes over the time between them, so per-frame
        calibration noise averages out on a long tracklet. For a camera that rotates
        and zooms, a point fixed in the world projects to a fixed pitch position, on
        the ground or not; a ball in the air projects to the wrong place but moves.

        Returns:
            None with fewer than ``static_min_boxes`` boxes on a frame with a valid
            homography and a finite projection.
        """
        frames, xy_m = [], []
        for f, xy in zip(tracklet.frames, tracklet.xy_px, strict=True):
            H = H_by_frame.get(f)
            if H is None:
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                point = project_points(H, xy[None, :])[0]
            if np.isfinite(point).all():
                frames.append(f)
                xy_m.append(point)
        if len(frames) < max(self._config.static_min_boxes, 3):
            return None
        k = len(frames) // 3
        seconds = (np.median(frames[-k:]) - np.median(frames[:k])) / self._config.fps
        shift = np.median(xy_m[-k:], axis=0) - np.median(xy_m[:k], axis=0)
        return float(np.hypot(*shift) / seconds)

    def is_static(
        self, tracklet: Tracklet, H_by_frame: Mapping[int, NDArray[np.float64]] | None = None
    ) -> bool:
        """True for a tracklet of an object that does not move.

        With homographies and ``static_speed_mps`` set, the test is the net speed on
        the pitch plane, which holds under a camera pan. Otherwise, and for a tracklet
        too short for that, it is a path within ``static_extent_diam`` ball diameters
        in the image.
        """
        cfg = self._config
        if H_by_frame is not None and cfg.static_speed_mps is not None:
            speed = self.pitch_speed_mps(tracklet, H_by_frame)
            if speed is not None:
                return speed < cfg.static_speed_mps
        return tracklet.extent_px <= cfg.static_extent_diam * tracklet.median_diameter_px

    def _reachable(self, steps: Any, dist_px: Any, diam_px: Any) -> Any:
        """The link rule: at most ``max_bridge`` frames between, within the top ball speed."""
        cfg = self._config
        in_time = (steps >= 1) & (steps - 1 <= cfg.max_bridge)
        return in_time & (dist_px <= cfg.max_speed_diam_per_frame * diam_px * steps)

    def links(self, a: Tracklet, b: Tracklet) -> bool:
        """True if ``b`` can continue ``a``: close enough in time and reachable."""
        diam = (a.median_diameter_px + b.median_diameter_px) / 2
        dist = float(np.hypot(*(b.xy_px[0] - a.xy_px[-1])))
        return bool(self._reachable(b.frames[0] - a.frames[-1], dist, diam))

    def chain(
        self, tracklets: list[Tracklet], homographies: Homographies | None = None
    ) -> list[list[Tracklet]]:
        """Step 2: the best chain, as runs of linked pieces in time order.

        The chain is a sequence of tracklet boxes, at most one per frame. It maximises
        the summed box scores (times ``static_weight`` for the boxes of a static
        tracklet) minus the costs of its steps: the next box of the same tracklet is
        free, a box of another tracklet under the link rule costs ``switch_penalty``,
        any other jump ``break_penalty``. A piece is a ``Tracklet`` of consecutive
        chosen boxes of one tracklet; a run is a sequence of pieces without a break.
        """
        cfg = self._config
        if not tracklets:
            return []
        tid = np.concatenate([np.full(len(t), i) for i, t in enumerate(tracklets)])
        box = np.concatenate([np.arange(len(t)) for t in tracklets])
        frame = np.concatenate([np.array(t.frames) for t in tracklets])
        order = np.lexsort((box, tid, frame))
        tid, box, frame = tid[order], box[order], frame[order]
        xy = np.concatenate([np.array(t.xy_px) for t in tracklets])[order]
        H_by_frame = None if homographies is None else valid_by_frame(homographies)
        static = [self.is_static(t, H_by_frame) for t in tracklets]
        factor = np.where(static, cfg.static_weight, 1.0)
        reward = np.concatenate([np.array(t.score) for t in tracklets])[order] * factor[tid]
        diam = np.array([t.median_diameter_px for t in tracklets])
        node_of = {(int(t), int(b)): n for n, (t, b) in enumerate(zip(tid, box, strict=True))}

        n_nodes = len(frame)
        best = reward.copy()
        prev = np.full(n_nodes, -1)
        broke = np.zeros(n_nodes, dtype=bool)  # the step into the node is a break
        first_of_frame = np.searchsorted(frame, frame, side="left")
        top = np.full(n_nodes, -1)  # best node among nodes 0..n, by ``best``
        for n in range(n_nodes):
            hi = int(first_of_frame[n])  # nodes before ``hi`` are on earlier frames
            if box[n] > 0:
                m = node_of[(int(tid[n]), int(box[n]) - 1)]
                if best[m] + reward[n] > best[n]:
                    best[n], prev[n] = best[m] + reward[n], m
            lo = int(np.searchsorted(frame, frame[n] - cfg.max_bridge - 1, side="left"))
            if hi > lo:
                steps = frame[n] - frame[lo:hi]
                dist = np.hypot(*(xy[lo:hi] - xy[n]).T)
                ok = self._reachable(steps, dist, (diam[tid[lo:hi]] + diam[tid[n]]) / 2)
                total = np.where(ok, best[lo:hi] - cfg.switch_penalty, -np.inf)
                m = int(np.argmax(total))
                if total[m] + reward[n] > best[n]:
                    best[n], prev[n] = total[m] + reward[n], lo + m
            if hi > 0:
                m = int(top[hi - 1])
                if best[m] - cfg.break_penalty + reward[n] > best[n]:
                    best[n], prev[n], broke[n] = best[m] - cfg.break_penalty + reward[n], m, True
            top[n] = n if n == 0 or best[n] > best[top[n - 1]] else top[n - 1]

        picked: list[int] = []
        k = int(top[-1])
        while k >= 0:
            picked.append(k)
            k = int(prev[k])
        picked.reverse()

        runs: list[list[Tracklet]] = []
        last = -1
        for n in picked:
            t, b = tracklets[int(tid[n])], int(box[n])
            same = last >= 0 and tid[last] == tid[n] and box[last] + 1 == box[n]
            if last < 0 or broke[n]:
                runs.append([Tracklet()])
            elif not same:
                runs[-1].append(Tracklet())
            piece = runs[-1][-1]
            piece.frames.append(t.frames[b])
            piece.xy_px.append(t.xy_px[b])
            piece.score.append(t.score[b])
            piece.diameter_px.append(t.diameter_px[b])
            last = n
        return runs

    def _smooth(
        self, tracklet: Tracklet, frames: NDArray[np.int64]
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Step 3: rows of ``frames`` and (M, 6) smoothed states from the first to the
        last box of a tracklet; frames without a box are predicted through."""
        z_of = dict(zip(tracklet.frames, tracklet.xy_px, strict=True))
        first, last = tracklet.frames[0], tracklet.frames[-1]
        rows = np.flatnonzero((frames >= first) & (frames <= last))
        x, P = np.array([z_of[first][0], 0.0, 0.0, z_of[first][1], 0.0, 0.0]), self._P0.copy()
        x_pred, P_pred, x_filt, P_filt, Fs = [x], [P], [x], [P], [np.eye(6)]
        for prev_row, row in zip(rows, rows[1:], strict=False):
            x, P, F = self._predict(x, P, int(frames[row] - frames[prev_row]))
            x_pred.append(x)
            P_pred.append(P)
            Fs.append(F)
            z = z_of.get(int(frames[row]))
            if z is not None:
                x, P = self._update(x, P, z)
            x_filt.append(x)
            P_filt.append(P)
        xs = rts_smooth(
            np.array(x_pred), np.array(P_pred), np.array(x_filt), np.array(P_filt), np.array(Fs)
        )
        return rows, xs

    def track(
        self,
        clip_id: str,
        detections: Detections,
        frames: NDArray[np.int64],
        homographies: Homographies | None = None,
    ) -> BallTrackPx:
        """Smoothed per-frame track over ``frames`` (sorted and deduplicated here).

        ``homographies`` only serve the static test of the chain; the track stays in
        image pixels.

        Each piece of the chain is smoothed on its own, so the change of motion where
        one piece ends and the next begins (a touch, a bounce) is kept. The frames
        between two linked pieces are bridged on a straight line at constant velocity;
        the frames between runs are lost.
        """
        frames = np.unique(np.asarray(frames, dtype=np.int64))
        state = np.full((len(frames), 6), np.nan)
        diameter = np.full(len(frames), np.nan)
        observed = np.zeros(len(frames), dtype=bool)
        row_of = {int(f): i for i, f in enumerate(frames)}
        dt = 1.0 / self._config.fps
        for run in self.chain(self.tracklets(detections, frames), homographies):
            end_row: int | None = None
            for t in run:
                rows, xs = self._smooth(t, frames)
                state[rows] = xs
                for f, d in zip(t.frames, t.diameter_px, strict=True):
                    observed[row_of[f]] = True
                    diameter[row_of[f]] = d
                if end_row is not None and rows[0] - end_row > 1:
                    gap = np.arange(end_row + 1, rows[0])
                    span = float(frames[rows[0]] - frames[end_row])
                    a_xy, b_xy = state[end_row, [0, 3]], state[rows[0], [0, 3]]
                    w = (frames[gap] - frames[end_row]) / span
                    state[gap] = 0.0
                    state[np.ix_(gap, [0, 3])] = a_xy + w[:, None] * (b_xy - a_xy)
                    state[np.ix_(gap, [1, 4])] = (b_xy - a_xy) / (span * dt)
                end_row = int(rows[-1])
        return BallTrackPx(
            clip_id=clip_id,
            frame_idx=frames,
            xy_px=state[:, [0, 3]],
            v_pxps=state[:, [1, 4]],
            a_pxps2=state[:, [2, 5]],
            diameter_px=diameter,
            observed=observed,
            lost=np.isnan(state[:, 0]),
        )


def track_rows(clip: ClipInfo, track: BallTrackPx) -> pd.DataFrame:
    """The track of one clip as ``TRACK_COLUMNS`` rows."""
    rows = pd.DataFrame(
        {
            "split": clip.split,
            "clip_id": clip.clip_id,
            "action_class": clip.action_class,
            "frame_idx": track.frame_idx,
            "x_px": track.xy_px[:, 0],
            "y_px": track.xy_px[:, 1],
            "vx_pxps": track.v_pxps[:, 0],
            "vy_pxps": track.v_pxps[:, 1],
            "ax_pxps2": track.a_pxps2[:, 0],
            "ay_pxps2": track.a_pxps2[:, 1],
            "diameter_px": track.diameter_px,
            "observed": track.observed,
            "lost": track.lost,
        }
    )
    return rows[TRACK_COLUMNS]
