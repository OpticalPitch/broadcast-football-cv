"""Ball stage: the ball in the image, one position per processed frame
(``docs/plans/ACTIVE.md``, step 1.5 and section 5.3).

The stage replays the ball boxes of the ``detections`` table through Project 2's chain
tracker (``bfcv.touch.ball_track.ChainBallTracker``: Kalman tracklets of every ball-like
object, a dynamic program that picks the best chain of them, RTS smoothing, straight
bridges between linked pieces) and writes the ``ball_image`` table. No model runs here.

- Shot first: one chain per shot; nothing is bridged across a cut.
- Units (owner decision, 2026-12-11): the stage runs before calibration and follows a
  ball in flight, where a ground-plane projection is wrong, so distances are in ball
  diameters and times in seconds. A shot's diameter is the median longer side of its
  ball boxes from ``start_score`` up (in the pixels the chain runs in); the tracker's
  pixel settings are the diameter settings times it, and its frame counts the second
  settings times the run's frame rate. Pitch metres come with the assembly stage.
- ``compensation`` (the camera motion of the ``camera_motion`` table):

  - ``none``: the chain in image pixels; a tracklet is static when its path stays within
    ``static_extent_diam`` diameters in the image.
  - ``static``: the same chain, but the static test runs on positions with the camera's
    motion removed, so a pan does not turn a fixed object into a moving one.
  - ``full``: tracklets, chain and smoothing run on box centres mapped into the pixels
    of the shot's first frame (diameters scaled by the local zoom), so the motion model
    sees the ball's motion only; the track is mapped back to each frame. A frame without
    valid motion inside a shot is taken as a still camera there (the uncompensated
    chain for that step).

- Rows: ``observed`` where the chain took a box (``det_id`` and ``score_raw`` name it;
  the position is the smoothed one), ``bridged`` on a frame without a box that still has
  a position, ``missing`` elsewhere. ``diameter_px`` is the box's longer side on observed
  rows, interpolated in time on bridged rows. A gap (a run of bridged frames) is of one
  of two kinds: ``predicted`` inside one tracklet (the Kalman filter and smoother
  through at most ``max_gap_s`` without a box) or ``bridge`` between two linked pieces
  (a straight line, at most ``max_bridge_s``).
- Gap rules (step 1.5a, section 5.4), after the chain, which they do not change: a gap
  longer than ``gap_fill_max_s`` turns missing; a bridge turns missing unless its ends
  agree with at most one change of velocity inside it, within ``gap_check_diam`` ball
  diameters (``bridge_residual``). Null switches a rule off. Observed rows never change.

Module-level imports are core dependencies only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.engine import motion as motion_mod
from bfcv.engine import schema
from bfcv.engine.run import EngineError, Stage, StageContext
from bfcv.interfaces import Detections, FrameMotion
from bfcv.touch.ball_track import ChainBallConfig, ChainBallTracker

COMPENSATIONS = ("none", "static", "full")
KEYS = frozenset(
    {
        "compensation",
        "min_score",
        "start_score",
        "meas_std_diam",
        "jerk_std_diamps3",
        "acc_tau_s",
        "init_vel_std_diamps",
        "init_acc_std_diamps2",
        "gate_chi2",
        "max_gap_s",
        "min_tracklet_len",
        "max_speed_diamps",
        "max_bridge_s",
        "switch_penalty",
        "break_penalty",
        "static_extent_diam",
        "static_weight",
        "gap_fill_max_s",
        "gap_check_diam",
    }
)
_NULLABLE = frozenset({"gap_fill_max_s", "gap_check_diam"})
_BOX = ["x1_px", "y1_px", "x2_px", "y2_px"]
_OUT = ["frame", "x_px", "y_px", "diameter_px", "ball_state", "det_id", "score_raw"]
# Diagnostics next to the contract columns (not written to ``ball_image``): the kind of
# gap a bridged row is in ("" elsewhere) and its length in frames (0 elsewhere).
GAP_COLUMNS = ["gap_kind", "gap_frames"]


@dataclass(frozen=True)
class BallParams:
    """The stage's settings (module docstring). Lengths in ball diameters, times in
    seconds; scores are the detector's raw scores."""

    compensation: str
    min_score: float
    start_score: float
    meas_std_diam: float
    jerk_std_diamps3: float
    acc_tau_s: float
    init_vel_std_diamps: float
    init_acc_std_diamps2: float
    gate_chi2: float
    max_gap_s: float
    min_tracklet_len: int
    max_speed_diamps: float
    max_bridge_s: float
    switch_penalty: float
    break_penalty: float
    static_extent_diam: float
    static_weight: float
    gap_fill_max_s: float | None = None
    gap_check_diam: float | None = None

    @classmethod
    def from_dict(cls, d: Any) -> BallParams:
        """Raises ``EngineError`` on a missing, unknown or bad key."""
        if not isinstance(d, Mapping):
            raise EngineError("ball: parameters must be a mapping")
        missing, unknown = sorted(KEYS - set(d)), sorted(set(d) - KEYS)
        if missing or unknown:
            raise EngineError(f"ball: missing keys {missing}, unknown keys {unknown}")
        if d["compensation"] not in COMPENSATIONS:
            raise EngineError(f"ball: compensation must be one of {COMPENSATIONS}")
        p = cls(
            compensation=str(d["compensation"]),
            min_tracklet_len=int(d["min_tracklet_len"]),
            **{k: float(d[k]) for k in KEYS - {"compensation", "min_tracklet_len"} - _NULLABLE},
            **{k: None if d[k] is None else float(d[k]) for k in _NULLABLE},
        )
        if not 0 <= p.min_score <= p.start_score <= 1:
            raise EngineError("ball: 0 <= min_score <= start_score <= 1")
        positive = (
            "meas_std_diam",
            "jerk_std_diamps3",
            "acc_tau_s",
            "init_vel_std_diamps",
            "init_acc_std_diamps2",
            "gate_chi2",
            "max_gap_s",
            "max_speed_diamps",
            "static_extent_diam",
        )
        if bad := [k for k in positive if not getattr(p, k) > 0]:
            raise EngineError(f"ball: {bad} must be over 0")
        if p.min_tracklet_len < 1 or p.max_bridge_s < 0:
            raise EngineError("ball: min_tracklet_len at least 1, max_bridge_s at least 0")
        if p.gap_fill_max_s is not None and not p.gap_fill_max_s >= 0:
            raise EngineError("ball: gap_fill_max_s must be null or at least 0")
        if p.gap_check_diam is not None and not p.gap_check_diam > 0:
            raise EngineError("ball: gap_check_diam must be null or over 0")
        return p

    def chain_config(self, fps: float, diameter_px: float) -> ChainBallConfig:
        """The tracker's settings for a shot at ``fps`` whose ball is ``diameter_px``."""
        d = diameter_px
        return ChainBallConfig(
            fps=fps,
            min_score=self.min_score,
            start_score=self.start_score,
            meas_std_px=self.meas_std_diam * d,
            jerk_std_pxps3=self.jerk_std_diamps3 * d,
            acc_tau_s=self.acc_tau_s,
            init_vel_std_pxps=self.init_vel_std_diamps * d,
            init_acc_std_pxps2=self.init_acc_std_diamps2 * d,
            gate_chi2=self.gate_chi2,
            max_gap=max(0, round(self.max_gap_s * fps)),
            min_tracklet_len=self.min_tracklet_len,
            max_speed_diam_per_frame=self.max_speed_diamps / fps,
            max_bridge=max(0, round(self.max_bridge_s * fps)),
            switch_penalty=self.switch_penalty,
            break_penalty=self.break_penalty,
            static_extent_diam=self.static_extent_diam,
            static_weight=self.static_weight,
        )


def check_params(params: Mapping[str, Any]) -> None:
    BallParams.from_dict(params)


def ball_boxes(detections: pd.DataFrame, min_score: float) -> pd.DataFrame:
    """The ball boxes from ``min_score`` up: ``frame``, ``det_id``, box, ``score_raw``."""
    keep = (detections["cls"] == "ball") & (detections["score_raw"] >= min_score)
    return detections.loc[keep, ["frame", "det_id", *_BOX, "score_raw"]]


def _centres(boxes: pd.DataFrame) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    b = boxes[_BOX].to_numpy(np.float64).reshape(-1, 4)
    centre = (b[:, :2] + b[:, 2:]) / 2
    diam = (b[:, 2:] - b[:, :2]).max(axis=1) if len(b) else np.zeros(0)
    return centre, diam


def _detections(frames: NDArray[np.int64], centre: NDArray[np.float64], diam, score) -> Detections:
    half = np.asarray(diam, dtype=np.float64)[:, None] / 2
    return Detections(
        frame_idx=np.asarray(frames, dtype=np.int64),
        bbox_xyxy_px=np.column_stack([centre - half, centre + half]).reshape(-1, 4),
        score=np.asarray(score, dtype=np.float64),
        class_id=np.zeros(len(frames), dtype=np.int64),
    )


def _chain(
    frames: NDArray[np.int64],
    det_frames: NDArray[np.int64],
    centre: NDArray[np.float64],
    diam: NDArray[np.float64],
    score: NDArray[np.float64],
    det_ids: NDArray[np.int64],
    params: BallParams,
    fps: float,
    motion: FrameMotion | None,
) -> pd.DataFrame:
    """One chain over ``frames`` (ascending) on boxes given by centre and diameter, in
    whatever pixels they are in, with the gap rules applied. Returns ``frame``, ``x``,
    ``y``, ``observed``, ``lost``, ``det_id`` (-1 where not observed), ``gap_kind``,
    ``gap_frames`` (``GAP_COLUMNS``, before the rules removed a gap)."""
    n = len(frames)
    out = pd.DataFrame(
        {
            "frame": frames,
            "x": np.full(n, np.nan),
            "y": np.full(n, np.nan),
            "observed": np.zeros(n, bool),
            "lost": np.ones(n, bool),
            "det_id": np.full(n, -1, dtype=np.int64),
            "gap_kind": np.full(n, "", dtype=object),
            "gap_frames": np.zeros(n, dtype=np.int64),
        }
    )
    starters = diam[score >= params.start_score]
    if n == 0 or len(starters) == 0:
        return out
    tracker = ChainBallTracker(params.chain_config(fps, float(np.median(starters))))
    dets = _detections(det_frames, centre, diam, score)
    runs = tracker.chain(tracker.tracklets(dets, frames), motion)
    track = tracker.track("", dets, frames, motion)
    row_of = {int(f): i for i, f in enumerate(frames)}
    by_frame: dict[int, list[int]] = {}
    for i, f in enumerate(det_frames.tolist()):
        by_frame.setdefault(int(f), []).append(i)
    picked = np.full(n, -1, dtype=np.int64)
    box_diam = np.full(n, np.nan)
    piece_of = np.full(n, -1, dtype=np.int64)  # rows from a piece's first to last box
    n_pieces = 0
    for run in runs:
        for piece in run:
            piece_of[row_of[int(piece.frames[0])] : row_of[int(piece.frames[-1])] + 1] = n_pieces
            n_pieces += 1
            for f, xy in zip(piece.frames, piece.xy_px, strict=True):
                cand = np.asarray(by_frame[int(f)])
                i = cand[int(np.argmin(np.hypot(*(centre[cand] - xy).T)))]
                picked[row_of[int(f)]] = det_ids[i]
                box_diam[row_of[int(f)]] = diam[i]
    out["det_id"] = picked
    out["x"], out["y"] = track.xy_px[:, 0], track.xy_px[:, 1]
    out["observed"], out["lost"] = track.observed, track.lost
    if ((out["det_id"] >= 0) != out["observed"]).any():
        raise EngineError("ball: the chain's observed frames and its boxes disagree")
    _gap_rules(out, track.v_pxps, box_diam, piece_of, params, fps)
    return out


def bridge_residual(
    p_a: NDArray[np.float64],
    v_a: NDArray[np.float64],
    p_b: NDArray[np.float64],
    v_b: NDArray[np.float64],
    duration_s: float,
) -> float:
    """How far a gap's ends are from agreeing with one change of velocity inside it.

    The ball leaves ``p_a`` at ``v_a``; at some time ``t`` in ``[0, duration_s]`` a touch,
    deflection or bounce changes its velocity once, to ``v_b``, at which it reaches
    ``p_b``. Returns the smallest distance ``|p_a + v_a t + v_b (T - t) - p_b|`` over
    ``t`` (pixels; velocities in pixels per second). Constant velocity is ``v_a = v_b``.
    """
    c = p_a + v_b * duration_s - p_b
    u = v_a - v_b
    uu = float(u @ u)
    t = 0.0 if uu == 0 else float(np.clip(-(c @ u) / uu, 0.0, duration_s))
    return float(np.hypot(*(c + u * t)))


def _gap_rules(
    out: pd.DataFrame,
    v_pxps: NDArray[np.float64],
    box_diam: NDArray[np.float64],
    piece_of: NDArray[np.int64],
    params: BallParams,
    fps: float,
) -> None:
    """Label every gap (``gap_kind``, ``gap_frames``), then apply the gap rules in place:
    a gap the rules refuse turns missing (``lost``, no position)."""
    observed = out["observed"].to_numpy()
    gap = ~out["lost"].to_numpy() & ~observed
    if not gap.any():
        return
    frames = out["frame"].to_numpy(np.int64)
    xy = out[["x", "y"]].to_numpy(np.float64)
    max_frames = (
        None if params.gap_fill_max_s is None else math.floor(params.gap_fill_max_s * fps + 1e-9)
    )
    kind = out["gap_kind"].to_numpy(object, copy=True)
    length = out["gap_frames"].to_numpy(np.int64, copy=True)
    drop = np.zeros(len(out), bool)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], gap.astype(np.int8), [0]])))
    for start, stop in zip(edges[::2], edges[1::2], strict=True):  # rows [start, stop)
        a, b = start - 1, stop  # the observed rows at the gap's ends
        if a < 0 or b >= len(out) or not (observed[a] and observed[b]):
            raise EngineError("ball: a gap without an observed row at each end")
        is_bridge = piece_of[start] < 0
        kind[start:stop] = "bridge" if is_bridge else "predicted"
        length[start:stop] = stop - start
        refuse = max_frames is not None and stop - start > max_frames
        if not refuse and is_bridge and params.gap_check_diam is not None:
            residual = bridge_residual(
                xy[a], v_pxps[a], xy[b], v_pxps[b], float(frames[b] - frames[a]) / fps
            )
            refuse = residual > params.gap_check_diam * (box_diam[a] + box_diam[b]) / 2
        drop[start:stop] = refuse
    out["gap_kind"], out["gap_frames"] = kind, length
    out.loc[drop, ["x", "y"]] = np.nan
    out.loc[drop, "lost"] = True


def ball_shot(
    frames: NDArray[np.int64],
    boxes: pd.DataFrame,
    params: BallParams,
    fps: float,
    motion: FrameMotion | None = None,
) -> pd.DataFrame:
    """One shot's ball rows.

    Args:
        frames: the shot's processed frames, ascending.
        boxes: its ball boxes (``ball_boxes``).
        motion: the shot's camera motion (``motion.frame_motion``), over ``frames``;
            needed unless ``params.compensation`` is ``none``.

    Returns:
        ``_OUT`` and ``GAP_COLUMNS`` columns, one row per frame.
    """
    frames = np.asarray(frames, dtype=np.int64)
    if params.compensation != "none":
        if motion is None or not np.array_equal(motion.frame_idx, frames):
            raise EngineError("ball: compensation needs the camera motion of every frame")
    boxes = boxes.sort_values(["frame", "det_id"], kind="stable")
    det_frames = boxes["frame"].to_numpy(np.int64)
    det_ids = boxes["det_id"].to_numpy(np.int64)
    score = boxes["score_raw"].to_numpy(np.float64)
    centre, diam = _centres(boxes)

    if params.compensation != "full":
        static_motion = motion if params.compensation == "static" else None
        rows = _chain(frames, det_frames, centre, diam, score, det_ids, params, fps, static_motion)
    else:
        # A frame the estimator gave up on is taken as a still camera, so the chain runs
        # through it as the uncompensated one would, instead of splitting the shot.
        assert motion is not None
        still = ~motion.valid
        still[0] = False
        filled = FrameMotion(
            motion.clip_id,
            motion.frame_idx,
            np.where(still[:, None, None], np.eye(3), motion.H),
            motion.valid | still,
        )
        segment, to_ref = motion_mod.reference_transforms(filled)
        row_of = {int(f): i for i, f in enumerate(frames)}
        det_rows = np.array([row_of[int(f)] for f in det_frames], dtype=np.int64)
        h = to_ref[det_rows]
        p = np.einsum("nij,nj->ni", h, np.column_stack([centre, np.ones(len(centre))]))
        ref_centre = p[:, :2] / p[:, 2:3]
        ref_diam = diam * np.sqrt(np.abs(np.linalg.det(h) / p[:, 2] ** 3))
        # The reference pixels are only for the chain; the rows keep the image boxes.
        parts = []
        for seg in np.unique(segment):
            in_seg = segment == seg
            keep = in_seg[det_rows]
            part = _chain(
                frames[in_seg],
                det_frames[keep],
                ref_centre[keep],
                ref_diam[keep],
                score[keep],
                det_ids[keep],
                params,
                fps,
                None,
            )
            # Back from the segment's reference pixels to each frame's own.
            back = np.linalg.inv(to_ref[in_seg])
            xy1 = np.column_stack([part["x"], part["y"], np.ones(len(part))])
            p = np.einsum("nij,nj->ni", back, xy1)
            part["x"], part["y"] = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
            parts.append(part)
        rows = pd.concat(parts, ignore_index=True)

    # det_id is unique only within a frame (the detections key is frame and det_id).
    det_of = {
        (int(f), int(d)): i
        for i, (f, d) in enumerate(zip(det_frames.tolist(), det_ids.tolist(), strict=True))
    }
    observed = rows["observed"].to_numpy()
    lost = rows["lost"].to_numpy()
    diameter = np.full(len(rows), np.nan)
    det_col = rows["det_id"].to_numpy()
    frame_col = rows["frame"].to_numpy()
    score_col = np.full(len(rows), np.nan)
    for k in np.flatnonzero(observed):
        i = det_of[(int(frame_col[k]), int(det_col[k]))]
        diameter[k], score_col[k] = diam[i], score[i]
    # Bridged rows: the diameter interpolated in time between observed ones.
    have = ~lost
    if have.any():
        d = pd.Series(diameter[have])
        diameter[have] = d.interpolate(limit_area="inside").to_numpy()
    state = np.where(observed, "observed", np.where(lost, "missing", "bridged"))
    return pd.DataFrame(
        {
            "frame": rows["frame"].to_numpy(np.int64),
            "x_px": np.where(lost, np.nan, rows["x"].to_numpy(np.float64)),
            "y_px": np.where(lost, np.nan, rows["y"].to_numpy(np.float64)),
            "diameter_px": np.where(lost, np.nan, diameter),
            "ball_state": state,
            "det_id": pd.Series(det_col).where(observed).astype("Int64").to_numpy(),
            "score_raw": score_col,
            "gap_kind": rows["gap_kind"].to_numpy(object),
            "gap_frames": rows["gap_frames"].to_numpy(np.int64),
        }
    )[_OUT + GAP_COLUMNS]


def ball_image_table(
    run_id: str,
    frames: pd.DataFrame,
    shots: pd.DataFrame,
    detections: pd.DataFrame,
    camera_motion: pd.DataFrame | None,
    params: BallParams,
    fps: float,
) -> pd.DataFrame:
    """The ``ball_image`` table of a run: one chain per shot, a row per processed frame."""
    boxes = ball_boxes(detections, params.min_score)
    parts = []
    for shot in shots.sort_values("first_frame").itertuples(index=False):
        in_shot = (frames["frame"] >= shot.first_frame) & (frames["frame"] <= shot.last_frame)
        shot_frames = frames.loc[in_shot, "frame"].sort_values().to_numpy(np.int64)
        motion = None
        if camera_motion is not None:
            m = camera_motion[camera_motion["frame"].isin(shot_frames)]
            motion = motion_mod.frame_motion(m, f"shot{shot.shot_id}")
        shot_boxes = boxes[
            (boxes["frame"] >= shot.first_frame) & (boxes["frame"] <= shot.last_frame)
        ]
        rows = ball_shot(shot_frames, shot_boxes, params, fps, motion)
        parts.append(rows.assign(shot_id=int(shot.shot_id)))
    if not parts:
        return schema.empty_table("ball_image")
    rows = pd.concat(parts, ignore_index=True)
    rows = rows.merge(frames[["frame", "source_frame", "t_s"]], on="frame", validate="1:1")
    out = pd.DataFrame(
        {
            "run_id": run_id,
            "frame": rows["frame"].astype(np.int64),
            "source_frame": rows["source_frame"].astype(np.int64),
            "t_s": rows["t_s"].astype(np.float64),
            "shot_id": rows["shot_id"].astype(np.int64),
            "x_px": rows["x_px"].astype(np.float64),
            "y_px": rows["y_px"].astype(np.float64),
            "diameter_px": rows["diameter_px"].astype(np.float64),
            "ball_state": rows["ball_state"].astype(str),
            "det_id": rows["det_id"].astype("Int64"),
            "score_raw": rows["score_raw"].astype(np.float64),
        }
    )
    return out.sort_values("frame", ignore_index=True)


def run(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
    params = BallParams.from_dict(ctx.params)
    fps = float(ctx.source.processed_fps)
    if not math.isfinite(fps) or fps <= 0:
        raise EngineError(f"ball: processed fps must be positive, got {fps}")
    motion = ctx.table("camera_motion") if params.compensation != "none" else None
    table = ball_image_table(
        ctx.run_id,
        ctx.table("frames"),
        ctx.table("shots"),
        ctx.table("detections"),
        motion,
        params,
        fps,
    )
    return {"ball_image": table}


BALL = Stage(
    name="ball",
    version="3",
    outputs=("ball_image",),
    run=run,
    needs=("ingest", "shots", "detect", "motion"),
    keys=KEYS,
    check=check_params,
)
