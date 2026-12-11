"""Tracking stage: tracklets of people within each shot (``docs/plans/ACTIVE.md``, step
1.4 and section 5.2).

The stage replays the ``detections`` table through a frame-to-frame tracker, one shot at
a time, and writes the ``tracklets`` table. No model runs here, so changing a tracker
parameter reruns this stage in seconds.

- People only: ``player``, ``goalkeeper`` and ``referee`` boxes from ``score_floor`` up,
  matched class-agnostic (a detector can call one person a player on one frame and a
  goalkeeper on the next).
- Shot first: a fresh tracker for every shot, so no tracklet spans a cut. Track ids
  count up across the run's shots and are never reused.
- Time: every processed frame of the shot is fed in order, an empty one as an empty
  update, each with its presentation time ``t_s``, so the tracker's motion model and its
  lost-track budget run on elapsed seconds, not on calls. The budget is ``buffer_s``
  seconds at any frame rate.
- Trackers, from the ``trackers`` package (Apache 2.0, optional group ``rfdetr``,
  imported only when a tracker is built): ``bytetrack`` and ``ocsort``.
- Births: these trackers return a new track's first boxes without an id until it is
  confirmed. With ``backfill`` the boxes of the frames just before the birth that the
  tracker left without an id are given to the new tracklet when they overlap its first
  box by ``minimum_iou_threshold`` or more, walking back at most
  ``minimum_consecutive_frames`` frames; such rows are marked ``backfilled``.
- Role: one per tracklet, the class with the highest summed score over its boxes (ties
  in ``schema.ROLES`` order).

Linking tracklets into tracks needs pitch metres and teams and is done by the assembly
stage that writes ``tracks`` (step 1.7), never here. Module-level imports are core
dependencies only.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from bfcv.engine import schema
from bfcv.engine.run import EngineError, Stage, StageContext

PERSON_CLASSES = ("player", "goalkeeper", "referee")
TRACKERS = ("bytetrack", "ocsort")
COMMON_KEYS = frozenset(
    {
        "tracker",
        "score_floor",
        "buffer_s",
        "minimum_consecutive_frames",
        "minimum_iou_threshold",
        "high_conf_det_threshold",
        "backfill",
    }
)
TRACKER_KEYS = {
    "bytetrack": COMMON_KEYS | {"track_activation_threshold"},
    "ocsort": COMMON_KEYS | {"direction_consistency_weight", "delta_t"},
}
ALL_KEYS = frozenset().union(*TRACKER_KEYS.values())
# The ``trackers`` package counts its lost-track buffer in frames at 30 fps; its time
# budget is that count over 30.
_PACKAGE_FPS = 30.0
_BOX = ["x1_px", "y1_px", "x2_px", "y2_px"]


@dataclass(frozen=True)
class TrackerParams:
    """One tracker's settings (module docstring).

    Attributes:
        tracker: ``bytetrack`` or ``ocsort``.
        score_floor: boxes under this score are not fed to the tracker.
        buffer_s: seconds a track without a box is kept for re-association.
        minimum_consecutive_frames: matches before a new track is confirmed.
        minimum_iou_threshold: least IoU of a box with a track's prediction.
        high_conf_det_threshold: ByteTrack matches boxes from this score first and the
            rest in a second pass; OC-SORT uses only boxes from this score.
        track_activation_threshold: ByteTrack: least score of a box that starts a track.
        direction_consistency_weight: OC-SORT: weight of the motion direction term.
        delta_t: OC-SORT: frames back used for the velocity direction.
        backfill: give a new track the unassigned boxes of its first frames.
    """

    tracker: str
    score_floor: float
    buffer_s: float
    minimum_consecutive_frames: int
    minimum_iou_threshold: float
    high_conf_det_threshold: float
    backfill: bool
    track_activation_threshold: float | None = None
    direction_consistency_weight: float | None = None
    delta_t: int | None = None

    @classmethod
    def from_dict(cls, d: Any) -> TrackerParams:
        """Raises ``EngineError`` on a missing, unknown or bad key."""
        if not isinstance(d, Mapping):
            raise EngineError("track: parameters must be a mapping")
        kind = d.get("tracker")
        if kind not in TRACKERS:
            raise EngineError(f"track: tracker must be one of {TRACKERS}, got {kind!r}")
        expected = TRACKER_KEYS[kind]
        missing, unknown = sorted(expected - set(d)), sorted(set(d) - expected)
        if missing or unknown:
            raise EngineError(f"track ({kind}): missing keys {missing}, unknown keys {unknown}")
        p = cls(
            tracker=kind,
            score_floor=float(d["score_floor"]),
            buffer_s=float(d["buffer_s"]),
            minimum_consecutive_frames=int(d["minimum_consecutive_frames"]),
            minimum_iou_threshold=float(d["minimum_iou_threshold"]),
            high_conf_det_threshold=float(d["high_conf_det_threshold"]),
            backfill=bool(d["backfill"]),
            track_activation_threshold=(
                float(d["track_activation_threshold"]) if kind == "bytetrack" else None
            ),
            direction_consistency_weight=(
                float(d["direction_consistency_weight"]) if kind == "ocsort" else None
            ),
            delta_t=int(d["delta_t"]) if kind == "ocsort" else None,
        )
        for name in ("score_floor", "minimum_iou_threshold", "high_conf_det_threshold"):
            if not 0 <= getattr(p, name) <= 1:
                raise EngineError(f"track: {name} must be in [0, 1]")
        if not p.buffer_s > 0:
            raise EngineError("track: buffer_s must be over 0")
        if p.minimum_consecutive_frames < 1:
            raise EngineError("track: minimum_consecutive_frames must be at least 1")
        if p.delta_t is not None and p.delta_t < 1:
            raise EngineError("track: delta_t must be at least 1")
        return p

    @property
    def lost_track_buffer(self) -> int:
        """``buffer_s`` in the package's unit: frames at 30 fps."""
        return max(1, round(self.buffer_s * _PACKAGE_FPS))

    def build(self, fps: float) -> Any:
        """A fresh tracker of the package for a clip at ``fps`` processed frames per
        second."""
        if self.tracker == "bytetrack":
            from trackers import ByteTrackTracker  # optional group `rfdetr`

            return ByteTrackTracker(
                lost_track_buffer=self.lost_track_buffer,
                frame_rate=fps,
                track_activation_threshold=self.track_activation_threshold,
                minimum_consecutive_frames=self.minimum_consecutive_frames,
                minimum_iou_threshold=self.minimum_iou_threshold,
                high_conf_det_threshold=self.high_conf_det_threshold,
            )
        from trackers import OCSORTTracker  # optional group `rfdetr`

        return OCSORTTracker(
            lost_track_buffer=self.lost_track_buffer,
            frame_rate=fps,
            minimum_consecutive_frames=self.minimum_consecutive_frames,
            minimum_iou_threshold=self.minimum_iou_threshold,
            direction_consistency_weight=self.direction_consistency_weight,
            high_conf_det_threshold=self.high_conf_det_threshold,
            delta_t=self.delta_t,
        )


def check_params(params: Mapping[str, Any]) -> None:
    TrackerParams.from_dict(params)


def _supervision(**fields: Any) -> Any:
    import supervision  # comes with `trackers`

    return supervision.Detections(**fields)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box of ``a`` (N, 4) with every box of ``b`` (M, 4), corners in px."""
    w = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    h = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def run_tracker(
    frames: pd.DataFrame,
    boxes: pd.DataFrame,
    params: TrackerParams,
    fps: float,
    new_tracker: Callable[[], Any] | None = None,
    new_detections: Callable[..., Any] = _supervision,
) -> pd.DataFrame:
    """One shot through a fresh tracker.

    Args:
        frames: the shot's processed frames, ``frame`` and ``t_s``, in time order; every
            one is fed, with or without boxes.
        boxes: the shot's boxes to track: ``frame``, ``det_id``, the box columns and
            ``score_raw``.
        new_tracker: builds the tracker; ``params.build(fps)`` by default. For tests.
        new_detections: builds the tracker's input from ``xyxy``, ``confidence``,
            ``class_id`` and ``data``. For tests.

    Returns:
        ``frame``, ``det_id``, ``local_id`` (the tracker's id) and ``backfilled``, one row
        per box the tracker followed, before backfill.
    """
    tracker = new_tracker() if new_tracker is not None else params.build(fps)
    by_frame = {f: g for f, g in boxes.groupby("frame", sort=False)}
    out_frame: list[int] = []
    out_det: list[int] = []
    out_id: list[int] = []
    empty = boxes.iloc[:0]
    for f, t in zip(frames["frame"].to_numpy(), frames["t_s"].to_numpy(), strict=True):
        g = by_frame.get(int(f), empty)
        det = new_detections(
            xyxy=g[_BOX].to_numpy(np.float64).reshape(-1, 4),
            confidence=g["score_raw"].to_numpy(np.float64),
            class_id=np.zeros(len(g), dtype=np.int64),
            data={"det_id": g["det_id"].to_numpy(np.int64)},
        )
        # NumPy on Apple's Accelerate raises spurious floating-point flags in small
        # matmuls (finite 8 by 8 Kalman matrices give "divide by zero"); the values are
        # finite, so the flags are silenced here and nowhere else.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            result = tracker.update(det, timestamp=float(t))
        ids = result.tracker_id
        if ids is None or len(result) == 0:
            continue
        ids = np.asarray(ids, dtype=np.int64)
        keep = ids >= 0
        out_frame += [int(f)] * int(keep.sum())
        out_det += np.asarray(result.data["det_id"], dtype=np.int64)[keep].tolist()
        out_id += ids[keep].tolist()
    return pd.DataFrame(
        {
            "frame": np.asarray(out_frame, dtype=np.int64),
            "det_id": np.asarray(out_det, dtype=np.int64),
            "local_id": np.asarray(out_id, dtype=np.int64),
            "backfilled": np.zeros(len(out_frame), dtype=bool),
        }
    )


def backfill_births(
    followed: pd.DataFrame,
    boxes: pd.DataFrame,
    frame_order: Iterable[int],
    max_frames: int,
    min_iou: float,
) -> pd.DataFrame:
    """``followed`` plus the boxes a new track had before the tracker confirmed it.

    For each tracklet in order of its first frame: on the processed frame before it, the
    unassigned box (in ``boxes``, not in ``followed``) with the highest IoU with the
    tracklet's first box, if that IoU is at least ``min_iou``, joins it; then the frame
    before that, against the box just taken; at most ``max_frames`` frames back. A box
    joins one tracklet only. Added rows have ``backfilled`` True.

    Args:
        followed: ``run_tracker`` rows.
        boxes: every box fed to the tracker: ``frame``, ``det_id``, box columns.
        frame_order: the shot's processed frames, in time order.
    """
    if followed.empty or max_frames < 1:
        return followed
    order = [int(f) for f in frame_order]
    previous = dict(zip(order[1:], order[:-1], strict=False))
    taken = set(zip(followed["frame"].tolist(), followed["det_id"].tolist(), strict=True))
    by_frame = {int(f): g for f, g in boxes.groupby("frame", sort=False)}
    box_of = boxes.set_index(["frame", "det_id"])[_BOX]
    added: list[tuple[int, int, int]] = []
    firsts = followed.sort_values(["frame", "local_id"]).groupby("local_id", sort=False).first()
    for local_id, row in firsts.sort_values("frame", kind="stable").iterrows():
        frame, det = int(row["frame"]), int(row["det_id"])
        ref = box_of.loc[(frame, det)].to_numpy(np.float64)[None, :]
        for _ in range(max_frames):
            frame = previous.get(frame, -1)
            g = by_frame.get(frame)
            if g is None:
                break
            free = g[[(frame, d) not in taken for d in g["det_id"].tolist()]]
            if free.empty:
                break
            iou = box_iou(ref, free[_BOX].to_numpy(np.float64))[0]
            best = int(np.argmax(iou))
            if iou[best] < min_iou:
                break
            det = int(free["det_id"].iloc[best])
            taken.add((frame, det))
            added.append((frame, det, int(local_id)))
            ref = free[_BOX].to_numpy(np.float64)[best][None, :]
    if not added:
        return followed
    extra = pd.DataFrame(added, columns=["frame", "det_id", "local_id"]).assign(backfilled=True)
    return pd.concat([followed, extra], ignore_index=True)


def tracklet_roles(classes: pd.Series, scores: pd.Series, track_ids: pd.Series) -> pd.Series:
    """Per row, its tracklet's role: the class with the highest summed score over the
    tracklet's boxes (ties in ``schema.ROLES`` order)."""
    votes = (
        pd.DataFrame({"track_id": track_ids, "cls": classes, "score": scores})
        .groupby(["track_id", "cls"])["score"]
        .sum()
        .unstack(fill_value=0.0)
    )
    votes = votes[[r for r in schema.ROLES if r in votes.columns]]
    role = votes.idxmax(axis=1)
    return track_ids.map(role)


def people(detections: pd.DataFrame, score_floor: float) -> pd.DataFrame:
    """The person boxes from ``score_floor`` up."""
    keep = detections["cls"].isin(PERSON_CLASSES) & (detections["score_raw"] >= score_floor)
    return detections[keep]


def track_shot(
    frames: pd.DataFrame,
    boxes: pd.DataFrame,
    params: TrackerParams,
    fps: float,
    new_tracker: Callable[[], Any] | None = None,
    new_detections: Callable[..., Any] = _supervision,
) -> pd.DataFrame:
    """One shot's tracklet rows: ``run_tracker``, then ``backfill_births`` when the
    parameters ask for it. Returns ``frame``, ``det_id``, ``local_id``, ``backfilled``."""
    followed = run_tracker(frames, boxes, params, fps, new_tracker, new_detections)
    if params.backfill:
        followed = backfill_births(
            followed,
            boxes,
            frames["frame"].tolist(),
            params.minimum_consecutive_frames,
            params.minimum_iou_threshold,
        )
    return followed


def tracklets_table(
    run_id: str,
    frames: pd.DataFrame,
    shots: pd.DataFrame,
    detections: pd.DataFrame,
    params: TrackerParams,
    fps: float,
    new_tracker: Callable[[], Any] | None = None,
    new_detections: Callable[..., Any] = _supervision,
) -> pd.DataFrame:
    """The ``tracklets`` table of a run: every shot tracked on its own, track ids unique
    across the run in order of shot, then of the tracker's own ids.

    Args:
        frames: the ingest stage's ``frames`` table.
        shots: the ``shots`` table.
        detections: the ``detections`` table.
    """
    boxes = people(detections, params.score_floor)
    parts = []
    next_id = 0
    for shot in shots.sort_values("first_frame").itertuples(index=False):
        in_shot = (frames["frame"] >= shot.first_frame) & (frames["frame"] <= shot.last_frame)
        shot_frames = frames[in_shot].sort_values("frame")
        shot_boxes = boxes[
            (boxes["frame"] >= shot.first_frame) & (boxes["frame"] <= shot.last_frame)
        ]
        rows = track_shot(shot_frames, shot_boxes, params, fps, new_tracker, new_detections)
        if rows.empty:
            continue
        local = sorted(rows["local_id"].unique())
        ids = {int(k): next_id + i for i, k in enumerate(local)}
        next_id += len(local)
        parts.append(rows.assign(track_id=rows["local_id"].map(ids), shot_id=int(shot.shot_id)))
    if not parts:
        return schema.empty_table("tracklets")
    rows = pd.concat(parts, ignore_index=True)
    rows = rows.merge(
        detections.drop(columns=["shot_id"]), on=["frame", "det_id"], how="left", validate="1:1"
    )
    out = pd.DataFrame(
        {
            "run_id": run_id,
            "frame": rows["frame"].astype(np.int64),
            "source_frame": rows["source_frame"].astype(np.int64),
            "t_s": rows["t_s"].astype(np.float64),
            "shot_id": rows["shot_id"].astype(np.int64),
            "track_id": rows["track_id"].astype(np.int64),
            "det_id": rows["det_id"].astype(np.int64),
            "role": tracklet_roles(rows["cls"], rows["score_raw"], rows["track_id"]),
            **{c: rows[c].astype(np.float64) for c in _BOX},
            "foot_x_px": ((rows["x1_px"] + rows["x2_px"]) / 2).astype(np.float64),
            "foot_y_px": rows["y2_px"].astype(np.float64),
            "score_raw": rows["score_raw"].astype(np.float64),
            "backfilled": rows["backfilled"].astype(bool),
        }
    )
    return out.sort_values(["frame", "track_id"], ignore_index=True)


def run(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
    params = TrackerParams.from_dict(ctx.params)
    fps = float(ctx.source.processed_fps)
    if not math.isfinite(fps) or fps <= 0:
        raise EngineError(f"track: processed fps must be positive, got {fps}")
    table = tracklets_table(
        ctx.run_id,
        ctx.table("frames"),
        ctx.table("shots"),
        ctx.table("detections"),
        params,
        fps,
    )
    return {"tracklets": table}


TRACK = Stage(
    name="track",
    version="1",
    outputs=("tracklets",),
    run=run,
    needs=("ingest", "shots", "detect"),
    keys=ALL_KEYS,
    check=check_params,
)
