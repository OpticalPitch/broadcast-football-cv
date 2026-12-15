"""Motion stage: how the picture moves between processed frames (``docs/plans/ACTIVE.md``,
step 1.5 and section 5.3).

A broadcast camera pans and zooms, so a point fixed in the scene moves in the image. The
stage estimates, for every processed frame, the homography from the previous processed
frame's pixels to this one's (``bfcv.touch.camera_motion.LkCameraMotion``: corners of the
previous frame followed by pyramidal Lucas-Kanade, then a RANSAC homography) and writes
the ``camera_motion`` table. No calibration and no pitch model are involved.

- Shot first: a shot's first frame has no motion (``valid`` False), so nothing is carried
  across a cut. A frame the estimator gives up on is invalid too.
- Masked: with ``mask`` set, corners are taken only outside the people and ball boxes of
  the ``detections`` table from ``mask.score_floor`` up, each box grown by
  ``mask.margin`` of its height on every side, so players moving with or against the
  camera cannot pull the fit. ``mask: null`` takes corners anywhere.
- Frames stream from the video through the same reader as the detection stage.

Consumers (the ball stage, calibration propagation at step 1.7, the tracking benchmark's
compensated arm) map positions into one reference frame per motion segment with
``reference_transforms``. Module-level imports are core dependencies only.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.engine import schema
from bfcv.engine.detect import read_frames, shot_of_frames
from bfcv.engine.run import EngineError, Stage, StageContext
from bfcv.interfaces import FrameMotion, Image
from bfcv.touch.camera_motion import LkCameraMotion, LkMotionConfig

LK_KEYS = frozenset(
    {
        "scale",
        "max_corners",
        "quality",
        "min_distance_px",
        "window_px",
        "levels",
        "ransac_px",
        "min_inliers",
    }
)
MASK_KEYS = frozenset({"score_floor", "margin"})
KEYS = LK_KEYS | {"mask", "reader"}
MASK_CLASSES = ("player", "goalkeeper", "referee", "ball")
_BOX = ["x1_px", "y1_px", "x2_px", "y2_px"]


@dataclass(frozen=True)
class MotionParams:
    """The stage's settings (module docstring).

    Attributes:
        lk: the estimator's settings.
        mask_floor: boxes from this score up are masked; None for no mask.
        mask_margin: a masked box grows by this share of its height on every side.
    """

    lk: LkMotionConfig
    mask_floor: float | None
    mask_margin: float

    @classmethod
    def from_dict(cls, d: Any) -> MotionParams:
        """Raises ``EngineError`` on a missing, unknown or bad key (``reader`` aside)."""
        if not isinstance(d, Mapping):
            raise EngineError("motion: parameters must be a mapping")
        keys = set(d) - {"reader"}
        missing, unknown = sorted((LK_KEYS | {"mask"}) - keys), sorted(keys - LK_KEYS - {"mask"})
        if missing or unknown:
            raise EngineError(f"motion: missing keys {missing}, unknown keys {unknown}")
        lk = LkMotionConfig.from_dict({k: d[k] for k in LK_KEYS})
        if not 0 < lk.scale <= 1 or lk.min_inliers < 4 or lk.max_corners < lk.min_inliers:
            raise EngineError("motion: scale in (0, 1], min_inliers at least 4, max_corners above")
        mask = d["mask"]
        if mask is None:
            return cls(lk, None, 0.0)
        if not isinstance(mask, Mapping) or set(mask) != MASK_KEYS:
            raise EngineError(f"motion: mask must be null or have exactly {sorted(MASK_KEYS)}")
        floor, margin = float(mask["score_floor"]), float(mask["margin"])
        if not 0 <= floor <= 1 or margin < 0:
            raise EngineError("motion: mask.score_floor in [0, 1], mask.margin at least 0")
        return cls(lk, floor, margin)


def check_params(params: Mapping[str, Any]) -> None:
    MotionParams.from_dict(params)


def box_mask(
    shape: tuple[int, int], boxes: NDArray[np.float64], margin: float
) -> NDArray[np.bool_]:
    """(H, W) True outside every box of ``boxes`` (N, 4), each grown by ``margin`` of its
    height on every side."""
    h, w = shape
    mask = np.ones((h, w), dtype=bool)
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=np.float64).reshape(-1, 4):
        grow = margin * (y2 - y1)
        c1, r1 = max(0, int(np.floor(x1 - grow))), max(0, int(np.floor(y1 - grow)))
        c2, r2 = min(w, int(np.ceil(x2 + grow))), min(h, int(np.ceil(y2 + grow)))
        if c2 > c1 and r2 > r1:
            mask[r1:r2, c1:c2] = False
    return mask


def mask_boxes(detections: pd.DataFrame, score_floor: float) -> dict[int, NDArray[np.float64]]:
    """Per frame, the people and ball boxes from ``score_floor`` up: ``frame`` and the box
    columns of a ``detections``-like table."""
    keep = detections["cls"].isin(MASK_CLASSES) & (detections["score_raw"] >= score_floor)
    return {
        int(f): g[_BOX].to_numpy(np.float64)
        for f, g in detections[keep].groupby("frame", sort=False)
    }


def estimate_motion(
    frames: Iterable[int],
    starts: Iterable[bool],
    images: Iterable[Image],
    estimator: LkCameraMotion,
    boxes: Mapping[int, NDArray[np.float64]] | None,
    margin: float,
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.int64]]:
    """Motion into every frame from the one before it.

    Args:
        frames: processed frames in time order.
        starts: per frame, True on the first frame of a shot (no motion into it).
        images: the frames' images, in the same order.
        estimator: the estimator.
        boxes: per frame, boxes to mask on that frame (the previous frame of a pair is
            the one whose corners are taken); None for no mask.
        margin: box growth of the mask, share of the box height.

    Returns:
        ``(H, valid, n_inliers)``: (T, 3, 3) homographies (NaN where invalid), (T,) and
        (T,).
    """
    hs, valid, inliers = [], [], []
    prev: Image | None = None
    prev_frame = -1
    empty = np.zeros((0, 4))
    for frame, start, image in zip(frames, starts, images, strict=True):
        result = None
        if prev is not None and not start:
            mask = None
            if boxes is not None:
                mask = box_mask(prev.shape[:2], boxes.get(prev_frame, empty), margin)
            result = estimator.estimate(prev, image, mask)
        if result is None:
            hs.append(np.full((3, 3), np.nan))
            valid.append(False)
            inliers.append(0)
        else:
            hs.append(result[0])
            valid.append(True)
            inliers.append(result[1])
        prev, prev_frame = image, int(frame)
    return (
        np.asarray(hs, dtype=np.float64).reshape(-1, 3, 3),
        np.asarray(valid, dtype=bool),
        np.asarray(inliers, dtype=np.int64),
    )


def motion_table(
    run_id: str,
    frames: pd.DataFrame,
    shot_ids: NDArray[np.int64],
    hs: NDArray[np.float64],
    valid: NDArray[np.bool_],
    n_inliers: NDArray[np.int64],
) -> pd.DataFrame:
    """The ``camera_motion`` table: one row per ``frames`` row."""
    flat = hs.reshape(-1, 9)
    return pd.DataFrame(
        {
            "run_id": run_id,
            "frame": frames["frame"].to_numpy(np.int64),
            "source_frame": frames["source_frame"].to_numpy(np.int64),
            "t_s": frames["t_s"].to_numpy(np.float64),
            "shot_id": np.asarray(shot_ids, dtype=np.int64),
            **{name: flat[:, i] for i, name in enumerate(schema.M_COLUMNS)},
            "valid": np.asarray(valid, dtype=bool),
            "n_inliers": np.asarray(n_inliers, dtype=np.int64),
        }
    )


def shot_starts(shot_ids: NDArray[np.int64]) -> NDArray[np.bool_]:
    """True where a frame's shot differs from the previous frame's (and on the first)."""
    ids = np.asarray(shot_ids)
    return np.concatenate([[True], ids[1:] != ids[:-1]]) if len(ids) else np.zeros(0, bool)


def frame_motion(table: pd.DataFrame, name: str = "") -> FrameMotion:
    """``FrameMotion`` of the rows of a ``camera_motion`` table (one shot, or any frames
    in order)."""
    rows = table.sort_values("frame")
    return FrameMotion(
        clip_id=name,
        frame_idx=rows["frame"].to_numpy(np.int64),
        H=rows[list(schema.M_COLUMNS)].to_numpy(np.float64).reshape(-1, 3, 3),
        valid=rows["valid"].to_numpy(bool),
    )


def reference_transforms(motion: FrameMotion) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Per frame, its motion segment and the homography from its pixels to the pixels of
    the segment's first frame.

    A segment starts on every frame without valid motion into it (a shot's first frame,
    or one the estimator gave up on), so a transform never crosses a gap.

    Returns:
        ``(segment, T)``: (T,) segment number counting from 0, (T, 3, 3).
    """
    n = len(motion)
    segment = np.zeros(n, dtype=np.int64)
    out = np.empty((n, 3, 3))
    seg = -1
    for i in range(n):
        if i == 0 or not motion.valid[i]:
            seg += 1
            out[i] = np.eye(3)
        else:
            out[i] = out[i - 1] @ np.linalg.inv(motion.H[i])
            out[i] /= out[i][2, 2]
        segment[i] = seg
    return segment, out


def apply(h: NDArray[np.float64], xy: NDArray[np.float64]) -> NDArray[np.float64]:
    """Points (N, 2) mapped by the homography ``h`` (3, 3)."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    p = np.column_stack([xy, np.ones(len(xy))]) @ h.T
    return p[:, :2] / p[:, 2:3]


def local_scale(h: NDArray[np.float64], xy: NDArray[np.float64]) -> NDArray[np.float64]:
    """How much ``h`` stretches lengths near each point of ``xy`` (N, 2): the square root
    of the Jacobian determinant, so a ball diameter maps to about this times itself."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    w = h[2, 0] * xy[:, 0] + h[2, 1] * xy[:, 1] + h[2, 2]
    det = np.linalg.det(h) / w**3
    return np.sqrt(np.abs(det))


def warp_boxes(boxes: NDArray[np.float64], h: NDArray[np.float64]) -> NDArray[np.float64]:
    """Boxes (N, 4) as the axis-aligned boxes around their four mapped corners."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    corners = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], axis=1).reshape(
        -1, 2
    )
    mapped = apply(h, corners).reshape(-1, 4, 2)
    return np.column_stack([mapped.min(axis=1), mapped.max(axis=1)])


def _images(ctx: StageContext, frames: pd.DataFrame) -> Iterator[Image]:
    return read_frames(ctx.video, frames["source_frame"].tolist(), ctx.params.get("reader", "seek"))


def run(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
    params = MotionParams.from_dict(ctx.params)
    frames = ctx.table("frames").sort_values("frame", ignore_index=True)
    shot_ids = shot_of_frames(frames, ctx.table("shots"))
    boxes = None
    if params.mask_floor is not None:
        boxes = mask_boxes(ctx.table("detections"), params.mask_floor)
    hs, valid, inliers = estimate_motion(
        frames["frame"].tolist(),
        shot_starts(shot_ids).tolist(),
        _images(ctx, frames),
        LkCameraMotion(params.lk),
        boxes,
        params.mask_margin,
    )
    return {"camera_motion": motion_table(ctx.run_id, frames, shot_ids, hs, valid, inliers)}


MOTION = Stage(
    name="motion",
    version="1",
    outputs=("camera_motion",),
    run=run,
    needs=("ingest", "shots", "detect"),
    keys=KEYS,
    check=check_params,
)
