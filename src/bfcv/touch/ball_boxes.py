"""Cached ball boxes over the touch label windows (B3), the input of the ball track.

The B3 pre-work ran the ball detector once over every label window (7 h on tiles) and
stored the raw boxes per clip and detector variant as ``<clip_id>__<variant>.npz``:
``run_frames`` (T,) the frames the detector ran on, ``det_frame`` (N,), ``det_bbox``
(N, 4) xyxy image pixels and ``det_score`` (N,), boxes from score 0.05. Frame indices
are 1-based.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from bfcv.interfaces import Detections


def load_ball_boxes(
    boxes_dir: Path, clip_id: str, variant: str, class_id: int
) -> tuple[Detections, NDArray[np.int64]]:
    """The cached ball boxes of one clip and the frames the detector ran on.

    Args:
        boxes_dir: directory of the ``.npz`` files.
        clip_id: clip directory name, e.g. ``SNGS-050``.
        variant: detector variant of the cache, e.g. ``tiles2x``.
        class_id: detector class id of the ball, stored on every box.

    Returns:
        ``(detections, frames)``: all boxes of the clip and the (T,) ascending frames
        the detector ran on, with or without a box.
    """
    path = boxes_dir / f"{clip_id}__{variant}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"no cached ball boxes for {clip_id} ({variant}): {path}")
    with np.load(path, allow_pickle=False) as z:
        frames = np.unique(z["run_frames"].astype(np.int64))
        detections = Detections(
            frame_idx=z["det_frame"].astype(np.int64),
            bbox_xyxy_px=z["det_bbox"].astype(np.float64).reshape(-1, 4),
            score=z["det_score"].astype(np.float64),
            class_id=np.full(len(z["det_frame"]), class_id, dtype=np.int64),
        )
    return detections, frames


def top_box_positions(
    detections: Detections, frames: NDArray[np.int64], min_score: float
) -> NDArray[np.float64]:
    """The raw-box baseline: the centre of the best-scored box of every frame.

    Args:
        detections: all ball boxes of a clip.
        frames: (T,) frames to report, ascending.
        min_score: boxes below this score are ignored.

    Returns:
        (T, 2) box centres in image pixels, NaN where a frame has no box.
    """
    xy = np.full((len(frames), 2), np.nan)
    centre = (detections.bbox_xyxy_px[:, :2] + detections.bbox_xyxy_px[:, 2:]) / 2
    keep = detections.score >= min_score
    for i, frame in enumerate(frames):
        idx = np.flatnonzero(keep & (detections.frame_idx == frame))
        if len(idx):
            xy[i] = centre[idx[int(np.argmax(detections.score[idx]))]]
    return xy
