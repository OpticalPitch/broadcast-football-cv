"""Cached ball boxes over the touch label windows (B3), the input of the ball track.

The B3 pre-work ran the ball detector once over every label window (7 h on tiles) and
stored the raw boxes per clip and detector variant as ``<clip_id>__<variant>.npz``:
``run_frames`` (T,) the frames the detector ran on, ``det_frame`` (N,), ``det_bbox``
(N, 4) xyxy image pixels and ``det_score`` (N,), boxes from score 0.05, and the seconds
per frame of loading (``load_s``, (T,)) and detecting (``detect_s``, (T,)). Frame
indices are 1-based.

The frozen cache is ``data/cache/b3_ball_boxes/``; ``detect_ball_boxes`` and
``save_ball_boxes`` are the writer of the pre-work, ported from its script, and run as
``bfcv run touch_ball_box_cache`` into ``outputs/``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from bfcv.interfaces import Detections, Detector, Image


def detect_ball_boxes(
    detector: Detector, frames: Iterable[int], load_image: Callable[[int], Image | None]
) -> dict[str, NDArray]:
    """Run the detector on each frame and collect the arrays of a cache file.

    Args:
        detector: the ball detector, with the score floor of the cache as its threshold.
        frames: 1-based frames to run on, ascending.
        load_image: the (H, W, 3) BGR frame, or None for a frame without an image,
            which is skipped and not in ``run_frames``.

    Returns:
        ``run_frames``, ``load_s``, ``detect_s``, ``det_frame``, ``det_bbox`` and
        ``det_score`` as described in the module docstring.
    """
    ran: list[int] = []
    load_s: list[float] = []
    detect_s: list[float] = []
    det_frames: list[NDArray] = []
    boxes: list[NDArray] = []
    scores: list[NDArray] = []
    for frame in frames:
        t0 = time.perf_counter()
        image = load_image(frame)
        t1 = time.perf_counter()
        if image is None:
            continue
        dets = detector.detect(image, frame)
        t2 = time.perf_counter()
        ran.append(frame)
        load_s.append(t1 - t0)
        detect_s.append(t2 - t1)
        det_frames.append(np.asarray(dets.frame_idx, dtype=np.int64))
        boxes.append(np.asarray(dets.bbox_xyxy_px, dtype=np.float64).reshape(-1, 4))
        scores.append(np.asarray(dets.score, dtype=np.float64))
    return {
        "run_frames": np.array(ran, dtype=np.int64),
        "load_s": np.array(load_s, dtype=np.float64),
        "detect_s": np.array(detect_s, dtype=np.float64),
        "det_frame": np.concatenate(det_frames) if det_frames else np.zeros(0, dtype=np.int64),
        "det_bbox": np.concatenate(boxes) if boxes else np.zeros((0, 4)),
        "det_score": np.concatenate(scores) if scores else np.zeros(0),
    }


def cache_path(boxes_dir: Path, clip_id: str, variant: str) -> Path:
    """The cache file of one clip and detector variant."""
    return boxes_dir / f"{clip_id}__{variant}.npz"


def save_ball_boxes(path: Path, arrays: dict[str, NDArray]) -> None:
    """Write the arrays of ``detect_ball_boxes`` as one uncompressed ``.npz``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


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
    path = cache_path(boxes_dir, clip_id, variant)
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
