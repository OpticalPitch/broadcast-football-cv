"""B2: pose for the players nearest the ball in the image.

The skeleton is Halpe26: the 17 COCO body keypoints plus head top, neck, mid hip and,
per foot, big toe, small toe and heel. rtmlib is imported only by
``RtmlibPoseEstimator``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bfcv.interfaces import Image
from bfcv.touch.config import PoseModelConfig
from bfcv.touch.gt_boxes import GtBox

N_KEYPOINTS = 26
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16
HEAD, NECK, HIP = 17, 18, 19
L_BIG_TOE, R_BIG_TOE, L_SMALL_TOE, R_SMALL_TOE, L_HEEL, R_HEEL = 20, 21, 22, 23, 24, 25
TRUNK = (HEAD, NECK, HIP)
LEGS = ((L_HIP, L_KNEE, L_ANKLE, L_HEEL), (R_HIP, R_KNEE, R_ANKLE, R_HEEL))
# Heel and big toe of each foot: the points B3 measures the ball against.
FEET = ((L_HEEL, L_BIG_TOE), (R_HEEL, R_BIG_TOE))


def box_distance_px(box: GtBox, x_px: float, y_px: float) -> float:
    """Distance from an image point to a box in pixels, 0 inside the box or on its edge."""
    dx = max(box.x1_px - x_px, 0.0, x_px - box.x2_px)
    dy = max(box.y1_px - y_px, 0.0, y_px - box.y2_px)
    return (dx * dx + dy * dy) ** 0.5


def nearest_players(
    ball_xy_px: tuple[float, float], boxes: Sequence[GtBox], k: int
) -> list[tuple[GtBox, float]]:
    """The ``k`` player boxes nearest the ball, nearest first, with their distance.

    Args:
        ball_xy_px: ball centre, image pixels.
        boxes: player boxes of the frame.
        k: number of players to keep; fewer are returned if the frame has fewer boxes.

    Returns:
        ``(box, distance in pixels)`` by ascending ``box_distance_px``; equal distances
        (e.g. the ball inside several boxes) are ordered by ``track_id``.
    """
    ranked = sorted(
        ((b, box_distance_px(b, *ball_xy_px)) for b in boxes),
        key=lambda bd: (bd[1], bd[0].track_id),
    )
    return ranked[:k]


def _chain_length(keypoints_px: NDArray[np.float64], chain: Sequence[int]) -> NDArray[np.float64]:
    """(N,) summed length in pixels of the segments along ``chain``."""
    pts = keypoints_px[:, list(chain)]
    return np.linalg.norm(np.diff(pts, axis=1), axis=2).sum(axis=1)


def keypoint_height_px(
    keypoints_px: NDArray[np.float64], score: NDArray[np.float64], min_score: float
) -> NDArray[np.float64]:
    """Player height in the image from the skeleton, not from the bounding box.

    Head to neck to mid hip, plus hip to knee to ankle to heel averaged over the legs
    whose four keypoints are all scored ``min_score`` or more. Segment lengths, not the
    vertical extent, so a bent or jumping player keeps their height.

    Args:
        keypoints_px: (N, 26, 2) Halpe26 keypoints in image pixels.
        score: (N, 26) keypoint scores.
        min_score: a keypoint below this score is not used.

    Returns:
        (N,) height in pixels; NaN if a trunk keypoint or both legs are below
        ``min_score``.
    """
    ok = score >= min_score
    trunk = np.where(ok[:, list(TRUNK)].all(axis=1), _chain_length(keypoints_px, TRUNK), np.nan)
    legs = np.stack(
        [
            np.where(ok[:, list(leg)].all(axis=1), _chain_length(keypoints_px, leg), np.nan)
            for leg in LEGS
        ],
        axis=1,
    )
    n_legs = (~np.isnan(legs)).sum(axis=1)
    leg = np.divide(
        np.nansum(legs, axis=1), n_legs, out=np.full(len(legs), np.nan), where=n_legs > 0
    )
    return trunk + leg


def feet_scored(score: NDArray[np.float64], min_score: float) -> NDArray[np.int64]:
    """(N,) number of feet (0 to 2) whose heel and big toe are scored ``min_score`` or more."""
    ok = score >= min_score
    return np.stack([ok[:, list(foot)].all(axis=1) for foot in FEET], axis=1).sum(axis=1)


class RtmlibPoseEstimator:
    """``PoseEstimator`` running RTMPose through rtmlib on ONNX Runtime."""

    def __init__(self, model: Any) -> None:
        self._model = model

    @classmethod
    def from_config(cls, cfg: PoseModelConfig) -> RtmlibPoseEstimator:
        """Load the pinned model, downloading it into the rtmlib cache on first use.

        Raises:
            ValueError: if the cached ONNX file does not have the pinned sha256.
        """
        from rtmlib import RTMPose
        from rtmlib.tools.file import download_checkpoint

        path = Path(download_checkpoint(cfg.model_url))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != cfg.sha256:
            raise ValueError(f"pose model {path}: sha256 {digest}, config pins {cfg.sha256}")
        model = RTMPose(
            onnx_model=str(path),
            model_input_size=cfg.input_size,
            backend="onnxruntime",
            device=cfg.device,
        )
        return cls(model)

    def estimate(
        self, image: Image, bbox_xyxy_px: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if len(bbox_xyxy_px) == 0:
            return np.zeros((0, N_KEYPOINTS, 2)), np.zeros((0, N_KEYPOINTS))
        keypoints, score = self._model(image, bboxes=bbox_xyxy_px.tolist())
        return np.asarray(keypoints, dtype=np.float64), np.asarray(score, dtype=np.float64)
