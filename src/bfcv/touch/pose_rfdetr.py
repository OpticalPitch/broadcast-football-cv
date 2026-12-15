"""RF-DETR Keypoint Preview behind `bfcv.interfaces.PoseEstimator` (L1 pose round 2).

Code and weights are Apache 2.0, trained on COCO Keypoints (`docs/licensing-register.md`, Table 5).
``rfdetr`` lives in the optional dependency group ``rfdetr``; this is the only touch
module that imports it, and only inside ``from_config``. Weights are a local file under
``RFDETR_WEIGHTS_DIR``, downloaded once by hand and pinned by sha256; with the file in
place ``rfdetr`` downloads nothing.

The model finds people itself, so it sees one square crop per frame: the smallest square
holding the posed boxes with the margin, at least ``min_crop_px`` frame pixels so players
keep their native scale; the model resizes it to its own 576 px. People from
``min_score`` on are paired with the posed boxes by the Hungarian method on the IoU; a box
takes its person from ``match_min_iou`` on, otherwise it gets a pose with every score 0
(unusable). The checkpoint has one class, people, so no class is filtered. The 17 COCO
points go to the Halpe26 slots by ``skeleton.coco17_to_halpe26``; the score of a point is
the model's keypoint confidence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from bfcv.detection_rfdetr import RFDetrWeights, resolve_weights, weights_root
from bfcv.interfaces import Image
from bfcv.touch.config import RFDetrKeypointConfig
from bfcv.touch.player_boxes import iou_xyxy
from bfcv.touch.pose import N_KEYPOINTS
from bfcv.touch.skeleton import N_COCO17, coco17_to_halpe26, square_crop


class KeypointModel(Protocol):
    """What the adapter needs of the model: ``predict`` on one RGB image, returning a
    ``supervision.KeyPoints`` with ``xy`` (N, 17, 2), ``keypoint_confidence`` (N, 17) and
    the people's boxes in ``data["xyxy"]`` (N, 4), all in pixels of the image given."""

    def predict(self, images: Any, threshold: float = ..., **kwargs: Any) -> Any: ...


def load_keypoint_model(path: Path, device: str) -> KeypointModel:
    """Load the keypoint preview from a local, checked checkpoint."""
    from rfdetr import RFDETRKeypointPreview  # optional group `rfdetr`

    if not path.is_file():
        raise FileNotFoundError(path)
    return RFDETRKeypointPreview(pretrain_weights=str(path), device=device)


def union_box(bbox_xyxy_px: NDArray[np.float64]) -> NDArray[np.float64]:
    """(4,) smallest box holding the (N, 4) boxes."""
    return np.array(
        [
            bbox_xyxy_px[:, 0].min(),
            bbox_xyxy_px[:, 1].min(),
            bbox_xyxy_px[:, 2].max(),
            bbox_xyxy_px[:, 3].max(),
        ]
    )


def match_people(
    boxes: NDArray[np.float64], people: NDArray[np.float64], min_iou: float
) -> dict[int, int]:
    """Box index to person index, Hungarian on the IoU, pairs from ``min_iou`` on."""
    if len(boxes) == 0 or len(people) == 0:
        return {}
    iou = iou_xyxy(boxes, people)
    rows, cols = linear_sum_assignment(-iou)
    return {int(r): int(c) for r, c in zip(rows, cols, strict=True) if iou[r, c] >= min_iou}


class RFDetrKeypointEstimator:
    """``PoseEstimator`` running RF-DETR Keypoint Preview on one crop per frame."""

    def __init__(self, model: KeypointModel, cfg: RFDetrKeypointConfig) -> None:
        self._model = model
        self._cfg = cfg

    @classmethod
    def from_config(
        cls, cfg: RFDetrKeypointConfig, env_file: Path | None = None
    ) -> RFDetrKeypointEstimator:
        """Load the pinned checkpoint from ``RFDETR_WEIGHTS_DIR``. Never downloads.

        Raises:
            RuntimeError: if ``RFDETR_WEIGHTS_DIR`` is unset or missing.
            FileNotFoundError: if the file is missing.
            ValueError: if it has another sha256 than the config pins.
        """
        path = resolve_weights(RFDetrWeights(cfg.weights_file, cfg.sha256), weights_root(env_file))
        return cls(load_keypoint_model(path, cfg.device), cfg)

    def estimate(
        self, image: Image, bbox_xyxy_px: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        n = len(bbox_xyxy_px)
        if n == 0:
            return np.zeros((0, N_KEYPOINTS, 2)), np.zeros((0, N_KEYPOINTS))
        cfg = self._cfg
        crop, x0, y0 = square_crop(image, union_box(bbox_xyxy_px), cfg.crop_margin, cfg.min_crop_px)
        result = self._model.predict(
            np.ascontiguousarray(crop[:, :, ::-1]), threshold=cfg.min_score
        )
        offset = np.array([x0, y0], dtype=np.float64)
        people = np.asarray(result.data["xyxy"], dtype=np.float64).reshape(-1, 4) + np.tile(
            offset, 2
        )
        xy = np.asarray(result.xy, dtype=np.float64).reshape(-1, N_COCO17, 2) + offset
        conf = np.asarray(result.keypoint_confidence, dtype=np.float64).reshape(-1, N_COCO17)
        kp = np.zeros((n, N_COCO17, 2))
        score = np.zeros((n, N_COCO17))
        for i, j in match_people(
            np.asarray(bbox_xyxy_px, float), people, cfg.match_min_iou
        ).items():
            kp[i], score[i] = xy[j], conf[j]
        return coco17_to_halpe26(kp, score)
