"""MediaPipe Pose Landmarker behind `bfcv.interfaces.PoseEstimator` (L1 pose round 2).

BlazePose GHUM 3D is Apache 2.0, trained on Google's own consented images
(`docs/licensing-register.md`, Table 5). The ``mediapipe`` package lives in the optional dependency
group ``mediapipe``; this is the only module that imports it, and only inside
``from_config``, so the module itself imports in the core environment.

One square crop per posed player (``skeleton.square_crop``, the model card's 25 % margin),
the landmarker in image mode with one pose. A crop in which it finds no person gives a
pose with every score 0, which the chain treats as unusable, as an unusable Body7 pose.
The 33 landmarks go to the Halpe26 slots by ``skeleton.mediapipe33_to_halpe26``; the score
of a landmark is its visibility.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from bfcv.interfaces import Image
from bfcv.touch.config import MediaPipePoseConfig
from bfcv.touch.pose import N_KEYPOINTS
from bfcv.touch.skeleton import (
    N_MEDIAPIPE33,
    mediapipe33_to_halpe26,
    pinned_file,
    square_crop,
)


class Landmarker(Protocol):
    """What the adapter needs of a landmarker: ``detect`` on one RGB (S, S, 3) image,
    returning for the found person (at most one) 33 landmarks with ``x``, ``y`` in [0, 1]
    of the image and a ``visibility``. Hides the ``mediapipe.Image`` wrapper."""

    def __call__(self, rgb: NDArray[np.uint8]) -> list[Any]: ...


def _mediapipe_landmarker(path: Path) -> Landmarker:
    import mediapipe as mp  # optional group `mediapipe`; imported nowhere else
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    def detect(rgb: NDArray[np.uint8]) -> list[Any]:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = landmarker.detect(image)
        return list(result.pose_landmarks[0]) if result.pose_landmarks else []

    return detect


class MediaPipePoseEstimator:
    """``PoseEstimator`` running the MediaPipe Pose Landmarker on one crop per box."""

    def __init__(self, landmarker: Landmarker, crop_margin: float) -> None:
        self._landmarker = landmarker
        self._margin = crop_margin

    @classmethod
    def from_config(cls, cfg: MediaPipePoseConfig, repo_root: Path) -> MediaPipePoseEstimator:
        """Load the pinned ``.task`` file. Never downloads.

        Raises:
            FileNotFoundError: if the file is missing.
            ValueError: if it has another sha256 than the config pins.
        """
        path = pinned_file(repo_root / cfg.weights, cfg.sha256)
        return cls(_mediapipe_landmarker(path), cfg.crop_margin)

    def estimate(
        self, image: Image, bbox_xyxy_px: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        n = len(bbox_xyxy_px)
        kp = np.zeros((n, N_MEDIAPIPE33, 2))
        score = np.zeros((n, N_MEDIAPIPE33))
        for i, box in enumerate(bbox_xyxy_px):
            crop, x0, y0 = square_crop(image, box, self._margin)
            side = crop.shape[0]
            landmarks = self._landmarker(crop[:, :, ::-1])  # frames are BGR
            if not landmarks:
                continue
            kp[i, :, 0] = [lm.x * side + x0 for lm in landmarks]
            kp[i, :, 1] = [lm.y * side + y0 for lm in landmarks]
            score[i] = [lm.visibility for lm in landmarks]
        if n == 0:
            return np.zeros((0, N_KEYPOINTS, 2)), np.zeros((0, N_KEYPOINTS))
        return mediapipe33_to_halpe26(kp, score)
