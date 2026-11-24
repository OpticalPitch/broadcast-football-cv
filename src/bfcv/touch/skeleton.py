"""Skeleton mappings to the Halpe26 slots the touch chain reads (L1 pose round 2).

Every pose model of the round returns the 26 Halpe26 slots of ``bfcv.touch.pose``, so the
pose table, the features, the classifier and the ranker stay unchanged code. A model
without a Halpe26 point gets it by a fixed mapping, set by the owner on 2026-11-24
(Project 2 plan, "L1 pose round 2"):

- head (17) is the nose, neck (18) the midpoint of the shoulders, mid hip (19) the
  midpoint of the hips, each derived point scored the lower of its two sources;
- COCO 17 has no point below the ankle: heel and big toe of a foot are its ankle;
- MediaPipe gives heels and foot index (the toe tip), taken as heel and big toe;
- small toes (22, 23), read by no feature, take the big toe's position with score 0.

Also the square crop the crop-based models are fed. NumPy only; no model is imported.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from bfcv.interfaces import Image
from bfcv.touch.pose import (
    HEAD,
    HIP,
    L_ANKLE,
    L_BIG_TOE,
    L_HEEL,
    L_HIP,
    L_SMALL_TOE,
    N_KEYPOINTS,
    NECK,
    R_ANKLE,
    R_BIG_TOE,
    R_HEEL,
    R_HIP,
    R_SMALL_TOE,
)

N_COCO17 = 17
N_MEDIAPIPE33 = 33
NOSE, L_SHOULDER, R_SHOULDER = 0, 5, 6

# MediaPipe Pose Landmarker index per Halpe26 slot 0..16 (the COCO 17 body points): nose,
# eyes, ears, shoulders, elbows, wrists, hips, knees, ankles.
_MEDIAPIPE_BODY = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
_MP_L_HEEL, _MP_R_HEEL, _MP_L_FOOT_INDEX, _MP_R_FOOT_INDEX = 29, 30, 31, 32


def _check(kp: NDArray[np.float64], score: NDArray[np.float64], k: int) -> None:
    if kp.ndim != 3 or kp.shape[1:] != (k, 2) or score.shape != kp.shape[:2]:
        raise ValueError(
            f"expected (N, {k}, 2) keypoints and (N, {k}) scores, got {kp.shape} and {score.shape}"
        )


def _derived(
    kp: NDArray[np.float64], score: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fill head, neck and mid hip from the body slots 0..16 already in place, and the
    small toes from the big toes (score 0)."""
    kp[:, HEAD], score[:, HEAD] = kp[:, NOSE], score[:, NOSE]
    for slot, (a, b) in ((NECK, (L_SHOULDER, R_SHOULDER)), (HIP, (L_HIP, R_HIP))):
        kp[:, slot] = (kp[:, a] + kp[:, b]) / 2
        score[:, slot] = np.minimum(score[:, a], score[:, b])
    for small, big in ((L_SMALL_TOE, L_BIG_TOE), (R_SMALL_TOE, R_BIG_TOE)):
        kp[:, small], score[:, small] = kp[:, big], 0.0
    return kp, score


def coco17_to_halpe26(
    kp: NDArray[np.float64], score: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """COCO 17 keypoints to the 26 Halpe26 slots.

    Args:
        kp: (N, 17, 2) COCO keypoints, image pixels.
        score: (N, 17) keypoint scores.

    Returns:
        (N, 26, 2) and (N, 26): slots 0..16 as given; heel and big toe of each foot at its
        ankle with the ankle's score; head, neck, mid hip and small toes as in the module
        docstring.
    """
    _check(kp, score, N_COCO17)
    out = np.zeros((len(kp), N_KEYPOINTS, 2))
    s = np.zeros((len(kp), N_KEYPOINTS))
    out[:, :N_COCO17], s[:, :N_COCO17] = kp, score
    for ankle, heel, toe in ((L_ANKLE, L_HEEL, L_BIG_TOE), (R_ANKLE, R_HEEL, R_BIG_TOE)):
        for slot in (heel, toe):
            out[:, slot], s[:, slot] = kp[:, ankle], score[:, ankle]
    return _derived(out, s)


def mediapipe33_to_halpe26(
    kp: NDArray[np.float64], score: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """MediaPipe's 33 pose landmarks to the 26 Halpe26 slots.

    Args:
        kp: (N, 33, 2) landmarks, image pixels.
        score: (N, 33) landmark visibility.

    Returns:
        (N, 26, 2) and (N, 26): the 17 body points, heels to the heel slots, foot index
        to the big toe slots; head, neck, mid hip and small toes as in the module
        docstring.
    """
    _check(kp, score, N_MEDIAPIPE33)
    out = np.zeros((len(kp), N_KEYPOINTS, 2))
    s = np.zeros((len(kp), N_KEYPOINTS))
    out[:, :N_COCO17], s[:, :N_COCO17] = kp[:, _MEDIAPIPE_BODY], score[:, _MEDIAPIPE_BODY]
    for slot, mp in (
        (L_HEEL, _MP_L_HEEL),
        (R_HEEL, _MP_R_HEEL),
        (L_BIG_TOE, _MP_L_FOOT_INDEX),
        (R_BIG_TOE, _MP_R_FOOT_INDEX),
    ):
        out[:, slot], s[:, slot] = kp[:, mp], score[:, mp]
    return _derived(out, s)


def halpe26_reduced_to_coco17(
    kp: NDArray[np.float64], score: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """A Halpe26 pose as a COCO 17 model would give it: slots 0..16 kept, the rest by
    ``coco17_to_halpe26`` (the diagnostic arm, Body7 reduced to COCO 17)."""
    _check(kp, score, N_KEYPOINTS)
    return coco17_to_halpe26(kp[:, :N_COCO17], score[:, :N_COCO17])


def square_crop(
    image: Image, box_xyxy_px: NDArray[np.float64], margin: float, min_side_px: int = 0
) -> tuple[Image, int, int]:
    """A square cut around a box, padded black where it leaves the image.

    Args:
        image: (H, W, 3) frame.
        box_xyxy_px: (4,) box in frame pixels.
        margin: side of the square over the box's longer edge (1.25 for a 25 % margin).
        min_side_px: the square is at least this many pixels.

    Returns:
        ``(crop, x0, y0)``: the (S, S, 3) crop and the frame position of its top left
        corner, so a crop point ``(u, v)`` is the frame point ``(u + x0, v + y0)``.
    """
    x1, y1, x2, y2 = (float(v) for v in box_xyxy_px)
    side = max(int(round(margin * max(x2 - x1, y2 - y1))), int(min_side_px), 1)
    x0 = int(round((x1 + x2) / 2 - side / 2))
    y0 = int(round((y1 + y2) / 2 - side / 2))
    h, w = image.shape[:2]
    crop = np.zeros((side, side, image.shape[2]), dtype=image.dtype)
    xs0, ys0, xs1, ys1 = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
    if xs1 > xs0 and ys1 > ys0:
        crop[ys0 - y0 : ys1 - y0, xs0 - x0 : xs1 - x0] = image[ys0:ys1, xs0:xs1]
    return crop, x0, y0


def pinned_file(path: Path, sha256: str) -> Path:
    """The local weight file at ``path`` if it has the pinned sha256. Never downloads.

    Raises:
        FileNotFoundError: if the file is missing.
        ValueError: if it has another checksum.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"pose weights not found at {path}; download the file once by hand, "
            "the code downloads nothing"
        )
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != sha256:
        raise ValueError(
            f"{path} has another checksum than the config pins: {digest.hexdigest()} "
            f"against {sha256}"
        )
    return path
