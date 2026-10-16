"""Homographies over a touch label window from TVCalib key frames (NC2).

The TVCalib cache ends at frame 31, and carried by the camera motion it drifts by metres
past about 200 frames. TVCalib on every window frame takes hours. So TVCalib runs on key
frames, every ``every`` frames from the first padded frame, and every other frame takes
the homography of the key frame before it, carried by the camera motion
(``camera_motion.carry_homography``). ``player_errors`` compares a frame's homography with
the one fitted to its label boxes, by the bottom centre of every ground-truth box.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from bfcv.interfaces import FrameMotion, Homographies
from bfcv.touch.camera_motion import carry_homography
from bfcv.touch.first_contact import HomographyOf, bottom_centres_m
from bfcv.touch.gt_boxes import GtBox


def key_frames(first: int, last: int, every: int) -> list[int]:
    """``first`` and every ``every``-th frame after it, up to ``last``."""
    if every < 1:
        raise ValueError(f"every must be >= 1, not {every}")
    return list(range(first, last + 1, every))


def seed_frame(homographies: Homographies, frame: int) -> int | None:
    """The last key frame up to ``frame`` with a valid homography, or None."""
    ok = homographies.frame_idx[homographies.valid & (homographies.frame_idx <= frame)]
    return int(ok.max()) if len(ok) else None


def window_homography(homographies: Homographies, motion: FrameMotion) -> HomographyOf:
    """Per frame, the homography of the key frame before it, carried by the camera motion.

    Args:
        homographies: the key frames of one clip, image pixels to pitch metres.
        motion: camera motion of the clip.

    Returns:
        frame_idx -> (3, 3) image pixels to pitch metres; None before the first valid key
        frame, for a frame outside ``motion``, or where the motion breaks between the key
        frame and the frame.
    """
    H_of = {
        int(f): H
        for f, H, ok in zip(homographies.frame_idx, homographies.H, homographies.valid, strict=True)
        if ok
    }

    def of(frame: int) -> NDArray[np.float64] | None:
        seed = seed_frame(homographies, frame)
        if seed is None:
            return None
        return carry_homography(H_of[seed], seed, frame, motion)

    return of


def player_errors(
    boxes: Sequence[GtBox], H: NDArray[np.float64], H_reference: NDArray[np.float64]
) -> NDArray[np.float64]:
    """(N,) metres between the bottom centre of each box projected by ``H`` and by the
    reference."""
    if not boxes:
        return np.empty(0)
    diff = bottom_centres_m(boxes, H) - bottom_centres_m(boxes, H_reference)
    return np.linalg.norm(diff, axis=1)
