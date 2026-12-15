"""Camera motion between consecutive frames, from the images (B3).

A broadcast camera pans and zooms, so an object fixed in the world moves in the image.
The motion of the background between two frames is a homography; with it, positions
from different frames can be mapped into one frame's pixels (stabilised), and a static
object stays put. No calibration and no pitch model is involved. Frame indices are
1-based; positions are image pixels at full resolution.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.interfaces import CameraMotionEstimator, FrameMotion, Image
from bfcv.io import ClipInfo

_H_COLUMNS = ["h00", "h01", "h02", "h10", "h11", "h12", "h20", "h21", "h22"]
# One row per clip and frame: the homography from the previous row's frame to this one.
MOTION_COLUMNS = [
    "split",
    "clip_id",
    "action_class",
    "frame_idx",
    *_H_COLUMNS,
    "n_inliers",
    "valid",
]


@dataclass(frozen=True)
class LkMotionConfig:
    """Settings of ``LkCameraMotion``.

    Attributes:
        scale: frames are resized by this factor before corners are tracked.
        max_corners: corners picked on the previous frame, at most.
        quality: corner quality relative to the best corner of the frame.
        min_distance_px: least distance between two corners, pixels of the resized frame.
        window_px: side of the Lucas-Kanade search window, pixels of the resized frame.
        levels: pyramid levels on top of the base level.
        ransac_px: reprojection error up to which a corner is an inlier, resized pixels.
        min_inliers: a homography with fewer inliers is rejected.
    """

    scale: float
    max_corners: int
    quality: float
    min_distance_px: float
    window_px: int
    levels: int
    ransac_px: float
    min_inliers: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> LkMotionConfig:
        return cls(
            scale=float(d["scale"]),
            max_corners=int(d["max_corners"]),
            quality=float(d["quality"]),
            min_distance_px=float(d["min_distance_px"]),
            window_px=int(d["window_px"]),
            levels=int(d["levels"]),
            ransac_px=float(d["ransac_px"]),
            min_inliers=int(d["min_inliers"]),
        )


class LkCameraMotion:
    """``CameraMotionEstimator`` from sparse optical flow: corners of the previous frame
    tracked into the current one (pyramidal Lucas-Kanade), then a RANSAC homography.
    Players and the ball move against the background and fall out as outliers."""

    def __init__(self, config: LkMotionConfig) -> None:
        self._config = config
        # Resized pixels to full-resolution pixels and back.
        self._S = np.diag([config.scale, config.scale, 1.0])
        self._S_inv = np.linalg.inv(self._S)

    def _grey(self, image: Image) -> NDArray[np.uint8]:
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        s = self._config.scale
        return cv2.resize(grey, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    def estimate(
        self, prev: Image, cur: Image, mask: NDArray[np.bool_] | None = None
    ) -> tuple[NDArray[np.float64], int] | None:
        """``(H, n_inliers)``: (3, 3) homography from ``prev`` pixels to ``cur`` pixels at
        full resolution, or None if too few corners can be followed.

        ``mask``: (H, W) at full resolution, True where a corner of ``prev`` may be
        taken (moving objects masked out); None takes corners anywhere."""
        cfg = self._config
        a, b = self._grey(prev), self._grey(cur)
        small = None
        if mask is not None:
            small = cv2.resize(
                mask.astype(np.uint8) * 255,
                (a.shape[1], a.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        corners = cv2.goodFeaturesToTrack(
            a, cfg.max_corners, cfg.quality, cfg.min_distance_px, mask=small
        )
        if corners is None or len(corners) < cfg.min_inliers:
            return None
        moved, status, _ = cv2.calcOpticalFlowPyrLK(
            a, b, corners, None, winSize=(cfg.window_px, cfg.window_px), maxLevel=cfg.levels
        )
        ok = status.ravel() == 1
        if int(ok.sum()) < cfg.min_inliers:
            return None
        H, inliers = cv2.findHomography(corners[ok], moved[ok], cv2.RANSAC, cfg.ransac_px)
        if H is None or int(inliers.sum()) < cfg.min_inliers or not np.isfinite(H).all():
            return None
        return self._S_inv @ H @ self._S, int(inliers.sum())


def motion_clip(
    clip_id: str,
    frames: NDArray[np.int64],
    load: Callable[[int], Image | None],
    estimator: CameraMotionEstimator,
) -> tuple[FrameMotion, NDArray[np.int64]]:
    """Camera motion over the frames of a clip.

    Args:
        clip_id: the clip.
        frames: (T,) frames, ascending.
        load: frame_idx -> (H, W, 3) BGR image, None if the frame is missing.
        estimator: the motion stage.

    Returns:
        ``(motion, n_inliers)``. ``motion.H[i]`` maps pixels of ``frames[i - 1]`` to
        ``frames[i]``; row 0, rows next to a missing image and rows the estimator gave
        up on are invalid, with NaN in ``H`` and 0 inliers.
    """
    frames = np.unique(np.asarray(frames, dtype=np.int64))
    H = np.full((len(frames), 3, 3), np.nan)
    valid = np.zeros(len(frames), dtype=bool)
    n_inliers = np.zeros(len(frames), dtype=np.int64)
    prev: Image | None = None
    for i, frame in enumerate(frames.tolist()):
        image = load(frame)
        if prev is not None and image is not None:
            result = estimator.estimate(prev, image)
            if result is not None:
                H[i], n_inliers[i] = result
                valid[i] = True
        prev = image
    return FrameMotion(clip_id=clip_id, frame_idx=frames, H=H, valid=valid), n_inliers


def stabilise(
    xy_px: NDArray[np.float64], frames: NDArray[np.int64], motion: FrameMotion
) -> NDArray[np.float64] | None:
    """Map positions from their own frames into the pixels of the first one.

    Args:
        xy_px: (N, 2) positions, one per entry of ``frames``.
        frames: (N,) frame of each position, ascending.
        motion: camera motion of the clip.

    Returns:
        (N, 2) positions in the pixels of ``frames[0]``, or None if a frame is not in
        ``motion`` or a frame pair between the first and the last has no valid motion.
    """
    row_of = {int(f): i for i, f in enumerate(motion.frame_idx)}
    first, last = row_of.get(int(frames[0])), row_of.get(int(frames[-1]))
    if first is None or last is None or not motion.valid[first + 1 : last + 1].all():
        return None
    to_first = {first: np.eye(3)}
    for row in range(first + 1, last + 1):
        to_first[row] = to_first[row - 1] @ np.linalg.inv(motion.H[row])
    out = np.empty((len(frames), 2))
    for k, (frame, xy) in enumerate(zip(frames.tolist(), xy_px, strict=True)):
        row = row_of.get(frame)
        if row is None:
            return None
        p = to_first[row] @ np.array([xy[0], xy[1], 1.0])
        out[k] = p[:2] / p[2]
    return out if np.isfinite(out).all() else None


def carry(
    xy_px: NDArray[np.float64], frame: int, motion: FrameMotion
) -> dict[int, NDArray[np.float64]]:
    """Where a point that is fixed in the scene lies on the frames after ``frame``.

    Args:
        xy_px: (2,) position in the pixels of ``frame``.
        frame: a frame of ``motion``.
        motion: camera motion of the clip.

    Returns:
        frame -> (2,) position in that frame's pixels, from ``frame`` itself up to the
        frame before the first pair without valid motion; empty if ``frame`` is not in
        ``motion``.
    """
    rows = np.flatnonzero(motion.frame_idx == frame)
    if len(rows) == 0:
        return {}
    out = {int(frame): np.asarray(xy_px, dtype=np.float64)}
    p = np.array([xy_px[0], xy_px[1], 1.0])
    for row in range(int(rows[0]) + 1, len(motion)):
        if not motion.valid[row]:
            break
        p = motion.H[row] @ p
        if not np.isfinite(p).all() or p[2] == 0:
            break
        out[int(motion.frame_idx[row])] = p[:2] / p[2]
    return out


def carry_homography(
    H_px_to_pitch: NDArray[np.float64], frame: int, to_frame: int, motion: FrameMotion
) -> NDArray[np.float64] | None:
    """The image-to-pitch homography of a later frame, from the one of ``frame``.

    The camera motion maps the pixels of ``frame`` to those of ``to_frame``; its inverse
    followed by the homography of ``frame`` maps the pixels of ``to_frame`` to the pitch.

    Args:
        H_px_to_pitch: (3, 3) homography of ``frame``, image pixels to pitch metres.
        frame: a frame of ``motion``.
        to_frame: a frame of ``motion``, not before ``frame``.
        motion: camera motion of the clip.

    Returns:
        (3, 3) image pixels of ``to_frame`` to pitch metres, or None if a frame is not
        in ``motion``, ``to_frame`` is earlier, or a frame pair between them has no
        valid motion.
    """
    row_of = {int(f): i for i, f in enumerate(motion.frame_idx)}
    first, last = row_of.get(int(frame)), row_of.get(int(to_frame))
    if first is None or last is None or last < first:
        return None
    if not motion.valid[first + 1 : last + 1].all():
        return None
    moved = np.eye(3)
    for row in range(first + 1, last + 1):
        moved = motion.H[row] @ moved
    H = H_px_to_pitch @ np.linalg.inv(moved)
    return H if np.isfinite(H).all() else None


def join_motion(lead: FrameMotion, window: FrameMotion) -> FrameMotion:
    """One motion over the frames of ``lead`` followed by the later frames of ``window``.

    ``lead`` has to end on a frame of ``window``, so the first row taken from ``window``
    maps from the last frame of ``lead``.

    Raises:
        ValueError: if the last frame of ``lead`` is not a frame of ``window``.
    """
    last = int(lead.frame_idx[-1])
    if last not in set(window.frame_idx.tolist()):
        raise ValueError(f"{lead.clip_id}: lead-in motion ends on frame {last}, not in the window")
    later = window.frame_idx > last
    return FrameMotion(
        clip_id=window.clip_id,
        frame_idx=np.concatenate([lead.frame_idx, window.frame_idx[later]]),
        H=np.concatenate([lead.H, window.H[later]]),
        valid=np.concatenate([lead.valid, window.valid[later]]),
    )


def motion_rows(clip: ClipInfo, motion: FrameMotion, n_inliers: NDArray[np.int64]) -> pd.DataFrame:
    """The camera motion of one clip as ``MOTION_COLUMNS`` rows."""
    rows = pd.DataFrame(motion.H.reshape(-1, 9), columns=_H_COLUMNS)
    rows["split"] = clip.split
    rows["clip_id"] = clip.clip_id
    rows["action_class"] = clip.action_class
    rows["frame_idx"] = motion.frame_idx
    rows["n_inliers"] = n_inliers
    rows["valid"] = motion.valid
    return rows[MOTION_COLUMNS]


def load_motion(path: Path) -> dict[str, FrameMotion]:
    """Camera motion by ``clip_id`` from a table written with ``motion_rows``."""
    df = pd.read_parquet(path)
    out: dict[str, FrameMotion] = {}
    for clip_id, rows in df.groupby("clip_id", sort=True):
        rows = rows.sort_values("frame_idx")
        out[str(clip_id)] = FrameMotion(
            clip_id=str(clip_id),
            frame_idx=rows["frame_idx"].to_numpy(dtype=np.int64),
            H=rows[_H_COLUMNS].to_numpy(dtype=np.float64).reshape(-1, 3, 3),
            valid=rows["valid"].to_numpy(dtype=bool),
        )
    return out
