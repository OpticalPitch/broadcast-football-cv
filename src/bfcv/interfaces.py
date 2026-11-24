"""Stage interfaces and their outputs.

Every pipeline stage is a Protocol here. Concrete implementations (Ultralytics YOLO,
TVCalib, ...) live in the stage modules as adapters and are never imported elsewhere.

Conventions used in all shapes below:

- ``N``: number of detections in a clip (rows across all frames).
- ``T``: number of frames in a clip.
- ``frame_idx``: 1-based SoccerNet frame number within the clip, as in
  ``img1/000001.jpg``. Never seconds.
- ``_px`` suffix: image pixels, origin top-left, x right, y down.
- ``_m`` suffix: pitch metres, origin at the top-left pitch corner, x along the
  touchline in [0, 105], y along the goal line in [0, 68] (TVCalib axes shifted
  from the centre spot by ``bfcv.calibration.T_CENTRED_TO_TOPLEFT``).
- Images are ``uint8`` arrays of shape ``(H, W, 3)`` in BGR channel order.

These are a first draft; each porting cut point may refine them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]


def _check_shape(name: str, array: np.ndarray, shape: tuple[int | None, ...]) -> None:
    """Raise ValueError unless ``array`` matches ``shape`` (None matches any length)."""
    ok = array.ndim == len(shape) and all(
        want is None or got == want for got, want in zip(array.shape, shape, strict=True)
    )
    if not ok:
        raise ValueError(f"{name}: expected shape {shape}, got {array.shape}")


@dataclass(frozen=True)
class Detections:
    """Bounding boxes for one clip.

    Attributes:
        frame_idx: (N,) int64, frame index of each detection.
        bbox_xyxy_px: (N, 4) float64, boxes as (x1, y1, x2, y2) in pixels.
        score: (N,) float64, detector confidence in [0, 1].
        class_id: (N,) int64, detector class id.
    """

    frame_idx: NDArray[np.int64]
    bbox_xyxy_px: NDArray[np.float64]
    score: NDArray[np.float64]
    class_id: NDArray[np.int64]

    def __post_init__(self) -> None:
        n = len(self.frame_idx)
        _check_shape("frame_idx", self.frame_idx, (n,))
        _check_shape("bbox_xyxy_px", self.bbox_xyxy_px, (n, 4))
        _check_shape("score", self.score, (n,))
        _check_shape("class_id", self.class_id, (n,))

    def __len__(self) -> int:
        return len(self.frame_idx)


@dataclass(frozen=True)
class Tracks:
    """Detections with a track identity.

    Attributes:
        detections: the N tracked detections.
        track_id: (N,) int64, track id per detection row, stable within a clip.
    """

    detections: Detections
    track_id: NDArray[np.int64]

    def __post_init__(self) -> None:
        _check_shape("track_id", self.track_id, (len(self.detections),))

    def __len__(self) -> int:
        return len(self.track_id)


@dataclass(frozen=True)
class TeamLabels:
    """Team label per track row.

    Attributes:
        team: (N,) int64, row-aligned with the ``Tracks`` it was assigned from.
            A cluster id in ``0..k-1``, -1 means unassigned. Two teams means k=2;
            the thesis port clusters with k=3, so it also emits 2.
        features: (N, D) float64, the appearance feature each row was clustered
            on, NaN where none could be extracted (thesis: mean torso HSV, D=3).
    """

    team: NDArray[np.int64]
    features: NDArray[np.float64]

    def __post_init__(self) -> None:
        _check_shape("team", self.team, (None,))
        _check_shape("features", self.features, (len(self.team), None))

    def __len__(self) -> int:
        return len(self.team)


@dataclass(frozen=True)
class Homographies:
    """Per-frame image-to-pitch homographies for one clip.

    Attributes:
        clip_id: clip identifier.
        frame_idx: (T,) int64, frame index of each homography.
        H: (T, 3, 3) float64, maps homogeneous pixel coordinates to pitch metres.
        valid: (T,) bool, False where calibration failed (non-finite or singular
            matrix). ``H`` is NaN there and must not be used.
    """

    clip_id: str
    frame_idx: NDArray[np.int64]
    H: NDArray[np.float64]
    valid: NDArray[np.bool_]

    def __post_init__(self) -> None:
        t = len(self.frame_idx)
        _check_shape("frame_idx", self.frame_idx, (t,))
        _check_shape("H", self.H, (t, 3, 3))
        _check_shape("valid", self.valid, (t,))

    def __len__(self) -> int:
        return len(self.frame_idx)


@dataclass(frozen=True)
class BallPosition:
    """One resting ball position per clip (set piece), in pitch metres.

    Attributes:
        clip_id: clip identifier.
        x_m: x in pitch metres.
        y_m: y in pitch metres.
        n_raw_detections: frames with a detected ball on the pitch.
        n_interpolated: frames filled by gap interpolation.
        autonomous: True if found without fallback or manual input.
    """

    clip_id: str
    x_m: float
    y_m: float
    n_raw_detections: int
    n_interpolated: int
    autonomous: bool


@dataclass(frozen=True)
class BallTrack:
    """Per-frame ball track for one clip, in pitch metres and seconds.

    Lost frames have ``lost`` True and NaN in every state array.

    Attributes:
        clip_id: clip identifier.
        frame_idx: (T,) int64, the frames the ball detector ran on, ascending.
        xy_m: (T, 2) float64, smoothed position in pitch metres.
        v_mps: (T, 2) float64, smoothed velocity in metres per second.
        a_mps2: (T, 2) float64, smoothed acceleration in metres per second squared.
        observed: (T,) bool, True where a ball box was accepted as the measurement.
        lost: (T,) bool, True where the track has no estimate (outside every
            segment of the track).
    """

    clip_id: str
    frame_idx: NDArray[np.int64]
    xy_m: NDArray[np.float64]
    v_mps: NDArray[np.float64]
    a_mps2: NDArray[np.float64]
    observed: NDArray[np.bool_]
    lost: NDArray[np.bool_]

    def __post_init__(self) -> None:
        t = len(self.frame_idx)
        _check_shape("frame_idx", self.frame_idx, (t,))
        _check_shape("xy_m", self.xy_m, (t, 2))
        _check_shape("v_mps", self.v_mps, (t, 2))
        _check_shape("a_mps2", self.a_mps2, (t, 2))
        _check_shape("observed", self.observed, (t,))
        _check_shape("lost", self.lost, (t,))

    def __len__(self) -> int:
        return len(self.frame_idx)


@dataclass(frozen=True)
class BallTrackPx:
    """Per-frame ball track for one clip, in image pixels and seconds.

    Valid for a ball in flight, unlike ``BallTrack`` on the pitch plane. The camera
    moves, so the velocity is the apparent one in the image. Lost frames have ``lost``
    True and NaN in every state array.

    Attributes:
        clip_id: clip identifier.
        frame_idx: (T,) int64, the frames the ball detector ran on, ascending.
        xy_px: (T, 2) float64, smoothed position in image pixels.
        v_pxps: (T, 2) float64, smoothed velocity in pixels per second.
        a_pxps2: (T, 2) float64, smoothed acceleration in pixels per second squared.
        diameter_px: (T,) float64, longer side of the accepted ball box, NaN where
            the position is bridged or lost.
        observed: (T,) bool, True where a ball box was accepted as the measurement.
        lost: (T,) bool, True where the track has no estimate.
    """

    clip_id: str
    frame_idx: NDArray[np.int64]
    xy_px: NDArray[np.float64]
    v_pxps: NDArray[np.float64]
    a_pxps2: NDArray[np.float64]
    diameter_px: NDArray[np.float64]
    observed: NDArray[np.bool_]
    lost: NDArray[np.bool_]

    def __post_init__(self) -> None:
        t = len(self.frame_idx)
        _check_shape("frame_idx", self.frame_idx, (t,))
        _check_shape("xy_px", self.xy_px, (t, 2))
        _check_shape("v_pxps", self.v_pxps, (t, 2))
        _check_shape("a_pxps2", self.a_pxps2, (t, 2))
        _check_shape("diameter_px", self.diameter_px, (t,))
        _check_shape("observed", self.observed, (t,))
        _check_shape("lost", self.lost, (t,))

    def __len__(self) -> int:
        return len(self.frame_idx)


@dataclass(frozen=True)
class FrameMotion:
    """Camera motion between consecutive frames of one clip, as homographies in pixels.

    Attributes:
        clip_id: clip identifier.
        frame_idx: (T,) int64, ascending.
        H: (T, 3, 3) float64, ``H[i]`` maps homogeneous pixels of frame
            ``frame_idx[i - 1]`` to pixels of frame ``frame_idx[i]``.
        valid: (T,) bool, False for the first frame and where no motion was found;
            ``H`` is NaN there.
    """

    clip_id: str
    frame_idx: NDArray[np.int64]
    H: NDArray[np.float64]
    valid: NDArray[np.bool_]

    def __post_init__(self) -> None:
        t = len(self.frame_idx)
        _check_shape("frame_idx", self.frame_idx, (t,))
        _check_shape("H", self.H, (t, 3, 3))
        _check_shape("valid", self.valid, (t,))

    def __len__(self) -> int:
        return len(self.frame_idx)


@dataclass(frozen=True)
class Poses:
    """Body keypoints of posed players, one row per player and frame.

    ``K`` is the number of keypoints of the skeleton (26 for Halpe26).

    Attributes:
        frame_idx: (N,) int64, frame index of each pose.
        track_id: (N,) int64, track id of the posed player.
        keypoints_px: (N, K, 2) float64, keypoint (x, y) in image pixels.
        score: (N, K) float64, keypoint confidence, higher is better.
    """

    frame_idx: NDArray[np.int64]
    track_id: NDArray[np.int64]
    keypoints_px: NDArray[np.float64]
    score: NDArray[np.float64]

    def __post_init__(self) -> None:
        n = len(self.frame_idx)
        k = self.score.shape[1] if self.score.ndim == 2 else None
        _check_shape("frame_idx", self.frame_idx, (n,))
        _check_shape("track_id", self.track_id, (n,))
        _check_shape("keypoints_px", self.keypoints_px, (n, k, 2))
        _check_shape("score", self.score, (n, k))

    def __len__(self) -> int:
        return len(self.frame_idx)


@runtime_checkable
class Calibrator(Protocol):
    def homographies(self, clip_id: str) -> Homographies:
        """Return homographies for a clip, loaded from cache where available."""
        ...


@runtime_checkable
class Detector(Protocol):
    def detect(self, image: Image, frame_idx: int) -> Detections:
        """Detect objects in one (H, W, 3) BGR frame."""
        ...


@runtime_checkable
class Tracker(Protocol):
    """Online tracker, fed one frame at a time in frame order.

    Detection may be fused into the tracker, as in the thesis Ultralytics adapter,
    where ByteTrack runs inside the detector call and returns tracker-state boxes.
    """

    def reset(self) -> None:
        """Forget all tracks, and restart track ids, before a new clip."""
        ...

    def update(self, image: Image, frame_idx: int) -> Tracks:
        """Track one (H, W, 3) BGR frame. Untracked rows have ``track_id = -1``."""
        ...


@runtime_checkable
class TeamAssigner(Protocol):
    def assign(self, tracks: Tracks, images: Mapping[int, Image]) -> TeamLabels:
        """Label each track row with a team. ``images`` maps frame_idx to frame."""
        ...


@runtime_checkable
class BallTracker(Protocol):
    def locate(
        self, clip_id: str, detections: Detections, homographies: Homographies
    ) -> BallPosition | None:
        """Return the resting ball position, or None if a fallback is needed."""
        ...


@runtime_checkable
class BallTrackFilter(Protocol):
    def track(
        self,
        clip_id: str,
        detections: Detections,
        homographies: Homographies,
        frames: NDArray[np.int64],
    ) -> BallTrack:
        """Return the per-frame ball track over ``frames``, the frames the ball
        detector ran on (with or without a box or a valid homography)."""
        ...


@runtime_checkable
class CameraMotionEstimator(Protocol):
    def estimate(self, prev: Image, cur: Image) -> tuple[NDArray[np.float64], int] | None:
        """Return ``(H, n_inliers)``, the (3, 3) homography from the pixels of ``prev``
        to the pixels of ``cur`` (both (H, W, 3) BGR) and its support, or None."""
        ...


@runtime_checkable
class ImageBallTracker(Protocol):
    def track(
        self,
        clip_id: str,
        detections: Detections,
        frames: NDArray[np.int64],
        motion: FrameMotion | None = None,
    ) -> BallTrackPx:
        """Return the per-frame ball track in image pixels over ``frames``, the frames
        the ball detector ran on (with or without a box). ``motion`` may help to tell
        the ball from static objects; the track stays in raw image pixels."""
        ...


@runtime_checkable
class PoseEstimator(Protocol):
    def estimate(
        self, image: Image, bbox_xyxy_px: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Pose the players in the given (N, 4) boxes of one (H, W, 3) BGR frame.

        Returns:
            ``(keypoints_px (N, K, 2), score (N, K))`` in box order, keypoints in
            frame pixels.
        """
        ...


@runtime_checkable
class DepthEstimator(Protocol):
    def estimate(self, image: Image) -> NDArray[np.float64]:
        """Relative inverse depth of one (H, W, 3) BGR image.

        Returns:
            (H, W) float64, larger for what is nearer the camera. The scale and the
            offset are unknown and differ between images, so values compare only
            inside one image.
        """
        ...


@runtime_checkable
class FrameClassifier(Protocol):
    """Binary classifier over per-frame feature rows; NaN marks a missing feature."""

    def fit(self, x: NDArray[np.float64], y: NDArray[np.bool_]) -> None:
        """Train on (N, F) feature rows and their (N,) targets, forgetting any earlier fit."""
        ...

    def score(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the (N,) score in [0, 1] of the positive class for (N, F) feature rows."""
        ...


@runtime_checkable
class LineSegmenter(Protocol):
    """Pitch line classes per pixel (L1 calibration round, ``bfcv.lines``)."""

    def segment(self, images: list[Image]) -> NDArray[np.uint8]:
        """Classify the pixels of (H, W, 3) BGR frames of one size.

        Returns:
            (B, h, w) uint8 class masks at the segmenter's own size: 0 the background,
            ``k + 1`` the line class ``bfcv.lines.pitch.LINE_CLASSES[k]``.
        """
        ...
