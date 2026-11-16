"""Tracker adapters behind `bfcv.interfaces.Tracker`.

The thesis tracker (ByteTrack) runs inside ``YOLO.track`` and is ported in
``bfcv.detection.UltralyticsTracker``, so Ultralytics stays in one module. Trackers
that run on their own detections go here: the untracked A2 ball detector, and the
standalone ByteTrack of L1 option (b), which runs over any ``Detector``.

The standalone ByteTrack comes from the ``trackers`` package (Apache 2.0) in the optional
dependency group ``rfdetr``. It is imported only inside ``ByteTrackTracker``, when a
tracker is built, so this module imports in the core environment.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from bfcv.interfaces import Detections, Detector, Image, Tracks


class UntrackedDetector:
    """``Tracker`` over a plain ``Detector``: raw boxes, every row ``track_id = -1``.

    A2 runs the ball detector without ByteTrack; this keeps the pipeline's per-frame
    ball call the same for tracked and untracked ball stages.
    """

    def __init__(self, detector: Detector) -> None:
        self._detector = detector

    def reset(self) -> None:
        """Nothing to forget: no state across frames."""

    def update(self, image: Image, frame_idx: int) -> Tracks:
        detections = self._detector.detect(image, frame_idx)
        return Tracks(detections=detections, track_id=np.full(len(detections), -1, dtype=np.int64))


@dataclass(frozen=True)
class ByteTrackConfig:
    """Arguments of the standalone ByteTrack (``trackers.ByteTrackTracker``).

    Attributes:
        lost_track_buffer: frames a track without a box is kept for re-association.
        frame_rate: frames per second of the clip; scales the buffer.
        track_activation_threshold: score from which a box can start a track. A box
            under it is returned without an id.
        minimum_consecutive_frames: frames a new track must be matched before it gets
            an id; until then its boxes carry -1.
        minimum_iou_threshold: least IoU for a box to continue a track.
        high_conf_det_threshold: boxes from this score on are matched first, the rest
            in the second pass.
        prime_first_frame: run the first frame of a clip through the tracker twice.
            The package gives a new track its id only when it is matched again, so
            without this the first frame of every clip, the rest frame of a set piece,
            comes back without ids and its players get no team. Not an argument of the
            package.
    """

    lost_track_buffer: int
    frame_rate: float
    track_activation_threshold: float
    minimum_consecutive_frames: int
    minimum_iou_threshold: float
    high_conf_det_threshold: float
    prime_first_frame: bool

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ByteTrackConfig:
        return cls(
            lost_track_buffer=int(d["lost_track_buffer"]),
            frame_rate=float(d["frame_rate"]),
            track_activation_threshold=float(d["track_activation_threshold"]),
            minimum_consecutive_frames=int(d["minimum_consecutive_frames"]),
            minimum_iou_threshold=float(d["minimum_iou_threshold"]),
            high_conf_det_threshold=float(d["high_conf_det_threshold"]),
            prime_first_frame=bool(d["prime_first_frame"]),
        )


class ByteTrackTracker:
    """``Tracker`` running a standalone ByteTrack on the boxes of any ``Detector``.

    Unlike the Ultralytics adapter, the returned boxes are the detector's own, not the
    Kalman states, and every box of the frame comes back: one that belongs to no
    confirmed track has ``track_id = -1``. ByteTrack has no random part, so the same
    boxes give the same ids.

    Args:
        detector: gives the boxes of each frame.
        config: tracker arguments.
        new_tracker: builds the inner tracker; None for ``trackers.ByteTrackTracker``
            with ``config``. For tests.
        new_detections: builds the inner tracker's input from ``xyxy``, ``confidence``
            and ``class_id``; None for ``supervision.Detections``. For tests.
    """

    def __init__(
        self,
        detector: Detector,
        config: ByteTrackConfig,
        *,
        new_tracker: Callable[[], Any] | None = None,
        new_detections: Callable[..., Any] | None = None,
    ) -> None:
        self._detector = detector
        self._config = config
        self._new_tracker = new_tracker or self._bytetrack
        self._new_detections = new_detections or self._supervision
        # Built on the first frame, so stages can be put together without the package.
        self._tracker: Any | None = None

    def _bytetrack(self) -> Any:
        from trackers import ByteTrackTracker as ByteTrack  # optional group `rfdetr`

        cfg = self._config
        return ByteTrack(
            lost_track_buffer=cfg.lost_track_buffer,
            frame_rate=cfg.frame_rate,
            track_activation_threshold=cfg.track_activation_threshold,
            minimum_consecutive_frames=cfg.minimum_consecutive_frames,
            minimum_iou_threshold=cfg.minimum_iou_threshold,
            high_conf_det_threshold=cfg.high_conf_det_threshold,
        )

    @staticmethod
    def _supervision(**fields: Any) -> Any:
        import supervision  # comes with `trackers`

        return supervision.Detections(**fields)

    def reset(self) -> None:
        """Forget all tracks and restart the ids: the next frame gets a fresh inner
        tracker."""
        self._tracker = None

    def update(self, image: Image, frame_idx: int) -> Tracks:
        found = self._detector.detect(image, frame_idx)

        def boxes() -> Any:
            return self._new_detections(
                xyxy=found.bbox_xyxy_px.copy(),
                confidence=found.score.copy(),
                class_id=found.class_id.copy(),
            )

        if self._tracker is None:
            self._tracker = self._new_tracker()
            if self._config.prime_first_frame:
                self._tracker.update(boxes())
        tracked = self._tracker.update(boxes())
        n = len(tracked.xyxy)
        ids = tracked.tracker_id
        return Tracks(
            detections=Detections(
                frame_idx=np.full(n, frame_idx, dtype=np.int64),
                bbox_xyxy_px=np.asarray(tracked.xyxy, dtype=np.float64).reshape(n, 4),
                score=np.asarray(tracked.confidence, dtype=np.float64).reshape(n),
                class_id=np.asarray(tracked.class_id).astype(np.int64).reshape(n),
            ),
            track_id=(
                np.full(n, -1, dtype=np.int64)
                if ids is None
                else np.asarray(ids).astype(np.int64).reshape(n)
            ),
        )
