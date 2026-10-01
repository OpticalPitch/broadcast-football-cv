"""Tracker adapters behind `bfcv.interfaces.Tracker`.

The thesis tracker (ByteTrack) runs inside ``YOLO.track`` and is ported in
``bfcv.detection.UltralyticsTracker``, so Ultralytics stays in one module. Trackers
that run on their own detections (e.g. the A2 ball Kalman tracker) go here.
"""

from __future__ import annotations

import numpy as np

from bfcv.interfaces import Detector, Image, Tracks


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
