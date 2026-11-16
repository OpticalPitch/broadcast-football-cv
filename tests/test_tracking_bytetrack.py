"""L1/A6: the standalone ByteTrack behind ``Tracker``, over any ``Detector``."""

from typing import Any

import numpy as np
import pytest
from fake_rfdetr import FakeRfDetr

from bfcv.detection_rfdetr import RFDetrConfig, RFDetrDetector
from bfcv.interfaces import Detections, Tracker
from bfcv.tracking import ByteTrackConfig, ByteTrackTracker

IMAGE = np.zeros((240, 320, 3), dtype=np.uint8)
CONFIG = ByteTrackConfig(
    lost_track_buffer=30,
    frame_rate=25.0,
    track_activation_threshold=0.25,
    minimum_consecutive_frames=1,
    minimum_iou_threshold=0.1,
    high_conf_det_threshold=0.5,
    prime_first_frame=True,
)


class _Scripted:
    """A detector that plays back one list of ``(class, x1, y1, x2, y2, score)`` per call."""

    def __init__(self, frames: list[list[tuple[int, float, float, float, float, float]]]) -> None:
        self._frames = iter(frames)

    def detect(self, image: np.ndarray, frame_idx: int) -> Detections:
        rows = np.array(next(self._frames), dtype=np.float64).reshape(-1, 6)
        return Detections(
            frame_idx=np.full(len(rows), frame_idx, dtype=np.int64),
            bbox_xyxy_px=rows[:, 1:5],
            score=rows[:, 5],
            class_id=rows[:, 0].astype(np.int64),
        )


class _InnerStub:
    """Stands in for the ``trackers`` ByteTrack: gives every box the id of its row."""

    made = 0

    def __init__(self) -> None:
        type(self).made += 1
        self.seen: list[Any] = []

    def update(self, detections: Any) -> Any:
        self.seen.append(detections)
        detections.tracker_id = np.arange(len(detections.xyxy)) + 10
        return detections


class _Boxes:
    """The fields of ``supervision.Detections`` the adapter fills and reads."""

    def __init__(self, xyxy: np.ndarray, confidence: np.ndarray, class_id: np.ndarray) -> None:
        self.xyxy, self.confidence, self.class_id = xyxy, confidence, class_id
        self.tracker_id: np.ndarray | None = None


def _stubbed(detector: Any) -> ByteTrackTracker:
    return ByteTrackTracker(detector, CONFIG, new_tracker=_InnerStub, new_detections=_Boxes)


def test_is_a_tracker() -> None:
    assert isinstance(_stubbed(_Scripted([])), Tracker)


def test_update_hands_the_detections_over_and_returns_the_ids() -> None:
    frames = [[(0, 10, 20, 30, 80, 0.9), (2, 200, 20, 220, 80, 0.6)]]
    tracker = _stubbed(_Scripted(frames))
    tracks = tracker.update(IMAGE, 4)
    assert tracks.track_id.tolist() == [10, 11] and tracks.track_id.dtype == np.int64
    d = tracks.detections
    assert d.frame_idx.tolist() == [4, 4] and d.class_id.tolist() == [0, 2]
    assert d.bbox_xyxy_px.tolist() == [[10, 20, 30, 80], [200, 20, 220, 80]]
    assert d.score.tolist() == [0.9, 0.6] and d.bbox_xyxy_px.dtype == np.float64


def test_reset_starts_a_fresh_tracker() -> None:
    _InnerStub.made = 0
    tracker = _stubbed(_Scripted([[], [], []]))
    assert _InnerStub.made == 0  # built on the first frame, not before
    tracker.update(IMAGE, 1)
    tracker.update(IMAGE, 2)
    assert _InnerStub.made == 1
    # The first frame went through the inner tracker twice, the second once.
    assert len(tracker._tracker.seen) == 3
    tracker.reset()
    tracker.update(IMAGE, 1)
    assert _InnerStub.made == 2


def test_it_runs_over_any_detector() -> None:
    cfg = RFDetrConfig((0,), 0.3, {1: 0}, None)
    tracker = _stubbed(RFDetrDetector(FakeRfDetr(3, 320, 240), cfg))
    tracks = tracker.update(IMAGE, 1)
    assert len(tracks) == len(tracks.detections) > 0
    assert set(tracks.detections.class_id.tolist()) == {0}


def test_config_reads_its_section() -> None:
    raw = {
        "lost_track_buffer": 30,
        "frame_rate": 25,
        "track_activation_threshold": 0.25,
        "minimum_consecutive_frames": 1,
        "minimum_iou_threshold": 0.1,
        "high_conf_det_threshold": 0.5,
        "prime_first_frame": True,
    }
    assert ByteTrackConfig.from_dict(raw) == CONFIG


def _walk(n_frames: int) -> list[list[tuple[int, float, float, float, float, float]]]:
    """Two people walking apart, 3 px per frame, and a faint box that never gets an id."""
    return [
        [
            (0, 50 + 3 * i, 60, 70 + 3 * i, 120, 0.9),
            (0, 200 - 3 * i, 60, 220 - 3 * i, 120, 0.8),
            (0, 10, 150, 20, 170, 0.1),
        ]
        for i in range(n_frames)
    ]


def test_real_bytetrack_keeps_ids_and_restarts_them_on_reset() -> None:
    pytest.importorskip("trackers")
    tracker = ByteTrackTracker(_Scripted(_walk(6) + _walk(6)), CONFIG)
    first = [tracker.update(IMAGE, f) for f in range(1, 7)]

    def ids(tracks: Any, x_first: bool) -> int:
        """Track id of the left (or right) walker in a frame."""
        boxes = tracks.detections.bbox_xyxy_px
        strong = np.flatnonzero(tracks.detections.score > 0.5)
        pick = (
            strong[np.argmin(boxes[strong, 0])] if x_first else strong[np.argmax(boxes[strong, 0])]
        )
        return int(tracks.track_id[pick])

    # Primed: both walkers have their id on the first frame already.
    left = [ids(t, True) for t in first]
    right = [ids(t, False) for t in first]
    assert len(set(left)) == 1 and len(set(right)) == 1 and left[0] != right[0]
    assert left[0] >= 0 and right[0] >= 0
    # The faint box is returned, without an id.
    for tracks in first:
        faint = tracks.detections.score < 0.2
        assert faint.sum() == 1 and tracks.track_id[faint].tolist() == [-1]

    tracker.reset()
    second = [tracker.update(IMAGE, f) for f in range(1, 7)]
    for a, b in zip(first, second, strict=True):
        assert np.array_equal(a.track_id, b.track_id)
        assert np.array_equal(a.detections.bbox_xyxy_px, b.detections.bbox_xyxy_px)


def test_without_priming_the_first_frame_of_a_clip_has_no_ids() -> None:
    pytest.importorskip("trackers")
    plain = ByteTrackConfig(**{**CONFIG.__dict__, "prime_first_frame": False})
    tracker = ByteTrackTracker(_Scripted(_walk(3)), plain)
    first, second = tracker.update(IMAGE, 1), tracker.update(IMAGE, 2)
    assert first.track_id.tolist() == [-1, -1, -1]
    assert sorted(second.track_id.tolist())[1:] != [-1, -1]


def test_real_bytetrack_takes_an_empty_frame() -> None:
    pytest.importorskip("trackers")
    tracker = ByteTrackTracker(_Scripted([[], [(0, 50, 60, 70, 120, 0.9)]]), CONFIG)
    assert len(tracker.update(IMAGE, 1)) == 0
    assert len(tracker.update(IMAGE, 2)) == 1
