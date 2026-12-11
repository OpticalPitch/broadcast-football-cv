from pathlib import Path

import numpy as np
from fake_yolo import FakeYolo
from ultralytics.trackers.basetrack import BaseTrack

from bfcv.detection import UltralyticsDetector, UltralyticsTracker, tracks_from_arrays
from bfcv.interfaces import Detector, Tracker
from bfcv.pipeline import load_config
from bfcv.tracking import UntrackedDetector

REPO_ROOT = Path(__file__).resolve().parents[1]
PLAYER = load_config(REPO_ROOT / "configs" / "thesis_baseline.yaml").player_tracker
A2_BALL = load_config(REPO_ROOT / "configs" / "pipeline_corner_ball_tiles.yaml").ball_detector
IMAGE = np.zeros((240, 320, 3), dtype=np.uint8)


class _ByteTrackStub:
    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1


class _Predictor:
    def __init__(self) -> None:
        self.trackers = [_ByteTrackStub()]


def test_is_a_tracker() -> None:
    assert isinstance(UltralyticsTracker(FakeYolo(0, 320, 240), PLAYER), Tracker)


def test_reset_resets_existing_bytetrack() -> None:
    model = FakeYolo(0, 320, 240)
    model.predictor = _Predictor()
    UltralyticsTracker(model, PLAYER).reset()
    assert model.predictor.trackers[0].resets == 1


def test_reset_without_tracker_restarts_shared_ids() -> None:
    BaseTrack._count = 41
    UltralyticsTracker(FakeYolo(0, 320, 240), PLAYER).reset()
    assert BaseTrack.next_id() == 1
    BaseTrack.reset_id()


def test_arrays_without_ids_are_untracked() -> None:
    xyxy = np.array([[1.5, 2.25, 10.125, 20.0]], dtype=np.float32)
    tracks = tracks_from_arrays(xyxy, np.array([0.3], np.float32), np.array([2.0]), None, 7)
    assert tracks.track_id.tolist() == [-1]
    assert tracks.detections.frame_idx.tolist() == [7]
    assert tracks.detections.class_id.tolist() == [2]
    np.testing.assert_array_equal(tracks.detections.bbox_xyxy_px, xyxy.astype(np.float64))
    assert tracks.detections.score[0] == float(np.float32(0.3))


def test_update_handles_frames_without_boxes() -> None:
    model = FakeYolo(0, 320, 240)
    tracker = UltralyticsTracker(model, PLAYER)
    sizes = [len(tracker.update(IMAGE, f)) for f in range(1, 40)]
    assert 0 in sizes and max(sizes) > 0
    assert model.calls[0] == {
        "conf": 0.25,
        "imgsz": 1280,
        "classes": [0, 2],
        "tracker": "bytetrack.yaml",
        "persist": True,
        "device": "cpu",
        "verbose": False,
        "augment": True,
        "agnostic_nms": True,
    }


def test_raw_detector_predicts_without_ids() -> None:
    assert A2_BALL is not None
    model = FakeYolo(0, 320, 240)
    detector = UltralyticsDetector(model, A2_BALL.predict)
    assert isinstance(detector, Detector)
    found = [detector.detect(IMAGE, f) for f in range(1, 40)]
    assert 0 in [len(d) for d in found] and max(len(d) for d in found) > 0
    assert all(d.frame_idx.tolist() == [f] * len(d) for f, d in enumerate(found, 1))
    assert all(d.bbox_xyxy_px.dtype == np.float64 and d.score.dtype == np.float64 for d in found)
    assert all((d.score >= 0.25).all() for d in found)
    assert model.calls[0] == {
        "conf": 0.25,
        "imgsz": 1280,
        "classes": [1],
        "device": "cpu",
        "verbose": False,
        "augment": False,
        "agnostic_nms": False,
        "shape": IMAGE.shape,
    }


def test_untracked_detector_is_a_tracker_with_no_ids() -> None:
    assert A2_BALL is not None
    tracker = UntrackedDetector(UltralyticsDetector(FakeYolo(0, 320, 240), A2_BALL.predict))
    assert isinstance(tracker, Tracker)
    tracker.reset()
    tracks = [tracker.update(IMAGE, f) for f in range(1, 20)]
    assert sum(len(t) for t in tracks) > 0
    assert all((t.track_id == -1).all() for t in tracks)
