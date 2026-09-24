from pathlib import Path

import numpy as np
from fake_yolo import FakeYolo
from ultralytics.trackers.basetrack import BaseTrack

from bfcv.detection import UltralyticsTracker, tracks_from_arrays
from bfcv.interfaces import Tracker
from bfcv.pipeline import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
PLAYER = load_config(REPO_ROOT / "configs" / "thesis_baseline.yaml").player_tracker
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
