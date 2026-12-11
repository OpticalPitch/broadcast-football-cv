"""Cached ball boxes of the B3 pre-work: loader and the raw-box baseline."""

from pathlib import Path

import numpy as np
import pytest

from bfcv.interfaces import Detections
from bfcv.touch.ball_boxes import (
    cache_path,
    detect_ball_boxes,
    load_ball_boxes,
    save_ball_boxes,
    top_box_positions,
)


def _save(path: Path) -> None:
    np.savez(
        path,
        run_frames=np.array([3, 4, 5, 6]),
        load_s=np.zeros(4),
        detect_s=np.zeros(4),
        det_frame=np.array([4, 4, 6]),
        det_bbox=np.array([[0, 0, 10, 10], [100, 100, 120, 110], [50, 50, 60, 60]], dtype=float),
        det_score=np.array([0.3, 0.6, 0.1]),
    )


def test_load_ball_boxes_reads_one_clip_and_variant(tmp_path: Path) -> None:
    _save(tmp_path / "SNGS-1__tiles2x.npz")
    detections, frames = load_ball_boxes(tmp_path, "SNGS-1", "tiles2x", class_id=1)
    assert frames.tolist() == [3, 4, 5, 6] and frames.dtype == np.int64
    assert detections.frame_idx.tolist() == [4, 4, 6]
    assert detections.bbox_xyxy_px.shape == (3, 4)
    assert detections.score.tolist() == [0.3, 0.6, 0.1]
    assert detections.class_id.tolist() == [1, 1, 1]


def test_load_ball_boxes_handles_a_clip_without_boxes(tmp_path: Path) -> None:
    np.savez(
        tmp_path / "SNGS-1__tiles2x.npz",
        run_frames=np.array([3, 4]),
        det_frame=np.array([], dtype=np.int64),
        det_bbox=np.zeros((0, 4)),
        det_score=np.array([]),
    )
    detections, frames = load_ball_boxes(tmp_path, "SNGS-1", "tiles2x", class_id=1)
    assert len(detections) == 0 and frames.tolist() == [3, 4]
    assert np.isnan(top_box_positions(detections, frames, 0.25)).all()


def test_load_ball_boxes_names_the_missing_clip(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="SNGS-2 \\(tiles2x\\)"):
        load_ball_boxes(tmp_path, "SNGS-2", "tiles2x", class_id=1)


def test_top_box_positions_takes_the_best_box_from_the_score_floor(tmp_path: Path) -> None:
    _save(tmp_path / "SNGS-1__tiles2x.npz")
    detections, frames = load_ball_boxes(tmp_path, "SNGS-1", "tiles2x", class_id=1)
    xy = top_box_positions(detections, frames, 0.25)
    assert xy.shape == (4, 2)
    assert xy[1].tolist() == [110.0, 105.0]  # frame 4: the 0.6 box, not the 0.3 box
    assert np.isnan(xy[[0, 2, 3]]).all()  # frame 6 has only a 0.1 box
    assert top_box_positions(detections, frames, 0.05)[3].tolist() == [55.0, 55.0]


# The writer of the pre-work (touch_ball_box_cache).


class _FakeBallDetector:
    """One box per even frame at (frame, frame), score frame / 100."""

    def __init__(self) -> None:
        self.seen: list[int] = []

    def detect(self, image: np.ndarray, frame_idx: int) -> Detections:
        self.seen.append(frame_idx)
        n = 1 if frame_idx % 2 == 0 else 0
        f = float(frame_idx)
        return Detections(
            frame_idx=np.full(n, frame_idx, dtype=np.int64),
            bbox_xyxy_px=np.array([[f, f, f + 10, f + 10]] * n, dtype=float).reshape(-1, 4),
            score=np.full(n, frame_idx / 100),
            class_id=np.full(n, 1, dtype=np.int64),
        )


def _image(frame: int) -> np.ndarray | None:
    return None if frame == 5 else np.zeros((4, 4, 3), dtype=np.uint8)


def test_detect_ball_boxes_writes_what_the_loader_reads(tmp_path: Path) -> None:
    detector = _FakeBallDetector()
    arrays = detect_ball_boxes(detector, [3, 4, 5, 6], _image)
    assert detector.seen == [3, 4, 6]  # frame 5 has no image and is not run
    assert arrays["run_frames"].tolist() == [3, 4, 6]
    assert arrays["load_s"].shape == arrays["detect_s"].shape == (3,)
    save_ball_boxes(cache_path(tmp_path / "cache", "SNGS-1", "full1280"), arrays)
    detections, frames = load_ball_boxes(tmp_path / "cache", "SNGS-1", "full1280", class_id=1)
    assert frames.tolist() == [3, 4, 6]
    assert detections.frame_idx.tolist() == [4, 6]
    assert detections.bbox_xyxy_px.tolist() == [[4, 4, 14, 14], [6, 6, 16, 16]]
    assert detections.score.tolist() == [0.04, 0.06]


def test_detect_ball_boxes_on_a_clip_without_any_box(tmp_path: Path) -> None:
    arrays = detect_ball_boxes(_FakeBallDetector(), [3, 5], _image)
    assert arrays["run_frames"].tolist() == [3]
    assert arrays["det_bbox"].shape == (0, 4) and len(arrays["det_frame"]) == 0
    save_ball_boxes(tmp_path / "x__v.npz", arrays)
    detections, _ = load_ball_boxes(tmp_path, "x", "v", class_id=1)
    assert len(detections) == 0
