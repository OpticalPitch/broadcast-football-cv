"""Cached ball boxes of the B3 pre-work: loader and the raw-box baseline."""

from pathlib import Path

import numpy as np
import pytest

from bfcv.touch.ball_boxes import load_ball_boxes, top_box_positions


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
