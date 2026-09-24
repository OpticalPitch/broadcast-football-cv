"""GT substitution: pipeline players and teams with the per-frame GT ball."""

from pathlib import Path

import pandas as pd

from bfcv.eval.substitution import with_gt_ball
from bfcv.pipeline import load_config
from bfcv.pitch_control import pitch_control_rows

REPO_ROOT = Path(__file__).resolve().parents[1]
PC_CONFIG = load_config(REPO_ROOT / "configs" / "thesis_baseline.yaml").pitch_control


def _detections() -> pd.DataFrame:
    rows = []
    for clip_id in ["a", "b"]:
        for frame_idx in [1, 2, 3]:
            for x, y, team in [(80.0, 30.0, 0), (90.0, 35.0, 1), (70.0, 40.0, 1), (50.0, 10.0, -1)]:
                rows.append(
                    {
                        "split": "train",
                        "clip_id": clip_id,
                        "action_class": "Corner",
                        "frame_idx": frame_idx,
                        "x_m": x + frame_idx,
                        "y_m": y,
                        "team_kmeans": team,
                    }
                )
    return pd.DataFrame(rows)


def _gt_ball() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "split": ["train"] * 4,
            "clip_id": ["a", "a", "b", "c"],
            "frame_idx": [1, 3, 2, 1],
            "ball_x_m": [100.0, 95.0, 20.0, 50.0],
            "ball_y_m": [30.0, 34.0, 10.0, 50.0],
        }
    )


def test_frames_without_gt_ball_are_dropped() -> None:
    pc = with_gt_ball(_detections(), _gt_ball(), PC_CONFIG)
    assert list(zip(pc["clip_id"], pc["frame_idx"], strict=True)) == [("a", 1), ("a", 3), ("b", 2)]


def test_each_frame_uses_its_own_gt_ball() -> None:
    pc = with_gt_ball(_detections(), _gt_ball(), PC_CONFIG)
    assert list(pc["ball_x_m"]) == [100.0, 95.0, 20.0]
    assert list(pc["ball_y_m"]) == [30.0, 34.0, 10.0]


def test_rows_equal_pitch_control_of_the_frame_with_that_ball() -> None:
    det = _detections()
    pc = with_gt_ball(det, _gt_ball(), PC_CONFIG)
    frame = det[(det["clip_id"] == "a") & (det["frame_idx"] == 3)]
    expected = pitch_control_rows(frame, (95.0, 34.0), PC_CONFIG)
    actual = pc[(pc["clip_id"] == "a") & (pc["frame_idx"] == 3)].reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_no_matching_ball_gives_empty_table() -> None:
    gt_ball = _gt_ball().assign(split="test")
    assert with_gt_ball(_detections(), gt_ball, PC_CONFIG).empty
