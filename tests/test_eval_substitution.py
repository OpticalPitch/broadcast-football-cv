"""GT substitution: pipeline players and teams with the per-frame GT ball."""

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from bfcv.calibration import project_points
from bfcv.eval.gt_homography import GT_H_COLUMNS
from bfcv.eval.substitution import (
    with_gt_ball,
    with_gt_homography,
    with_gt_positions,
    with_gt_teams,
    with_pipeline_ball,
)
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


def test_clip_mode_votes_one_attacker_per_clip_with_the_gt_balls() -> None:
    det = _detections()
    # Players sit at (80 + f, 30) team 0, (90 + f, 35) and (70 + f, 40) team 1.
    gt_ball = pd.DataFrame(
        {
            "split": ["train"] * 5,
            "clip_id": ["a", "a", "a", "b", "b"],
            "frame_idx": [1, 2, 3, 1, 2],
            "ball_x_m": [84.0, 84.0, 94.0, 82.0, 65.0],
            "ball_y_m": [30.0, 30.0, 35.0, 30.0, 45.0],
        }
    )
    clip_cfg = dataclasses.replace(PC_CONFIG, attack_team="clip", attack_gate_m=5.0)
    per_frame = with_gt_ball(det, gt_ball, PC_CONFIG)
    per_clip = with_gt_ball(det, gt_ball, clip_cfg)
    # a: frames 1 and 2 vote team 0, frame 3 team 1, so team 0 (1 player) attacks all.
    # b: frame 1 votes team 0 (1.0 m); frame 2's nearest (team 1) is 8.6 m away, no vote.
    assert list(per_clip["n_attackers"]) == [1, 1, 1, 1, 1]
    assert list(per_frame["n_attackers"]) == [1, 1, 2, 1, 2]


def test_no_matching_ball_gives_empty_table() -> None:
    gt_ball = _gt_ball().assign(split="test")
    assert with_gt_ball(_detections(), gt_ball, PC_CONFIG).empty


def _balls() -> pd.DataFrame:
    return pd.DataFrame(
        {"split": ["train"], "clip_id": ["a"], "x_pitch": [100.0], "y_pitch": [34.0]}
    )


def test_pipeline_ball_rerun_uses_each_clips_resting_ball() -> None:
    det = _detections()
    pc = with_pipeline_ball(det, _balls(), PC_CONFIG)
    # Clip b has no ball row, so it gives no pitch control, as in the pipeline.
    expected = pitch_control_rows(det[det["clip_id"] == "a"], (100.0, 34.0), PC_CONFIG)
    pd.testing.assert_frame_equal(pc, expected, check_exact=True)


def _team_scene() -> tuple[pd.DataFrame, pd.DataFrame]:
    det = pd.DataFrame(
        [
            ("train", "a", 1, 0, False),  # matched, GT right
            ("train", "a", 1, 0, False),  # matched, GT right
            ("train", "a", 1, 0, False),  # matched, GT left: cluster 0 majority is right
            ("train", "a", 2, 0, False),  # unmatched: takes cluster 0 side (right)
            ("train", "a", 1, 1, False),  # matched, GT left
            ("train", "a", 2, 1, False),  # matched, GT None: takes cluster 1 side (left)
            ("train", "a", 1, 2, False),  # matched, GT left: tie in cluster 2
            ("train", "a", 2, 2, False),  # matched, GT right: tie in cluster 2
            ("train", "a", 3, 2, False),  # unmatched, cluster 2 tie gives -1
            ("train", "b", 1, 0, False),  # clip without matches: -1
            ("train", "a", 1, -1, True),  # referee stays -1
        ],
        columns=["split", "clip_id", "frame_idx", "team_kmeans", "is_referee"],
    ).assign(x_m=lambda d: d.index * 1.0, y_m=30.0)
    matches = pd.DataFrame({"det_row": [0, 1, 2, 4, 5, 6, 7], "gt_side": [1, 1, 0, 0, -1, 0, 1]})
    return det, matches


def test_gt_teams_matched_rows_take_their_gt_side() -> None:
    det, matches = _team_scene()
    out = with_gt_teams(det, matches)
    assert list(out.loc[[0, 1, 2, 4, 6, 7], "team_kmeans"]) == [1, 1, 0, 0, 0, 1]


def test_gt_teams_unmatched_rows_take_their_clusters_majority_side() -> None:
    det, matches = _team_scene()
    out = with_gt_teams(det, matches)
    assert out.at[3, "team_kmeans"] == 1  # cluster 0: two right, one left
    assert out.at[5, "team_kmeans"] == 0  # GT side None falls back to cluster 1: left
    assert out.at[8, "team_kmeans"] == -1  # cluster 2 is a tie
    assert out.at[9, "team_kmeans"] == -1  # clip b has no matched rows


def test_gt_teams_keeps_positions_referees_and_input() -> None:
    det, matches = _team_scene()
    before = det.copy()
    out = with_gt_teams(det, matches)
    pd.testing.assert_frame_equal(det, before)
    assert out.at[10, "team_kmeans"] == -1
    pd.testing.assert_frame_equal(out.drop(columns="team_kmeans"), det.drop(columns="team_kmeans"))
    assert out["team_kmeans"].dtype == det["team_kmeans"].dtype


def test_gt_teams_without_matches_leaves_no_team() -> None:
    det, matches = _team_scene()
    out = with_gt_teams(det, matches.iloc[0:0])
    assert set(out["team_kmeans"]) == {-1}


def test_gt_positions_moves_matched_rows_only() -> None:
    det, _ = _team_scene()
    matches = pd.DataFrame({"det_row": [0, 4], "gt_x_m": [50.0, 60.0], "gt_y_m": [5.0, 6.0]})
    before = det.copy()
    out = with_gt_positions(det, matches)
    pd.testing.assert_frame_equal(det, before)
    assert list(out.loc[[0, 4], "x_m"]) == [50.0, 60.0]
    assert list(out.loc[[0, 4], "y_m"]) == [5.0, 6.0]
    rest = out.index.difference([0, 4])
    pd.testing.assert_frame_equal(out.loc[rest], det.loc[rest])
    pd.testing.assert_series_equal(out["team_kmeans"], det["team_kmeans"])


def test_gt_positions_without_matches_is_unchanged() -> None:
    det, _ = _team_scene()
    matches = pd.DataFrame({"det_row": [], "gt_x_m": [], "gt_y_m": []})
    pd.testing.assert_frame_equal(with_gt_positions(det, matches), det)


def _pixel_detections() -> pd.DataFrame:
    det = _detections().query("frame_idx < 3").reset_index(drop=True)
    return det.assign(
        x1_px=det.index * 100.0, x2_px=det.index * 100.0 + 40.0, y1_px=300.0, y2_px=500.0
    )


def _gt_h(H: np.ndarray) -> pd.DataFrame:
    # Frame 2 of clip b has no GT homography.
    keys = [("train", "a", 1), ("train", "a", 2), ("train", "b", 1)]
    return pd.DataFrame(
        [[*k, *H.ravel()] for k in keys], columns=["split", "clip_id", "frame_idx", *GT_H_COLUMNS]
    )


def test_gt_homography_reprojects_foot_points() -> None:
    H = np.array([[0.05, 0.0, 1.0], [0.0, 0.1, -10.0], [0.0, 0.0001, 1.0]])
    det = _pixel_detections()
    out = with_gt_homography(det, _gt_h(H))
    feet = np.column_stack([(out["x1_px"] + out["x2_px"]) / 2, out["y2_px"]])
    np.testing.assert_allclose(out[["x_m", "y_m"]].to_numpy(), project_points(H, feet))


def test_gt_homography_drops_frames_without_h_and_keeps_teams() -> None:
    det = _pixel_detections()
    out = with_gt_homography(det, _gt_h(np.eye(3)))
    keep = ~((det["clip_id"] == "b") & (det["frame_idx"] == 2))
    pd.testing.assert_frame_equal(
        out.drop(columns=["x_m", "y_m"]), det[keep].drop(columns=["x_m", "y_m"])
    )


def test_gt_homography_without_any_h_is_empty() -> None:
    det = _pixel_detections()
    assert with_gt_homography(det, _gt_h(np.eye(3)).iloc[0:0]).empty
