"""Ball coverage: autonomous and fallback ball positions over the cohort."""

import math

import pandas as pd
import pytest

from bfcv.ball import BallConfig
from bfcv.eval.coverage import (
    ball_accuracy,
    ball_coverage,
    ball_track_accuracy,
    gt_resting_ball,
)


def _cohort(n: int) -> pd.DataFrame:
    return pd.DataFrame({"split": ["train"] * n, "clip_id": [f"c{i}" for i in range(n)]})


def test_thesis_schema_counts_every_ball_row_as_autonomous() -> None:
    balls = pd.DataFrame({"split": ["train"] * 2, "clip_id": ["c0", "c3"]})
    cov = ball_coverage(_cohort(4), balls)
    assert cov == {
        "n_cohort": 4,
        "n_autonomous": 2,
        "autonomous_coverage": 0.5,
        "n_fallback": 0,
        "fallback_rate": 0.0,
    }


def test_fallback_rows_are_counted_separately() -> None:
    balls = pd.DataFrame(
        {"split": ["train"] * 3, "clip_id": ["c0", "c1", "c2"], "autonomous": [True, False, True]}
    )
    cov = ball_coverage(_cohort(4), balls)
    assert cov["n_autonomous"] == 2
    assert cov["n_fallback"] == 1
    assert cov["fallback_rate"] == pytest.approx(0.25)


def test_ball_rows_outside_the_cohort_are_ignored() -> None:
    balls = pd.DataFrame({"split": ["train", "test"], "clip_id": ["c0", "c0"]})
    cov = ball_coverage(_cohort(2), balls)
    assert cov["n_autonomous"] == 1


def test_cohort_is_counted_by_unique_clip() -> None:
    cohort = pd.concat([_cohort(2), _cohort(2)])  # e.g. one row per action
    cov = ball_coverage(cohort, pd.DataFrame({"split": ["train"], "clip_id": ["c1"]}))
    assert cov["n_cohort"] == 2
    assert cov["autonomous_coverage"] == pytest.approx(0.5)


def test_empty_ball_table_gives_zero_coverage() -> None:
    cov = ball_coverage(_cohort(3), pd.DataFrame())
    assert (cov["n_autonomous"], cov["n_fallback"]) == (0, 0)
    assert cov["autonomous_coverage"] == 0.0


REST = BallConfig(max_interp_gap=5, rest_frame=1, rest_window_end=5)


def _gt(clip_id: str, frames: list[int], xs: list[float], ys: list[float]) -> pd.DataFrame:
    n = len(frames)
    return pd.DataFrame(
        {"split": ["train"] * n, "clip_id": [clip_id] * n, "frame_idx": frames}
        | {"ball_x_m": xs, "ball_y_m": ys}
    )


def _balls(
    clip_ids: list[str], xs: list[float], ys: list[float], **cols: list[bool]
) -> pd.DataFrame:
    n = len(clip_ids)
    return pd.DataFrame(
        {"split": ["train"] * n, "clip_id": clip_ids, "x_pitch": xs, "y_pitch": ys} | cols
    )


def test_gt_resting_ball_is_median_over_rest_window() -> None:
    # Frames 6 and 7 lie outside the window; the median of 1..5 is (11, 31).
    gt = _gt("c0", [1, 3, 5, 6, 7], [10.0, 11.0, 30.0, 90.0, 90.0], [30.0, 31.0, 40.0, 0.0, 0.0])
    rest = gt_resting_ball(gt, REST)
    assert rest.loc[("train", "c0")].tolist() == [11.0, 31.0]


def test_gt_resting_ball_falls_back_to_all_frames() -> None:
    gt = _gt("c0", [13, 14, 15], [20.0, 21.0, 40.0], [10.0, 12.0, 12.0])
    rest = gt_resting_ball(gt, REST)
    assert rest.loc[("train", "c0")].tolist() == [21.0, 12.0]


def test_gt_resting_ball_skips_frames_without_ball() -> None:
    gt = _gt("c0", [1, 2], [float("nan"), 50.0], [float("nan"), 20.0])
    assert gt_resting_ball(gt, REST).loc[("train", "c0")].tolist() == [50.0, 20.0]


def test_ball_accuracy_pairs_autonomous_clips_with_gt() -> None:
    gt = pd.concat(
        [
            _gt("c0", [1], [10.0], [30.0]),
            _gt("c1", [1], [50.0], [30.0]),
            _gt("c2", [1], [0.0], [0.0]),
        ]
    )
    # c0 is 3-4-5 m off (not above 5 m), c1 is 20 m off, c2 is a fallback, c3 has no GT.
    balls = _balls(
        ["c0", "c1", "c2", "c3"],
        [13.0, 70.0, 0.0, 1.0],
        [34.0, 30.0, 0.0, 1.0],
        autonomous=[True, True, False, True],
    )
    acc = ball_accuracy(_cohort(4), balls, gt, REST, off_m=5.0)
    assert acc == {"n_paired": 2, "median_error_m": pytest.approx(12.5), "n_off_5m": 1}


def test_ball_accuracy_ignores_ball_rows_outside_the_cohort() -> None:
    gt = _gt("c5", [1], [10.0], [30.0])
    acc = ball_accuracy(_cohort(2), _balls(["c5"], [90.0], [30.0]), gt, REST, off_m=5.0)
    assert acc["n_paired"] == 0 and acc["n_off_5m"] == 0
    assert math.isnan(acc["median_error_m"])


def test_ball_accuracy_with_empty_ball_table() -> None:
    acc = ball_accuracy(_cohort(2), pd.DataFrame(), _gt("c0", [1], [1.0], [1.0]), REST, off_m=5.0)
    assert acc["n_paired"] == 0


def test_ball_track_accuracy_pairs_frames_with_a_gt_ball() -> None:
    nan = float("nan")
    track = pd.DataFrame(
        {
            "split": ["train"] * 6,
            "clip_id": ["c0", "c0", "c0", "c1", "c1", "x"],
            "frame_idx": [1, 2, 3, 1, 2, 1],
            "x_m": [11.0, 10.0, 10.0, nan, 70.0, 10.0],
            "y_m": [10.0, 10.0, 10.0, nan, 10.0, 10.0],
            "ball_lost": [False, False, False, True, False, False],
        }
    )
    gt = pd.DataFrame(
        {
            "split": ["train"] * 5,
            "clip_id": ["c0", "c0", "c0", "c1", "c1"],
            "frame_idx": [1, 2, 3, 1, 2],
            "ball_x_m": [10.0, 12.0, nan, 50.0, 50.0],  # c0 frame 3: no GT ball
            "ball_y_m": [10.0, 10.0, nan, 10.0, 10.0],
        }
    )
    acc = ball_track_accuracy(_cohort(2), track, gt, off_m=5.0)
    # Paired: c0 frames 1, 2 (errors 1, 2) and c1 frames 1 (lost), 2 (error 20); x not in cohort.
    assert acc == {
        "track_n_gt_frames": 4,
        "track_frame_coverage": 0.75,
        "track_median_error_m": 2.0,
        "track_n_off_5m": 1,
    }


def test_ball_track_accuracy_without_pairs() -> None:
    track = pd.DataFrame(
        columns=["split", "clip_id", "frame_idx", "x_m", "y_m", "ball_lost"]
    ).astype({"frame_idx": "int64", "ball_lost": bool})
    gt = pd.DataFrame(
        {
            "split": ["train"],
            "clip_id": ["c0"],
            "frame_idx": [1],
            "ball_x_m": [1.0],
            "ball_y_m": [1.0],
        }
    )
    acc = ball_track_accuracy(_cohort(1), track, gt, off_m=5.0)
    assert acc["track_n_gt_frames"] == 0 and acc["track_frame_coverage"] == 0.0
    assert math.isnan(acc["track_median_error_m"])


def test_fallback_accuracy_pairs_only_fallback_rows() -> None:
    balls = pd.DataFrame(
        {
            "split": ["train"] * 3,
            "clip_id": ["c0", "c1", "c2"],
            "x_pitch": [10.0, 20.0, 40.0],
            "y_pitch": [10.0, 10.0, 10.0],
            "autonomous": [True, False, False],
        }
    )
    gt = pd.DataFrame(
        {"split": ["train"] * 3, "clip_id": ["c0", "c1", "c2"], "frame_idx": [1, 1, 1]}
        | {"ball_x_m": [10.0, 21.0, 30.0], "ball_y_m": [10.0] * 3}
    )
    cfg = BallConfig(max_interp_gap=5, rest_frame=1, rest_window_end=5)
    auto = ball_accuracy(_cohort(3), balls, gt, cfg, off_m=5.0)
    assert auto == {"n_paired": 1, "median_error_m": 0.0, "n_off_5m": 0}
    fallback = ball_accuracy(_cohort(3), balls, gt, cfg, off_m=5.0, autonomous=False)
    assert fallback == {
        "fallback_n_paired": 2,
        "fallback_median_error_m": 5.5,
        "fallback_n_off_5m": 1,
    }


def test_fallback_accuracy_without_the_column_pairs_nothing() -> None:
    balls = pd.DataFrame(
        {"split": ["train"], "clip_id": ["c0"], "x_pitch": [1.0], "y_pitch": [1.0]}
    )
    gt = pd.DataFrame(
        {
            "split": ["train"],
            "clip_id": ["c0"],
            "frame_idx": [1],
            "ball_x_m": [1.0],
            "ball_y_m": [1.0],
        }
    )
    cfg = BallConfig(max_interp_gap=5, rest_frame=1, rest_window_end=5)
    acc = ball_accuracy(_cohort(1), balls, gt, cfg, off_m=5.0, autonomous=False)
    assert acc["fallback_n_paired"] == 0 and math.isnan(acc["fallback_median_error_m"])
