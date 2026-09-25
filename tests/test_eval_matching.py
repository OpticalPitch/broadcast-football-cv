"""Per-frame Hungarian matching of pipeline players to GT players in pitch metres."""

import math

import numpy as np
import pandas as pd
import pytest

from bfcv.eval.matching import MATCH_COLUMNS, match_frame, match_players, match_stats


def test_hungarian_minimises_total_distance_not_greedy() -> None:
    # Greedy takes the closest pair first, pipeline 1 to GT 0 (1 m), then pipeline 0
    # to GT 1 (5 m): 6 m in total. The optimal assignment is 2 m + 2 m.
    pipe = np.array([[0.0, 0.0], [3.0, 0.0]])
    gt = np.array([[2.0, 0.0], [5.0, 0.0]])
    p, g, d = match_frame(pipe, gt, math.inf)
    assert list(zip(p, g, strict=True)) == [(0, 0), (1, 1)]
    assert list(d) == [2.0, 2.0]


def test_gate_drops_far_pairs_and_prefers_valid_ones() -> None:
    pipe = np.array([[0.0, 0.0], [50.0, 0.0]])
    gt = np.array([[1.0, 0.0], [60.0, 0.0]])
    p, g, d = match_frame(pipe, gt, 5.0)
    assert list(p) == [0] and list(g) == [0] and list(d) == [1.0]

    # Plain minimum cost would take A-Y (0 m) + B-X (7 m, out of gate) = 7 m over
    # A-X (4 m) + B-Y (4 m) = 8 m and keep one match; the gate cost keeps both.
    pipe = np.array([[0.0, 0.0], [-2.125, 3.389]])
    gt = np.array([[4.0, 0.0], [0.0, 0.0]])
    p, g, _ = match_frame(pipe, gt, 5.0)
    assert list(zip(p, g, strict=True)) == [(0, 0), (1, 1)]


@pytest.mark.parametrize(("n_pipe", "n_gt"), [(0, 2), (2, 0), (0, 0)])
def test_empty_side_gives_no_pairs(n_pipe: int, n_gt: int) -> None:
    p, g, d = match_frame(np.zeros((n_pipe, 2)), np.zeros((n_gt, 2)), 5.0)
    assert len(p) == len(g) == len(d) == 0


def _det(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(
        rows, columns=["split", "clip_id", "frame_idx", "x_m", "y_m", "team_kmeans", "is_referee"]
    )


def _gt(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["split", "clip_id", "frame_idx", "x_m", "y_m", "team"])


def _scene() -> tuple[pd.DataFrame, pd.DataFrame]:
    det = _det(
        [
            ("train", "a", 1, 10.0, 10.0, 0, False),
            ("train", "a", 1, 30.0, 10.0, 1, False),
            ("train", "a", 1, 10.5, 10.0, -1, True),  # referee next to a GT player
            ("train", "a", 2, 10.0, 10.0, 0, False),
            ("train", "a", 2, 80.0, 10.0, 2, False),  # beyond the gate of every GT row
            ("train", "b", 1, 50.0, 50.0, 1, False),  # clip without GT
        ]
    )
    gt = _gt(
        [
            ("train", "a", 1, 10.2, 10.0, "left"),
            ("train", "a", 1, 31.0, 10.0, "right"),
            ("train", "a", 2, 11.0, 10.0, "left"),
            ("train", "a", 2, 30.0, 10.0, None),  # missed by the pipeline
            ("train", "a", 3, 10.0, 10.0, "left"),  # frame the pipeline does not have
        ]
    )
    return det, gt


def test_match_players_pairs_within_each_frame_players_only() -> None:
    det, gt = _scene()
    m = match_players(det, gt, 5.0)
    assert list(m.columns) == MATCH_COLUMNS
    assert list(m["det_row"]) == [0, 1, 3]
    assert list(m["gt_row"]) == [0, 1, 2]
    assert list(m["gt_side"]) == [0, 1, 0]
    assert list(m["gt_x_m"]) == [10.2, 31.0, 11.0]
    assert m["dist_m"].to_numpy() == pytest.approx([0.2, 1.0, 1.0])


def test_gt_side_none_maps_to_minus_one() -> None:
    det, gt = _scene()
    m = match_players(det, gt, 100.0)
    # With a wide gate the far pipeline player in frame 2 takes the unlabelled GT row.
    assert m.set_index("det_row").at[4, "gt_side"] == -1


def test_match_players_on_no_overlap_is_empty() -> None:
    det, gt = _scene()
    m = match_players(det, gt.assign(split="test"), 5.0)
    assert m.empty and list(m.columns) == MATCH_COLUMNS


def test_match_stats() -> None:
    det, gt = _scene()
    stats = match_stats(match_players(det, gt, 5.0), det, gt)
    # 5 pipeline player rows, 3 matched; GT rows in pipeline frames: 4, 3 matched.
    assert stats["match_rate_pipe"] == pytest.approx(3 / 5)
    assert stats["match_rate_gt"] == pytest.approx(3 / 4)
    assert stats["median_match_m"] == pytest.approx(1.0)


def test_match_stats_without_matches_has_nan_median() -> None:
    det, gt = _scene()
    stats = match_stats(match_players(det, gt, 0.01), det, gt)
    assert stats["match_rate_pipe"] == 0.0
    assert math.isnan(stats["median_match_m"])
