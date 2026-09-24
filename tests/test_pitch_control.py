"""Cut point 4 against the verbatim thesis code, exact equality."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from thesis_ref import pipeline_core as thesis
from thesis_ref.run_pc_soccana_tvcalib import pitch_control_table

from bfcv.pipeline import load_config
from bfcv.pitch_control import (
    PitchControlConfig,
    PitchGrid,
    control_surface,
    pitch_control_rows,
    split_attack_defend,
    summarise_surface,
    time_to_intercept,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PC_CONFIG = load_config(REPO_ROOT / "configs" / "thesis_baseline.yaml").pitch_control
GRID = PitchGrid.build(PC_CONFIG.grid_nx, PC_CONFIG.grid_ny)

# Ball positions that land exactly between two grid points (``round`` ties).
X_TIE = 10.5 * 105.0 / 59
Y_TIE = 20.5 * 68.0 / 39


def _random_detections(rng: np.random.Generator, n_frames: int) -> pd.DataFrame:
    """Rows of one clip: players of up to 3 clusters plus referees (team -1)."""
    rows = []
    for frame in rng.permutation(np.arange(1, n_frames + 1)):
        kind = rng.integers(0, 6)
        if kind == 0:
            teams = np.full(rng.integers(1, 4), -1)  # referees only
        elif kind == 1:
            teams = np.concatenate([np.zeros(rng.integers(1, 8), int), [-1]])  # one team
        else:
            teams = rng.choice([0, 1, 2, -1], size=rng.integers(2, 24), p=[0.4, 0.4, 0.1, 0.1])
        for team in teams:
            rows.append(
                {
                    "split": "valid",
                    "clip_id": "SNGS-001",
                    "action_class": "Corner",
                    "frame_idx": int(frame),
                    "track_id": int(rng.integers(1, 40)),
                    "x_m": rng.uniform(0, 105),
                    "y_m": rng.uniform(0, 68),
                    "team_kmeans": int(team),
                    "is_referee": bool(team == -1),
                }
            )
    return pd.DataFrame(rows)


def _ball(x: float, y: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "split": "valid",
                "clip_id": "SNGS-001",
                "action_class": "Corner",
                "x_pitch": x,
                "y_pitch": y,
            }
        ]
    )


BALLS = [(0.0, 0.0), (52.5, 34.0), (105.0, 68.0), (X_TIE, Y_TIE), (105 - X_TIE, 30.0), (98.3, 3.1)]


@pytest.mark.parametrize("seed", range(12))
def test_rows_match_thesis(seed: int) -> None:
    rng = np.random.default_rng(seed)
    det = _random_detections(rng, int(rng.integers(5, 40)))
    bx, by = BALLS[seed % len(BALLS)]

    expected = pitch_control_table(det, _ball(bx, by))
    actual = pitch_control_rows(det, (bx, by), PC_CONFIG)
    assert len(expected) > 0
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_no_ball_gives_no_rows() -> None:
    det = _random_detections(np.random.default_rng(0), 5)
    empty_ball = _ball(0.0, 0.0).iloc[:0]
    assert pitch_control_table(det, empty_ball).empty
    assert pitch_control_rows(det, None, PC_CONFIG).empty
    assert pitch_control_rows(det, (float("nan"), 3.0), PC_CONFIG).empty
    assert pitch_control_table(det, _ball(float("nan"), 3.0)).empty


def test_frames_without_two_teams_give_no_rows() -> None:
    det = _random_detections(np.random.default_rng(1), 3)
    det["team_kmeans"] = np.where(det["team_kmeans"] == -1, -1, 1)
    assert pitch_control_table(det, _ball(50.0, 30.0)).empty
    assert pitch_control_rows(det, (50.0, 30.0), PC_CONFIG).empty


@pytest.mark.parametrize("seed", range(5))
def test_model_functions_match_thesis(seed: int) -> None:
    rng = np.random.default_rng(seed)
    att = rng.uniform((0, 0), (105, 68), size=(int(rng.integers(1, 12)), 2))
    dfd = rng.uniform((0, 0), (105, 68), size=(int(rng.integers(1, 12)), 2))
    ball = BALLS[seed]

    np.testing.assert_array_equal(
        time_to_intercept(att, GRID.points, PC_CONFIG),
        thesis.time_to_intercept(att, thesis._PC_GRID),
    )
    pc = control_surface(att, dfd, GRID, PC_CONFIG)
    np.testing.assert_array_equal(pc, thesis.pitch_control_surface(att, dfd, ball))
    assert summarise_surface(pc, ball, GRID) == thesis.summarise_surface(pc, ball)

    empty = np.zeros((0, 2))
    np.testing.assert_array_equal(
        control_surface(empty, dfd, GRID, PC_CONFIG), thesis.pitch_control_surface(empty, dfd, ball)
    )


@pytest.mark.parametrize(("nx", "ny"), [(1, 1), (30, 20), (105, 68)])
def test_summarise_on_other_grids_matches_thesis(nx: int, ny: int) -> None:
    pc = np.random.default_rng(nx).random((ny, nx))
    for ball in BALLS:
        ours = summarise_surface(pc, ball, PitchGrid.build(nx, ny))
        theirs = thesis.summarise_surface(pc, ball)
        np.testing.assert_equal(ours, theirs)


@pytest.mark.parametrize(
    ("teams", "ball"),
    [
        ([0, 1, -1], (5.0, 34.0)),
        ([1, 0, 2, 2, 1, 0], (60.0, 10.0)),  # three clusters: defence is the first other one
        ([2, 1, 2, 1], (100.0, 60.0)),
        ([0, 0, -1], (5.0, 34.0)),  # one team
        ([-1, -1], (5.0, 34.0)),  # referees only
    ],
)
def test_split_attack_defend_matches_thesis(teams: list[int], ball: tuple[float, float]) -> None:
    rng = np.random.default_rng(len(teams))
    xy = rng.uniform((0, 0), (105, 68), size=(len(teams), 2))
    team = np.array(teams, dtype=np.int64)
    att, dfd, att_team = split_attack_defend(xy, team, ball)
    t_att, t_dfd, t_att_team = thesis.split_attack_defend(xy, team, ball)
    np.testing.assert_array_equal(att, t_att)
    np.testing.assert_array_equal(dfd, t_dfd)
    assert att_team == t_att_team


def test_pitch_control_config_from_dict() -> None:
    cfg = PitchControlConfig.from_dict(
        {
            "track": "x",
            "grid_nx": "6",
            "grid_ny": 4,
            "max_speed": 7,
            "reaction_time": 0.5,
            "sigma": 1,
        }
    )
    assert cfg == PitchControlConfig("x", 6, 4, 7.0, 0.5, 1.0)
    assert (PC_CONFIG.grid_nx, PC_CONFIG.grid_ny) == (thesis.GRID_NX, thesis.GRID_NY)
    assert (PC_CONFIG.max_speed, PC_CONFIG.reaction_time, PC_CONFIG.sigma) == (
        thesis.MAX_SPEED,
        thesis.REACTION_TIME,
        thesis.SIGMA,
    )
    assert PC_CONFIG.track == "soccana_tvcalib"
