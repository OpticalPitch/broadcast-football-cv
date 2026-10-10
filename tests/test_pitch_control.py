"""Cut point 4 against the verbatim thesis code, exact equality."""

import dataclasses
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
    attacking_team_of_clip,
    clip_attacking_team,
    clip_attacking_team_by_depth,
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
            "attack_team": "frame",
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


def test_thesis_config_picks_the_attack_per_frame() -> None:
    assert (PC_CONFIG.attack_team, PC_CONFIG.attack_gate_m) == ("frame", None)


@pytest.mark.parametrize(
    ("mode", "gate"), [("clip", None), ("frame", 5.0), ("vote", None), ("vote", 5.0)]
)
def test_attack_mode_and_gate_must_agree(mode: str, gate: float | None) -> None:
    with pytest.raises(ValueError, match="attack"):
        PitchControlConfig("x", 6, 4, 7.0, 0.5, 1.0, attack_team=mode, attack_gate_m=gate)


def test_clip_config_from_dict_reads_the_gate() -> None:
    d = {"track": "x", "grid_nx": 6, "grid_ny": 4, "max_speed": 7, "reaction_time": 0.5}
    cfg = PitchControlConfig.from_dict(d | {"sigma": 1, "attack_team": "clip", "attack_gate_m": 5})
    assert (cfg.attack_team, cfg.attack_gate_m) == ("clip", 5.0)
    with pytest.raises(KeyError):
        PitchControlConfig.from_dict(d | {"sigma": 1})


def _frames(spec: list[list[tuple[float, float, int]]]) -> pd.DataFrame:
    """One clip, frame i + 1 holds the ``(x_m, y_m, team)`` rows of ``spec[i]``."""
    rows = [
        {
            "split": "valid",
            "clip_id": "SNGS-001",
            "action_class": "Corner",
            "frame_idx": i + 1,
            "x_m": x,
            "y_m": y,
            "team_kmeans": team,
        }
        for i, players in enumerate(spec)
        for x, y, team in players
    ]
    return pd.DataFrame(rows)


BALL = (104.0, 1.0)
TAKER = (105.5, 0.0, 1)  # 1.8 m from the ball, team 1
FAR_DEF = (95.0, 30.0, 0)  # 30 m from the ball
FAR_ATT = (90.0, 40.0, 1)


def _every(frames: pd.DataFrame) -> dict[int, tuple[float, float]]:
    return {int(f): BALL for f in frames["frame_idx"].unique()}


def test_vote_ignores_frames_without_a_player_at_the_ball() -> None:
    # Taker in 2 frames; 3 frames without him, where the nearest player is a defender.
    det = _frames([[TAKER, FAR_DEF, FAR_ATT]] * 2 + [[FAR_DEF, FAR_ATT]] * 3)
    assert clip_attacking_team(det, _every(det), 5.0) == 1
    assert clip_attacking_team(det, _every(det), 40.0) == 0  # without the gate they outvote


def test_vote_tie_or_no_votes_gives_none() -> None:
    other_taker = (105.5, 2.0, 0)
    det = _frames([[TAKER, FAR_DEF], [other_taker, FAR_ATT]])
    assert clip_attacking_team(det, _every(det), 5.0) is None
    assert clip_attacking_team(det, _every(det), 1.0) is None


def test_referees_and_frames_without_ball_do_not_vote() -> None:
    referee = (104.0, 1.5, -1)
    det = _frames([[referee, (106.0, 1.0, 0), FAR_ATT], [TAKER, FAR_DEF], [TAKER]])
    assert clip_attacking_team(det, _every(det), 5.0) == 1
    assert clip_attacking_team(det, {1: BALL}, 5.0) == 0


def test_given_attacking_team_attacks_even_when_not_nearest() -> None:
    xy = np.array([[104.0, 1.0], [80.0, 30.0], [90.0, 30.0], [50.0, 10.0]])
    team = np.array([0, 1, 2, -1])
    att, dfd, att_team = split_attack_defend(xy, team, BALL, att_team=2)
    np.testing.assert_array_equal(att, xy[[2]])
    np.testing.assert_array_equal(dfd, xy[[0]])  # first other team in sorted order
    assert att_team == 2
    att, dfd, _ = split_attack_defend(xy, team, BALL, att_team=5)
    assert att.shape == (0, 2) and len(dfd) == 1


def test_clip_mode_keeps_the_attack_when_the_taker_is_missing() -> None:
    clip_cfg = dataclasses.replace(PC_CONFIG, attack_team="clip", attack_gate_m=5.0)
    det = _frames([[TAKER, FAR_DEF, FAR_ATT]] * 3 + [[FAR_DEF, FAR_ATT]] * 2)
    per_frame = pitch_control_rows(det, BALL, PC_CONFIG)
    per_clip = pitch_control_rows(det, BALL, clip_cfg)
    assert list(per_frame["n_attackers"]) == [2, 2, 2, 1, 1]  # flips to team 0 in 4 and 5
    assert list(per_clip["n_attackers"]) == [2, 2, 2, 1, 1]
    flipped = per_frame["frame_idx"] > 3
    # Swapping attack and defence mirrors the logistic: control becomes 1 - control.
    np.testing.assert_allclose(
        per_clip.loc[flipped, "pc_mean"], 1.0 - per_frame.loc[flipped, "pc_mean"], atol=1e-12
    )
    pd.testing.assert_frame_equal(per_clip[~flipped], per_frame[~flipped])


def test_clip_mode_without_a_vote_falls_back_to_frames() -> None:
    clip_cfg = dataclasses.replace(PC_CONFIG, attack_team="clip", attack_gate_m=5.0)
    det = _random_detections(np.random.default_rng(3), 20)
    det = det.assign(x_m=det["x_m"].clip(0, 50))  # nobody within 5 m of the ball
    expected = pitch_control_rows(det, (100.0, 34.0), PC_CONFIG)
    pd.testing.assert_frame_equal(pitch_control_rows(det, (100.0, 34.0), clip_cfg), expected)


def test_caller_attacking_team_overrides_the_mode() -> None:
    det = _frames([[TAKER, FAR_DEF, FAR_ATT]] * 2)
    rows = pitch_control_rows(det, BALL, PC_CONFIG, att_team=0)
    assert list(rows["n_attackers"]) == [1, 1] and list(rows["n_defenders"]) == [2, 2]


def _two_teams(frame: int, far_team: int) -> list[dict]:
    """Team ``far_team`` stands 40 m from the right goal, the other one 10 m."""
    near_team = 1 - far_team
    rows = [
        {"frame_idx": frame, "x_m": 65.0, "y_m": 30.0 + i, "team_kmeans": far_team}
        for i in range(3)
    ]
    rows += [
        {"frame_idx": frame, "x_m": 95.0, "y_m": 30.0 + i, "team_kmeans": near_team}
        for i in range(3)
    ]
    return rows + [{"frame_idx": frame, "x_m": 0.0, "y_m": 0.0, "team_kmeans": -1}]


def test_depth_vote_takes_the_team_farther_from_the_goal_on_the_ball_side() -> None:
    det = pd.DataFrame(_two_teams(1, 0) + _two_teams(2, 0) + _two_teams(3, 1))
    right, left = (100.0, 2.0), (5.0, 2.0)
    assert clip_attacking_team_by_depth(det, dict.fromkeys((1, 2, 3), right)) == 0
    # From the left goal the same players are the other way round.
    assert clip_attacking_team_by_depth(det, dict.fromkeys((1, 2, 3), left)) == 1
    assert clip_attacking_team_by_depth(det, {3: right}) == 1  # only frames with a ball vote
    assert clip_attacking_team_by_depth(det, {}) is None
    tie = pd.DataFrame(_two_teams(1, 0) + _two_teams(2, 1))
    assert clip_attacking_team_by_depth(tie, dict.fromkeys((1, 2), right)) is None
    one_team = det[det["team_kmeans"] != 1]
    assert clip_attacking_team_by_depth(one_team, dict.fromkeys((1, 2, 3), right)) is None


def test_the_depth_fallback_only_decides_without_a_vote() -> None:
    base = {"track": "x", "grid_nx": 6, "grid_ny": 4, "max_speed": 7.0, "reaction_time": 0.5}
    clip = PitchControlConfig(**base, sigma=1.0, attack_team="clip", attack_gate_m=5.0)
    depth = dataclasses.replace(clip, attack_fallback="farther_from_goal")
    frame = PitchControlConfig(**base, sigma=1.0)
    det = pd.DataFrame(_two_teams(1, 0) + _two_teams(2, 0))
    far_ball = dict.fromkeys((1, 2), (104.0, 1.0))  # nobody within 5 m: no vote
    assert attacking_team_of_clip(det, far_ball, frame) is None
    assert attacking_team_of_clip(det, far_ball, clip) is None
    assert attacking_team_of_clip(det, far_ball, depth) == 0
    at_ball = dict.fromkeys((1, 2), (95.0, 30.0))  # a player of team 1 stands on it
    assert attacking_team_of_clip(det, at_ball, clip) == 1
    assert attacking_team_of_clip(det, at_ball, depth) == 1


def test_attack_fallback_needs_the_clip_vote() -> None:
    base = {"track": "x", "grid_nx": 6, "grid_ny": 4, "max_speed": 7.0, "reaction_time": 0.5}
    with pytest.raises(ValueError, match="attack_fallback needs attack_team"):
        PitchControlConfig(**base, sigma=1.0, attack_fallback="farther_from_goal")
    with pytest.raises(ValueError, match="attack_fallback must be one of"):
        PitchControlConfig(
            **base, sigma=1.0, attack_team="clip", attack_gate_m=5.0, attack_fallback="x"
        )
    d = base | {"sigma": 1, "attack_team": "clip", "attack_gate_m": 5}
    assert PitchControlConfig.from_dict(d).attack_fallback == "frame"
    with_fallback = PitchControlConfig.from_dict(d | {"attack_fallback": "farther_from_goal"})
    assert with_fallback.attack_fallback == "farther_from_goal"
