"""W3: the integrated control model (Spearman 2018) with velocities and the ball's flight."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from bfcv.pitch_control import (
    EmptyTeamError,
    PitchControlConfig,
    PitchGrid,
    ball_arrival,
    control_surface,
    space_control,
    surface,
    time_to_reach,
)

LOGISTIC = PitchControlConfig("t", 60, 40, max_speed=5.0, reaction_time=0.7, sigma=0.45)
INTEGRATED = dataclasses.replace(LOGISTIC, model="integrated")
GRID = PitchGrid.build(60, 40)


def _at(grid: PitchGrid, x: float, y: float) -> tuple[int, int]:
    """(row, column) of the grid point nearest ``(x, y)``."""
    d = np.hypot(grid.xx - x, grid.yy - y)
    return np.unravel_index(int(np.argmin(d)), d.shape)  # type: ignore[return-value]


def _random_teams(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.uniform([70, 10], [105, 58], (10, 2)), rng.uniform([75, 10], [105, 58], (10, 2))


def test_the_thesis_model_ignores_the_reaction_time_the_integrated_one_does_not() -> None:
    """Audit W3 and appendix 1: in the logistic model the reaction time cancels."""
    att, dfd = _random_teams(0)
    v = np.random.default_rng(1).uniform(-4, 4, (10, 2))
    late = dataclasses.replace(LOGISTIC, reaction_time=2.0)
    np.testing.assert_allclose(
        control_surface(att, dfd, GRID, LOGISTIC), control_surface(att, dfd, GRID, late),
        atol=1e-12,
    )  # fmt: skip
    a = space_control(att, dfd, GRID, INTEGRATED, v, v)
    b = space_control(att, dfd, GRID, dataclasses.replace(INTEGRATED, reaction_time=2.0), v, v)
    assert np.abs(a - b).max() > 0.05


def test_a_player_keeps_running_through_the_reaction_time() -> None:
    t = time_to_reach(np.array([[0.0, 0.0]]), np.array([[5.0, 0.0]]),
                      np.array([[10.0, 0.0], [-10.0, 0.0]]), LOGISTIC)  # fmt: skip
    # after 0.7 s at 5 m/s they stand at x = 3.5: 6.5 m on, or 13.5 m back
    np.testing.assert_allclose(t, [[0.7 + 6.5 / 5.0, 0.7 + 13.5 / 5.0]])
    at_rest = time_to_reach(np.array([[0.0, 0.0]]), None, np.array([[10.0, 0.0]]), LOGISTIC)
    np.testing.assert_allclose(at_rest, [[0.7 + 10.0 / 5.0]])


def test_a_defender_running_at_a_point_takes_it_from_one_standing_still() -> None:
    r, c = _at(GRID, 90.0, 34.0)
    x, y = GRID.xx[r, c], GRID.yy[r, c]
    att = np.array([[x, y - 4.0]])
    dfd = np.array([[x, y + 4.0]])  # both 4 m from the grid point
    still = space_control(att, dfd, GRID, INTEGRATED)
    running = space_control(att, dfd, GRID, INTEGRATED, def_v=np.array([[0.0, -5.0]]))
    assert still[r, c] == pytest.approx(0.5, abs=0.1)
    assert running[r, c] < still[r, c] - 0.2


def test_with_time_before_the_ball_lands_numbers_count_not_only_the_nearest() -> None:
    """One attacker 2 m from the point, three defenders 6 m from it. Racing from the kick
    (no flight) the attacker is there first; with the ball 2 s in the air everyone
    arrives in time and three defenders take it more often than one attacker."""
    target = (95.0, 34.0)
    att = np.array([[95.0, 36.0]])
    dfd = np.array([[95.0, 28.0], [89.0, 34.0], [95.0, 40.0]])
    r, c = _at(GRID, *target)
    race = space_control(att, dfd, GRID, INTEGRATED)
    flight = space_control(att, dfd, GRID, INTEGRATED, ball_xy=(target[0] - 30.0, target[1]))
    assert race[r, c] > 0.5
    assert flight[r, c] < 0.35  # about one in four
    assert control_surface(att, dfd, GRID, LOGISTIC)[r, c] > 0.8  # nearest player only


def test_the_flight_left_shortens_as_time_passes() -> None:
    points = np.array([[30.0, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(ball_arrival(points, (0.0, 0.0), INTEGRATED), [2.0, 0.0])
    np.testing.assert_allclose(ball_arrival(points, (0.0, 0.0), INTEGRATED, 1.5), [0.5, 0.0])
    np.testing.assert_allclose(ball_arrival(points, None, INTEGRATED), [0.0, 0.0])


def test_control_is_a_probability_and_swapping_the_teams_mirrors_it() -> None:
    att, dfd = _random_teams(2)
    v_att, v_def = np.random.default_rng(3).uniform(-6, 6, (2, 10, 2))
    pc = space_control(att, dfd, GRID, INTEGRATED, v_att, v_def, ball_xy=(105.0, 0.0))
    assert pc.min() >= 0.0 and pc.max() <= 1.0
    swapped = space_control(dfd, att, GRID, INTEGRATED, v_def, v_att, ball_xy=(105.0, 0.0))
    np.testing.assert_allclose(pc + swapped, 1.0, atol=1e-9)


def test_an_empty_team_is_an_error_not_an_even_contest() -> None:
    att, _ = _random_teams(4)
    empty = np.zeros((0, 2))
    for cfg in (LOGISTIC, INTEGRATED):
        with pytest.raises(EmptyTeamError):
            surface(att, empty, GRID, cfg)
        with pytest.raises(EmptyTeamError):
            surface(empty, att, GRID, cfg)
    with pytest.raises(EmptyTeamError):
        space_control(att, empty, GRID, INTEGRATED)
    # the thesis function keeps its behaviour, which its parity tests pin
    assert (control_surface(att, empty, GRID, LOGISTIC) == 0.5).all()


def test_surface_runs_the_configured_model() -> None:
    att, dfd = _random_teams(5)
    v = np.full((10, 2), 3.0)
    np.testing.assert_array_equal(
        surface(att, dfd, GRID, LOGISTIC, v, v, (105.0, 0.0)),
        control_surface(att, dfd, GRID, LOGISTIC),
    )  # the thesis model reads neither velocities nor the ball
    np.testing.assert_array_equal(
        surface(att, dfd, GRID, INTEGRATED, v, v, (105.0, 0.0)),
        space_control(att, dfd, GRID, INTEGRATED, v, v, (105.0, 0.0)),
    )


def test_the_config_reads_the_model_and_refuses_unknown_keys() -> None:
    base = {"track": "x", "grid_nx": 6, "grid_ny": 4, "max_speed": 5.0, "reaction_time": 0.7,
            "sigma": 0.45, "attack_team": "frame"}  # fmt: skip
    cfg = PitchControlConfig.from_dict(base)
    assert (cfg.model, cfg.lambda_per_s, cfg.ball_speed_mps) == ("logistic", 4.3, 15.0)
    cfg = PitchControlConfig.from_dict(base | {"model": "integrated", "ball_speed_mps": 20})
    assert (cfg.model, cfg.ball_speed_mps) == ("integrated", 20.0)
    with pytest.raises(ValueError, match="unknown keys"):
        PitchControlConfig.from_dict(base | {"velocity": True})
    with pytest.raises(ValueError, match="model"):
        PitchControlConfig.from_dict(base | {"model": "voronoi"})
    with pytest.raises(ValueError, match="ball_speed_mps"):
        PitchControlConfig.from_dict(base | {"ball_speed_mps": 0})


def test_the_eval_flags_frames_where_the_detections_leave_a_side_empty() -> None:
    import pandas as pd

    from bfcv.soccertrack_positions import SIDES, pitch_control_rows, team_score_rows

    gsr = pd.DataFrame({"half": "1st", "frame": [5, 5, 9, 9], "side": [*SIDES, *SIDES],
                        "x_m": [90.0, 95.0, 90.0, 95.0], "y_m": [30.0, 34.0] * 2})  # fmt: skip
    feet = pd.DataFrame({"half": "1st", "frame": [5, 5, 9], "team": [0, 1, 0],
                         "x_m": [90.5, 95.0, 90.0], "y_m": [30.0, 34.0, 30.0]})  # fmt: skip
    names = {("1st", 0): SIDES[0], ("1st", 1): SIDES[1]}
    rows = pitch_control_rows(feet, gsr, names, GRID, INTEGRATED, margin_m=2.0)
    assert rows["empty_team"].tolist() == [False, True]
    assert np.isfinite(rows["mae_grid"].iloc[0]) and np.isnan(rows["mae_grid"].iloc[1])
    scored = {r["metric"]: r["value"] for r in team_score_rows({"a": 1.0}, {"a": rows})}
    assert scored["pc_frames_empty_team"] == 1.0
    assert scored["pc_mae_grid_median"] == rows["mae_grid"].iloc[0]  # the empty frame left out
