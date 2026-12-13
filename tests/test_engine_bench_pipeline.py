"""The pipeline benchmark (step 1.8, Part A): config, U_pt, ball U and the selection
rules, on constructed inputs (no GSR data)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from bfcv.engine import bench_pipeline as bp
from bfcv.engine.run import EngineError

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "bench_pipeline.yaml"


def raw() -> dict[str, Any]:
    return yaml.safe_load(CONFIG.read_text())[bp.KIND]


def test_the_config_parses_with_the_grids_of_section_5_8() -> None:
    cfg = bp.BenchConfig.from_dict("bench_pipeline", raw())
    assert cfg.incumbent == "K0" and len(cfg.trackers["K0"]) == 1
    assert len(cfg.trackers["K0b"]) == 6
    assert [p["minimum_consecutive_frames"] for p in cfg.trackers["K0d"]] == [2, 3]
    assert cfg.detectors == ("S2", "S0") and cfg.motion_check == (False, True)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"surprise": 1}, "unknown keys"),
        ({"selection": {"tracker_u_gain": 0.01}}, "selection"),
        ({"motion_check": [True, False]}, "motion_check"),
        ({"arms_motion_check": "no"}, "arms_motion_check"),
        ({"detector_s_per_frame": {"S2": 0.277}}, "detector_s_per_frame"),
        ({"upstream": {"teams": "bench_teams"}}, "upstream"),
    ],
)
def test_a_bad_config_is_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(EngineError, match=message):
        bp.BenchConfig.from_dict("x", {**raw(), **change})


def test_the_incumbent_tracker_must_be_one_point() -> None:
    d = raw()
    d["trackers"] = {"K0": {"base": d["trackers"]["K0"]["base"],
                            "grid": {"buffer_s": [1.0, 2.0]}}}  # fmt: skip
    with pytest.raises(EngineError, match="incumbent"):
        bp.BenchConfig.from_dict("x", d)


def box(x: float) -> dict[str, float]:
    return {"x1_px": x, "y1_px": 0.0, "x2_px": x + 10.0, "y2_px": 30.0}


def test_u_pt_counts_position_and_team_together() -> None:
    # Five GSR players on one frame: team 0, 0, 1, 1, 0.
    gt = pd.DataFrame(
        [{"gframe": 1, **box(100 * i), "gx": 10.0 * i, "gy": 0.0, "gt_code": c}
         for i, c in enumerate([0, 0, 1, 1, 0])]
    )  # fmt: skip
    own = pd.DataFrame(
        [
            {"gframe": 1, **box(0), "pitch_x_m": 0.5, "pitch_y_m": 0.0, "team": "B"},  # good
            {"gframe": 1, **box(100), "pitch_x_m": 10.0, "pitch_y_m": 0.0, "team": "B"},  # good
            {"gframe": 1, **box(200), "pitch_x_m": 20.0, "pitch_y_m": 0.0, "team": "B"},  # team
            {"gframe": 1, **box(300), "pitch_x_m": 35.0, "pitch_y_m": 0.0, "team": "A"},  # far
            {"gframe": 1, **box(400), "pitch_x_m": 40.0, "pitch_y_m": 0.0, "team": "unknown"},
        ]
    )
    c = bp.score_pt(gt, own, 0.5, 2.0)
    # B is code 1, so the majority orientation maps B to GSR's 0.
    assert c["n"] == 5 and c["matched"] == 5
    assert c["good"] == 2 and c["wrong"] == 2 and c["far"] == 1 and c["team_wrong"] == 1
    assert c["near_unknown"] == 1


def test_u_pt_counts_an_unmatched_player_as_zero_and_a_referee_as_wrong() -> None:
    gt = pd.DataFrame([{"gframe": 1, **box(0), "gx": 0.0, "gy": 0.0, "gt_code": 0},
                       {"gframe": 1, **box(500), "gx": 50.0, "gy": 0.0, "gt_code": 1}])  # fmt: skip
    own = pd.DataFrame(
        [{"gframe": 1, **box(0), "pitch_x_m": 0.0, "pitch_y_m": 0.0, "team": "referee"}]
    )
    c = bp.score_pt(gt, own, 0.5, 2.0)
    assert c["n"] == 2 and c["matched"] == 1 and c["good"] == 0 and c["wrong"] == 1


def test_ball_hit_and_off_on_labelled_frames() -> None:
    rows = pd.DataFrame(
        {
            "gframe": [1, 2, 3, 4],
            "x_px": [10.0, 100.0, None, 50.0],
            "y_px": [10.0, 100.0, None, 50.0],
            "ball_state": ["observed", "observed", "missing", "observed"],
        }
    )
    balls = pd.DataFrame(
        {"gframe": [1, 2, 3, 3], "cx": [12.0, 10.0, 0.0, 5.0], "cy": [10.0, 10.0, 0.0, 5.0],
         "d": [5.0, 5.0, 5.0, 5.0]}
    )  # fmt: skip
    c = bp.score_ball(rows, balls)
    # Frame 4 has no labelled ball and is not counted.
    assert c == {"n_gt": 3, "hit": 1, "off": 1, "none": 1}


def scores(u: dict[str, float], transfers: float = 1.0) -> dict[str, dict[str, float]]:
    return {g: {"U_pt": v, "transfers_cross_team_per_min": transfers} for g, v in u.items()}


SEL = {"tracker_u_gain": 0.01, "transfer_factor": 1.05, "detector_gain": 0.02,
       "cal_u_cost": 0.005, "cal_coverage_cost": 0.01}  # fmt: skip
GAMES = ["2", "3", "5"]


def test_a_tracker_needs_its_gain_in_every_game_and_bounded_transfers() -> None:
    base = scores({"2": 0.5, "3": 0.5, "5": 0.5, bp.POOLED: 0.5})
    good = scores({"2": 0.52, "3": 0.52, "5": 0.52, bp.POOLED: 0.52}, 1.04)
    one_game = scores({"2": 0.56, "3": 0.5, "5": 0.52, bp.POOLED: 0.527})
    transfers = scores({"2": 0.52, "3": 0.52, "5": 0.52, bp.POOLED: 0.52}, 1.2)
    assert bp.tracker_adopted(base, good, GAMES, SEL)["adopted"]
    assert not bp.tracker_adopted(base, one_game, GAMES, SEL)["adopted"]
    assert not bp.tracker_adopted(base, transfers, GAMES, SEL)["adopted"]


def test_the_tracker_choice_prefers_higher_u_and_breaks_ties_to_k0d() -> None:
    dec = {"K0b": {"adopted": True}, "K0d": {"adopted": True}}
    assert bp.choose_tracker("K0", dec, {"K0": 0.5, "K0b": 0.53, "K0d": 0.52}) == "K0b"
    assert bp.choose_tracker("K0", dec, {"K0": 0.5, "K0b": 0.52, "K0d": 0.52}) == "K0d"
    none = {"K0b": {"adopted": False}, "K0d": {"adopted": False}}
    assert bp.choose_tracker("K0", none, {"K0": 0.5, "K0b": 0.6, "K0d": 0.6}) == "K0"


def test_the_slower_detector_stays_only_with_two_points_on_either_measure() -> None:
    assert bp.detector_choice({"U_pt": 0.53, "ball_U": 0.4}, {"U_pt": 0.5, "ball_U": 0.4},
                              SEL)["incumbent_stays"]  # fmt: skip
    assert bp.detector_choice({"U_pt": 0.5, "ball_U": 0.45}, {"U_pt": 0.5, "ball_U": 0.4},
                              SEL)["incumbent_stays"]  # fmt: skip
    assert not bp.detector_choice({"U_pt": 0.51, "ball_U": 0.41}, {"U_pt": 0.5, "ball_U": 0.4},
                                  SEL)["incumbent_stays"]  # fmt: skip


def test_the_motion_check_bar_on_gsr() -> None:
    m0 = {"U_cal": 0.873, "cal_coverage": 1.0}
    assert bp.motion_check_passes(m0, {"U_cal": 0.870, "cal_coverage": 0.995}, SEL)[
        "gsr_bar_passed"
    ]
    assert not bp.motion_check_passes(m0, {"U_cal": 0.86, "cal_coverage": 1.0}, SEL)[
        "gsr_bar_passed"
    ]
    assert not bp.motion_check_passes(m0, {"U_cal": 0.873, "cal_coverage": 0.98}, SEL)[
        "gsr_bar_passed"
    ]


def test_the_frozen_config_is_the_engine_configs_track_block() -> None:
    frozen = yaml.safe_load((CONFIG.parent / "bench_pipeline_frozen.yaml").read_text())
    cfg = bp.BenchConfig.from_dict("bench_pipeline_frozen", frozen[bp.KIND])
    assert cfg.detectors == ("S2",) and list(cfg.trackers) == ["K0b"]
    (point,) = cfg.trackers["K0b"]
    for name in ("engine_venezuela_01542", "engine_npl_vic_03469"):
        engine = yaml.safe_load((CONFIG.parent / f"{name}.yaml").read_text())
        assert engine["engine_run"]["stages"]["track"] == point, name


def test_purity_pools_shots_and_counts_those_under_0p8() -> None:
    from bfcv.engine import bench_assembly

    acfg_raw = yaml.safe_load((CONFIG.parent / "bench_assembly.yaml").read_text())
    acfg = bench_assembly.BenchConfig.from_dict("bench_assembly", acfg_raw[bench_assembly.KIND])
    cfg = bp.BenchConfig.from_dict("bench_pipeline", raw())
    a, b = bp.Score(purity=[0.95, 0.7]), bp.Score(purity=[0.9, 0.99])
    m = bp.metrics(bp.pool_scores([a, b]), cfg, acfg)
    assert m["purity_median"] == pytest.approx(0.925)
    assert m["shots_under_0p8"] == pytest.approx(0.25)
    assert "purity_median" not in bp.metrics(bp.Score(), cfg, acfg)
