"""The calibration benchmark (step 1.7): config, GSR error, selection rules, drift."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from test_engine_calibrate import H0, PTS, motion_of

from bfcv.engine import bench_calibration as bc
from bfcv.engine import bench_tracking, calibrate
from bfcv.engine.run import EngineError

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "bench_calibration.yaml"


def raw() -> dict:
    return yaml.safe_load(CONFIG.read_text())[bc.KIND]


def test_the_config_parses_with_the_grid_fixed_in_section_5_6() -> None:
    cfg = bc.BenchConfig.from_dict("bench_calibration", raw())
    assert cfg.intervals == (1.0, 0.2, 0.4, 2.0)
    assert len(cfg.points) == 24
    assert cfg.points[0] == {"max_loss": None, "max_disagree_m": None, "max_carry_s": 1.0}
    assert cfg.arms == {"P0": "forward", "P1": "nearest", "P2": "blend"}
    assert len(cfg.every_frame_clips) == 6 and cfg.fit_every == 5
    assert len(bc.f_points(cfg)) == 8


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"surprise": 1}, "unknown keys"),
        ({"arms": {"P9": "sideways"}}, "arms"),
        ({"min_people": 3}, "min_people"),
        ({"grid": {**raw()["grid"], "key_every_s": [0.3]}}, "multiple of fit_every"),
    ],
)
def test_bad_configs_are_refused(change: dict, message: str) -> None:
    with pytest.raises(EngineError, match=message):
        bc.BenchConfig.from_dict("x", {**raw(), **change})


def labels(n_frames: int, people_at: dict[int, int]) -> bench_tracking.Labels:
    """People of one clip whose pitch positions follow H0 (GSR's centre origin)."""
    frames = pd.DataFrame({"clip": "C", "game": "2", "frame": np.arange(1, n_frames + 1)})
    rows = []
    for f, k in people_at.items():
        for j in range(k):
            foot = np.array([400.0 + 100 * j, 700.0 + 20 * j])
            xy = calibrate.project(H0, foot[None])[0] - np.array(bc.PITCH_HALF)
            rows.append(
                [
                    "C",
                    f,
                    j,
                    "player",
                    "left",
                    foot[0] - 10,
                    foot[1] - 60,
                    foot[0] + 10,
                    foot[1],
                    xy[0],
                    xy[1],
                ]
            )
    cols = [
        "clip",
        "frame",
        "gt_id",
        "cls",
        "team",
        "x1_px",
        "y1_px",
        "x2_px",
        "y2_px",
        "pitch_x",
        "pitch_y",
    ]
    return bench_tracking.Labels(frames, pd.DataFrame(rows, columns=cols), pd.DataFrame())


def test_errors_are_zero_under_the_truth_and_frames_need_min_people() -> None:
    t = bc.clip_truths(labels(3, {1: 5, 2: 3}), 4)["C"]
    assert t.judged.tolist() == [True, False, False]
    h = np.stack([H0, H0, H0])
    assert bc.row_errors(h, t).max() < 1e-9
    shifted = h.copy()
    shifted[0] = np.array([[1, 0, 3.0], [0, 1, 4.0], [0, 0, 1]]) @ H0
    fe = bc.frame_errors(bc.row_errors(shifted, t), t)
    assert fe[0] == pytest.approx(5.0) and np.isnan(fe[1:]).all()


def test_counts_and_u_cal() -> None:
    cfg = bc.BenchConfig.from_dict("x", raw())
    fe = np.array([0.5, 3.0, 7.0, np.nan, 1.0])
    valid = np.array([True, True, True, True, False])
    judged = np.array([True, True, True, False, True])
    c = bc.counts_of(fe, valid, judged, cfg)
    assert (c.good, c.wrong, c.failed, c.valid_judged, c.judged) == (1, 1, 1, 3, 4)
    assert c.u_cal(2.0) == pytest.approx((1 - 2 * 2) / 4)


def test_logo_picks_on_the_other_games_and_ties_go_to_the_earlier_point() -> None:
    good, bad = bc.Counts(10, 10, 10, 10, 10, 0, 0), bc.Counts(10, 10, 10, 10, 5, 5, 0)
    games = {"a": ["c1"], "b": ["c2"]}
    per_point = [{"c1": good, "c2": bad}, {"c1": bad, "c2": good}, {"c1": bad, "c2": good}]
    assert bc.logo_choice(per_point, games, 2.0) == {"a": 1, "b": 0}


def test_interval_rule_prefers_a_much_cheaper_interval_within_the_gain() -> None:
    assert bc.choose_interval({0.2: 0.80, 0.4: 0.79, 1.0: 0.785}, 2.0, 0.02)[0] == 1.0
    assert bc.choose_interval({0.2: 0.80, 0.4: 0.79, 1.0: 0.70}, 2.0, 0.02)[0] == 0.2
    assert bc.choose_interval({0.4: 0.80, 0.2: 0.81}, 2.0, 0.02)[0] == 0.2  # 0.4 not > 2x


def test_propagation_rule() -> None:
    arms = {"P0": "forward", "P1": "nearest", "P2": "blend"}
    rule = {"propagation_gain": 0.01, "blend_tolerance": 0.005}
    u = {
        "P0": {"pooled": 0.70, "2": 0.70, "3": 0.70, "5": 0.70},
        "P1": {"pooled": 0.72, "2": 0.72, "3": 0.71, "5": 0.69},
        "P2": {"pooled": 0.716, "2": 0.72, "3": 0.71, "5": 0.71},
    }
    assert bc.choose_propagation(arms, u, {"P0": 1, "P1": 1, "P2": 0.1}, rule)[0] == "P2"
    assert bc.choose_propagation(arms, u, {"P0": 1, "P1": 1, "P2": 2.0}, rule)[0] == "P1"
    flat = {a: {"pooled": 0.7, "2": 0.7, "3": 0.7, "5": 0.7} for a in arms}
    flat["P2"] = {"pooled": 0.69, "2": 0.69, "3": 0.69, "5": 0.69}
    assert bc.choose_propagation(arms, flat, {"P0": 1, "P1": 1, "P2": 0.1}, rule)[0] == "P0"


def test_drift_is_zero_when_motion_and_seed_are_exact() -> None:
    sm, truth = motion_of(50)
    t = bc.clip_truths(labels(50, {f: 5 for f in range(1, 51)}), 4)["C"]
    # Truth per frame from the motion: rebuild the labels' pitch positions per frame.
    pitch = np.concatenate([calibrate.project(truth[i], t.feet[t.idx == i]) for i in range(50)])
    t = bc.ClipTruth("C", "2", 50, t.idx, t.feet, pitch, t.judged)
    ci = bc.ClipInput(t, sm, truth, np.zeros(50), np.ones(50, bool), PTS)
    out = bc.drift_errors(ci, {25: truth[25]}, [0.0, 0.2, 0.5, 1.0])
    allerr = np.concatenate([e for v in out.values() for e in v])
    assert len(allerr) == 250 and allerr.max() < 1e-6
    assert sum(len(e) for e in out[0]) == 5  # the seed frame itself
    # 0.5 to 1 s: 13 to 24 frames forward, 13 to 25 back (frame 1 is 1.0 s before).
    assert sum(len(e) for e in out[3]) == (12 + 13) * 5
    assert math.isclose(sum(len(e) for e in out[1]), 2 * 5 * 5)


def test_tvcalib_drift_seeds_must_pass_the_grids_loss_guard() -> None:
    cfg = bc.BenchConfig.from_dict("bench_calibration", raw())
    assert bc.seed_max_loss(cfg) == pytest.approx(0.024)
    no_guard = raw()
    no_guard["grid"]["max_loss"] = [None]
    assert bc.seed_max_loss(bc.BenchConfig.from_dict("b", no_guard)) == math.inf
