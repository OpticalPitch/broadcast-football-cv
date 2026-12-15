"""Possession evaluation metrics and the baseline arms P0 and P1 (``docs/possession.md``
7.3 and 7.5), on constructed per-frame states."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from bfcv.engine import possession_eval as pe

FPS = 25.0


def frames(n: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n) / FPS
    return t, np.full(n, 1 / FPS)


def test_pred_states_maps_none_to_stopped_on_live_frames_only() -> None:
    out = pe.pred_states(["A", "none", "none", "unknown"], ["live", "live", "other_view", "live"])
    assert out.tolist() == ["A", "stopped", "other_view", "unknown"]


def test_accuracies_coverage_and_wrong_confident() -> None:
    ref = ["A"] * 4 + ["B"] * 4 + ["stopped"] * 2 + ["unreferenced"] * 2
    pred = ["A", "A", "B", "unknown", "B", "B", "B", "A", "stopped", "A", "A", "B"]
    t, d = frames(len(ref))
    m = pe.metrics(pe.score_run(ref, pred, d, t))
    # Reference A or B: 8 frames; both decide on 7; 5 match; 2 wrong.
    assert m["conditional_accuracy"] == pytest.approx(5 / 7)
    assert m["all_interval_accuracy"] == pytest.approx(5 / 8)
    assert m["known_team_coverage"] == pytest.approx(7 / 8)
    assert m["wrong_confident"] == pytest.approx(2 / 8)
    # States over the 10 referenced frames: 5 team matches and one stoppage.
    assert m["state_accuracy"] == pytest.approx(6 / 10)
    assert m["referenced_s"] == pytest.approx(10 / FPS)


def test_abstention_cannot_raise_all_interval_accuracy() -> None:
    ref = ["A"] * 10
    t, d = frames(10)
    sure = pe.metrics(pe.score_run(ref, ["A"] * 8 + ["B"] * 2, d, t))
    shy = pe.metrics(pe.score_run(ref, ["A"] * 8 + ["unknown"] * 2, d, t))
    tiny = pe.metrics(pe.score_run(ref, ["A"] + ["unknown"] * 9, d, t))
    assert tiny["conditional_accuracy"] == 1.0
    assert tiny["all_interval_accuracy"] == pytest.approx(0.1)
    assert sure["all_interval_accuracy"] == shy["all_interval_accuracy"] == pytest.approx(0.8)
    assert shy["wrong_confident"] == 0.0 < sure["wrong_confident"]


def test_transitions_skip_other_states_and_match_one_to_one_by_direction() -> None:
    ref = ["A"] * 5 + ["stopped"] * 5 + ["B"] * 10 + ["A"] * 5
    pred = ["A"] * 12 + ["B"] * 3 + ["A"] * 1 + ["B"] * 4 + ["A"] * 5
    t, d = frames(len(ref))
    rt = pe.transitions(ref, t)
    assert [(x.t, x.to) for x in rt] == [(10 / FPS, "B"), (20 / FPS, "A")]
    pt = pe.transitions(pred, t)
    assert [x.to for x in pt] == ["B", "A", "B", "A"]
    offsets = pe.match_transitions(rt, pt, 3.0)
    assert sorted(offsets) == pytest.approx([0.0, 2 / FPS])
    m = pe.metrics(pe.score_run(ref, pred, d, t))
    assert m["transitions_matched"] == 2
    assert m["transitions_pred"] == 4
    assert m["transition_offset_median_s"] == pytest.approx(1 / FPS)


def test_transitions_beyond_the_window_or_of_the_other_direction_do_not_match() -> None:
    ref = [pe.Transition(10.0, "B")]
    assert pe.match_transitions(ref, [pe.Transition(13.5, "B")], 3.0) == []
    assert pe.match_transitions(ref, [pe.Transition(10.5, "A")], 3.0) == []
    two = [pe.Transition(9.0, "B"), pe.Transition(10.2, "B")]
    assert pe.match_transitions(ref, two, 3.0) == pytest.approx([0.2])


def test_near_boundary_marks_frames_within_the_margin_of_a_change() -> None:
    ref = ["A"] * 20 + ["B"] * 20
    t, d = frames(40)
    near = pe.near_boundary(ref, t, d, 0.2)
    # The change is at 0.8 s; frames overlapping 0.6 to 1.0 s are near.
    assert np.flatnonzero(near).tolist() == list(range(15, 25))
    assert not pe.near_boundary(["A"] * 5, *frames(5), 0.2).any()


def test_boundary_filter_drops_frames_and_transitions() -> None:
    ref = ["A"] * 20 + ["B"] * 20
    pred = ["A"] * 22 + ["B"] * 18
    t, d = frames(40)
    keep = ~pe.near_boundary(ref, t, d, 0.2)
    m = pe.metrics(pe.score_run(ref, pred, d, t, keep=keep))
    assert m["all_interval_accuracy"] == 1.0
    assert m["transitions_ref"] == 0


def test_share_errors_and_pooling_add_up() -> None:
    t, d = frames(10)
    a = pe.score_run(["A"] * 5 + ["B"] * 5, ["A"] * 7 + ["B"] * 3, d, t)
    b = pe.score_run(["A"] * 10, ["A"] * 10, d, t)
    assert a.share_errors == pytest.approx([20.0])
    p = pe.pool([a, b])
    assert p.ref_ab == pytest.approx(20 / FPS)
    m = pe.metrics(p)
    assert m["share_error_abs_mean_pts"] == pytest.approx(10.0)
    assert m["share_error_abs_max_pts"] == pytest.approx(20.0)
    assert m["all_interval_accuracy"] == pytest.approx(18 / 20)


def test_reasons_split_reference_team_time() -> None:
    ref = ["A", "A", "A", "B"]
    pred = ["A", "B", "unknown", "B"]
    reason = ["control_held", "opponent_control", "ball_missing_expired", "control_held"]
    t, d = frames(4)
    s = pe.score_run(ref, pred, d, t, reason=reason)
    assert s.reasons[("match", "control_held")] == pytest.approx(2 / FPS)
    assert s.reasons[("wrong", "opponent_control")] == pytest.approx(1 / FPS)
    assert s.reasons[("abstain", "ball_missing_expired")] == pytest.approx(1 / FPS)


def test_same_frames_hits_compare_two_arms_where_both_decide() -> None:
    ref = ["A", "A", "B", "B", "A"]
    a = ["A", "A", "A", "unknown", "A"]
    b = ["A", "B", "B", "B", "unknown"]
    hit_a, hit_b, total = pe.same_frames_hits(ref, a, b, np.ones(5))
    assert (hit_a, hit_b, total) == (2.0, 2.0, 3.0)


def test_empty_scores_give_nan_not_errors() -> None:
    m = pe.metrics(pe.Score())
    assert math.isnan(m["conditional_accuracy"]) and math.isnan(m["transition_offset_median_s"])


def people(rows: list[tuple[int, int, str, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["frame", "track_id", "team", "x", "y"])


def test_p0_takes_the_nearest_player_each_frame() -> None:
    ppl = people([(1, 1, "A", 0, 0), (1, 2, "B", 3, 0), (2, 1, "A", 0, 0), (2, 2, "B", 1, 0)])
    ball = pd.DataFrame({"frame": [1, 2, 3], "x": [1.0, 0.9, np.nan], "y": [0.0, 0.0, np.nan]})
    nearest = pe.nearest_player(ppl, ball)
    assert nearest["team"].tolist() == ["A", "B"]
    assert pe.p0_states([1, 2, 3], nearest).tolist() == ["A", "B", "unknown"]


def test_p1_needs_the_full_streak_and_holds_until_another_player_qualifies() -> None:
    n = 12
    rows = []
    for f in range(1, n + 1):
        rows.append((f, 1, "A", 0.0, 0.0))
        rows.append((f, 2, "B", 100.0, 0.0))
    # Ball at player 1 on frames 1 to 4, at player 2 from frame 6; frame 5 between.
    bx = [0.0] * 4 + [50.0] + [100.0] * 7
    ball = pd.DataFrame({"frame": range(1, n + 1), "x": bx, "y": [0.0] * n})
    out = pe.p1_states(range(1, n + 1), people(rows), ball, radius_px=10, frames_needed=3)
    assert out.tolist() == ["unknown"] * 2 + ["A"] * 5 + ["B"] * 5


def test_p1_streak_breaks_on_a_missing_frame_of_the_track() -> None:
    rows = [(f, 1, "A", 0.0, 0.0) for f in (1, 2, 4, 5)]
    ball = pd.DataFrame({"frame": range(1, 6), "x": [0.0] * 5, "y": [0.0] * 5})
    out = pe.p1_states(range(1, 6), people(rows), ball, radius_px=10, frames_needed=3)
    assert out.tolist() == ["unknown"] * 5
