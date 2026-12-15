"""Analyst exports of a possession run (step 2.4, ``docs/possession.md`` sections 6 and 8):
spans, match statistics and the quality report, on hand-built ``possession`` tables."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from bfcv.engine import exports, schema

FPS = 25.0
DT = 1.0 / FPS
PARAMS = {"t_loose_max": 2.0, "t_flight_max": 4.0, "r_enter": 2.5}
SOURCE = {
    "path": "streams/m/w.mp4",
    "fingerprint": "f" * 16,
    "processed_fps": FPS,
    "team_a": "red",
    "team_b": "blue",
}


# Columns: view, play, ball_obs, ball_height, ball_control, controller, evidence, reason.
_COLS = ("view", "play", "obs", "height", "control", "ctrl", "ev", "reason")
# fmt: off
_VALUES: dict[str, tuple[Any, ...]] = {
    "off": ("other_view", "unknown", "missing", "unknown", "unknown", None, "none",
            "non_live_view"),
    "none": ("live", "stopped", "observed", "ground", "loose", None, "none",
             "stoppage_out_of_line"),
    "A": ("live", "in_play", "observed", "ground", "player", 3, "spatial", "control_held"),
    "B": ("live", "in_play", "observed", "ground", "player", 7, "spatial", "control_held"),
    "contested": ("live", "in_play", "observed", "ground", "contested", None, "spatial",
                  "contested"),
    "unattributed": ("live", "in_play", "observed", "ground", "loose", None, "spatial",
                     "loose_expired"),
    "unknown": ("live", "unknown", "missing", "unknown", "unknown", None, "none",
                "ball_missing_expired"),
}
# fmt: on
BASE = {team: dict(zip(_COLS, values, strict=True)) for team, values in _VALUES.items()}


def rows(team: str, n: int = 1, *, shot: int = 0, **kw: Any) -> list[dict[str, Any]]:
    """``n`` frames with team possession ``team``, filled with values the contract allows.

    ``team`` ``off`` is a non-live frame (``view`` sets which: ``other_view`` by default).
    Keywords override a column: ``obs``, ``height``, ``control``, ``ctrl``, ``ev``,
    ``reason``, ``play``.
    """
    if team not in BASE:
        raise ValueError(team)
    base = dict(BASE[team])
    if team == "off":
        base["view"] = kw.pop("view", "other_view")
    base.update(kw)
    value = "none" if team == "off" else team
    return [{**base, "team": value, "shot": shot} for _ in range(n)]


def table(*parts: Sequence[dict[str, Any]], run_id: str = "r", t0: float = 0.0) -> pd.DataFrame:
    """A valid ``possession`` table from ``rows`` parts, one frame period per frame."""
    flat = [r for part in parts for r in part]
    n = len(flat)
    df = pd.DataFrame(
        {
            "run_id": [run_id] * n,
            "frame": np.arange(1, n + 1),
            "source_frame": np.arange(n),
            "t_s": t0 + np.arange(n) * DT,
            "shot_id": [r["shot"] for r in flat],
            "dur_s": [DT] * n,
            "view_state": [r["view"] for r in flat],
            "play_state": [r["play"] for r in flat],
            "ball_obs": [r["obs"] for r in flat],
            "ball_height": [r["height"] for r in flat],
            "ball_control": [r["control"] for r in flat],
            "controller_track_id": pd.array([r["ctrl"] for r in flat], dtype="Int64"),
            "team_possession": [r["team"] for r in flat],
            "evidence_mode": [r["ev"] for r in flat],
            "reason": [r["reason"] for r in flat],
            "dist": [np.nan] * n,
            "dist_unit": ["none"] * n,
            "second_dist": [np.nan] * n,
            "rel_speed": [np.nan] * n,
            "conf_raw": [np.nan] * n,
        }
    )
    schema.validate("possession", df)
    return df


def ball_for(poss: pd.DataFrame, invalid: Sequence[int] = ()) -> pd.DataFrame:
    """A ``ball`` table for the same frames; calibration invalid on frames ``invalid``."""
    n = len(poss)
    valid = ~poss["frame"].isin(list(invalid)).to_numpy()
    return pd.DataFrame(
        {
            "run_id": poss["run_id"],
            "frame": poss["frame"],
            "source_frame": poss["source_frame"],
            "t_s": poss["t_s"],
            "shot_id": poss["shot_id"],
            "x_px": [np.nan] * n,
            "y_px": [np.nan] * n,
            "diameter_px": [np.nan] * n,
            "ball_state": ["missing"] * n,
            "det_id": pd.array([None] * n, dtype="Int64"),
            "score_raw": [np.nan] * n,
            "calib_valid": valid,
            "pitch_x_m": [np.nan] * n,
            "pitch_y_m": [np.nan] * n,
            "ground_assumed": [False] * n,
            "vx_mps": [np.nan] * n,
            "vy_mps": [np.nan] * n,
            "speed_mps": [np.nan] * n,
            "size_ratio": [np.nan] * n,
            "projection_reliable": [False] * n,
        }
    )


def approx(x: float) -> Any:
    return pytest.approx(x, abs=1e-9)


# ---------------------------------------------------------------------------------------
# Spans


def test_spans_are_maximal_runs_of_one_value_within_a_shot() -> None:
    poss = table(
        rows("A", 5),
        rows("unattributed", 2),
        rows("B", 3),
        rows("B", 4, shot=1),  # same value after a cut: a new span
        rows("off", 2, shot=2),
    )
    spans = exports.possession_spans(poss)
    schema.validate("possession_spans", spans)
    assert spans["team_possession"].tolist() == ["A", "unattributed", "B", "B", "none"]
    assert spans["shot_id"].tolist() == [0, 0, 0, 1, 2]
    assert spans["first_frame"].tolist() == [1, 6, 8, 11, 15]
    assert spans["last_frame"].tolist() == [5, 7, 10, 14, 16]
    assert spans["n_frames"].tolist() == [5, 2, 3, 4, 2]
    assert spans["view_state"].tolist() == ["live"] * 4 + ["other_view"]
    assert spans["dur_s"].sum() == approx(16 * DT)
    assert spans["start_t_s"].tolist() == pytest.approx([0, 5 * DT, 7 * DT, 10 * DT, 14 * DT])
    assert spans["end_t_s"].tolist() == pytest.approx([5 * DT, 7 * DT, 10 * DT, 14 * DT, 16 * DT])


def test_span_end_reason_is_the_next_frames_reason_or_the_end_of_its_shot() -> None:
    poss = table(
        rows("A", 3),
        rows("B", 2, reason="opponent_control"),
        rows("off", 2, shot=1),
    )
    spans = exports.possession_spans(poss)
    assert spans["start_reason"].tolist() == ["control_held", "opponent_control", "non_live_view"]
    assert spans["end_reason"].tolist() == ["opponent_control", "shot_end", "run_end"]


def test_span_shares_and_controllers() -> None:
    poss = table(
        rows("A", 2, ctrl=3),
        rows("A", 1, ctrl=4),
        rows(
            "A",
            1,
            ev="image",
            control="loose",
            ctrl=None,
            obs="missing",
            height="unknown",
            reason="ball_missing_hold",
        ),  # fmt: skip
    )
    spans = exports.possession_spans(poss)
    assert len(spans) == 1
    row = spans.iloc[0]
    assert row["spatial_share"] == approx(0.75)
    assert row["image_share"] == approx(0.25)
    assert row["ball_observed_share"] == approx(0.75)
    assert row["n_controllers"] == 2


def test_spans_expand_back_to_the_frame_values() -> None:
    rng = np.random.default_rng(0)
    teams = ["A", "B", "contested", "unattributed", "unknown", "none"]
    parts = []
    for shot in range(6):
        for _ in range(int(rng.integers(1, 6))):
            parts.append(rows(str(rng.choice(teams)), int(rng.integers(1, 8)), shot=shot))
    parts.append(rows("off", 3, shot=6))
    poss = table(*parts)
    spans = exports.possession_spans(poss)
    expanded = np.repeat(spans["team_possession"].to_numpy(), spans["n_frames"].to_numpy())
    assert expanded.tolist() == poss["team_possession"].tolist()
    assert spans["dur_s"].sum() == approx(poss["dur_s"].sum())


def test_spans_of_an_empty_table_are_empty() -> None:
    spans = exports.possession_spans(schema.empty_table("possession"))
    assert spans.empty
    assert list(spans.columns) == schema.table_spec("possession_spans").names


# ---------------------------------------------------------------------------------------
# Match statistics (section 6)


def mixed() -> pd.DataFrame:
    """Every row of the partition, with known lengths in frames."""
    return table(
        rows("A", 10),  # T_A 10
        rows("contested", 2),  # C 2
        rows("B", 5),  # T_B 5
        rows("unattributed", 3),  # U 3
        rows("none", 4),  # P 4
        rows("unknown", 2),  # K 2, play unknown
        rows("unknown", 1, play="in_play"),  # K 1, play in_play
        rows("off", 6, shot=1),  # O 6
        rows("off", 2, shot=2, view="unknown"),  # V 2
    )


def stats(poss: pd.DataFrame | None = None) -> dict[str, Any]:
    poss = mixed() if poss is None else poss
    return exports.match_stats(
        poss, params=PARAMS, source=SOURCE, stage_key="k" * 64, commercial_status="research-only"
    )


def test_partition_has_every_row_and_sums_to_the_source_duration() -> None:
    d = stats()["durations_s"]
    want = {"replay": 0, "other_view": 6, "unknown_view": 2, "stopped": 4, "team_a": 10,
            "team_b": 5, "contested": 2, "unattributed": 3, "unknown_live": 3}  # fmt: skip
    assert d == {k: approx(v * DT) for k, v in want.items()}
    assert sum(d.values()) == approx(35 * DT)


def test_derived_durations() -> None:
    derived = stats()["derived_s"]
    assert derived["source"] == approx(35 * DT)
    assert derived["live_view"] == approx(27 * DT)
    assert derived["in_play"] == approx((10 + 5 + 2 + 3 + 1) * DT)
    assert derived["unobserved"] == approx(6 * DT)
    assert derived["unknown"] == approx((3 + 2) * DT)
    assert derived["known_team"] == approx(15 * DT)


def test_source_duration_equals_the_time_the_frames_span() -> None:
    poss = table(rows("A", 7), rows("off", 3, shot=1), t0=12.5)
    out = stats(poss)
    assert out["derived_s"]["source"] == approx(10 * DT)
    assert out["time"]["first_t_s"] == approx(12.5)
    assert out["time"]["end_t_s"] == approx(12.5 + 10 * DT)


def test_shares_carry_their_numerators_and_denominators() -> None:
    shares = stats()["shares"]
    assert shares["team_a"] == {
        "value": approx(10 / 15),
        "numerator_s": approx(10 * DT),
        "denominator_s": approx(15 * DT),
        "denominator": "team_a + team_b",
    }
    assert shares["team_b"]["value"] == approx(5 / 15)
    assert shares["known_team_of_live_view"]["value"] == approx(15 / 27)
    assert shares["known_team_of_live_view"]["denominator"] == "live_view"
    assert shares["known_team_of_source"]["value"] == approx(15 / 35)


def test_no_known_team_time_gives_null_shares_and_valid_json() -> None:
    poss = table(rows("unknown", 4), rows("off", 2, shot=1))
    out = stats(poss)
    assert out["shares"]["team_a"]["value"] is None
    assert out["shares"]["team_b"]["value"] is None
    assert out["shares"]["known_team_of_live_view"]["value"] == 0.0
    json.dumps(out, allow_nan=False)


def test_stats_record_limits_thresholds_and_provenance() -> None:
    out = stats()
    assert out["limits_s"] == {"t_flight_max": 4.0, "t_loose_max": 2.0}
    assert out["thresholds"] == PARAMS
    assert out["run_id"] == "r"
    assert out["possession_stage_key"] == "k" * 64
    assert out["commercial_status"] == "research-only"
    assert out["export_version"] == exports.EXPORT_VERSION
    assert out["schema_version"] == schema.SCHEMA_VERSION
    assert out["source"]["team_a"] == "red"
    # No replay detector: zero replay time is not evidence of no replay.
    assert out["replay_detected"] is False


def test_stats_refuse_a_table_that_breaks_the_contract() -> None:
    poss = mixed()
    poss.loc[0, "team_possession"] = "C"
    with pytest.raises(schema.SchemaError):
        stats(poss)


# ---------------------------------------------------------------------------------------
# Quality report (section 6.2)


def report(poss: pd.DataFrame, ball: pd.DataFrame | None = None) -> dict[str, Any]:
    ball = ball_for(poss) if ball is None else ball
    return exports.quality_report(poss, ball, stage_key="k" * 64, commercial_status="research-only")


def test_ball_observation_and_calibration_coverage_are_shares_of_live_view() -> None:
    poss = table(
        rows("A", 6),
        rows(
            "A",
            2,
            obs="missing",
            height="unknown",
            control="loose",
            ctrl=None,
            reason="ball_missing_hold",
        ),  # fmt: skip
        rows("unknown", 2, obs="rejected", reason="ball_rejected"),
        rows("off", 5, shot=1),
    )
    out = report(poss, ball_for(poss, invalid=[1, 2, 12]))
    assert out["live_view_s"] == approx(10 * DT)
    obs = out["ball_observation"]
    assert obs["observed"] == {"seconds": approx(6 * DT), "share_of_live_view": approx(0.6)}
    assert obs["missing"]["share_of_live_view"] == approx(0.2)
    assert obs["rejected"]["share_of_live_view"] == approx(0.2)
    # Frame 12 is not live: it does not count.
    assert out["calibration_valid"]["share_of_live_view"] == approx(0.8)


def test_evidence_mode_coverage() -> None:
    poss = table(rows("A", 3), rows("B", 1, ev="image"), rows("unknown", 4), rows("none", 2))
    ev = report(poss)["evidence"]
    assert ev["spatial"]["share_of_live_view"] == approx(0.3)
    assert ev["image"]["share_of_live_view"] == approx(0.1)


def test_ball_states_inside_possession() -> None:
    poss = table(
        rows("A", 4),
        rows("A", 2, height="in_flight", control="loose", ctrl=None, reason="pass_or_flight"),
        rows("B", 2, control="loose", ctrl=None, reason="loose_within_limit"),
        rows(
            "B",
            2,
            obs="missing",
            height="unknown",
            control="loose",
            ctrl=None,
            reason="ball_missing_hold",
        ),  # fmt: skip
        rows("unattributed", 5),
    )
    inside = report(poss)["inside_possession"]
    assert inside["denominator_s"] == approx(10 * DT)
    assert inside["in_flight"]["share"] == approx(0.2)
    assert inside["loose"]["share"] == approx(0.6)
    assert inside["ball_missing"]["share"] == approx(0.2)
    assert inside["ball_rejected"]["share"] == 0.0
    assert inside["any"]["share"] == approx(0.6)


def test_unknown_after_cuts_runs_from_each_live_shot_start_to_its_first_control() -> None:
    poss = table(
        rows("unknown", 3, reason="after_cut"),  # run start: 3
        rows("A", 2),
        rows("unknown", 2),  # after control: not counted
        rows("off", 2, shot=1),
        rows("unknown", 4, shot=2, reason="after_cut"),  # after a cut: 4
        rows("contested", 1, shot=2),  # a contest is not control
        rows("unknown", 1, shot=2),  # still before the first control: 1
        rows("B", 2, shot=2),
        rows("unknown", 3, shot=3, reason="after_cut"),  # a shot with no control: 3
    )
    out = report(poss)["unknown_after_cuts"]
    assert out["seconds"] == approx((3 + 4 + 1 + 3) * DT)
    assert out["seconds_after_run_start"] == approx(3 * DT)
    assert out["share_of_unknown_live"] == approx(11 / 13)
    assert out["live_shots"] == 3


def test_reason_durations_and_rejected_runs() -> None:
    poss = table(
        rows("A", 3),
        rows("unknown", 2, obs="rejected", reason="ball_rejected"),
        rows("A", 2),
        rows("unknown", 1, obs="rejected", reason="ball_rejected"),
        rows("off", 2, shot=1),
        rows("unknown", 1, shot=2, obs="rejected", reason="ball_rejected"),
    )
    out = report(poss)
    reasons = out["reason_s"]
    assert list(reasons) == list(schema.POSSESSION_REASONS)
    assert reasons["ball_rejected"] == approx(4 * DT)
    assert reasons["control_held"] == approx(5 * DT)
    assert reasons["non_live_view"] == approx(2 * DT)
    assert sum(reasons.values()) == approx(len(poss) * DT)
    rej = out["rejected_balls"]
    assert rej["runs"] == 3
    assert rej["seconds"] == approx(4 * DT)
    assert rej["share_of_ball_boxes"] == approx(4 / 9)
    assert out["shots"] == {"total": 3, "live": 2, "cuts": 2}


def test_quality_report_refuses_a_ball_table_of_other_frames() -> None:
    poss = table(rows("A", 4))
    with pytest.raises(exports.ExportError, match="frames"):
        report(poss, ball_for(poss).iloc[:3])


def test_quality_report_of_a_run_without_live_view_is_valid_json() -> None:
    poss = table(rows("off", 4))
    out = report(poss)
    assert out["live_view_s"] == 0.0
    assert out["ball_observation"]["observed"]["share_of_live_view"] is None
    json.dumps(out, allow_nan=False)


# ---------------------------------------------------------------------------------------
# Files


def test_write_exports_writes_three_valid_files(tmp_path: Path) -> None:
    poss = mixed()
    paths = exports.write_exports(
        tmp_path, poss, ball_for(poss), params=PARAMS, source=SOURCE,
        stage_key="k" * 64, commercial_status="research-only",
    )  # fmt: skip
    assert set(paths) == {exports.SPANS_FILE, exports.STATS_FILE, exports.QUALITY_FILE}
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(paths)
    spans = exports.read_spans(tmp_path / exports.SPANS_FILE)
    pd.testing.assert_frame_equal(spans, exports.possession_spans(poss), check_dtype=False)
    stats_back = json.loads((tmp_path / exports.STATS_FILE).read_text())
    assert stats_back["durations_s"]["team_a"] == approx(10 * DT)
    quality = json.loads((tmp_path / exports.QUALITY_FILE).read_text())
    assert quality["export"] == "quality_report"


def test_write_exports_replaces_older_files(tmp_path: Path) -> None:
    (tmp_path / exports.STATS_FILE).write_text("old")
    poss = table(rows("B", 3))
    exports.write_exports(
        tmp_path, poss, ball_for(poss), params=PARAMS, source=SOURCE,
        stage_key="k" * 64, commercial_status="research-only",
    )  # fmt: skip
    assert json.loads((tmp_path / exports.STATS_FILE).read_text())["durations_s"]["team_b"] > 0
