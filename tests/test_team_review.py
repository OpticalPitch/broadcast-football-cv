"""Step 9's set-piece team check (bfcv.team_review): config, pre-labels, session, scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import team_review as tr

ROOT = Path(__file__).resolve().parents[1]


def _cfg(match: str = "132831") -> tr.TeamReviewConfig:
    raw = yaml.safe_load((ROOT / f"configs/st2_review_{match}.yaml").read_text())
    return tr.TeamReviewConfig.from_dict(f"st2_review_{match}", raw)


def test_configs_hold_the_values_the_owner_set() -> None:
    for match in ("128057", "132831"):
        c = _cfg(match)
        assert c.pass_rule == {
            "seconds_median_max": 20.0, "purity_min": 0.98, "pc_grid_above_gsr_max": 0.01,
        }  # fmt: skip
        assert c.keepers.tau == 0.16 and c.keepers.config == Path("configs/st2_team_feature_b.yaml")
        assert c.pipeline_config == Path("configs/st2_pipeline_t2.yaml")
        assert (c.by_track.half_window, c.by_track.step) == (50, 5)
        assert c.clicks == Path(f"data/clicks/st2_review_{match}.json")
    assert _cfg("128057").kinds == ("free_kick",)
    assert _cfg("132831").kinds == ("free_kick", "corner")
    assert [h.corner_offset_ms for h in _cfg("132831").halves] == [1080.0, 2701280.0]


def test_config_refuses_clicks_outside_data() -> None:
    raw = yaml.safe_load((ROOT / "configs/st2_review_128057.yaml").read_text())
    raw["team_review"]["clicks"] = "outputs/x.json"
    with pytest.raises(ValueError, match="data/clicks"):
        tr.TeamReviewConfig.from_dict("x", raw)


def test_box_keepers_takes_the_farthest_box_per_goal_third_above_tau() -> None:
    frames = np.array([1, 1, 1, 1, 2, 2])
    x = np.array([10.0, 20.0, 50.0, 90.0, 10.0, 90.0])
    score = np.array([0.3, 0.5, 0.9, 0.1, 0.05, 0.4])
    got = tr.box_keepers(frames, x, score, tau=0.16, thirds_m=(35, 70))
    assert got.tolist() == [-1, 0, -1, -1, -1, 1]


def test_prelabel_gives_keepers_their_defending_side() -> None:
    labels = tr.prelabel(
        team=np.array([0, 1, 1, 0, -1, 0]),
        keeper_goal=np.array([-1, -1, 0, -1, -1, -1]),
        defender={0: 1, 1: 0},
        class_id=np.array([0, 0, 0, 2, 0, 0]),
        off_pitch=np.array([False, False, False, False, False, True]),
        player_class=0,
        referee_class=2,
    )
    assert labels == ["A", "B", "GK_B", "referee", "other", "other"]


def _prelabels() -> pd.DataFrame:
    rows = []
    for frame in (100, 200):
        for box, (x, lab) in enumerate(((10, "A"), (60, "B"), (110, "GK_A"))):
            rows.append({"half": "1st", "set_piece": f"{frame}", "kind": "free_kick",
                         "frame": frame, "box": box, "x1_px": x, "y1_px": 10.0,
                         "x2_px": x + 20.0, "y2_px": 56.0, "score": 0.9, "class_id": 0,
                         "x_m": float(x), "y_m": 30.0, "label": lab})  # fmt: skip
    return pd.DataFrame(rows)


def test_session_cycles_times_and_resumes() -> None:
    s = tr.ReviewSession.start(_prelabels(), None)
    assert s.key == ("1st", 100)
    assert s.box_at(15, 30) == 0 and s.box_at(62, 55) == 1 and s.box_at(45, 30) is None
    assert s.cycle(0) == "B" and s.cycle(0) == "GK_A"
    s.shown_at = 0.0
    assert not s.confirm(4.0)
    assert s.key == ("1st", 200) and s.states[("1st", 100)].seconds == 4.0
    saved = s.to_json()
    again = tr.ReviewSession.start(_prelabels(), saved)
    assert again.key == ("1st", 200)
    assert again.states[("1st", 100)].labels[0] == "GK_A"
    assert len(again.states[("1st", 100)].changes) == 2
    again.shown_at = 10.0
    assert again.confirm(13.0)


def test_layout_and_back_to_frame_pixels() -> None:
    xyxy = np.array([[100.0, 400.0, 120.0, 450.0], [3000.0, 380.0, 3020.0, 430.0]])
    parts = tr.layout(4096, 1080, xyxy, tr.Display(1800, 64, 40))
    assert [(p.x0, p.x1) for p in parts] == [(0, 2112), (1984, 4096)]
    assert parts[0].y0 == 340 and parts[0].y1 == 490
    p = parts[1]
    x_disp = round((3010 - p.x0) * p.scale)
    y_disp = p.top + round((420 - p.y0) * p.scale)
    fx, fy = tr.to_frame(parts, x_disp, y_disp)
    assert abs(fx - 3010) < 2 and abs(fy - 420) < 2


def test_time_rows_count_net_changes_only() -> None:
    saved = {"frames": {
        "1st/100": {"labels": {}, "seconds": 6.0, "confirmed": True, "changes": [
            {"box": 0, "from": "A", "to": "B"}, {"box": 0, "from": "B", "to": "GK_A"},
            {"box": 1, "from": "B", "to": "GK_A"}, {"box": 1, "from": "GK_A", "to": "GK_B"},
            {"box": 1, "from": "GK_B", "to": "referee"},
            {"box": 1, "from": "referee", "to": "other"},
            {"box": 1, "from": "other", "to": "A"}, {"box": 1, "from": "A", "to": "B"}]},
        "1st/200": {"labels": {}, "seconds": 10.0, "confirmed": True, "changes": []},
    }}  # fmt: skip
    got = {r["metric"]: r["value"] for r in tr.time_rows(saved)}
    assert got["seconds_median"] == 8.0 and got["seconds_total"] == 16.0
    assert got["boxes_changed"] == 1.0 and got["changed_A->GK_A"] == 1.0


def test_pass_rows_need_every_value() -> None:
    rule = {"seconds_median_max": 20.0, "purity_min": 0.98, "pc_grid_above_gsr_max": 0.01}
    rows = [
        {"check": "time", "variant": "checked", "metric": "seconds_median", "value": 12.0},
        {"check": "teams", "variant": "checked", "metric": "purity_player", "value": 0.99},
        {"check": "teams", "variant": "checked", "metric": "purity_goalkeeper", "value": 1.0},
        {"check": "pitch_control", "variant": "checked", "metric": "pc_mae_grid_median",
         "value": 0.105},
        {"check": "pitch_control", "variant": "gsr_teams", "metric": "pc_mae_grid_median",
         "value": 0.100},
    ]  # fmt: skip
    got = {r["metric"]: r["value"] for r in tr.pass_rows(rows, rule)}
    assert got["met"] == 1.0
    rows[2]["value"] = 0.9
    assert {r["metric"]: r["value"] for r in tr.pass_rows(rows, rule)}["met"] == 0.0
    assert {r["metric"]: r["value"] for r in tr.pass_rows(rows[:1], rule)}["met"] == 0.0


def test_labelled_feet_applies_checked_labels_and_drops_non_players() -> None:
    pre = _prelabels()
    checked = {("1st", 100, 0): "referee", ("1st", 100, 1): "GK_B"}
    feet = tr.labelled_feet(pre, checked)
    first = feet[feet["frame"] == 100]
    assert first["box"].tolist() == [1, 2]
    assert first["team"].tolist() == [1, 0] and first["keeper"].tolist() == [True, True]
