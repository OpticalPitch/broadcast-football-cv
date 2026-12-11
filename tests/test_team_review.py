"""Step 9's set-piece team check (bfcv.team_review): config, pre-labels, session, scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import team_review as tr

ROOT = Path(__file__).resolve().parents[1]


def _cfg(match: str = "132831") -> tr.TeamReviewConfig:
    raw = yaml.safe_load((ROOT / f"configs/setpiece_team_check_{match}.yaml").read_text())
    return tr.TeamReviewConfig.from_dict(f"setpiece_team_check_{match}", raw)


def test_configs_hold_the_values_the_owner_set() -> None:
    for match in ("128057", "132831"):
        c = _cfg(match)
        assert c.pass_rule == {
            "seconds_median_max": 20.0, "purity_min": 0.98, "pc_grid_above_gsr_max": 0.01,
        }  # fmt: skip
        assert c.keepers.tau == 0.16 and c.keepers.config == Path(
            "configs/soccertrack_team_feature_train_b.yaml"
        )
        assert c.detector.weights.file == "st2_train_rfdetr_medium.pth"  # T2, inlined
        assert (c.detector.player.classes, c.detector.seed) == ((0, 2), 10)
        assert c.team.kmeans.n_clusters == 2 and c.team.crop.y_hi == 0.45
        assert c.pitch_control is not None and c.pitch_control.track == "st2_t2"
        assert (c.by_track.half_window, c.by_track.step) == (50, 5)
        assert c.clicks == Path(f"data/clicks/st2_review_{match}.json")
    assert _cfg("128057").kinds == ("free_kick",)
    assert _cfg("132831").kinds == ("free_kick", "corner")
    assert [h.corner_offset_ms for h in _cfg("132831").halves] == [1080.0, 2701280.0]


def test_config_refuses_clicks_outside_data() -> None:
    raw = yaml.safe_load((ROOT / "configs/setpiece_team_check_128057.yaml").read_text())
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


def test_added_box_takes_its_size_from_the_boxes_nearest_in_height() -> None:
    xyxy = np.array([[0, 100, 20, 150], [50, 300, 80, 400], [90, 310, 120, 410],
                     [200, 290, 230, 390], [300, 600, 360, 760]], float)  # fmt: skip
    assert tr.added_box(xyxy, 500.0, 405.0) == (485.0, 305.0, 515.0, 405.0)  # 30 x 100
    assert tr.added_box(np.zeros((0, 4)), 10.0, 80.0) == (-2.5, 10.0, 22.5, 80.0)


def test_an_added_player_is_a_box_like_any_other() -> None:
    s = tr.ReviewSession.start(_prelabels(), None)
    b = s.add(200.0, 56.0, 40.0, 30.0)
    assert b == tr.ADDED_BOX_ID0 and s.box_at(200.0, 50.0) == b
    assert s.states[s.key].labels[b] == "A"
    assert s.cycle(b) == "B"
    assert s.add(260.0, 56.0, 45.0, 30.0) == tr.ADDED_BOX_ID0 + 1
    # sticky: the last added player's label now
    assert s.states[s.key].labels[tr.ADDED_BOX_ID0 + 1] == "B"


def test_removing_an_added_player_removes_its_label() -> None:
    s = tr.ReviewSession.start(_prelabels(), None)
    b = s.add(200.0, 56.0, 40.0, 30.0)
    assert not s.remove(0) and s.remove(b)
    assert b not in s.states[s.key].labels and not s.states[s.key].added
    assert s.states[s.key].changes[-1] == {"box": b, "from": "A", "to": None, "via": "remove"}


def test_additions_survive_save_and_resume_and_old_files_still_load() -> None:
    s = tr.ReviewSession.start(_prelabels(), None)
    b = s.add(200.0, 56.0, 40.0, 30.0)
    saved = json.loads(json.dumps(s.to_json()))
    again = tr.ReviewSession.start(_prelabels(), saved)
    assert again.states[("1st", 100)].added[b].x_m == 40.0
    assert again.states[("1st", 100)].labels[b] == "A"
    old = tr.ReviewSession.start(_prelabels(), None).to_json()
    for v in old["frames"].values():
        v.pop("added", None)
    assert tr.ReviewSession.start(_prelabels(), old).states[("1st", 100)].added == {}


def test_a_recheck_reopens_one_kind_and_times_it_apart() -> None:
    pre = pd.concat(
        [_prelabels(), _prelabels().assign(frame=lambda d: d["frame"] + 200, kind="corner")]
    )
    s = tr.ReviewSession.start(pre, None)
    for k in s.states.values():
        k.confirmed, k.seconds = True, 5.0
    assert s.reopen("corner") == 2 and s.key == ("1st", 300)
    s.shown_at = 0.0
    b = s.add(200.0, 56.0, 40.0, 30.0)
    assert not s.confirm(3.0)
    st = s.states[("1st", 300)]
    assert (st.seconds, st.recheck_seconds, st.reopened) == (5.0, 3.0, False)
    assert st.changes[-1]["recheck"] is True and st.changes[-1]["box"] == b
    again = tr.ReviewSession.start(pre, json.loads(json.dumps(s.to_json())))
    assert again.key == ("1st", 400) and again.states[("1st", 400)].reopened
    assert again.states[("1st", 300)].recheck_seconds == 3.0


def test_stepping_back_to_a_rechecked_frame_stays_in_the_recheck() -> None:
    s = tr.ReviewSession.start(_prelabels(), None)
    for k in s.states.values():
        k.confirmed, k.seconds = True, 5.0
    s.reopen("all")
    s.shown_at = 0.0
    s.confirm(2.0)  # 1st/100 re-checked in 2 s, now on 1st/200
    s.back(3.0)  # back to 1st/100, confirmed again
    s.cycle(0, now=4.0)
    s.tick(4.5)
    st = s.states[("1st", 100)]
    assert (st.seconds, st.recheck_seconds) == (5.0, 3.5)
    assert st.changes[-1] == {"box": 0, "from": "A", "to": "B", "via": "click", "t": 3.0,
                              "recheck": True}  # fmt: skip
    again = tr.ReviewSession.start(_prelabels(), json.loads(json.dumps(s.to_json())))
    assert again.states[("1st", 100)].rechecked
    old = s.to_json()
    for v in old["frames"].values():
        v.pop("rechecked")
    loaded = tr.ReviewSession.start(_prelabels(), old)
    assert loaded.states[("1st", 100)].rechecked  # from its re-check time
    assert loaded.states[("1st", 200)].rechecked  # still reopened
    fresh = tr.ReviewSession.start(_prelabels(), None).to_json()
    for v in fresh["frames"].values():
        v.pop("rechecked")
    assert not tr.ReviewSession.start(_prelabels(), fresh).states[("1st", 100)].rechecked


def test_a_second_recheck_waits_for_the_first() -> None:
    s = tr.ReviewSession.start(_prelabels(), None)
    for k in s.states.values():
        k.confirmed = True
    s.reopen("all")
    with pytest.raises(ValueError, match="finish the open re-check"):
        s.reopen("all")
    with pytest.raises(ValueError, match="free_kick"):
        tr.ReviewSession.start(_prelabels(), None).reopen("penalty")


def test_time_rows_name_additions_and_report_recheck_time() -> None:
    s = tr.ReviewSession.start(_prelabels(), None)
    s.add(200.0, 56.0, 40.0, 30.0)
    for k in s.states.values():
        k.confirmed = True
    s.states[("1st", 200)].recheck_seconds = 7.0
    rows = {r["metric"]: r["value"] for r in tr.time_rows(s.to_json())}
    assert rows["changed_added->A"] == 1.0
    assert rows["recheck_seconds_total"] == 7.0 and rows["recheck_frames"] == 1.0
    plain = tr.ReviewSession.start(_prelabels(), None).to_json()
    assert "recheck_seconds_total" not in {r["metric"] for r in tr.time_rows(plain)}


def _flat(xy: np.ndarray) -> np.ndarray:  # 1 px = 0.1 m, so (200, 56) -> (20, 5.6)
    return np.asarray(xy, float) * 0.1


def test_a_shift_click_adds_only_in_empty_space_on_the_pitch() -> None:
    s = tr.ReviewSession.start(_prelabels(), None)
    assert tr.click(s, (15.0, 30.0), True, _flat, 2.0) is None  # on box 0: cycles it
    assert s.states[s.key].labels[0] == "B" and not s.states[s.key].added
    assert tr.click(s, (200.0, 56.0), False, _flat, 2.0) is None  # plain click: nothing
    assert not s.states[s.key].added
    assert tr.click(s, (200.0, 56.0), True, _flat, 2.0) is None
    [a] = s.states[s.key].added.values()
    assert (a.x_m, a.y_m) == pytest.approx((20.0, 5.6))
    assert tr.click(s, (5000.0, 56.0), True, _flat, 2.0) == "off the pitch: not added"
    assert len(s.states[s.key].added) == 1


def _role_session() -> tr.ReviewSession:
    pre = _prelabels().replace({"label": {"GK_A": "GK"}})
    return tr.ReviewSession.start(pre, None, tr.ROLE_LABELS, {"1st": "A"})


def test_a_label_key_sets_the_label_of_the_box_under_the_pointer() -> None:
    s = _role_session()
    s.shown_at = 10.0
    assert tr.label_key(s, 0, ord("3"), 12.5) is None
    assert s.states[s.key].labels[0] == "GK"
    assert s.states[s.key].changes == [{"box": 0, "from": "A", "to": "GK", "via": "key", "t": 2.5}]
    assert tr.label_key(s, 0, ord("0"), 13.0) is None
    assert tr.label_key(s, 0, ord("4"), 13.0) is None
    assert tr.label_key(s, 0, ord("2"), 13.0) is None
    assert tr.label_key(s, 0, ord("1"), 13.0) is None
    assert [c["to"] for c in s.states[s.key].changes] == ["GK", "other", "referee", "B", "A"]


def test_a_label_key_without_a_box_or_its_label_changes_nothing() -> None:
    s = _role_session()
    assert tr.label_key(s, None, ord("2"), 1.0) == "no box under the pointer"
    step9 = tr.ReviewSession.start(_prelabels(), None)  # GK_A / GK_B, no GK
    assert tr.label_key(step9, 0, ord("3"), 1.0) == "no label GK in this check"
    assert not s.states[s.key].changes and not step9.states[step9.key].changes
    assert tr.label_key(step9, 0, ord("2"), 1.0) is None  # B exists in both sets


def test_a_label_key_to_the_same_label_is_logged_as_no_change() -> None:
    s = _role_session()
    assert tr.label_key(s, 0, ord("1"), 1.0) == "already A"
    assert s.states[s.key].labels[0] == "A"
    [noop] = s.states[s.key].changes
    assert noop["noop"] is True and (noop["from"], noop["to"], noop["via"]) == ("A", "A", "key")
    for k in s.states.values():
        k.confirmed = True
    rows = {r["metric"]: r["value"] for r in tr.time_rows(s.to_json())}
    assert rows["boxes_changed"] == 0.0 and rows["net_changes"] == 0.0
    assert rows["actions"] == 1.0 and rows["noop_keys"] == 1.0


def test_a_label_key_on_an_added_player_sets_the_next_addition_label() -> None:
    s = _role_session()
    b = s.add(200.0, 56.0, 40.0, 30.0)
    assert tr.label_key(s, b, ord("2"), 1.0) is None
    assert s.states[s.key].labels[s.add(260.0, 56.0, 45.0, 30.0)] == "B"


def test_changes_carry_how_they_were_made_and_the_frame_time() -> None:
    s = tr.ReviewSession.start(_prelabels(), None)
    s.shown_at = 0.0
    s.cycle(0, now=1.0)
    b = s.add(200.0, 56.0, 40.0, 30.0, now=2.0)
    s.remove(b, now=3.0)
    s.cycle(1)  # no clock: no time
    assert s.states[s.key].changes == [
        {"box": 0, "from": "A", "to": "B", "via": "click", "t": 1.0},
        {"box": b, "from": None, "to": "A", "via": "add", "t": 2.0},
        {"box": b, "from": "A", "to": None, "via": "remove", "t": 3.0},
        {"box": 1, "from": "B", "to": "GK_A", "via": "click"},
    ]
    s.confirm(4.0)  # 4 s on the first frame; its time keeps counting on a later visit
    s.back(5.0)
    s.cycle(0, now=6.0)
    assert s.states[("1st", 100)].changes[-1]["t"] == 5.0


def test_time_rows_count_actions_and_net_changes_per_phase() -> None:
    s = _role_session()
    s.shown_at = 0.0
    for t in (1.0, 2.0, 3.0, 4.0):  # A -> B -> GK -> referee -> other
        s.cycle(0, now=t)
    tr.label_key(s, 1, ord("1"), 6.0)  # B -> A
    for k in s.states.values():
        k.confirmed = True
    first = {r["metric"]: r["value"] for r in tr.time_rows(s.to_json())}
    assert (first["actions"], first["actions_click"], first["actions_key"]) == (5.0, 4.0, 1.0)
    assert first["net_changes"] == 2.0 and first["actions_per_net_change"] == 2.5
    assert first["seconds_to_last_change_median"] == 6.0  # one frame with timed changes
    assert "recheck_actions" not in first
    assert s.reopen("all") == 2
    s.shown_at = 10.0
    tr.label_key(s, 0, ord("1"), 12.0)  # other -> A
    s.cycle(0, now=13.0)  # A -> B
    s.cycle(0, now=14.0)  # B -> GK
    tr.label_key(s, 0, ord("1"), 15.0)  # GK -> A: net, other -> A
    for k in s.states.values():
        k.confirmed, k.reopened = True, False
    rows = {r["metric"]: r["value"] for r in tr.time_rows(s.to_json())}
    assert (rows["actions"], rows["net_changes"]) == (5.0, 2.0)  # first check unchanged
    assert rows["recheck_actions"] == 4.0 and rows["recheck_net_changes"] == 1.0
    assert rows["recheck_actions_per_net_change"] == 4.0
    assert rows["recheck_seconds_to_last_change_median"] == 5.0


def test_time_rows_read_old_change_logs() -> None:
    s = tr.ReviewSession.start(_prelabels(), None)
    s.cycle(0)
    s.add(200.0, 56.0, 40.0, 30.0)
    saved = s.to_json()
    for v in saved["frames"].values():
        v["confirmed"] = True
        for c in v["changes"]:
            c.pop("via", None)
    rows = {r["metric"]: r["value"] for r in tr.time_rows(saved)}
    assert (rows["actions_click"], rows["actions_add"], rows["actions_key"]) == (1.0, 1.0, 0.0)
    assert np.isnan(rows["seconds_to_last_change_median"])
    assert tr.ReviewSession.start(_prelabels(), saved).states[("1st", 100)].labels[0] == "B"


def test_with_labels_appends_added_players_as_rows() -> None:
    pre = _prelabels()
    s = tr.ReviewSession.start(pre, None)
    b = s.add(200.0, 56.0, 40.0, 30.0)
    s.cycle(b)  # A -> B
    saved = s.to_json()
    added = tr.checked_added(saved, pre, player_class=0)
    assert len(added) == 1 and list(added.columns) == [*tr.PRELABEL_COLUMNS, "added"]
    out = tr.with_labels(pre, tr.checked_labels(saved), None, added)
    row = out[out["box"] == b].iloc[0]
    assert (row["label"], row["team"], bool(row["added"]), row["x_m"]) == ("B", 1, True, 40.0)
    assert (row["kind"], row["set_piece"], row["score"], row["y2_px"]) == ("free_kick", "100",
                                                                           1.0, 56.0)  # fmt: skip
    assert not out[out["box"] < b]["added"].any() and len(out) == len(pre) + 1
    assert "added" in tr.with_labels(pre, {}).columns
    assert len(tr.labelled_feet(pre, tr.checked_labels(saved), None, added)) == len(pre) + 1
    assert tr.checked_added(tr.ReviewSession.start(pre, None).to_json(), pre, 0).empty


def test_confirm_skips_frames_confirmed_before() -> None:
    pre = pd.concat([_prelabels(), _prelabels().assign(frame=lambda d: d["frame"] + 200)])
    s = tr.ReviewSession.start(pre, None)
    saved = s.to_json()
    for k in ("1st/100", "1st/300"):
        saved["frames"][k]["confirmed"] = True
    again = tr.ReviewSession.start(pre, saved)
    assert again.key == ("1st", 200)
    assert not again.confirm(1.0) and again.key == ("1st", 400)
    assert again.confirm(2.0)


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


def test_zoom_shows_the_crowd_around_the_pointer_and_clicks_map_back() -> None:
    display = tr.Display(1800, 64, 40)
    (p,) = tr.zoom_layout(4096, 1080, (3010.0, 420.0), display)
    assert (p.x1 - p.x0, p.y1 - p.y0) == (600, 300)
    assert p.scale == 3.0 and p.x0 <= 3010 < p.x1 and p.y0 <= 420 < p.y1
    fx, fy = tr.to_frame([p], round((3010 - p.x0) * p.scale), round((420 - p.y0) * p.scale))
    assert abs(fx - 3010) < 1 and abs(fy - 420) < 1
    (edge,) = tr.zoom_layout(4096, 1080, (4090.0, 5.0), display)
    assert (edge.x1, edge.y0) == (4096, 0)


def test_zoom_at_a_lower_scale_shows_a_larger_part() -> None:
    display = tr.Display(1800, 64, 40)
    (p,) = tr.zoom_layout(4096, 1080, (3010.0, 420.0), display, scale=1.5)
    assert (p.x1 - p.x0, p.y1 - p.y0) == (1200, 600) and p.scale == 1.5


def _corner_rows(half: str, frame: int, kind: str, feet_x_m: list[float]) -> pd.DataFrame:
    n = len(feet_x_m)
    x1 = 700.0 + 25.0 * np.arange(n)
    return pd.DataFrame({
        "half": half, "set_piece": f"01_{kind}", "kind": kind, "frame": frame,
        "box": np.arange(n), "x1_px": x1, "y1_px": 200.0, "x2_px": x1 + 20, "y2_px": 240.0,
        "score": 0.9, "class_id": 0, "x_m": feet_x_m, "y_m": 34.0, "label": "A",
    })  # fmt: skip


def test_corner_focus_frames_the_crowd_in_the_attacked_end() -> None:
    corner = _corner_rows("1st", 100, "corner", [3.0, 8.0, 12.0, 16.0, 19.0, 60.0, 101.0])
    corner.loc[5:, ["x1_px", "x2_px"]] = [[2600.0, 2620.0], [3900.0, 3920.0]]
    free = _corner_rows("1st", 300, "free_kick", [3.0, 8.0, 12.0])
    focus = tr.corner_focus(pd.concat([corner, free]), 20.0, 24.0)
    assert set(focus) == {("1st", 100)}
    assert focus[("1st", 100)] == (700.0, 200.0, 820.0, 240.0)
    taker = _corner_rows("1st", 100, "corner", [1.0, 3.0, 8.0])
    taker.loc[0, ["y_m", "x1_px", "x2_px"]] = [0.5, 90.0, 110.0]
    assert tr.corner_focus(taker, 20.0, 24.0)[("1st", 100)][0] == 725.0
    right = _corner_rows("2nd", 50, "corner", [2.0, 90.0, 95.0, 100.0])
    assert tr.corner_focus(right, 20.0, 24.0)[("2nd", 50)] == (725.0, 200.0, 795.0, 240.0)


def test_focus_layout_fits_the_crowd_and_caps_at_the_zoom() -> None:
    display = tr.Display(1800, 64, 40)
    (small,) = tr.focus_layout(4096, 1080, (800.0, 200.0, 1000.0, 260.0), display)
    assert small.scale == 3.0 and small.x0 <= 760 and small.x1 >= 1040
    (wide,) = tr.focus_layout(4096, 1080, (2900.0, 200.0, 4020.0, 580.0), display)
    assert wide.scale == pytest.approx(1800 / 1200)
    assert (wide.x0, wide.x1) == (2860, 4060) and wide.y0 <= 160 and wide.y1 >= 620


def test_window_sets_the_label_of_the_box_under_the_pointer_by_key(monkeypatch) -> None:
    session = _role_session()
    display = tr.Display(1800, 64, 40)
    callback: list = []
    for name in ("namedWindow", "destroyWindow", "imshow"):
        monkeypatch.setattr(tr.cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(tr.cv2, "setMouseCallback", lambda _w, f: callback.append(f))
    image = np.full((1080, 4096, 3), 90, np.uint8)
    parts = tr.layout(4096, 1080, session.boxes[session.key][0], display)
    part = next(p for p in parts if p.x0 <= 20 <= p.x1 and p.y0 <= 33 <= p.y1)
    # display point of box 0's centre (frame 20, 33), below the status bar
    at = (round((20 - part.x0) * part.scale), round((33 - part.y0) * part.scale) + part.top)

    def keys():
        callback[0](tr.cv2.EVENT_MOUSEMOVE, at[0], at[1] + tr.REVIEW_BAR_PX, 0, None)
        yield ord("2")
        yield ord("2")  # again: no change, logged as a no-op
        callback[0](tr.cv2.EVENT_MOUSEMOVE, 5, 5, 0, None)  # over the status bar
        yield ord("0")  # no box under the pointer: nothing
        yield ord("q")

    it = keys()
    monkeypatch.setattr(tr.cv2, "waitKey", lambda _ms: next(it))
    tr.run_review_window(session, lambda h, f: image, display, lambda s: None, "t")
    st = session.states[("1st", 100)]
    assert st.labels[0] == "B"
    assert [(c["to"], c.get("noop", False)) for c in st.changes] == [("B", False), ("B", True)]
    assert all(c["via"] == "key" and c["t"] >= 0 for c in st.changes)


def test_window_opens_a_corner_on_its_focus_and_z_goes_to_the_overview(monkeypatch) -> None:
    corner = _corner_rows("1st", 100, "corner", [3.0, 8.0, 12.0, 16.0, 19.0])
    free = _corner_rows("1st", 300, "free_kick", [3.0, 8.0, 12.0])
    prelabels = pd.concat([corner, free], ignore_index=True)
    session = tr.ReviewSession.start(prelabels, None)
    display = tr.Display(1800, 64, 40, corner_focus=(20.0, 24.0))
    focus = tr.corner_focus(prelabels, *display.corner_focus)
    keys = iter([-1, ord("z"), -1, 13, -1, ord("z"), -1, ord("q")])
    shown: list[tuple[tuple[str, int], int]] = []
    for name in ("namedWindow", "setMouseCallback", "destroyWindow"):
        monkeypatch.setattr(tr.cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(
        tr.cv2,
        "imshow",
        lambda _w, img: shown.append((session.key, img.shape[0] - tr.REVIEW_BAR_PX)),
    )
    monkeypatch.setattr(tr.cv2, "waitKey", lambda _ms: next(keys))
    image = np.full((1080, 4096, 3), 90, np.uint8)
    tr.run_review_window(session, lambda h, f: image, display, lambda s: None, "t", focus)

    def overview(key: tuple[str, int]) -> int:
        parts = tr.layout(4096, 1080, session.boxes[key][0], display)
        return sum(round((p.y1 - p.y0) * p.scale) + 4 for p in parts) - 4

    corner_key, free_key = ("1st", 100), ("1st", 300)
    assert shown[:2] == [(corner_key, 900)] * 2  # the corner opens on its focus
    assert shown[2:4] == [(corner_key, overview(corner_key))] * 2  # z: the overview
    assert shown[4:] == [(free_key, overview(free_key))] * 4  # z without a pointer: stays


def test_draw_keeps_box_lines_thin_when_zoomed() -> None:
    session = tr.ReviewSession.start(_prelabels(), None)
    xyxy = session.boxes[session.key][0]
    image = np.full((1080, 4096, 3), 90, np.uint8)
    (p,) = tr.zoom_layout(4096, 1080, tuple(xyxy[0, :2]), tr.Display(1800, 64, 40))
    out = tr.draw(image, session, [p], "t")
    assert out.shape == (tr.REVIEW_BAR_PX + 900, 1800, 3)
    body = out[tr.REVIEW_BAR_PX :]
    x = round((xyxy[0, 0] - p.x0) * p.scale)
    y = round((xyxy[0, 1] + xyxy[0, 3]) / 2 - p.y0) * 3
    coloured = np.any(body[y, x - 6 : x + 7] != 90, axis=1)
    assert 1 <= coloured.sum() <= 3
    hovered = tr.draw(image, session, [p], "t", hover=0)[tr.REVIEW_BAR_PX :]
    assert (hovered[y, x - 3] == 255).all() and not (body[y, x - 3] == 255).all()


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


def test_step_9b_configs_differ_from_step_9_in_labels_scoring_and_match() -> None:
    old = yaml.safe_load((ROOT / "configs/setpiece_team_check_128057.yaml").read_text())
    for match in ("118578", "118577"):
        c = _cfg(match)
        assert (c.label_set, c.match_by, c.image_max_px) == ("role", "image", 25.0)
        assert c.labels == ("A", "B", "GK", "referee", "other")
        assert c.pass_rule == _cfg("128057").pass_rule
        new = yaml.safe_load((ROOT / f"configs/setpiece_team_check_{match}.yaml").read_text())
        a, b = dict(new["team_review"]), dict(old["team_review"])
        for k in ("match", "match_dir", "halves", "events", "calibration", "clicks", "out_dir",
                  "labels"):  # fmt: skip
            a.pop(k, None), b.pop(k, None)
        assert a == b
    assert _cfg("128057").label_set == "team" and _cfg("128057").match_by == "pitch"


def test_role_gk_takes_the_team_defending_its_goal() -> None:
    pre = _prelabels()
    pre.loc[pre["box"] == 2, "label"] = "GK"
    pre.loc[(pre["box"] == 2) & (pre["frame"] == 100), "x_m"] = 10.0
    got = tr.with_labels(pre, {}, {"1st": "B"})
    gk = got[got["label"] == "GK"].sort_values("frame")
    assert gk["team"].tolist() == [1, 0]  # left goal -> B; right goal -> A
    with pytest.raises(ValueError, match="left goal"):
        tr.with_labels(pre, {}, None)


def test_session_with_role_labels_toggles_the_left_goal_and_saves_it() -> None:
    pre = _prelabels()
    pre.loc[pre["box"] == 2, "label"] = "GK"
    s = tr.ReviewSession.start(pre, None, tr.ROLE_LABELS, {"1st": "A"})
    assert s.cycle(1) == "GK" and s.cycle(1) == "referee"
    assert s.toggle_left() == "B"
    again = tr.ReviewSession.start(pre, s.to_json(), tr.ROLE_LABELS, {"1st": "A"})
    assert again.left == {"1st": "B"} and again.labels == tr.ROLE_LABELS


def test_image_pairs_and_scores_on_a_synthetic_frame() -> None:
    boxes = pd.DataFrame({
        "half": "1st", "frame": 1, "box": [0, 1, 2, 3],
        "x1_px": [0.0, 100, 200, 300], "x2_px": [20.0, 120, 220, 320],
        "y1_px": 0.0, "y2_px": 50.0,
        "label": ["A", "B", "GK", "other"], "team": [0, 1, 0, -1],
    })  # fmt: skip
    gsr = pd.DataFrame({
        "half": "1st", "frame": 1, "track_id": [1, 2, 3, 4],
        "role": ["player", "player", "goalkeeper", "player"],
        "side": ["left", "right", "left", "right"],
        "fx": [10.0, 112, 210, 900], "fy": [50.0, 48, 52, 50],
    })  # fmt: skip
    pairs = tr.image_pairs(boxes, gsr, 25)
    assert sorted(pairs["box"]) == [0, 1, 2]
    got = {r["metric"]: r["value"] for r in tr.image_score_rows(pairs, "x")}
    assert got["purity_player"] == 1.0 and got["purity_goalkeeper"] == 1.0
    assert got["goalkeeper_recall"] == 1.0 and got["goalkeeper_precision"] == 1.0


def test_image_pass_rows_need_every_value() -> None:
    rule = {"seconds_median_max": 20.0, "purity_min": 0.98, "pc_grid_above_gsr_max": 0.01}
    good = [
        {"check": "time", "variant": "checked", "metric": "seconds_median", "value": 10.0},
        {"check": "pitch_control", "variant": "checked", "metric": "pc_mae_grid_median",
         "value": 0.1},
        {"check": "pitch_control", "variant": "gsr_teams", "metric": "pc_mae_grid_median",
         "value": 0.1},
    ] + [{"check": "image", "variant": "checked", "metric": m, "value": 1.0}
         for m in ("purity_player", "purity_goalkeeper", "goalkeeper_recall",
                   "goalkeeper_precision")]  # fmt: skip
    assert {r["metric"]: r["value"] for r in tr.image_pass_rows(good, rule)}["met"] == 1.0
    good[-1]["value"] = 0.9
    assert {r["metric"]: r["value"] for r in tr.image_pass_rows(good, rule)}["met"] == 0.0


def test_corners_from_the_ball_need_every_half_s_ball_file() -> None:
    raw = yaml.safe_load((ROOT / "configs/setpiece_team_check_118578_corners.yaml").read_text())
    cfg = tr.TeamReviewConfig.from_dict("setpiece_team_check_118578_corners", raw)
    assert cfg.kinds == ("corner",) and cfg.corners_file is None
    assert all(isinstance(cfg.corners(h), tr.BallCorners) for h in cfg.halves)
    assert cfg.corners(cfg.halves[0]).flag_m == 2.0
    assert cfg.display.corner_focus == (20.0, 24.0)
    del raw["team_review"]["halves"][1]["ball"]
    with pytest.raises(ValueError, match="ball file"):
        tr.TeamReviewConfig.from_dict("x", raw)
    raw["team_review"]["corners"]["file"] = "raw/eight.json"
    with pytest.raises(ValueError, match="either file or from_ball"):
        tr.TeamReviewConfig.from_dict("x", raw)


def _taker_rows(frame: int, taker: tuple[float, float, int], crowd_x: float) -> pd.DataFrame:
    """A corner frame: the taker (x, y, cluster) and a crowd of both clusters at ``crowd_x``."""
    xs = [taker[0], crowd_x, crowd_x + 1, crowd_x + 2, crowd_x + 3]
    ys = [taker[1], 30.0, 32.0, 36.0, 38.0]
    return pd.DataFrame({"frame": frame, "kind": "corner", "x_m": xs, "y_m": ys,
                         "team": [taker[2], 0, 1, 0, 1]})  # fmt: skip


def test_corner_takers_say_who_defends_each_goal() -> None:
    rows = pd.concat([
        _taker_rows(10, (0.5, 0.4, 0), 4.0),  # cluster 0 takes at the left goal
        _taker_rows(20, (0.3, 67.5, 0), 5.0),  # again, from the other flag
        _taker_rows(30, (104.6, 0.8, 1), 100.0),  # cluster 1 takes at the right goal
    ])  # fmt: skip
    vote = tr.taker_sides(rows, max_m=3.0)
    assert vote["defender"] == {0: 1, 1: 0} and vote["corners"] == 3 and vote["share"] == 1.0
    # a box farther than max_m from every flag is no taker; free kicks do not vote
    far = _taker_rows(40, (6.0, 6.0, 1), 4.0)
    free = _taker_rows(50, (0.5, 0.5, 1), 4.0).assign(kind="free_kick")
    assert tr.taker_sides(pd.concat([far, free]), max_m=3.0)["defender"] == {}
    # a tie leaves the side to the other vote
    tie = pd.concat([_taker_rows(10, (0.5, 0.4, 0), 4.0), _taker_rows(20, (0.5, 0.4, 1), 4.0)])
    assert tr.taker_sides(tie, max_m=3.0)["defender"] == {}
    # an unknown cluster at the flag does not vote
    unknown = _taker_rows(10, (0.5, 0.4, -1), 4.0)
    assert tr.taker_sides(unknown, max_m=3.0)["defender"] == {}


def test_configs_with_corners_take_the_side_from_the_takers() -> None:
    for name in (
        "setpiece_team_check_118578_corners",
        "setpiece_team_check_118578_club",
        "setpiece_team_check_132877_zoom",
    ):
        raw = yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text())
        assert tr.TeamReviewConfig.from_dict(name, raw).side_from_takers_m == 3.0
    assert _cfg("118578").side_from_takers_m is None  # step 9b as measured


def test_half_defender_prefers_the_takers_and_falls_back_without_corners() -> None:
    # A corner at the left goal taken by cluster 0 (the taker is nearest the goal line),
    # and a free kick where cluster 1 stands nearest each goal line.
    corner = _taker_rows(10, (0.5, 0.4, 0), 4.0)
    free = pd.DataFrame({"frame": 20, "kind": "free_kick", "x_m": [2.0, 30.0, 70.0, 103.0],
                         "y_m": 34.0, "team": [1, 0, 1, 0]})  # fmt: skip
    rows = pd.concat([corner, free])
    defender, source = tr.half_defender(rows, 3.0)
    assert defender == {0: 1, 1: 0} and source["by"] == "corner takers"
    old, old_source = tr.half_defender(rows, None)  # the goal-line vote over all frames
    assert old_source == {"by": "goal-line vote", "frames": 2}
    no_taker = pd.concat([_taker_rows(10, (8.0, 8.0, 0), 4.0), free])
    fallback, fb_source = tr.half_defender(no_taker, 3.0)
    assert fb_source == {"by": "goal-line vote", "frames": 1}  # the corner left out
    assert fallback == {0: 1, 1: 0}


def _crowd() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Four player boxes; GSR's feet sit 20 px right and 28 px up of them, and next to the
    third box stands a GSR player of the other side (two players, one box)."""
    boxes = pd.DataFrame({
        "half": "1st", "frame": 1, "box": [0, 1, 2, 3],
        "x1_px": [0.0, 100, 200, 300], "x2_px": [20.0, 120, 220, 320],
        "y1_px": 0.0, "y2_px": 50.0,
        "label": ["A", "B", "A", "B"], "team": [0, 1, 0, 1],
    })  # fmt: skip
    gsr = pd.DataFrame({
        "half": "1st", "frame": 1, "track_id": [1, 2, 3, 4, 5],
        "role": "player", "side": ["left", "right", "right", "right", "left"],
        "fx": [30.0, 130, 230, 330, 240], "fy": [22.0, 22, 22, 22, 24],
    })  # fmt: skip
    return boxes, gsr


def test_align_gsr_removes_a_frame_s_common_offset() -> None:
    boxes, gsr = _crowd()
    assert tr.image_pairs(boxes, gsr, 25).empty  # 34 px apart: nothing matches
    aligned = tr.align_gsr(boxes, gsr)
    assert aligned["fx"].iloc[0] == pytest.approx(10.0) and aligned["fy"].iloc[0] == 50.0
    assert len(tr.image_pairs(boxes, aligned, 25)) == 4


def test_a_box_with_both_sides_at_its_foot_is_ambiguous() -> None:
    boxes, gsr = _crowd()
    pairs = tr.image_pairs(boxes, tr.align_gsr(boxes, gsr), 25)
    assert pairs.set_index("box")["ambiguous"].to_dict() == {0: False, 1: False, 2: True, 3: False}
    got = {r["metric"]: r["value"] for r in tr.image_score_rows(pairs, "x")}
    # box 2 (A) is paired with GSR's right player behind the left one: wrong on all pairs,
    # left out of the clear ones
    assert got["purity_player"] == 0.75 and got["purity_player_clear"] == 1.0
    assert got["ambiguous_share"] == 0.25


def test_image_align_is_a_score_setting() -> None:
    raw = yaml.safe_load((ROOT / "configs/setpiece_team_check_118578_corners.yaml").read_text())
    assert tr.TeamReviewConfig.from_dict("c", raw).image_align == "frame_median"
    assert _cfg("118578").image_align is None
    raw["score"]["image_align"] = "affine"
    with pytest.raises(ValueError, match="image_align"):
        tr.TeamReviewConfig.from_dict("c", raw)


def test_align_gsr_keeps_halves_apart_when_their_index_repeats() -> None:
    boxes, gsr = _crowd()
    # the 2nd half: everyone 1000 px further right, GSR without an offset
    second_boxes = boxes.assign(half="2nd", x1_px=boxes["x1_px"] + 1000,
                                x2_px=boxes["x2_px"] + 1000)  # fmt: skip
    second = gsr.assign(half="2nd", fx=gsr["fx"] + 980, fy=gsr["fy"] + 28)
    both_boxes = pd.concat([boxes, second_boxes], ignore_index=True)
    aligned = tr.align_gsr(both_boxes, pd.concat([gsr, second]))  # index 0..4 twice
    first, other = aligned[aligned["half"] == "1st"], aligned[aligned["half"] == "2nd"]
    assert first["fx"].tolist() == [10.0, 110, 210, 310, 220]
    assert other["fx"].tolist() == [1010.0, 1110, 1210, 1310, 1220]


# W1: kick-frame refinement -----------------------------------------------------------


def _kicks_csv(path: Path) -> Path:
    path.write_text(
        "half,time,kind,attacks\n"
        "1st,00:02,free_kick,left\n"  # frame 51 at 25 fps
        "1st,00:01,corner,right\n"  # frame 26
        "2nd,00:01,free_kick,right\n"
    )
    return path


def _kick_session(tmp_path: Path, saved: dict | None = None) -> tr.KickSession:
    csv = _kicks_csv(tmp_path / "kicks.csv")
    kinds = ("free_kick", "corner")
    kicks = [k for h in ("1st", "2nd") for k in tr.typed_kicks(csv, h, 25.0, kinds)]
    return tr.KickSession.start(kicks, 25.0, {"1st": 1000, "2nd": 40}, saved, window_s=1.0)


def test_typed_kicks_keep_the_time_as_typed_and_number_in_time_order(tmp_path: Path) -> None:
    csv = _kicks_csv(tmp_path / "kicks.csv")
    got = tr.typed_kicks(csv, "1st", 25.0, ("free_kick", "corner"))
    assert [(k.key, k.time, k.frame, k.attacks) for k in got] == [
        ("1st/01_corner", "00:01", 26, "right"),
        ("1st/02_free_kick", "00:02", 51, "left"),
    ]


def test_the_analyst_steps_inside_the_window_and_locks_the_kick_frame(tmp_path: Path) -> None:
    s = _kick_session(tmp_path)
    assert s.kick.key == "1st/01_corner" and s.frame == 26
    assert s.window == range(1, 52)  # 25 frames either side, cut at frame 1
    s.step(1)
    s.step(10)
    assert s.frame == 37 and s.offset_s == pytest.approx(11 / 25)
    s.step(-100)
    assert s.frame == 1  # not before the window
    s.to_typed()
    s.step(7)
    assert s.lock() is False
    assert s.kick.key == "1st/02_free_kick"  # on to the next kick not locked
    s.back()
    s.step(1)
    assert "1st/01_corner" not in s.locked  # a step unlocks; Enter locks again
    s.lock()
    s.lock()
    s.step(100)
    assert s.frame == 40  # the window ends with the 2nd half's video (40 frames)
    assert s.lock() is True and s.done
    saved = s.to_json()["kicks"]
    assert saved["1st/01_corner"] == {
        "half": "1st", "set_piece": "01_corner", "kind": "corner", "time": "00:01",
        "typed_frame": 26, "frame": 34, "offset_s": 0.32, "locked": True,
    }  # fmt: skip


def test_a_saved_session_resumes_and_a_changed_typed_time_starts_over(tmp_path: Path) -> None:
    s = _kick_session(tmp_path)
    s.step(3)
    s.lock()
    saved = s.to_json()
    again = _kick_session(tmp_path, saved)
    assert again.frames["1st/01_corner"] == 29 and again.locked == {"1st/01_corner"}
    assert again.kick.key == "1st/02_free_kick"  # the first kick not locked
    saved["kicks"]["1st/01_corner"]["typed_frame"] = 99  # the CSV said another time then
    assert _kick_session(tmp_path, saved).locked == set()


def test_a_typed_time_beyond_the_video_is_refused(tmp_path: Path) -> None:
    csv = _kicks_csv(tmp_path / "kicks.csv")
    kicks = tr.typed_kicks(csv, "1st", 25.0, ("free_kick", "corner"))
    with pytest.raises(ValueError, match="beyond the video"):
        tr.KickSession.start(kicks, 25.0, {"1st": 30})
    with pytest.raises(ValueError, match="no kick"):
        tr.KickSession.start([], 25.0, {})


def test_read_kicks_takes_the_locked_frames_and_refuses_unlocked_or_stale_ones(
    tmp_path: Path,
) -> None:
    s = _kick_session(tmp_path)
    s.step(5)  # 1st/01_corner: 26 -> 31
    s.lock()
    s.step(-2)  # 1st/02_free_kick: 51 -> 49
    s.lock()
    csv = tmp_path / "kicks.csv"
    kinds = ("free_kick", "corner")
    got = tr.read_kicks(csv, "1st", 25.0, kinds, s.to_json())
    assert [(sp.set_piece, sp.frame) for sp, _ in got] == [("01_corner", 31), ("02_free_kick", 49)]
    assert [sp.frame for sp, _ in tr.read_kicks(csv, "1st", 25.0, kinds)] == [26, 51]  # typed
    with pytest.raises(ValueError, match="no locked frame"):
        tr.read_kicks(csv, "2nd", 25.0, kinds, s.to_json())  # 2nd half not locked
    stale = s.to_json()
    stale["kicks"]["1st/01_corner"]["typed_frame"] = 20
    with pytest.raises(ValueError, match="lock it again"):
        tr.read_kicks(csv, "1st", 25.0, kinds, stale)


def test_the_kick_frames_file_needs_kicks_and_lies_under_data() -> None:
    raw = yaml.safe_load((ROOT / "configs/setpiece_team_check_118578_club.yaml").read_text())
    raw["team_review"]["kick_frames"] = "data/clicks/kicks_118578.json"
    cfg = tr.TeamReviewConfig.from_dict("x", raw)
    assert cfg.kick_frames == Path("data/clicks/kicks_118578.json")
    raw["team_review"]["kick_frames"] = "outputs/kicks.json"
    with pytest.raises(ValueError, match="under data"):
        tr.TeamReviewConfig.from_dict("x", raw)
    st = yaml.safe_load((ROOT / "configs/setpiece_team_check_118578.yaml").read_text())
    st["team_review"]["kick_frames"] = "data/clicks/kicks.json"
    with pytest.raises(ValueError, match="set kicks too"):
        tr.TeamReviewConfig.from_dict("x", st)


def _numbered_video(path: Path, n_frames: int) -> None:
    """Frame f (1-based) has brightness 4 * f + 6; four levels apart survive MJPG and a
    JPEG round trip (see tests/test_soccertrack_labels.py)."""
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (32, 24))
    assert writer.isOpened()
    for f in range(1, n_frames + 1):
        writer.write(np.full((24, 32, 3), 4 * f + 6, dtype=np.uint8))
    writer.release()


def _frame_number(image: np.ndarray) -> int:
    import cv2

    luma = float(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).mean())
    return round((luma - 6) / 4)


def test_kick_frames_are_the_exact_frames_forward_and_back(tmp_path: Path) -> None:
    video = tmp_path / "half.avi"
    _numbered_video(video, 40)
    reader = tr.KickFrames({"1st": video})
    try:
        assert _frame_number(reader.image("1st", range(10, 16), 12)) == 12
        assert _frame_number(reader.image("1st", range(10, 16), 15)) == 15  # held window
        assert _frame_number(reader.image("1st", range(30, 36), 30)) == 30  # read on
        assert _frame_number(reader.image("1st", range(2, 8), 2)) == 2  # opened again
        with pytest.raises(ValueError, match="ends before"):
            reader.image("1st", range(38, 44), 38)
    finally:
        reader.close()


def test_keeper_sides_reads_the_left_defender_from_the_checked_keepers() -> None:
    labelled = pd.DataFrame(
        {"half": ["1st", "1st", "1st", "2nd", "2nd", "2nd"],
         "label": ["GK_A", "GK_B", "A", "GK_A", "GK_B", "GK_B"],
         "x_m": [3.0, 101.0, 2.0, 99.0, 4.0, 60.0]}
    )  # fmt: skip
    # 1st: A's keeper in the left goal; 2nd: B's keeper in the left goal (2 votes to 1)
    assert tr.keeper_sides(labelled) == {"1st": "A", "2nd": "B"}


def test_keeper_sides_leaves_out_a_half_without_keepers_or_with_a_tie() -> None:
    labelled = pd.DataFrame(
        {"half": ["1st", "2nd", "2nd"], "label": ["A", "GK_A", "GK_B"],
         "x_m": [3.0, 3.0, 4.0]}
    )  # fmt: skip
    assert tr.keeper_sides(labelled) == {}
