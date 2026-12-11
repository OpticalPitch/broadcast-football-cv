"""Roadmap B5: the pilot report from the analyst's checked teams."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv.pilot_report import (
    ATTACK,
    DEFENCE,
    PilotReportConfig,
    analyse_kick,
    attacks_from_event,
    clip_box,
    drop_duplicates,
    kick_objects,
    taking_team,
)
from bfcv.pitch_control import PitchControlConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
PC = PitchControlConfig("gsr", 60, 40, 5.0, 0.7, 0.45)


def _labelled() -> pd.DataFrame:
    """A kick frame: team A (0) attacks the right goal with three in the box, team B (1)
    defends with four in the box and its goalkeeper, a referee, and a part box on one
    B player."""
    rows = [
        # team, keeper, x_m, y_m, box
        (0, False, 95.0, 30.0, (100, 100, 120, 160)),
        (0, False, 94.0, 38.0, (200, 100, 220, 160)),
        (0, False, 100.0, 34.0, (300, 100, 320, 160)),  # in the six-yard box
        (0, False, 70.0, 34.0, (400, 100, 420, 160)),
        (1, False, 95.5, 31.0, (500, 100, 520, 160)),  # marks the first attacker (1.1 m)
        (1, False, 94.5, 39.0, (600, 100, 620, 160)),  # marks the second (1.1 m)
        (1, False, 101.0, 30.0, (700, 100, 720, 160)),
        (1, False, 90.0, 34.0, (800, 100, 820, 160)),
        (1, True, 104.0, 34.0, (900, 100, 920, 160)),
        (1, False, 90.0, 34.1, (802, 105, 818, 150)),  # a part box inside the one above
        (-1, False, 60.0, 20.0, (1000, 100, 1020, 160)),  # referee
    ]
    out = []
    for i, (team, keeper, x, y, (x1, y1, x2, y2)) in enumerate(rows):
        out.append({"box": i, "team": team, "keeper": keeper, "x_m": x, "y_m": y,
                    "x1_px": float(x1), "y1_px": float(y1), "x2_px": float(x2),
                    "y2_px": float(y2), "score": 0.9 - 0.5 * (i == 9)})  # fmt: skip
    return pd.DataFrame(out)


def test_the_taking_team_follows_the_attacked_goal_and_the_left_defender() -> None:
    assert taking_team("right", "A") == "A" and taking_team("left", "A") == "B"
    assert taking_team("left", "B") == "A"
    assert attacks_from_event("left") == "right" and attacks_from_event("right") == "left"
    with pytest.raises(ValueError):
        taking_team("up", "A")


def test_a_part_box_of_the_same_team_is_dropped_but_not_a_close_opponent() -> None:
    kept = drop_duplicates(_labelled(), 0.5)
    assert 9 not in set(kept["box"]) and 10 not in set(kept["box"])  # part box, referee
    assert len(kept) == 9
    # Two players of different teams in the same spot are both kept.
    two = _labelled().iloc[[0, 4]].copy()
    two.loc[two.index[1], ["x1_px", "x2_px"]] = [100.0, 120.0]
    assert len(drop_duplicates(two, 0.5)) == 2


def test_with_a_cap_only_a_team_over_it_loses_boxes_and_only_down_to_it() -> None:
    # Team B has four field players and a part box: five field boxes.
    assert len(drop_duplicates(_labelled(), 0.5, max_field=5)) == 10  # not over: all kept
    kept = drop_duplicates(_labelled(), 0.5, max_field=4)
    assert 9 not in set(kept["box"]) and len(kept) == 9
    # Two B players behind one another overlap like a part box; under the cap both stay.
    behind = _labelled()
    behind.loc[behind["box"] == 9, ["x1_px", "y1_px", "x2_px", "y2_px"]] = [804, 100, 824, 160]
    assert 9 in set(drop_duplicates(behind, 0.5, max_field=5)["box"])
    assert 9 not in set(drop_duplicates(behind, 0.5)["box"])


def test_the_kick_is_analysed_from_the_taking_sides_view() -> None:
    objects = kick_objects(drop_duplicates(_labelled(), 0.5), "A")
    assert (objects["side"] == ATTACK).sum() == 4 and (objects["side"] == DEFENCE).sum() == 5
    assert (objects["role"] == "goalkeeper").sum() == 1
    a = analyse_kick(objects, "right", PC, 0.5, (0.5, 0.8), 2.0)
    assert (a.shape.attackers_box, a.shape.defenders_box) == (3, 4)
    assert (a.shape.attackers_six, a.shape.defenders_six) == (1, 1)
    assert a.shape.attackers_marked == 2 and len(a.marks) == 2
    assert 0 < a.box_control < 1
    assert [round(lo, 1) for lo, _, _ in a.bands] == [0.5, 0.8]
    # The still's frame: the attacked goal line at v = 0.
    keeper = a.players[a.players["role"] == "goalkeeper"].iloc[0]
    assert keeper["v"] == pytest.approx(1.0)


def test_the_clip_crop_holds_the_players_at_16_by_9_inside_the_frame() -> None:
    boxes = np.array([[1000.0, 300.0, 1100.0, 400.0], [1500.0, 320.0, 1600.0, 420.0]])
    x1, y1, x2, y2 = clip_box(boxes, (4000, 1200), 50)
    assert x1 <= 950 and x2 >= 1650 and y1 <= 250 and y2 >= 470
    assert (x2 - x1) / (y2 - y1) == pytest.approx(16 / 9, rel=0.02)
    assert clip_box(np.zeros((0, 4)), (640, 360), 10) == (0, 0, 640, 360)
    assert clip_box(boxes, (1700, 430), 50)[3] <= 430


def test_render_redraws_the_report_from_its_document_without_chrome(tmp_path: Path, capsys) -> None:
    import json

    from test_render_report import parts as parts_fixture

    from bfcv import pilot_runs
    from bfcv.render.report import build_report_doc, doc_to_json

    table, analyses, after = parts_fixture.__wrapped__()
    doc = build_report_doc("Report", "Match x", "note", table, analyses, after, None)
    (tmp_path / "report_doc.json").write_text(json.dumps(doc_to_json(doc)))
    assert pilot_runs.render_report_files(tmp_path, None) == 0
    assert (tmp_path / "report.html").is_file() and (tmp_path / "report_print.html").is_file()
    assert not (tmp_path / "report.pdf").exists()
    out = capsys.readouterr().out
    assert "PDF skipped" in out and "print check: skipped (no Chrome)" in out


def _report_doc(tmp_path: Path) -> None:
    import json

    from test_render_report import parts as parts_fixture

    from bfcv.render.report import build_report_doc, doc_to_json

    table, analyses, after = parts_fixture.__wrapped__()
    doc = build_report_doc("Report", "Match x", "note", table, analyses, after, None)
    (tmp_path / "report_doc.json").write_text(json.dumps(doc_to_json(doc)))


def test_an_overflowing_report_page_fails_and_leaves_no_pdf(tmp_path: Path, monkeypatch) -> None:
    from bfcv.pilot import PilotError
    from bfcv.pilot import report as rep
    from bfcv.render import pdf

    (tmp_path / "report_print.html").write_text("<html></html>")
    (tmp_path / "report.pdf").write_bytes(b"%PDF stale")
    cut = [pdf.Overflow(2, "div.clip", "x", 12.0, 0.0)]
    monkeypatch.setattr(pdf, "find_overflow", lambda html, chrome: cut)
    with pytest.raises(PilotError, match="page 2: div.clip"):
        rep.print_report_pdf(tmp_path, Path("/x/chrome"))
    assert not (tmp_path / "report.pdf").exists()
    assert (tmp_path / "report_print.html").exists()


def test_a_report_that_fits_says_its_print_check_passed(tmp_path: Path, monkeypatch) -> None:
    from bfcv.pilot import report as rep
    from bfcv.render import pdf

    (tmp_path / "report_print.html").write_text("<html></html>")
    monkeypatch.setattr(pdf, "find_overflow", lambda html, chrome: [])
    monkeypatch.setattr(pdf, "print_pdf", lambda html, out, chrome: False)
    assert rep.print_report_pdf(tmp_path, Path("/x/chrome"))[1] == "ok"
    monkeypatch.setattr(pdf, "find_overflow", lambda html, chrome: None)
    assert rep.print_report_pdf(tmp_path, Path("/x/chrome"))[1] == "skipped (Chrome failed)"
    assert rep.print_report_pdf(tmp_path, None)[1] == "skipped (no Chrome)"


def test_many_overflows_are_listed_up_to_ten(tmp_path: Path, monkeypatch) -> None:
    from bfcv.pilot import PilotError
    from bfcv.pilot import report as rep
    from bfcv.render import pdf

    (tmp_path / "report_print.html").write_text("<html></html>")
    cut = [pdf.Overflow(i, "tr", "row", 1.0, 0.0) for i in range(1, 13)]
    monkeypatch.setattr(pdf, "find_overflow", lambda html, chrome: cut)
    with pytest.raises(PilotError, match=r"page 10: .*\.\.\. and 2 more") as e:
        rep.print_report_pdf(tmp_path, Path("/x/chrome"))
    assert "page 11" not in str(e.value)


def test_render_fails_on_overflow(tmp_path: Path, monkeypatch, capsys) -> None:
    from bfcv import pilot_runs
    from bfcv.render import pdf

    _report_doc(tmp_path)
    cut = [pdf.Overflow(1, "table", "t", 3.0, 0.0)]
    monkeypatch.setattr(pdf, "find_overflow", lambda html, chrome: cut)
    assert pilot_runs.render_report_files(tmp_path, Path("/x/chrome")) == 1
    assert "page 1: table" in capsys.readouterr().err


def test_the_shipped_config_reads_and_refuses_what_it_cannot_make() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "setpiece_report_118578.yaml").read_text())
    cfg = PilotReportConfig.from_dict("setpiece_report_118578", raw)
    assert cfg.attacks == "events" and cfg.clips is not None and cfg.show_frames  # owner, B8
    for key, value, message in (
        ("levels", [0.4], "levels"),
        ("duplicate_overlap", 0, "duplicate_overlap"),
        ("title", " ", "title"),
    ):
        bad = yaml.safe_load((REPO_ROOT / "configs" / "setpiece_report_118578.yaml").read_text())
        bad["pilot_report"][key] = value
        with pytest.raises(ValueError, match=message):
            PilotReportConfig.from_dict("x", bad)
    bad = yaml.safe_load((REPO_ROOT / "configs" / "setpiece_report_118578.yaml").read_text())
    bad["pilot_report"]["clips"]["width_px"] = 641
    with pytest.raises(ValueError, match="width_px"):
        PilotReportConfig.from_dict("x", bad)


def test_kick_times_become_set_pieces_of_their_half_in_time_order(tmp_path: Path) -> None:
    from bfcv.team_review import read_kicks

    path = tmp_path / "kicks.csv"
    path.write_text(
        "half,time,kind,attacks\n"
        "1st,12:36,corner,left\n"
        "1st,04:06.12,free_kick,right\n"
        "2nd,00:10,free_kick,left\n"
    )
    got = read_kicks(path, "1st", 25.0, ("free_kick", "corner"))
    assert [(sp.set_piece, sp.frame, a) for sp, a in got] == [
        ("01_free_kick", 6154, "right"),  # 246.12 s at 25 fps, frame 1-based
        ("02_corner", 18901, "left"),
    ]
    assert len(read_kicks(path, "2nd", 25.0, ("free_kick",))) == 1
    with pytest.raises(ValueError, match="not allowed"):
        read_kicks(path, "1st", 25.0, ("free_kick",))  # a corner, not asked for
    path.write_text("half,time,kind\n1st,00:10,free_kick\n")
    with pytest.raises(ValueError, match="attacks"):
        read_kicks(path, "1st", 25.0, ("free_kick",))
    path.write_text("half,time,kind,attacks\n1st,ten,free_kick,left\n")
    with pytest.raises(ValueError, match="mm:ss"):
        read_kicks(path, "1st", 25.0, ("free_kick",))


def test_a_clubs_review_takes_kick_times_and_clicked_marks_in_place_of_the_dataset() -> None:
    from bfcv.team_review import TeamReviewConfig

    raw = yaml.safe_load(
        (REPO_ROOT / "configs" / "setpiece_team_check_118578_club.yaml").read_text()
    )
    cfg = TeamReviewConfig.from_dict("setpiece_team_check_118578_club", raw)
    assert cfg.kicks == Path("data/kicks/118578_kicks.csv") and cfg.events is None
    assert cfg.marks is not None and cfg.marks.smoothing == 1000.0 and cfg.keypoints is None
    assert all(h.gsr is None for h in cfg.halves)
    both = yaml.safe_load(
        (REPO_ROOT / "configs" / "setpiece_team_check_118578_club.yaml").read_text()
    )
    both["team_review"]["events"] = "events.json"
    with pytest.raises(ValueError, match="either events"):
        TeamReviewConfig.from_dict("x", both)
    neither = yaml.safe_load(
        (REPO_ROOT / "configs" / "setpiece_team_check_118578_club.yaml").read_text()
    )
    del neither["team_review"]["kicks"]
    with pytest.raises(ValueError, match="either events"):
        TeamReviewConfig.from_dict("x", neither)
    # The SoccerTrack v2 review keeps its events and the dataset's calibration.
    st = yaml.safe_load((REPO_ROOT / "configs" / "setpiece_team_check_118578.yaml").read_text())
    old = TeamReviewConfig.from_dict("setpiece_team_check_118578", st)
    assert old.events is not None and old.marks is None and old.keypoints is not None


def test_tracks_take_the_team_of_the_checked_box_they_overlap_at_the_kick() -> None:
    from bfcv.pilot_report import box_iou, carry_teams

    checked = drop_duplicates(_labelled(), 0.5)
    np.testing.assert_allclose(np.diag(box_iou(checked[["x1_px", "y1_px", "x2_px", "y2_px"]]
                                               .to_numpy(), checked[["x1_px", "y1_px", "x2_px",
                                               "y2_px"]].to_numpy())), 1.0)  # fmt: skip
    kick = checked[["x1_px", "y1_px", "x2_px", "y2_px"]].copy()
    kick["player"] = np.arange(100, 100 + len(kick))
    kick.loc[kick.index[0], ["x1_px", "x2_px"]] += 15.0  # IoU 0.14 with its box: no team
    teams = carry_teams(kick, checked, 0.5)
    assert 100 not in teams and len(teams) == len(checked) - 1
    keeper = int(kick.loc[checked.index[checked["keeper"]][0], "player"])
    assert teams[keeper] == (1, True)
    assert carry_teams(kick.iloc[:0], checked, 0.5) == {}


def test_the_curve_follows_the_box_over_the_seconds_after_the_kick() -> None:
    from bfcv.pilot_report import AfterKickConfig, after_kick, window_objects

    raw = yaml.safe_load((REPO_ROOT / "configs" / "setpiece_report_118578_club.yaml").read_text())
    cfg = AfterKickConfig.from_dict(raw["pilot_report"]["after_kick"])
    assert cfg.snapshots_s == (1.0, 2.0, 4.0) and cfg.every == 2
    # Player 1 (A, attacking right) runs into the box; player 2 (B) stands in it.
    frames = np.arange(1, 101, 2)
    tracks = pd.concat([
        pd.DataFrame({"frame": frames, "player": 1, "x_m": 80.0 + 0.2 * frames, "y_m": 34.0}),
        pd.DataFrame({"frame": frames, "player": 2, "x_m": 99.0, "y_m": 30.0}),
        pd.DataFrame({"frame": frames, "player": 3, "x_m": 50.0, "y_m": 10.0}),  # no team
    ])  # fmt: skip
    objects = window_objects(tracks, {1: (0, False), 2: (1, False)}, "A")
    assert set(objects["player"]) == {1, 2} and set(objects["side"]) == {ATTACK, DEFENCE}
    ak = after_kick(objects, "right", 1, 25.0, PC, cfg, 0.5, (0.5, 0.8), 2.0, 2 / 3)
    c = ak.curve
    assert c["t_s"].iloc[0] == 0.0 and c["t_s"].iloc[-1] == pytest.approx((99 - 1) / 25.0)
    assert c["attackers_box"].iloc[0] == 0 and c["attackers_box"].iloc[-1] == 1
    assert c["box_control"].iloc[-1] > c["box_control"].iloc[0]
    # The nearest frame run: every 2nd from the kick, and the window ends at 3.92 s.
    assert [round(t, 2) for t, _ in ak.snapshots] == [0.96, 2.0, 3.92]
    assert ak.tracked_share == pytest.approx(2 / 3)
    bad = dict(raw["pilot_report"]["after_kick"]) | {"snapshots_s": [7.0]}
    with pytest.raises(ValueError, match="snapshots_s"):
        AfterKickConfig.from_dict(bad)


def test_report_doc_lists_the_stills_it_saved(tmp_path) -> None:
    from test_render_report import parts as parts_fixture

    from bfcv.pilot import report as pilot_reporting

    table, analyses, after = parts_fixture.__wrapped__()
    frame = np.full((400, 1200, 3), 90, np.uint8)
    boxes = {("1st", "03_corner"): np.array([[500.0, 100, 540, 200], [600, 120, 640, 220]])}
    doc = pilot_reporting.pilot_report_doc(
        "Report", "Match x", "note", table, analyses, after,
        {("1st", "03_corner"): frame}, boxes, tmp_path, 40,
    )  # fmt: skip
    pages = {p.key: p for p in doc.pages}
    assert pages["1st_03_corner"].still == "stills/1st_03_corner.jpg"
    assert (tmp_path / "stills" / "1st_03_corner.jpg").is_file()
    assert pages["1st_05_free_kick"].still is None  # no frame given for it
    assert len(doc.pages) == 2


def test_the_still_frames_the_attacked_end_only() -> None:
    from bfcv.pilot.report import attacked_end_boxes

    players = pd.DataFrame(
        {
            "team": [0, 1, 0, 1, -1],
            "x_m": [100.0, 98.0, 40.0, 95.0, 101.0],
            "x1_px": [10.0, 20, 900, 30, 40], "y1_px": 0.0, "x2_px": [15.0, 25, 905, 35, 45],
            "y2_px": 10.0,
        }
    )  # fmt: skip
    boxes = attacked_end_boxes(players, "right")
    assert sorted(boxes[:, 0]) == [10.0, 20.0, 30.0]  # not the midfielder, not the referee
    few = attacked_end_boxes(players, "left")  # nobody near the left goal: all players
    assert len(few) == 4


def test_tracklets_take_their_team_at_the_kick_before_they_are_linked() -> None:
    """W5: the teams that keep ``associate`` from joining the two sides."""
    from bfcv.pilot_report import track_teams

    checked = drop_duplicates(_labelled(), 0.5)
    kick = checked[["x1_px", "y1_px", "x2_px", "y2_px"]].copy()
    kick["track_id"] = np.arange(10, 10 + len(kick))
    teams = track_teams(kick, checked, 0.5)
    assert teams == dict(zip(kick["track_id"], checked["team"], strict=True))
    assert track_teams(kick.iloc[:0], checked, 0.5) == {}
    kick["track_id"] = -1  # boxes ByteTrack gave no id
    assert track_teams(kick, checked, 0.5) == {}


def test_tracked_boxes_get_the_kit_feature_of_the_box_they_were_found_as() -> None:
    from bfcv.pilot_report import box_features

    found = pd.DataFrame({
        "frame": [1, 1, 2], "x1_px": [0.0, 50.0, 0.0], "y1_px": 0.0, "x2_px": [10.0, 60.0, 10.0],
        "y2_px": 30.0, "f0": [1.0, 0.0, 0.5], "f1": [0.0, 1.0, 0.5],
    })  # fmt: skip
    tracked = pd.DataFrame({
        "frame": [1, 1, 2, 3], "x1_px": [50.2, 0.0, 5.0, 0.0], "y1_px": 0.0,
        "x2_px": [60.0, 10.0, 15.0, 10.0], "y2_px": 30.0,
    })  # fmt: skip
    got = box_features(tracked, found, ["f0", "f1"])
    np.testing.assert_allclose(got[:2], [[0.0, 1.0], [1.0, 0.0]])
    assert np.isnan(got[2:]).all()  # 5 px off on frame 2; no box found on frame 3


def test_content_keys_change_with_any_input() -> None:
    from bfcv.pilot_report import content_key

    a = {"tiles": {"tile_px": 1080, "overlap": 0.12}, "frames": [1, 3], "path": Path("x.mp4")}
    assert content_key(a) == content_key(dict(reversed(a.items())))  # key order
    assert len(content_key(a)) == 16
    assert content_key(a) != content_key(a | {"frames": [1, 3, 5]})
    assert content_key(a) != content_key(a | {"tiles": {"tile_px": 1080, "overlap": 0.2}})


# W3: the integrated control model in the report ----------------------------------------


def _objects(rows: list[tuple[str, str, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["side", "role", "x_m", "y_m"])


def test_a_corner_is_kicked_from_the_flag_its_taker_stands_at() -> None:
    from bfcv.pilot_report import kick_spot

    taker_far = _objects([(ATTACK, "player", 104.0, 1.0), (DEFENCE, "player", 100.0, 34.0)])
    assert kick_spot(taker_far, "right", "corner") == (105.0, 0.0)
    taker_near = _objects([(ATTACK, "player", 1.5, 67.0), (DEFENCE, "player", 5.0, 34.0)])
    assert kick_spot(taker_near, "left", "corner") == (0.0, 68.0)
    no_taker = _objects([(ATTACK, "player", 95.0, 30.0), (DEFENCE, "player", 100.0, 34.0)])
    assert kick_spot(no_taker, "right", "corner") is None  # taker not detected
    assert kick_spot(taker_far, "right", "free_kick") is None  # spot unknown
    keeper = _objects([(ATTACK, "goalkeeper", 104.0, 1.0)])
    assert kick_spot(keeper, "right", "corner") is None


def test_tracked_players_get_velocities_and_slow_ones_stand() -> None:
    from bfcv.pilot_report import PlayerVelocity, with_velocities

    frames = np.arange(1, 26, 2)
    objects = pd.concat([
        pd.DataFrame({"frame": frames, "player": 1, "side": ATTACK, "role": "player",
                      "x_m": 80.0 + 0.2 * (frames - 1), "y_m": 34.0}),  # 5 m/s along x
        pd.DataFrame({"frame": frames, "player": 2, "side": DEFENCE, "role": "player",
                      "x_m": 90.0 + 0.02 * (frames - 1), "y_m": 30.0}),  # 0.5 m/s
    ], ignore_index=True)  # fmt: skip
    v = PlayerVelocity(window_s=0.6, min_samples=3, max_speed_mps=12.0, min_speed_mps=1.0)
    out = with_velocities(objects, 25.0, v)
    run = out[out["player"] == 1]
    np.testing.assert_allclose(run["vx_mps"], 5.0, atol=1e-9)
    np.testing.assert_allclose(run["vy_mps"], 0.0, atol=1e-9)
    assert (out.loc[out["player"] == 2, ["vx_mps", "vy_mps"]] == 0.0).all().all()
    assert with_velocities(objects.iloc[:0], 25.0, v).empty


def test_a_frame_with_a_side_untracked_gets_no_control_and_a_kick_without_one_fails() -> None:
    from bfcv.pilot_report import AfterKickConfig, after_kick
    from bfcv.pitch_control import EmptyTeamError

    raw = yaml.safe_load((REPO_ROOT / "configs" / "setpiece_report_118578_club.yaml").read_text())
    cfg = AfterKickConfig.from_dict(raw["pilot_report"]["after_kick"])
    frames = np.arange(1, 51, 2)
    tracks = pd.concat([
        pd.DataFrame({"frame": frames, "player": 1, "x_m": 95.0, "y_m": 34.0}),
        pd.DataFrame({"frame": frames[:10], "player": 2, "x_m": 99.0, "y_m": 30.0}),
    ])  # fmt: skip
    from bfcv.pilot_report import window_objects

    objects = window_objects(tracks, {1: (0, False), 2: (1, False)}, "A")
    ak = after_kick(objects, "right", 1, 25.0, PC, cfg, 0.5, (0.5, 0.8), 2.0, 1.0)
    c = ak.curve.set_index("frame")["box_control"]
    assert c.loc[frames[:10]].notna().all() and c.loc[frames[10:]].isna().all()
    assert all(t <= frames[9] / 25.0 for t, _ in ak.snapshots)  # snapshots on frames with both
    alone = kick_objects(drop_duplicates(_labelled(), 0.5), "A")
    with pytest.raises(EmptyTeamError):
        analyse_kick(alone[alone["side"] == ATTACK], "right", PC, 0.5, (0.5, 0.8), 2.0)


def test_the_after_kick_velocity_section_is_read_and_checked() -> None:
    from bfcv.pilot_report import AfterKickConfig

    raw = yaml.safe_load((REPO_ROOT / "configs" / "setpiece_report_118578_club.yaml").read_text())
    ak = dict(raw["pilot_report"]["after_kick"])
    ak.pop("velocity", None)
    assert AfterKickConfig.from_dict(ak).velocity is None
    ak["velocity"] = {"window_s": 0.6, "min_samples": 3, "max_speed_mps": 12, "min_speed_mps": 1}
    assert AfterKickConfig.from_dict(ak).velocity.config(25.0).half_window_frames == 8
    ak["velocity"] = {"window_s": 0.6, "min_samples": 3, "max_speed_mps": 12, "speed": 1}
    with pytest.raises(ValueError, match="unknown keys"):
        AfterKickConfig.from_dict(ak)


def test_an_added_player_is_never_dropped_as_a_duplicate() -> None:
    rows = pd.DataFrame(
        [
            {"box": 0, "team": 0, "keeper": False, "score": 0.9, "added": False,
             "x1_px": 100.0, "y1_px": 100.0, "x2_px": 120.0, "y2_px": 160.0},
            {"box": 10000, "team": 0, "keeper": False, "score": 1.0, "added": True,
             "x1_px": 100.0, "y1_px": 100.0, "x2_px": 120.0, "y2_px": 160.0},
            {"box": 10001, "team": 0, "keeper": False, "score": 1.0, "added": True,
             "x1_px": 102.0, "y1_px": 100.0, "x2_px": 122.0, "y2_px": 160.0},
        ]
    )  # fmt: skip
    assert drop_duplicates(rows, 0.5)["box"].tolist() == [10000, 10001]
    # Under a cap the detector box goes; the added ones stay even over it.
    assert drop_duplicates(rows, 0.5, max_field=1)["added"].tolist() == [True, True]
    low = rows.assign(score=[0.95, 0.2, 0.2])  # an added row is kept first, whatever the score
    assert drop_duplicates(low, 0.5)["box"].tolist() == [10000, 10001]


def test_set_pieces_csv_counts_added_players() -> None:
    from bfcv.pilot_report import CSV_EXTRA_COLUMNS

    assert "added_players" in CSV_EXTRA_COLUMNS
    from bfcv.pilot.report import added_players

    labelled = _labelled().assign(added=False)
    labelled.loc[labelled["box"] == 2, "added"] = True
    assert added_players(drop_duplicates(labelled, 0.5)) == 1
    assert added_players(drop_duplicates(_labelled(), 0.5)) == 0  # an old check: no column


def test_added_players_stay_out_of_the_after_kick_tracking() -> None:
    import dataclasses

    from bfcv.pilot.after_kick import follow_set_piece

    raw = yaml.safe_load((REPO_ROOT / "configs" / "setpiece_report_118578_club.yaml").read_text())
    cfg = PilotReportConfig.from_dict("setpiece_report_118578_club", raw)
    ak = cfg.after_kick
    ak = dataclasses.replace(
        ak, association=dataclasses.replace(ak.association, appearance_weight=0.0),
        velocity=None,
    )  # fmt: skip
    cfg = dataclasses.replace(cfg, after_kick=ak)
    checked = drop_duplicates(_labelled().assign(added=False), 0.5)
    tracks = pd.concat(
        [
            checked[["x1_px", "y1_px", "x2_px", "y2_px", "x_m", "y_m"]].assign(
                window=0, frame=f, track_id=np.arange(len(checked)), score=0.9
            )
            for f in range(1, 31)
        ]
    )
    extra = checked.iloc[[0]].assign(box=10000, added=True, x1_px=2000.0, x2_px=2020.0,
                                     x_m=99.0, y_m=40.0)  # fmt: skip
    players = pd.concat([checked, extra])
    row = {"frame": 1, "kind": "free_kick"}
    got = follow_set_piece(cfg, row, tracks, pd.DataFrame(), (players, "A", "right"), 25.0)
    assert got.tracked_share == pytest.approx(1.0)
