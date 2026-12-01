"""D1, the demo on SoccerTrack v2: set pieces from the event files, Pitch Control from the
GSR positions, and the videos and page the run writes."""

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from test_soccertrack_positions import _calibration, _video_px

from bfcv import cli
from bfcv.eval.results import Revision
from bfcv.pitch_control import PitchControlConfig, PitchGrid
from bfcv.soccertrack_demo import (
    OBJECT_COLUMNS,
    SIDE_BGR,
    BallCorners,
    CornerSource,
    PanoramaDemoConfig,
    SetPiece,
    StillConfig,
    TopView,
    area_grid,
    attacked_goal,
    ball_corners,
    band_paths,
    box_share,
    check_corner_clock,
    curve_svg,
    defended_goals,
    draw_top,
    footer,
    frame_surface,
    gsr_objects,
    header,
    in_attacking_third,
    kick_shape,
    ms_to_frame,
    set_pieces,
    still_scene,
    to_still,
    to_still_vector,
    view_for,
    with_velocity,
)
from bfcv.soccertrack_positions import load_released

CORNERS = CornerSource("eight.json", offset_ms=1200, tolerance_frames=2)
# GSR track: role, side, and where it stands (pitch metres, corner origin).
TRACKS = {
    1: ("goalkeeper", "left", (4.0, 34.0)),
    2: ("player", "left", (40.0, 30.0)),
    3: ("player", "right", (70.0, 40.0)),
    4: ("goalkeeper", "right", (101.0, 34.0)),
    5: ("player", "right", (95.0, 30.0)),
}


def _bas() -> dict[str, Any]:
    """12-class events: a free kick at frame 11 (400 ms) by left, a cross at frame 41 by
    right (the corner's kick), a free kick in the 2nd half."""
    return {
        "actions": [
            {"gameTime": "1 - 0:00", "label": "FREE KICK", "position": "400", "frame": 11,
             "team": "left"},
            {"gameTime": "1 - 0:01", "label": "CROSS", "position": "1600", "frame": 41,
             "team": "right"},
            {"gameTime": "2 - 0:05", "label": "FREE KICK", "position": "5000", "frame": 126,
             "team": "right"},
        ]
    }  # fmt: skip


def _eight(offset_ms: float = 1200) -> dict[str, Any]:
    """8-class events, their clock ``offset_ms`` behind: the free kick, the corner, and a
    corner beyond the half."""
    return {
        "annotations": [
            {"gameTime": "1 - 0:01", "label": "FREE KICK", "position": str(400 + offset_ms)},
            {"gameTime": "1 - 0:02", "label": "CORNER KICK", "position": str(1600 + offset_ms)},
            {"gameTime": "91:49", "label": "CORNER KICK", "position": "5509800"},
        ]
    }


def test_set_pieces_come_from_both_event_files_in_frame_order() -> None:
    assert ms_to_frame(400, 25) == 11
    assert check_corner_clock(_bas(), _eight(), "1st", CORNERS, 25.0) == 1
    found = set_pieces(_bas(), _eight(), "1st", ["free_kick", "corner"], CORNERS, 25.0)
    assert [(s.set_piece, s.frame, s.team) for s in found] == [
        ("01_free_kick", 11, "left"),
        ("02_corner", 41, "right"),
    ]
    assert "CROSS" in found[1].source
    only = set_pieces(_bas(), None, "2nd", ["free_kick"], None, 25.0)
    assert [(s.frame, s.team) for s in only] == [(126, "right")]


def test_a_wrong_corner_clock_or_a_corner_without_a_team_is_refused() -> None:
    with pytest.raises(ValueError, match="no 12-class partner"):
        check_corner_clock(_bas(), _eight(offset_ms=3000), "1st", CORNERS, 25.0)
    with pytest.raises(ValueError, match="no free kick"):
        check_corner_clock(_bas(), _eight(), "2nd", CORNERS, 25.0)
    bas = _bas()
    bas["actions"] = [a for a in bas["actions"] if a["label"] != "CROSS"]
    with pytest.raises(ValueError, match="no 12-class event"):
        set_pieces(bas, _eight(), "1st", ["corner"], CORNERS, 25.0)
    bas = _bas()
    bas["actions"][0]["team"] = ""
    with pytest.raises(ValueError, match="not one of"):
        set_pieces(bas, None, "1st", ["free_kick"], None, 25.0)


def _ball(at: dict[int, tuple[float, float]], n: int = 200) -> pd.DataFrame:
    """A half's ball (``load_ball``'s columns) in mid-pitch except at the given frames."""
    x, y = np.full(n, 52.5), np.full(n, 34.0)
    for f, (bx, by) in at.items():
        x[f - 1], y[f - 1] = bx, by
    return pd.DataFrame({"frame_idx": np.arange(1, n + 1), "ball_x_m": x, "ball_y_m": y,
                         "status": 4})  # fmt: skip


def test_ball_corners_take_the_kick_after_an_out_with_the_ball_at_a_flag() -> None:
    def ev(label: str, frame: int, team: str = "left") -> dict[str, Any]:
        return {"gameTime": "1 - 0:01", "label": label, "frame": frame, "team": team}

    bas = {"actions": [
        ev("OUT", 10), ev("CROSS", 20, "right"),  # a corner at the near left flag
        ev("OUT", 30), ev("PASS", 40),  # a short corner at the far right flag
        ev("OUT", 50), ev("THROW IN", 60),  # a throw-in by the flag: not a corner
        ev("PASS", 70), ev("CROSS", 80),  # a cross from the flag in play: no OUT before it
        ev("OUT", 90), ev("FREE KICK", 100),  # a free kick: listed as one already
        ev("OUT", 110), ev("CROSS", 120),  # the ball 3 m from the flag: too far
        {**ev("OUT", 130), "gameTime": "2 - 0:01"}, {**ev("CROSS", 140), "gameTime": "2 - 0:02"},
    ]}  # fmt: skip
    ball = _ball({20: (0.5, 0.0), 40: (105.0, 67.0), 60: (104.0, 1.0), 80: (0.0, 68.0),
                  100: (1.0, 1.0), 120: (3.0, 0.0), 140: (0.0, 0.0)})  # fmt: skip
    assert ball_corners(bas, ball, "1st", 2.0) == [(20, "right", "CROSS"), (40, "left", "PASS")]
    found = set_pieces(bas, None, "1st", ["free_kick", "corner"], BallCorners(2.0), 25.0, ball)
    assert [(s.set_piece, s.frame) for s in found] == [
        ("01_corner", 20), ("02_corner", 40), ("03_free_kick", 100)
    ]  # fmt: skip
    assert "ball" in found[0].source and "OUT" in found[0].source
    with pytest.raises(ValueError, match="ball"):
        set_pieces(bas, None, "1st", ["corner"], BallCorners(2.0), 25.0)


def _gsr_json(frames: range) -> dict[str, Any]:
    """Every track moves 0.1 m per frame along x; image boxes from the test calibration."""
    images, annotations = [], []
    for f in frames:
        image_id = f"39{f:06d}"
        images.append({"image_id": image_id, "file_name": f"{f:06d}.jpg"})
        for t, (role, side, (x, y)) in TRACKS.items():
            x = x + 0.1 * f
            u, v = _video_px([[x, y]])[0]
            annotations.append(
                {"image_id": image_id, "supercategory": "object", "track_id": t,
                 "attributes": {"role": role, "team": side},
                 "bbox_image": {"x": u - 5, "y": v - 30, "w": 10, "h": 30},
                 "bbox_pitch": {"x_bottom_middle": x - 52.5, "y_bottom_middle": y - 34.0}}
            )  # fmt: skip
    annotations.append({"image_id": images[0]["image_id"], "supercategory": "pitch"})
    return {"images": images, "annotations": annotations}


def test_gsr_objects_velocity_and_which_goal_each_side_defends() -> None:
    objects = gsr_objects(_gsr_json(range(1, 21)), range(5, 16))
    assert sorted(objects["frame"].unique()) == list(range(5, 16))
    row = objects[(objects["frame"] == 5) & (objects["track_id"] == 2)].iloc[0]
    assert (row.x_m, row.y_m) == pytest.approx((40.5, 30.0)) and row.side == "left"
    moving = with_velocity(objects, span=3, fps=25.0)
    assert moving["vx_mps"].to_numpy() == pytest.approx(2.5)  # 0.1 m per frame at 25 fps
    assert moving["vy_mps"].to_numpy() == pytest.approx(0.0, abs=1e-9)
    defended = defended_goals(objects)
    assert defended == {"left": "left", "right": "right"}
    assert attacked_goal("left", defended) == "right"
    with pytest.raises(ValueError, match="cannot tell"):
        defended_goals(objects[objects["side"] == "left"])


def test_the_attacking_third_lies_at_the_attacked_goal() -> None:
    assert in_attacking_third(30.0, "left") and not in_attacking_third(30.0, "right")
    assert in_attacking_third(80.0, "right") and not in_attacking_third(float("nan"), "left")


def test_box_share_is_the_attacking_sides_control_over_the_box() -> None:
    cfg = PitchControlConfig("gsr", 60, 40, 5.0, 0.7, 0.45)
    grid = PitchGrid.build(60, 40)
    objects = with_velocity(gsr_objects(_gsr_json(range(1, 3)), [1]), 3, 25.0)
    surface = frame_surface(objects, "right", grid, cfg)
    # Right has two players near the right box, left none: right controls it.
    assert box_share(surface, grid, "right") > 0.9
    assert box_share(surface, grid, "left") < 0.1


def _shape_objects(mirror: bool = False) -> pd.DataFrame:
    """The taking side (left) attacks the right goal; mirrored, the left goal."""
    rows = [
        ("goalkeeper", "left", 5.0, 34.0),
        ("player", "left", 100.0, 34.0),  # in the six-yard box, 1.41 m from a defender
        ("player", "left", 95.0, 30.0),  # in the box, 1.5 m from a defender
        ("player", "left", 88.5, 50.0),  # on the box's edge, 8.5 m from the nearest
        ("player", "left", 60.0, 34.0),
        ("goalkeeper", "right", 104.0, 34.0),
        ("player", "right", 101.0, 35.0),
        ("player", "right", 96.5, 30.0),
        ("player", "right", 80.0, 50.0),
    ]
    out = []
    for i, (role, side, x, y) in enumerate(rows, start=1):
        out.append((1, i, role, side, 105.0 - x if mirror else x, y, 0.0, 0.0, 1.0, 1.0))
    return pd.DataFrame(out, columns=OBJECT_COLUMNS)


def test_kick_shape_counts_the_boxes_the_line_and_the_marking() -> None:
    for mirror, goal in ((False, "right"), (True, "left")):
        shape = kick_shape(_shape_objects(mirror), "left", goal, marked_within_m=2.0)
        assert (shape.attackers_box, shape.defenders_box) == (3, 2)
        assert (shape.attackers_six, shape.defenders_six) == (1, 1)
        # Defenders from the goal line: keeper 1 m, then 4 m: the offside line.
        assert shape.line_height_m == pytest.approx(4.0)
        assert shape.attackers_marked == 2
        assert shape.nearest_median_m == pytest.approx(1.5)


def test_kick_shape_without_attackers_in_the_box_or_two_defenders() -> None:
    objects = _shape_objects()
    far = objects[objects["x_m"] < 70]
    shape = kick_shape(far, "left", "right", marked_within_m=2.0)
    assert (shape.attackers_box, shape.attackers_marked) == (0, 0)
    assert np.isnan(shape.nearest_median_m) and np.isnan(shape.line_height_m)


def test_the_top_view_is_turned_as_the_camera_sees_the_pitch(tmp_path: Path) -> None:
    cal = load_released(*_calibration(tmp_path)[:2])
    view = view_for(cal, 640)
    assert (view.flip_x, view.flip_y) == (False, False)
    corner = view.to_px([[0.0, 0.0]])[0]
    assert corner == pytest.approx([view.margin_px, view.margin_px])
    flipped = TopView(640, flip_x=True, flip_y=True)
    assert flipped.to_px([[105.0, 68.0]])[0] == pytest.approx([24, 24])
    objects = with_velocity(gsr_objects(_gsr_json(range(1, 3)), [1]), 3, 25.0)
    grid = PitchGrid.build(60, 40)
    surface = frame_surface(objects, "left", grid, PitchControlConfig("gsr", 60, 40, 5, 0.7, 0.45))
    img = draw_top(view, objects, (52.5, 34.0), surface, "left")
    assert img.shape == (view.height_px, 640, 3) and view.height_px % 2 == 0
    # Left's own half is shaded in left's blue, the right box in right's red.
    near_left = img[view.height_px // 2, int(view.to_px([[20, 34]])[0][0])]
    near_right = img[view.height_px // 3, int(view.to_px([[98, 20]])[0][0])]
    assert near_left[0] > near_left[2] and near_right[2] > near_right[0]


def test_the_ball_its_trail_and_the_keepers_stand_out() -> None:
    view = TopView(1280, flip_x=False, flip_y=False)
    r = max(int(round(0.9 * view.scale)), 4)
    keeper = pd.DataFrame(
        [(1, 1, "goalkeeper", "right", 100.0, 34.0, 0, 0, 1, 1, 0.0, 0.0)],
        columns=[*OBJECT_COLUMNS, "vx_mps", "vy_mps"],
    )
    trail = np.array([[30.0, 20.0], [40.0, 20.0], [50.0, 20.0]])
    img = draw_top(view, keeper, (50.0, 20.0), None, "left", trail=trail, kick_xy=(30.0, 50.0))
    u, v = view.to_px([[50.0, 20.0]])[0]
    # The ball: white well beyond half a player's radius.
    assert (img[int(v), int(u + 0.6 * r)] > 200).all()
    # The trail: light along the ball's last positions.
    tu, tv = view.to_px([[40.0, 20.0]])[0]
    assert (img[int(tv), int(tu)] > 180).all()
    # The kick cross: white on the turf at its centre.
    ku, kv = view.to_px([[30.0, 50.0]])[0]
    assert (img[int(round(kv)), int(round(ku))] > 200).all()
    # The goalkeeper is a square in the side's colour: its corner is filled, no yellow.
    gu, gv = view.to_px([[100.0, 34.0]])[0]
    corner = img[int(gv + 0.8 * r), int(gu + 0.8 * r)]
    assert np.abs(corner.astype(int) - SIDE_BGR["right"]).max() < 40


def test_the_curve_runs_over_the_window_from_full_to_none() -> None:
    svg = curve_svg("03_corner", [1.0, 0.5, 0.0], "right")
    assert 'data-curve="03_corner"' in svg and "#d64541" in svg
    assert 'points="0.0,0.0 300.0,40.0 600.0,80.0"' in svg


def test_the_bars_are_slim_and_carry_the_framing() -> None:
    sp = SetPiece("01_free_kick", "free_kick", 100, "left", "test")
    assert header(640, sp, 125, 25.0).shape == (36, 640, 3)
    assert footer(640, "Attribution").shape[0] <= 48


def _write_video(path: Path, n_frames: int, size: tuple[int, int]) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, size)
    assert writer.isOpened()
    for i in range(n_frames):
        writer.write(np.full((size[1], size[0], 3), 2 * i + 10, dtype=np.uint8))
    writer.release()


def _synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """One half of 80 frames: GSR, ball, events and the test calibration."""
    match = tmp_path / "videos" / "soccertrack_v2" / "900001"
    (match / "raw").mkdir(parents=True)
    _calibration(match / "raw")
    _write_video(match / "half.avi", 80, (1100, 740))
    (match / "gsr.json").write_text(json.dumps(_gsr_json(range(1, 81))))
    (match / "bas.json").write_text(json.dumps(_bas()))
    (match / "eight.json").write_text(json.dumps(_eight()))
    xy = np.tile([[10.0, 30.0]], (80, 1))
    xy[0] = np.nan
    np.savez(match / "ball.npz", frame=np.arange(1, 81), x=xy[:, 0] - 52.5, y=xy[:, 1] - 34.0,
             status=np.ones(80, dtype=np.int64), y_flipped=np.bool_(False))  # fmt: skip
    raw = yaml.safe_load((cli.REPO_ROOT / "configs" / "st2_demo.yaml").read_text())
    s = raw["panorama_demo"]
    s |= {"match": "900001", "match_dir": "soccertrack_v2/900001", "video": "half.avi",
          "gsr": "gsr.json", "ball": "ball.npz", "intrinsics": "raw/intrinsics.npz",
          "homography": "raw/h.npy", "events": "bas.json", "window_s": 1.0, "velocity_span": 3,
          "width_px": 640, "out_dir": "out/st2_demo"}  # fmt: skip
    s["still"]["set_piece"] = "02_corner"
    s["corners"]["file"] = "eight.json"
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(cli, "video_root", lambda env=None: tmp_path / "videos")
    monkeypatch.setattr(cli, "git_revision", lambda repo: Revision("c" * 40, False))
    return raw


def test_the_config_reads_and_refuses_what_it_cannot_show() -> None:
    raw = yaml.safe_load((cli.REPO_ROOT / "configs" / "st2_demo.yaml").read_text())
    cfg = PanoramaDemoConfig.from_dict("st2_demo", raw)
    assert (cfg.match, cfg.half, cfg.kinds) == ("132877", "1st", ("free_kick", "corner"))
    for key, value, message in (
        ("half", "3rd", "half"),
        ("kinds", ["penalty"], "kinds"),
        ("width_px", 641, "width_px"),
        ("attribution", " ", "attribution"),
        ("marked_within_m", 0, "marked_within_m"),
    ):
        bad = yaml.safe_load((cli.REPO_ROOT / "configs" / "st2_demo.yaml").read_text())
        bad["panorama_demo"][key] = value
        with pytest.raises(ValueError, match=message):
            PanoramaDemoConfig.from_dict("x", bad)
    bad = yaml.safe_load((cli.REPO_ROOT / "configs" / "st2_demo.yaml").read_text())
    bad["panorama_demo"].pop("corners")
    with pytest.raises(ValueError, match="corners"):
        PanoramaDemoConfig.from_dict("x", bad)
    assert cfg.still == StillConfig("03_corner", 36.0, 0.25, (0.5, 0.8))
    for key, value in (
        ("depth_m", 10.0),
        ("grid_step_m", 0.0),
        ("levels", [0.4, 0.8]),
        ("levels", [0.8, 0.5]),
        ("levels", [0.5, 1.0]),
    ):
        bad = yaml.safe_load((cli.REPO_ROOT / "configs" / "st2_demo.yaml").read_text())
        bad["panorama_demo"]["still"][key] = value
        with pytest.raises(ValueError, match=key):
            PanoramaDemoConfig.from_dict("x", bad)
    bad = yaml.safe_load((cli.REPO_ROOT / "configs" / "st2_demo.yaml").read_text())
    bad["panorama_demo"].pop("still")
    assert PanoramaDemoConfig.from_dict("x", bad).still is None


def test_the_still_turns_the_pitch_without_mirroring_it() -> None:
    pts = np.array([[0.0, 0.0], [0.0, 68.0], [16.5, 34.0], [105.0, 0.0]])
    left = to_still(pts, "left")
    # The left goal line is v = 0; the corner at y = 0 lands at u = 68; 16.5 m deep at v.
    assert left[:3].tolist() == [[68.0, 0.0], [0.0, 0.0], [34.0, 16.5]]
    right = to_still(pts, "right")
    assert right[3].tolist() == [0.0, 0.0] and right[0].tolist() == [0.0, 105.0]
    rng = np.random.default_rng(0)
    p, v = rng.uniform(0, 60, (5, 2)), rng.normal(0, 3, (5, 2))
    for goal in ("left", "right"):
        # A rotation: the determinant of the map is +1, and velocities turn with it.
        a, b, c = to_still(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), goal)
        assert np.linalg.det(np.column_stack([b - a, c - a])) == pytest.approx(1.0)
        assert to_still_vector(v, goal) == pytest.approx(to_still(p + v, goal) - to_still(p, goal))


def test_the_bands_cover_the_box_where_the_taking_side_controls_it() -> None:
    grid = area_grid("left", 16.5, 40.32, 0.5)
    assert grid.xx.min() == 0.0 and grid.xx.max() == pytest.approx(16.5)
    assert grid.yy.min() == pytest.approx(13.84) and grid.yy.max() == pytest.approx(54.16)
    surface = np.where(grid.xx <= 8.0, 0.95, np.where(grid.xx <= 10.0, 0.6, 0.1))
    low, high = band_paths(surface, grid, "left", [0.5, 0.8])
    assert (low["from"], low["to"], high["from"], high["to"]) == (0.5, 0.8, 0.8, 1.0)
    for band in (low, high):
        assert band["d"].startswith("M") and band["d"].endswith("Z")
    # In the still's frame the strong band runs from the goal line to about 8 m.
    vs = [float(v) for v in re.findall(r"[ML][-\d.]+ ([-\d.]+)", high["d"])]
    assert min(vs) == 0.0 and max(vs) == pytest.approx(8.0, abs=0.5)
    nothing = band_paths(np.zeros_like(surface), grid, "left", [0.5])
    assert nothing == [{"from": 0.5, "to": 1.0, "d": ""}]


def test_the_still_scene_keeps_the_players_in_view_with_the_kicks_shape() -> None:
    objects = _shape_objects(mirror=True).assign(vx_mps=1.0, vy_mps=0.0)
    sp = SetPiece("03_corner", "corner", 1, "left", "test")
    shape = kick_shape(objects, "left", "left", marked_within_m=2.0)
    cfg = PitchControlConfig("gsr", 60, 40, 5.0, 0.7, 0.45)
    still = StillConfig("03_corner", 36.0, 0.5, (0.5, 0.8))
    scene = still_scene(still, sp, objects, (0.0, 0.0), "left", shape, cfg, "1", "1st", "12:36")
    # Mirrored, the left side attacks the left goal; x of 5 m becomes 100 m, beyond view.
    assert scene["players_beyond_view"] == 2
    assert {p["team"] for p in scene["players"]} == {"attack", "defence"}
    keeper = next(p for p in scene["players"] if p["role"] == "goalkeeper")
    assert (keeper["u"], keeper["v"], keeper["team"]) == (34.0, 1.0, "defence")
    assert all((p["du"], p["dv"]) == (0.0, 1.0) for p in scene["players"])
    assert scene["ball"] == {"u": 68.0, "v": 0.0}
    assert scene["shape"]["attackers_box"] == 3 and scene["shape"]["line_height_m"] == 4.0
    assert scene["validated"] is False and "not our detection" in scene["framing"]
    assert [b["from"] for b in scene["bands"]] == [0.5, 0.8]


def test_run_writes_top_views_to_send_and_panorama_videos_for_live_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _synthetic(tmp_path, monkeypatch)
    cfg = PanoramaDemoConfig.from_dict("st2_demo", raw)
    assert cli._run_panorama_demo(cfg) == 0
    out = tmp_path / "out" / "st2_demo"
    table = pd.read_csv(out / "set_pieces.csv")
    assert table["set_piece"].tolist() == ["01_free_kick", "02_corner"]
    assert table["end_frame"].tolist() == [36, 66]  # 1 s at 25 fps after the kick
    assert table["attacked_goal"].tolist() == ["right", "left"]
    assert table["box_share_kick"].between(0, 1).all()
    # The ball lies at x = 10 m: in the third the corner attacks, not the free kick's.
    assert table["attacking_third"].tolist() == [False, True]
    # At the corner (frame 41) the right side attacks the left goal: no right player in
    # the left box; the line runs through left's keeper (8.1 m) and player 2 (44.1 m).
    corner = table.iloc[1]
    assert (corner["attackers_box"], corner["defenders_box"]) == (0, 0)
    assert corner["line_height_m"] == pytest.approx(44.1)
    assert np.isnan(corner["nearest_median_m"])
    control = pd.read_parquet(out / "control.parquet")
    assert len(control) == 2 * 26
    for kind in ("topview", "live"):
        for sp in table["set_piece"]:
            capture = cv2.VideoCapture(str(out / kind / f"{sp}.mp4"))
            assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 26
            capture.release()
    assert (out / "topview" / "01_free_kick.png").is_file()
    page = (out / "index.html").read_text()
    assert "topview/02_corner.mp4" in page and "live/" not in page
    # The corner lies in the attacking third: it comes first, with its numbers and curve;
    # the free kick from deep folds under the toggle, without either.
    first, deep = page.split("<details", 1)
    assert "02_corner" in first and "01_free_kick" not in first
    assert "01_free_kick" in deep and "Ball not in the attacking third" in deep
    assert 'data-curve="02_corner"' in first and 'data-curve="01_free_kick"' not in page
    assert "Attackers in the box" in first and "within 2 m" in first
    assert "timeupdate" in page and "not validated" in page
    live = (out / "live.html").read_text()
    assert "live/02_corner.mp4" in live and "topview/" not in live and "do not send" in live
    assert (out / "live" / "01_free_kick.png").is_file()
    assert "not our detection" in page and "CC BY 4.0" in page
    assert "live only" in (out / "live" / "README.txt").read_text()
    assert json.loads((out / "run.json").read_text())["defended_goals"] == {
        "left": "left",
        "right": "right",
    }
    still = json.loads((out / "still" / "02_corner.json").read_text())
    assert (still["set_piece"], still["match"], still["half"]) == ("02_corner", "900001", "1st")
    assert still["source"] == {"config": "st2_demo", "commit": "c" * 40, "dirty": False}
    assert "CC BY 4.0" in still["attribution"] and still["shape"]["attackers_box"] == 0
    assert not (out / "still" / "01_free_kick.json").exists()
    # The live video is taller: the panorama sits above the top view.
    top = cv2.imread(str(out / "topview" / "01_free_kick.png"))
    capture = cv2.VideoCapture(str(out / "live" / "01_free_kick.mp4"))
    assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) > top.shape[0]
    capture.release()


def test_eval_refuses_a_demo(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli._eval("st2_demo") == 1
    assert "nothing to score" in capsys.readouterr().err


def test_a_still_of_a_set_piece_the_run_does_not_have_stops_it_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _synthetic(tmp_path, monkeypatch)
    raw["panorama_demo"]["still"]["set_piece"] = "09_corner"
    assert cli._run_panorama_demo(PanoramaDemoConfig.from_dict("st2_demo", raw)) == 1
    assert "no set piece '09_corner'" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_a_wrong_corner_clock_stops_the_run_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _synthetic(tmp_path, monkeypatch)
    raw["panorama_demo"]["corners"]["offset_ms"] = 3000
    assert cli._run_panorama_demo(PanoramaDemoConfig.from_dict("st2_demo", raw)) == 1
    assert "no 12-class partner" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
