"""Assembly stage (step 1.7a): positions, keepers, linking, gap fill, velocity, ball."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from bfcv.engine import assemble, schema
from bfcv.engine.run import EngineError, SourceInfo, StageContext, available_stages
from bfcv.velocity import VelocityConfig, track_velocity

FPS = 25.0
# Image pixels to pitch metres: 0.1 m per pixel, the origin at pixel (0, 0).
SCALE = np.diag([0.1, 0.1, 1.0])

PARAMS: dict[str, Any] = {
    "linking": {
        "mode": "none",
        "max_gap_s": 2.0,
        "radius_m": 3.0,
        "max_speed_mps": 7.0,
        "min_frames": 1,
        "inherit": False,
        "nominal_height_m": 1.8,
    },
    "gap_fill_max_s": 0.0,
    "velocity": {"window_s": 0.4, "min_samples": 3, "max_speed_mps": 12.0},
    "ball_velocity": {"window_s": 0.2, "min_samples": 3, "max_speed_mps": 40.0},
    "keeper": {
        "rule": "none",
        "keeper_share": 0.8,
        "min_calib_share": 0.5,
        "side_min_players": 3,
        "side_min_share": 0.7,
    },
    "ball": {"diameter_m": 0.22, "air_ratio": 1.5, "v_flight_mps": 25.0},
    "shot_types": ["main_wide"],
}


def params(**change: Any) -> assemble.AssembleParams:
    d = {k: (dict(v) if isinstance(v, dict) else v) for k, v in PARAMS.items()}
    for key, value in change.items():
        if isinstance(value, dict):
            d[key].update(value)
        else:
            d[key] = value
    return assemble.AssembleParams.from_dict(d)


def calibration(frames: list[int], valid: list[bool] | None = None, h=SCALE) -> pd.DataFrame:
    valid = valid if valid is not None else [True] * len(frames)
    rows = []
    for f, v in zip(frames, valid, strict=True):
        hh = h.ravel() if v else np.full(9, np.nan)
        rows.append({"frame": f, "valid": v, **dict(zip(schema.H_COLUMNS, hh, strict=True))})
    return pd.DataFrame(rows)


def box_rows(track: int, frames: list[int], xs: list[float], ys: list[float], shot: int = 0):
    """Tracklet rows with the foot at (x, y) pixels, boxes 20 px wide and 60 tall."""
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    return pd.DataFrame(
        {
            "frame": frames,
            "shot_id": shot,
            "track_id": track,
            "det_id": np.arange(len(frames)) + 100 * track,
            "x1_px": x - 10,
            "y1_px": y - 60,
            "x2_px": x + 10,
            "y2_px": y,
            "foot_x_px": x,
            "foot_y_px": y,
            "score_raw": 0.9,
        }
    )


def team_rows(teams: dict[int, str], roles: dict[int, str] | None = None) -> pd.DataFrame:
    roles = roles or {}
    out = []
    for t, team in teams.items():
        role = roles.get(t, "referee" if team == "referee" else "player")
        reason = {"A": "kit", "B": "kit", "referee": "referee_class"}.get(team, "low_margin")
        out.append(
            {"track_id": t, "team": team, "role": role, "team_conf_raw": 0.5, "reason": reason}
        )
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------
# Parameters and geometry


def test_parameters_refuse_unknown_and_bad_values() -> None:
    assemble.AssembleParams.from_dict(PARAMS)
    with pytest.raises(EngineError, match="unknown keys"):
        assemble.AssembleParams.from_dict({**PARAMS, "extra": 1})
    with pytest.raises(EngineError, match="linking.mode"):
        params(linking={"mode": "magic"})
    with pytest.raises(EngineError, match="keeper.rule"):
        params(keeper={"rule": "kit"})
    with pytest.raises(EngineError, match="under a frame"):
        params(velocity={"window_s": 0.01}).velocity.half_window(FPS)


def test_points_round_trip_through_a_homography_and_its_inverse() -> None:
    h = np.array([[0.05, 0.01, -3.0], [0.002, 0.08, -10.0], [0.0001, 0.0009, 1.0]])
    pts = np.array([[100.0, 600.0], [900.0, 800.0]])
    hs = np.repeat(h[None], 2, axis=0)
    back = assemble.project_rows(assemble.inverse_rows(hs), assemble.project_rows(hs, pts))
    np.testing.assert_allclose(back, pts, rtol=1e-9)
    nan = np.full((1, 3, 3), np.nan)
    assert np.isnan(assemble.project_rows(nan, pts[:1])).all()
    assert np.isnan(assemble.inverse_rows(nan)).all()


def test_window_velocity_equals_the_set_piece_estimator() -> None:
    rng = np.random.default_rng(3)
    frame = np.sort(rng.choice(np.arange(1, 120), size=70, replace=False))
    xy = np.column_stack([0.2 * frame + rng.normal(0, 0.1, 70), 30 + rng.normal(0, 0.1, 70)])
    cfg = VelocityConfig(fps=FPS, window_s=0.4, min_samples=3, max_speed_mps=12.0)
    v_ref, ok = track_velocity(frame, xy, cfg)
    v = assemble.window_velocity(frame, xy, FPS, cfg.half_window_frames, 3, 12.0)
    assert (np.isfinite(v[:, 0]) == ok).all()
    np.testing.assert_allclose(v[ok], v_ref[ok], atol=1e-9)
    # 0.2 m per frame is 5 m/s.
    assert np.nanmedian(v[:, 0]) == pytest.approx(5.0, abs=0.3)


# ---------------------------------------------------------------------------------------
# People


def test_metres_only_where_the_calibration_is_valid() -> None:
    t = box_rows(1, [1, 2, 3], [100, 110, 120], [500, 500, 500])
    rows = assemble.people_rows(t, team_rows({1: "A"}), calibration([1, 2, 3], [True, False, True]))
    assert rows["calib_valid"].tolist() == [True, False, True]
    assert rows["pitch_x_m"].isna().tolist() == [False, True, False]
    assert rows.loc[0, "pitch_x_m"] == pytest.approx(10.0)
    assert rows.loc[0, "pitch_y_m"] == pytest.approx(50.0)


def keeper_scene(keeper_x: float, n_frames: int = 10) -> pd.DataFrame:
    """Team A at pitch x 20 to 40 m, B at 50 to 70 m, one candidate (id 9) at
    ``keeper_x`` metres, y 34 m; 10 px per metre."""
    frames = list(range(1, n_frames + 1))
    parts = []
    for i, x in enumerate([20, 30, 40]):
        parts.append(box_rows(1 + i, frames, [x * 10] * n_frames, [300 + 50 * i] * n_frames))
    for i, x in enumerate([50, 60, 70]):
        parts.append(box_rows(4 + i, frames, [x * 10] * n_frames, [300 + 50 * i] * n_frames))
    parts.append(box_rows(9, frames, [keeper_x * 10] * n_frames, [340] * n_frames))
    return pd.concat(parts, ignore_index=True)


def g3() -> assemble.KeeperParams:
    return params(keeper={"rule": "position"}).keeper


def test_the_position_rule_finds_a_keeper_and_its_side() -> None:
    t = keeper_scene(3.0)
    teams = team_rows({**{i: "A" for i in (1, 2, 3)}, **{i: "B" for i in (4, 5, 6)}, 9: "B"})
    rows = assemble.people_rows(t, teams, calibration(list(range(1, 11))))
    k = assemble.keeper_labels(rows, {0: "main_wide"}, g3(), ["main_wide"], (105.0, 68.0))
    assert k["track_id"].tolist() == [9]
    assert k["team"].tolist() == ["A"] and k["reason"].tolist() == ["keeper_side"]
    out = assemble.apply_keepers(rows, k)
    assert set(out.loc[out["track_id"] == 9, "role"]) == {"goalkeeper"}
    # Not a main-camera shot, or the rule off: no keeper.
    assert assemble.keeper_labels(rows, {0: "close"}, g3(), ["main_wide"], (105.0, 68.0)).empty
    none = params().keeper
    assert assemble.keeper_labels(rows, {0: "main_wide"}, none, ["main_wide"], (105.0, 68.0)).empty


def test_a_player_outside_the_box_or_not_deepest_is_no_keeper() -> None:
    teams = team_rows({**{i: "A" for i in (1, 2, 3)}, **{i: "B" for i in (4, 5, 6)}, 9: "B"})
    rows = assemble.people_rows(keeper_scene(18.0), teams, calibration(list(range(1, 11))))
    assert assemble.keeper_labels(rows, {0: "main_wide"}, g3(), ["main_wide"], (105, 68)).empty
    # Someone nearer the goal line in every frame.
    t = pd.concat([keeper_scene(8.0), box_rows(10, list(range(1, 11)), [20] * 10, [350] * 10)])
    teams = pd.concat([teams, team_rows({10: "B"})], ignore_index=True)
    rows = assemble.people_rows(t, teams, calibration(list(range(1, 11))))
    k = assemble.keeper_labels(rows, {0: "main_wide"}, g3(), ["main_wide"], (105, 68))
    assert k["track_id"].tolist() == [10]


def test_a_keeper_without_a_side_majority_is_unknown() -> None:
    # Team A and B at the same x: the votes split.
    frames = list(range(1, 11))
    parts = [box_rows(i + 1, frames, [400] * 10, [300 + 30 * i] * 10) for i in range(6)]
    parts.append(box_rows(9, frames, [30] * 10, [340] * 10))
    t = pd.concat(parts, ignore_index=True)
    shift = t["track_id"].isin([4, 5, 6]) & (t["frame"] % 2 == 0)
    t.loc[shift, ["foot_x_px", "x1_px", "x2_px"]] -= 300
    teams = team_rows({**{i: "A" for i in (1, 2, 3)}, **{i: "B" for i in (4, 5, 6)}, 9: "unknown"})
    rows = assemble.people_rows(t, teams, calibration(frames))
    k = assemble.keeper_labels(rows, {0: "main_wide"}, g3(), ["main_wide"], (105, 68))
    assert k["team"].tolist() == ["unknown"] and k["reason"].tolist() == ["outlier"]


def linking_rows(teams: dict[int, str]) -> pd.DataFrame:
    """Tracklet 1 (frames 1 to 5) then tracklet 2 (frames 8 to 12) at the same spot."""
    t = pd.concat(
        [box_rows(1, [1, 2, 3, 4, 5], [500] * 5, [500] * 5),
         box_rows(2, [8, 9, 10, 11, 12], [502] * 5, [500] * 5)],
        ignore_index=True,
    )  # fmt: skip
    return assemble.people_rows(t, team_rows(teams), calibration(list(range(1, 13))))


@pytest.mark.parametrize("mode", ["image", "pitch"])
def test_linking_joins_one_team_and_never_two(mode: str) -> None:
    p = params(linking={"mode": mode}).linking
    assert assemble.link_shot(linking_rows({1: "A", 2: "A"}), p, FPS) == {1: 1, 2: 1}
    assert assemble.link_shot(linking_rows({1: "A", 2: "B"}), p, FPS) == {1: 1, 2: 2}
    assert assemble.link_shot(linking_rows({1: "A", 2: "unknown"}), p, FPS) == {1: 1, 2: 1}
    none = params().linking
    assert assemble.link_shot(linking_rows({1: "A", 2: "A"}), none, FPS) == {1: 1, 2: 2}


def test_pitch_linking_uses_the_ends_with_metres() -> None:
    p = params(linking={"mode": "pitch"}).linking
    rows = linking_rows({1: "A", 2: "A"})
    rows.loc[rows["frame"] == 5, ["pitch_x_m", "pitch_y_m"]] = np.nan
    assert assemble.link_shot(rows, p, FPS) == {1: 1, 2: 1}  # from frame 4
    rows.loc[rows["track_id"] == 2, ["pitch_x_m", "pitch_y_m"]] = np.nan
    assert assemble.link_shot(rows, p, FPS) == {1: 1, 2: 2}


def test_the_parts_of_a_cut_tracklet_are_tracks_of_their_own() -> None:
    # One tracklet runs right and, where the teams stage cut it, jumps and runs left.
    x = [500, 502, 504, 506, 900, 898, 896, 894]
    t = pd.concat(
        [box_rows(1, list(range(1, 9)), x, [500] * 8),
         box_rows(2, list(range(1, 9)), [100] * 8, [500] * 8)],
        ignore_index=True,
    )  # fmt: skip
    teams = team_rows({1: "A", 2: "B"}).assign(first_frame=[1, 1], last_frame=[4, 8])
    part = teams.iloc[:1].assign(team="B", first_frame=5, last_frame=8)
    teams = pd.concat([teams, part], ignore_index=True)
    cal, shot = calibration(list(range(1, 9))), {0: "main_wide"}
    p = params(gap_fill_max_s=1.0)
    out = assemble.assemble_people(t, teams, cal, shot, p, FPS, (105, 68))
    assert out.groupby("assembled")["frame"].agg(["min", "max"]).to_dict("index") == {
        1: {"min": 1, "max": 4}, 2: {"min": 1, "max": 8}, 3: {"min": 5, "max": 8},
    }  # fmt: skip
    assert out.groupby("assembled")["team"].first().to_dict() == {1: "A", 2: "B", 3: "B"}
    v = out.groupby("assembled")["vx_mps"]
    assert v.min()[1] > 0 and v.max()[3] < 0  # no velocity across the cut
    frames = pd.DataFrame(
        {"frame": range(1, 9), "source_frame": range(8), "t_s": np.arange(8) / FPS}
    )
    tracks = assemble.tracks_table("r", out, frames)
    assert tracks.groupby("track_id")["tracklet_id"].first().to_dict() == {1: 1, 2: 2, 3: 1}


def test_a_tracklet_row_outside_every_part_is_refused() -> None:
    t = box_rows(1, list(range(1, 9)), [500] * 8, [500] * 8)
    teams = team_rows({1: "A"}).assign(first_frame=1, last_frame=4)
    teams = pd.concat([teams, teams.assign(first_frame=6, last_frame=8)], ignore_index=True)
    with pytest.raises(EngineError, match="outside"):
        assemble.assemble_people(
            t, teams, calibration(list(range(1, 9))), {0: "main_wide"}, params(), FPS, (105, 68)
        )


def test_an_unknown_tracklet_inherits_only_with_inherit_on() -> None:
    t = pd.concat(
        [box_rows(1, [1, 2, 3, 4, 5], [500] * 5, [500] * 5),
         box_rows(2, [8, 9, 10, 11, 12], [502] * 5, [500] * 5)],
        ignore_index=True,
    )  # fmt: skip
    teams = team_rows({1: "A", 2: "unknown"})
    cal = calibration(list(range(1, 13)))
    for inherit, team, why in ((False, "unknown", "low_margin"), (True, "A", "linked")):
        p = params(linking={"mode": "pitch", "inherit": inherit})
        out = assemble.assemble_people(t, teams, cal, {0: "main_wide"}, p, FPS, (105, 68))
        two = out[out["track_id"] == 2]
        assert set(two["team"]) == {team} and set(two["team_reason"]) == {why}
        assert set(two["assembled"]) == {1}


def test_gap_fill_puts_rows_on_the_line_only_on_valid_frames() -> None:
    t = box_rows(1, [1, 2, 6, 7], [100, 110, 150, 160], [500, 500, 500, 500])
    valid = [True, True, True, False, True, True, True]
    cal = calibration(list(range(1, 8)), valid)
    p = params(gap_fill_max_s=0.2)
    out = assemble.assemble_people(t, team_rows({1: "A"}), cal, {0: "main_wide"}, p, FPS, (105, 68))
    filled = out[out["pos_source"] == "interpolated"].sort_values("frame")
    assert filled["frame"].tolist() == [3, 5]  # frame 4 has no valid calibration
    np.testing.assert_allclose(filled["pitch_x_m"], [12.0, 14.0])
    np.testing.assert_allclose(filled["foot_x_px"], [120.0, 140.0])
    np.testing.assert_allclose(filled["y1_px"], [440.0, 440.0])
    # A gap over the limit stays a gap.
    p = params(gap_fill_max_s=0.12)
    out = assemble.assemble_people(t, team_rows({1: "A"}), cal, {0: "main_wide"}, p, FPS, (105, 68))
    assert (out["pos_source"] == "observed").all()


# ---------------------------------------------------------------------------------------
# Ball


def pinhole(z_height: float = 0.0) -> tuple[np.ndarray, Any]:
    """A broadcast-like camera: 1,800 px focal length, 20 m up, 40 m behind the near
    touchline, pitched down 25 degrees. Returns image-to-pitch and a projector of pitch
    points (x, y, z) to pixels."""
    f, cx, cy = 1800.0, 960.0, 540.0
    k = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    tilt = np.deg2rad(25.0)
    # Camera axes in world coordinates: x along the touchline, looking towards +y, down.
    right = np.array([1.0, 0.0, 0.0])
    forward = np.array([0.0, np.cos(tilt), -np.sin(tilt)])
    down = np.cross(forward, right)
    r = np.vstack([right, down, forward])
    centre = np.array([52.5, -40.0, 20.0])
    t = -r @ centre

    def to_image(p: np.ndarray) -> np.ndarray:
        c = r @ p + t
        q = k @ c
        return q[:2] / q[2]

    world_to_image = k @ np.column_stack([r[:, 0], r[:, 1], t])
    return np.linalg.inv(world_to_image), to_image


def ball_image_rows(points: list[tuple[float, float, float]], to_image: Any) -> pd.DataFrame:
    rows = []
    for i, (x, y, z) in enumerate(points):
        centre = to_image(np.array([x, y, z + 0.11]))
        top = to_image(np.array([x, y, z + 0.22]))
        bottom = to_image(np.array([x, y, z]))
        left, right = (
            to_image(np.array([x - 0.11, y, z + 0.11])),
            to_image(np.array([x + 0.11, y, z + 0.11])),
        )
        d = max(right[0] - left[0], bottom[1] - top[1])
        rows.append(
            {
                "frame": i + 1,
                "source_frame": i,
                "t_s": i / FPS,
                "shot_id": 0,
                "x_px": centre[0],
                "y_px": centre[1],
                "diameter_px": d,
                "ball_state": "observed",
                "det_id": 0,
                "score_raw": 0.8,
            }
        )
    out = pd.DataFrame(rows)
    out["det_id"] = out["det_id"].astype("Int64")
    return out


def test_the_size_ratio_is_one_on_the_ground_and_rises_in_the_air() -> None:
    h, to_image = pinhole()
    b = ball_image_rows([(50.0, 30.0, 0.0), (50.0, 30.0, 4.0), (70.0, 50.0, 0.0)], to_image)
    out = assemble.ball_positions(b, calibration([1, 2, 3], h=h), params().ball)
    assert out.loc[0, "size_ratio"] == pytest.approx(1.0, abs=0.05)
    assert out.loc[2, "size_ratio"] == pytest.approx(1.0, abs=0.05)
    assert out.loc[1, "size_ratio"] > 1.2
    assert out.loc[0, "pitch_x_m"] == pytest.approx(50.0, abs=0.05)
    assert out.loc[0, "pitch_y_m"] == pytest.approx(30.0, abs=0.05)
    # The raised ball projects beyond its true position, away from the camera.
    assert out.loc[1, "pitch_y_m"] > 35.0


def test_ball_rows_without_calibration_or_ball_have_no_metres() -> None:
    h, to_image = pinhole()
    b = ball_image_rows([(50.0, 30.0, 0.0)] * 3, to_image)
    b.loc[2, ["x_px", "y_px", "diameter_px"]] = np.nan
    b.loc[2, ["ball_state"]] = "missing"
    b["det_id"] = pd.array([0, 0, None], dtype="Int64")
    table = assemble.ball_table("r", b, calibration([1, 2, 3], [True, False, True], h=h),
                                params(), FPS)  # fmt: skip
    schema.validate("ball", table)
    assert table["pitch_x_m"].notna().tolist() == [True, False, False]
    assert table["projection_reliable"].tolist() == [True, False, False]


def test_a_fast_or_large_ball_is_not_reliable() -> None:
    h, to_image = pinhole()
    pts = [(30.0 + 1.2 * i, 30.0, 0.0) for i in range(8)]  # 1.2 m a frame: 30 m/s
    table = assemble.ball_table(
        "r", ball_image_rows(pts, to_image), calibration(list(range(1, 9)), h=h), params(), FPS
    )
    assert np.nanmedian(table["speed_mps"]) == pytest.approx(30.0, abs=1.0)
    assert not table["projection_reliable"].any()
    slow = assemble.ball_table(
        "r", ball_image_rows(pts, to_image), calibration(list(range(1, 9)), h=h),
        params(ball={"v_flight_mps": 35.0}), FPS,
    )  # fmt: skip
    assert slow["projection_reliable"].all()


# ---------------------------------------------------------------------------------------
# The stage


def frame_cols(frames: list[int]) -> dict[str, Any]:
    return {
        "run_id": "r",
        "frame": frames,
        "source_frame": [f - 1 for f in frames],
        "t_s": [(f - 1) / FPS for f in frames],
    }


def write(tmp: Path, name: str, df: pd.DataFrame) -> Path:
    d = tmp / name
    schema.write_table(df, name, d)
    return d


def test_the_stage_writes_valid_tracks_and_ball(tmp_path: Path) -> None:
    frames = list(range(1, 13))
    t = pd.concat(
        [box_rows(1, [1, 2, 3, 4, 5], [500] * 5, [500] * 5),
         box_rows(2, [8, 9, 10, 11, 12], [502] * 5, [500] * 5),
         box_rows(3, frames, [900] * 12, [400] * 12)],
        ignore_index=True,
    )  # fmt: skip
    t = t.merge(pd.DataFrame(frame_cols(frames)), on="frame")
    t = t.assign(role="player", backfilled=False)
    t = t[schema.table_spec("tracklets").names]
    tt = team_rows({1: "A", 2: "unknown", 3: "referee"}).assign(
        run_id="r", shot_id=0, first_frame=1, last_frame=12, n_crops=8, fitted=True
    )
    tt.loc[1, "team_conf_raw"] = np.nan
    tt = tt[schema.table_spec("tracklet_teams").names]
    cal = calibration(frames, [f != 10 for f in frames])
    cal = cal.assign(**frame_cols(frames), shot_id=0, source="keyframe", reason="ok",
                     key_frame=cal["frame"], carry_s=0.0, key_status="accepted", loss=0.01,
                     jump_m=np.nan)  # fmt: skip
    bad = ~cal["valid"]
    cal.loc[bad, "source"], cal.loc[bad, "reason"] = "none", "carry_limit"
    cal["key_frame"] = cal["key_frame"].astype("Int64").mask(bad)
    cal.loc[bad, ["carry_s", "loss"]] = np.nan
    cal.loc[bad, "key_status"] = None
    cal["key_status"] = cal["key_status"].astype(object).where(cal["key_status"].notna(), None)
    cal = cal[schema.table_spec("calibration").names]
    ball = pd.DataFrame(
        {**frame_cols(frames), "shot_id": 0, "x_px": 600.0, "y_px": 300.0, "diameter_px": 3.0,
         "ball_state": "observed", "det_id": pd.array([0] * 12, dtype="Int64"), "score_raw": 0.7}
    )  # fmt: skip
    shots = pd.DataFrame(
        {"run_id": ["r"], "shot_id": [0], "first_frame": [1], "last_frame": [12],
         "first_source_frame": [0], "last_source_frame": [11], "shot_type": ["main_wide"],
         "live_candidate": [True], "green_share": [0.6], "box_height_share": [0.1],
         "n_boxes": [10.0]}
    )  # fmt: skip
    inputs = {
        "frames": write(tmp_path, "frames", pd.DataFrame(frame_cols(frames))),
        "shots": write(tmp_path, "shots", shots),
        "tracklets": write(tmp_path, "tracklets", t),
        "tracklet_teams": write(tmp_path, "tracklet_teams", tt),
        "calibration": write(tmp_path, "calibration", cal),
        "ball_image": write(tmp_path, "ball_image", ball),
    }
    source = SourceInfo("s", "v.mp4", "fp", "broadcast", 1920, 1080, 25.0, 12, 0.48, FPS,
                        105.0, 68.0, "", "", "unset", "unknown")  # fmt: skip
    p = {**PARAMS, "linking": {**PARAMS["linking"], "mode": "pitch", "inherit": True},
         "gap_fill_max_s": 0.2}  # fmt: skip
    ctx = StageContext("r", Path("v.mp4"), source, p, "cpu", inputs)
    out = assemble.run(ctx)
    schema.validate("tracks", out["tracks"])
    schema.validate("ball", out["ball"])
    tr = out["tracks"]
    assert set(tr.loc[tr["tracklet_id"] == 2, "track_id"]) == {1}
    assert set(tr.loc[tr["tracklet_id"] == 2, "team"]) == {"A"}
    filled = tr[tr["pos_source"] == "interpolated"]
    assert filled["frame"].tolist() == [6, 7]
    assert tr.loc[tr["frame"] == 10, "pitch_x_m"].isna().all()
    assert tr["match_track_id"].isna().all()
    assert len(out["ball"]) == 12 and out["ball"]["pitch_x_m"].notna().sum() == 11
    assert available_stages()["assemble"] is assemble.ASSEMBLE
