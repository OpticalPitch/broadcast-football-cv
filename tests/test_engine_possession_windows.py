"""Condition E's inputs (``bfcv.engine.possession_windows``; ``docs/plans/ACTIVE.md``,
section 5.18): labels to a per-frame reference, the input coverage table, and the crop
sheets behind the team mapping. Constructed scenes only, no real window."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from test_engine_possession import Scene, dribble

from bfcv.engine import possession_windows as pw
from bfcv.engine.run import EngineError

FPS = 25.0


def views(*rows: tuple[float, float, str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["start_s", "end_s", "view"])


def states(*rows: tuple[float, float, str] | tuple[float, float, str, bool]) -> pd.DataFrame:
    full = [(*r, False) if len(r) == 3 else r for r in rows]
    return pd.DataFrame(full, columns=["start_s", "end_s", "state", "keeper"])


def test_the_reference_is_the_label_at_each_frames_time() -> None:
    t = np.arange(10) / 10
    ref = pw.label_reference(
        views((0.0, 0.5, "live"), (0.5, 0.7, "replay"), (0.7, 0.8, "other_view"),
              (0.8, 1.0, "live")),
        states((0.0, 0.2, "A"), (0.2, 0.3, "loose"), (0.3, 0.4, "contested"),
               (0.4, 0.5, "stopped"), (0.8, 0.9, "B"), (0.9, 1.0, "unknown")),
        t,
    )  # fmt: skip
    assert ref.state.tolist() == [
        "A", "A", "unattributed", "contested", "stopped",
        "non_live", "non_live", "non_live", "B", "unreferenced",
    ]  # fmt: skip
    # One segment per live interval; none on non-live time.
    assert ref.segment.tolist() == [0, 0, 0, 0, 0, -1, -1, -1, 1, 1]
    assert ref.live.tolist() == [True] * 5 + [False] * 3 + [True] * 2


def test_a_cut_between_two_live_intervals_starts_a_new_segment() -> None:
    t = np.arange(4) / 10
    ref = pw.label_reference(
        views((0.0, 0.2, "live"), (0.2, 0.4, "live")), states((0.0, 0.2, "A"), (0.2, 0.4, "B")), t
    )
    assert ref.segment.tolist() == [0, 0, 1, 1]


def test_a_label_time_rounded_up_to_the_millisecond_still_holds_its_frame() -> None:
    # A boundary set on the frame at 35.816667 s is written 35.817.
    t = np.array([35.783333, 35.816667])
    ref = pw.label_reference(
        views((0.0, 60.0, "live")), states((0.0, 35.817, "A"), (35.817, 60.0, "B")), t
    )
    assert ref.state.tolist() == ["A", "B"]


def test_frames_after_the_last_label_and_unknown_views_are_not_scored() -> None:
    t = np.array([0.0, 0.5, 0.96])
    ref = pw.label_reference(
        views((0.0, 0.5, "live"), (0.5, 0.9, "unknown")), states((0.0, 0.5, "A")), t
    )
    assert ref.state.tolist() == ["A", "unreferenced", "unreferenced"]
    assert ref.live.tolist() == [True, False, False]


def test_a_live_frame_without_a_possession_label_is_an_error() -> None:
    with pytest.raises(EngineError, match="no possession label"):
        pw.label_reference(views((0.0, 1.0, "live")), states((0.0, 0.5, "A")), np.array([0.7]))


def test_keeper_spells_are_numbered_on_their_frames() -> None:
    t = np.arange(6) / 10
    ref = pw.label_reference(
        views((0.0, 0.6, "live")),
        states((0.0, 0.2, "A"), (0.2, 0.4, "B", True), (0.4, 0.5, "B"), (0.5, 0.6, "A", True)),
        t,
    )
    assert ref.keeper.tolist() == [-1, -1, 0, 0, -1, 1]


# ---------------------------------------------------------------------------------------
# Windows


def window(scene: Scene, *labels: tuple[float, float, str], match: str = "m") -> pw.Window:
    end = scene.seconds
    v = [(0.0, end, "live")]
    frames = scene.frames_table()
    ref = pw.label_reference(views(*v), states(*labels), frames["t_s"].to_numpy())
    return pw.Window(f"{match}_00001", match, frames, scene.shots_table(), scene.tracks_table(),
                     scene.ball_table(), ref, FPS, (105.0, 68.0), 1080.0)  # fmt: skip


def test_a_match_is_the_window_id_without_its_start() -> None:
    assert pw.match_of("npl_vic_01825") == "npl_vic"


def test_input_seconds_count_each_input_on_reference_team_time() -> None:
    scene = Scene(4.0, shots=((0.0, 3.0, "main_wide"), (3.0, 4.0, "close")))
    dribble(scene, 1, "A")
    scene.no_ball((1.0, 2.0))
    scene.invalid_calibration((2.0, 3.0))
    # The last second of the reference is A too, but the engine calls it a close-up.
    w = window(scene, (0.0, 0.2, "stopped"), (0.2, 4.0, "A"))
    s = pw.input_seconds(w, gaps=(0.5, 1.5))
    assert s["ref_ab_s"] == pytest.approx(3.8)
    assert s["main_wide_s"] == pytest.approx(2.8)
    assert s["ball_observed_s"] == pytest.approx(2.8)  # 0.2 to 1 s and 2 to 4 s
    assert s["calib_valid_s"] == pytest.approx(2.8)
    # Metres until 0.96 s, held 0.5 s; from 2 s the ball has no metres; the close-up is
    # another shot, where the ball has metres again.
    assert s["ball_metres_0.5_s"] == pytest.approx(0.8 + 0.5 + 1.0, abs=0.041)
    assert s["ball_metres_1.5_s"] == pytest.approx(0.8 + 1.5 + 1.0, abs=0.041)
    assert s["ref_live_s"] == pytest.approx(4.0)
    assert s["calib_valid_live_s"] == pytest.approx(3.0)
    assert s["ball_observed_live_s"] == pytest.approx(3.0)


def test_input_table_pools_seconds_not_shares() -> None:
    per = {
        "x_1": {"ref_ab_s": 10.0, "main_wide_s": 10.0, "ref_a_s": 10.0, "ref_b_s": 0.0},
        "x_2": {"ref_ab_s": 30.0, "main_wide_s": 0.0, "ref_a_s": 9.0, "ref_b_s": 21.0},
        "y_1": {"ref_ab_s": 10.0, "main_wide_s": 10.0, "ref_a_s": 5.0, "ref_b_s": 5.0},
    }
    table = pw.input_table(per, without_match="x")
    assert table.loc["pooled", "main_wide"] == pytest.approx(20 / 50)
    assert table.loc["pooled_without_x", "main_wide"] == 1.0
    assert table.loc["x_2", "main_wide"] == 0.0
    # Naming the window's team with more of the ball, and the match's (labels only).
    assert table.loc["pooled", "dominant_by_window"] == pytest.approx((10 + 21 + 5) / 50)
    assert table.loc["pooled", "dominant_by_match"] == pytest.approx((21 + 5) / 50)


# ---------------------------------------------------------------------------------------
# Team mapping


def test_the_mapping_hash_ignores_order_and_sees_every_letter() -> None:
    a = pw.mapping_sha256({"w1": "A", "w2": "B"})
    assert a == pw.mapping_sha256({"w2": "B", "w1": "A"})
    assert a != pw.mapping_sha256({"w1": "B", "w2": "B"})


def test_teams_are_renamed_only_where_the_engines_a_is_the_labels_b() -> None:
    states_ = np.array(["A", "B", "contested", "unknown"])
    assert pw.to_label_teams(states_, "A").tolist() == states_.tolist()
    assert pw.to_label_teams(states_, "B").tolist() == ["B", "A", "contested", "unknown"]


def team_scene() -> Scene:
    scene = Scene(2.0, shots=((0.0, 1.0, "main_wide"), (1.0, 2.0, "close")))
    for k in range(3):
        scene.player(1 + k, "A", (10.0 + 10 * k, 8.0))
        scene.player(11 + k, "B", (10.0 + 10 * k, 16.0))
    scene.player(20, "referee", (25.0, 12.0))
    scene.player(21, "unknown", (28.0, 12.0))
    return scene


def test_crop_rows_are_seeded_distinct_players_of_live_shots() -> None:
    scene = team_scene()
    rows = pw.crop_rows(scene.tracks_table(), scene.shots_table(), n=12, seed=42)
    assert rows.groupby("team").size().to_dict() == {"A": 12, "B": 12}
    assert rows["frame"].max() <= 25 and not rows.duplicated(["frame", "track_id"]).any()
    pd.testing.assert_frame_equal(
        rows, pw.crop_rows(scene.tracks_table(), scene.shots_table(), n=12, seed=42)
    )
    other = pw.crop_rows(scene.tracks_table(), scene.shots_table(), n=12, seed=1)
    assert not rows.equals(other)


def test_crop_rows_take_all_of_a_small_cluster() -> None:
    scene = Scene(0.2)
    scene.player(1, "A", (10.0, 8.0))
    rows = pw.crop_rows(scene.tracks_table(), scene.shots_table(), n=12, seed=42)
    assert len(rows) == 5 and set(rows["team"]) == {"A"}


def test_the_sheet_shows_cluster_a_above_cluster_b(tmp_path: Path) -> None:
    # Team A in red at y = 8 m (80 px), team B in blue at y = 16 m (160 px).
    scene = team_scene()
    image = np.zeros((200, 400, 3), np.uint8)
    image[20:81] = (0, 0, 255)
    image[100:161] = (255, 0, 0)
    rows = pw.crop_rows(scene.tracks_table(), scene.shots_table(), n=4, seed=42)
    sheet = pw.draw_sheet(rows, {int(f): image for f in rows["frame"]}, "w1", n=4)
    path = tmp_path / "sheet.png"
    assert cv2.imwrite(str(path), sheet)
    half = sheet.shape[0] // 2
    red = (sheet[:, :, 2] > 200) & (sheet[:, :, 0] < 50)
    blue = (sheet[:, :, 0] > 200) & (sheet[:, :, 2] < 50)
    assert red[:half].sum() > 1000 and not red[half:].any()
    assert blue[half:].sum() > 1000 and not blue[:half].any()


def test_a_ball_position_is_not_held_across_a_cut() -> None:
    scene = Scene(2.0, shots=((0.0, 1.0, "main_wide"), (1.0, 2.0, "main_wide")))
    dribble(scene, 1, "A")
    scene.no_ball((1.0, 2.0))
    s = pw.input_seconds(window(scene, (0.0, 2.0, "A")), gaps=(0.5,))
    assert s["ball_metres_0.5_s"] == pytest.approx(1.0)
