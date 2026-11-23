"""Per-frame features of the touch classifier, on synthetic trajectories and poses."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from bfcv.touch.ball_series import BallSeries
from bfcv.touch.config import ContactConfig, FeatureConfig, ProximityConfig
from bfcv.touch.contact import BODY_DISTANCE_COLUMNS, body_distances, trajectory_change
from bfcv.touch.features import (
    feature_columns,
    feature_groups,
    frame_features,
    frame_targets,
)
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.labels import TouchWindow
from bfcv.touch.pose import HEAD, L_BIG_TOE, L_HEEL, N_KEYPOINTS, NECK, R_BIG_TOE, R_HEEL
from bfcv.touch.run import POSE_COLUMNS

DIAM = 16.0  # px; a 0.22 m ball
CONTACT = ContactConfig(half_window=5, min_samples=3, min_change=0.7, nms_radius=2, max_bridge=10)
PROX = ProximityConfig(
    max_dist=0.20,
    frame_radius=1,
    min_keypoint_score=0.3,
    min_height_ratio=0.6,
    max_height_ratio=1.6,
)
CFG = FeatureConfig(
    half_windows=(5, 3), offsets=(1, 2, 3), peak_radius=2, proximity_radii=(1, 2), trend_offset=3
)
T = np.arange(60.0)  # frame 1 is t = 0
WINDOW = TouchWindow("train", "SNGS-1", 6, 55)


def _series(xy: np.ndarray, observed: np.ndarray | None = None, first_frame: int = 1) -> BallSeries:
    observed = np.ones(len(xy), dtype=bool) if observed is None else observed
    frames = np.arange(first_frame, first_frame + len(xy))
    return BallSeries("SNGS-1", frames, xy, np.where(observed, DIAM, np.nan), observed)


def _kink(dv_diam: float = 2.0) -> np.ndarray:
    """Straight flight at half a diameter per frame, deflected sideways on frame 31."""
    return np.stack([0.5 * DIAM * T, np.where(T > 30, dv_diam * DIAM * (T - 30), 0.0)], axis=1)


def _skeleton(foot_x: float, foot_y: float) -> np.ndarray:
    """(26, 2) keypoints of a 100 px player: left foot at the given point, head 90 px above."""
    kp = np.full((N_KEYPOINTS, 2), -1000.0)
    kp[L_HEEL], kp[L_BIG_TOE] = (foot_x - 5, foot_y), (foot_x + 5, foot_y)
    kp[R_HEEL], kp[R_BIG_TOE] = (foot_x - 45, foot_y), (foot_x - 35, foot_y)
    kp[HEAD], kp[NECK] = (foot_x, foot_y - 100), (foot_x, foot_y - 85)
    return kp


def _box(track_id: int, foot_x: float, foot_y: float) -> GtBox:
    return GtBox(track_id, "player", foot_x - 50, foot_y - 100, foot_x + 10, foot_y)


def _pose_rows(players: list[tuple[int, int, float, float]], score: float = 0.9) -> pd.DataFrame:
    """Pose rows for ``(frame, track_id, foot_x, foot_y)``, 100 px keypoint height."""
    rows = []
    for frame, track_id, foot_x, foot_y in players:
        flat = np.concatenate([_skeleton(foot_x, foot_y), np.full((N_KEYPOINTS, 1), score)], axis=1)
        rows.append(
            ["train", "SNGS-1", "Corner", frame, track_id, 1, 0.0, 100.0, 100.0, *flat.ravel()]
        )
    return pd.DataFrame(rows, columns=POSE_COLUMNS)


def _features(
    series: BallSeries,
    pose: pd.DataFrame | None = None,
    boxes: dict[int, list[GtBox]] | None = None,
    window: TouchWindow = WINDOW,
) -> pd.DataFrame:
    pose = _pose_rows([]) if pose is None else pose
    return frame_features(window, series, None, pose, boxes or {}, CONTACT, PROX, CFG).set_index(
        "frame_idx"
    )


def test_columns_are_the_two_groups_and_cover_the_window_only() -> None:
    table = frame_features(WINDOW, _series(_kink()), None, _pose_rows([]), {}, CONTACT, PROX, CFG)
    groups = feature_groups(CFG)
    assert list(groups) == ["trajectory", "proximity", "pose", "box"]
    assert list(table.columns) == ["frame_idx", *groups["trajectory"], *groups["proximity"]]
    assert feature_columns(CFG) == list(table.columns[1:])
    assert len(set(table.columns)) == len(table.columns)
    assert table["frame_idx"].tolist() == list(range(6, 56))
    assert (table.dtypes[1:] == "float64").all()
    assert not any("frame" in c and c != "frames_to_observed" for c in feature_columns(CFG))


def test_change_features_peak_at_the_kink() -> None:
    series = _series(_kink(2.0))
    f = _features(series)
    change = trajectory_change(series, None, CONTACT)
    np.testing.assert_array_equal(f["change_w5"].to_numpy(), change[5:55])
    assert f["change_w5"].idxmax() == 31 and f["change_w3"].idxmax() == 31
    # The value a frame earlier and later, seen from the neighbouring frames.
    assert f.loc[32, "change_w5_m1"] == f.loc[31, "change_w5"] == f.loc[30, "change_w5_p1"]
    assert f.loc[31, "change_w5_peak"] > 0 > f.loc[30, "change_w5_peak"]
    assert f.loc[31, "change_w3_peak"] > 0


def test_speeds_and_turn_at_the_kink_and_on_the_straight() -> None:
    f = _features(_series(_kink(2.0)))
    # Before the kink 0.5 diameters per frame along x; after it 2.0 more along y.
    assert f.loc[20, "speed_before"] == pytest.approx(0.5)
    assert f.loc[20, "speed_after"] == pytest.approx(0.5)
    assert f.loc[20, "speed_balance"] == pytest.approx(0.0, abs=1e-9)
    assert f.loc[20, "turn_angle"] == pytest.approx(0.0, abs=1e-6)
    assert f.loc[45, "speed_after"] == pytest.approx(np.hypot(0.5, 2.0))
    assert f.loc[31, "speed_after"] > f.loc[31, "speed_before"]
    assert f.loc[31, "speed_balance"] > 0.3
    assert f.loc[31, "turn_angle"] > 1.0  # the ball turns by more than 60 degrees


def test_a_resting_ball_has_no_turn_angle_and_no_balance() -> None:
    f = _features(_series(np.tile([100.0, 200.0], (60, 1))))
    assert f.loc[30, "speed_before"] == 0.0 and f.loc[30, "change_w5"] == 0.0
    assert np.isnan(f.loc[30, "turn_angle"]) and np.isnan(f.loc[30, "speed_balance"])


def test_observation_features_follow_a_gap() -> None:
    observed = np.ones(60, dtype=bool)
    observed[27:34] = False  # frames 28..34
    f = _features(_series(_kink(), observed))
    assert f.loc[20, "ball_observed"] == 1.0 and f.loc[31, "ball_observed"] == 0.0
    assert f.loc[[27, 28, 31, 34, 35], "frames_to_observed"].tolist() == [0.0, 1.0, 4.0, 1.0, 0.0]
    assert f.loc[20, "n_observed_before"] == 6.0 and f.loc[20, "n_observed_after"] == 6.0
    # Frame 31: the fit before it has frames 26 and 27, the fit after it 35 and 36.
    assert f.loc[31, "n_observed_before"] == 2.0 and f.loc[31, "n_observed_after"] == 2.0
    assert np.isnan(f.loc[31, "change_w5"]) and np.isnan(f.loc[31, "speed_before"])
    assert f.loc[20, "diameter_px"] == DIAM
    unobserved = _features(_series(_kink(), np.zeros(60, dtype=bool)))
    assert unobserved["frames_to_observed"].isna().all()
    assert unobserved["diameter_px"].isna().all()


def test_body_distances_give_every_scored_body_point_of_every_posed_player() -> None:
    series = _series(_kink())
    x, y = series.xy_px[30]
    pose = _pose_rows([(31, 4, x + 12, y), (31, 9, x + 80, y), (99, 4, x, y)])
    boxes = {31: [_box(4, x + 12, y), _box(9, x + 80, y)], 99: [_box(4, x, y)]}
    table = body_distances(series, pose, boxes, PROX)
    assert list(table.columns) == BODY_DISTANCE_COLUMNS
    assert set(table["frame_idx"]) == {31}  # frame 99 has no ball position
    assert len(table) == 6  # two players, two feet and the head each
    left = table[(table["track_id"] == 4) & (table["body_point"] == "left_foot")]
    assert left["dist_norm"].item() == pytest.approx(0.07)  # 12 px less the 5 px half foot
    # A pose outside the height bound is not usable.
    short = pose.assign(keypoint_height_px=10.0)
    assert len(body_distances(series, short, boxes, PROX)) == 0
    empty = body_distances(series, _pose_rows([]), {}, PROX)
    assert len(empty) == 0 and list(empty.columns) == BODY_DISTANCE_COLUMNS


def test_proximity_features_of_a_foot_at_the_ball() -> None:
    series = _series(_kink())
    x, y = series.xy_px[30]
    # Player 4 has a foot 12 px from the ball on frame 31, player 9 one 80 px away.
    pose = _pose_rows([(31, 4, x + 12, y), (31, 9, x + 80, y)])
    boxes = {31: [_box(4, x + 12, y), _box(9, x + 80, y)]}
    f = _features(series, pose, boxes)
    assert f.loc[31, "foot_dist"] == pytest.approx(0.07)
    assert f.loc[31, "foot_dist_2"] == pytest.approx(0.35)  # the right foot of player 9
    assert f.loc[31, "head_dist"] == pytest.approx(np.hypot(12, 85) / 100)
    assert f.loc[31, "pose_usable"] == 1.0 and f.loc[30, "pose_usable"] == 0.0
    # No pose on the neighbouring frames: only the windowed minima see frame 31.
    assert np.isnan(f.loc[30, "foot_dist"])
    assert f.loc[30, "foot_dist_r1"] == f.loc[32, "foot_dist_r1"] == pytest.approx(0.07)
    assert np.isnan(f.loc[29, "foot_dist_r1"]) and f.loc[29, "foot_dist_r2"] == pytest.approx(0.07)
    assert np.isnan(f.loc[31, "foot_approach"]) and np.isnan(f.loc[31, "foot_depart"])
    # The ball is inside the box of player 4 at its bottom edge, 30 px left of player 9's.
    assert f.loc[31, "box_dist"] == 0.0
    assert f.loc[31, "box_dist_2"] == pytest.approx(0.30)
    assert f.loc[31, "ball_height_in_box"] == pytest.approx(1.0)
    assert np.isnan(f.loc[30, "box_dist"])


def test_foot_trend_is_positive_when_the_foot_comes_to_the_ball_and_leaves() -> None:
    series = _series(np.tile([500.0, 300.0], (60, 1)))
    # The left foot of player 4 is 40 px from the ball on frames 28 and 34, 10 px on 31;
    # the right foot is further away on each.
    feet = [(28, 455.0), (31, 485.0), (34, 455.0)]
    pose = _pose_rows([(frame, 4, foot_x, 300.0) for frame, foot_x in feet])
    boxes = {frame: [_box(4, foot_x, 300.0)] for frame, foot_x in feet}
    f = _features(series, pose, boxes)
    assert f.loc[31, "foot_approach"] == pytest.approx(0.30)
    assert f.loc[31, "foot_depart"] == pytest.approx(0.30)
    assert f.loc[34, "foot_approach"] == pytest.approx(-0.30)
    assert np.isnan(f.loc[31, "foot_dist_2"]) and np.isnan(f.loc[31, "box_dist_2"])


def test_without_pose_and_boxes_the_proximity_group_is_empty() -> None:
    f = _features(_series(_kink()))
    proximity = [c for c in feature_groups(CFG)["proximity"] if c != "pose_usable"]
    assert f[proximity].isna().all().all()
    assert (f["pose_usable"] == 0.0).all()
    assert f["change_w5"].notna().any()


def test_a_frame_without_a_ball_position_has_no_proximity() -> None:
    xy = _kink()
    xy[30] = np.nan
    observed = np.ones(60, dtype=bool)
    observed[30] = False
    x, y = _kink()[30]
    f = _features(_series(xy, observed), _pose_rows([(31, 4, x, y)]), {31: [_box(4, x, y)]})
    assert np.isnan(f.loc[31, "foot_dist"]) and np.isnan(f.loc[31, "box_dist"])
    assert f.loc[31, "pose_usable"] == 0.0


def test_features_do_not_depend_on_the_absolute_frame_index() -> None:
    xy = _kink()
    x, y = xy[30]
    shift = 400
    tables = []
    for first in (1, 1 + shift):
        frame = 30 + first
        pose = _pose_rows([(frame, 4, x + 12, y), (frame + 1, 9, x + 40, y)])
        boxes = {frame: [_box(4, x + 12, y)], frame + 1: [_box(9, x + 40, y)]}
        window = replace(WINDOW, start_frame=5 + first, end_frame=54 + first)
        tables.append(_features(_series(xy, first_frame=first), pose, boxes, window))
    assert (tables[1].index - tables[0].index == shift).all()
    pd.testing.assert_frame_equal(
        tables[0].reset_index(drop=True), tables[1].reset_index(drop=True), check_exact=True
    )


def test_frame_targets_mark_the_frames_around_each_label() -> None:
    frames = np.arange(10, 30)
    target = frame_targets(frames, [12, 20, 21, 40], radius=2)
    assert frames[target].tolist() == [10, 11, 12, 13, 14, 18, 19, 20, 21, 22, 23]
    assert frame_targets(frames, [12], radius=0).sum() == 1
    assert not frame_targets(frames, [], radius=2).any()


def test_pose_and_box_are_the_two_parts_of_proximity() -> None:
    groups = feature_groups(CFG)
    assert groups["box"] == ["box_dist", "box_dist_2", "ball_height_in_box"]
    assert sorted(groups["pose"] + groups["box"]) == sorted(groups["proximity"])
    assert not set(groups["pose"]) & set(groups["box"])
    assert len(groups["pose"]) == 11
    # The table keeps its columns: trajectory then proximity, as before the L1 pose round.
    assert feature_columns(CFG) == groups["trajectory"] + groups["proximity"]


def test_the_columns_without_pose_do_not_read_the_pose_table() -> None:
    xy = _kink()
    players, boxes = [], {}
    for frame in range(25, 40):
        x, y = xy[frame - 1]
        players += [(frame, 4, x + 12, y), (frame, 9, x + 40, y + 5)]
        boxes[frame] = [_box(4, x + 12, y), _box(9, x + 40, y + 5)]
    groups = feature_groups(CFG)
    with_pose = _features(_series(xy), _pose_rows(players), boxes)
    without = _features(_series(xy), None, boxes)
    kept = groups["trajectory"] + groups["box"]
    pd.testing.assert_frame_equal(with_pose[kept], without[kept])
    assert with_pose["box_dist"].notna().any()
    assert with_pose["foot_dist"].notna().any() and without["foot_dist"].isna().all()
