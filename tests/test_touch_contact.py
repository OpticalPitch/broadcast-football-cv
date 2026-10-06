"""Trajectory change, the contact baseline and the contact rule, on synthetic trajectories."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfcv.interfaces import FrameMotion
from bfcv.io import ClipInfo
from bfcv.touch.ball_series import BallSeries, fill_gaps, from_gt, from_track_rows
from bfcv.touch.config import ContactConfig, ProximityConfig
from bfcv.touch.contact import (
    TOUCH_COLUMNS,
    baseline_touches,
    body_distance_norm,
    candidate_frames,
    contact_candidates,
    segment_distance_px,
    select_touches,
    trajectory_change,
)
from bfcv.touch.gt_boxes import GtBall, GtBox
from bfcv.touch.pose import HEAD, L_BIG_TOE, L_HEEL, N_KEYPOINTS, NECK, R_BIG_TOE, R_HEEL
from bfcv.touch.run import POSE_COLUMNS

DIAM = 16.0  # px; a 0.22 m ball
# Gravity in the image for a side-on camera at 25 fps: 9.81 m/s^2 in px per frame^2.
GRAVITY = 9.81 / 25**2 / 0.22 * DIAM
CFG = ContactConfig(half_window=5, min_samples=3, min_change=0.7, nms_radius=2, max_bridge=10)
CLIP = ClipInfo("train", "SNGS-1", Path("x"), "Corner", 375)
T = np.arange(60.0)  # frame 1 is t = 0


def _series(xy: np.ndarray, observed: np.ndarray | None = None) -> BallSeries:
    observed = np.ones(len(xy), dtype=bool) if observed is None else observed
    return BallSeries(
        "SNGS-1", np.arange(1, len(xy) + 1), xy, np.where(observed, DIAM, np.nan), observed
    )


def _kink(dv_diam: float = 2.0) -> np.ndarray:
    """Straight flight at half a diameter per frame, deflected sideways on frame 31."""
    return np.stack([0.5 * DIAM * T, np.where(T > 30, dv_diam * DIAM * (T - 30), 0.0)], axis=1)


def _candidates(series: BallSeries, motion: FrameMotion | None = None) -> list[int]:
    change = trajectory_change(series, motion, CFG)
    return series.frame_idx[candidate_frames(series.frame_idx, change, CFG)].tolist()


def test_a_kink_is_found_on_its_frame_with_its_size() -> None:
    series = _series(_kink(2.0))
    change = trajectory_change(series, None, CFG)
    assert _candidates(series) == [31]
    assert np.nanmax(change) == pytest.approx(change[30])
    assert 1.0 < change[30] <= 2.0  # the fits share frame 31, so a little below 2
    assert np.isnan(change[:2]).all() and np.isnan(change[-2:]).all()  # too few on one side


def test_a_kink_below_the_bound_is_no_candidate() -> None:
    assert _candidates(_series(_kink(0.3))) == []


def test_flight_under_gravity_is_no_candidate() -> None:
    xy = np.stack([0.75 * DIAM * T, 0.5 * GRAVITY * (T - 30) ** 2], axis=1)
    assert _candidates(_series(xy)) == []


def test_noise_on_a_straight_flight_gives_no_candidate() -> None:
    rng = np.random.default_rng(0)
    line = np.stack([0.5 * DIAM * T, 0 * T], axis=1)
    n = sum(len(_candidates(_series(line + rng.normal(0, 4.0, line.shape)))) for _ in range(50))
    assert n <= 2  # 4 px of noise on a 16 px ball; with min_samples 2 this is about 17


def test_a_camera_pan_is_removed_by_the_camera_motion() -> None:
    """A ball at rest while the pan speeds up on frame 31: a kink in the image only."""
    shift = np.where(T > 30, 2.0 * DIAM, 0.2 * DIAM)  # image shift from frame i-1 to i
    xy = np.stack([100 + np.cumsum(shift), np.full(60, 300.0)], axis=1)
    H = np.tile(np.eye(3), (60, 1, 1))
    H[:, 0, 2] = shift
    valid = np.ones(60, dtype=bool)
    valid[0] = False
    motion = FrameMotion("SNGS-1", np.arange(1, 61), H, valid)
    series = _series(xy)
    assert _candidates(series) == [31]
    assert _candidates(series, motion) == []
    assert np.nanmax(trajectory_change(series, motion, CFG)) == pytest.approx(0.0, abs=1e-9)


def test_without_valid_motion_the_image_positions_are_used() -> None:
    H = np.full((60, 3, 3), np.nan)
    motion = FrameMotion("SNGS-1", np.arange(1, 61), H, np.zeros(60, dtype=bool))
    assert _candidates(_series(_kink()), motion) == [31]


def test_a_gap_at_the_touch_still_gives_one_candidate_near_it() -> None:
    observed = np.ones(60, dtype=bool)
    observed[28:33] = False  # frames 29..33
    found = _candidates(_series(_kink(), observed))
    assert len(found) == 1 and abs(found[0] - 31) <= 2


def test_bridged_positions_do_not_enter_the_fits() -> None:
    """A wrong bridge off a straight flight would be two kinks if it were fitted."""
    xy = np.stack([0.5 * DIAM * T, 0 * T], axis=1)
    observed = np.ones(60, dtype=bool)
    observed[25:30] = False
    xy[25:30, 1] = 5 * DIAM
    assert _candidates(_series(xy, observed)) == []
    assert _candidates(_series(xy)) != []


def test_candidate_frames_take_the_middle_of_a_plateau_and_local_maxima_only() -> None:
    frames = np.arange(10, 22)
    change = np.array([0.1, 0.9, 0.9, 0.9, 0.1, np.nan, 0.8, 1.5, 1.2, 0.2, 0.2, 1.0])
    # 11..13 is a plateau; 16 and 18 lie within 2 frames of the larger 17; 21 stands alone.
    assert frames[candidate_frames(frames, change, CFG)].tolist() == [12, 17, 21]
    assert len(candidate_frames(frames, np.full(12, np.nan), CFG)) == 0


def test_fill_gaps_bridges_short_runs_only() -> None:
    frames = np.arange(1, 9)
    xy = np.full((8, 2), np.nan)
    xy[1], xy[4], xy[7] = (0.0, 0.0), (30.0, 3.0), (60.0, 6.0)
    out = fill_gaps(frames, xy, max_bridge=2)
    assert np.isnan(out[0]).all()  # no position before it
    np.testing.assert_allclose(out[1:], [[10.0 * i, 1.0 * i] for i in range(7)])
    assert np.isnan(fill_gaps(frames, xy, max_bridge=1)[2:4]).all()


def test_from_gt_marks_interpolated_frames_as_not_observed() -> None:
    balls = {f: GtBall(10.0 * f, 0.0, 10.0 * f + 8, 12.0) for f in (2, 3, 6)}
    series = from_gt("SNGS-1", balls, np.arange(1, 8), max_bridge=10)
    assert series.observed.tolist() == [False, True, True, False, False, True, False]
    np.testing.assert_allclose(series.xy_px[1:6, 0], [24.0, 34.0, 44.0, 54.0, 64.0])
    assert series.diameter_px[1] == 12.0 and np.isnan(series.diameter_px[3])
    assert np.isnan(series.xy_px[[0, 6]]).all()


def test_from_track_rows_keeps_bridged_positions_and_fills_short_lost_runs() -> None:
    rows = pd.DataFrame(
        {
            "frame_idx": [5, 3, 4, 6, 7],
            "x_px": [np.nan, 10.0, 20.0, 40.0, 50.0],
            "y_px": [np.nan, 0.0, 0.0, 0.0, 0.0],
            "diameter_px": [np.nan, 16.0, np.nan, 14.0, 99.0],
            "observed": [False, True, False, True, False],
        }
    )
    series = from_track_rows("SNGS-1", rows, max_bridge=10)
    assert series.frame_idx.tolist() == [3, 4, 5, 6, 7]
    assert series.xy_px[:, 0].tolist() == [10.0, 20.0, 30.0, 40.0, 50.0]
    assert series.observed.tolist() == [True, False, False, True, False]
    assert np.isnan(series.diameter_px[[1, 2, 4]]).all()  # only measured boxes carry one


def test_baseline_attributes_each_candidate_to_the_nearest_box() -> None:
    xy = _kink()
    series = _series(xy)
    x, y = xy[30]
    boxes = {
        31: [
            GtBox(4, "player", x + 30, y - 50, x + 60, y + 50),
            GtBox(9, "player", x - 20, y - 50, x - 5, y + 50),
        ]
    }
    change = trajectory_change(series, None, CFG)
    table = baseline_touches(CLIP, series, change, boxes, CFG)
    assert list(table.columns) == TOUCH_COLUMNS
    assert table["frame_idx"].tolist() == [31] and table["track_id"].tolist() == [9]
    assert table["change_diam_per_frame"][0] == pytest.approx(change[30])
    assert table["body_point"].isna().all() and table["dist_norm"].isna().all()
    no_box = baseline_touches(CLIP, series, change, {}, CFG)
    assert no_box["track_id"].isna().all() and str(no_box["track_id"].dtype) == "Int64"
    empty = baseline_touches(CLIP, series, np.full(60, np.nan), boxes, CFG)
    assert len(empty) == 0 and list(empty.columns) == TOUCH_COLUMNS


PROX = ProximityConfig(
    max_dist=0.20,
    frame_radius=1,
    min_keypoint_score=0.3,
    min_height_ratio=0.6,
    max_height_ratio=1.6,
)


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


def test_segment_distance() -> None:
    a, b = np.array([0.0, 0.0]), np.array([10.0, 0.0])
    assert segment_distance_px(np.array([5.0, 3.0]), a, b) == pytest.approx(3.0)
    assert segment_distance_px(np.array([13.0, 4.0]), a, b) == pytest.approx(5.0)  # past the end
    assert segment_distance_px(np.array([3.0, 4.0]), a, a) == pytest.approx(5.0)  # a point


def test_body_distance_takes_the_nearest_scored_body_point_in_player_heights() -> None:
    kp, score, box = _skeleton(200.0, 300.0), np.full(N_KEYPOINTS, 0.9), _box(7, 200.0, 300.0)
    at_foot = body_distance_norm(np.array([200.0, 290.0]), kp, score, 100.0, box, PROX)
    assert at_foot == ("left_foot", pytest.approx(0.10))
    at_head = body_distance_norm(np.array([212.0, 205.0]), kp, score, 100.0, box, PROX)
    assert at_head == ("head", pytest.approx(0.12))
    # An unscored left foot leaves the right foot, 30 px to the side.
    score[L_BIG_TOE] = 0.1
    other = body_distance_norm(np.array([200.0, 300.0]), kp, score, 100.0, box, PROX)
    assert other == ("right_foot", pytest.approx(0.35))
    assert body_distance_norm(np.zeros(2), kp, np.zeros(N_KEYPOINTS), 100.0, box, PROX) is None


@pytest.mark.parametrize(("height", "usable"), [(59.0, False), (60.0, True), (160.0, True)])
def test_body_distance_needs_a_plausible_keypoint_height(height: float, usable: bool) -> None:
    kp, score, box = _skeleton(200.0, 300.0), np.full(N_KEYPOINTS, 0.9), _box(7, 200.0, 300.0)
    found = body_distance_norm(np.array([200.0, 300.0]), kp, score, height, box, PROX)
    assert (found is not None) == usable
    too_tall = body_distance_norm(np.array([200.0, 300.0]), kp, score, 161.0, box, PROX)
    no_box = body_distance_norm(np.array([200.0, 300.0]), kp, score, 100.0, None, PROX)
    no_height = body_distance_norm(np.array([200.0, 300.0]), kp, score, np.nan, box, PROX)
    assert too_tall is None and no_box is None and no_height is None


def test_rule_keeps_a_kink_at_a_foot_and_gives_it_to_the_nearer_player() -> None:
    series = _series(_kink())
    change = trajectory_change(series, None, CFG)
    x, y = series.xy_px[30]
    # Player 4 has a foot 12 px from the ball on frame 31, player 9 one 35 px away.
    pose = _pose_rows([(31, 9, x + 80, y), (31, 4, x + 12, y), (20, 9, 0.0, 0.0)])
    boxes = {31: [_box(9, x + 80, y), _box(4, x + 12, y)], 20: [_box(9, 0.0, 0.0)]}
    candidates = contact_candidates(CLIP, series, change, pose, boxes, CFG, PROX)
    assert list(candidates.columns) == TOUCH_COLUMNS
    assert candidates["frame_idx"].tolist() == [31]
    assert candidates["track_id"].tolist() == [4]
    assert candidates["body_point"].tolist() == ["left_foot"]
    assert candidates["dist_norm"][0] == pytest.approx(0.07)  # 12 px less the 5 px half foot
    assert len(select_touches(candidates, 0.7, 0.20)) == 1
    assert len(select_touches(candidates, 0.7, 0.05)) == 0
    assert len(select_touches(candidates, 5.0, 0.20)) == 0


def test_rule_uses_the_frames_next_to_the_candidate() -> None:
    series = _series(_kink())
    change = trajectory_change(series, None, CFG)
    x, y = series.xy_px[31]  # the ball on frame 32
    pose = _pose_rows([(32, 4, x, y)])
    candidates = contact_candidates(CLIP, series, change, pose, {32: [_box(4, x, y)]}, CFG, PROX)
    assert candidates["track_id"].tolist() == [4] and candidates["dist_norm"][0] == 0.0
    late = _pose_rows([(33, 4, *series.xy_px[32])])
    boxes = {33: [_box(4, *series.xy_px[32])]}
    far = contact_candidates(CLIP, series, change, late, boxes, CFG, PROX)
    assert far["dist_norm"].isna().all()


def test_rule_drops_a_kink_with_no_player_at_the_ball() -> None:
    series = _series(_kink())
    change = trajectory_change(series, None, CFG)
    x, y = series.xy_px[30]
    pose = _pose_rows([(31, 4, x + 200, y)])  # the nearest posed player is 2 heights away
    candidates = contact_candidates(
        CLIP, series, change, pose, {31: [_box(4, x + 200, y)]}, CFG, PROX
    )
    assert candidates["track_id"].tolist() == [4] and candidates["dist_norm"][0] > 1.5
    assert len(select_touches(candidates, CFG.min_change, PROX.max_dist)) == 0
    # No pose at all: the candidate stays in the table without a player and is no touch.
    none = contact_candidates(CLIP, series, change, _pose_rows([]), {}, CFG, PROX)
    assert none["frame_idx"].tolist() == [31] and none["track_id"].isna().all()
    assert len(select_touches(none, CFG.min_change, PROX.max_dist)) == 0
