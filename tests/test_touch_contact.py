"""Trajectory change and the contact baseline, on synthetic image-plane trajectories."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfcv.interfaces import FrameMotion
from bfcv.io import ClipInfo
from bfcv.touch.ball_series import BallSeries, fill_gaps, from_gt, from_track_rows
from bfcv.touch.config import ContactConfig
from bfcv.touch.contact import (
    TOUCH_COLUMNS,
    baseline_touches,
    candidate_frames,
    trajectory_change,
)
from bfcv.touch.gt_boxes import GtBall, GtBox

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
