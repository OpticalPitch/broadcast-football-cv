"""Cut point 3 helpers against the verbatim thesis code, exact equality."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from thesis_ref import pipeline_core as thesis

from bfcv.ball import (
    PITCH_CORNERS_M,
    BallConfig,
    ClickFallbackLocator,
    GatedBallLocator,
    KalmanBallConfig,
    KalmanBallTracker,
    ThesisBallLocator,
    box_centre,
    interpolate_gaps,
    pitch_gate,
    resting_position,
)
from bfcv.interfaces import (
    BallPosition,
    BallTracker,
    BallTrackFilter,
    Detections,
    Homographies,
)
from bfcv.io import BallClick
from bfcv.pipeline import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
BALL_CONFIG = load_config(REPO_ROOT / "configs" / "thesis_baseline.yaml").ball
TRACK_CONFIG = load_config(REPO_ROOT / "configs" / "pipeline_ball_track.yaml").ball_track


def _random_ball(rng: np.random.Generator, n_frames: int, keep: float) -> pd.DataFrame:
    """Ball rows on a random subset of frames ``1..n_frames``, with gaps of any size."""
    frames = np.flatnonzero(rng.random(n_frames) < keep) + 1
    return pd.DataFrame(
        {
            "frame_idx": frames,
            "x_pitch": rng.uniform(0, 105, len(frames)),
            "y_pitch": rng.uniform(0, 68, len(frames)),
        }
    )


@pytest.mark.parametrize("seed", range(20))
def test_interpolate_and_rest_match_thesis(seed: int) -> None:
    rng = np.random.default_rng(seed)
    ball = _random_ball(rng, int(rng.integers(1, 250)), float(rng.uniform(0.02, 0.9)))
    if seed % 3 == 0:
        ball = ball.sample(frac=1.0, random_state=seed)  # unsorted input

    expected = thesis.interpolate_ball_gaps(ball.copy(), max_gap=5)
    actual = interpolate_gaps(ball.copy(), BALL_CONFIG.max_interp_gap)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)

    if expected.empty:
        return
    assert resting_position(actual, BALL_CONFIG) == thesis.compute_setpiece_ball_position(expected)


@pytest.mark.parametrize(
    "frames",
    [
        [1, 2, 3],  # frame 1 wins
        [2, 4, 5, 9],  # median of frames 1..5
        [3, 5],  # median of frames 1..5, interpolated frame 4 included
        [7, 14, 20],  # no frame in 1..5: median of all, gap of 6 left open
        [30],
    ],
)
def test_rest_priority_matches_thesis(frames: list[int]) -> None:
    rng = np.random.default_rng(len(frames))
    ball = pd.DataFrame(
        {
            "frame_idx": frames,
            "x_pitch": rng.uniform(0, 105, len(frames)),
            "y_pitch": rng.uniform(0, 68, len(frames)),
        }
    )
    expected = thesis.interpolate_ball_gaps(ball.copy(), max_gap=5)
    actual = interpolate_gaps(ball.copy(), BALL_CONFIG.max_interp_gap)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert resting_position(actual, BALL_CONFIG) == thesis.compute_setpiece_ball_position(expected)


def test_empty_ball_matches_thesis() -> None:
    empty = pd.DataFrame(columns=["frame_idx", "x_pitch", "y_pitch"])
    pd.testing.assert_frame_equal(
        interpolate_gaps(empty.copy(), 5), thesis.interpolate_ball_gaps(empty.copy(), 5)
    )
    with pytest.raises(ValueError):
        resting_position(empty, BALL_CONFIG)


def test_box_centre_matches_detect_ball_frame() -> None:
    rng = np.random.default_rng(10)
    x1 = rng.uniform(-20, 1920, 500)
    y1 = rng.uniform(-20, 1080, 500)
    xyxy = np.column_stack([x1, y1, x1 + rng.uniform(0, 30, 500), y1 + rng.uniform(0, 30, 500)])
    xyxy = xyxy.astype(np.float32)
    # detect_ball_frame, lines computing x_center and y_center
    expected = np.column_stack([(xyxy[:, 0] + xyxy[:, 2]) / 2.0, (xyxy[:, 1] + xyxy[:, 3]) / 2.0])
    actual = box_centre(xyxy.astype(np.float64))
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)


def _identity_homographies(frames: list[int], valid: list[bool]) -> Homographies:
    """Pixels map to metres one to one, so a box centre is its pitch position."""
    return Homographies(
        clip_id="clip",
        frame_idx=np.array(frames, dtype=np.int64),
        H=np.stack([np.eye(3) if ok else np.full((3, 3), np.nan) for ok in valid]),
        valid=np.array(valid),
    )


def _detections(rows: list[tuple[int, float, float, float]]) -> Detections:
    """Square 2 px ball boxes from ``(frame_idx, centre_x, centre_y, score)``."""
    frame, cx, cy, score = (np.array(col) for col in zip(*rows, strict=True))
    return Detections(
        frame_idx=frame.astype(np.int64),
        bbox_xyxy_px=np.column_stack([cx - 1, cy - 1, cx + 1, cy + 1]).astype(np.float64),
        score=score.astype(np.float64),
        class_id=np.ones(len(rows), dtype=np.int64),
    )


def test_locator_best_box_valid_frames_and_bounds() -> None:
    detections = _detections(
        [
            (1, 200.0, 30.0, 0.9),  # frame 1: highest score is off the pitch, dropped
            (1, 10.0, 10.0, 0.5),
            (2, 20.0, 20.0, 0.7),  # frame 2: tie, first box wins
            (2, 90.0, 60.0, 0.7),
            (3, 30.0, 30.0, 0.9),  # frame 3: no valid homography
            (4, 40.0, 40.0, 0.8),
        ]
    )
    homographies = _identity_homographies([1, 2, 3, 4], [True, True, False, True])
    locator = ThesisBallLocator(BALL_CONFIG)
    assert isinstance(locator, BallTracker)

    ball = locator.locate("clip", detections, homographies)
    assert ball is not None
    # Frame 1 dropped, so the median over frames 2..4 (frame 3 interpolated).
    assert (ball.x_m, ball.y_m) == (30.0, 30.0)
    assert (ball.n_raw_detections, ball.n_interpolated, ball.autonomous) == (2, 1, True)


def test_locator_without_ball_on_pitch_returns_none() -> None:
    detections = _detections([(1, 200.0, 30.0, 0.9), (2, 50.0, 30.0, 0.9)])
    homographies = _identity_homographies([1, 2], [True, False])
    assert ThesisBallLocator(BALL_CONFIG).locate("clip", detections, homographies) is None


def test_ball_config_from_dict() -> None:
    cfg = BallConfig.from_dict({"max_interp_gap": "3", "rest_frame": 2, "rest_window_end": 8})
    assert cfg == BallConfig(max_interp_gap=3, rest_frame=2, rest_window_end=8)


def test_gated_locator_takes_best_box_inside_the_margin() -> None:
    detections = _detections(
        [
            (1, 106.5, 30.0, 0.9),  # 1.5 m past the goal line: kept, highest score
            (1, 50.0, 30.0, 0.5),
            (2, 107.5, 30.0, 0.9),  # 2.5 m past: dropped, the next box wins
            (2, 60.0, 30.0, 0.4),
        ]
    )
    homographies = _identity_homographies([1, 2], [True, True])
    locator = GatedBallLocator(BALL_CONFIG, pitch_margin_m=2.0, corner_radius_m=None)
    assert isinstance(locator, BallTracker)

    ball = locator.locate("clip", detections, homographies)
    assert ball is not None
    assert (ball.x_m, ball.y_m) == (106.5, 30.0)  # rest frame 1
    assert (ball.n_raw_detections, ball.n_interpolated, ball.autonomous) == (2, 0, True)


def test_gated_locator_corner_gate_drops_the_penalty_spot() -> None:
    detections = _detections(
        [
            (1, 94.0, 34.0, 0.4),  # penalty spot, higher score
            (1, 104.0, 67.0, 0.3),  # 1.4 m from the corner (105, 68)
            (2, 94.0, 34.0, 0.4),  # only the spot: frame dropped
            (3, 103.0, 1.0, 0.3),  # other corner, 2.2 m away
        ]
    )
    homographies = _identity_homographies([1, 2, 3], [True, True, True])
    locator = GatedBallLocator(BALL_CONFIG, pitch_margin_m=2.0, corner_radius_m=3.0)

    ball = locator.locate("clip", detections, homographies)
    assert ball is not None
    assert (ball.x_m, ball.y_m) == (104.0, 67.0)
    assert ball.n_raw_detections == 2


def test_gated_locator_rest_window_median() -> None:
    detections = _detections([(2, 10.0, 10.0, 0.5), (4, 20.0, 20.0, 0.5), (20, 90.0, 60.0, 0.5)])
    homographies = _identity_homographies([2, 4, 20], [True, True, True])
    ball = GatedBallLocator(BALL_CONFIG, 2.0, None).locate("clip", detections, homographies)
    assert ball is not None
    # Frame 1 missing: median of frames 1..5, interpolated frame 3 included.
    assert (ball.x_m, ball.y_m) == (15.0, 15.0)
    assert ball.n_interpolated == 1


def test_gated_locator_without_candidates_returns_none() -> None:
    detections = _detections([(1, 50.0, 34.0, 0.9), (2, 120.0, 34.0, 0.9)])
    homographies = _identity_homographies([1, 2], [True, True])
    locator = GatedBallLocator(BALL_CONFIG, pitch_margin_m=2.0, corner_radius_m=3.0)
    assert locator.locate("clip", detections, homographies) is None


@pytest.mark.parametrize("seed", range(5))
def test_pitch_gate_matches_the_margin_and_corner_rules(seed: int) -> None:
    rng = np.random.default_rng(seed)
    xy = np.column_stack([rng.uniform(-5, 110, 500), rng.uniform(-5, 73, 500)])
    margin = (xy[:, 0] >= -2) & (xy[:, 0] <= 107) & (xy[:, 1] >= -2) & (xy[:, 1] <= 70)
    near = np.array([np.hypot(*(p - PITCH_CORNERS_M).T).min() <= 3.0 for p in xy])
    np.testing.assert_array_equal(pitch_gate(xy, 2.0, None), margin)
    np.testing.assert_array_equal(pitch_gate(xy, 2.0, 3.0), margin & near)


# Ball track. Positions in pitch metres, identity homographies (see above).
FPS = 25.0
CORNER = np.array([104.0, 67.0])
KICK_DIR = np.array([-0.5, -1.0]) / np.hypot(0.5, 1.0)


def _kick(speed_mps: float, kick_frame: int = 16, n_frames: int = 31) -> np.ndarray:
    """(n_frames, 2) ball at rest by the corner, kicked at ``kick_frame`` at constant speed."""
    frames = np.arange(1, n_frames + 1)
    t = np.clip(frames - kick_frame, 0, None) / FPS
    return CORNER + np.outer(t * speed_mps, KICK_DIR)


def _boxes(xy: np.ndarray, frames: np.ndarray, score: float = 0.5) -> list:
    return [(int(f), float(x), float(y), score) for f, (x, y) in zip(frames, xy, strict=True)]


def _track(rows: list, n_frames: int = 31, corner_radius_m: float | None = 3.0):
    frames = np.arange(1, n_frames + 1)
    homographies = _identity_homographies(frames.tolist(), [True] * n_frames)
    tracker = KalmanBallTracker(TRACK_CONFIG, pitch_margin_m=2.0, corner_radius_m=corner_radius_m)
    assert isinstance(tracker, BallTrackFilter)
    return tracker.track("clip", _detections(rows), homographies, frames)


@pytest.mark.parametrize("speed", [15.0, 25.0, 35.0])
def test_track_follows_a_kick_and_recovers_its_speed(speed: float) -> None:
    rng = np.random.default_rng(int(speed))
    frames = np.arange(1, 32)
    truth = _kick(speed)
    track = _track(_boxes(truth + rng.normal(0, 0.3, truth.shape), frames))

    assert track.observed.all() and not track.lost.any()
    assert np.abs(track.xy_m - truth).max() < 1.0  # metres
    v = np.hypot(*track.v_mps.T)
    # At rest, m/s: 0.3 m box noise leaves about 1 to 2 m/s with this process noise.
    assert np.median(v[:10]) < 2.0
    # In flight: the smoother overshoots right after the kick (35 m/s: 39 m/s decaying).
    assert np.median(np.abs(v[22:] - speed)) < 0.1 * speed
    a = np.hypot(*track.a_mps2.T)
    assert int(frames[a.argmax()]) in (16, 17)  # the kick


def test_track_rejects_a_box_outside_the_gate() -> None:
    frames = np.arange(1, 32)
    truth = _kick(25.0)
    rows = _boxes(truth, frames)
    rows.append((20, float(truth[19, 0]), float(truth[19, 1] + 8.0), 0.9))  # a boot, 8 m off
    track = _track(rows)
    assert track.observed.all()
    assert abs(track.xy_m[19, 1] - truth[19, 1]) < 0.5


def test_short_gap_is_filled_and_long_gap_loses_the_ball() -> None:
    frames = np.arange(1, 32)
    truth = _kick(20.0)
    keep = ~np.isin(frames, [18, 19, 20, 21, 22])  # 5 missing: filled
    track = _track(_boxes(truth[keep], frames[keep]))
    assert not track.lost.any()
    np.testing.assert_array_equal(track.observed, keep)
    assert np.abs(track.xy_m[17:22] - truth[17:22]).max() < 1.0

    keep = ~np.isin(frames, [10, 11, 12, 13, 14, 15])  # 6 missing at rest: segment ends
    track = _track(_boxes(truth[keep], frames[keep]))
    np.testing.assert_array_equal(track.lost, ~keep)  # restarts at 16, still at the corner
    assert np.isnan(track.v_mps[~keep]).all()


def test_frames_before_the_first_and_after_the_last_box_are_lost() -> None:
    frames = np.arange(1, 32)
    truth = _kick(0.0)
    keep = (frames >= 4) & (frames <= 20)
    track = _track(_boxes(truth[keep], frames[keep]))
    np.testing.assert_array_equal(track.lost, ~keep)


def test_corner_gate_only_starts_the_track() -> None:
    frames = np.arange(1, 32)
    truth = _kick(25.0)  # leaves the 3 m corner radius after a few frames
    rows = _boxes(truth, frames)
    rows.append((1, 94.0, 34.0, 0.9))  # penalty spot, higher score: not a start
    track = _track(rows)
    assert track.observed.all()
    assert np.abs(track.xy_m - truth).max() < 1.0

    late = _boxes(truth[20:], frames[20:])  # first box far from the corner: never starts
    assert _track(late).lost.all()
    assert not _track(late, corner_radius_m=None).lost[20:].any()


def test_no_boxes_and_invalid_homographies_lose_every_frame() -> None:
    frames = np.arange(1, 6)
    tracker = KalmanBallTracker(TRACK_CONFIG, 2.0, None)
    empty = _detections([(1, 50.0, 30.0, 0.5)])
    homographies = _identity_homographies(frames.tolist(), [False] * 5)
    track = tracker.track("clip", empty, homographies, frames)
    assert track.lost.all() and not track.observed.any()
    np.testing.assert_array_equal(track.frame_idx, frames)


def test_missing_frames_step_the_filter_by_frame_index() -> None:
    truth = _kick(20.0, kick_frame=1)
    frames = np.arange(1, 32)
    keep = frames % 3 != 0  # frames without an image are not passed at all
    rows = _boxes(truth[keep], frames[keep])
    homographies = _identity_homographies(frames.tolist(), [True] * 31)
    tracker = KalmanBallTracker(TRACK_CONFIG, 2.0, None)
    track = tracker.track("clip", _detections(rows), homographies, frames[keep])
    np.testing.assert_array_equal(track.frame_idx, frames[keep])
    v = np.hypot(*track.v_mps.T)
    assert np.median(np.abs(v[5:] - 20.0)) < 1.0


def test_a_long_gap_without_images_also_ends_the_segment() -> None:
    truth = _kick(0.0)
    truth[16:] += [-3.0, 0.0]  # moved 3 m while out of view, at rest again
    frames = np.arange(1, 32)
    keep = (frames < 10) | (frames > 16)  # frames 10..16 have no image at all
    rows = _boxes(truth[keep], frames[keep])
    homographies = _identity_homographies(frames.tolist(), [True] * 31)
    tracker = KalmanBallTracker(TRACK_CONFIG, 2.0, None)
    track = tracker.track("clip", _detections(rows), homographies, frames[keep])
    assert not track.lost.any() and track.observed.all()
    # Two segments, each at rest; one smoothed segment would move the ball across the gap.
    np.testing.assert_array_equal(track.v_mps, 0.0)


def test_track_is_deterministic() -> None:
    rng = np.random.default_rng(3)
    truth = _kick(25.0)
    rows = _boxes(truth + rng.normal(0, 1.0, truth.shape), np.arange(1, 32))
    a, b = _track(rows), _track(rows)
    np.testing.assert_array_equal(a.xy_m, b.xy_m)
    np.testing.assert_array_equal(a.a_mps2, b.a_mps2)


def test_kalman_config_from_dict() -> None:
    d = {
        "fps": 25,
        "meas_std_m": 1,
        "jerk_std_mps3": 1600,
        "acc_tau_s": 0.1,
        "init_vel_std_mps": 10,
        "init_acc_std_mps2": 10,
        "gate_chi2": 9.21,
        "max_gap": "5",
    }
    assert KalmanBallConfig.from_dict(d) == KalmanBallConfig(
        25.0, 1.0, 1600.0, 0.1, 10.0, 10.0, 9.21, 5
    )


class _FixedLocator:
    def __init__(self, ball: BallPosition | None) -> None:
        self.ball = ball
        self.calls = 0

    def locate(
        self, clip_id: str, detections: Detections, homographies: Homographies
    ) -> BallPosition | None:
        self.calls += 1
        return self.ball


def _scaled_homographies(frames: list[int], valid: list[bool]) -> Homographies:
    """Frame f maps pixels to metres scaled by 1 / f, so the click frame matters."""
    H = [
        np.diag([1.0 / f, 1.0 / f, 1.0]) if ok else np.full((3, 3), np.nan)
        for f, ok in zip(frames, valid, strict=True)
    ]
    return Homographies("clip", np.array(frames, dtype=np.int64), np.stack(H), np.array(valid))


CLICK = BallClick("train", "clip", 2, 100.0, 60.0)


def test_fallback_keeps_the_inner_ball() -> None:
    found = BallPosition("clip", 10.0, 20.0, 5, 1, autonomous=True)
    locator = ClickFallbackLocator(_FixedLocator(found), {"clip": CLICK})
    assert isinstance(locator, BallTracker)
    assert (
        locator.locate(
            "clip", _detections([(1, 1.0, 1.0, 0.5)]), _scaled_homographies([1, 2], [True, True])
        )
        is found
    )


def test_fallback_projects_the_click_with_its_frame() -> None:
    inner = _FixedLocator(None)
    locator = ClickFallbackLocator(inner, {"clip": CLICK})
    ball = locator.locate(
        "clip", _detections([(1, 1.0, 1.0, 0.5)]), _scaled_homographies([1, 2, 3], [True] * 3)
    )
    assert inner.calls == 1
    assert ball == BallPosition("clip", 50.0, 30.0, 0, 0, autonomous=False)


def test_fallback_without_a_click_returns_none() -> None:
    locator = ClickFallbackLocator(_FixedLocator(None), {"other": CLICK})
    assert (
        locator.locate("clip", _detections([(1, 1.0, 1.0, 0.5)]), _scaled_homographies([2], [True]))
        is None
    )


def test_fallback_click_on_an_invalid_frame_raises() -> None:
    locator = ClickFallbackLocator(_FixedLocator(None), {"clip": CLICK})
    with pytest.raises(ValueError, match="frame 2"):
        locator.locate(
            "clip", _detections([(1, 1.0, 1.0, 0.5)]), _scaled_homographies([1, 2], [True, False])
        )
