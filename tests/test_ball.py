"""Cut point 3 helpers against the verbatim thesis code, exact equality."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from thesis_ref import pipeline_core as thesis

from bfcv.ball import (
    BallConfig,
    GatedBallLocator,
    ThesisBallLocator,
    box_centre,
    interpolate_gaps,
    resting_position,
)
from bfcv.interfaces import BallTracker, Detections, Homographies
from bfcv.pipeline import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
BALL_CONFIG = load_config(REPO_ROOT / "configs" / "thesis_baseline.yaml").ball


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
