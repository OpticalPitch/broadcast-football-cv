"""B3 ball track in image pixels, on synthetic boxes (no data, no detector)."""

from pathlib import Path

import numpy as np
import pytest

from bfcv.interfaces import BallTrackPx, Detections, Homographies, ImageBallTracker
from bfcv.io import ClipInfo
from bfcv.touch.ball_track import TRACK_COLUMNS, ChainBallTracker, track_rows
from bfcv.touch.config import load_ball_track_run_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DIAM = 16.0  # px, a ball of 0.22 m at about 73 px per metre
FPS = 25.0


def _tracker() -> ChainBallTracker:
    return ChainBallTracker(
        load_ball_track_run_config(REPO_ROOT / "configs" / "b3_ball_track.yaml").track
    )


def _detections(rows: list[tuple[int, float, float, float]], diam: float = DIAM) -> Detections:
    """Boxes from (frame, centre x, centre y, score) rows."""
    r = diam / 2
    return Detections(
        frame_idx=np.array([row[0] for row in rows], dtype=np.int64),
        bbox_xyxy_px=np.array([[x - r, y - r, x + r, y + r] for _, x, y, _ in rows]).reshape(-1, 4),
        score=np.array([row[3] for row in rows], dtype=np.float64),
        class_id=np.ones(len(rows), dtype=np.int64),
    )


def _line(frames: range, x0: float, y0: float, vx: float, vy: float, score: float, seed: int = 0):
    """A ball moving ``(vx, vy)`` px per frame with 2 px box noise."""
    noise = np.random.default_rng(seed).normal(0.0, 2.0, (len(frames), 2))
    return [
        (f, x0 + vx * i + noise[i, 0], y0 + vy * i + noise[i, 1], score)
        for i, f in enumerate(frames)
    ]


def _error(track: BallTrackPx, frame: int, x: float, y: float) -> float:
    i = int(np.flatnonzero(track.frame_idx == frame)[0])
    return float(np.hypot(track.xy_px[i, 0] - x, track.xy_px[i, 1] - y))


def test_tracker_is_an_image_ball_tracker() -> None:
    assert isinstance(_tracker(), ImageBallTracker)


def test_no_boxes_give_a_lost_track() -> None:
    frames = np.arange(1, 11)
    track = _tracker().track("clip", _detections([]), frames)
    assert track.lost.all() and not track.observed.any()
    assert np.isnan(track.xy_px).all() and track.frame_idx.tolist() == frames.tolist()


def test_a_moving_ball_is_tracked_with_velocity_in_pixels_per_second() -> None:
    frames = np.arange(1, 41)
    track = _tracker().track(
        "clip", _detections(_line(range(1, 41), 100, 500, 12, -3, 0.5)), frames
    )
    assert track.observed.all() and not track.lost.any()
    assert max(_error(track, f, 100 + 12 * (f - 1), 500 - 3 * (f - 1)) for f in frames) < DIAM / 2
    mid = slice(10, 30)
    assert np.median(track.v_pxps[mid, 0]) == pytest.approx(12 * FPS, rel=0.1)
    assert np.median(track.v_pxps[mid, 1]) == pytest.approx(-3 * FPS, rel=0.3)
    assert (track.diameter_px == DIAM).all()


def test_a_ball_in_flight_stays_in_one_tracklet_under_a_camera_pan() -> None:
    # Launch at 30 px/frame sideways and 20 px/frame up, gravity 1.1 px/frame^2 (9.81 m/s^2
    # at 73 px/m), plus a camera pan that speeds up from 0 to 16 px/frame over 40 frames.
    rows, truth = [], {}
    noise = np.random.default_rng(1).normal(0.0, 2.0, (40, 2))
    for i in range(40):
        pan = 0.2 * i * i
        x, y = 200 + 30 * i - pan, 800 - 20 * i + 0.55 * i * i
        truth[i + 1] = (x, y)
        rows.append((i + 1, x + noise[i, 0], y + noise[i, 1], 0.4))
    tracker = _tracker()
    detections, frames = _detections(rows), np.arange(1, 41)
    assert [len(t) for t in tracker.tracklets(detections, frames)] == [40]
    track = tracker.track("clip", detections, frames)
    assert max(_error(track, f, *truth[f]) for f in truth) < DIAM / 2


def test_a_static_object_with_higher_scores_loses_against_the_moving_ball() -> None:
    frames = np.arange(1, 61)
    ball = _line(range(1, 61), 100, 500, 10, 0, 0.35)
    static = _line(range(1, 61), 900, 200, 0, 0, 0.75, seed=2)  # stays within 3 diameters
    track = _tracker().track("clip", _detections(ball + static), frames)
    assert not track.lost.any()
    assert max(_error(track, f, 100 + 10 * (f - 1), 500) for f in frames) < DIAM / 2


def test_a_static_object_is_tracked_where_nothing_else_is() -> None:
    frames = np.arange(1, 31)
    track = _tracker().track("clip", _detections(_line(range(1, 31), 900, 200, 0, 0, 0.6)), frames)
    assert track.observed.all()
    assert _error(track, 15, 900, 200) < DIAM / 2


def test_a_wrong_higher_scored_box_beside_the_ball_is_not_taken() -> None:
    frames = np.arange(1, 41)
    ball = _line(range(1, 41), 100, 500, 10, 0, 0.4)
    wrong = [(f, 100 + 10 * (f - 1) + 150, 380.0, 0.9) for f in (12, 20, 28)]  # lone boxes
    track = _tracker().track("clip", _detections(ball + wrong), frames)
    assert max(_error(track, f, 100 + 10 * (f - 1), 500) for f in frames) < DIAM / 2


def test_a_wrong_start_is_left_for_the_ball() -> None:
    # A distractor is alone on frames 1..6; the ball appears on frame 4 and stays.
    frames = np.arange(1, 51)
    distractor = _line(range(1, 7), 1500, 300, 6, 0, 0.8, seed=3)
    ball = _line(range(4, 51), 300, 600, 9, 2, 0.5)
    track = _tracker().track("clip", _detections(distractor + ball), frames)
    assert track.lost[:3].all()  # the chain starts with the ball, not with the distractor
    assert max(_error(track, f, 300 + 9 * (f - 4), 600 + 2 * (f - 4)) for f in range(4, 51)) < 8


def test_short_gaps_are_bridged_and_long_gaps_are_lost() -> None:
    # Boxes on 1..15, 19..30 (3 frames missing) and 43..60 (12 frames missing).
    frames = np.arange(1, 61)
    seen = [f for f in frames.tolist() if f <= 15 or 19 <= f <= 30 or f >= 43]
    rows = [(f, 100 + 8.0 * (f - 1), 400.0, 0.5) for f in seen]
    track = _tracker().track("clip", _detections(rows), frames)
    row = {int(f): i for i, f in enumerate(frames)}
    bridged = [row[f] for f in (16, 17, 18)]
    assert not track.lost[bridged].any() and not track.observed[bridged].any()
    assert np.isnan(track.diameter_px[bridged]).all()
    assert max(_error(track, f, 100 + 8.0 * (f - 1), 400) for f in (16, 17, 18)) < DIAM / 2
    lost = [row[f] for f in range(31, 43)]
    assert track.lost[lost].all()
    assert not track.lost[[row[30], row[43]]].any()  # both sides of the long gap are kept


def test_gaps_between_tracklets_are_bridged_up_to_max_bridge() -> None:
    # 8 frames missing: longer than a tracklet's max_gap of 5, shorter than max_bridge 10.
    frames = np.arange(1, 41)
    seen = [f for f in frames.tolist() if f <= 15 or f >= 24]
    rows = [(f, 100 + 8.0 * (f - 1), 400.0, 0.5) for f in seen]
    tracker = _tracker()
    detections = _detections(rows)
    assert [len(t) for t in tracker.tracklets(detections, frames)] == [15, 17]
    track = tracker.track("clip", detections, frames)
    assert not track.lost.any() and int((~track.observed).sum()) == 8
    assert max(_error(track, f, 100 + 8.0 * (f - 1), 400) for f in range(16, 24)) < DIAM


def test_tracklets_too_far_apart_do_not_link() -> None:
    # 2 frames later and 800 px away: 50 diameters, the ball covers 6.4 per frame.
    frames = np.arange(1, 41)
    first = [(f, 100 + 8.0 * (f - 1), 400.0, 0.5) for f in range(1, 16)]
    second = [(f, 1100 + 8.0 * (f - 18), 400.0, 0.5) for f in range(18, 41)]
    tracker = _tracker()
    tracklets = tracker.tracklets(_detections(first + second), frames)
    assert len(tracklets) == 2 and not tracker.links(tracklets[0], tracklets[1])
    assert [len(run) for run in tracker.chain(tracklets)] == [1, 1]
    track = tracker.track("clip", _detections(first + second), frames)
    assert track.lost[15:17].all() and not track.lost[[14, 17]].any()


def test_a_jump_must_outweigh_the_break_penalty() -> None:
    # The ball on 1..30; 20 frames later two weak boxes far away (weight 0.6 < 2.0).
    frames = np.arange(1, 61)
    ball = [(f, 100 + 8.0 * (f - 1), 400.0, 0.5) for f in range(1, 31)]
    noise = [(50, 1500.0, 900.0, 0.3), (51, 1520.0, 900.0, 0.3)]
    track = _tracker().track("clip", _detections(ball + noise), frames)
    assert track.lost[30:].all() and not track.lost[:30].any()


def test_a_kick_breaks_the_tracklet_and_the_chain_links_across_it() -> None:
    # At rest on 1..10, then 45 px/frame from frame 11 (a hard kick seen side-on).
    frames = np.arange(1, 31)
    rows = [(f, 300.0, 600.0, 0.6) for f in range(1, 11)]
    rows += [(f, 300 + 45.0 * (f - 10), 600 - 10.0 * (f - 10), 0.4) for f in range(11, 31)]
    tracker = _tracker()
    track = tracker.track("clip", _detections(rows), frames)
    assert not track.lost.any() and track.observed.all()
    assert [len(t) for t in tracker.tracklets(_detections(rows), frames)] == [10, 20]
    # Each tracklet is smoothed on its own: no rounded corner at the kick frame.
    assert max(_error(track, f, x, y) for f, x, y, _ in rows) < DIAM / 4
    speed = np.hypot(*track.v_pxps.T) / FPS  # px per frame
    assert speed[:10].max() < 5 and speed[11:28].min() > 35


def test_boxes_below_the_start_score_extend_a_tracklet_but_do_not_open_one() -> None:
    frames = np.arange(1, 21)
    rows = [(f, 100 + 8.0 * (f - 1), 400.0, 0.5 if f <= 5 else 0.08) for f in frames.tolist()]
    tracker = _tracker()
    assert tracker._config.min_score <= 0.08 < tracker._config.start_score
    assert [len(t) for t in tracker.tracklets(_detections(rows), frames)] == [20]
    assert tracker.tracklets(_detections([r for r in rows if r[3] < 0.25]), frames) == []


def test_missing_frames_count_as_time() -> None:
    # Frames 6..8 have no image: the ball still moves 8 px per frame across them.
    frames = np.array([f for f in range(1, 21) if f not in (6, 7, 8)])
    rows = [(int(f), 100 + 8.0 * (f - 1), 400.0, 0.5) for f in frames]
    track = _tracker().track("clip", _detections(rows), frames)
    assert track.frame_idx.tolist() == frames.tolist() and track.observed.all()
    assert max(_error(track, int(f), 100 + 8.0 * (f - 1), 400) for f in frames) < 2


def test_track_is_deterministic() -> None:
    frames = np.arange(1, 61)
    rows = _line(range(1, 61), 100, 500, 10, 0, 0.35) + _line(range(1, 61), 900, 200, 3, 1, 0.5, 4)
    a = _tracker().track("clip", _detections(rows), frames)
    b = _tracker().track("clip", _detections(rows[::-1]), frames)
    np.testing.assert_array_equal(a.xy_px, b.xy_px)


def test_track_rows_have_the_table_columns() -> None:
    frames = np.arange(1, 11)
    track = _tracker().track("SNGS-1", _detections(_line(range(3, 9), 100, 500, 5, 0, 0.5)), frames)
    rows = track_rows(ClipInfo("train", "SNGS-1", Path("unused"), "Corner", 375), track)
    assert list(rows.columns) == TRACK_COLUMNS and len(rows) == 10
    assert rows["lost"].tolist() == [True] * 2 + [False] * 6 + [True] * 2
    assert rows["x_px"].isna().tolist() == rows["lost"].tolist()
    assert (rows["action_class"] == "Corner").all()


def test_ball_track_px_rejects_bad_shapes() -> None:
    fields = {
        "frame_idx": np.arange(1, 4, dtype=np.int64),
        "xy_px": np.zeros((3, 2)),
        "v_pxps": np.zeros((3, 2)),
        "a_pxps2": np.zeros((3, 2)),
        "diameter_px": np.zeros(3),
        "observed": np.ones(3, dtype=bool),
        "lost": np.zeros(3, dtype=bool),
    }
    assert len(BallTrackPx(clip_id="clip", **fields)) == 3
    with pytest.raises(ValueError, match="diameter_px"):
        BallTrackPx(clip_id="clip", **(fields | {"diameter_px": np.zeros(2)}))
    with pytest.raises(ValueError, match="xy_px"):
        BallTrackPx(clip_id="clip", **(fields | {"xy_px": np.zeros((3, 3))}))


def test_clutter_does_not_pull_a_tracklet_faster_than_the_ball_can_fly() -> None:
    # 3 random low-score boxes per frame over a 1920 x 1080 image beside the moving ball,
    # which is unseen on every fourth frame.
    rng = np.random.default_rng(5)
    frames = np.arange(1, 81)
    ball = [r for r in _line(range(1, 81), 200, 500, 14, 2, 0.5) if r[0] % 4]
    clutter = [
        (int(f), float(rng.uniform(0, 1920)), float(rng.uniform(0, 1080)), 0.1)
        for f in frames
        for _ in range(3)
    ]
    tracker = _tracker()
    detections = _detections(ball + clutter)
    for t in tracker.tracklets(detections, frames):
        step = np.hypot(*np.diff(np.array(t.xy_px), axis=0).T) / np.diff(t.frames)
        assert (step <= tracker._config.max_speed_diam_per_frame * DIAM).all()
    track = tracker.track("clip", detections, frames)
    errors = [_error(track, f, 200 + 14 * (f - 1), 500 + 2 * (f - 1)) for f in range(1, 80)]
    assert max(errors) < DIAM


def test_the_chain_leaves_a_tracklet_whose_tail_claims_a_late_box() -> None:
    # At rest on 1..10, kicked on 11. A weak box at the rest position on frame 13 extends
    # the resting tracklet past the start of the flight tracklet: the two overlap in time.
    frames = np.arange(1, 31)
    rest = [(f, 300.0, 600.0, 0.6) for f in range(1, 11)] + [(13, 301.0, 600.0, 0.1)]
    flight = [(f, 300 + 45.0 * (f - 10), 600 - 10.0 * (f - 10), 0.4) for f in range(11, 31)]
    tracker = _tracker()
    detections = _detections(rest + flight)
    tracklets = tracker.tracklets(detections, frames)
    assert [(t.frames[0], t.frames[-1]) for t in tracklets] == [(1, 13), (11, 30)]
    runs = tracker.chain(tracklets)
    assert [[(p.frames[0], p.frames[-1]) for p in run] for run in runs] == [[(1, 10), (11, 30)]]
    track = tracker.track("clip", detections, frames)
    assert track.observed.all()
    assert max(_error(track, f, x, y) for f, x, y, _ in rest[:10] + flight) < DIAM / 4


def test_the_chain_does_not_flip_between_parallel_tracklets() -> None:
    # A second box 6 px beside the ball on frames 10..30, scored 0.02 higher or lower in
    # turn: taking the better box of each frame would mean a switch on every frame.
    frames = np.arange(1, 41)
    ball = [(f, 100 + 8.0 * (f - 1), 400.0, 0.5) for f in range(1, 41)]
    twin = [(f, 100 + 8.0 * (f - 1), 406.0, 0.52 if f % 2 else 0.48) for f in range(10, 31)]
    tracker = _tracker()
    detections = _detections(ball + twin)
    tracklets = tracker.tracklets(detections, frames)
    assert len(tracklets) == 2
    runs = tracker.chain(tracklets)
    assert len(runs) == 1 and len(runs[0]) == 1
    chosen = [f for piece in runs[0] for f in piece.frames]
    assert chosen == list(range(1, 41))  # one box per frame
    track = tracker.track("clip", detections, frames)
    assert track.observed.all() and not track.lost.any()


def test_the_chain_switches_to_a_parallel_tracklet_that_is_clearly_better() -> None:
    # The twin scores 0.4 more on 21 frames: worth two switches of 0.25.
    frames = np.arange(1, 41)
    ball = [(f, 100 + 8.0 * (f - 1), 400.0, 0.3) for f in range(1, 41)]
    twin = [(f, 100 + 8.0 * (f - 1), 406.0, 0.7) for f in range(10, 31)]
    tracker = _tracker()
    runs = tracker.chain(tracker.tracklets(_detections(ball + twin), frames))
    assert [[(p.frames[0], p.frames[-1]) for p in run] for run in runs] == [
        [(1, 9), (10, 30), (31, 40)]
    ]


def _pitch_tracker() -> ChainBallTracker:
    cfg = load_ball_track_run_config(REPO_ROOT / "configs" / "b3_ball_track_pitch.yaml")
    return ChainBallTracker(cfg.track)


def _pan(frames: np.ndarray, px_per_frame: float, noise_m: float = 0.0) -> Homographies:
    """Image = 10 px per metre plus a shift that grows by ``px_per_frame``: a camera pan.

    ``noise_m`` adds a per-frame calibration error to the pitch position.
    """
    H = np.tile(np.eye(3), (len(frames), 1, 1))
    noise = np.random.default_rng(7).normal(0.0, noise_m, (len(frames), 2))
    for i, f in enumerate(frames):
        H[i] = [[0.1, 0, -px_per_frame * f / 10 + noise[i, 0]], [0, 0.1, noise[i, 1]], [0, 0, 1]]
    return Homographies("clip", frames.astype(np.int64), H, np.ones(len(frames), dtype=bool))


def _panned_scene(frames: np.ndarray) -> tuple[Detections, dict[int, tuple[float, float]]]:
    """A fixed object (score 0.75) and a ball at 10 m/s (score 0.35) under an 8 px/frame pan."""
    rows, ball = [], {}
    for f in frames.tolist():
        shift = 8.0 * f
        rows.append((f, 500 + shift, 300.0, 0.75))  # pitch (50, 30), never moves
        ball[f] = (100 + 4.0 * f + shift, 500.0)  # 0.4 m per frame on the pitch
        rows.append((f, *ball[f], 0.35))
    return _detections(rows), ball


def test_under_a_pan_the_pixel_rule_lets_a_fixed_object_win() -> None:
    frames = np.arange(1, 61)
    detections, ball = _panned_scene(frames)
    track = _tracker().track("clip", detections, frames)  # round 1 rule, no homographies
    assert min(_error(track, f, *ball[f]) for f in frames.tolist()) > 100


def test_the_pitch_plane_test_removes_a_fixed_object_under_a_pan() -> None:
    frames = np.arange(1, 61)
    detections, ball = _panned_scene(frames)
    tracker = _pitch_tracker()
    homographies = _pan(frames, 8.0, noise_m=1.0)
    by_frame = {int(f): H for f, H in zip(homographies.frame_idx, homographies.H, strict=True)}
    fixed, moving = sorted(tracker.tracklets(detections, frames), key=lambda t: t.xy_px[0][1])
    assert tracker.pitch_speed_mps(fixed, by_frame) < 0.5
    assert tracker.pitch_speed_mps(moving, by_frame) == pytest.approx(10.0, abs=1.0)
    assert tracker.is_static(fixed, by_frame) and not tracker.is_static(moving, by_frame)
    track = tracker.track("clip", detections, frames, homographies)
    assert max(_error(track, f, *ball[f]) for f in frames.tolist()) < DIAM / 2


def test_the_pitch_plane_test_needs_enough_calibrated_boxes() -> None:
    frames = np.arange(1, 61)
    detections, _ = _panned_scene(frames)
    tracker = _pitch_tracker()
    fixed = min(tracker.tracklets(detections, frames), key=lambda t: t.xy_px[0][1])
    few = {f: np.diag([0.1, 0.1, 1.0]) for f in (1, 2, 3, 4, 5)}
    assert tracker.pitch_speed_mps(fixed, few) is None
    assert not tracker.is_static(fixed, few)  # pixel rule: it moves 8 px per frame
    invalid = Homographies("clip", frames, np.full((60, 3, 3), np.nan), np.zeros(60, dtype=bool))
    with_invalid = tracker.track("clip", detections, frames, invalid)
    np.testing.assert_array_equal(
        with_invalid.xy_px, tracker.track("clip", detections, frames).xy_px
    )


def test_without_static_speed_the_homographies_are_not_used() -> None:
    frames = np.arange(1, 61)
    detections, _ = _panned_scene(frames)
    tracker = _tracker()
    assert tracker._config.static_speed_mps is None
    a = tracker.track("clip", detections, frames, _pan(frames, 8.0))
    np.testing.assert_array_equal(a.xy_px, tracker.track("clip", detections, frames).xy_px)
