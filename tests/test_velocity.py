"""Player velocity from a local linear fit per track."""

import numpy as np
import pandas as pd
import pytest

from bfcv.velocity import Velocities, VelocityConfig, estimate_velocity, track_velocity

CFG = VelocityConfig(fps=25.0, window_s=1.0, min_samples=3, max_speed_mps=12.0)


def _rows(clip_id: str, track_id: int, frames, xy) -> pd.DataFrame:
    xy = np.asarray(xy, dtype=float)
    return pd.DataFrame(
        {
            "split": "train",
            "clip_id": clip_id,
            "track_id": track_id,
            "frame_idx": np.asarray(frames, dtype=np.int64),
            "x_m": xy[:, 0],
            "y_m": xy[:, 1],
        }
    )


def _line(frames, start, v_mps, fps=25.0):
    t = (np.asarray(frames, dtype=float) - frames[0]) / fps
    return np.asarray(start) + t[:, None] * np.asarray(v_mps)


def test_config_window_in_frames():
    assert CFG.half_window_frames == 12  # 1.0 s at 25 fps: 25 frames, 12 each side


def test_config_from_dict():
    cfg = VelocityConfig.from_dict(
        {"fps": 25, "window_s": 0.6, "min_samples": 3, "max_speed_mps": 12}
    )
    assert cfg == VelocityConfig(fps=25.0, window_s=0.6, min_samples=3, max_speed_mps=12.0)
    assert cfg.half_window_frames == 8  # round(7.5) is 8 (half to even)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fps": 0.0},
        {"window_s": 0.0},
        {"window_s": 0.02},  # less than one frame each side
        {"min_samples": 1},
        {"max_speed_mps": 0.0},
    ],
)
def test_config_rejects_bad_values(kwargs):
    base = {"fps": 25.0, "window_s": 1.0, "min_samples": 3, "max_speed_mps": 12.0}
    with pytest.raises(ValueError):
        VelocityConfig(**{**base, **kwargs})


def test_constant_velocity_recovered_with_gaps():
    frames = np.array([1, 2, 3, 5, 6, 9, 10, 11, 14, 20, 21, 22, 31])
    xy = _line(frames, (50.0, 30.0), (3.0, -1.5))
    v, valid = track_velocity(frames, xy, CFG)
    assert valid.all()
    np.testing.assert_allclose(v, np.tile([3.0, -1.5], (len(frames), 1)), atol=1e-9)


def test_static_player_has_zero_velocity():
    frames = np.arange(1, 32)
    v, valid = track_velocity(frames, np.tile([10.0, 20.0], (31, 1)), CFG)
    assert valid.all()
    np.testing.assert_array_equal(v, 0.0)


def test_fit_is_local_to_the_window():
    # At rest for frames 1..15, then 4 m/s along x: far from the change the fit
    # sees only one regime.
    frames = np.arange(1, 61)
    x = np.where(frames <= 15, 10.0, 10.0 + 4.0 * (frames - 15) / 25.0)
    v, valid = track_velocity(frames, np.column_stack([x, np.full(60, 5.0)]), CFG)
    assert valid.all()
    np.testing.assert_allclose(v[0, 0], 0.0, atol=1e-9)  # frames 1..13 all at rest
    np.testing.assert_allclose(v[40:, 0], 4.0, atol=1e-9)  # windows from frame 29 on
    np.testing.assert_array_equal(v[:, 1], 0.0)


def test_implausible_speed_is_zero_and_invalid():
    frames = np.arange(1, 11)
    xy = _line(frames, (0.0, 0.0), (15.0, 0.0))  # 15 m/s, above the 12 m/s cap
    v, valid = track_velocity(frames, xy, CFG)
    assert not valid.any()
    np.testing.assert_array_equal(v, 0.0)


def test_too_few_samples_is_zero_and_invalid():
    frames = np.array([1, 2, 30])  # frame 30 has no neighbour within 12 frames
    xy = _line(frames, (0.0, 0.0), (2.0, 0.0))
    v, valid = track_velocity(frames, xy, CFG)
    np.testing.assert_array_equal(valid, [False, False, False])  # 2 samples near 1 and 2
    np.testing.assert_array_equal(v, 0.0)


def test_duplicate_frames_do_not_break_the_fit():
    # The thesis tracker can give two rows of one frame the same id (SNGS-066).
    frames = np.array([1, 1, 2, 3, 4])
    xy = np.array([[0.0, 0.0], [0.0, 0.0], [0.04, 0.0], [0.08, 0.0], [0.12, 0.0]])
    v, valid = track_velocity(frames, xy, CFG)
    assert valid.all()
    assert np.isfinite(v).all()


def test_estimate_keeps_row_order_and_separates_tracks_and_clips():
    a = _rows("SNGS-001", 7, np.arange(1, 32), _line(np.arange(1, 32), (10, 10), (2.0, 0.0)))
    b = _rows("SNGS-001", 8, np.arange(1, 32), _line(np.arange(1, 32), (40, 10), (0.0, -1.0)))
    # Same track id in another clip: must not be fitted together with ``a``.
    c = _rows("SNGS-002", 7, np.arange(1, 32), _line(np.arange(1, 32), (90, 60), (-3.0, 1.0)))
    rows = pd.concat([a, b, c]).sample(frac=1.0, random_state=0).reset_index(drop=True)
    rows.index = rows.index + 100  # the index is not used

    out = estimate_velocity(rows, CFG)

    assert isinstance(out, Velocities)
    assert out.valid.all()
    expected = np.select(
        [
            (rows["clip_id"] == "SNGS-001").to_numpy() & (rows["track_id"] == 7).to_numpy(),
            (rows["track_id"] == 8).to_numpy(),
        ],
        [1, 2],
        3,
    )
    want = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, -1.0], [-3.0, 1.0]])[expected]
    np.testing.assert_allclose(out.v_mps, want, atol=1e-9)


def test_negative_track_ids_are_invalid():
    # Referee rows share track_id -2; they are not one track.
    ref = _rows("SNGS-001", -2, np.arange(1, 11), _line(np.arange(1, 11), (5, 5), (1.0, 0.0)))
    out = estimate_velocity(ref, CFG)
    assert not out.valid.any()
    np.testing.assert_array_equal(out.v_mps, 0.0)


def test_empty_rows():
    out = estimate_velocity(_rows("SNGS-001", 1, [], np.zeros((0, 2))), CFG)
    assert out.v_mps.shape == (0, 2)
    assert out.valid.shape == (0,)


def test_velocities_shape_check():
    with pytest.raises(ValueError):
        Velocities(v_mps=np.zeros((3, 2)), valid=np.ones(2, dtype=bool))
