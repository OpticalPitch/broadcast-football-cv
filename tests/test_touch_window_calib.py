"""Homographies over a label window from TVCalib key frames (NC2)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from bfcv.interfaces import FrameMotion, Homographies
from bfcv.touch.config import WindowCalibRunConfig
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.window_calib import key_frames, player_errors, seed_frame, window_homography

REPO_ROOT = Path(__file__).resolve().parents[1]


def _shift(dx: float) -> np.ndarray:
    """Pixels move right by ``dx`` from one frame to the next."""
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def _motion(frames: list[int], dx: float, broken: tuple[int, ...] = ()) -> FrameMotion:
    """The camera pans: every pixel moves ``dx`` per frame; no motion into ``broken``."""
    H = np.stack(
        [
            np.full((3, 3), np.nan) if i == 0 or f in broken else _shift(dx)
            for i, f in enumerate(frames)
        ]
    )
    valid = np.array([i > 0 and f not in broken for i, f in enumerate(frames)])
    return FrameMotion("SNGS-001", np.array(frames, dtype=np.int64), H, valid)


def _keys(frames: list[int], valid: list[bool]) -> Homographies:
    """Key frames whose homography is a pixel-to-metre scale of 0.1, offset by the frame."""
    H = np.stack([np.array([[0.1, 0.0, f], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]]) for f in frames])
    H[~np.array(valid)] = np.nan
    return Homographies("SNGS-001", np.array(frames, dtype=np.int64), H, np.array(valid))


def _to_pitch(H: np.ndarray, x_px: float, y_px: float) -> tuple[float, float]:
    p = H @ np.array([x_px, y_px, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def test_key_frames_start_at_the_first_frame_and_step_by_every() -> None:
    assert key_frames(121, 175, 25) == [121, 146, 171]
    assert key_frames(121, 171, 25) == [121, 146, 171]
    assert key_frames(5, 5, 25) == [5]
    with pytest.raises(ValueError, match="every"):
        key_frames(1, 10, 0)


def test_the_seed_is_the_last_valid_key_frame_up_to_the_frame() -> None:
    keys = _keys([10, 20, 30], [True, False, True])
    assert seed_frame(keys, 9) is None
    assert seed_frame(keys, 10) == 10
    assert seed_frame(keys, 25) == 10  # key frame 20 failed
    assert seed_frame(keys, 30) == 30


def test_a_frame_takes_the_key_frame_before_it_carried_by_the_motion() -> None:
    frames = list(range(10, 31))
    of = window_homography(_keys([10, 20], [True, True]), _motion(frames, dx=2.0))
    assert of(9) is None  # before the first key frame
    np.testing.assert_allclose(of(10), _keys([10], [True]).H[0])
    # Three frames after key frame 10 a scene point sits 6 px further right.
    assert _to_pitch(of(13), 106.0, 50.0) == pytest.approx(_to_pitch(of(10), 100.0, 50.0))
    # From frame 20 on the key frame 20 counts, not the one of frame 10 carried on.
    assert _to_pitch(of(22), 104.0, 50.0) == pytest.approx((30.0, 5.0))
    assert of(31) is None  # outside the motion


def test_a_broken_motion_leaves_frames_without_a_homography_up_to_the_next_key() -> None:
    frames = list(range(10, 31))
    of = window_homography(_keys([10, 20], [True, True]), _motion(frames, 1.0, broken=(15,)))
    assert of(14) is not None
    assert of(15) is None and of(19) is None
    assert of(20) is not None and of(21) is not None


def test_player_errors_are_the_distance_between_the_two_projections() -> None:
    boxes = [GtBox(1, "player", 0, 0, 20, 100), GtBox(2, "player", 100, 0, 120, 50)]
    H = np.diag([0.1, 0.1, 1.0])
    moved = H.copy()
    moved[0, 2] = 3.0  # 3 m along the length
    assert player_errors(boxes, H, H).tolist() == [0.0, 0.0]
    np.testing.assert_allclose(player_errors(boxes, moved, H), [3.0, 3.0])
    assert player_errors([], H, H).shape == (0,)


def test_the_config_takes_the_tvcalib_settings_of_heldout_gsr() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "touch_soccana_window_calib.yaml").read_text())
    cfg = WindowCalibRunConfig.from_dict("touch_soccana_window_calib", raw)
    held = yaml.safe_load((REPO_ROOT / "configs" / "heldout_gsr.yaml").read_text())
    assert raw["calibration"] == held["calibration"]
    assert (cfg.every, cfg.pad_frames) == (25, 5)
    for path in (cfg.parts_dir, cfg.work_dir, cfg.output, cfg.errors):
        assert not path.is_relative_to("data")
    raw["window_calib"]["every"] = 0
    with pytest.raises(ValueError, match="every"):
        WindowCalibRunConfig.from_dict("x", raw)
