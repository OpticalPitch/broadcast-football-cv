"""Camera motion between frames: the optical-flow estimator on synthetic images, the
stabilisation of positions, the table and the run."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.interfaces import CameraMotionEstimator, FrameMotion
from bfcv.io import ClipInfo
from bfcv.research_cli import main
from bfcv.touch.camera_motion import (
    MOTION_COLUMNS,
    LkCameraMotion,
    load_motion,
    motion_clip,
    motion_rows,
    stabilise,
)
from bfcv.touch.config import CameraMotionRunConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def _config() -> CameraMotionRunConfig:
    with open(REPO_ROOT / "configs" / "touch_camera_motion.yaml") as f:
        return CameraMotionRunConfig.from_dict("touch_camera_motion", yaml.safe_load(f))


def _texture(seed: int = 0) -> np.ndarray:
    """A (540, 960, 3) BGR image of smooth random blobs, with corners everywhere."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, (540, 960), dtype=np.uint8)
    grey = cv2.GaussianBlur(noise, (0, 0), 3)
    grey = cv2.normalize(grey, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def _warp(image: np.ndarray, H: np.ndarray) -> np.ndarray:
    return cv2.warpPerspective(image, H, (image.shape[1], image.shape[0]))


def _apply(H: np.ndarray, x: float, y: float) -> np.ndarray:
    p = H @ np.array([x, y, 1.0])
    return p[:2] / p[2]


def test_estimator_is_a_camera_motion_estimator() -> None:
    assert isinstance(LkCameraMotion(_config().motion), CameraMotionEstimator)


def test_estimator_recovers_a_pan_with_zoom() -> None:
    # 14 px right, 6 px up, 1% zoom about the image centre.
    true = np.array([[1.01, 0.0, 14.0 - 0.01 * 480], [0.0, 1.01, -6.0 - 0.01 * 270], [0, 0, 1.0]])
    image = _texture()
    result = LkCameraMotion(_config().motion).estimate(image, _warp(image, true))
    assert result is not None
    H, n_inliers = result
    assert n_inliers >= 100
    for x, y in ((100, 100), (480, 270), (860, 440)):
        assert np.hypot(*(_apply(H, x, y) - _apply(true, x, y))) < 0.5


def test_estimator_ignores_an_object_that_moves_on_its_own() -> None:
    true = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    image = _texture()
    moved = _warp(image, true)
    patch = _texture(seed=1)[:80, :80]
    image[200:280, 300:380] = patch
    moved[230:310, 250:330] = patch  # the patch goes left and down, the background right
    H, _ = LkCameraMotion(_config().motion).estimate(image, moved)
    assert np.hypot(*(_apply(H, 480, 270) - (490.0, 270.0))) < 0.5


def test_estimator_gives_up_on_an_image_without_corners() -> None:
    flat = np.full((540, 960, 3), 90, dtype=np.uint8)
    assert LkCameraMotion(_config().motion).estimate(flat, flat) is None


class _Shift:
    """Every frame pair: the background moves 5 px right. Frame 4 fails."""

    def __init__(self) -> None:
        self.calls = 0

    def estimate(self, prev: np.ndarray, cur: np.ndarray):
        self.calls += 1
        if int(cur[0, 0, 0]) == 4:
            return None
        return np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), 77


def _frame(f: int) -> np.ndarray | None:
    return None if f == 7 else np.full((4, 4, 3), f, dtype=np.uint8)


def test_motion_clip_marks_the_pairs_without_motion() -> None:
    estimator = _Shift()
    motion, n_inliers = motion_clip("SNGS-1", np.arange(1, 10), _frame, estimator)
    # 1 has no previous frame, 4 fails, 7 is missing, 8 has no previous image.
    assert motion.valid.tolist() == [False, True, True, False, True, True, False, False, True]
    assert n_inliers.tolist() == [0, 77, 77, 0, 77, 77, 0, 0, 77]
    assert np.isnan(motion.H[~motion.valid]).all() and motion.H[1, 0, 2] == 5.0
    assert estimator.calls == 6


def _pan(frames: np.ndarray, px: float, invalid: tuple[int, ...] = ()) -> FrameMotion:
    H = np.tile(np.eye(3), (len(frames), 1, 1))
    H[:, 0, 2] = px
    valid = ~np.isin(frames, (int(frames[0]), *invalid))
    H[~valid] = np.nan
    return FrameMotion("clip", frames, H, valid)


def test_stabilise_undoes_a_pan() -> None:
    frames = np.arange(10, 31)
    motion = _pan(frames, 5.0)
    at = np.array([12, 15, 20, 30])
    fixed = np.column_stack([300.0 + 5.0 * (at - 12), np.full(4, 200.0)])  # moves with the pan
    np.testing.assert_allclose(stabilise(fixed, at, motion), [[300.0, 200.0]] * 4)
    ball = fixed + np.column_stack([3.0 * (at - 12), np.zeros(4)])
    np.testing.assert_allclose(stabilise(ball, at, motion)[:, 0], 300.0 + 3.0 * (at - 12))


def test_stabilise_needs_motion_on_every_pair_in_between() -> None:
    frames = np.arange(10, 31)
    at, xy = np.array([12, 20]), np.zeros((2, 2))
    assert stabilise(xy, at, _pan(frames, 5.0, invalid=(16,))) is None
    assert stabilise(xy, at, _pan(frames, 5.0, invalid=(12,))) is not None  # pair 11 to 12
    assert stabilise(xy, at, _pan(frames, 5.0, invalid=(21,))) is not None  # after the last
    assert stabilise(xy, np.array([12, 40]), _pan(frames, 5.0)) is None  # frame not covered
    assert stabilise(xy, np.array([5, 20]), _pan(frames, 5.0)) is None


def test_motion_table_round_trips(tmp_path: Path) -> None:
    clip = ClipInfo("train", "SNGS-1", Path("unused"), "Corner", 375)
    motion, n_inliers = motion_clip("SNGS-1", np.arange(1, 10), _frame, _Shift())
    rows = motion_rows(clip, motion, n_inliers)
    assert list(rows.columns) == MOTION_COLUMNS and len(rows) == 9
    rows.to_parquet(tmp_path / "motion.parquet", index=False)
    loaded = load_motion(tmp_path / "motion.parquet")["SNGS-1"]
    np.testing.assert_array_equal(loaded.frame_idx, motion.frame_idx)
    np.testing.assert_array_equal(loaded.valid, motion.valid)
    np.testing.assert_array_equal(loaded.H, motion.H)


def _repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: str) -> None:
    with open(REPO_ROOT / "configs" / "touch_camera_motion.yaml") as f:
        config = yaml.safe_load(f)
    config["touch_labels"]["windows"] = "labels/touch_windows.csv"
    config["ball_boxes"]["dir"] = str(tmp_path / "boxes")
    config["outputs"]["camera_motion"] = output
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "motion.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "labels").mkdir()
    pd.DataFrame(
        [{"split": "train", "clip_id": "SNGS-1", "start_frame": 3, "end_frame": 8}]
    ).to_csv(tmp_path / "labels" / "touch_windows.csv", index=False)
    (tmp_path / "boxes").mkdir()
    np.savez(
        tmp_path / "boxes" / "SNGS-1__tiles2x.npz",
        run_frames=np.arange(1, 10),
        det_frame=np.array([], dtype=np.int64),
        det_bbox=np.zeros((0, 4)),
        det_score=np.array([]),
    )
    (tmp_path / "SNGS-1").mkdir()
    (tmp_path / "SNGS-1" / "Labels-GameState.json").write_text(json.dumps({}))
    clips = [ClipInfo("train", "SNGS-1", tmp_path / "SNGS-1", "Corner", 375)]
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env_file: tmp_path)
    monkeypatch.setattr(cli, "discover_setpiece_clips", lambda root, splits, actions: clips)
    monkeypatch.setattr(cli, "load_frame", lambda clip_path, f: _frame(f))
    monkeypatch.setattr(cli, "LkCameraMotion", lambda cfg: _Shift())


def test_run_dispatches_a_camera_motion_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _repo(tmp_path, monkeypatch, "out/camera_motion.parquet")
    assert main(["run", "motion"]) == 0
    table = pd.read_parquet(tmp_path / "out" / "camera_motion.parquet")
    assert list(table.columns) == MOTION_COLUMNS
    assert table["frame_idx"].tolist() == list(range(1, 10))
    assert int(table["valid"].sum()) == 5
    out = capsys.readouterr().out
    assert "[1] train/SNGS-1: 9 frames, 5 with motion" in out
    assert "wrote: out/camera_motion.parquet" in out
    assert "All: 9 frames, 5 of 8 frame pairs with motion, median inliers 77" in out


def test_run_refuses_a_camera_motion_output_under_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _repo(tmp_path, monkeypatch, "data/camera_motion.parquet")
    assert main(["run", "motion"]) == 1
    assert "must not be under data/" in capsys.readouterr().err


def test_run_covers_the_lead_in_up_to_the_first_detector_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _repo(tmp_path, monkeypatch, "out/camera_motion.parquet")
    with open(tmp_path / "configs" / "motion.yaml") as f:
        config = yaml.safe_load(f)
    config["lead_in"] = {"first_frame": 2}
    config["outputs"]["camera_motion"] = "out/lead_in.parquet"
    (tmp_path / "configs" / "lead.yaml").write_text(yaml.safe_dump(config))
    np.savez(
        tmp_path / "boxes" / "SNGS-1__tiles2x.npz",
        run_frames=np.arange(6, 10),
        det_frame=np.array([], dtype=np.int64),
        det_bbox=np.zeros((0, 4)),
        det_score=np.array([]),
    )
    assert main(["run", "lead"]) == 0
    table = pd.read_parquet(tmp_path / "out" / "lead_in.parquet")
    assert table["frame_idx"].tolist() == [2, 3, 4, 5, 6]  # the first detector frame included
