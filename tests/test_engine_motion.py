"""The motion stage (bfcv.engine.motion): parameters, the box mask, motion per shot with
no motion into a shot's first frame, transforms into a segment's reference pixels, and
the stage in a run."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
from test_engine_detect import RFDETR_ARM, dets
from test_engine_ingest_shots import GREEN_PARAMS, write_segments
from test_engine_run import VIDEO, write_registry

from bfcv import registry
from bfcv.engine import detect, motion, schema
from bfcv.engine.run import EngineConfig, EngineError, available_stages, plan_stages, run_engine
from bfcv.eval.results import Revision
from bfcv.interfaces import FrameMotion

REVISION = Revision(commit="0" * 40, dirty=False)
# The touch settings (configs/touch_camera_motion.yaml) with the mask of section 5.3.
MOTION: dict[str, Any] = {
    "scale": 0.5,
    "max_corners": 800,
    "quality": 0.01,
    "min_distance_px": 8,
    "window_px": 21,
    "levels": 3,
    "ransac_px": 2.0,
    "min_inliers": 20,
    "mask": {"score_floor": 0.3, "margin": 0.1},
}


def texture(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grey = cv2.GaussianBlur(rng.integers(0, 256, (540, 960), dtype=np.uint8), (0, 0), 3)
    grey = cv2.normalize(grey, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def shift(dx: float, dy: float = 0.0) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def at(h: np.ndarray, x: float, y: float) -> np.ndarray:
    return motion.apply(h, np.array([[x, y]]))[0]


# Parameters ------------------------------------------------------------------------------


def test_parameters_parse_with_and_without_a_mask() -> None:
    p = motion.MotionParams.from_dict(MOTION)
    assert p.mask_floor == 0.3 and p.mask_margin == 0.1 and p.lk.max_corners == 800
    p = motion.MotionParams.from_dict({**MOTION, "mask": None, "reader": "seek"})
    assert p.mask_floor is None


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"mask": {"score_floor": 0.3}}, "mask must be"),
        ({"mask": {"score_floor": 1.3, "margin": 0.1}}, "score_floor"),
        ({"scale": 0}, "scale"),
        ({"corners": 3}, "unknown keys"),
    ],
)
def test_bad_parameters_are_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(EngineError, match=message):
        motion.MotionParams.from_dict({**MOTION, **change})


def test_a_missing_key_is_refused() -> None:
    d = copy.deepcopy(MOTION)
    del d["levels"]
    with pytest.raises(EngineError, match="missing keys"):
        motion.MotionParams.from_dict(d)


# Mask --------------------------------------------------------------------------------------


def test_box_mask_masks_each_box_grown_by_its_margin() -> None:
    mask = motion.box_mask((100, 200), np.array([[50.0, 20.0, 60.0, 40.0]]), 0.5)
    # 20 px tall: grown by 10 px on every side.
    assert not mask[10:50, 40:70].any()
    assert mask[9, 55] and mask[50, 55] and mask[30, 39] and mask[30, 70]
    edge = motion.box_mask((100, 200), np.array([[-5.0, -5.0, 10.0, 10.0]]), 0.0)
    assert not edge[:10, :10].any() and edge[10:, :].all()


def test_mask_boxes_takes_people_and_ball_from_the_floor_up() -> None:
    df = pd.DataFrame(
        {
            "frame": [1, 1, 1, 2],
            "cls": ["player", "ball", "other", "referee"],
            "score_raw": [0.9, 0.5, 0.9, 0.2],
            "x1_px": [0.0, 1.0, 2.0, 3.0],
            "y1_px": [0.0] * 4,
            "x2_px": [5.0] * 4,
            "y2_px": [5.0] * 4,
        }
    )
    boxes = motion.mask_boxes(df, 0.3)
    assert list(boxes) == [1] and boxes[1][:, 0].tolist() == [0.0, 1.0]


def test_the_mask_keeps_a_large_moving_object_out_of_the_fit() -> None:
    # The background pans 10 px right; a patch covering 60% of the picture moves 20 px
    # left. Unmasked, the patch's corners outnumber the background's and win.
    est = motion.LkCameraMotion(motion.MotionParams.from_dict(MOTION).lk)
    image, patch = texture(), texture(seed=1)
    moved = cv2.warpAffine(image, shift(10)[:2], (960, 540))
    image[:, 380:960] = patch[:, 380:960]
    moved[:, 360:940] = patch[:, 380:960]
    h_open, _ = est.estimate(image, moved)
    assert abs(at(h_open, 480, 270)[0] - 460) < 1.0
    mask = motion.box_mask((540, 960), np.array([[380.0, 0.0, 960.0, 540.0]]), 0.0)
    h_masked, _ = est.estimate(image, moved, mask)
    assert abs(at(h_masked, 100, 270)[0] - 110) < 0.5


# Motion per shot -------------------------------------------------------------------------


class _Fake:
    """Every pair moves 5 px right, unless the current image is marked to fail; records
    the masks it was given."""

    def __init__(self) -> None:
        self.masks: list[np.ndarray | None] = []

    def estimate(self, prev: np.ndarray, cur: np.ndarray, mask: np.ndarray | None = None):
        self.masks.append(mask)
        if int(cur[0, 0, 0]) == 99:
            return None
        return shift(5.0), 50


def test_no_motion_into_a_shot_first_frame_and_failures_are_invalid() -> None:
    images = [np.full((10, 20, 3), v, np.uint8) for v in (1, 2, 99, 4, 5, 6)]
    starts = [True, False, False, False, True, False]
    hs, valid, inliers = motion.estimate_motion(
        range(1, 7),
        starts,
        images,
        _Fake(),
        None,
        0.0,  # type: ignore[arg-type]
    )
    assert valid.tolist() == [False, True, False, True, False, True]
    assert inliers.tolist() == [0, 50, 0, 50, 0, 50]
    assert np.isnan(hs[~valid]).all() and np.allclose(hs[1], shift(5.0))


def test_the_previous_frame_boxes_are_masked() -> None:
    fake = _Fake()
    images = [np.full((10, 20, 3), 1, np.uint8)] * 3
    boxes = {1: np.array([[0.0, 0.0, 4.0, 4.0]]), 2: np.array([[10.0, 5.0, 14.0, 9.0]])}
    motion.estimate_motion([1, 2, 3], [True, False, False], images, fake, boxes, 0.0)  # type: ignore[arg-type]
    first, second = fake.masks
    assert not first[:4, :4].any() and first[5:9, 10:14].all()
    assert not second[5:9, 10:14].any() and first.sum() == 200 - 16


def test_motion_table_is_a_valid_contract_table() -> None:
    frames = pd.DataFrame(
        {"frame": [1, 2, 3, 4], "source_frame": [0, 2, 4, 6], "t_s": [0.0, 0.04, 0.08, 0.12]}
    )
    shot_ids = np.array([0, 0, 1, 1])
    starts = motion.shot_starts(shot_ids)
    assert starts.tolist() == [True, False, True, False]
    hs = np.stack([np.full((3, 3), np.nan), shift(2), np.full((3, 3), np.nan), shift(3)])
    table = motion.motion_table("r", frames, shot_ids, hs, ~starts, np.array([0, 9, 0, 9]))
    schema.validate("camera_motion", table)
    m = motion.frame_motion(table[table["shot_id"] == 1])
    assert m.frame_idx.tolist() == [3, 4] and np.allclose(m.H[1], shift(3))


# Reference transforms --------------------------------------------------------------------


def frame_motion(hs: list[np.ndarray | None]) -> FrameMotion:
    valid = np.array([h is not None for h in hs])
    stack = np.stack([np.full((3, 3), np.nan) if h is None else h for h in hs])
    return FrameMotion("c", np.arange(1, len(hs) + 1), stack, valid)


def test_reference_transforms_undo_a_pan_and_restart_at_a_gap() -> None:
    m = frame_motion([None, shift(5), shift(5), None, shift(-2)])
    segment, to_ref = motion.reference_transforms(m)
    assert segment.tolist() == [0, 0, 0, 1, 1]
    # A point fixed in the scene: x 100 on frame 1 is x 110 on frame 3.
    assert np.allclose(at(to_ref[2], 110, 50), (100, 50))
    assert np.allclose(to_ref[3], np.eye(3)) and np.allclose(at(to_ref[4], 98, 0), (100, 0))


def test_local_scale_and_warped_boxes_follow_a_zoom() -> None:
    zoom = np.array([[1.1, 0.0, 0.0], [0.0, 1.1, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(motion.local_scale(zoom, np.array([[10.0, 10.0], [500.0, 3.0]])), 1.1)
    boxes = motion.warp_boxes(np.array([[10.0, 20.0, 30.0, 60.0]]), zoom @ shift(5))
    assert np.allclose(boxes, [[16.5, 22.0, 38.5, 66.0]])
    # Perspective: the scale is the Jacobian's, not 1.
    persp = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.001, 1.0]])
    s = motion.local_scale(persp, np.array([[0.0, 100.0]]))[0]
    assert s == pytest.approx(1 / 1.1**1.5)


# The stage in a run ----------------------------------------------------------------------


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    workspace, videos = tmp_path / "ws", tmp_path / "videos"
    write_segments(videos / VIDEO)
    write_registry(workspace / registry.REGISTRY_DIR)
    monkeypatch.setattr(
        detect,
        "build_detector",
        lambda arm, device: lambda image: dets([[1, 2, 20, 40]], [0.9], [0]),
    )
    return {"workspace": workspace, "videos": videos}


def engine_run(ws: dict[str, Any], params: dict[str, Any]) -> Any:
    stages = {
        "ingest": {},
        "shots": GREEN_PARAMS,
        "detect": {"arm": RFDETR_ARM},
        "motion": params,
    }
    cfg = EngineConfig.from_dict("synthetic", {"video": VIDEO, "stages": stages})
    return run_engine(cfg, ws["workspace"], ws["videos"], available_stages(), REVISION)


def test_the_stage_is_registered_and_needs_detections() -> None:
    assert available_stages()["motion"] is motion.MOTION
    cfg = EngineConfig.from_dict("x", {"video": VIDEO, "stages": {"motion": MOTION}})
    with pytest.raises(EngineError, match="needs"):
        plan_stages(cfg, available_stages())


def test_the_stage_writes_a_row_per_frame_and_resets_at_cuts(ws: dict[str, Any]) -> None:
    result = engine_run(ws, MOTION)
    table = schema.read_table("camera_motion", result.run_dir / "motion")
    frames = schema.read_table("frames", result.run_dir / "ingest")
    shots = schema.read_table("shots", result.run_dir / "shots")
    assert table["frame"].tolist() == frames["frame"].tolist()
    assert len(shots) == 3
    # Flat colours: no corners, so no motion anywhere, and never into a shot's start.
    assert not table["valid"].any()
    for s in shots.itertuples():
        assert (table.loc[table["frame"] == s.first_frame, "shot_id"] == s.shot_id).all()
    rerun = engine_run(ws, {**MOTION, "mask": None})
    assert [r.cache_hit for r in rerun.stages] == [True, True, True, False]
