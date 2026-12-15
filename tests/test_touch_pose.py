"""B2: the players nearest the ball in the image, and the height from their skeleton."""

from pathlib import Path

import numpy as np
import pytest

from bfcv.interfaces import PoseEstimator, Poses
from bfcv.touch.config import load_pose_run_config
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.pose import (
    HEAD,
    HIP,
    L_ANKLE,
    L_BIG_TOE,
    L_HEEL,
    L_HIP,
    L_KNEE,
    N_KEYPOINTS,
    NECK,
    R_ANKLE,
    R_BIG_TOE,
    R_HEEL,
    R_HIP,
    R_KNEE,
    RtmlibPoseEstimator,
    box_distance_px,
    feet_scored,
    keypoint_height_px,
    nearest_players,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

BOX = GtBox(1, "player", 100.0, 200.0, 140.0, 300.0)


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        ((120.0, 250.0), 0.0),  # inside
        ((140.0, 300.0), 0.0),  # corner
        ((150.0, 250.0), 10.0),  # right of the box
        ((120.0, 190.0), 10.0),  # above
        ((97.0, 304.0), 5.0),  # diagonal from the bottom-left corner
    ],
)
def test_box_distance(point: tuple[float, float], expected: float) -> None:
    assert box_distance_px(BOX, *point) == pytest.approx(expected)


def test_nearest_players_rank_by_distance_then_track_id() -> None:
    far = GtBox(3, "player", 500.0, 200.0, 540.0, 300.0)
    near = GtBox(7, "goalkeeper", 160.0, 200.0, 200.0, 300.0)
    over = GtBox(9, "player", 90.0, 180.0, 150.0, 320.0)  # also contains the ball
    ranked = nearest_players((120.0, 250.0), [far, over, near, BOX], k=3)
    assert [b.track_id for b, _ in ranked] == [1, 9, 7]
    assert [d for _, d in ranked] == pytest.approx([0.0, 0.0, 40.0])


def test_nearest_players_with_fewer_boxes_than_k() -> None:
    assert nearest_players((0.0, 0.0), [BOX], k=3) == [(BOX, pytest.approx(223.60679))]
    assert nearest_players((0.0, 0.0), [], k=3) == []


def _skeleton() -> tuple[np.ndarray, np.ndarray]:
    """One player: trunk 70 px, straight left leg 85 px, bent right leg 105 px."""
    kp = np.zeros((1, N_KEYPOINTS, 2))
    kp[0, HEAD], kp[0, NECK], kp[0, HIP] = (0, 0), (0, 20), (0, 70)
    kp[0, L_HIP], kp[0, L_KNEE], kp[0, L_ANKLE], kp[0, L_HEEL] = (
        (-5, 70),
        (-5, 110),
        (-5, 150),
        (-5, 155),
    )
    kp[0, R_HIP], kp[0, R_KNEE], kp[0, R_ANKLE], kp[0, R_HEEL] = (
        (5, 70),
        (35, 110),
        (5, 150),
        (5, 155),
    )
    return kp, np.full((1, N_KEYPOINTS), 0.9)


def test_keypoint_height_sums_segments_and_averages_the_legs() -> None:
    kp, score = _skeleton()
    assert keypoint_height_px(kp, score, 0.3) == pytest.approx([70 + (85 + 105) / 2])


def test_keypoint_height_uses_the_scored_leg_only() -> None:
    kp, score = _skeleton()
    score[0, R_KNEE] = 0.1
    assert keypoint_height_px(kp, score, 0.3) == pytest.approx([70 + 85])


def test_keypoint_height_is_nan_without_trunk_or_legs() -> None:
    kp, score = _skeleton()
    no_neck = score.copy()
    no_neck[0, NECK] = 0.1
    no_legs = score.copy()
    no_legs[0, [L_HEEL, R_ANKLE]] = 0.1
    assert np.isnan(keypoint_height_px(kp, no_neck, 0.3)).all()
    assert np.isnan(keypoint_height_px(kp, no_legs, 0.3)).all()
    assert keypoint_height_px(kp[:0], score[:0], 0.3).shape == (0,)


def test_feet_scored_needs_heel_and_big_toe() -> None:
    score = np.full((3, N_KEYPOINTS), 0.9)
    score[1, L_BIG_TOE] = 0.1
    score[2, [L_HEEL, R_BIG_TOE]] = 0.1
    assert feet_scored(score, 0.3).tolist() == [2, 1, 0]


class _FakeRtmPose:
    def __init__(self) -> None:
        self.calls: list[list[list[float]]] = []

    def __call__(self, image: np.ndarray, bboxes: list) -> tuple[np.ndarray, np.ndarray]:
        self.calls.append(bboxes)
        n = len(bboxes)
        return np.ones((n, N_KEYPOINTS, 2), dtype=np.float32), np.ones(
            (n, N_KEYPOINTS), dtype=np.float32
        )


def test_rtmlib_adapter_passes_boxes_and_returns_float64() -> None:
    model = _FakeRtmPose()
    estimator = RtmlibPoseEstimator(model)
    assert isinstance(estimator, PoseEstimator)
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    kp, score = estimator.estimate(image, np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]))
    assert kp.shape == (2, N_KEYPOINTS, 2) and kp.dtype == np.float64
    assert score.shape == (2, N_KEYPOINTS) and score.dtype == np.float64
    assert model.calls == [[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]]

    kp, score = estimator.estimate(image, np.zeros((0, 4)))
    assert kp.shape == (0, N_KEYPOINTS, 2) and score.shape == (0, N_KEYPOINTS)
    assert len(model.calls) == 1  # rtmlib would pose the whole frame for no box


def test_poses_checks_shapes() -> None:
    poses = Poses(
        frame_idx=np.array([1, 1]),
        track_id=np.array([4, 9]),
        keypoints_px=np.zeros((2, N_KEYPOINTS, 2)),
        score=np.zeros((2, N_KEYPOINTS)),
    )
    assert len(poses) == 2
    with pytest.raises(ValueError, match="keypoints_px"):
        Poses(np.array([1]), np.array([4]), np.zeros((1, 3)), np.zeros((1, N_KEYPOINTS)))


def test_pose_run_config_loads() -> None:
    cfg = load_pose_run_config(REPO_ROOT / "configs" / "touch_pose_gtball.yaml")
    assert cfg.name == "touch_pose_gtball"
    assert cfg.nearest_k == 2
    assert cfg.model.input_size == (192, 256)
    assert cfg.model.device == "cpu"
    assert len(cfg.model.sha256) == 64
    assert cfg.windows == Path("data/labels/touch_windows.csv")
    assert cfg.output == Path("outputs/touch_pose_gtball/pose.parquet")
