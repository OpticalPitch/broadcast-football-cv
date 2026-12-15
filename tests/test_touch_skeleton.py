"""L1 pose round 2: skeleton mappings to Halpe26, the crops and the two adapters, with the
models faked (no inference)."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.interfaces import PoseEstimator
from bfcv.research_cli import main
from bfcv.touch.config import (
    MediaPipePoseConfig,
    PoseRunConfig,
    PoseTableConfig,
    RFDetrKeypointConfig,
    load_pose_run_config,
)
from bfcv.touch.pose import (
    HEAD,
    HIP,
    L_ANKLE,
    L_BIG_TOE,
    L_HEEL,
    L_SMALL_TOE,
    N_KEYPOINTS,
    NECK,
    R_ANKLE,
    R_BIG_TOE,
    R_HEEL,
    R_SMALL_TOE,
    feet_scored,
)
from bfcv.touch.pose_mediapipe import MediaPipePoseEstimator
from bfcv.touch.pose_rfdetr import RFDetrKeypointEstimator, match_people
from bfcv.touch.run import KEYPOINT_COLUMNS, POSE_COLUMNS, reduce_to_coco17
from bfcv.touch.skeleton import (
    coco17_to_halpe26,
    halpe26_reduced_to_coco17,
    mediapipe33_to_halpe26,
    pinned_file,
    square_crop,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _points(n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Keypoint i at (i, 100 + i), score 0.5 + i / 100, for each of n poses."""
    kp = np.stack([np.arange(k), 100 + np.arange(k)], axis=1).astype(float)
    score = 0.5 + np.arange(k) / 100
    return np.repeat(kp[None], n, axis=0), np.repeat(score[None], n, axis=0)


def test_coco17_maps_body_points_and_puts_the_feet_on_the_ankles() -> None:
    kp, score = _points(2, 17)
    out, s = coco17_to_halpe26(kp, score)
    assert out.shape == (2, N_KEYPOINTS, 2) and s.shape == (2, N_KEYPOINTS)
    np.testing.assert_array_equal(out[:, :17], kp)
    np.testing.assert_array_equal(s[:, :17], score)
    for heel, toe, ankle in ((L_HEEL, L_BIG_TOE, L_ANKLE), (R_HEEL, R_BIG_TOE, R_ANKLE)):
        np.testing.assert_array_equal(out[:, heel], kp[:, ankle])
        np.testing.assert_array_equal(out[:, toe], kp[:, ankle])
        assert (s[:, heel] == score[:, ankle]).all() and (s[:, toe] == score[:, ankle]).all()
    np.testing.assert_array_equal(out[:, HEAD], kp[:, 0])  # the nose
    np.testing.assert_array_equal(out[:, NECK], (kp[:, 5] + kp[:, 6]) / 2)
    np.testing.assert_array_equal(out[:, HIP], (kp[:, 11] + kp[:, 12]) / 2)
    assert (s[:, NECK] == score[:, 5]).all() and (s[:, HIP] == score[:, 11]).all()
    assert (s[:, [L_SMALL_TOE, R_SMALL_TOE]] == 0).all()
    np.testing.assert_array_equal(out[:, L_SMALL_TOE], out[:, L_BIG_TOE])
    assert feet_scored(s, 0.3).tolist() == [2, 2]


def test_mediapipe33_takes_heels_and_foot_index() -> None:
    kp, score = _points(1, 33)
    out, s = mediapipe33_to_halpe26(kp, score)
    body = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    np.testing.assert_array_equal(out[0, :17], kp[0, body])
    assert out[0, L_HEEL].tolist() == [29, 129] and out[0, R_HEEL].tolist() == [30, 130]
    assert out[0, L_BIG_TOE].tolist() == [31, 131] and out[0, R_BIG_TOE].tolist() == [32, 132]
    assert s[0, L_HEEL] == score[0, 29] and s[0, R_BIG_TOE] == score[0, 32]
    np.testing.assert_array_equal(out[0, HEAD], kp[0, 0])
    np.testing.assert_array_equal(out[0, NECK], (kp[0, 11] + kp[0, 12]) / 2)  # shoulders
    np.testing.assert_array_equal(out[0, HIP], (kp[0, 23] + kp[0, 24]) / 2)


def test_reduced_halpe26_drops_everything_beyond_coco17() -> None:
    kp, score = _points(1, N_KEYPOINTS)
    out, s = halpe26_reduced_to_coco17(kp, score)
    expected, expected_s = coco17_to_halpe26(kp[:, :17], score[:, :17])
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(s, expected_s)
    assert out[0, L_HEEL].tolist() == kp[0, L_ANKLE].tolist() != kp[0, L_HEEL].tolist()


def test_mappings_check_shapes() -> None:
    with pytest.raises(ValueError, match="17"):
        coco17_to_halpe26(np.zeros((1, 26, 2)), np.zeros((1, 26)))
    with pytest.raises(ValueError, match="33"):
        mediapipe33_to_halpe26(np.zeros((1, 33, 2)), np.zeros((1, 17)))


def test_square_crop_pads_outside_the_image_and_keeps_the_minimum_side() -> None:
    image = np.arange(10 * 20 * 3, dtype=np.int64).reshape(10, 20, 3) % 251 + 1
    crop, x0, y0 = square_crop(image, np.array([2.0, 2.0, 6.0, 10.0]), 1.25)
    assert crop.shape == (10, 10, 3) and (x0, y0) == (-1, 1)
    assert (crop[:, 0] == 0).all()  # column -1 is outside the image
    np.testing.assert_array_equal(crop[:9, 1:], image[1:10, 0:9])
    assert (crop[9] == 0).all()  # row 10 is outside the image
    crop, x0, y0 = square_crop(image, np.array([8.0, 4.0, 12.0, 6.0]), 1.25, min_side_px=6)
    assert crop.shape == (6, 6, 3) and (x0, y0) == (7, 2)
    np.testing.assert_array_equal(crop, image[2:8, 7:13])


def test_pinned_file_checks_presence_and_checksum(tmp_path: Path) -> None:
    path = tmp_path / "w.task"
    with pytest.raises(FileNotFoundError, match="downloads nothing"):
        pinned_file(path, "0" * 64)
    path.write_bytes(b"abc")
    sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert pinned_file(path, sha) == path
    with pytest.raises(ValueError, match="another checksum"):
        pinned_file(path, "0" * 64)


class FakeLandmarker:
    """Finds a person only in crops wider than 15 px: landmark i at (i / 40, 0.5)."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []

    def __call__(self, rgb: np.ndarray) -> list:
        self.shapes.append(rgb.shape)
        if rgb.shape[1] <= 15:
            return []
        return [SimpleNamespace(x=i / 40, y=0.5, visibility=0.9) for i in range(33)]


def test_mediapipe_adapter_maps_crop_points_to_the_frame_and_leaves_misses_unscored() -> None:
    fake = FakeLandmarker()
    estimator = MediaPipePoseEstimator(fake, crop_margin=1.25)
    assert isinstance(estimator, PoseEstimator)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = np.array([[10.0, 10.0, 26.0, 42.0], [60.0, 60.0, 64.0, 68.0]])
    kp, score = estimator.estimate(image, boxes)
    assert kp.shape == (2, N_KEYPOINTS, 2) and score.shape == (2, N_KEYPOINTS)
    assert fake.shapes == [(40, 40, 3), (10, 10, 3)]  # 1.25 x 32 and 1.25 x 8
    # Box 1: crop at (-2, 6), side 40; nose (landmark 0) at (0, 20) in the crop.
    assert kp[0, 0].tolist() == [-2.0, 26.0]
    assert kp[0, L_HEEL].tolist() == pytest.approx([29 / 40 * 40 - 2, 26.0])
    assert np.allclose(score[0, :17], 0.9) and score[0, L_SMALL_TOE] == 0
    assert (score[1] == 0).all()  # no person in the small crop
    empty = estimator.estimate(image, np.zeros((0, 4)))
    assert empty[0].shape == (0, N_KEYPOINTS, 2) and empty[1].shape == (0, N_KEYPOINTS)


class FakeKeypointModel:
    """Two people in crop pixels; keypoint i of person p at (10 p + i, 5 p)."""

    def __init__(self, people_xyxy: np.ndarray) -> None:
        self.people = people_xyxy
        self.calls: list[tuple[tuple[int, ...], float]] = []

    def predict(self, images: np.ndarray, threshold: float = 0.5, **kwargs: object) -> object:
        self.calls.append((images.shape, threshold))
        n = len(self.people)
        xy = np.stack(
            [np.stack([10 * p + np.arange(17), np.full(17, 5.0 * p)], axis=1) for p in range(n)]
        )
        return SimpleNamespace(
            xy=xy, keypoint_confidence=np.full((n, 17), 0.7), data={"xyxy": self.people}
        )


def _rfkp_cfg() -> RFDetrKeypointConfig:
    return RFDetrKeypointConfig("w.pth", "0" * 64, "cpu", 1.25, 576, 0.1, 0.5)


def test_rfdetr_adapter_crops_once_matches_people_and_shifts_to_the_frame() -> None:
    # Frame 1920 x 1080; boxes far from the edges. The union is 100 x 200, so the crop is
    # the 576 px minimum around its centre (1050, 600): top left (762, 312).
    boxes = np.array([[1000.0, 500.0, 1040.0, 600.0], [1060.0, 600.0, 1100.0, 700.0]])
    people = np.array([[298.0, 288.0, 338.0, 388.0], [500.0, 0.0, 540.0, 50.0]])  # crop px
    model = FakeKeypointModel(people)
    estimator = RFDetrKeypointEstimator(model, _rfkp_cfg())
    kp, score = estimator.estimate(np.zeros((1080, 1920, 3), dtype=np.uint8), boxes)
    assert model.calls == [((576, 576, 3), 0.1)]
    # Person 0 is box 1 shifted by the crop: (1060, 600, 1100, 700). Person 1 matches none.
    assert (score[0] == 0).all()
    assert kp[1, 0].tolist() == [762.0, 312.0]  # keypoint 0 of person 0, (0, 0) in the crop
    assert kp[1, L_HEEL].tolist() == kp[1, L_ANKLE].tolist() == [762.0 + 15, 312.0]
    assert score[1, 0] == pytest.approx(0.7)


def test_match_people_pairs_by_iou_from_the_bound() -> None:
    boxes = np.array([[0.0, 0, 10, 10], [20, 0, 30, 10]])
    people = np.array([[21.0, 0, 31, 10], [0, 0, 10, 4], [0, 0, 10, 9]])
    assert match_people(boxes, people, 0.5) == {0: 2, 1: 0}
    assert match_people(boxes, people[[1]], 0.5) == {}  # IoU 0.4 only
    assert match_people(boxes, np.zeros((0, 4)), 0.5) == {}


def _pose_raw(name: str) -> dict:
    with open(REPO_ROOT / "configs" / f"{name}.yaml") as f:
        return yaml.safe_load(f)


def test_round2_pose_configs_load_their_backends() -> None:
    mp = load_pose_run_config(
        REPO_ROOT / "configs" / "touch_soccana_mediapipe_pose_trackball.yaml"
    ).model
    assert mp == MediaPipePoseConfig(
        Path("weights/mediapipe/pose_landmarker_heavy.task"),
        "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b",
        1.25,
    )
    rf = load_pose_run_config(
        REPO_ROOT / "configs" / "touch_soccana_rfkpose_pose_gtball.yaml"
    ).model
    assert rf == RFDetrKeypointConfig(
        "rf-detr-keypoint-preview-xlarge.pth",
        "2b70ddf51d2b9e026b340030c7d9bd2cdca2532d081ec16fce8d1695b0ce6d98",
        "cpu",
        1.25,
        576,
        0.1,
        0.5,
    )
    table = load_pose_run_config(
        REPO_ROOT / "configs" / "touch_soccana_body7coco_pose_trackball.yaml"
    ).model
    assert table == PoseTableConfig(
        Path("outputs/touch_soccana_pose_trackball/pose.parquet"), "coco17"
    )


def test_pose_config_refuses_an_unknown_backend_or_skeleton() -> None:
    raw = _pose_raw("touch_soccana_body7coco_pose_trackball")
    raw["pose"]["skeleton"] = "halpe26"
    with pytest.raises(ValueError, match="coco17"):
        PoseRunConfig.from_dict("x", raw)
    raw["pose"]["backend"] = "openpose"
    with pytest.raises(ValueError, match="backend"):
        PoseRunConfig.from_dict("x", raw)


def _halpe_rows() -> pd.DataFrame:
    kp, score = _points(2, N_KEYPOINTS)
    flat = np.concatenate([kp, score[:, :, None]], axis=2).reshape(2, -1)
    meta = pd.DataFrame(
        {
            "split": "train",
            "clip_id": "SNGS-1",
            "action_class": "Corner",
            "frame_idx": [3, 3],
            "track_id": [1, 2],
            "ball_rank": [1, 2],
            "ball_dist_px": [0.0, 5.0],
            "bbox_height_px": [100.0, 90.0],
            "keypoint_height_px": [1.0, 1.0],
        }
    )
    return pd.concat([meta, pd.DataFrame(flat, columns=KEYPOINT_COLUMNS)], axis=1)


def test_reduce_to_coco17_rewrites_keypoints_and_height_only() -> None:
    rows = _halpe_rows()
    out = reduce_to_coco17(rows, 0.3)
    assert list(out.columns) == POSE_COLUMNS
    keep = [c for c in POSE_COLUMNS if c not in KEYPOINT_COLUMNS and c != "keypoint_height_px"]
    pd.testing.assert_frame_equal(out[keep], rows[keep])
    assert out[f"kp{L_HEEL}_x_px"].tolist() == [float(L_ANKLE)] * 2
    assert out[f"kp{HEAD}_y_px"].tolist() == [100.0] * 2  # the nose
    # Trunk nose -> neck -> mid hip plus hip -> knee -> ankle -> ankle.
    assert out["keypoint_height_px"].iloc[0] != rows["keypoint_height_px"].iloc[0]
    assert np.isfinite(out["keypoint_height_px"]).all()


def test_run_reduces_a_pose_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _pose_raw("touch_soccana_body7coco_pose_trackball")
    raw["pose"]["source"] = "in/pose.parquet"
    raw["outputs"]["pose"] = "out/pose.parquet"
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "red.yaml").write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    assert main(["run", "red"]) == 1
    assert "no pose table: in/pose.parquet" in capsys.readouterr().err
    (tmp_path / "in").mkdir()
    _halpe_rows().to_parquet(tmp_path / "in" / "pose.parquet", index=False)
    assert main(["run", "red"]) == 0
    out = capsys.readouterr().out
    assert "reduced to coco17: 2 poses" in out and "keypoint height 100.0%" in out
    table = pd.read_parquet(tmp_path / "out" / "pose.parquet")
    pd.testing.assert_frame_equal(table, reduce_to_coco17(_halpe_rows(), 0.3))


def test_run_says_what_is_missing_for_the_pinned_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _pose_raw("touch_soccana_mediapipe_pose_gtball")
    raw["outputs"]["pose"] = "out/pose.parquet"
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "mp.yaml").write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env_file: tmp_path)
    monkeypatch.setattr(cli, "load_windows", lambda path: {"SNGS-1": None})
    monkeypatch.setattr(
        cli,
        "discover_setpiece_clips",
        lambda root, splits, actions: [SimpleNamespace(clip_id="SNGS-1")],
    )
    assert main(["run", "mp"]) == 1
    assert "downloads nothing" in capsys.readouterr().err
