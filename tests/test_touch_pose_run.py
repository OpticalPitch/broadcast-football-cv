"""B2 pose run over a label window, with the pose model and the clip faked."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import cli
from bfcv.cli import main
from bfcv.io import ClipInfo
from bfcv.touch.config import PoseRunConfig, load_pose_run_config
from bfcv.touch.labels import TouchWindow
from bfcv.touch.pose import N_KEYPOINTS
from bfcv.touch.run import POSE_COLUMNS, pose_clip, summary_lines

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE = np.zeros((20, 20, 3), dtype=np.uint8)


class FakePose:
    """A vertical skeleton spanning each box: every keypoint on the box centre line."""

    def __init__(self) -> None:
        self.n_boxes: list[int] = []

    def estimate(self, image: np.ndarray, bbox_xyxy_px: np.ndarray):
        self.n_boxes.append(len(bbox_xyxy_px))
        x = (bbox_xyxy_px[:, 0] + bbox_xyxy_px[:, 2]) / 2
        y = np.linspace(bbox_xyxy_px[:, 1], bbox_xyxy_px[:, 3], N_KEYPOINTS, axis=1)
        kp = np.stack([np.repeat(x[:, None], N_KEYPOINTS, axis=1), y], axis=2)
        return kp, np.full((len(bbox_xyxy_px), N_KEYPOINTS), 0.8)


def _player(image_id: str, track_id: int, x: float) -> dict:
    return {
        "image_id": image_id,
        "category_id": 1,
        "track_id": track_id,
        "attributes": {"role": "player"},
        "bbox_image": {"x": x, "y": 100, "w": 40, "h": 100},
    }


def _ball(image_id: str, x: float) -> dict:
    return {
        "image_id": image_id,
        "category_id": 4,
        "bbox_image": {"x": x, "y": 190, "w": 10, "h": 10},
    }


def _labels() -> dict:
    """Frames 1..5: 2 has three players and a ball, 3 no ball, 4 a ball and no player."""
    return {
        "images": [{"file_name": f"{f:06d}.jpg", "image_id": f"img{f}"} for f in range(1, 6)],
        "annotations": [
            _player("img1", 1, 100),
            _ball("img1", 115),
            _player("img2", 1, 100),
            _player("img2", 2, 300),
            _player("img2", 3, 200),
            _ball("img2", 215),
            _player("img3", 1, 100),
            _ball("img4", 215),
            _player("img5", 1, 100),
            _ball("img5", 500),
        ],
    }


def _config() -> PoseRunConfig:
    return load_pose_run_config(REPO_ROOT / "configs" / "b2_pose_gt.yaml")


def test_pose_clip_poses_the_nearest_players_inside_the_window() -> None:
    clip = ClipInfo("train", "SNGS-1", Path("unused"), "Corner", 375)
    fake = FakePose()
    run = pose_clip(
        clip, TouchWindow("train", "SNGS-1", 2, 5), _labels(), lambda f: IMAGE, fake, _config()
    )
    assert list(run.rows.columns) == POSE_COLUMNS
    assert (run.n_frames, run.n_no_ball, run.n_no_player) == (4, 1, 1)
    assert fake.n_boxes == [2, 1]  # frame 2 has three players, k is 2; frame 5 has one
    rows = run.rows
    assert rows["frame_idx"].tolist() == [2, 2, 5]
    assert rows["track_id"].tolist() == [3, 1, 1]  # ball inside box 3, box 1 is 80 px away
    assert rows["ball_rank"].tolist() == [1, 2, 1]
    assert rows["ball_dist_px"].tolist() == pytest.approx([0.0, 80.0, 365.0])
    assert rows["bbox_height_px"].tolist() == [100.0, 100.0, 100.0]
    assert rows["kp0_x_px"].tolist() == [220.0, 120.0, 120.0]
    assert (rows["action_class"] == "Corner").all()


def test_pose_clip_skips_missing_frames_and_handles_no_pose() -> None:
    clip = ClipInfo("train", "SNGS-1", Path("unused"), "Corner", 375)
    run = pose_clip(
        clip, TouchWindow("train", "SNGS-1", 3, 4), _labels(), lambda f: None, FakePose(), _config()
    )
    assert run.n_frames == 0 and run.rows.empty
    assert list(run.rows.columns) == POSE_COLUMNS
    lines = summary_lines([(clip, run)], _config())
    assert lines[0].startswith("Corner: 1 clips, 0 window frames") and "0 poses" in lines[0]


def test_summary_lines_report_per_action_and_all() -> None:
    cfg = _config()
    fake = FakePose()
    runs = []
    for clip_id, action in (("SNGS-1", "Corner"), ("SNGS-2", "Direct free-kick")):
        clip = ClipInfo("train", clip_id, Path("unused"), action, 375)
        window = TouchWindow("train", clip_id, 1, 5)
        runs.append((clip, pose_clip(clip, window, _labels(), lambda f: IMAGE, fake, cfg)))
    lines = summary_lines(runs, cfg)
    assert [line.split(":")[0] for line in lines] == ["Corner", "Direct free-kick", "All"]
    assert "5 window frames, 1 without a ball box, 1 without a player box, 4 poses" in lines[0]
    assert "both feet 100.0%" in lines[0] and "keypoint height 100.0%" in lines[0]
    assert "2 clips, 10 window frames" in lines[2] and "8 poses" in lines[2]


def test_run_dispatches_a_pose_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with open(REPO_ROOT / "configs" / "b2_pose_gt.yaml") as f:
        config = yaml.safe_load(f)
    config["touch_labels"]["windows"] = "labels/touch_windows.csv"
    config["outputs"]["pose"] = "out/pose.parquet"
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "pose.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "labels").mkdir()
    pd.DataFrame(
        [{"split": "train", "clip_id": "SNGS-1", "start_frame": 2, "end_frame": 5}]
    ).to_csv(tmp_path / "labels" / "touch_windows.csv", index=False)
    clips = []
    for clip_id in ("SNGS-1", "SNGS-2"):  # SNGS-2 has no window
        (tmp_path / clip_id).mkdir()
        (tmp_path / clip_id / "Labels-GameState.json").write_text(json.dumps(_labels()))
        clips.append(ClipInfo("train", clip_id, tmp_path / clip_id, "Corner", 375))
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env_file: tmp_path)
    monkeypatch.setattr(cli, "discover_setpiece_clips", lambda root, splits, actions: clips)
    monkeypatch.setattr(cli, "load_frame", lambda clip_path, f: IMAGE)
    monkeypatch.setattr(cli.RtmlibPoseEstimator, "from_config", lambda cfg: FakePose())

    assert main(["run", "pose"]) == 0
    table = pd.read_parquet(tmp_path / "out" / "pose.parquet")
    assert list(table.columns) == POSE_COLUMNS
    assert table["clip_id"].unique().tolist() == ["SNGS-1"]
    assert len(table) == 3
    out = capsys.readouterr().out
    assert "config pose  clips 1  nearest_k 2" in out
    assert "wrote: out/pose.parquet" in out
    assert "All: 1 clips, 4 window frames" in out


def test_run_refuses_a_pose_output_under_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with open(REPO_ROOT / "configs" / "b2_pose_gt.yaml") as f:
        config = yaml.safe_load(f)
    config["outputs"]["pose"] = "data/labels/pose.parquet"
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "pose.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    assert main(["run", "pose"]) == 1
    assert "must not be under data/" in capsys.readouterr().err
