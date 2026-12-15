"""B4 depth of the ball and of the players nearest it, with the depth model faked."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.io import ClipInfo
from bfcv.research_cli import main
from bfcv.touch.ball_series import from_gt
from bfcv.touch.config import DepthConfig, DepthRunConfig
from bfcv.touch.depth import (
    DEPTH_COLUMNS,
    ball_crop,
    depth_clip,
    frame_depths,
    region_depth,
    summary_lines,
    torso_region,
)
from bfcv.touch.gt_boxes import GtBox, gt_ball_by_frame, gt_boxes_by_frame

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG = DepthConfig(
    n_candidates=5,
    crop_min_px=100,
    crop_max_px=300,
    torso_x=(0.3, 0.7),
    torso_y=(0.2, 0.6),
    ring_diam=1.0,
)
IMAGE = np.zeros((400, 600, 3), dtype=np.uint8)


class ColumnDepth:
    """Depth equal to the column index of the crop, so a region's depth is where it lies."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, int]] = []

    def estimate(self, image: np.ndarray) -> np.ndarray:
        self.shapes.append(image.shape[:2])
        return np.tile(np.arange(image.shape[1], dtype=np.float64), (image.shape[0], 1))


def _box(track_id: int, x1: float, y1: float, x2: float, y2: float) -> GtBox:
    return GtBox(track_id, "player", x1, y1, x2, y2)


def test_crop_holds_the_boxes_and_stays_within_its_bounds_and_the_image() -> None:
    near = _box(1, 280, 150, 320, 250)  # reaches 50 px from the ball at (300, 200)
    assert ball_crop((300, 200), [near], (600, 400), CFG) == (250, 150, 100)
    wide = _box(2, 180, 150, 220, 250)  # reaches 120 px: side 240
    assert ball_crop((300, 200), [near, wide], (600, 400), CFG) == (180, 80, 240)
    far = _box(3, 0, 150, 40, 250)  # reaches 300 px: clamped to the largest side
    assert ball_crop((300, 200), [far], (600, 400), CFG) == (150, 50, 300)
    # Near the border the crop is shifted inside and the ball leaves its centre.
    assert ball_crop((10, 395), [], (600, 400), CFG) == (0, 300, 100)
    # A crop cannot be larger than the image.
    assert ball_crop((300, 200), [far], (600, 250), CFG) == (175, 0, 250)


def test_torso_region_is_the_middle_of_the_box() -> None:
    assert torso_region(_box(1, 100, 200, 200, 400), CFG) == pytest.approx((130, 240, 170, 320))


def test_region_depth_is_the_median_of_the_covered_pixels() -> None:
    depth = np.tile(np.arange(10, dtype=np.float64), (10, 1))
    assert region_depth(depth, (2, 0, 5, 10)) == 3.0  # columns 2, 3, 4
    assert region_depth(depth, (2.5, 0, 3.5, 10)) == 2.5  # touches columns 2 and 3
    assert region_depth(depth, (-5, 0, 2, 10)) == 0.5  # clipped to columns 0 and 1
    assert np.isnan(region_depth(depth, (12, 0, 15, 10)))
    assert np.isnan(region_depth(depth, (3, 3, 3, 3)))
    # A ring: columns 0 to 8 without columns 3 to 5 on every row.
    assert region_depth(depth, (0, 0, 9, 10), hole=(3, 0, 6, 10)) == 4.0
    assert np.isnan(region_depth(depth, (3, 0, 6, 10), hole=(0, 0, 10, 10)))


def test_frame_depths_reads_players_ball_and_ring_from_the_crop() -> None:
    fake = ColumnDepth()
    left, right = _box(1, 240, 150, 280, 250), _box(2, 330, 150, 350, 250)
    players, ball, ring, side = frame_depths(IMAGE, (300, 200), 10, [left, right], fake, CFG)
    # Reach 60 px: a crop of 120 px from x 240. Torsos: columns 252..267 and 336..343.
    assert side == 120 and fake.shapes == [(120, 120)]
    assert players == [pytest.approx(19.5), pytest.approx(99.5)]
    assert ball == pytest.approx(59.5)  # columns 55..64
    assert ring == pytest.approx(59.5)  # symmetric around the ball
    # A box outside the crop has no depth.
    out = _box(3, 0, 150, 20, 250)
    cfg = DepthConfig(5, 100, 100, (0.3, 0.7), (0.2, 0.6), 1.0)
    players, _, _, side = frame_depths(IMAGE, (300, 200), 10, [out], fake, cfg)
    assert side == 100 and np.isnan(players[0])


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
        "info": {"game_id": 1},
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


def _run(frames, load=lambda f: IMAGE, max_bridge: int = 0):
    labels = _labels()
    clip = ClipInfo("train", "SNGS-1", Path("unused"), "Corner", 375)
    series = from_gt("SNGS-1", gt_ball_by_frame(labels), np.arange(1, 6), max_bridge)
    fake = ColumnDepth()
    return clip, depth_clip(clip, frames, series, gt_boxes_by_frame(labels), load, fake, CFG), fake


def test_depth_clip_gives_one_row_per_candidate_and_counts_what_is_missing() -> None:
    _, run, fake = _run([2, 2, 3, 4, 5, 9])
    assert (run.n_frames, run.n_no_ball, run.n_no_player, run.n_no_image) == (5, 2, 1, 0)
    assert list(run.rows.columns) == DEPTH_COLUMNS
    # Frame 2: ball at x 220, players by distance 3 (inside), 1, 2. Frame 5: player 1.
    assert run.rows["frame_idx"].tolist() == [2, 2, 2, 5]
    assert run.rows["track_id"].tolist() == [3, 1, 2, 1]
    assert run.rows["box_rank"].tolist() == [1, 2, 3, 1]
    assert run.rows["ball_diameter_px"].tolist() == [10.0] * 4
    assert len(fake.shapes) == 2 and run.rows["ball_depth"].notna().all()
    # The ball's depth repeats over the candidates of a frame; the players' differ.
    frame2 = run.rows[run.rows["frame_idx"] == 2]
    assert frame2["ball_depth"].nunique() == 1 and frame2["player_depth"].nunique() == 3


def test_depth_clip_counts_a_missing_image_and_runs_a_bridged_frame() -> None:
    _, run, _ = _run([2], load=lambda f: None)
    assert (run.n_frames, run.n_no_image, len(run.rows)) == (1, 1, 0)
    # With bridging frame 3 has a ball position and no measured diameter: the median is used.
    _, run, _ = _run([3], max_bridge=5)
    assert run.rows["frame_idx"].tolist() == [3] and run.rows["ball_diameter_px"].tolist() == [10.0]


def test_summary_lines_report_per_action_and_all() -> None:
    clip, run, _ = _run([2, 3, 4, 5])
    lines = summary_lines([(clip, run)])
    assert [line.split(":")[0] for line in lines] == ["Corner", "All"]
    assert "1 clips, 4 frames, 1 without a ball position, 1 without a player box" in lines[0]
    assert "2 run, 4 candidates" in lines[0] and "frames with a ball depth 100.0%" in lines[0]
    empty = summary_lines([(clip, _run([3])[1])])
    assert "0 run, 0 candidates" in empty[0] and "no frame run" in empty[0]


def _config(ball: str) -> dict:
    with open(REPO_ROOT / "configs" / f"touch_depth_{ball}ball.yaml") as f:
        return yaml.safe_load(f)


def test_configs_load_and_differ_only_in_the_ball_and_the_inputs() -> None:
    gt = DepthRunConfig.from_dict("touch_depth_gtball", _config("gt"))
    track = DepthRunConfig.from_dict("touch_depth_trackball", _config("track"))
    assert gt.ball == "gt" and gt.ball_track is None
    assert track.ball == "track"
    assert track.ball_track == Path("outputs/touch_ball_track_stab/ball_track.parquet")
    assert gt.input_touches == Path("outputs/touch_classifier_gtball/touches.parquet")
    assert track.input_touches == Path("outputs/touch_classifier_trackball_kick/touches.parquet")
    for field in ("model", "depth", "label_offsets", "pad_frames", "max_bridge"):
        assert getattr(gt, field) == getattr(track, field), field
    assert gt.model.model_id == "depth-anything/Depth-Anything-V2-Small-hf"
    assert len(gt.model.revision) == 40 and gt.model.input_px == 518
    assert gt.depth == DepthConfig(5, 518, 1080, (0.3, 0.7), (0.2, 0.6), 1.0)
    assert gt.label_offsets == (-2, -1, 0, 1, 2)
    # The same candidates and training frames as the attribution it is for.
    with open(REPO_ROOT / "configs" / "touch_attr_gtball.yaml") as f:
        attr = yaml.safe_load(f)["attribution"]
    assert gt.depth.n_candidates == attr["n_candidates"]
    assert list(gt.label_offsets) == attr["train_offsets"]


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("ball", "source", "tiles", "ball.source must be gt or track"),
        ("paths", "ball_track", "x.parquet", "paths.ball_track is set if and only if"),
        ("depth", "crop_min_px", 2000, "crop_min_px must be positive and at most"),
        ("depth", "n_candidates", 1, "n_candidates must be at least 2"),
        ("depth", "torso_x", [0.7, 0.3], "depth.torso_x must be an ascending pair"),
        ("depth", "ring_diam", 0, "ring_diam must be positive"),
    ],
)
def test_config_rejects_bad_values(section: str, key: str, value: object, message: str) -> None:
    raw = _config("gt")
    raw[section][key] = value
    with pytest.raises(ValueError, match=message):
        DepthRunConfig.from_dict("x", raw)


def test_run_dispatches_a_depth_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _config("gt")
    config["touch_labels"] = {"windows": "labels/windows.csv", "touches": "labels/touches.csv"}
    config["paths"]["input_touches"] = "out/touches.parquet"
    config["outputs"]["depth"] = "out/depth.parquet"
    config["depth"]["crop_min_px"], config["depth"]["crop_max_px"] = 100, 300
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "depth.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "labels").mkdir()
    pd.DataFrame(
        [{"split": "train", "clip_id": "SNGS-1", "start_frame": 1, "end_frame": 5}]
    ).to_csv(tmp_path / "labels" / "windows.csv", index=False)
    pd.DataFrame(
        [
            {
                "split": "train",
                "clip_id": "SNGS-1",
                "frame_idx": 4,
                "track_id": 1,
                "x_px": 0.0,
                "y_px": 0.0,
                "body_part": "foot",
            }
        ]
    ).to_csv(tmp_path / "labels" / "touches.csv", index=False)
    (tmp_path / "SNGS-1").mkdir()
    (tmp_path / "SNGS-1" / "Labels-GameState.json").write_text(json.dumps(_labels()))
    clips = [ClipInfo("train", "SNGS-1", tmp_path / "SNGS-1", "Corner", 375)]
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env_file: tmp_path)
    monkeypatch.setattr(cli, "discover_setpiece_clips", lambda root, splits, actions: clips)
    monkeypatch.setattr(cli, "load_frame", lambda clip_path, f: IMAGE)
    monkeypatch.setattr(cli.TransformersDepthEstimator, "from_config", lambda cfg: ColumnDepth())

    assert main(["run", "depth"]) == 1
    assert "no input touch table: out/touches.parquet" in capsys.readouterr().err
    (tmp_path / "out").mkdir()
    pd.DataFrame({"clip_id": ["SNGS-1", "SNGS-9"], "frame_idx": [1, 2]}).to_parquet(
        tmp_path / "out" / "touches.parquet", index=False
    )
    assert main(["run", "depth"]) == 0
    table = pd.read_parquet(tmp_path / "out" / "depth.parquet")
    assert list(table.columns) == DEPTH_COLUMNS
    # The touch on frame 1 and the label on 4 with 2 to 6 around it: frames 1 to 6. With
    # the ball bridged over frame 3, frames 1, 2, 3 and 5 have a ball and a player box.
    assert table["frame_idx"].tolist() == [1, 2, 2, 2, 3, 5]
    out = capsys.readouterr().out
    assert "config depth  clips 1  ball gt  candidates 5" in out
    assert "wrote: out/depth.parquet" in out
    assert "All: 1 clips, 6 frames, 1 without a ball position, 1 without a player box" in out

    config["outputs"]["depth"] = "data/depth.parquet"
    (tmp_path / "configs" / "bad.yaml").write_text(yaml.safe_dump(config))
    assert main(["run", "bad"]) == 1
    assert "depth output must not be under data/" in capsys.readouterr().err
