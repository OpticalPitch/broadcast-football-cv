"""Boxes from a tile around the ball, added to the tracker's (NB step D2)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from test_pipeline import _make_clip

from bfcv import research_cli as cli
from bfcv.interfaces import Detections, Image
from bfcv.io import ClipInfo
from bfcv.touch.config import TileBoxesRunConfig
from bfcv.touch.player_boxes import PLAYER_BOX_COLUMNS
from bfcv.touch.tile_boxes import TileBoxConfig, add_tile_boxes, link_ids, tile_origin

REPO_ROOT = Path(__file__).resolve().parents[1]
CLIP = ClipInfo("valid", "SNGS-001", Path("."), "Corner", 375)
PLAYER, REFEREE = 0, 2
CFG = TileBoxConfig(tile_px=640, overlap_iou=0.5, link_min_iou=0.3, first_id=100000)
IMAGE = np.zeros((1080, 1920, 3), dtype=np.uint8)
BOX = ["x1_px", "y1_px", "x2_px", "y2_px"]


class ScriptedDetector:
    """Gives the boxes scripted per frame, in tile pixels, and records the crops."""

    def __init__(self, by_frame: dict[int, list[tuple[float, float, float, float, int]]]) -> None:
        self.by_frame = by_frame
        self.shapes: list[tuple[int, ...]] = []
        self.frames: list[int] = []

    def detect(self, image: Image, frame_idx: int) -> Detections:
        self.shapes.append(image.shape)
        self.frames.append(frame_idx)
        boxes = self.by_frame.get(frame_idx, [])
        return Detections(
            frame_idx=np.full(len(boxes), frame_idx, dtype=np.int64),
            bbox_xyxy_px=np.array([b[:4] for b in boxes], dtype=np.float64).reshape(-1, 4),
            score=np.full(len(boxes), 0.7),
            class_id=np.array([b[4] for b in boxes], dtype=np.int64),
        )


def _tracked(rows: list[tuple[int, int, float, float, float, float]]) -> pd.DataFrame:
    """Tracker rows ``(frame, track id, x1, y1, x2, y2)`` of ``CLIP``."""
    table = pd.DataFrame(rows, columns=["frame_idx", "track_id", *BOX]).astype(
        {"frame_idx": "int64", "track_id": "int64", **dict.fromkeys(BOX, "float64")}
    )
    table = table.assign(split="valid", clip_id="SNGS-001", action_class="Corner", conf=0.9)
    return table[PLAYER_BOX_COLUMNS]


def test_the_tile_is_centred_on_the_ball_and_moved_inside_the_frame() -> None:
    assert tile_origin((1000.0, 500.0), 1920, 1080, 640) == (680, 180)
    assert tile_origin((10.0, 1075.0), 1920, 1080, 640) == (0, 440)
    assert tile_origin((1915.0, 5.0), 1920, 1080, 640) == (1280, 0)
    assert tile_origin((100.0, 100.0), 300, 200, 640) == (0, 0)  # a frame under a tile


def test_a_tile_box_is_added_in_frame_pixels_where_the_tracker_has_none() -> None:
    # Tile origin (680, 180). The first tile box lies on the tracker's box, the second
    # overlaps it by less than half, the third is a referee-class box elsewhere.
    tracked = _tracked([(4, 7, 700.0, 200.0, 740.0, 300.0)])
    detector = ScriptedDetector(
        {
            4: [
                (22.0, 20.0, 60.0, 120.0, PLAYER),
                (45.0, 20.0, 85.0, 120.0, PLAYER),
                (300.0, 100.0, 340.0, 200.0, REFEREE),
            ]
        }
    )
    out = add_tile_boxes(CLIP, tracked, [4], {4: (1000.0, 500.0)}, lambda f: IMAGE, detector, CFG)
    assert list(out.columns) == PLAYER_BOX_COLUMNS
    assert detector.shapes == [(640, 640, 3)]
    pd.testing.assert_frame_equal(out.iloc[:1], tracked)  # the tracker's row is unchanged
    added = out.iloc[1:]
    assert added["track_id"].tolist() == [100000, 100001]
    assert added[BOX].values.tolist() == [
        [725.0, 200.0, 765.0, 300.0],
        [980.0, 280.0, 1020.0, 380.0],
    ]
    assert added["conf"].tolist() == [0.7, 0.7]
    assert set(added["clip_id"]) == {"SNGS-001"} and set(added["split"]) == {"valid"}
    assert out["frame_idx"].dtype == np.int64 and out["track_id"].dtype == np.int64


def test_an_added_box_keeps_its_id_over_neighbouring_frames() -> None:
    detector = ScriptedDetector(
        {
            1: [(100.0, 100.0, 140.0, 200.0, PLAYER)],
            2: [(104.0, 100.0, 144.0, 200.0, PLAYER), (400.0, 100.0, 440.0, 200.0, PLAYER)],
            3: [(402.0, 100.0, 442.0, 200.0, PLAYER)],
            5: [(402.0, 100.0, 442.0, 200.0, PLAYER)],
        }
    )
    ball = dict.fromkeys(range(1, 6), (1000.0, 500.0))
    out = add_tile_boxes(CLIP, _tracked([]), range(1, 6), ball, lambda f: IMAGE, detector, CFG)
    ids = {f: rows["track_id"].tolist() for f, rows in out.groupby("frame_idx")}
    # Frame 4 has no added box, so the box of frame 5 has no previous frame to link to.
    assert ids == {1: [100000], 2: [100000, 100001], 3: [100001], 5: [100002]}


def test_two_boxes_cannot_take_the_same_previous_id() -> None:
    prev = np.array([[0.0, 0.0, 40.0, 100.0]])
    now = np.array([[10.0, 0.0, 50.0, 100.0], [2.0, 0.0, 42.0, 100.0], [500.0, 0.0, 540.0, 100.0]])
    ids, next_id = link_ids(prev, np.array([100004]), now, 0.3, 100005)
    assert ids.tolist() == [100005, 100004, 100006] and next_id == 100007
    ids, next_id = link_ids(np.zeros((0, 4)), np.zeros(0, dtype=np.int64), now[:1], 0.3, 7)
    assert ids.tolist() == [7] and next_id == 8


def test_a_frame_without_a_ball_or_an_image_gets_no_tile() -> None:
    tracked = _tracked([(1, 7, 700.0, 200.0, 740.0, 300.0), (2, 7, 700.0, 200.0, 740.0, 300.0)])
    detector = ScriptedDetector(dict.fromkeys((1, 2, 3), [(300.0, 100.0, 340.0, 200.0, PLAYER)]))
    ball = {2: (1000.0, 500.0), 3: (1000.0, 500.0)}
    out = add_tile_boxes(
        CLIP, tracked, [1, 2, 3], ball, lambda f: None if f == 3 else IMAGE, detector, CFG
    )
    assert detector.frames == [2]
    assert out[["frame_idx", "track_id"]].values.tolist() == [[1, 7], [2, 7], [2, 100000]]


def test_the_added_ids_must_lie_above_the_trackers() -> None:
    tracked = _tracked([(1, 100000, 700.0, 200.0, 740.0, 300.0)])
    with pytest.raises(ValueError, match="first_id"):
        add_tile_boxes(CLIP, tracked, [1], {}, lambda f: IMAGE, ScriptedDetector({}), CFG)


@pytest.mark.parametrize("ball", ["gt", "track"])
def test_the_config_takes_the_detector_and_the_boxes_of_touch_soccana_player_boxes(
    ball: str,
) -> None:
    raw = yaml.safe_load(
        (REPO_ROOT / "configs" / f"touch_soccana_tile_boxes_{ball}ball.yaml").read_text()
    )
    base = yaml.safe_load((REPO_ROOT / "configs" / "touch_soccana_player_boxes.yaml").read_text())
    for key in ("seed", "device", "weights", "cohort", "touch_labels", "score"):
        assert raw[key] == base[key], key
    tracker = dict(base["player_tracker"])
    del tracker["tracker"]
    assert raw["detector"] == tracker  # conf 0.25, both classes, image size 1280
    cfg = TileBoxesRunConfig.from_dict(f"touch_soccana_tile_boxes_{ball}ball", raw)
    assert cfg.pad_frames == base["player_boxes"]["pad_frames"]
    assert cfg.tracked == Path(base["outputs"]["player_boxes"])
    assert cfg.tile == CFG
    for path in (cfg.parts_dir, cfg.output, cfg.pairs):
        assert path.parts[:2] == ("outputs", f"touch_soccana_tile_boxes_{ball}ball")
    if ball == "gt":
        assert cfg.ball_track is None and cfg.ball_max_bridge is None
    else:
        pose = yaml.safe_load(
            (REPO_ROOT / "configs" / "touch_soccana_pose_trackball.yaml").read_text()
        )
        assert cfg.ball_track == Path(pose["paths"]["ball_track"])
        assert cfg.ball_max_bridge == pose["pose"]["ball_max_bridge"]


def _labelled_clip(tmp_path: Path) -> ClipInfo:
    """A clip with a ground-truth ball on frames 3 and 4, a window 3 to 5 and a tracker
    table with one box per frame 2 to 6."""
    clip, _ = _make_clip(tmp_path / "gsr", 8, 1)
    path = clip.clip_path / "Labels-GameState.json"
    labels = json.loads(path.read_text())
    image_of = {int(i["file_name"][:6]): i["image_id"] for i in labels["images"]}
    labels["annotations"] = [
        {
            "image_id": image_of[f],
            "category_id": 4,
            "track_id": 30,
            "attributes": {"role": "ball"},
            "bbox_image": {"x": 95.0, "y": 45.0, "w": 10.0, "h": 10.0},
        }
        for f in (3, 4)
    ]
    path.write_text(json.dumps(labels))
    (tmp_path / "labels").mkdir()
    pd.DataFrame(
        [("valid", clip.clip_id, 3, 5)], columns=["split", "clip_id", "start_frame", "end_frame"]
    ).to_csv(tmp_path / "labels" / "windows.csv", index=False)
    pd.DataFrame(
        columns=["split", "clip_id", "frame_idx", "track_id", "x_px", "y_px", "body_part"]
    ).to_csv(tmp_path / "labels" / "touches.csv", index=False)
    tracked = _tracked([(f, 7, 0.0, 0.0, 10.0, 30.0) for f in range(2, 7)])
    tracked = tracked.assign(clip_id=clip.clip_id)
    (tmp_path / "outputs").mkdir()
    tracked.to_parquet(tmp_path / "outputs" / "tracked.parquet", index=False)
    return clip


def _run_config(ball: str) -> dict:
    raw = yaml.safe_load(
        (REPO_ROOT / "configs" / f"touch_soccana_tile_boxes_{ball}ball.yaml").read_text()
    )
    raw["touch_labels"] = {"touches": "labels/touches.csv", "windows": "labels/windows.csv"}
    raw["cohort"] = {"splits": ["valid"], "actions": ["Corner"]}
    raw["paths"]["player_boxes"] = "outputs/tracked.parquet"
    raw["tile_boxes"]["pad_frames"] = 1
    return raw


def test_run_adds_the_tile_boxes_on_the_ground_truth_ball_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip = _labelled_clip(tmp_path)
    raw = _run_config("gt")
    cfg = TileBoxesRunConfig.from_dict("tile", raw)
    detector = ScriptedDetector(dict.fromkeys(range(1, 9), [(50.0, 20.0, 70.0, 60.0, PLAYER)]))
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env=None: tmp_path / "gsr")
    monkeypatch.setattr(cli, "resolve_weights", lambda weights: Path("weights.pt"))
    monkeypatch.setattr(cli.UltralyticsDetector, "from_weights", lambda path, config: detector)

    assert cli._run_tile_boxes(cfg) == 0
    assert detector.frames == [3, 4]  # the frames with a ground-truth ball
    table = pd.read_parquet(tmp_path / cfg.output)
    assert list(table.columns) == PLAYER_BOX_COLUMNS
    assert table[["frame_idx", "track_id"]].values.tolist() == [
        [2, 7],
        [3, 7],
        [3, 100000],
        [4, 7],
        [4, 100000],
        [5, 7],
        [6, 7],
    ]
    assert set(table["clip_id"]) == {clip.clip_id}
    assert "2 added boxes" in capsys.readouterr().out
    assert cli._run_tile_boxes(cfg) == 0  # the part is read, nothing is detected again
    assert detector.frames == [3, 4]
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / cfg.output), table)

    raw["outputs"]["player_boxes"] = "data/player_boxes.parquet"
    assert cli._run_tile_boxes(TileBoxesRunConfig.from_dict("tile", raw)) == 1
    assert "nothing under data/" in capsys.readouterr().err


def test_run_follows_the_pipeline_ball_with_its_bridged_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip = _labelled_clip(tmp_path)
    raw = _run_config("track")
    raw["paths"]["ball_track"] = "outputs/ball_track.parquet"
    raw["tile_boxes"]["ball_max_bridge"] = 1
    cfg = TileBoxesRunConfig.from_dict("tile", raw)
    # The track has the ball on frames 2 and 4 and has lost it on 3, 5 and 6: frame 3 is
    # bridged, 5 and 6 are at the end of the track and stay without a position.
    nan = float("nan")
    pd.DataFrame(
        {
            "clip_id": clip.clip_id,
            "frame_idx": [2, 3, 4, 5, 6],
            "x_px": [100.0, nan, 104.0, nan, nan],
            "y_px": [50.0, nan, 50.0, nan, nan],
            "diameter_px": [10.0, nan, 10.0, nan, nan],
            "observed": [True, False, True, False, False],
        }
    ).to_parquet(tmp_path / "outputs" / "ball_track.parquet", index=False)
    detector = ScriptedDetector({})
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env=None: tmp_path / "gsr")
    monkeypatch.setattr(cli, "resolve_weights", lambda weights: Path("weights.pt"))
    monkeypatch.setattr(cli.UltralyticsDetector, "from_weights", lambda path, config: detector)

    assert cli._run_tile_boxes(cfg) == 0
    assert detector.frames == [2, 3, 4]

    (tmp_path / cfg.parts_dir / f"{clip.clip_id}.parquet").unlink()
    (tmp_path / "outputs" / "ball_track.parquet").unlink()
    assert cli._run_tile_boxes(cfg) == 1
    assert "no ball track" in capsys.readouterr().err
