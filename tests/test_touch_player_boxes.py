"""NB: pipeline player boxes over the label windows and their scoring against the labels."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from test_pipeline import _make_clip

from bfcv import research_cli as cli
from bfcv.eval.results import Revision
from bfcv.interfaces import Detections, Image, Tracks
from bfcv.io import ClipInfo
from bfcv.touch.config import ClassifierRunConfig, PlayerBoxesRunConfig
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.labels import TouchLabel
from bfcv.touch.player_boxes import (
    NO_PIPELINE_BOX,
    PLAYER_BOX_COLUMNS,
    boxes_by_frame,
    bridge_labels,
    identity,
    iou_matrix,
    pair_clip,
    pair_frame,
    paired_track,
    touches_covered,
    track_clip,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLIP = ClipInfo("valid", "SNGS-001", Path("."), "Corner", 375)
PLAYER, REFEREE = 0, 2


class ScriptedTracker:
    """Per frame: a player with track 7, an untracked player and a referee."""

    def __init__(self) -> None:
        self.frames: list[int] = []
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def update(self, image: Image, frame_idx: int) -> Tracks:
        self.frames.append(frame_idx)
        boxes = np.array([[10, 20, 30, 80], [100, 20, 120, 80], [200, 20, 220, 80]], dtype=float)
        det = Detections(
            frame_idx=np.full(3, frame_idx, dtype=np.int64),
            bbox_xyxy_px=boxes,
            score=np.array([0.9, 0.6, 0.8]),
            class_id=np.array([PLAYER, PLAYER, REFEREE], dtype=np.int64),
        )
        return Tracks(det, np.array([7, -1, 3], dtype=np.int64))


def _box(track_id: int, x1: float, y1: float = 0.0, w: float = 10.0, h: float = 20.0) -> GtBox:
    return GtBox(track_id, "player", x1, y1, x1 + w, y1 + h)


def test_track_clip_keeps_the_player_class_and_skips_missing_frames() -> None:
    tracker = ScriptedTracker()
    image = np.zeros((100, 300, 3), dtype=np.uint8)
    rows = track_clip(CLIP, [4, 5, 6], lambda f: None if f == 5 else image, tracker, PLAYER)
    assert list(rows.columns) == PLAYER_BOX_COLUMNS
    assert (tracker.resets, tracker.frames) == (1, [4, 6])
    assert rows[["frame_idx", "track_id"]].values.tolist() == [[4, 7], [4, -1], [6, 7], [6, -1]]
    assert rows[["x1_px", "y1_px", "x2_px", "y2_px"]].iloc[0].tolist() == [10, 20, 30, 80]
    assert set(rows["clip_id"]) == {"SNGS-001"} and rows["conf"].iloc[0] == 0.9
    empty = track_clip(CLIP, [5], lambda f: None, ScriptedTracker(), PLAYER)
    assert empty.empty and list(empty.columns) == PLAYER_BOX_COLUMNS


def test_boxes_by_frame_has_the_shape_of_the_label_boxes() -> None:
    image = np.zeros((100, 300, 3), dtype=np.uint8)
    rows = track_clip(CLIP, [6, 4], lambda f: image, ScriptedTracker(), PLAYER)
    boxes = boxes_by_frame(rows)
    assert list(boxes) == [4, 6]  # sorted, and the untracked box is left out
    assert boxes[4] == [GtBox(7, "player", 10.0, 20.0, 30.0, 80.0)]
    assert boxes[4][0].team is None


def test_iou_and_pairs() -> None:
    a = [_box(1, 0), _box(2, 100)]
    b = [_box(8, 105), _box(9, 0), _box(10, 500)]
    iou = iou_matrix(a, b)
    assert iou.shape == (2, 3)
    assert iou[0, 1] == pytest.approx(1.0) and iou[1, 0] == pytest.approx(5 / 15)
    assert iou[0, 2] == 0.0 and iou_matrix(a, []).shape == (2, 0)
    assert pair_frame(a, b, 0.5) == [(0, 1, pytest.approx(1.0))]
    assert [(i, j) for i, j, _ in pair_frame(a, b, 0.3)] == [(0, 1), (1, 0)]
    assert pair_frame([], b, 0.5) == []


def test_two_pipeline_boxes_cannot_take_the_same_ground_truth_box() -> None:
    pairs = pair_frame([_box(1, 0), _box(2, 2)], [_box(9, 1)], 0.5)
    assert len(pairs) == 1


def _pairs() -> pd.DataFrame:
    """Player 9 is on track 1 for frames 1 and 2 and on track 2 for frame 3; track 1
    then follows player 8 on frame 4."""
    pipeline = {1: [_box(1, 0)], 2: [_box(1, 0)], 3: [_box(2, 0)], 4: [_box(1, 200)], 5: []}
    gt = {1: [_box(9, 0)], 2: [_box(9, 1)], 3: [_box(9, 0)], 4: [_box(8, 200)], 6: [_box(9, 0)]}
    return pair_clip("SNGS-001", pipeline, gt, [1, 2, 3, 4, 5, 6], 0.5)


def test_pair_clip_and_the_labelled_player() -> None:
    pairs = _pairs()
    assert pairs[["frame_idx", "track_id", "gt_track_id"]].values.tolist() == [
        [1, 1, 9],
        [2, 1, 9],
        [3, 2, 9],
        [4, 1, 8],
    ]
    assert paired_track(pairs, 3, 9) == 2 and paired_track(pairs, 4, 9) is None
    touches = [
        TouchLabel("valid", "SNGS-001", 2, 9, 0.0, 0.0, "foot"),
        TouchLabel("valid", "SNGS-001", 4, 9, 0.0, 0.0, "foot"),  # player 9 has no box there
        TouchLabel("valid", "SNGS-001", 4, None, 0.0, 0.0, "foot"),  # no player id
    ]
    assert touches_covered(touches, pairs) == (2, 1)


def test_identity_counts_both_ways() -> None:
    players, tracks = identity(_pairs())
    nine = players.set_index("gt_track_id").loc[9]
    assert (nine["n"], nine["n_tracks"]) == (3, 2) and nine["share"] == pytest.approx(2 / 3)
    one = tracks.set_index("track_id").loc[1]
    assert one["n"] == 3 and one["share"] == pytest.approx(2 / 3)
    assert tracks.set_index("track_id").loc[2, "share"] == 1.0


def test_the_config_takes_the_player_tracker_of_the_pipeline() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "touch_soccana_player_boxes.yaml").read_text())
    base = yaml.safe_load((REPO_ROOT / "configs" / "pipeline_attack_fallback.yaml").read_text())
    for key in ("seed", "device", "weights", "player_class", "player_tracker", "cohort"):
        assert raw[key] == base[key], key
    cfg = PlayerBoxesRunConfig.from_dict("touch_soccana_player_boxes", raw)
    assert (cfg.min_iou, cfg.loose_iou, cfg.pad_frames) == (0.5, 0.3, 5)
    for path in (cfg.parts_dir, cfg.output, cfg.pairs):
        assert path.parts[:2] == ("outputs", "touch_soccana_player_boxes")


def test_run_resumes_and_eval_scores_the_boxes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "gsr"
    clip, _ = _make_clip(root, 12, 1)
    path = clip.clip_path / "Labels-GameState.json"
    labels = json.loads(path.read_text())
    image_of = {int(i["file_name"][:6]): i["image_id"] for i in labels["images"]}
    labels["annotations"] = [
        {
            "image_id": image_of[f],
            "category_id": 1,
            "track_id": 4,
            "attributes": {"role": "player", "team": "left"},
            "bbox_image": {"x": 10.0, "y": 20.0, "w": 20.0, "h": 60.0},
        }
        for f in (3, 4, 6)
    ]
    path.write_text(json.dumps(labels))
    (tmp_path / "labels").mkdir()
    pd.DataFrame(
        [("valid", clip.clip_id, 3, 6)], columns=["split", "clip_id", "start_frame", "end_frame"]
    ).to_csv(tmp_path / "labels" / "windows.csv", index=False)
    pd.DataFrame(
        [
            ("valid", clip.clip_id, 4, 4, 1.0, 1.0, "foot"),
            ("valid", clip.clip_id, 5, 4, 1.0, 1.0, "foot"),
        ],
        columns=["split", "clip_id", "frame_idx", "track_id", "x_px", "y_px", "body_part"],
    ).to_csv(tmp_path / "labels" / "touches.csv", index=False)

    raw = yaml.safe_load((REPO_ROOT / "configs" / "touch_soccana_player_boxes.yaml").read_text())
    raw["touch_labels"] = {"touches": "labels/touches.csv", "windows": "labels/windows.csv"}
    raw["cohort"] = {"splits": ["valid"], "actions": ["Corner"]}
    raw["player_boxes"]["pad_frames"] = 1
    cfg = PlayerBoxesRunConfig.from_dict("nb", raw)
    tracker = ScriptedTracker()
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env=None: root)
    monkeypatch.setattr(cli, "resolve_weights", lambda weights: Path("weights.pt"))
    monkeypatch.setattr(cli.UltralyticsTracker, "from_weights", lambda path, config: tracker)
    monkeypatch.setattr(cli, "git_revision", lambda repo: Revision("c" * 40, False))

    assert cli._run_player_boxes(cfg) == 0
    # Frames 2 to 7, the window padded by one; frame 7 has no JPEG.
    assert tracker.frames == [2, 3, 4, 5, 6]
    table = pd.read_parquet(tmp_path / cfg.output)
    assert len(table) == 10 and set(table["frame_idx"]) == {2, 3, 4, 5, 6}
    assert cli._run_player_boxes(cfg) == 0  # the part is read, nothing is tracked again
    assert len(tracker.frames) == 5
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / cfg.output), table)

    assert cli._eval_player_boxes(cfg) == 0
    results = pd.read_parquet(tmp_path / "outputs" / "eval" / f"nb__{'c' * 12}.parquet")
    value = results[results["variant"] == "All"].set_index("metric")["value"]
    # Labelled frames 3, 4 and 6 of the window; the touch on frame 5 has no label box.
    assert (value["n_frames"], value["n_gt_boxes"], value["n_pipeline_boxes"]) == (3, 3, 3)
    assert value["n_untracked"] == 3 and value["gt_found"] == 1.0 and value["pipeline_right"] == 1.0
    assert (value["n_touches"], value["touches_covered"]) == (2, 0.5)
    assert value["player_share_median"] == 1.0 and value["player_tracks_median"] == 1.0
    assert len(pd.read_parquet(tmp_path / cfg.pairs)) == 3
    assert "gt_found" in capsys.readouterr().out

    raw["outputs"]["player_boxes"] = "data/player_boxes.parquet"
    assert cli._run_player_boxes(PlayerBoxesRunConfig.from_dict("nb", raw)) == 1
    assert "nothing under data/" in capsys.readouterr().err


def test_bridge_labels_names_the_player_by_its_pipeline_track() -> None:
    pipeline = {2: [_box(1, 0), _box(5, 100)], 4: [_box(1, 200)]}
    gt = {2: [_box(8, 101), _box(9, 1)], 4: [_box(9, 0)]}
    touches = [
        TouchLabel("valid", "SNGS-001", 2, 9, 3.0, 4.0, "foot"),
        TouchLabel("valid", "SNGS-001", 4, 9, 0.0, 0.0, "head"),  # the box there is elsewhere
        TouchLabel("valid", "SNGS-001", 2, None, 0.0, 0.0, "foot"),
        TouchLabel("valid", "SNGS-001", 7, 9, 0.0, 0.0, "foot"),  # a frame without boxes
    ]
    bridged = bridge_labels(touches, pipeline, gt, 0.5)
    assert [t.track_id for t in bridged] == [1, NO_PIPELINE_BOX, None, NO_PIPELINE_BOX]
    assert bridged[0] == TouchLabel("valid", "SNGS-001", 2, 1, 3.0, 4.0, "foot")


def test_a_touch_config_takes_boxes_and_label_players_from_the_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip, _ = _make_clip(tmp_path / "gsr", 6, 1)
    path = clip.clip_path / "Labels-GameState.json"
    labels = json.loads(path.read_text())
    image_of = {int(i["file_name"][:6]): i["image_id"] for i in labels["images"]}
    labels["annotations"] = [
        {
            "image_id": image_of[f],
            "category_id": 1,
            "track_id": 4,
            "attributes": {"role": "player", "team": "left"},
            "bbox_image": {"x": 10.0, "y": 20.0, "w": 20.0, "h": 60.0},
        }
        for f in (2, 3)
    ]
    path.write_text(json.dumps(labels))
    image = np.zeros((100, 300, 3), dtype=np.uint8)
    rows = track_clip(clip, [2], lambda f: image, ScriptedTracker(), PLAYER)
    (tmp_path / "outputs").mkdir()
    rows.to_parquet(tmp_path / "outputs" / "boxes.parquet", index=False)
    pd.DataFrame(
        [("valid", clip.clip_id, f, 4, 1.0, 1.0, "foot") for f in (2, 3)],
        columns=["split", "clip_id", "frame_idx", "track_id", "x_px", "y_px", "body_part"],
    ).to_csv(tmp_path / "touches.csv", index=False)

    raw = yaml.safe_load(
        (REPO_ROOT / "configs" / "touch_soccana_classifier_gtball.yaml").read_text()
    )
    raw["touch_labels"]["touches"] = "touches.csv"
    raw["pipeline_boxes"]["table"] = "outputs/boxes.parquet"
    on_pipeline = ClassifierRunConfig.from_dict("nb", raw)
    del raw["pipeline_boxes"]
    on_labels = ClassifierRunConfig.from_dict("gt", raw)
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    cli._box_table.cache_clear()

    loaded = json.loads(path.read_text())
    assert [b.track_id for b in cli._player_boxes(on_labels, clip, loaded)[2]] == [4]
    assert list(cli._player_boxes(on_labels, clip, loaded)) == [2, 3]
    assert cli._player_boxes(on_pipeline, clip, loaded) == boxes_by_frame(rows)
    other = ClipInfo("valid", "SNGS-999", clip.clip_path, "Corner", 375)
    assert cli._player_boxes(on_pipeline, other, loaded) == {}

    assert [t.track_id for t in cli._touch_labels(on_labels, [clip])[clip.clip_id]] == [4, 4]
    assert capsys.readouterr().out == ""
    bridged = cli._touch_labels(on_pipeline, [clip])[clip.clip_id]
    assert [t.track_id for t in bridged] == [7, NO_PIPELINE_BOX]  # no pipeline box on frame 3
    assert "1 of 2 labelled players have a pipeline box" in capsys.readouterr().out
    cli._box_table.cache_clear()
