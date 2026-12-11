"""E1 task 4: the detection pass, the player boxes and the ball box pass over the windows
of clips cut from a match file, which have no label file and are not in the cohort."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from fake_rfdetr import PERSON, FakeRfDetr
from test_ball_box_cache import _Fake
from test_tracking_bytetrack import CONFIG as BYTETRACK
from test_tracking_bytetrack import _Boxes, _InnerStub

from bfcv import research_cli as cli
from bfcv.detection_cache import CachedDetector, load_cache
from bfcv.eval.results import Revision
from bfcv.match import (
    CLIP_COLUMNS,
    SetPiece,
    load_clip_table,
    setpiece_clips,
    setpiece_window,
    write_clip_table,
    write_windows,
)
from bfcv.research_cli import main
from bfcv.touch.ball_boxes import load_ball_boxes
from bfcv.touch.config import (
    BallBoxCacheRunConfig,
    ClipTable,
    DetectionCacheRunConfig,
    PlayerBoxesRunConfig,
)
from bfcv.tracking import ByteTrackTracker
from bfcv.video import VIDEO_SPLIT

REPO_ROOT = Path(__file__).resolve().parents[1]
PIECES = [SetPiece("m1-sp01", 4.0, "Corner"), SetPiece("m1-sp02", 9.0, "Direct free-kick")]
N_FRAMES = {"m1-sp01": 12, "m1-sp02": 6}  # frames written per clip


def _yaml(name: str) -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())


def _match(tmp_path: Path) -> dict[str, Any]:
    """Two set piece clips of a match under out/e1/frames, a clip table and windows of 8
    frames; no label file anywhere, and no SoccerNet."""
    clips = setpiece_clips(PIECES, Path("matches/m1/match.mp4"), 25.0)
    for clip in clips:
        frames = tmp_path / "out" / "e1" / "frames" / clip.clip_id / "img1"
        frames.mkdir(parents=True)
        for f in range(1, N_FRAMES[clip.clip_id] + 1):
            cv2.imwrite(str(frames / f"{f:06d}.jpg"), np.zeros((240, 320, 3), np.uint8))
    write_clip_table(tmp_path / "out" / "e1" / "clips.csv", clips)
    write_windows(
        tmp_path / "out" / "e1" / "windows.csv",
        [setpiece_window(c.clip_id, N_FRAMES[c.clip_id], 8) for c in clips],
    )
    return {
        "splits": [VIDEO_SPLIT],
        "actions": ["Corner", "Direct free-kick"],
        "clips": "out/e1/clips.csv",
        "frames_dir": "out/e1/frames",
    }


@pytest.fixture
def no_soccernet(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    def refuse(*args: Any) -> Any:
        raise AssertionError("an E1 run must not look for the SoccerNet cohort")

    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", refuse)
    monkeypatch.setattr(cli, "discover_setpiece_clips", refuse)
    monkeypatch.setattr(cli, "load_labels", refuse)
    return tmp_path


def test_the_clip_table_round_trips_into_clip_infos(tmp_path: Path) -> None:
    _match(tmp_path)
    table = tmp_path / "out" / "e1" / "clips.csv"
    assert pd.read_csv(table).columns.tolist() == CLIP_COLUMNS
    clips = load_clip_table(table, tmp_path / "f")
    assert [(c.split, c.clip_id, c.action_class, c.clip_path) for c in clips] == [
        (VIDEO_SPLIT, "m1-sp01", "Corner", tmp_path / "f" / "m1-sp01"),
        (VIDEO_SPLIT, "m1-sp02", "Direct free-kick", tmp_path / "f" / "m1-sp02"),
    ]
    with pytest.raises(FileNotFoundError, match="no clip table"):
        load_clip_table(tmp_path / "missing.csv", tmp_path)
    pd.DataFrame({"clip_id": ["a"]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_clip_table(tmp_path / "bad.csv", tmp_path)
    with pytest.raises(ValueError, match="named twice"):
        write_clip_table(tmp_path / "twice.csv", setpiece_clips(PIECES[:1] * 2, Path("m"), 25.0))


def test_the_clip_table_comes_with_its_frames_or_not_at_all() -> None:
    assert ClipTable.from_cohort({"splits": ["train"]}) is None
    assert ClipTable.from_cohort({"clips": "c.csv", "frames_dir": "f"}) == ClipTable(
        Path("c.csv"), Path("f")
    )
    with pytest.raises(ValueError, match="go together"):
        ClipTable.from_cohort({"clips": "c.csv"})
    for name, kind in (
        ("touch_rfdetr_detections", DetectionCacheRunConfig),
        ("touch_rfdetr_player_boxes", PlayerBoxesRunConfig),
        ("touch_ball_box_cache", BallBoxCacheRunConfig),
    ):
        assert kind.from_dict("x", _yaml(name)).clip_table is None, name


def test_the_detection_pass_and_the_player_boxes_run_on_a_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_soccernet: Path
) -> None:
    cohort = _match(tmp_path)

    def fake_load(path: Path, device: str, resolution: int | None) -> FakeRfDetr:
        return FakeRfDetr(0, 320, 240, boxes=[(PERSON, 10, 20, 30, 80, 0.9)])

    monkeypatch.setattr(cli, "rfdetr_weights_root", lambda env=None: tmp_path)
    monkeypatch.setattr(cli, "resolve_rfdetr_weights", lambda w, r: tmp_path / w.file)
    monkeypatch.setattr(cli, "load_rfdetr", fake_load)
    monkeypatch.setattr(cli, "set_num_threads", lambda n: None)
    monkeypatch.setattr(cli, "git_revision", lambda repo: Revision("c" * 40, False))
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "pipeline_rfdetr_s2.yaml").write_text(
        (REPO_ROOT / "configs" / "pipeline_rfdetr_s2.yaml").read_text()
    )
    raw = _yaml("touch_rfdetr_detections")
    raw["touch_labels"] = {"windows": "out/e1/windows.csv"}
    raw["cohort"] = cohort
    raw["detection_cache"] |= {"out_dir": "out/e1/detections", "pad_frames": 2}
    raw["detection_cache"]["ball_boxes"]["dir"] = "out/e1/ball_boxes"
    cfg = DetectionCacheRunConfig.from_dict("e1_detections", raw)
    assert cli._run_detection_cache(cfg) == 0
    # Windows 1 to 8, padded by 2: frames 1 to 10 where they exist on disk.
    assert load_cache(tmp_path / cfg.parts_dir / "m1-sp01.npz")["run_frames"].tolist() == list(
        range(1, 11)
    )
    assert load_cache(tmp_path / cfg.parts_dir / "m1-sp02.npz")["run_frames"].tolist() == list(
        range(1, 7)
    )

    def stubbed(detector: CachedDetector, config: Any) -> ByteTrackTracker:
        return ByteTrackTracker(detector, BYTETRACK, new_tracker=_InnerStub, new_detections=_Boxes)

    monkeypatch.setattr(cli, "ByteTrackTracker", stubbed)
    raw = _yaml("touch_rfdetr_player_boxes")
    raw["touch_labels"] = {"touches": "out/e1/none.csv", "windows": "out/e1/windows.csv"}
    raw["cohort"] = cohort
    raw["player_boxes"] |= {"detections": "out/e1/detections/parts", "pad_frames": 2}
    raw["outputs"] |= {
        "parts_dir": "out/e1/player_boxes/parts",
        "player_boxes": "out/e1/player_boxes/player_boxes.parquet",
    }
    cfg = PlayerBoxesRunConfig.from_dict("e1_player_boxes", raw)
    assert cli._run_player_boxes(cfg) == 0
    table = pd.read_parquet(tmp_path / cfg.output)
    assert table.groupby("clip_id")["frame_idx"].apply(list).to_dict() == {
        "m1-sp01": list(range(1, 11)),
        "m1-sp02": list(range(1, 7)),
    }
    assert (table["split"] == VIDEO_SPLIT).all()
    assert table.drop_duplicates("clip_id")["action_class"].tolist() == [
        "Corner",
        "Direct free-kick",
    ]


def test_the_ball_box_pass_runs_on_the_frames_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_soccernet: Path
) -> None:
    cohort = _match(tmp_path)
    fakes = {"tiles2x": _Fake("tiles2x")}
    monkeypatch.setattr(cli, "load_config", lambda path: SimpleNamespace(seed=0))
    monkeypatch.setattr(cli, "_ball_cache_detectors", lambda cfg, pipeline: fakes)
    raw = _yaml("touch_ball_box_cache")
    raw["touch_labels"]["windows"] = "out/e1/windows.csv"
    raw["cohort"] = cohort | {"actions": ["Corner"]}  # the free kick is left out
    raw["ball_box_cache"] |= {"out_dir": "out/e1/ball", "pad_frames": 2}
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "e1_ball.yaml").write_text(yaml.safe_dump(raw))
    assert main(["run", "e1_ball"]) == 0
    assert sorted(p.name for p in (tmp_path / "out" / "e1" / "ball").iterdir()) == [
        "m1-sp01__tiles2x.npz"
    ]
    _, frames = load_ball_boxes(tmp_path / "out" / "e1" / "ball", "m1-sp01", "tiles2x", 1)
    assert frames.tolist() == list(range(1, 11))  # frames -1 and 0 do not exist
