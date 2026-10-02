import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from thesis_ref import pipeline_core as thesis

from bfcv.io import (
    CLICK_COLUMNS,
    BallClick,
    ClipFrames,
    discover_setpiece_clips,
    frame_image_ids,
    gsr_root,
    load_ball_clicks,
    load_frame,
    save_ball_click,
)

SPLITS = ["train", "valid", "test", "challenge"]
ACTIONS = ["Corner", "Direct free-kick"]


def _clip(root: Path, split: str, clip_id: str, info: dict | None) -> Path:
    clip = root / split / clip_id
    clip.mkdir(parents=True)
    if info is not None:
        (clip / "Labels-GameState.json").write_text(json.dumps({"info": info, "images": []}))
    return clip


def test_discovery_matches_thesis(tmp_path: Path) -> None:
    _clip(tmp_path, "valid", "SNGS-010", {"action_class": "Corner", "action_position": 100})
    _clip(tmp_path, "train", "SNGS-002", {"action_class": "Direct free-kick"})
    _clip(tmp_path, "train", "SNGS-001", {"action_class": "Corner"})
    _clip(tmp_path, "train", "SNGS-003", {"action_class": "Throw-in"})
    _clip(tmp_path, "test", "SNGS-004", None)
    broken = _clip(tmp_path, "test", "SNGS-005", None)
    (broken / "Labels-GameState.json").write_text("{not json")
    _clip(tmp_path, "other", "SNGS-006", {"action_class": "Corner"})

    expected = thesis.discover_setpiece_clips(tmp_path)
    clips = discover_setpiece_clips(tmp_path, SPLITS, ACTIONS)
    assert (
        [c.clip_id for c in clips]
        == expected["clip_id"].tolist()
        == [
            "SNGS-001",
            "SNGS-002",
            "SNGS-010",
        ]
    )
    assert [c.split for c in clips] == expected["split"].tolist()
    assert [str(c.clip_path) for c in clips] == expected["clip_path"].tolist()
    assert [c.action_class for c in clips] == expected["action_class"].tolist()
    assert [c.action_position for c in clips] == expected["action_position"].tolist()


def test_frame_image_ids_parse_file_names() -> None:
    labels = {
        "images": [
            {"file_name": "000001.jpg", "image_id": "a"},
            {"file_name": "000120.jpg", "image_id": "b"},
            {"file_name": "000000.jpg", "image_id": "c"},
            {"file_name": "000003.jpg"},
            {"file_name": "notes.txt", "image_id": "d"},
        ]
    }
    assert frame_image_ids(labels) == {1: "a", 120: "b", 0: "c", 3: None}


def test_frames_load_lazily_and_match_thesis(tmp_path: Path) -> None:
    (tmp_path / "img1").mkdir()
    rng = np.random.default_rng(10)
    for frame in (1, 2, 5):
        image = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
        cv2.imwrite(str(tmp_path / "img1" / f"{frame:06d}.jpg"), image)

    frames = ClipFrames(tmp_path)
    assert list(frames) == [1, 2, 5]
    assert len(frames) == 3
    np.testing.assert_array_equal(frames[2], thesis.load_frame(tmp_path, 2))
    np.testing.assert_array_equal(load_frame(tmp_path, 5), thesis.load_frame(tmp_path, 5))
    assert load_frame(tmp_path, 3) is None
    with pytest.raises(KeyError):
        frames[3]


def test_gsr_root_needs_the_env_var(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / "empty.env"
    env_file.write_text("")
    monkeypatch.delenv("SOCCERNET_LOCAL_DIR", raising=False)
    with pytest.raises(RuntimeError, match="not set"):
        gsr_root(env_file)

    monkeypatch.setenv("SOCCERNET_LOCAL_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="not found"):
        gsr_root(env_file)

    (tmp_path / "gamestate-2024").mkdir()
    assert gsr_root(env_file) == tmp_path / "gamestate-2024"


def test_ball_clicks_round_trip_and_replace(tmp_path: Path) -> None:
    path = tmp_path / "clicks" / "ball_clicks.csv"
    assert load_ball_clicks(path) == {}  # no file yet: no clicks

    first = BallClick("valid", "SNGS-050", 3, 1801.5, 99.25)
    other = BallClick("test", "SNGS-193", 1, 960.0, 540.0)
    save_ball_click(path, first)
    save_ball_click(path, other)
    assert load_ball_clicks(path) == {"SNGS-050": first, "SNGS-193": other}

    again = BallClick("valid", "SNGS-050", 7, 1700.0, 120.0)
    save_ball_click(path, again)
    assert load_ball_clicks(path) == {"SNGS-050": again, "SNGS-193": other}
    assert list(pd.read_csv(path).columns) == CLICK_COLUMNS
    assert len(pd.read_csv(path)) == 2
