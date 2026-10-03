"""Touch label files (B1): config, CSV round trip and validation."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from bfcv.touch.config import TouchLabelConfig, load_touch_label_config
from bfcv.touch.labels import (
    TOUCH_COLUMNS,
    WINDOW_COLUMNS,
    TouchLabel,
    TouchWindow,
    load_touches,
    load_windows,
    save_clip_labels,
    validate_clip_labels,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BODY_PARTS = ("foot", "head", "other")
WINDOW = TouchWindow("valid", "SNGS-050", 40, 200)


def _touch(frame: int, track_id: int | None = 7, part: str = "foot") -> TouchLabel:
    return TouchLabel("valid", "SNGS-050", frame, track_id, 960.5, 540.25, part)


def _raw_config() -> dict:
    with open(REPO_ROOT / "configs" / "b1_touch_labels.yaml") as f:
        return yaml.safe_load(f)


def test_repo_config_loads() -> None:
    cfg = load_touch_label_config(REPO_ROOT / "configs" / "b1_touch_labels.yaml")
    assert cfg.name == "b1_touch_labels"
    assert cfg.actions == ("Corner", "Direct free-kick")
    assert cfg.touches == Path("data/labels/touches.csv")
    assert cfg.windows == Path("data/labels/touch_windows.csv")
    assert cfg.body_part_keys == {"f": "foot", "h": "head", "o": "other"}
    assert cfg.body_parts == BODY_PARTS
    assert cfg.jump_frames > 1 and cfg.playback_fps > 0


@pytest.mark.parametrize(
    ("keys", "message"),
    [
        ({"ff": "foot"}, "one character"),
        ({"s": "foot"}, "reserved"),
        ({"f": "foot", "g": "foot"}, "twice"),
    ],
)
def test_config_rejects_bad_body_part_keys(keys: dict[str, str], message: str) -> None:
    raw = _raw_config()
    raw["touch_labels"]["body_part_keys"] = keys
    with pytest.raises(ValueError, match=message):
        TouchLabelConfig.from_dict("x", raw)


def test_missing_files_mean_no_labels(tmp_path: Path) -> None:
    assert load_windows(tmp_path / "w.csv") == {}
    assert load_touches(tmp_path / "t.csv") == {}


def test_labels_round_trip_with_and_without_track_id(tmp_path: Path) -> None:
    windows, touches = tmp_path / "labels" / "w.csv", tmp_path / "labels" / "t.csv"
    labels = [_touch(120, None, "head"), _touch(41)]
    save_clip_labels(windows, touches, WINDOW, labels, BODY_PARTS)

    assert load_windows(windows) == {"SNGS-050": WINDOW}
    assert load_touches(touches) == {"SNGS-050": [_touch(41), _touch(120, None, "head")]}
    assert list(pd.read_csv(windows).columns) == WINDOW_COLUMNS
    assert list(pd.read_csv(touches).columns) == TOUCH_COLUMNS


def test_saving_a_clip_replaces_only_that_clip(tmp_path: Path) -> None:
    windows, touches = tmp_path / "w.csv", tmp_path / "t.csv"
    other_window = TouchWindow("test", "SNGS-193", 1, 90)
    other = TouchLabel("test", "SNGS-193", 30, 3, 10.0, 20.0, "foot")
    save_clip_labels(windows, touches, WINDOW, [_touch(41), _touch(60)], BODY_PARTS)
    save_clip_labels(windows, touches, other_window, [other], BODY_PARTS)

    shorter = TouchWindow("valid", "SNGS-050", 40, 100)
    save_clip_labels(windows, touches, shorter, [_touch(55)], BODY_PARTS)

    assert load_windows(windows) == {"SNGS-050": shorter, "SNGS-193": other_window}
    assert load_touches(touches) == {"SNGS-050": [_touch(55)], "SNGS-193": [other]}
    # Sorted by split, then clip, then frame.
    assert list(pd.read_csv(touches)["clip_id"]) == ["SNGS-193", "SNGS-050"]


def test_a_window_without_touches_is_a_labelled_clip(tmp_path: Path) -> None:
    windows, touches = tmp_path / "w.csv", tmp_path / "t.csv"
    save_clip_labels(windows, touches, WINDOW, [_touch(41)], BODY_PARTS)
    save_clip_labels(windows, touches, WINDOW, [], BODY_PARTS)
    assert load_windows(windows) == {"SNGS-050": WINDOW}
    assert load_touches(touches) == {}
    assert list(pd.read_csv(touches).columns) == TOUCH_COLUMNS


@pytest.mark.parametrize(
    ("window", "labels", "message"),
    [
        (TouchWindow("valid", "SNGS-050", 200, 40), [], "start_frame"),
        (WINDOW, [_touch(39)], "outside the window"),
        (WINDOW, [_touch(201)], "outside the window"),
        (WINDOW, [_touch(41, part="knee")], "body part"),
        (WINDOW, [_touch(41), _touch(41, part="head")], "duplicate"),
        (WINDOW, [_touch(41, None), _touch(41, None)], "duplicate"),
        (WINDOW, [TouchLabel("valid", "SNGS-051", 41, 7, 1.0, 1.0, "foot")], "another clip"),
    ],
)
def test_validation_errors(window: TouchWindow, labels: list[TouchLabel], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_clip_labels(window, labels, BODY_PARTS)


def test_invalid_labels_are_not_written(tmp_path: Path) -> None:
    windows, touches = tmp_path / "w.csv", tmp_path / "t.csv"
    with pytest.raises(ValueError):
        save_clip_labels(windows, touches, WINDOW, [_touch(1)], BODY_PARTS)
    assert not windows.exists() and not touches.exists()


def test_two_players_may_touch_on_the_same_frame() -> None:
    validate_clip_labels(WINDOW, [_touch(41, 7), _touch(41, 9)], BODY_PARTS)
