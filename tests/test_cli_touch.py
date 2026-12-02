"""``bfcv annotate``: touch labels of one clip, with the window faked."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.io import ClipInfo
from bfcv.research_cli import main
from bfcv.touch.annotate import TouchSession
from bfcv.touch.labels import TouchLabel, TouchWindow, load_touches, load_windows

REPO_ROOT = Path(__file__).resolve().parents[1]
Result = tuple[TouchWindow, list[TouchLabel]] | None


@pytest.fixture
def touch_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root with the touch label config and two labelled-box clips, faked."""
    with open(REPO_ROOT / "configs" / "b1_touch_labels.yaml") as f:
        config = yaml.safe_load(f)
    config["touch_labels"]["touches"] = "labels/touches.csv"
    config["touch_labels"]["windows"] = "labels/touch_windows.csv"
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "tl.yaml").write_text(yaml.safe_dump(config))

    labels = {
        "images": [{"file_name": f"{f:06d}.jpg", "image_id": f"img{f}"} for f in range(1, 7)],
        "annotations": [
            {
                "image_id": "img4",
                "category_id": 1,
                "track_id": 7,
                "attributes": {"role": "player"},
                "bbox_image": {"x": 100, "y": 100, "w": 40, "h": 100},
            }
        ],
    }
    clips = []
    for clip_id in ("SNGS-1", "SNGS-2"):
        (tmp_path / clip_id).mkdir()
        (tmp_path / clip_id / "Labels-GameState.json").write_text(json.dumps(labels))
        clips.append(ClipInfo("train", clip_id, tmp_path / clip_id, "Corner", 375))
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env_file: tmp_path)
    monkeypatch.setattr(cli, "discover_setpiece_clips", lambda root, splits, actions: clips)
    return tmp_path


def _label_one_touch(session: TouchSession, load: object, cfg: object) -> Result:
    session.seek(2)
    session.set_start()
    session.seek(4)
    session.click(60.0, 75.0, scale=0.5)
    session.commit("head")
    session.seek(6)
    session.set_end()
    return session.result(("foot", "head", "other"))


def test_annotate_saves_window_and_touches(
    touch_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "run_annotate_window", _label_one_touch)
    assert main(["annotate", "tl", "SNGS-1"]) == 0

    windows = load_windows(touch_repo / "labels" / "touch_windows.csv")
    touches = load_touches(touch_repo / "labels" / "touches.csv")
    assert windows == {"SNGS-1": TouchWindow("train", "SNGS-1", 2, 6)}
    assert touches == {"SNGS-1": [TouchLabel("train", "SNGS-1", 4, 7, 120.0, 150.0, "head")]}
    out = capsys.readouterr().out
    assert "SNGS-1: saved 1 touches in frames 2 to 6" in out
    assert "labelled 1 of 2 clips" in out


def test_annotate_reopens_saved_labels_at_the_window_start(
    touch_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "run_annotate_window", _label_one_touch)
    main(["annotate", "tl", "SNGS-1"])
    seen = {}

    def reopen(session: TouchSession, load: object, cfg: object) -> Result:
        seen["frame"] = session.frame_idx
        seen["window"] = session.window()
        seen["touches"] = list(session.touches)
        return None

    monkeypatch.setattr(cli, "run_annotate_window", reopen)
    assert main(["annotate", "tl", "SNGS-1"]) == 0
    assert seen["frame"] == 2
    assert seen["window"] == TouchWindow("train", "SNGS-1", 2, 6)
    assert [t.frame_idx for t in seen["touches"]] == [4]

    assert main(["annotate", "tl", "SNGS-1", "--frame", "5"]) == 0
    assert seen["frame"] == 5


def test_annotate_quit_saves_nothing(
    touch_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "run_annotate_window", lambda session, load, cfg: None)
    assert main(["annotate", "tl", "SNGS-1"]) == 0
    assert not (touch_repo / "labels").exists()
    assert "SNGS-1: not saved" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["annotate", "nope", "SNGS-1"], "config not found"),
        (["annotate", "tl", "SNGS-9"], "not a clip of the tl cohort"),
    ],
)
def test_annotate_errors(
    touch_repo: Path, capsys: pytest.CaptureFixture[str], args: list[str], message: str
) -> None:
    assert main(args) == 1
    assert message in capsys.readouterr().err


def test_annotate_does_not_touch_the_click_file(
    touch_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "run_annotate_window", _label_one_touch)
    main(["annotate", "tl", "SNGS-2"])
    assert sorted(p.name for p in (touch_repo / "labels").iterdir()) == [
        "touch_windows.csv",
        "touches.csv",
    ]
    assert list(pd.read_csv(touch_repo / "labels" / "touches.csv")["clip_id"]) == ["SNGS-2"]
