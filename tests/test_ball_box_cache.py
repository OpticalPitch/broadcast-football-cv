"""The B3 ball box cache: its writer config and the configs that read the frozen cache."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.interfaces import Detections
from bfcv.io import ClipInfo
from bfcv.pipeline import load_config
from bfcv.research_cli import main
from bfcv.touch.ball_boxes import load_ball_boxes
from bfcv.touch.config import BallBoxCacheRunConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN = "data/cache/b3_ball_boxes"
READERS = [
    "touch_ball_track",
    "touch_ball_track_stab",
    "touch_camera_motion",
    "touch_camera_motion_leadin",
]


def _raw() -> dict:
    with open(REPO_ROOT / "configs" / "touch_ball_box_cache.yaml") as f:
        return yaml.safe_load(f)


@pytest.mark.parametrize("config", READERS)
def test_the_readers_take_the_frozen_cache(config: str) -> None:
    with open(REPO_ROOT / "configs" / f"{config}.yaml") as f:
        raw = yaml.safe_load(f)
    assert raw["ball_boxes"]["dir"] == FROZEN


def test_the_repo_config_holds_the_values_of_the_pre_work() -> None:
    cfg = BallBoxCacheRunConfig.from_dict("touch_ball_box_cache", _raw())
    assert dict(cfg.variants) == {"full1280": None, "tiles2x": "Corner"}
    assert (cfg.conf_floor, cfg.pad_frames) == (0.05, 5)
    assert cfg.pipeline_config == Path("configs/pipeline_ball_click_fallback.yaml")
    assert not cfg.out_dir.is_relative_to("data")


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("variants", {}, "at least one variant"),
        ("conf_floor", 1.0, "conf_floor must be in"),
        ("pad_frames", -1, "pad_frames must not be negative"),
    ],
)
def test_config_errors(key: str, value: object, message: str) -> None:
    raw = _raw()
    raw["ball_box_cache"][key] = value
    with pytest.raises(ValueError, match=message):
        BallBoxCacheRunConfig.from_dict("x", raw)


def test_a_variant_needs_an_action_with_tiles_before_any_weights_load() -> None:
    raw = _raw()
    raw["ball_box_cache"]["variants"] = {"tiles_fk": "Direct free-kick"}  # tiles: null there
    cfg = BallBoxCacheRunConfig.from_dict("x", raw)
    pipeline = load_config(REPO_ROOT / "configs" / "pipeline_ball_click_fallback.yaml")
    with pytest.raises(ValueError, match="'Direct free-kick' has no tiles"):
        cli._ball_cache_detectors(cfg, pipeline)


class _Fake:
    def __init__(self, name: str) -> None:
        self.name, self.seen = name, []

    def detect(self, image: np.ndarray, frame_idx: int) -> Detections:
        self.seen.append(frame_idx)
        return Detections(
            frame_idx=np.array([frame_idx]),
            bbox_xyxy_px=np.array([[1.0, 2.0, 3.0, 4.0]]),
            score=np.array([0.5]),
            class_id=np.array([1]),
        )


@pytest.fixture
def cache_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict]:
    """Two labelled clips, windows 10 to 12 and 20 to 21; the labels know frames 6 to 24."""
    raw = _raw()
    raw["ball_box_cache"]["pad_frames"] = 2
    raw["ball_box_cache"]["out_dir"] = "out/cache"
    raw["touch_labels"]["windows"] = "labels/touch_windows.csv"
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "cache.yaml").write_text(yaml.safe_dump(raw))
    (tmp_path / "labels").mkdir()
    pd.DataFrame(
        [
            {"split": "train", "clip_id": "SNGS-1", "start_frame": 10, "end_frame": 12},
            {"split": "train", "clip_id": "SNGS-2", "start_frame": 20, "end_frame": 21},
        ]
    ).to_csv(tmp_path / "labels" / "touch_windows.csv", index=False)
    clips = [
        ClipInfo("train", c, tmp_path / c, "Corner", 750) for c in ("SNGS-2", "SNGS-1", "SNGS-9")
    ]
    fakes = {"full1280": _Fake("full1280"), "tiles2x": _Fake("tiles2x")}
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env_file: tmp_path)
    monkeypatch.setattr(cli, "discover_setpiece_clips", lambda root, splits, actions: clips)
    monkeypatch.setattr(cli, "load_config", lambda path: SimpleNamespace(seed=0))
    monkeypatch.setattr(cli, "_ball_cache_detectors", lambda cfg, pipeline: fakes)
    monkeypatch.setattr(cli, "load_labels", lambda clip_path: {})
    monkeypatch.setattr(cli, "frame_image_ids", lambda labels: {f: f for f in range(6, 25)})
    monkeypatch.setattr(cli, "load_frame", lambda clip_path, f: np.zeros((4, 4, 3), np.uint8))
    return tmp_path, fakes


def test_run_writes_one_file_per_labelled_clip_and_variant(
    cache_repo: tuple[Path, dict], capsys: pytest.CaptureFixture[str]
) -> None:
    root, fakes = cache_repo
    assert main(["run", "cache"]) == 0
    files = sorted(p.name for p in (root / "out" / "cache").iterdir())
    assert files == [
        "SNGS-1__full1280.npz",
        "SNGS-1__tiles2x.npz",
        "SNGS-2__full1280.npz",
        "SNGS-2__tiles2x.npz",
    ]  # SNGS-9 has no window
    _, frames = load_ball_boxes(root / "out" / "cache", "SNGS-1", "tiles2x", class_id=1)
    assert frames.tolist() == list(range(8, 15))  # window 10 to 12, padded by 2
    _, frames = load_ball_boxes(root / "out" / "cache", "SNGS-2", "full1280", class_id=1)
    assert frames.tolist() == [18, 19, 20, 21, 22, 23]
    assert fakes["full1280"].seen == [*range(8, 15), *range(18, 24)]  # clips in id order


def test_run_keeps_a_file_that_exists(
    cache_repo: tuple[Path, dict], capsys: pytest.CaptureFixture[str]
) -> None:
    root, fakes = cache_repo
    kept = root / "out" / "cache" / "SNGS-1__full1280.npz"
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"kept")
    assert main(["run", "cache"]) == 0
    assert kept.read_bytes() == b"kept"
    assert "full1280 SNGS-1: cached" in capsys.readouterr().out
    assert fakes["full1280"].seen == list(range(18, 24))


def test_run_refuses_a_cache_under_data(
    cache_repo: tuple[Path, dict], capsys: pytest.CaptureFixture[str]
) -> None:
    root, fakes = cache_repo
    raw = yaml.safe_load((root / "configs" / "cache.yaml").read_text())
    raw["ball_box_cache"]["out_dir"] = "data/cache/b3_ball_boxes"
    (root / "configs" / "bad.yaml").write_text(yaml.safe_dump(raw))
    assert main(["run", "bad"]) == 1
    assert "must not be under data/" in capsys.readouterr().err
    assert not (root / "data").exists() and fakes["full1280"].seen == []


def test_eval_refuses_a_cache_config(
    cache_repo: tuple[Path, dict], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["eval", "cache"]) == 1
    assert "has nothing to score" in capsys.readouterr().err
