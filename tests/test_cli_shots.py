"""A6: the ``shots:`` run kind and ``videos:`` entries cut by shots, on synthetic files."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from test_shots import GRASS, KIT, STAND, _write

from bfcv import research_cli as cli
from bfcv.eval.results import Revision
from bfcv.io import ClipInfo, frame_path
from bfcv.pipeline import PipelineRun
from bfcv.research_cli import SHOT_COLUMNS
from bfcv.shots import ShotsRunConfig, green_share

REPO_ROOT = Path(__file__).resolve().parents[1]
CUT = {
    "width_px": 80,
    "bins": [16, 4, 4],
    "threshold": 0.3,
    "ratio": 3.0,
    "window": 12,
    "min_shot_frames": 8,
}
MAIN_CAMERA = {
    "sample_frames": 3,
    "green_lo": [35, 40, 40],
    "green_hi": [85, 255, 255],
    "green_share_min": 0.5,
    "box_height_lo": None,
    "box_height_hi": None,
    "min_boxes": None,
}


def _shots_raw() -> dict[str, Any]:
    return {
        "device": "cpu",
        "shots": {
            "root": "wyscout",
            "glob": "*/*.avi",
            "table": "out/shots.parquet",
            "cache_dir": "out/cache",
            "sheets_dir": "out/sheets",
            "thumb_width_px": 40,
            "sheet_columns": 4,
            "cut": CUT,
            "main_camera": MAIN_CAMERA,
            "detector": None,
        },
    }


@pytest.fixture
def footage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A video directory with two matches, and a repo root for the outputs."""
    videos = tmp_path / "videos"
    for match in ("m1", "m2"):
        (videos / "wyscout" / match).mkdir(parents=True)
    _write(videos / "wyscout" / "m1" / "a.avi", [(GRASS, 20), (STAND, 15), (GRASS, 10)])
    _write(videos / "wyscout" / "m2" / "b.avi", [(KIT, 12), (GRASS, 30)])
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(cli, "WORKSPACE", repo)
    monkeypatch.setattr(cli, "git_revision", lambda _: Revision("0" * 40, dirty=False))
    monkeypatch.setenv("VIDEO_LOCAL_DIR", str(videos))
    return repo


def test_run_shots_writes_one_row_per_shot_and_a_sheet_per_file(
    footage: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli._run_shots("x", _shots_raw()) == 0
    table = pd.read_parquet(footage / "out" / "shots.parquet")
    assert list(table.columns) == SHOT_COLUMNS
    got = table[["file", "shot", "first_frame", "last_frame", "main_camera"]].values.tolist()
    assert got == [
        ["m1/a.avi", 1, 1, 20, True],
        ["m1/a.avi", 2, 21, 35, False],
        ["m1/a.avi", 3, 36, 45, True],
        ["m2/b.avi", 1, 1, 12, False],
        ["m2/b.avi", 2, 13, 42, True],
    ]
    assert table["n_frames"].tolist() == [20, 15, 10, 12, 30]
    assert table["box_height"].isna().all() and table["n_boxes"].isna().all()
    for name, n_shots in (("m1/a.avi", 3), ("m2/b.avi", 2)):
        sheet = cv2.imread(str(footage / "out" / "sheets" / f"{name}.jpg"))
        assert sheet is not None and sheet.shape[1] == 4 * 40 and n_shots <= 4
    out = capsys.readouterr().out
    assert "files 2" in out and "shots 5, main camera 3" in out


def test_run_shots_takes_box_signals_from_the_detector(
    footage: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _shots_raw()
    raw["weights"] = {"repo_id": "r", "filename": "f", "revision": "v"}
    raw["shots"]["detector"] = {
        "classes": [0],
        "conf": 0.25,
        "imgsz": 1280,
        "augment": False,
        "agnostic_nms": True,
    }
    raw["shots"]["main_camera"] = {**MAIN_CAMERA, "green_share_min": None, "min_boxes": 6}
    asked = []

    def fake_heights(weights: Any, detector: Any, device: str) -> Any:
        asked.append((dict(weights), dict(detector), device))

        def heights(image: np.ndarray) -> np.ndarray:
            on_grass = green_share(image, [35, 40, 40], [85, 255, 255]) > 0.5
            return np.full(12 if on_grass else 2, 9.6)

        return heights

    monkeypatch.setattr(cli, "_player_heights", fake_heights)
    assert cli._run_shots("x", raw) == 0
    assert asked == [(raw["weights"], raw["shots"]["detector"], "cpu")]
    table = pd.read_parquet(footage / "out" / "shots.parquet")
    assert table["n_boxes"].tolist() == [12.0, 2.0, 12.0, 2.0, 12.0]
    assert table["box_height"].tolist() == pytest.approx([0.1] * 5)
    assert table["main_camera"].tolist() == [True, False, True, False, True]


def test_run_shots_refuses_data_and_an_empty_glob(
    footage: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _shots_raw()
    raw["shots"]["table"] = "data/shots.parquet"
    assert cli._run_shots("x", raw) == 1
    assert "writes nothing under data/" in capsys.readouterr().err
    raw = _shots_raw()
    raw["shots"]["glob"] = "*/*.mp4"
    assert cli._run_shots("x", raw) == 1
    assert "no video file" in capsys.readouterr().err


def test_run_shots_reports_a_broken_file_and_keeps_the_rest(
    footage: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "videos" / "wyscout" / "m1" / "broken.avi").write_bytes(b"not a video")
    assert cli._run_shots("x", _shots_raw()) == 1
    table = pd.read_parquet(footage / "out" / "shots.parquet")
    assert sorted(table["file"].unique()) == ["m1/a.avi", "m2/b.avi"]
    assert "m1/broken.avi" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("name", "root"), [("detector_shots_wyscout", "wyscout"), ("detector_shots_streams", "streams")]
)
def test_the_shots_configs_of_the_repo_load(name: str, root: str) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())
    cfg = ShotsRunConfig.from_dict(name, raw)
    assert cfg.root == Path(root) and cfg.table == Path(f"outputs/{name}/shots.parquet")
    assert cfg.cache_dir.parts[:2] == cfg.sheets_dir.parts[:2] == ("outputs", name)
    # The rule chosen on the shot tables (2026-11-21): box height and count, no green share.
    rule = cfg.shots.main_camera
    assert rule.needs_boxes and rule.green_share_min is None
    assert (rule.box_height_lo, rule.box_height_hi, rule.min_boxes) == (0.04, 0.20, 6)
    assert cfg.detector is not None and "weights" in raw


def test_both_sources_are_cut_into_shots_the_same_way() -> None:
    wyscout, streams = (
        yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())["shots"]
        for name in ("detector_shots_wyscout", "detector_shots_streams")
    )
    for key in ("cut", "main_camera", "detector"):
        assert wyscout[key] == streams[key]


def test_the_dataset_samples_with_the_rule_of_the_shot_tables() -> None:
    shots = yaml.safe_load((REPO_ROOT / "configs" / "detector_shots_wyscout.yaml").read_text())[
        "shots"
    ]
    dataset = yaml.safe_load((REPO_ROOT / "configs" / "detector_dataset_s2.yaml").read_text())
    for key in ("cut", "main_camera", "detector"):
        assert dataset["dataset"]["shots"][key] == shots[key]


def _video_raw(clips: list[dict[str, Any]]) -> dict[str, Any]:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "pipeline_video_roundtrip.yaml").read_text())
    raw["paths"]["homographies"] = "out/homographies.parquet"
    raw["outputs"] = {k: f"out/{k}.parquet" for k in raw["outputs"]}
    raw.pop("eval")
    raw["videos"] = {
        "frames_dir": "out/frames",
        "work_dir": "out/tvcalib",
        "jpeg_quality": 95,
        "clips": clips,
    }
    return raw


@pytest.fixture
def no_stages(monkeypatch: pytest.MonkeyPatch) -> list[ClipInfo]:
    """Stand-ins for calibration and the pipeline; returns the clips the pipeline got."""
    seen: list[ClipInfo] = []
    calibrated: list[str] = []

    def fake_run(clips: list[ClipInfo], stages: Any, cfg: Any, on_clip: Any = None) -> PipelineRun:
        seen.extend(clips)
        return PipelineRun(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())

    def fake_calibrate(clip: ClipInfo, *args: Any) -> pd.DataFrame:
        calibrated.append(clip.clip_id)
        return pd.DataFrame()

    monkeypatch.setattr(cli, "tvcalib_root", lambda env: Path("."))
    monkeypatch.setattr(cli, "calibrate", fake_calibrate)
    monkeypatch.setattr(cli, "add_to_cache", lambda cache, rows, ids: None)
    monkeypatch.setattr(cli, "build_stages", lambda cfg, root: None)
    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    return seen


def test_a_video_entry_with_shots_gives_a_clip_per_main_camera_shot(
    footage: Path, no_stages: list[ClipInfo], capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _video_raw([{"clip_id": "WY-1", "file": "wyscout/m1/a.avi"}])
    raw["videos"]["shots"] = {"cache_dir": "out/shots", "cut": CUT, "main_camera": MAIN_CAMERA}
    assert cli._run_video("x", raw) == 0
    assert [c.clip_id for c in no_stages] == ["WY-1-s01", "WY-1-s03"]
    frames = footage / "out" / "frames"
    assert len(list((frames / "WY-1-s01" / "img1").glob("*.jpg"))) == 20
    assert len(list((frames / "WY-1-s03" / "img1").glob("*.jpg"))) == 10
    assert not (frames / "WY-1-s02").exists()
    assert (footage / "out" / "shots" / "WY-1.json").is_file()
    assert "WY-1: 3 shots, 2 main camera" in capsys.readouterr().out


def test_an_anchor_frame_becomes_frame_one(footage: Path, no_stages: list[ClipInfo]) -> None:
    clip = {"clip_id": "WY-2", "file": "wyscout/m2/b.avi", "anchor_frame": 20}
    assert cli._run_video("x", _video_raw([clip])) == 0
    assert [c.clip_id for c in no_stages] == ["WY-2"]
    clip_dir = footage / "out" / "frames" / "WY-2"
    # Frames 20 to 42 of the file; frame 20 is grass, as every frame after the cut at 13.
    assert len(list((clip_dir / "img1").glob("*.jpg"))) == 23
    assert green_share(cv2.imread(str(frame_path(clip_dir, 1))), [35, 40, 40], [85, 255, 255]) > 0.8


def test_an_anchor_outside_the_main_camera_is_skipped(
    footage: Path, no_stages: list[ClipInfo], capsys: pytest.CaptureFixture[str]
) -> None:
    clips = [
        {"clip_id": "WY-3", "file": "wyscout/m2/b.avi", "anchor_frame": 5},
        {"clip_id": "WY-4", "file": "wyscout/m2/b.avi", "anchor_frame": 15},
    ]
    raw = _video_raw(clips)
    raw["videos"]["shots"] = {"cache_dir": "out/shots", "cut": CUT, "main_camera": MAIN_CAMERA}
    assert cli._run_video("x", raw) == 0
    assert [c.clip_id for c in no_stages] == ["WY-4"]
    # From the anchor to the end of its shot: frames 15 to 42.
    assert len(list((footage / "out" / "frames" / "WY-4" / "img1").glob("*.jpg"))) == 28
    assert "WY-3: skipped, anchor_frame 5 lies in shot 1" in capsys.readouterr().out
