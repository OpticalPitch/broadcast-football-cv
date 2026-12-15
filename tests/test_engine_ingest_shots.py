"""The ingest and shots stages (bfcv.engine.ingest, bfcv.engine.shots): the time base,
refusal of a variable frame rate, cuts mapped onto processed frames, shot types, and
parameter checks before anything runs."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
from test_engine_run import VIDEO, write_registry

from bfcv import registry
from bfcv.engine import schema
from bfcv.engine.__main__ import load_engine_config
from bfcv.engine.ingest import INGEST, check_constant_rate, frames_table
from bfcv.engine.run import (
    EngineConfig,
    EngineError,
    available_stages,
    plan_stages,
    run_engine,
)
from bfcv.engine.shots import SHOTS, check_params, shot_type, shots_table
from bfcv.eval.results import Revision
from bfcv.shots import Shot, ShotConfig

REVISION = Revision(commit="0" * 40, dirty=False)

# The owner's cut settings (configs/detector_shots_streams.yaml) with a green-share rule, so the
# synthetic test needs no detector.
GREEN_PARAMS: dict[str, Any] = {
    "cut": {
        "width_px": 160,
        "bins": [16, 4, 4],
        "threshold": 0.3,
        "ratio": 3.0,
        "window": 12,
        "min_shot_frames": 12,
    },
    "main_camera": {
        "sample_frames": 5,
        "green_lo": [35, 40, 40],
        "green_hi": [85, 255, 255],
        "green_share_min": 0.5,
        "box_height_lo": None,
        "box_height_hi": None,
        "min_boxes": None,
    },
}
BOX_RULE = {"box_height_lo": 0.04, "box_height_hi": 0.20, "min_boxes": 6}
DETECTOR = {
    "weights": "~/weights/best.pt",
    "sha256": "AB" * 32,
    "classes": [0],
    "conf": 0.25,
    "imgsz": 1280,
    "augment": False,
    "agnostic_nms": True,
}

GREEN, RED = (0, 200, 0), (0, 0, 200)  # BGR
# Three camera shots at 50 fps: 40 green, 30 red, 50 green frames.
SEGMENTS = ((GREEN, 40), (RED, 30), (GREEN, 50))


def write_segments(path: Path, fps: float = 50.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for colour, n in SEGMENTS:
        for _ in range(n):
            writer.write(np.full((48, 64, 3), colour, dtype=np.uint8))
    writer.release()


def shot(first: int, last: int, main: bool = True, box: float = 0.1) -> Shot:
    return Shot(first, last, green_share=0.5, box_height=box, n_boxes=10.0, main_camera=main)


def params(**main_camera: Any) -> dict[str, Any]:
    p = copy.deepcopy(GREEN_PARAMS)
    p["main_camera"].update(main_camera)
    return p


# Ingest ------------------------------------------------------------------------------


def test_frames_resample_the_decoded_frames_to_the_processed_rate() -> None:
    stamps = np.arange(12) * 1000 / 60
    df = frames_table("r", stamps, 60.0, 25.0)
    assert df["frame"].tolist() == [1, 2, 3, 4, 5]
    assert df["source_frame"].tolist() == [0, 2, 5, 7, 10]
    assert df["t_s"].tolist() == pytest.approx([0, 2 / 60, 5 / 60, 7 / 60, 10 / 60])
    schema.validate("frames", df)


def test_a_variable_frame_rate_is_refused() -> None:
    stamps = np.array([0.0, 40.0, 80.0, 140.0, 180.0])
    with pytest.raises(EngineError, match="variable frame rate: frame 3 lasts 60.000 ms"):
        check_constant_rate(stamps, 25.0)


def test_a_wrong_nominal_rate_is_refused() -> None:
    with pytest.raises(EngineError, match="variable frame rate"):
        check_constant_rate(np.arange(10) * 40.0, 30.0)


def test_a_frame_before_time_zero_is_refused() -> None:
    with pytest.raises(EngineError, match="before 0"):
        frames_table("r", np.arange(5) * 40.0 - 40.0, 25.0, 25.0)


# Shot types and the mapping onto processed frames ------------------------------------


def test_shot_types_follow_the_rule() -> None:
    cfg = ShotConfig.from_dict(params(green_share_min=None, **BOX_RULE))
    assert shot_type(shot(1, 100), cfg) == "main_wide"
    assert shot_type(shot(1, 100, main=False, box=0.3), cfg) == "close"
    assert shot_type(shot(1, 100, main=False, box=math.nan), cfg) == "other"
    assert shot_type(shot(1, 5, main=False), cfg) == "other"


def test_a_rule_without_criteria_gives_unknown() -> None:
    cfg = ShotConfig.from_dict(params(green_share_min=None))
    assert shot_type(shot(1, 100), cfg) == "unknown"


def test_shots_cover_every_processed_frame_once_and_drop_a_flash() -> None:
    frames = frames_table("r", np.arange(30) * 1000 / 60, 60.0, 25.0)
    # Source frames picked: 0 2 5 7 10 12 14 17 19 22 24 26 29. Decoded frame 4 alone
    # (source frame 3) is a flash between two picks.
    shots = [shot(1, 3), shot(4, 4), shot(5, 20), shot(21, 30)]
    df = shots_table("r", frames, shots, ShotConfig.from_dict(GREEN_PARAMS))
    schema.validate("shots", df)
    assert df["shot_id"].tolist() == [0, 1, 2]
    assert list(zip(df["first_frame"], df["last_frame"], strict=True)) == [
        (1, 2), (3, 9), (10, 13)
    ]  # fmt: skip
    assert df["first_source_frame"].tolist() == [0, 4, 20]
    assert df["last_source_frame"].tolist() == [2, 19, 29]
    covered = [f for a, b in zip(df["first_frame"], df["last_frame"], strict=True)
               for f in range(a, b + 1)]  # fmt: skip
    assert covered == frames["frame"].tolist()


def test_shots_that_stop_short_of_the_frames_are_refused() -> None:
    frames = frames_table("r", np.arange(30) * 1000 / 60, 60.0, 25.0)
    with pytest.raises(EngineError, match="fewer frames"):
        shots_table("r", frames, [shot(1, 20)], ShotConfig.from_dict(GREEN_PARAMS))


# Parameters --------------------------------------------------------------------------


def test_the_owner_settings_pass_the_check() -> None:
    check_params(GREEN_PARAMS)
    check_params({**params(green_share_min=None, **BOX_RULE), "detector": DETECTOR})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda p: p["cut"].update(treshold=0.3), r"cut: .*unknown keys \['treshold'\]"),
        (lambda p: p["main_camera"].pop("min_boxes"), r"missing keys \['min_boxes'\]"),
        (lambda p: p["main_camera"].update(BOX_RULE), "set a detector"),
        (lambda p: p.update(detector={**DETECTOR, "iou": 0.5}), r"unknown keys \['iou'\]"),
        (lambda p: p["cut"].update(threshold=2.0), "threshold in"),
    ],
)
def test_bad_parameters_are_refused(change: Any, message: str) -> None:
    p = copy.deepcopy(GREEN_PARAMS)
    change(p)
    with pytest.raises((EngineError, ValueError), match=message):
        check_params(p)


def test_the_detector_weights_enter_the_registry_gate() -> None:
    assert SHOTS.weights(GREEN_PARAMS) == ()
    assert SHOTS.weights({**GREEN_PARAMS, "detector": DETECTOR}) == ("ab" * 32,)


def test_pinned_weights_are_checked_by_hash(tmp_path: Path) -> None:
    path = tmp_path / "w.pt"
    path.write_bytes(b"weights")
    sha = registry.file_sha256(path)
    assert registry.pinned_weights(path, sha.upper()) == path
    with pytest.raises(registry.RegistryError, match="SHA-256"):
        registry.pinned_weights(path, "0" * 64)
    with pytest.raises(registry.RegistryError, match="place the file by hand"):
        registry.pinned_weights(tmp_path / "missing.pt", sha)


# Both stages on a synthetic video ------------------------------------------------------


@pytest.fixture
def ws(tmp_path: Path) -> dict[str, Path]:
    workspace, videos = tmp_path / "ws", tmp_path / "videos"
    write_segments(videos / VIDEO)
    write_registry(workspace / registry.REGISTRY_DIR)
    return {"workspace": workspace, "videos": videos}


def run(ws: dict[str, Path], stage_params: dict[str, Any]):
    cfg = EngineConfig.from_dict(
        "synthetic", {"video": VIDEO, "stages": {"ingest": {}, "shots": stage_params}}
    )
    return run_engine(cfg, ws["workspace"], ws["videos"], available_stages(), REVISION)


def test_both_stages_are_registered() -> None:
    stages = available_stages()
    assert stages["ingest"] is INGEST
    assert stages["shots"] is SHOTS


def test_cuts_land_on_the_processed_frames(ws: dict[str, Path]) -> None:
    result = run(ws, GREEN_PARAMS)
    frames = schema.read_table("frames", result.run_dir / "ingest")
    shots = schema.read_table("shots", result.run_dir / "shots")
    # 120 frames at 50 fps are 60 processed frames at 25 fps, every second one.
    assert len(frames) == 60
    assert frames["source_frame"].tolist() == list(range(0, 120, 2))
    assert shots[["first_frame", "last_frame"]].values.tolist() == [[1, 20], [21, 35], [36, 60]]
    assert shots[["first_source_frame", "last_source_frame"]].values.tolist() == [
        [0, 39], [40, 69], [70, 119]
    ]  # fmt: skip
    assert shots["shot_type"].tolist() == ["main_wide", "other", "main_wide"]
    assert shots["live_candidate"].tolist() == [True, False, True]
    assert shots["box_height_share"].isna().all()


def test_a_changed_rule_reruns_shots_only(ws: dict[str, Path]) -> None:
    run(ws, GREEN_PARAMS)
    result = run(ws, params(green_share_min=0.9))
    assert [r.cache_hit for r in result.stages] == [True, False]


def test_a_bad_shots_parameter_stops_the_run_before_ingest(ws: dict[str, Path]) -> None:
    with pytest.raises(EngineError, match="stage shots: .*set a detector"):
        run(ws, params(**BOX_RULE))
    assert not (ws["workspace"] / "outputs").exists()


def test_frames_without_a_shot_table_still_validate() -> None:
    assert "shot_id" not in schema.FRAMES.names
    schema.validate("frames", pd.DataFrame(frames_table("r", np.arange(3) * 40.0, 25, 25)))


def test_every_engine_config_plans_cleanly() -> None:
    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / "configs").glob("engine_*.yaml"))
    assert paths
    for path in paths:
        cfg = load_engine_config(str(path), root)
        assert plan_stages(cfg, available_stages()), path.stem
