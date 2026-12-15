"""The frozen configuration on one GSR split (step 1.8, Part B): configs, targets and the
detection lines at fixed thresholds, on constructed inputs (no GSR data)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from bfcv.engine import bench_detection
from bfcv.engine import bench_frozen as bf
from bfcv.engine import bench_pipeline as bp
from bfcv.engine.run import EngineError

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def raw(name: str = "bench_frozen_test") -> dict[str, Any]:
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())[bf.KIND]


def test_both_configs_parse_with_section_8s_targets() -> None:
    test = bf.BenchConfig.from_dict("bench_frozen_test", raw())
    valid = bf.BenchConfig.from_dict("bench_frozen_valid", raw("bench_frozen_valid"))
    assert test.targets == valid.targets
    assert test.targets["player_recall"] == (">=", 0.90)
    assert test.targets["ball_off_ex"] == ("<=", 0.15)
    assert test.targets["transfers_cross_team_per_min"] == ("<=", 2.5)
    assert len(test.ball_exclude_clips) == 11 and valid.ball_exclude_clips == ()
    assert test.threshold_from == valid.threshold_from == valid.pipeline


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"surprise": 1}, "unknown keys"),
        ({"detection": {"config": "bench_detection"}}, "detection"),
        ({"targets": {"IDF1": ["==", 0.7]}}, "target IDF1"),
    ],
)
def test_a_bad_config_is_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(EngineError, match=message):
        bf.BenchConfig.from_dict("x", {**raw(), **change})


def _pipeline(name: str) -> dict[str, Any]:
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())[bp.KIND]


def test_the_test_pipeline_is_the_frozen_one_but_for_split_upstream_and_output() -> None:
    valid, test = _pipeline("bench_pipeline_frozen"), _pipeline("bench_pipeline_frozen_test")
    differ = {k for k in valid if valid[k] != test[k]}
    assert differ == {"dataset", "upstream", "out_dir"}
    assert test["dataset"] == "gamestate-2024/test"
    assert test["upstream"] == {k: f"{v}_test" for k, v in valid["upstream"].items()}


UPSTREAM = ["bench_teams", "bench_ball", "bench_calibration", "bench_assembly"]


@pytest.mark.parametrize("name", UPSTREAM)
def test_each_upstream_test_twin_changes_only_split_outputs_and_inputs(name: str) -> None:
    valid = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
    test = yaml.safe_load((CONFIGS / f"{name}_test.yaml").read_text())
    (kind,) = valid
    v, t = valid[kind], test[kind]
    differ = {k for k in v if v[k] != t.get(k)}
    allowed = {"dataset", "out_dir", "detections_dir", "tracklets_dir", "upstream", "motion",
               "tvcalib", "grid", "detectors", "confirm", "identity"}  # fmt: skip
    assert differ <= allowed, differ - allowed
    assert t["dataset"] == "gamestate-2024/test"
    if name in ("bench_teams", "bench_ball"):  # S2's settings unchanged, S0 dropped
        assert t["detectors"] == {"S2": v["detectors"]["S2"]}
    if name == "bench_calibration":
        assert t["tvcalib"]["run"] == v["tvcalib"]["run"]
        assert t["tvcalib"]["segmenter"] == v["tvcalib"]["segmenter"]
        assert t["grid"]["key_every_s"] == [1.0]


def test_the_test_pipeline_parses_and_is_one_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BFCV_CONFIG_DIR", str(CONFIGS))
    cfg = bf.load_pipeline("bench_pipeline_frozen_test", CONFIGS.parent)
    assert cfg.detectors == ("S2",) and list(cfg.trackers) == ["K0b"]


def test_targets_are_judged_on_the_pooled_value_and_nan_is_missed() -> None:
    targets = {"a": (">=", 0.9), "b": ("<=", 0.15), "c": (">=", 0.5)}
    out = bf.judge({"a": 0.9, "b": 0.2, "c": math.nan}, targets)
    assert [out[k]["met"] for k in "abc"] == [True, False, False]
    assert out["b"]["target"] == "<= 0.15"


def truth() -> bench_detection.Truth:
    frames = pd.DataFrame(
        [[f"c/{f:06d}", "g1" if f < 30 else "g2", "c", f, ""] for f in (1, 2, 26, 51)],
        columns=["image", "game", "clip", "frame", "path"],
    )
    boxes = pd.DataFrame(
        [
            ["c/000001", "g1", "c", 1, "player", 0, 0, 10, 30],
            ["c/000001", "g1", "c", 1, "player", 50, 0, 60, 30],
            ["c/000002", "g1", "c", 2, "player", 0, 0, 10, 30],
            ["c/000026", "g1", "c", 26, "referee", 0, 0, 10, 30],
            ["c/000051", "g2", "c", 51, "goalkeeper", 0, 0, 10, 30],
        ],
        columns=bench_detection.TRUTH_COLUMNS,
    )
    return bench_detection.Truth(frames, boxes)


def test_sampling_keeps_frames_1_26_51() -> None:
    assert bf.sampled(truth(), 25).frames["frame"].tolist() == [1, 26, 51]


def test_detection_lines_at_fixed_thresholds_per_game_and_pooled() -> None:
    dcfg_raw = yaml.safe_load((CONFIGS / "bench_detection.yaml").read_text())
    dcfg = bench_detection.BenchConfig.from_dict("bench_detection", dcfg_raw[bench_detection.KIND])
    pred = pd.DataFrame(
        [
            ["c/000001", "player", 0.9, 0, 0, 10, 30],  # found
            ["c/000001", "player", 0.3, 50, 0, 60, 30],  # under the threshold: missed
            ["c/000001", "player", 0.8, 200, 0, 210, 30],  # nobody there
            ["c/000026", "referee", 0.9, 0, 0, 10, 30],  # a person, not a player
            ["c/000051", "player", 0.9, 0, 0, 10, 30],  # the keeper, a player
        ],
        columns=bench_detection.PRED_COLUMNS,
    )
    t = bf.sampled(truth(), 25)
    out = bf.detection_lines(dcfg, t, pred, {"person": 0.5, "ball": 0.5})
    pooled = out[bp.POOLED]
    assert pooled["player_recall"] == pytest.approx(2 / 3)  # frame 1: 1 of 2; frame 51: 1
    assert pooled["person_recall"] == pytest.approx(3 / 4)
    assert pooled["person_precision"] == pytest.approx(3 / 4)
    assert out["g1"]["player_recall"] == pytest.approx(1 / 2)
    assert out["g2"]["player_recall"] == pytest.approx(1.0)
    assert pooled["threshold_person"] == 0.5 and pooled["det_frames"] == 3
