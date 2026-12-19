"""The engine's stage runner and entry point (bfcv.engine.run, bfcv.engine.__main__):
registry gate, content-addressed cache, resume after an interrupted stage, run.json."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest

from bfcv import registry
from bfcv.engine import __main__ as engine_main
from bfcv.engine import exports, schema
from bfcv.engine.run import (
    RUN_FILE,
    SOURCE_FILE,
    STAGE_CARD,
    EngineConfig,
    EngineError,
    Stage,
    StageContext,
    run_engine,
    uncached_stages,
)
from bfcv.eval.results import Revision
from bfcv.registry import RegistryError

REVISION = Revision(commit="0" * 40, dirty=False)
VIDEO = "streams/test_match/window_1.mp4"
WEIGHTS_SHA = "ab" * 32
N_FRAMES = 10

calls: Counter[str] = Counter()


def write_video(path: Path, n: int = N_FRAMES) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 48))
    for i in range(n):
        writer.write(np.full((48, 64, 3), i * 20, dtype=np.uint8))
    writer.release()


def write_registry(directory: Path, analysis: str = "owner-research-decision") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    footage = {c: "" for c in registry.footage_columns()}
    footage.update(
        source_id="test_streams",
        root="VIDEO_LOCAL_DIR",
        local_path="streams",
        camera_type="broadcast",
        analysis=analysis,
        training="unknown",
        redistribution="no",
        permission_evidence="test fixture",
    )
    weights = {c: "" for c in registry.weights_columns()}
    weights.update(
        weights_id="test_detector",
        sha256=WEIGHTS_SHA,
        status="research-only",
        permission_evidence="test fixture",
    )
    for name, columns, row in (
        (registry.FOOTAGE_FILE, registry.footage_columns(), footage),
        (registry.WEIGHTS_FILE, registry.weights_columns(), weights),
    ):
        with (directory / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerow(row)


def run_shots(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
    calls["shots"] += 1
    n = ctx.source.container_n_frames
    return {
        "shots": pd.DataFrame(
            {
                "run_id": [ctx.run_id],
                "shot_id": [0],
                "first_frame": [1],
                "last_frame": [n],
                "first_source_frame": [0],
                "last_source_frame": [n - 1],
                "shot_type": ["main_wide"],
                "live_candidate": [True],
                "green_share": [float(ctx.params.get("threshold", 0.5))],
                "box_height_share": [np.nan],
                "n_boxes": [np.nan],
            }
        )
    }


def run_possession(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
    calls["possession"] += 1
    shot = ctx.table("shots").iloc[0]
    frames = list(range(int(shot["first_frame"]), int(shot["last_frame"]) + 1))
    n = len(frames)
    return {
        "possession": pd.DataFrame(
            {
                "run_id": [ctx.run_id] * n,
                "frame": frames,
                "source_frame": [f - 1 for f in frames],
                "t_s": [(f - 1) / ctx.source.processed_fps for f in frames],
                "shot_id": [0] * n,
                "dur_s": [1 / ctx.source.processed_fps] * n,
                "view_state": ["unknown"] * n,
                "play_state": ["unknown"] * n,
                "ball_obs": ["missing"] * n,
                "ball_height": ["unknown"] * n,
                "ball_control": ["unknown"] * n,
                "controller_track_id": pd.array([None] * n, dtype="Int64"),
                "team_possession": ["none"] * n,
                "evidence_mode": ["none"] * n,
                "reason": ["non_live_view"] * n,
                "dist": [np.nan] * n,
                "dist_unit": ["none"] * n,
                "second_dist": [np.nan] * n,
                "rel_speed": [np.nan] * n,
                "conf_raw": [np.nan] * n,
            }
        )
    }


SHOTS = Stage(
    "shots",
    "1",
    ("shots",),
    run_shots,
    keys=frozenset({"threshold"}),
)
POSSESSION = Stage(
    "possession", "1", ("possession",), run_possession, needs=("shots",), keys=frozenset({"r"})
)
STAGES = {"shots": SHOTS, "possession": POSSESSION}


@pytest.fixture
def ws(tmp_path: Path) -> dict[str, Path]:
    calls.clear()
    workspace = tmp_path / "ws"
    videos = tmp_path / "videos"
    write_video(videos / VIDEO)
    write_registry(workspace / registry.REGISTRY_DIR)
    return {"workspace": workspace, "videos": videos}


def config(**overrides: Any) -> EngineConfig:
    raw: dict[str, Any] = {"video": VIDEO, "stages": {"shots": {}, "possession": {}}}
    raw.update(overrides)
    return EngineConfig.from_dict("test_run", raw)


def run(ws: dict[str, Path], cfg: EngineConfig, stages: Mapping[str, Stage] = STAGES):
    return run_engine(cfg, ws["workspace"], ws["videos"], stages, REVISION)


def test_first_run_runs_every_stage_and_writes_tables(ws: dict[str, Path]) -> None:
    result = run(ws, config())
    assert [r.cache_hit for r in result.stages] == [False, False]
    assert calls == {"shots": 1, "possession": 1}
    poss = schema.read_table("possession", result.run_dir / "possession")
    assert len(poss) == N_FRAMES
    assert (result.run_dir / "shots" / STAGE_CARD).is_file()
    assert not list(result.run_dir.glob(".*partial"))


def test_second_run_hits_the_cache(ws: dict[str, Path]) -> None:
    run(ws, config())
    result = run(ws, config())
    assert [r.cache_hit for r in result.stages] == [True, True]
    assert calls == {"shots": 1, "possession": 1}


def test_changed_downstream_parameter_reruns_only_downstream(ws: dict[str, Path]) -> None:
    run(ws, config())
    result = run(ws, config(stages={"shots": {}, "possession": {"r": 1.5}}))
    assert [r.cache_hit for r in result.stages] == [True, False]
    assert calls == {"shots": 1, "possession": 2}


def test_changed_upstream_parameter_reruns_what_reads_it(ws: dict[str, Path]) -> None:
    run(ws, config())
    result = run(ws, config(stages={"shots": {"threshold": 0.7}, "possession": {}}))
    assert [r.cache_hit for r in result.stages] == [False, False]


def test_changed_video_reruns_everything(ws: dict[str, Path]) -> None:
    run(ws, config())
    write_video(ws["videos"] / VIDEO, n=12)
    result = run(ws, config())
    assert [r.cache_hit for r in result.stages] == [False, False]
    assert len(schema.read_table("possession", result.run_dir / "possession")) == 12


def test_changed_fps_reruns_everything(ws: dict[str, Path]) -> None:
    run(ws, config())
    result = run(ws, config(fps=30))
    assert [r.cache_hit for r in result.stages] == [False, False]


def test_missing_output_reruns_the_stage(ws: dict[str, Path]) -> None:
    first = run(ws, config())
    schema.table_path(first.run_dir / "shots", "shots").unlink()
    result = run(ws, config())
    assert [r.cache_hit for r in result.stages] == [False, True]


def test_interrupted_stage_leaves_nothing_and_reruns(ws: dict[str, Path]) -> None:
    def broken(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
        raise KeyboardInterrupt

    stages = {**STAGES, "possession": Stage("possession", "1", ("possession",), broken)}
    with pytest.raises(KeyboardInterrupt):
        run(ws, config(), stages)
    run_dir = ws["workspace"] / "outputs/engine/test_run"
    assert (run_dir / "shots" / STAGE_CARD).is_file()
    assert not (run_dir / "possession").exists()
    assert not (run_dir / RUN_FILE).exists()
    result = run(ws, config())
    assert [r.cache_hit for r in result.stages] == [True, False]


def test_invalid_table_is_never_placed(ws: dict[str, Path]) -> None:
    def bad(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
        return {"shots": run_shots(ctx)["shots"].assign(shot_type="replay")}

    stages = {**STAGES, "shots": Stage("shots", "1", ("shots",), bad)}
    with pytest.raises(schema.SchemaError, match="replay"):
        run(ws, config(stages={"shots": {}}), stages)
    assert not (ws["workspace"] / "outputs/engine/test_run/shots").exists()


def test_stage_returning_undeclared_tables_is_refused(ws: dict[str, Path]) -> None:
    stages = {"shots": Stage("shots", "1", ("shots",), lambda ctx: {})}
    with pytest.raises(EngineError, match="declared"):
        run(ws, config(stages={"shots": {}}), stages)


def test_table_of_another_run_is_refused(ws: dict[str, Path]) -> None:
    def other(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
        return {"shots": run_shots(ctx)["shots"].assign(run_id="other")}

    stages = {"shots": Stage("shots", "1", ("shots",), other)}
    with pytest.raises(EngineError, match="run_id"):
        run(ws, config(stages={"shots": {}}), stages)


def test_foreign_folder_is_not_replaced(ws: dict[str, Path]) -> None:
    foreign = ws["workspace"] / "outputs/engine/test_run/shots"
    foreign.mkdir(parents=True)
    (foreign / "notes.txt").write_text("mine")
    with pytest.raises(EngineError, match="not written by the engine"):
        run(ws, config())
    assert (foreign / "notes.txt").read_text() == "mine"


def test_run_card_records_provenance(ws: dict[str, Path]) -> None:
    result = run(ws, config(stages={"shots": {"threshold": 0.6}}))
    card = json.loads((result.run_dir / RUN_FILE).read_text())
    assert card["commit"] == REVISION.commit
    assert card["engine_version"]
    assert card["schema_version"] == schema.SCHEMA_VERSION
    assert card["config"]["stages"] == {"shots": {"threshold": 0.6}}
    assert len(card["config_sha256"]) == 64
    assert card["registry"]["footage"][0]["source_id"] == "test_streams"
    assert card["commercial_status"] == registry.RESEARCH_ONLY
    assert [s["name"] for s in card["stages"]] == ["shots"]
    assert card["stages"][0]["peak_rss_mib"] > 0


def test_source_card_describes_the_video(ws: dict[str, Path]) -> None:
    result = run(ws, config(team_a="red shirts", team_b="white shirts"))
    source = json.loads((result.run_dir / SOURCE_FILE).read_text())
    assert source["path"] == VIDEO
    assert source["source_id"] == "test_streams"
    assert source["camera_type"] == "broadcast"
    size = (source["width_px"], source["height_px"], source["container_n_frames"])
    assert size == (64, 48, N_FRAMES)
    assert source["native_fps"] == pytest.approx(25.0)
    assert source["processed_fps"] == 25.0
    assert source["teams_source"] == "config"
    assert source["attack_first_half"] == "unknown"
    assert source["fingerprint"].startswith("window_1.mp4:")


def test_weights_in_use_are_recorded(ws: dict[str, Path]) -> None:
    result = run(ws, config(stages={"shots": {"detector": "x"}}), {"shots": _with_detector()})
    card = json.loads((result.run_dir / RUN_FILE).read_text())
    assert card["registry"]["weights"][0]["weights_id"] == "test_detector"


def _with_detector() -> Stage:
    return Stage(
        "shots",
        "1",
        ("shots",),
        run_shots,
        keys=frozenset({"detector"}),
        weights=lambda params: (WEIGHTS_SHA,),
    )


def test_bad_parameters_fail_before_any_stage_runs(ws: dict[str, Path]) -> None:
    def check(params: Mapping[str, Any]) -> None:
        if params.get("r", 0) < 0:
            raise ValueError("r must not be negative")

    checked = Stage(
        "possession",
        "1",
        ("possession",),
        run_possession,
        needs=("shots",),
        keys=frozenset({"r"}),
        check=check,
    )
    stages = {**STAGES, "possession": checked}
    with pytest.raises(EngineError, match="stage possession: r must not be negative"):
        run(ws, config(stages={"shots": {}, "possession": {"r": -1}}), stages)
    assert not calls


def test_unregistered_weights_are_refused(ws: dict[str, Path]) -> None:
    stage = Stage("shots", "1", ("shots",), run_shots, weights=lambda p: ("cd" * 32,))
    with pytest.raises(RegistryError, match="weights registry"):
        run(ws, config(stages={"shots": {}}), {"shots": stage})
    assert calls["shots"] == 0


def test_unregistered_video_is_refused(ws: dict[str, Path]) -> None:
    write_video(ws["videos"] / "wyscout/clip.mp4")
    with pytest.raises(RegistryError, match="no row in the footage registry"):
        run(ws, config(video="wyscout/clip.mp4"))
    assert not calls


def test_video_not_permitted_for_analysis_is_refused(ws: dict[str, Path]) -> None:
    write_registry(ws["workspace"] / registry.REGISTRY_DIR, analysis="no")
    with pytest.raises(RegistryError, match="analysis is not permitted"):
        run(ws, config())
    assert not (ws["workspace"] / "outputs").exists()


def test_missing_registry_is_refused(ws: dict[str, Path]) -> None:
    with pytest.raises(RegistryError, match="not found"):
        run(ws, config(registry_dir="elsewhere"))


def test_missing_video_is_refused(ws: dict[str, Path]) -> None:
    with pytest.raises(EngineError, match="video not found"):
        run(ws, config(video="streams/none.mp4"))


@pytest.mark.parametrize(
    ("stages", "message"),
    [
        ({"ghost": {}}, "unknown stage"),
        ({"shots": {"thresh": 1}}, "unknown parameters"),
        ({"possession": {}, "shots": {}}, "needs"),
    ],
)
def test_bad_stage_lists_are_refused(
    ws: dict[str, Path], stages: dict[str, Any], message: str
) -> None:
    with pytest.raises(EngineError, match=message):
        run(ws, config(stages=stages))
    assert not calls


def test_table_written_by_two_stages_is_refused(ws: dict[str, Path]) -> None:
    twin = Stage("twin", "1", ("shots",), run_shots)
    with pytest.raises(EngineError, match="two stages"):
        run(ws, config(stages={"shots": {}, "twin": {}}), {**STAGES, "twin": twin})


def test_stage_writing_an_unknown_table_is_refused(ws: dict[str, Path]) -> None:
    stage = Stage("events", "1", ("events",), run_shots)
    with pytest.raises(EngineError, match="unknown table"):
        run(ws, config(stages={"events": {}}), {"events": stage})


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"stages": {}}, "video is required"),
        ({"video": VIDEO, "colour": "red"}, "unknown keys"),
        ({"video": "/abs/video.mp4"}, "relative"),
        ({"video": "../video.mp4"}, "relative"),
        ({"video": VIDEO, "fps": 0}, "fps"),
        ({"video": VIDEO, "attack_first_half": "up"}, "attack_first_half"),
        ({"video": VIDEO, "stages": ["shots"]}, "stages must map"),
        ({"video": VIDEO, "stages": {"shots": [1]}}, "must be a mapping"),
    ],
)
def test_bad_configs_are_refused(raw: dict[str, Any], message: str) -> None:
    with pytest.raises(EngineError, match=message):
        EngineConfig.from_dict("bad", raw)


def test_config_keeps_stage_order() -> None:
    cfg = EngineConfig.from_dict("c", {"video": VIDEO, "stages": {"b": None, "a": {"x": 1}}})
    assert cfg.stages == (("b", {}), ("a", {"x": 1}))


# Entry point


def _env(ws: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BFCV_WORKSPACE", str(ws["workspace"]))
    monkeypatch.setenv("VIDEO_LOCAL_DIR", str(ws["videos"]))
    monkeypatch.delenv("BFCV_CONFIG_DIR", raising=False)


def _write_config(ws: dict[str, Path], body: str, name: str = "probe") -> None:
    path = ws["workspace"] / "configs" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)


def test_main_runs_a_config_without_stages(
    ws: dict[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _env(ws, monkeypatch)
    _write_config(ws, f"engine_run:\n  video: {VIDEO}\n")
    assert engine_main.main(["run", "probe"]) == 0
    run_dir = ws["workspace"] / "outputs/engine/probe"
    assert (run_dir / SOURCE_FILE).is_file()
    assert json.loads((run_dir / RUN_FILE).read_text())["stages"] == []
    assert "commercial_status: research-only" in capsys.readouterr().out


def test_main_reports_an_unknown_stage(
    ws: dict[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _env(ws, monkeypatch)
    _write_config(ws, f"engine_run:\n  video: {VIDEO}\n  stages:\n    ghost: {{}}\n")
    assert engine_main.main(["run", "probe"]) == 2
    assert "unknown stage 'ghost'" in capsys.readouterr().err


def test_main_reports_an_unregistered_video(
    ws: dict[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _env(ws, monkeypatch)
    write_video(ws["videos"] / "other/clip.mp4")
    _write_config(ws, "engine_run:\n  video: other/clip.mp4\n")
    assert engine_main.main(["run", "probe"]) == 2
    assert "footage registry" in capsys.readouterr().err


@pytest.mark.parametrize(
    "body", ["pilot_report:\n  x: 1\n", "engine_run: {video: a}\nextra: 1\n", "- a\n"]
)
def test_main_refuses_other_config_kinds(
    ws: dict[str, Path], monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    _env(ws, monkeypatch)
    _write_config(ws, body)
    with pytest.raises(EngineError, match="engine_run"):
        engine_main.load_engine_config("probe", ws["workspace"])


def test_main_reports_a_missing_config(
    ws: dict[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _env(ws, monkeypatch)
    assert engine_main.main(["run", "nothing"]) == 2
    assert "config not found" in capsys.readouterr().err


def run_ball(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
    """A stand-in for the assembly stage's ``ball``: missing on every frame of shot 0."""
    calls["ball"] += 1
    poss = run_possession(ctx)["possession"]
    n = len(poss)
    return {
        "ball": pd.DataFrame(
            {
                **{c: poss[c] for c in ("run_id", "frame", "source_frame", "t_s", "shot_id")},
                **{
                    c: [np.nan] * n
                    for c in (
                        "x_px",
                        "y_px",
                        "diameter_px",
                        "score_raw",
                        "pitch_x_m",
                        "pitch_y_m",
                        "vx_mps",
                        "vy_mps",
                        "speed_mps",
                        "size_ratio",
                    )
                },  # fmt: skip
                "ball_state": ["missing"] * n,
                "det_id": pd.array([None] * n, dtype="Int64"),
                "calib_valid": [False] * n,
                "ground_assumed": [False] * n,
                "projection_reliable": [False] * n,
            }
        )
    }


BALL_STAGE = Stage("ball_standin", "1", ("ball",), run_ball, needs=("shots",))
WITH_BALL = {**STAGES, "ball_standin": BALL_STAGE}


def test_a_run_with_possession_and_ball_writes_the_exports(ws: dict[str, Path]) -> None:
    cfg = config(stages={"shots": {}, "ball_standin": {}, "possession": {"r": 1.5}})
    result = run(ws, cfg, WITH_BALL)
    card = json.loads((result.run_dir / RUN_FILE).read_text())
    assert card["exports"]["export_version"] == exports.EXPORT_VERSION
    assert card["exports"]["schema_version"] == schema.SCHEMA_VERSION
    assert set(card["exports"]["files"]) == set(exports.FILES)
    for name, sha in card["exports"]["files"].items():
        assert hashlib.sha256((result.run_dir / name).read_bytes()).hexdigest() == sha
    for name in exports.FILES:
        assert (result.run_dir / name).is_file()
    stats = json.loads((result.run_dir / exports.STATS_FILE).read_text())
    assert stats["thresholds"] == {"r": 1.5}
    assert stats["possession_stage_key"] == card["stages"][2]["key"]
    assert stats["commercial_status"] == card["commercial_status"]
    assert stats["derived_s"]["source"] == pytest.approx(N_FRAMES / 25)
    spans = exports.read_spans(result.run_dir / exports.SPANS_FILE)
    assert spans["n_frames"].sum() == N_FRAMES


def test_a_run_without_ball_writes_no_exports_and_removes_old_ones(
    ws: dict[str, Path],
) -> None:
    cfg = config(stages={"shots": {}, "ball_standin": {}, "possession": {}})
    first = run(ws, cfg, WITH_BALL)
    assert (first.run_dir / exports.STATS_FILE).is_file()
    result = run(ws, config(), WITH_BALL)
    card = json.loads((result.run_dir / RUN_FILE).read_text())
    assert card["exports"] == {}
    assert not any((result.run_dir / name).exists() for name in exports.FILES)


def test_uncached_stages_says_what_a_run_would_compute_and_runs_nothing(
    ws: dict[str, Path],
) -> None:
    def todo(cfg: EngineConfig, stages: Mapping[str, Stage] = STAGES) -> list[str]:
        return uncached_stages(cfg, ws["workspace"], ws["videos"], stages)

    assert todo(config()) == ["shots", "possession"]
    run(ws, config())
    assert todo(config()) == []
    assert todo(config(stages={"shots": {}, "possession": {"r": 2.0}})) == ["possession"]
    # A key upstream changes every key below it.
    assert todo(config(stages={"shots": {"threshold": 0.7}, "possession": {}})) == [
        "shots",
        "possession",
    ]
    newer = {**STAGES, "shots": replace(SHOTS, version="2")}
    assert todo(config(), newer) == ["shots", "possession"]
    (ws["workspace"] / "outputs/engine/test_run/shots/shots.parquet").unlink()
    assert todo(config()) == ["shots"]
    assert calls == {"shots": 1, "possession": 1}
    write_video(ws["videos"] / VIDEO, N_FRAMES + 1)
    assert todo(config()) == ["shots", "possession"]
