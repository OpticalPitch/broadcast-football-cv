"""L1/A6, T3: the detector backend of a pipeline config, and the stages it builds."""

import dataclasses
import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml
from fake_rfdetr import FakeRfDetr
from test_pipeline import HEIGHT, WIDTH, _make_clip

from bfcv import pipeline
from bfcv import research_cli as cli
from bfcv.detection_rfdetr import RFDetrWeights
from bfcv.pipeline import PipelineConfig, build_stages, load_config, run_clip
from bfcv.team import HsvKMeansTeamAssigner
from bfcv.tracking import ByteTrackTracker, UntrackedDetector

REPO_ROOT = Path(__file__).resolve().parents[1]


def _raw(name: str) -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())


def test_a_config_without_a_detector_section_is_the_ultralytics_path() -> None:
    for name in ("thesis_baseline", "pipeline_team_colour"):
        cfg = load_config(REPO_ROOT / "configs" / f"{name}.yaml")
        assert cfg.detector is None
        assert cfg.weights is not None and cfg.player_tracker is not None


def test_the_l1_config_is_pipeline_team_colour_with_another_detector() -> None:
    base, l1 = _raw("pipeline_team_colour"), _raw("pipeline_rfdetr_coco")
    changed = {k for k in base.keys() | l1.keys() if base.get(k) != l1.get(k)}
    assert changed == {"weights", "player_tracker", "ball_detector", "detector", "outputs"}
    assert "weights" not in l1
    # The ball stage keeps its window, margin and per-action gates; only the detector
    # arguments go.
    same = ("classes", "max_frame", "pitch_margin_m", "by_action")
    assert {k: l1["ball_detector"][k] for k in same} == {k: base["ball_detector"][k] for k in same}
    assert set(l1["ball_detector"]) == {*same, "conf"}
    assert l1["player_tracker"]["classes"] == base["player_tracker"]["classes"]


def test_the_l1_config_loads_with_its_backend() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "pipeline_rfdetr_coco.yaml")
    backend = cfg.detector
    assert backend is not None and backend.backend == "rfdetr"
    assert cfg.weights is None and cfg.player_tracker is None and cfg.ball_tracker is None
    assert backend.weights.file == "rf-detr-medium.pth"
    # COCO ids: person is the player class, sports ball the ball class; no referee class.
    assert backend.player.class_map == {1: cfg.player_class, 37: 1}
    assert backend.player.classes == (cfg.player_class, cfg.referee_class)
    assert backend.ball.classes == (1,)
    assert backend.device == "cpu" and backend.resolution is None
    assert cfg.ball_detector is not None and cfg.ball_detector.predict is None
    # A track starts from the detector's own threshold, or players under 0.7 get no id.
    assert backend.tracker.track_activation_threshold == backend.player.threshold


S2_WEIGHTS_SHA256 = "b2cac9dde995d35d28eec432bf0e826b4b64886fb298af30c1a6be3281f9937b"


def test_the_s1_config_of_set_2_is_l1_at_the_training_resolution_of_s2() -> None:
    """R2 (A6, PR 6): S1 runs at the input resolution of S2, 1120 px since the 1120 px run
    was taken at PR 5 (2026-11-23); `pipeline_rfdetr_coco` stays at the checkpoint's own."""
    l1, s1 = _raw("pipeline_rfdetr_coco"), _raw("pipeline_rfdetr_coco_1120")
    changed = {k for k in l1.keys() | s1.keys() if l1.get(k) != s1.get(k)}
    assert changed == {"detector", "outputs"}
    keys = l1["detector"].keys() | s1["detector"].keys()
    assert {k for k in keys if l1["detector"].get(k) != s1["detector"].get(k)} == {"resolution"}
    assert all(v.startswith("outputs/pipeline_rfdetr_coco_1120/") for v in s1["outputs"].values())
    cfg = load_config(REPO_ROOT / "configs" / "pipeline_rfdetr_coco_1120.yaml")
    assert cfg.detector is not None and cfg.detector.resolution == 1120
    assert (
        load_config(REPO_ROOT / "configs" / "pipeline_rfdetr_coco.yaml").detector.resolution is None
    )


def test_the_s2_config_of_set_2_is_s1_with_the_fine_tuned_weights() -> None:
    """R2 (A6, PR 6): S1 and S2 share size, input resolution and tracker settings, so
    `pipeline_rfdetr_s2` differs from `pipeline_rfdetr_coco_1120` only in its detector
    weights, class map, merge, the comment on the player classes and its outputs."""
    s1, s2 = _raw("pipeline_rfdetr_coco_1120"), _raw("pipeline_rfdetr_s2")
    changed = {k for k in s1.keys() | s2.keys() if s1.get(k) != s2.get(k)}
    assert changed == {"detector", "outputs"}
    keys = s1["detector"].keys() | s2["detector"].keys()
    moved = {k for k in keys if s1["detector"].get(k) != s2["detector"].get(k)}
    assert moved == {"weights", "class_map", "agnostic_nms_iou"}
    assert s2["detector"]["tracker"] == s1["detector"]["tracker"]
    assert all(v.startswith("outputs/pipeline_rfdetr_s2/") for v in s2["outputs"].values())
    cfg = load_config(REPO_ROOT / "configs" / "pipeline_rfdetr_s2.yaml")
    backend = cfg.detector
    assert backend is not None and backend.weights.file == "a6_train_rfdetr_medium_1120.pth"
    # 0-based ids of the fine-tuned checkpoint: goalkeeper into player, ball, referee.
    assert backend.player.class_map == {0: 0, 1: 0, 2: 2, 3: 1}
    assert backend.player.classes == (cfg.player_class, cfg.referee_class)
    assert backend.ball.classes == (1,)
    # checkpoint_best_total.pth of the run taken at PR 5, pinned 2026-11-23.
    assert backend.weights.sha256 == S2_WEIGHTS_SHA256 and backend.resolution == 1120
    # Owner decision of 2026-11-22, the same in S2 of detector_round_r2; the ball line merges
    # nothing.
    assert backend.player.agnostic_nms_iou == 0.7 and backend.ball.agnostic_nms_iou is None


def test_the_backend_section_is_checked() -> None:
    raw = _raw("pipeline_rfdetr_coco")
    bad = {**raw, "detector": {**raw["detector"], "backend": "dfine"}}
    with pytest.raises(ValueError, match="detector.backend"):
        PipelineConfig.from_dict("x", bad)
    thesis = _raw("thesis_baseline")
    with pytest.raises(ValueError, match="ball_detector"):
        PipelineConfig.from_dict("x", {**thesis, "detector": raw["detector"]})
    bad = {**raw, "player_tracker": {"classes": [0], "conf": 0.5}}
    with pytest.raises(ValueError, match="player_tracker.classes"):
        PipelineConfig.from_dict("x", bad)


@pytest.fixture
def rfdetr_stages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Weights on disk, a fake model in place of the real one, and no embedding model."""
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "rf-detr-medium.pth").write_bytes(b"not a model")
    monkeypatch.setenv("RFDETR_WEIGHTS_DIR", str(weights))
    loaded: list[Any] = []

    def fake_load(path: Path, device: str, resolution: int | None) -> FakeRfDetr:
        loaded.append((path, device, resolution))
        return FakeRfDetr(11, WIDTH, HEIGHT)

    monkeypatch.setattr(pipeline, "load_rfdetr", fake_load)
    monkeypatch.setattr(
        pipeline, "team_assigner", lambda cfg, local_files_only: HsvKMeansTeamAssigner(cfg)
    )
    return loaded


def _config(tmp_path: Path, cache_dir: Path, pinned: bool = True) -> PipelineConfig:
    cfg = load_config(REPO_ROOT / "configs" / "pipeline_rfdetr_coco.yaml")
    assert cfg.detector is not None
    sha = hashlib.sha256(b"not a model").hexdigest() if pinned else None
    backend = dataclasses.replace(cfg.detector, weights=RFDetrWeights("rf-detr-medium.pth", sha))
    thesis = load_config(REPO_ROOT / "configs" / "thesis_baseline.yaml")
    return dataclasses.replace(
        cfg,
        detector=backend,
        team=thesis.team,
        homographies=(cache_dir / "homographies_tvcalib.parquet").relative_to(tmp_path),
    )


def test_build_stages_wires_the_backend(tmp_path: Path, rfdetr_stages: list[Any]) -> None:
    clip, cache_dir = _make_clip(tmp_path, 20, seed=4)
    stages = build_stages(_config(tmp_path, cache_dir), tmp_path)
    assert isinstance(stages.player, ByteTrackTracker)
    assert set(stages.ball) == {"Corner", "Direct free-kick"}
    assert all(isinstance(s.detector, UntrackedDetector) for s in stages.ball.values())
    # One model for players and ball, loaded from the pinned local file.
    assert len(rfdetr_stages) == 1
    path, device, resolution = rfdetr_stages[0]
    assert path.name == "rf-detr-medium.pth" and device == "cpu" and resolution is None


def test_weights_that_are_not_pinned_are_refused(tmp_path: Path, rfdetr_stages: list[Any]) -> None:
    clip, cache_dir = _make_clip(tmp_path, 20, seed=4)
    with pytest.raises(ValueError, match="not pinned"):
        build_stages(_config(tmp_path, cache_dir, pinned=False), tmp_path)
    assert rfdetr_stages == []
    cfg = load_config(REPO_ROOT / "configs" / "pipeline_rfdetr_coco.yaml")
    # The config of the repo is pinned since 2026-11-16.
    assert cfg.detector is not None and cfg.detector.weights.sha256 == (
        "749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8"
    )


def test_bfcv_run_says_what_the_backend_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "l1.yaml").write_text(
        (REPO_ROOT / "configs" / "pipeline_rfdetr_coco.yaml").read_text()
    )
    weights = tmp_path / "weights"
    weights.mkdir()
    (tmp_path / "gamestate-2024").mkdir()
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setenv("SOCCERNET_LOCAL_DIR", str(tmp_path))
    monkeypatch.delenv("RFDETR_WEIGHTS_DIR", raising=False)
    assert cli.main(["run", "l1"]) == 1
    assert "RFDETR_WEIGHTS_DIR is not set" in capsys.readouterr().err
    monkeypatch.setenv("RFDETR_WEIGHTS_DIR", str(weights))
    assert cli.main(["run", "l1"]) == 1
    assert "download the file once by hand" in capsys.readouterr().err
    # A file that is not the pinned one: the run names both checksums.
    (weights / "rf-detr-medium.pth").write_bytes(b"not a model")
    found = hashlib.sha256(b"not a model").hexdigest()
    assert cli.main(["run", "l1"]) == 1
    err = capsys.readouterr().err
    assert "another checksum than the config pins" in err and found in err
    # A config that pins none: the run prints the checksum of the file, to pin.
    raw = yaml.safe_load((tmp_path / "configs" / "l1.yaml").read_text())
    raw["detector"]["weights"]["sha256"] = None
    (tmp_path / "configs" / "l1.yaml").write_text(yaml.safe_dump(raw))
    assert cli.main(["run", "l1"]) == 1
    err = capsys.readouterr().err
    assert "not pinned" in err and found in err


def test_a_clip_runs_through_the_backend(tmp_path: Path, rfdetr_stages: list[Any]) -> None:
    pytest.importorskip("trackers")
    clip, cache_dir = _make_clip(tmp_path, 30, seed=4)
    cfg = _config(tmp_path, cache_dir)
    first = run_clip(clip, build_stages(cfg, tmp_path), cfg)
    assert first.skip_reason is None and len(first.detections) > 0
    assert set(first.detections["is_referee"]) == {False}  # COCO weights know no referee
    assert (first.detections["track_id"] >= 0).all()
    # The rest frame is there: the tracker is primed, so frame 1 has ids and teams.
    assert 1 in set(first.detections["frame_idx"])
    # The same boxes give the same tables: no random part in detector adapter or tracker.
    second = run_clip(clip, build_stages(cfg, tmp_path), cfg)
    assert first.detections.equals(second.detections)


def test_build_stages_sets_the_thread_count_of_the_backend(
    tmp_path: Path, rfdetr_stages: list[Any]
) -> None:
    import torch

    clip, cache_dir = _make_clip(tmp_path, 20, seed=4)
    cfg = dataclasses.replace(_config(tmp_path, cache_dir), num_threads=2)
    build_stages(cfg, tmp_path)
    assert torch.get_num_threads() == 2
