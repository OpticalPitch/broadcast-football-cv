"""E1 task 5, part 1: every run kind of E1's chain runs on the clips of a clip table,
which have no label file and are not in the SoccerNet cohort."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from test_e1_boxes import N_FRAMES, PIECES, _match

from bfcv import research_cli as cli
from bfcv.match import setpiece_clips
from bfcv.touch.ball_boxes import save_ball_boxes
from bfcv.touch.ball_track import TRACK_COLUMNS
from bfcv.touch.config import (
    AttributionRunConfig,
    BallTrackRunConfig,
    CameraMotionRunConfig,
    ClassifierRunConfig,
    FirstContactRunConfig,
    PassReceptionRunConfig,
    PoseRunConfig,
    PressureRunConfig,
    RestKickRunConfig,
    WindowCalibRunConfig,
    WindowTeamsRunConfig,
)
from bfcv.touch.player_boxes import PLAYER_BOX_COLUMNS
from bfcv.touch.window_teams import TEAM_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]
APPLY = {"trained_model": {"apply": "weights/touch/m"}}

# Each run kind of E1's chain with the config of the chain E1 runs (ND fourth arm).
CHAIN = [
    ("touch_camera_motion", CameraMotionRunConfig, {}),
    ("touch_ball_track_stab", BallTrackRunConfig, {}),
    ("touch_rfdetr_soccanaball_rfkpose_pose_trackball", PoseRunConfig, {}),
    ("touch_rfdetr_soccanaball_rfkpose_classifier_trackball", ClassifierRunConfig, APPLY),
    ("touch_rfdetr_soccanaball_rfkpose_classifier_trackball_kick", RestKickRunConfig, {}),
    ("touch_rfdetr_soccanaball_rfkpose_attr_trackball", AttributionRunConfig, APPLY),
    ("touch_rfdetr_window_teams", WindowTeamsRunConfig, {}),
    ("touch_soccana_window_calib", WindowCalibRunConfig, {}),
    ("touch_rfdetr_soccanaball_rfkpose_app_first_contact", FirstContactRunConfig, {}),
    ("touch_rfdetr_soccanaball_rfkpose_app_pass_reception", PassReceptionRunConfig, {}),
    ("touch_rfdetr_soccanaball_rfkpose_app_pressure", PressureRunConfig, {}),
]


def _raw(name: str) -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())


def _on_match(raw: dict[str, Any], cohort: dict[str, Any]) -> dict[str, Any]:
    raw = raw | {"cohort": cohort}
    raw["touch_labels"] = raw["touch_labels"] | {"windows": "out/e1/windows.csv"}
    if "classifier" in raw:
        raw["classifier"] = raw["classifier"] | {"diagnostics": []}
    return raw


@pytest.fixture
def match_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    def refuse(*args: Any) -> Any:
        raise AssertionError("an E1 run must not read SoccerNet or a label file")

    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", refuse)
    monkeypatch.setattr(cli, "discover_setpiece_clips", refuse)
    monkeypatch.setattr(cli, "load_labels", refuse)
    return _match(tmp_path)


@pytest.mark.parametrize(("name", "kind", "extra"), CHAIN, ids=[c[0] for c in CHAIN])
def test_each_run_kind_of_the_chain_takes_the_clips_of_the_table(
    match_repo: dict[str, Any], name: str, kind: type, extra: dict[str, Any]
) -> None:
    cfg = kind.from_dict(name, _on_match(_raw(name), match_repo) | extra)
    assert cfg.clip_table is not None
    windows = cli.load_windows(cli.WORKSPACE / cfg.windows)
    clips = cli._cohort_clips(cfg, windows)
    assert clips is not None and [c.clip_id for c in clips] == ["m1-sp01", "m1-sp02"]
    assert all(cli._clip_labels(cfg, c)["annotations"] == [] for c in clips)


@pytest.mark.parametrize(
    ("name", "kind", "extra", "reads"),
    [
        ("touch_classifier_gtball", ClassifierRunConfig, {}, "the ground-truth ball"),
        ("touch_pose_gtball", PoseRunConfig, {}, "the ground-truth ball"),
        (
            "touch_rfdetr_soccanaball_rfkpose_classifier_trackball",
            ClassifierRunConfig,
            {},
            "the touch labels to train on",
        ),
        (
            "touch_rfdetr_soccanaball_rfkpose_attr_trackball",
            AttributionRunConfig,
            {},
            "the touch labels to train on",
        ),
        ("touch_app_first_contact_trackball_stacked", FirstContactRunConfig, {}, "player boxes"),
    ],
)
def test_a_config_that_reads_the_labels_is_refused_on_a_clip_table(
    match_repo: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    name: str,
    kind: type,
    extra: dict[str, Any],
    reads: str,
) -> None:
    cfg = kind.from_dict(name, _on_match(_raw(name), match_repo) | extra)
    assert cli._cohort_clips(cfg, cli.load_windows(cli.WORKSPACE / cfg.windows)) is None
    err = capsys.readouterr().err
    assert "a clip table has no labels" in err and reads in err


def test_the_ball_track_runs_on_a_match_and_is_not_scored(
    match_repo: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _on_match(_raw("touch_ball_track_stab"), match_repo)
    raw["paths"] = {}  # no camera motion
    raw["ball_boxes"] |= {"dir": "out/e1/ball"}
    raw["outputs"] = {"ball_track": "out/e1/ball_track.parquet"}
    for clip_id, n in N_FRAMES.items():
        frames = np.arange(1, min(n, 10) + 1)
        xy = np.stack([100.0 + 3 * frames, np.full(len(frames), 200.0)], axis=1)
        save_ball_boxes(
            tmp_path / "out" / "e1" / "ball" / f"{clip_id}__tiles2x.npz",
            {
                "run_frames": frames,
                "load_s": np.zeros(len(frames)),
                "detect_s": np.zeros(len(frames)),
                "det_frame": frames,
                "det_bbox": np.concatenate([xy - 5, xy + 5], axis=1),
                "det_score": np.full(len(frames), 0.9),
                "det_class": np.ones(len(frames), dtype=np.int64),
            },
        )
    cfg = BallTrackRunConfig.from_dict("e1_ball_track", raw)
    assert cli._run_ball_track(cfg) == 0
    assert "clips without labels: the track is not scored" in capsys.readouterr().out
    track = pd.read_parquet(tmp_path / "out" / "e1" / "ball_track.parquet")
    assert list(track.columns) == TRACK_COLUMNS
    assert sorted(track["clip_id"].unique()) == ["m1-sp01", "m1-sp02"]
    assert track["observed"].sum() > 0


def test_the_teams_run_on_a_match_without_ground_truth_pairs(
    match_repo: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rows = [
        {"split": "video", "clip_id": c.clip_id, "action_class": c.action_class,
         "frame_idx": f, "track_id": t, "x1_px": 10.0 * t, "y1_px": 20.0, "x2_px": 10.0 * t + 8,
         "y2_px": 60.0, "conf": 0.9}
        for c in setpiece_clips(PIECES, Path("m"), 25.0)
        for f in range(1, 4)
        for t in (1, 2, 3, 4)
    ]  # fmt: skip
    (tmp_path / "out" / "e1" / "boxes.parquet").parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows)[PLAYER_BOX_COLUMNS].to_parquet(tmp_path / "out" / "e1" / "boxes.parquet")
    monkeypatch.setattr(cli, "team_assigner", lambda team, local_files_only: object())
    monkeypatch.setattr(
        cli,
        "assign_window_teams",
        lambda rows, assigner, images: np.where(rows["track_id"] % 2 == 0, 0, 1),
    )
    raw = _on_match(_raw("touch_rfdetr_window_teams"), match_repo)
    raw["paths"] = raw["paths"] | {
        "player_boxes": "out/e1/boxes.parquet",
        "pairs": "out/e1/no_pairs.parquet",  # not there, and not read
    }
    raw["score"] = raw["score"] | {"results_dir": "out/e1/eval"}
    raw["outputs"] = {
        "parts_dir": "out/e1/teams/parts",
        "player_teams": "out/e1/teams/player_teams.parquet",
    }
    cfg = WindowTeamsRunConfig.from_dict("e1_teams", raw)
    assert cli._run_window_teams(cfg) == 0, capsys.readouterr().err
    teams = pd.read_parquet(tmp_path / "out" / "e1" / "teams" / "player_teams.parquet")
    assert list(teams.columns) == TEAM_COLUMNS and len(teams) == len(rows)
    assert teams["gt_side"].isna().all() and (teams["gt_track_id"] == -1).all()
    assert set(teams["team"]) == {0, 1}
