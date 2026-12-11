import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import pipeline
from bfcv import research_cli as cli
from bfcv.click import ClickSession
from bfcv.eval.clip_level import METRICS
from bfcv.eval.gt_homography import GT_H_COLUMNS
from bfcv.eval.results import RESULT_COLUMNS, Revision, machine_id, write_run_card
from bfcv.io import BallClick, ClipInfo
from bfcv.pipeline import BALL_TRACK_COLUMNS, ClipRun
from bfcv.research_cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]
SHA = "fedcba9876543210fedcba9876543210fedcba98"


def test_render_takes_report_configs_only(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["render", "thesis_baseline"]) == 1
    assert (
        "bfcv render: thesis_baseline is not a pilot_report or panorama_demo config"
        in capsys.readouterr().err
    )
    assert main(["render", "no_such_config"]) == 1
    assert "config not found" in capsys.readouterr().err


def test_missing_config_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["run"])
    assert exc.value.code == 2


def test_unknown_command_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["train", "baseline"])
    assert exc.value.code == 2


def _pc(clip_ids: list[str], value: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"split": "train", "clip_id": c, "frame_idx": 1, "action_class": "Corner"}
            | dict.fromkeys(METRICS, value + i)
            for i, c in enumerate(clip_ids)
        ]
    )


@pytest.fixture
def fake_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root with a small config and synthetic inputs, commit hash patched."""
    with open(REPO_ROOT / "configs" / "thesis_baseline.yaml") as f:
        config = yaml.safe_load(f)
    data = tmp_path / "in"
    data.mkdir()
    config["outputs"] = {k: f"in/{k}.parquet" for k in config["outputs"]}
    scalars = {"match_gate_m": 5.0, "ball_off_m": 5.0, "ranking": config["eval"]["ranking"]}
    config["eval"] = {k: f"in/{k}.parquet" for k in config["eval"] if k not in scalars} | {
        "results_dir": "out",
        **scalars,
    }
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "tiny.yaml").write_text(yaml.safe_dump(config))

    det = pd.DataFrame(
        [
            {
                "split": "train",
                "clip_id": c,
                "action_class": "Corner",
                "frame_idx": 1,
                "x_m": x + 3 * i,
                "y_m": 30.0,
                "team_kmeans": t,
                "is_referee": False,
                # Pixels equal metres under the identity GT homography below.
                "x1_px": x + 3 * i - 1.0,
                "x2_px": x + 3 * i + 1.0,
                "y2_px": 30.0,
            }
            for i, c in enumerate(["a", "b", "c"])
            for x, t in [(80.0, 0), (95.0, 1)]
        ]
    )
    det.to_parquet(data / "detections.parquet")
    # GT sees the same players with the teams swapped.
    det.assign(team=det["team_kmeans"].map({0: "right", 1: "left"}))[
        ["split", "clip_id", "frame_idx", "x_m", "y_m", "team"]
    ].to_parquet(data / "gt_detections.parquet")
    pd.DataFrame(
        [["train", c, 1, *np.eye(3).ravel()] for c in ["a", "b", "c"]],
        columns=["split", "clip_id", "frame_idx", *GT_H_COLUMNS],
    ).to_parquet(data / "gt_homographies.parquet")
    pd.DataFrame(
        {"split": ["train"] * 2, "clip_id": ["a", "b"], "x_pitch": [90.0] * 2, "y_pitch": 34.0}
    ).to_parquet(data / "ball_positions.parquet")
    _pc(["a", "b"], 0.3).to_parquet(data / "pitch_control.parquet")
    _pc(["a", "b", "c"], 0.1).to_parquet(data / "gt_pitch_control.parquet")
    pd.DataFrame(
        {"split": ["train"] * 3, "clip_id": ["a", "b", "c"], "frame_idx": [1, 1, 1]}
        | {"ball_x_m": [100.0] * 3, "ball_y_m": [34.0] * 3}
    ).to_parquet(data / "gt_ball.parquet")
    pd.DataFrame({"split": ["train"] * 4, "clip_id": ["a", "b", "c", "d"]}).to_parquet(
        data / "cohort.parquet"
    )

    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "git_revision", lambda _: Revision(SHA, dirty=False))
    return tmp_path


def test_eval_writes_one_results_table(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["eval", "tiny"]) == 0
    path = fake_repo / "out" / f"tiny__{SHA[:12]}.parquet"
    assert str(path) in capsys.readouterr().out

    df = pd.read_parquet(path)
    assert list(df.columns) == RESULT_COLUMNS
    assert set(df["config"]) == {"tiny"} and set(df["commit"]) == {SHA}
    values = df.set_index(["check", "variant", "metric"])["value"]
    assert values["pc_in_box_bias", "pipeline", "pc_in_box"] == pytest.approx(0.2)
    assert values["ball_coverage", "pipeline", "autonomous_coverage"] == pytest.approx(0.5)
    # Both pipeline balls sit 10 m from the GT ball.
    assert values["ball_coverage", "pipeline", "n_paired"] == 2
    assert values["ball_coverage", "pipeline", "median_error_m"] == pytest.approx(10.0)
    assert values["ball_coverage", "pipeline", "n_off_5m"] == 2
    # GT ball substitution is scored on the pipeline's clips only.
    assert values["gt_substitution", "gt_ball", "n_clips"] == 2
    assert values["gt_substitution", "gt_teams", "n_clips"] == 2
    assert values["gt_substitution", "gt_teams", "match_rate_pipe"] == 1.0
    assert values["gt_substitution", "gt_teams", "median_match_m"] == 0.0
    assert values["gt_substitution", "gt_positions", "n_clips"] == 2
    assert values["gt_substitution", "gt_positions", "match_rate_gt"] == 1.0
    assert values["gt_substitution", "gt_homography", "n_clips"] == 2
    variants = set(df.loc[df["check"] == "pc_in_box_bias", "variant"])
    assert variants == {"pipeline", "gt_ball", "gt_teams", "gt_positions", "gt_homography"}
    # Two clips are fewer than a set of 10: the ranking test only reports the count.
    assert values["ranking_sets", "all", "pc_in_box/n_clips"] == 2
    assert ("ranking_sets", "all", "pc_in_box/passed") not in values
    assert set(df["check"]) == {
        "pc_in_box_bias",
        "clip_mae",
        "spearman",
        "ball_coverage",
        "gt_substitution",
        "ranking_sets",
    }


def test_eval_without_ball_track_writes_no_track_rows(fake_repo: Path) -> None:
    assert main(["eval", "tiny"]) == 0
    df = pd.read_parquet(fake_repo / "out" / f"tiny__{SHA[:12]}.parquet")
    assert not df["metric"].str.startswith("track_").any()
    assert "fallback_n_paired" not in set(df["metric"])  # no autonomous column


def test_eval_scores_the_ball_track(fake_repo: Path) -> None:
    path = fake_repo / "configs" / "tiny.yaml"
    config = yaml.safe_load(path.read_text())
    config["outputs"]["ball_track"] = "in/ball_track.parquet"
    path.write_text(yaml.safe_dump(config))
    pd.DataFrame(  # a: 3 m off the GT ball, b: lost, c: 8 m off
        {
            "split": ["train"] * 3,
            "clip_id": ["a", "b", "c"],
            "frame_idx": [1, 1, 1],
            "x_m": [97.0, float("nan"), 92.0],
            "y_m": [34.0, float("nan"), 34.0],
            "ball_lost": [False, True, False],
        }
    ).to_parquet(fake_repo / "in" / "ball_track.parquet")

    assert main(["eval", "tiny"]) == 0
    df = pd.read_parquet(fake_repo / "out" / f"tiny__{SHA[:12]}.parquet")
    values = df.set_index(["check", "variant", "metric"])["value"]
    assert values["ball_coverage", "pipeline", "track_n_gt_frames"] == 3
    assert values["ball_coverage", "pipeline", "track_frame_coverage"] == pytest.approx(2 / 3)
    assert values["ball_coverage", "pipeline", "track_median_error_m"] == pytest.approx(5.5)
    assert values["ball_coverage", "pipeline", "track_n_off_5m"] == 1


def test_eval_missing_config_returns_1(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["eval", "nope"]) == 1
    assert "nope.yaml" in capsys.readouterr().err


def test_eval_missing_input_returns_1(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (fake_repo / "in" / "gt_ball.parquet").unlink()
    assert main(["eval", "tiny"]) == 1
    assert "gt_ball.parquet" in capsys.readouterr().err


def _fake_clip_run(clip: ClipInfo, stages: object, cfg: object) -> ClipRun:
    if clip.clip_id == "SNGS-2":
        return ClipRun(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), "labels: broken")
    key = {"split": clip.split, "clip_id": clip.clip_id, "frame_idx": 1}
    return ClipRun(
        pd.DataFrame([key | {"x_m": 1.0}]),
        pd.DataFrame([{"split": clip.split, "clip_id": clip.clip_id, "x_pitch": 50.0}]),
        pd.DataFrame([key | {"pc_mean": 0.5}]),
        None,
    )


@pytest.fixture
def run_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root with a config writing under out/, stages and clips faked."""
    with open(REPO_ROOT / "configs" / "thesis_baseline.yaml") as f:
        config = yaml.safe_load(f)
    config["outputs"] = {k: f"out/tiny/{k}.parquet" for k in config["outputs"]}
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "tiny.yaml").write_text(yaml.safe_dump(config))
    config["outputs"]["pitch_control"] = "data/golden/pitch_control.parquet"
    (tmp_path / "configs" / "golden.yaml").write_text(yaml.safe_dump(config))

    clips = [ClipInfo("train", f"SNGS-{i}", tmp_path / f"SNGS-{i}", "Corner", 375) for i in (1, 2)]
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env_file: tmp_path)
    monkeypatch.setattr(cli, "build_stages", lambda cfg, root: None)
    monkeypatch.setattr(cli, "discover_setpiece_clips", lambda root, splits, actions: clips)
    monkeypatch.setattr(pipeline, "run_clip", _fake_clip_run)
    monkeypatch.setattr(cli, "git_revision", lambda _: Revision(SHA, dirty=False))
    return tmp_path


def test_run_writes_the_three_outputs(run_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "tiny"]) == 0
    out = run_repo / "out" / "tiny"
    assert list(pd.read_parquet(out / "detections.parquet")["clip_id"]) == ["SNGS-1"]
    assert list(pd.read_parquet(out / "ball_positions.parquet")["clip_id"]) == ["SNGS-1"]
    assert list(pd.read_parquet(out / "pitch_control.parquet")["clip_id"]) == ["SNGS-1"]
    printed = capsys.readouterr().out
    assert "SNGS-2: skipped: labels: broken" in printed
    assert "skipped 1 clips" in printed
    # The run card: what the tables were made on (owner decision 2026-11-21).
    card = json.loads((out / "run.json").read_text())
    assert card["commit"] == SHA and card["num_threads"] == 8 and card["machine"]


def test_run_writes_the_ball_track_when_configured(
    run_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = run_repo / "configs" / "tiny.yaml"
    config = yaml.safe_load(path.read_text())
    config["outputs"]["ball_track"] = "out/tiny/ball_track.parquet"
    path.write_text(yaml.safe_dump(config))
    assert main(["run", "tiny"]) == 0
    track = pd.read_parquet(run_repo / "out" / "tiny" / "ball_track.parquet")
    assert list(track.columns) == BALL_TRACK_COLUMNS and track.empty
    assert "ball track 0 rows" in capsys.readouterr().out


def test_run_refuses_to_write_into_goldens(
    run_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["run", "golden"]) == 1
    assert "data/golden" in capsys.readouterr().err
    assert not (run_repo / "data").exists()


def test_run_without_soccernet_data_returns_1(
    run_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def missing(env_file: Path) -> Path:
        raise RuntimeError("SOCCERNET_LOCAL_DIR is not set; add it to .env")

    monkeypatch.setattr(cli, "gsr_root", missing)
    assert main(["run", "tiny"]) == 1
    assert "SOCCERNET_LOCAL_DIR" in capsys.readouterr().err


def test_run_missing_config_returns_1(run_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "nope"]) == 1
    assert "nope.yaml" in capsys.readouterr().err


H_COLUMNS = ["h00", "h01", "h02", "h10", "h11", "h12", "h20", "h21", "h22"]


@pytest.fixture
def click_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root with the fallback config, an identity homography cache, clips faked."""
    with open(REPO_ROOT / "configs" / "pipeline_ball_click_fallback.yaml") as f:
        config = yaml.safe_load(f)
    config["paths"]["homographies"] = "cache/homographies.parquet"
    config["ball_fallback"]["clicks"] = "clicks/ball_clicks.csv"
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "fb.yaml").write_text(yaml.safe_dump(config))
    del config["ball_fallback"]
    (tmp_path / "configs" / "nofb.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "cache").mkdir()
    pd.DataFrame(
        [
            {"split": "train", "clip_id": "SNGS-1", "frame_idx": f}
            | dict(zip(H_COLUMNS, np.eye(3).ravel(), strict=True))
            for f in (1, 2, 3)
        ]
    ).to_parquet(tmp_path / "cache" / "homographies.parquet")

    clips = [ClipInfo("train", "SNGS-1", tmp_path / "SNGS-1", "Corner", 375)]
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env_file: tmp_path)
    monkeypatch.setattr(cli, "discover_setpiece_clips", lambda root, splits, actions: clips)
    return tmp_path


def test_click_saves_the_analyst_click(
    click_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = {}

    def fake_window(session: ClickSession, load: object) -> BallClick | None:
        seen["frame"] = session.frame_idx
        session.step(1)
        session.click(30.0, 20.0, scale=0.5)
        return session.result()

    monkeypatch.setattr(cli, "run_click_window", fake_window)
    assert main(["click", "fb", "SNGS-1", "--frame", "2"]) == 0
    assert seen["frame"] == 2
    saved = pd.read_csv(click_repo / "clicks" / "ball_clicks.csv")
    assert saved.to_dict("records") == [
        {"split": "train", "clip_id": "SNGS-1", "frame_idx": 3, "x_px": 60.0, "y_px": 40.0}
    ]
    # The cache stores centred TVCalib homographies; pitch metres start at the corner.
    assert "pitch (112.5, 74.0) m" in capsys.readouterr().out


def test_click_quit_saves_nothing(click_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "run_click_window", lambda session, load: None)
    assert main(["click", "fb", "SNGS-1"]) == 0
    assert not (click_repo / "clicks" / "ball_clicks.csv").exists()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["click", "nofb", "SNGS-1"], "no ball_fallback section"),
        (["click", "fb", "SNGS-9"], "not a clip of the fb cohort"),
    ],
)
def test_click_errors(
    click_repo: Path, capsys: pytest.CaptureFixture[str], args: list[str], message: str
) -> None:
    assert main(args) == 1
    assert message in capsys.readouterr().err


def test_eval_scores_fallback_balls(fake_repo: Path) -> None:
    balls = pd.DataFrame(
        {"split": ["train"] * 2, "clip_id": ["a", "b"], "x_pitch": [90.0, 98.0], "y_pitch": 34.0}
        | {"autonomous": [True, False]}
    )
    balls.to_parquet(fake_repo / "in" / "ball_positions.parquet")
    assert main(["eval", "tiny"]) == 0
    df = pd.read_parquet(fake_repo / "out" / f"tiny__{SHA[:12]}.parquet")
    values = df.set_index(["check", "variant", "metric"])["value"]
    assert values["ball_coverage", "pipeline", "n_fallback"] == 1
    assert values["ball_coverage", "pipeline", "n_paired"] == 1
    assert values["ball_coverage", "pipeline", "fallback_n_paired"] == 1
    assert values["ball_coverage", "pipeline", "fallback_median_error_m"] == pytest.approx(2.0)
    assert values["ball_coverage", "pipeline", "fallback_n_off_5m"] == 0


def test_eval_takes_machine_and_threads_from_the_run_card(
    fake_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = fake_repo / "out" / f"tiny__{SHA[:12]}.parquet"
    assert main(["eval", "tiny"]) == 0
    df = pd.read_parquet(path)
    assert df["machine"].isna().all() and df["num_threads"].isna().all()  # no card

    write_run_card(fake_repo / "in", Revision(SHA, dirty=False), 8)
    assert main(["eval", "tiny"]) == 0
    df = pd.read_parquet(path)
    assert set(df["machine"]) == {machine_id()} and set(df["num_threads"]) == {8}
    assert "num_threads 8" in capsys.readouterr().out
