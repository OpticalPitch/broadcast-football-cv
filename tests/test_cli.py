from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import cli
from bfcv.cli import main
from bfcv.eval.clip_level import METRICS
from bfcv.eval.gt_homography import GT_H_COLUMNS
from bfcv.eval.results import RESULT_COLUMNS, Revision

REPO_ROOT = Path(__file__).resolve().parents[1]
SHA = "fedcba9876543210fedcba9876543210fedcba98"


@pytest.mark.parametrize("command", ["run", "render"])
def test_stub_commands_report_not_implemented(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([command, "baseline"]) == 1
    assert f"bfcv {command}: not implemented yet (config=baseline)" in capsys.readouterr().err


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
            {"split": "train", "clip_id": c, "frame_idx": 1} | dict.fromkeys(METRICS, value + i)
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
    config["eval"] = {k: f"in/{k}.parquet" for k in config["eval"] if k != "match_gate_m"} | {
        "results_dir": "out",
        "match_gate_m": 5.0,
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

    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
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
    assert set(df["check"]) == {
        "pc_in_box_bias",
        "clip_mae",
        "spearman",
        "ball_coverage",
        "gt_substitution",
    }


def test_eval_missing_config_returns_1(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["eval", "nope"]) == 1
    assert "nope.yaml" in capsys.readouterr().err


def test_eval_missing_input_returns_1(fake_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (fake_repo / "in" / "gt_ball.parquet").unlink()
    assert main(["eval", "tiny"]) == 1
    assert "gt_ball.parquet" in capsys.readouterr().err
