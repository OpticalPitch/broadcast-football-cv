"""Pressure at receipt: nearest opponent, closing speed, comparison, run and eval."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.eval.results import Revision
from bfcv.io import ClipInfo
from bfcv.research_cli import main
from bfcv.touch.config import PressureConfig, PressureRunConfig
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.pass_reception import pass_table
from bfcv.touch.pressure import (
    PRESSURE_COLUMNS,
    compare,
    describe,
    pressure_at,
    pressure_rows,
    pressure_table,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SHA = "a" * 40
# Image pixels to pitch metres: 20 px per metre, origins equal.
SCALE = np.diag([0.05, 0.05, 1.0])
CFG = PressureConfig(lookback_frames=10, fps=25.0)
CLIP = ClipInfo("train", "SNGS-1", Path("."), "Corner", 375)


def _box(track_id: int, team: str | None, x_m: float, y_m: float) -> GtBox:
    x, y = x_m * 20, y_m * 20
    return GtBox(track_id, "player", x - 10, y - 80, x + 10, y, team)


def _scene(opponent_x_before: float = 16.0) -> dict[int, list[GtBox]]:
    """Receiver 2 at (10, 20); opponent 4 at 3 m, having come from ``opponent_x_before``."""
    still = [_box(1, "left", 30.0, 30.0), _box(2, "left", 10.0, 20.0), _box(5, "right", 40.0, 20.0)]
    return {
        40: [*still, _box(4, "right", opponent_x_before, 20.0)],
        50: [*still, _box(4, "right", 13.0, 20.0), _box(9, None, 10.5, 20.0)],
    }


def test_pressure_is_the_nearest_opponent_and_his_closing_speed() -> None:
    found = pressure_at(2, "left", 50, _scene(), lambda f: SCALE, CFG)
    # The referee (no team) at 0.5 m and the team-mate do not count.
    assert (found.status, found.opponent_id) == ("ok", 4)
    assert found.dist_m == pytest.approx(3.0)
    # From 6 m to 3 m in 10 frames at 25 fps: 7.5 m/s.
    assert found.closing_mps == pytest.approx(7.5)
    away = pressure_at(2, "left", 50, _scene(opponent_x_before=12.0), lambda f: SCALE, CFG)
    assert away.closing_mps == pytest.approx(-2.5)


def test_pressure_without_the_earlier_frame_has_no_closing_speed() -> None:
    scene = _scene()
    late = pressure_at(2, "left", 50, {50: scene[50]}, lambda f: SCALE, CFG)
    assert late.status == "ok" and late.dist_m == pytest.approx(3.0)
    assert np.isnan(late.closing_mps)
    no_h = pressure_at(2, "left", 50, scene, lambda f: SCALE if f == 50 else None, CFG)
    assert no_h.status == "ok" and np.isnan(no_h.closing_mps)


def test_pressure_says_why_there_is_none() -> None:
    scene = _scene()
    assert pressure_at(2, "left", 50, scene, lambda f: None, CFG).status == "no homography"
    assert pressure_at(7, "left", 50, scene, lambda f: SCALE, CFG).status == (
        "receiver without a box"
    )
    alone = {50: [b for b in scene[50] if b.team != "right"]}
    assert pressure_at(2, "left", 50, alone, lambda f: SCALE, CFG).status == "no opponent"


def _pass(clip_id: str, a: int, b: int, passer: int, receiver: int) -> dict:
    return {
        "split": "train",
        "clip_id": clip_id,
        "action_class": "Corner",
        "status": "ok",
        "pass_frame": a,
        "reception_frame": b,
        "passer_id": passer,
        "receiver_id": receiver,
        "team": "left",
        "x_m": 0.0,
        "y_m": 0.0,
        "pc_pass": 0.5,
        "pc_reception": 0.5,
    }


def test_pressure_rows_follow_the_pass_table() -> None:
    passes = pass_table([_pass("SNGS-1", 30, 50, 1, 2), _pass("SNGS-1", 50, 70, 2, 1)])
    table = pressure_table(pressure_rows(passes, _scene(), lambda f: SCALE, CFG))
    assert list(table.columns) == PRESSURE_COLUMNS
    assert table["status"].tolist() == ["ok", "receiver without a box"]
    assert table["opponent_id"].tolist()[0] == 4 and pd.isna(table["opponent_id"].tolist()[1])
    assert table["closing_mps"].tolist()[0] == pytest.approx(7.5)
    assert len(pressure_table([])) == 0


def _pressure(a: int, b: int, receiver: int, opponent: int, dist: float, closing: float) -> dict:
    return {
        "split": "train",
        "clip_id": "SNGS-1",
        "action_class": "Corner",
        "status": "ok",
        "pass_frame": a,
        "reception_frame": b,
        "passer_id": 1,
        "receiver_id": receiver,
        "opponent_id": opponent,
        "opp_dist_m": dist,
        "closing_mps": closing,
    }


def test_compare_takes_the_passes_with_both_players_right() -> None:
    reference = pressure_table(
        [
            _pressure(10, 30, 2, 4, 3.0, 1.0),
            _pressure(50, 70, 3, 4, 1.0, 2.0),
            _pressure(90, 110, 2, 5, 8.0, np.nan),
        ]
    )
    found = pressure_table(
        [
            _pressure(11, 32, 2, 4, 3.4, 1.5),  # right, same opponent
            _pressure(52, 68, 2, 4, 1.0, 2.0),  # wrong receiver
            _pressure(91, 111, 2, 4, 6.0, 1.0),  # right, another opponent, 2 m off
        ]
    )
    out = compare(found, reference, [CLIP], radius=5, far_m=1.0)["All"]
    assert (out["n_right"], out["n_compared"], out["n_same_opponent"]) == (2.0, 2.0, 1.0)
    assert out["n_dist_far"] == 1.0 and out["opp_dist_abs_diff_median_m"] == pytest.approx(1.2)
    assert out["n_closing_compared"] == 1.0
    assert out["closing_abs_diff_median_mps"] == pytest.approx(0.5)

    said = describe(reference, [CLIP], near_m=2.0)["Corner"]
    assert (said["n_passes"], said["n_ok"], said["n_near"]) == (3.0, 3.0, 1.0)
    assert said["opp_dist_median_m"] == 3.0
    assert (said["n_closing"], said["n_closing_in"]) == (2.0, 2.0)
    assert said["closing_median_mps"] == 1.5


def test_the_configs_load() -> None:
    def raw(name: str) -> dict:
        with open(REPO_ROOT / "configs" / f"{name}.yaml") as f:
            return yaml.safe_load(f)

    gt = PressureRunConfig.from_dict("gt", raw("touch_app_pressure_gtball"))
    track = PressureRunConfig.from_dict("track", raw("touch_app_pressure_trackball"))
    assert gt.passes == Path("outputs/touch_app_pass_reception_gtball/passes.parquet")
    assert track.passes == Path("outputs/touch_app_pass_reception_trackball/passes.parquet")
    assert gt.pressure == PressureConfig(10, 25.0)
    assert (gt.radius, gt.near_m, gt.far_m) == (5, 2.0, 1.0)
    assert track.output == Path("outputs/touch_app_pressure_trackball/pressure.parquet")
    bad = raw("touch_app_pressure_gtball")
    bad["pressure"]["lookback_frames"] = 0
    with pytest.raises(ValueError, match="lookback_frames"):
        PressureRunConfig.from_dict("x", bad)


@pytest.fixture
def pressure_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root with one clip: an opponent walks towards the receiver of a labelled pass."""
    with open(REPO_ROOT / "configs" / "touch_app_pressure_gtball.yaml") as f:
        config = yaml.safe_load(f)
    config["touch_labels"] = {"touches": "labels/touches.csv", "windows": "labels/windows.csv"}
    config["paths"]["passes"] = "out/passes.parquet"
    config["score"]["results_dir"] = "out/eval"
    config["outputs"]["pressure"] = "out/app/pressure.parquet"
    for folder in ("configs", "labels", "out", "SNGS-1"):
        (tmp_path / folder).mkdir()
    (tmp_path / "configs" / "app.yaml").write_text(yaml.safe_dump(config))

    frames = list(range(1, 61))
    annotations = []
    for f in frames:
        # Opponent 4 comes 0.1 m nearer the receiver (track 2, at x = 10 m) per frame.
        players = {
            1: ("left", 30.0, 30.0),
            2: ("left", 10.0, 20.0),
            3: ("left", 50.0, 40.0),
            4: ("right", 20.0 - 0.1 * f, 20.0),
            5: ("right", 40.0, 10.0),
        }
        for t, (team, x_m, y_m) in players.items():
            x, y = x_m * 20, y_m * 20
            raw = {}
            for side, px in (("left", x - 10), ("right", x + 10), ("middle", x)):
                raw[f"x_bottom_{side}"] = px * 0.05 - 52.5
                raw[f"y_bottom_{side}"] = y * 0.05 - 34.0
            annotations.append(
                {
                    "image_id": f"img{f}",
                    "category_id": 1,
                    "track_id": t,
                    "attributes": {"role": "player", "team": team},
                    "bbox_image": {"x": x - 10, "y": y - 80, "w": 20, "h": 80, "x_center": x},
                    "bbox_pitch_raw": raw,
                }
            )
    labels = {
        "images": [{"file_name": f"{f:06d}.jpg", "image_id": f"img{f}"} for f in frames],
        "annotations": annotations,
    }
    (tmp_path / "SNGS-1" / "Labels-GameState.json").write_text(json.dumps(labels))
    clip = ClipInfo("train", "SNGS-1", tmp_path / "SNGS-1", "Corner", 375)
    pd.DataFrame(
        [{"split": "train", "clip_id": "SNGS-1", "start_frame": 5, "end_frame": 60}]
    ).to_csv(tmp_path / "labels" / "windows.csv", index=False)
    pd.DataFrame(
        [
            {"split": "train", "clip_id": "SNGS-1", "frame_idx": f, "track_id": t, "x_px": 0.0,
             "y_px": 0.0, "body_part": "foot"}
            for f, t in ((20, 1), (40, 2))
        ]
    ).to_csv(tmp_path / "labels" / "touches.csv", index=False)  # fmt: skip
    # Found: the labelled pass with the reception 2 frames late, and a pass with no label.
    pass_table([_pass("SNGS-1", 21, 42, 1, 2), _pass("SNGS-1", 42, 55, 2, 3)]).to_parquet(
        tmp_path / "out" / "passes.parquet", index=False
    )
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env_file: tmp_path)
    monkeypatch.setattr(cli, "discover_setpiece_clips", lambda root, splits, actions: [clip])
    monkeypatch.setattr(cli, "git_revision", lambda _: Revision(SHA, dirty=False))
    return tmp_path


def test_run_and_eval_the_pressure(pressure_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["eval", "app"]) == 1
    assert "missing input: out/app/pressure.parquet" in capsys.readouterr().err

    assert main(["run", "app"]) == 0
    out = capsys.readouterr().out
    assert "config app  clips 1  passes 2  lookback 10 frames" in out
    assert "train/SNGS-1: 2 passes, 2 with a nearest opponent" in out
    table = pd.read_parquet(pressure_repo / "out" / "app" / "pressure.parquet")
    assert list(table.columns) == PRESSURE_COLUMNS
    assert table["opponent_id"].tolist() == [4, 5]
    # On frame 42 the opponent is at 15.8 m, the receiver at 10 m; 1 m nearer in 0.4 s.
    assert table["opp_dist_m"].tolist()[0] == pytest.approx(5.8, abs=1e-6)
    assert table["closing_mps"].tolist()[0] == pytest.approx(2.5, abs=1e-6)

    assert main(["eval", "app"]) == 0
    out = capsys.readouterr().out
    assert f"config app  commit {SHA[:12]}  pressure at receipt against the hand labels" in out
    assert "labels All: 1 passes, 1 with a nearest opponent, median distance 6.00 m" in out
    assert (
        "All: passes with both players right 1, compared 1; same nearest opponent 1, "
        "|distance difference| median 0.20 m, over 1 m 0; |closing speed difference| median "
        "0.00 m/s over 1"
    ) in out
    assert "self-check, labels scored against themselves: ok" in out
    results = pd.read_parquet(pressure_repo / "out" / "eval" / f"app__{SHA[:12]}.parquet")
    value = results[results["variant"] == "All"].set_index("metric")["value"]
    assert value["n_right"] == 1.0 and value["n_passes"] == 2.0


def test_run_needs_its_table_and_refuses_an_output_under_data(
    pressure_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (pressure_repo / "out" / "passes.parquet").unlink()
    assert main(["run", "app"]) == 1
    assert "no pass table: out/passes.parquet" in capsys.readouterr().err
    with open(pressure_repo / "configs" / "app.yaml") as f:
        config = yaml.safe_load(f)
    config["outputs"]["pressure"] = "data/x/pressure.parquet"
    (pressure_repo / "configs" / "app.yaml").write_text(yaml.safe_dump(config))
    assert main(["run", "app"]) == 1
    assert "output must not be under data/" in capsys.readouterr().err
