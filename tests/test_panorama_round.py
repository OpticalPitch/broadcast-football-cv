"""Round R3: the numbers of a system, the pass rule, and the run and eval on a synthetic
dataset with a fake model."""

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from test_soccertrack_labels import _synthetic

from bfcv import research_cli as cli
from bfcv.dataset import BOX_COLUMNS
from bfcv.eval.detector_round import PRED_COLUMNS, Truth
from bfcv.eval.panorama_round import PanoramaRoundConfig, choose_thresholds, metrics, pass_rows
from bfcv.soccertrack_dataset import SoccerTrackDatasetConfig
from bfcv.soccertrack_labels import SoccerTrackLabelsConfig

REPO = cli.WORKSPACE  # the real repo; tests point cli.WORKSPACE at a temp folder


def _config(**over: Any) -> PanoramaRoundConfig:
    raw = yaml.safe_load((REPO / "configs" / "soccertrack_detector_round_r3.yaml").read_text())
    raw["panorama_round"] |= over
    return PanoramaRoundConfig.from_dict("soccertrack_detector_round_r3", raw)


def _truth() -> Truth:
    labels = pd.DataFrame(
        [
            ("valid", "a", "player", 0, 0, 10, 30),
            ("valid", "a", "goalkeeper", 100, 0, 110, 30),
            ("valid", "a", "referee", 200, 0, 210, 30),
            ("valid", "a", "ball", 300, 0, 306, 6),
        ],
        columns=BOX_COLUMNS,
    )
    frames = pd.DataFrame({"split": ["valid"], "image": ["a"], "match": ["m"]})
    return Truth(frames=frames, labels=labels, regions=labels.iloc[:0])


def _pred(rows: list[tuple[str, str, float, float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame([("valid", "a", *r) for r in rows], columns=PRED_COLUMNS)


def test_numbers_of_a_system_with_classes_and_one_without() -> None:
    cfg = _config()
    truth = _truth()
    full = _pred(
        [
            ("person", "player", 0.9, 0, 0, 10, 30),
            ("person", "player", 0.8, 100, 0, 110, 30),  # the goalkeeper, as a player
            ("person", "referee", 0.7, 200, 0, 210, 30),
            ("ball", "ball", 0.6, 301, 0, 307, 6),
        ]
    )
    at = choose_thresholds(cfg, truth, full)
    assert at["person"]["f1"] == 1.0 and at["ball"]["threshold"] == 0.05
    t = {k: v["threshold"] for k, v in at.items()}
    n = metrics(cfg, cfg.system("T1"), truth, full, t)
    assert n["player_recall"] == 1.0 and n["ap50_person"] == pytest.approx(1.0)
    assert n["goalkeeper_recall"] == 0.0 and n["ap50_referee"] == pytest.approx(1.0)
    assert n["ball_recall"] == 1.0
    coco = _pred([("person", "person", 0.9, 0, 0, 10, 30)])
    m = metrics(cfg, cfg.system("T0"), truth, coco, t)
    assert math.isnan(m["goalkeeper_recall"]) and math.isnan(m["ap50_referee"])
    assert m["player_recall"] == 0.5


def test_the_pass_rule_needs_every_line() -> None:
    cfg = _config()
    base = {"player_recall": 0.90, "ap50_person": 0.80, "ap50_referee": 0.50,
            "ball_recall": 0.40, "goalkeeper_recall": 0.0}  # fmt: skip
    good = {"player_recall": 0.895, "ap50_person": 0.81, "ap50_referee": 0.48,
            "ball_recall": 0.50, "goalkeeper_recall": 0.85}  # fmt: skip
    rows = {r["metric"]: r["value"] for r in pass_rows(cfg, {"T1": base, "T2": good})}
    assert rows["met"] == 1.0 and rows["player_recall_worse_by"] == pytest.approx(0.5)
    low_gk = good | {"goalkeeper_recall": 0.79}
    assert {r["metric"]: r["value"] for r in pass_rows(cfg, {"T1": base, "T2": low_gk})}[
        "met"
    ] == 0.0
    missing = good | {"ap50_referee": math.nan}
    rows = {r["metric"]: r["value"] for r in pass_rows(cfg, {"T1": base, "T2": missing})}
    assert rows["ap50_referee_met"] == 0.0 and rows["met"] == 0.0


class _FakeModel:
    """Stands in for RF-DETR: on every tile the box of the first player, a referee box
    far from anyone, and a ball."""

    def predict(self, images: Any, threshold: float = 0.5, **kwargs: Any) -> Any:
        return SimpleNamespace(
            xyxy=np.array([[10.0, 10.0, 20.0, 40.0], [30.0, 30.0, 34.0, 34.0]]),
            confidence=np.array([0.9, 0.6]),
            class_id=np.array([0, 3]),
        )


def test_run_and_eval_on_a_synthetic_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _synthetic(tmp_path, monkeypatch)
    raw["soccertrack_labels"]["pilots"] = [
        {"name": "tr", "match": "900001", "frames": 3, "seed": 0},
        {"name": "va", "match": "900002", "frames": 2, "seed": 0},
    ]
    assert (
        cli._run_soccertrack_labels(SoccerTrackLabelsConfig.from_dict("soccertrack_labels", raw))
        == 0
    )
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "soccertrack_labels.yaml").write_text(yaml.safe_dump(raw))
    labels_out = tmp_path / "out" / "soccertrack_labels"
    for name in ("tr", "va"):
        (labels_out / name / "corrected.json").write_text(
            (labels_out / name / "prelabels.json").read_text()
        )
    d = yaml.safe_load((REPO / "configs" / "soccertrack_detector_dataset.yaml").read_text())
    d["soccertrack_dataset"] |= {
        "train": ["tr"],
        "valid": ["va"],
        "out_dir": "out/soccertrack_detector_dataset",
    }
    d["soccertrack_dataset"]["tiles"]["tile_px"] = 600
    assert (
        cli._run_soccertrack_dataset(
            SoccerTrackDatasetConfig.from_dict("soccertrack_detector_dataset", d)
        )
        == 0
    )
    sha = json.loads(
        (tmp_path / "out" / "soccertrack_detector_dataset" / "manifest.json").read_text()
    )["dataset_sha256"]

    r = yaml.safe_load((REPO / "configs" / "soccertrack_detector_round_r3.yaml").read_text())
    p = r["panorama_round"]
    p |= {"dataset": "out/soccertrack_detector_dataset", "dataset_sha256": sha,
          "images": "out/soccertrack_labels", "out_dir": "out/soccertrack_detector_round_r3",
          "results_dir": "out/eval"}  # fmt: skip
    p["tiles"]["tile_px"] = 600
    p["systems"]["T0"]["class_names"] = {0: "person", 3: "ball"}
    p["systems"]["T2"]["weights"]["sha256"] = None
    monkeypatch.setattr(cli, "resolve_rfdetr_weights", lambda w, root: tmp_path / "w.pth")
    monkeypatch.setattr(cli, "rfdetr_weights_root", lambda env=None: tmp_path)
    monkeypatch.setattr(cli, "load_rfdetr", lambda path, device, res: _FakeModel())
    cfg = PanoramaRoundConfig.from_dict("soccertrack_detector_round_r3", r)
    assert cli._run_panorama_round(cfg) == 1  # T2 is not pinned
    assert "not pinned" in capsys.readouterr().err
    p["systems"]["T2"]["weights"]["sha256"] = "0" * 64
    cfg = PanoramaRoundConfig.from_dict("soccertrack_detector_round_r3", r)
    assert cli._eval_panorama_round(cfg) == 1  # no boxes yet
    assert cli._run_panorama_round(cfg) == 0
    boxes = pd.read_parquet(tmp_path / "out" / "soccertrack_detector_round_r3" / "T1.parquet")
    assert set(boxes["line"]) == {"person", "ball"} and boxes["image"].nunique() == 2
    assert cli._eval_panorama_round(cfg) == 0
    out = capsys.readouterr().out
    assert "pass rule, T2 against T1" in out
    (table,) = (tmp_path / "out" / "eval").glob("soccertrack_detector_round_r3__*.parquet")
    results = pd.read_parquet(table)
    assert {"r3", "pass_rule"} <= set(results["check"])
    # Another dataset is refused.
    p["dataset_sha256"] = "1" * 64
    assert (
        cli._eval_panorama_round(PanoramaRoundConfig.from_dict("soccertrack_detector_round_r3", r))
        == 1
    )


def test_the_test_round_is_r3_with_thresholds_fixed_from_val() -> None:
    r3 = yaml.safe_load((REPO / "configs" / "soccertrack_detector_round_r3.yaml").read_text())[
        "panorama_round"
    ]
    raw = yaml.safe_load((REPO / "configs" / "soccertrack_detector_round_r3_test.yaml").read_text())
    t = raw["panorama_round"]
    for key in (
        "systems",
        "tiles",
        "score_floor",
        "match_iou",
        "person_classes",
        "player_classes",
        "ignore_min_share",
        "ball",
        "baseline",
        "judged",
        "pass_rule",
    ):
        assert t[key] == r3[key], key  # fmt: skip
    cfg = PanoramaRoundConfig.from_dict("soccertrack_detector_round_r3_test", raw)
    assert cfg.split == "test" and cfg.by_match and cfg.hand_classes == ("referee", "ball")
    # R3's operating thresholds on val (plan, step 5, "R3, the result").
    assert cfg.fixed == {"T0": {"person": 0.61, "ball": 0.69}, "T1": {"person": 0.37, "ball": 0.29},
                         "T2": {"person": 0.55, "ball": 0.38}}  # fmt: skip
    # The test split is never scored at searched thresholds.
    t["thresholds"] = {"grid": {"lo": 0.05, "hi": 0.95, "step": 0.01}}
    with pytest.raises(ValueError, match="fixed thresholds"):
        PanoramaRoundConfig.from_dict("x", raw)
    t["thresholds"] = {"fixed": {"T0": {"person": 0.5}}}
    with pytest.raises(ValueError, match="needs exactly"):
        PanoramaRoundConfig.from_dict("x", raw)


def test_a_label_is_hand_drawn_unless_it_is_a_seed_kept() -> None:
    labels = pd.DataFrame(
        [
            ("test", "a", "referee", 10, 10, 20, 40),  # the seed, kept
            ("test", "a", "referee", 50.3, 10, 60, 40),  # the seed, 0.3 px off: kept
            ("test", "a", "referee", 100, 10, 110, 40),  # drawn
            ("test", "a", "ball", 10, 10, 20, 40),  # a ball where a referee seed is: drawn
        ],
        columns=BOX_COLUMNS,
    )
    seeds = pd.DataFrame(
        [("test", "a", "referee", 10, 10, 20, 40), ("test", "a", "referee", 50, 10, 60, 40)],
        columns=BOX_COLUMNS,
    )
    from bfcv.eval.panorama_round import hand_drawn, hand_metrics

    assert hand_drawn(labels, seeds, 0.5).tolist() == [False, False, True, True]
    raw = yaml.safe_load((REPO / "configs" / "soccertrack_detector_round_r3_test.yaml").read_text())
    cfg = PanoramaRoundConfig.from_dict("soccertrack_detector_round_r3_test", raw)
    truth = Truth(frames=pd.DataFrame({"image": ["a"], "match": ["m"]}), labels=labels,
                  regions=labels.iloc[:0])  # fmt: skip
    pred = pd.DataFrame(
        [("test", "a", "person", "referee", 0.9, 100, 10, 110, 40),
         ("test", "a", "ball", "ball", 0.9, 10, 10, 20, 40)],
        columns=PRED_COLUMNS,
    )  # fmt: skip
    got = hand_metrics(cfg, cfg.system("T2"), truth, pred, {"person": 0.55, "ball": 0.38}, seeds)
    assert got == {"n_referee_hand": 1.0, "recall_referee_hand": 1.0, "n_ball_hand": 1.0,
                   "recall_ball_hand": 1.0}  # fmt: skip
    assert math.isnan(
        hand_metrics(cfg, cfg.system("T0"), truth, pred, {"person": 0.6, "ball": 0.7}, seeds)[
            "recall_referee_hand"
        ]
    )


def test_a_test_set_is_scored_once_at_fixed_thresholds_per_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _synthetic(tmp_path, monkeypatch)
    raw["soccertrack_labels"]["pilots"] = [
        {"name": "te", "match": "900003", "frames": 3, "seed": 0},
    ]
    assert (
        cli._run_soccertrack_labels(SoccerTrackLabelsConfig.from_dict("soccertrack_labels", raw))
        == 0
    )
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "soccertrack_labels.yaml").write_text(yaml.safe_dump(raw))
    labels_out = tmp_path / "out" / "soccertrack_labels"
    (labels_out / "te" / "corrected.json").write_text(
        (labels_out / "te" / "prelabels.json").read_text()
    )
    d = yaml.safe_load((REPO / "configs" / "soccertrack_detector_testset.yaml").read_text())
    d["soccertrack_dataset"] |= {"test": ["te"], "out_dir": "out/soccertrack_detector_testset"}
    dcfg = SoccerTrackDatasetConfig.from_dict("soccertrack_detector_testset", d)
    assert cli._run_soccertrack_dataset(dcfg) == 0
    ds = tmp_path / "out" / "soccertrack_detector_testset"
    manifest = json.loads((ds / "manifest.json").read_text())
    assert manifest["test"] == ["te"] and not (ds / "tiles.parquet").exists()
    assert (ds / "frames" / "test.json").is_file() and (ds / "ignore" / "test.json").is_file()
    assert not (ds / "train").exists() and not (ds / "valid").exists()

    r = yaml.safe_load((REPO / "configs" / "soccertrack_detector_round_r3_test.yaml").read_text())
    p = r["panorama_round"]
    p |= {
        "dataset": "out/soccertrack_detector_testset",
        "dataset_sha256": manifest["dataset_sha256"],
        "images": "out/soccertrack_labels",
        "out_dir": "out/soccertrack_detector_round_r3_test",
        "results_dir": "out/eval",
    }
    p["hand_drawn"]["seeds"] = ["out/soccertrack_labels/te/prelabels.parquet"]
    p["tiles"]["tile_px"] = 600
    p["systems"]["T0"]["class_names"] = {0: "person", 3: "ball"}  # fmt: skip
    monkeypatch.setattr(cli, "resolve_rfdetr_weights", lambda w, root: tmp_path / "w.pth")
    monkeypatch.setattr(cli, "rfdetr_weights_root", lambda env=None: tmp_path)
    monkeypatch.setattr(cli, "load_rfdetr", lambda path, device, res: _FakeModel())
    cfg = PanoramaRoundConfig.from_dict("soccertrack_detector_round_r3_test", r)
    assert cli._run_panorama_round(cfg) == 0
    assert cli._eval_panorama_round(cfg) == 0
    (table,) = (tmp_path / "out" / "eval").glob("soccertrack_detector_round_r3_test__*.parquet")
    results = pd.read_parquet(table)
    assert {"r3", "r3_match", "pass_rule"} <= set(results["check"])
    t2 = results[(results["variant"] == "T2") & (results["check"] == "r3")].set_index("metric")
    assert t2.loc["threshold_person", "value"] == 0.55 and t2.loc["threshold_ball", "value"] == 0.38
    assert "recall_referee_hand" in t2.index and "n_ball_hand" in t2.index
    assert set(results.loc[results["check"] == "r3_match", "variant"]) == {
        "T0@900003", "T1@900003", "T2@900003"}  # fmt: skip
