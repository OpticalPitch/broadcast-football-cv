"""Step 6b: the goalkeeper rule on T2's boxes and its scoring."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.goalkeeper_rule import (
    GoalkeeperRuleConfig,
    bound_rows,
    in_area,
    keepers,
    match_rows,
)

REPO = cli.WORKSPACE


def _cfg() -> GoalkeeperRuleConfig:
    raw = yaml.safe_load((REPO / "configs" / "soccertrack_goalkeeper_rule.yaml").read_text())
    return GoalkeeperRuleConfig.from_dict("soccertrack_goalkeeper_rule", raw)


def _box(image: str, cls: str, x: float, score: float = 0.9) -> tuple:
    # A box 10 px wide and 30 high whose foot lies at pixel x, y = 100.
    return (image, cls, x - 5, 70.0, x + 5, 100.0, score)


def _boxes(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(
        rows, columns=["image", "class", "x1_px", "y1_px", "x2_px", "y2_px", "score"]
    ).assign(match="m")


def to_pitch(px: np.ndarray) -> np.ndarray:
    """One pixel is 0.1 m in x; every foot lies on the pitch's middle line in y."""
    px = np.asarray(px, dtype=np.float64).reshape(-1, 2)
    return np.c_[px[:, 0] / 10, np.full(len(px), 34.0)]


def test_the_config_holds_the_values_set() -> None:
    cfg = _cfg()
    assert (cfg.score, cfg.area_depth_m, cfg.area_width_m, cfg.behind_m) == (0.55, 16.5, 40.32, 2)
    assert cfg.judged == ("118578", "128057", "132831")
    assert (cfg.recall_min, cfg.precision_min) == (0.80, 0.90)
    t2 = yaml.safe_load((REPO / "configs" / "soccertrack_goalkeeper_t2.yaml").read_text())[
        "soccertrack_seeds"
    ]
    r3 = yaml.safe_load((REPO / "configs" / "soccertrack_detector_round_r3.yaml").read_text())[
        "panorama_round"
    ]
    assert t2["weights"] == r3["systems"]["T2"]["weights"] and "matches" not in t2
    assert t2["class_names"] == r3["systems"]["T2"]["class_names"]


def test_a_referee_in_the_area_is_the_keeper_only_where_none_was_found() -> None:
    cfg = _cfg()
    boxes = _boxes(
        [
            _box("a", "goalkeeper", 30),  # 3 m: the left goalkeeper, found
            _box("a", "referee", 100),  # 10 m, in the left area, but the left has one
            _box("a", "referee", 1000),  # 100 m: in the right area, the right has none
            _box("a", "referee", 900),  # 90 m: in the right area, farther from the line
            _box("b", "referee", 600),  # 60 m: in no area
            _box("c", "referee", 1040, score=0.3),  # under the threshold
        ]
    )
    found = keepers(boxes, to_pitch, cfg)
    assert sorted(found["x1_px"] + 5) == [30, 1000]
    assert found.set_index(found["x1_px"] + 5).loc[1000, "by_rule"]
    xy = np.array([[-2.0, 34.0], [-2.1, 34.0], [16.5, 13.9], [104.0, 55.0]])
    assert in_area(xy, 0, cfg).tolist() == [True, False, True, False]
    assert in_area(xy, 1, cfg).tolist() == [False, False, False, False]


def test_scores_with_and_without_the_rule_and_the_bound() -> None:
    cfg = _cfg()
    truth = _boxes([_box("a", "goalkeeper", 30), _box("a", "goalkeeper", 1000)])
    found = keepers(
        _boxes([_box("a", "goalkeeper", 30), _box("a", "referee", 1000)]), to_pitch, cfg
    )
    rows = match_rows("128057", truth, found, cfg)
    value = {r["metric"]: r["value"] for r in rows}
    assert value["recall_without"] == 0.5 and value["recall_with"] == 1.0
    assert value["precision_with"] == 1.0 and value["rule_picks_on_a_goalkeeper"] == 1
    bound = bound_rows(rows, cfg)
    met = {r["variant"]: r["value"] for r in bound}
    assert met["128057"] == 1.0 and met["118578"] == 0.0 and met["all"] == 0.0


def test_run_refuses_and_eval_needs_the_detections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["run", "soccertrack_goalkeeper_rule"]) == 1
    assert "scored only" in capsys.readouterr().err
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    (tmp_path / "configs").mkdir()
    for name in ("soccertrack_goalkeeper_rule", "soccertrack_labels"):
        (tmp_path / "configs" / f"{name}.yaml").write_text(
            (REPO / "configs" / f"{name}.yaml").read_text()
        )
    assert cli.main(["eval", "soccertrack_goalkeeper_rule"]) == 1
    assert "missing input" in capsys.readouterr().err
