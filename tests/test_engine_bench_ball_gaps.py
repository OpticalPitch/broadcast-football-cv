"""The ball reliability benchmark (bfcv.engine.bench_ball_gaps): config, gap counts,
the selection rules, the adjudication sample and a run on the tiny GSR split of the ball
benchmark's tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml
from test_engine_bench_ball import gsr, small_cfg  # noqa: F401 (the fixture)
from test_engine_detect import RFDETR_ARM

from bfcv.engine import bench_ball
from bfcv.engine import bench_ball_gaps as bench
from bfcv.engine.run import EngineError
from bfcv.eval.results import Revision

REVISION = Revision(commit="0" * 40, dirty=False)
ROOT = Path(__file__).resolve().parents[1]


def raw_config() -> dict[str, Any]:
    return yaml.safe_load((ROOT / "configs" / "bench_ball_gaps.yaml").read_text())[bench.KIND]


def cfg(**change: Any) -> bench.BenchConfig:
    return bench.BenchConfig.from_dict("gaps_test", {**raw_config(), **change})


# Config --------------------------------------------------------------------------------


def test_the_committed_config_parses_with_the_baseline_first() -> None:
    c = cfg()
    assert list(c.arms) == ["B1", "B1a", "B1b", "B1c", "B1d"]
    assert [len(c.arms[a]) for a in c.arms] == [1, 1, 3, 2, 6]
    assert c.arms["B1"] == ({"gap_fill_max_s": None, "gap_check_diam": None},)
    assert len(c.points) == 8 and (c.off_weight, c.min_hit, c.max_off) == (2.0, 0.65, 0.20)
    # Step 1.5's detector and chain grid, so the same boxes and the same B1.
    ball = yaml.safe_load((ROOT / "configs" / "bench_ball.yaml").read_text())
    ball = ball["engine_bench_ball"]
    assert c.detector == ("S2", ball["detectors"]["S2"])
    assert [{k: p[k] for k in ball["ball"]["grid"]} for p in c.points] == [
        {k: p[k] for k in ball["ball"]["grid"]}
        for p in bench_ball.BenchConfig.from_dict("b", ball).ball_points
    ]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"extra": 1}, "unknown keys"),
        ({"arms": {"B1": {"gap_fill_max_s": [None]}}}, "needs exactly"),
        ({"arms": {"B1": {"gap_fill_max_s": [-1.0], "gap_check_diam": [None]}}}, "gap_fill"),
        ({"selection": {"min_hit": 0.65}}, "selection"),
        ({"gap_bins_frames": [5, 2]}, "increasing"),
    ],
)
def test_bad_configs_are_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(EngineError, match=message):
        cfg(**change)


# Counting --------------------------------------------------------------------------------


def test_gap_bins() -> None:
    edges = (2, 5, 10)
    assert [bench.gap_bin(n, edges) for n in (1, 2, 3, 5, 6, 10, 11)] == [
        "1to2",
        "1to2",
        "3to5",
        "3to5",
        "6to10",
        "6to10",
        "over10",
    ]


def test_gap_counts_split_bridged_rows_by_kind_and_length_and_occlusion() -> None:
    rows = pd.DataFrame(
        {
            "frame": [1, 2, 3, 4],
            "x_px": [10.0, 50.0, 10.0, float("nan")],
            "y_px": [10.0, 10.0, 10.0, float("nan")],
            "diameter_px": [10.0] * 3 + [float("nan")],
            "ball_state": ["observed", "bridged", "bridged", "missing"],
            "gap_kind": ["", "bridge", "predicted", ""],
            "gap_frames": [0, 7, 2, 0],
        }
    )
    balls = pd.DataFrame(
        {"frame": [1, 2, 3, 4], "cx": [10.0] * 4, "cy": [10.0] * 4, "d": [10.0] * 4}
    )
    people = pd.DataFrame(
        {"frame": [3], "x1_px": [0.0], "y1_px": [0.0], "x2_px": [20.0], "y2_px": [40.0]}
    )
    occluded = bench.occluded_frames(balls, people)
    assert occluded == {3}
    c = bench.gap_counts(rows, balls, occluded, [1, 2, 3, 4], (2, 5, 10))
    assert c.by_gap == {"bridge_6to10": 1, "predicted_1to2": 1}
    assert c.hit_by_gap == {"bridge_6to10": 0, "predicted_1to2": 1}
    assert c.err_by_gap["bridge_6to10"] == [4.0]
    assert c.by_occ == {"free": 3, "inside": 1} and c.hit_by_occ["inside"] == 1


# Selection -------------------------------------------------------------------------------


def counts(hit: int, off: int, n: int = 100) -> bench.Counts:
    return bench.Counts(bench_ball.BallCounts(n_gt=n, hit=hit, off=off, none=n - hit - off))


GAMES = {"1": ["a"], "2": ["b"], "3": ["c"]}


def test_within_an_arm_the_best_utility_under_the_bounds_wins() -> None:
    c = cfg()
    per_point = [
        {k: counts(72, 20) for k in "abc"},  # U 0.32
        {k: counts(68, 11) for k in "abc"},  # U 0.46
        {k: counts(60, 2) for k in "abc"},  # U 0.56, but hit under 0.65
    ]
    assert bench.logo_choice(per_point, GAMES, c) == {"1": 1, "2": 1, "3": 1}
    # Nothing meets the bounds: the lowest off.
    worse = [{k: counts(60, 25) for k in "abc"}, {k: counts(50, 22) for k in "abc"}]
    assert bench.logo_choice(worse, GAMES, c) == {"1": 1, "2": 1, "3": 1}


def result(off_by_game: list[float], hit: float = 0.7) -> dict[str, dict[str, float]]:
    out = {g: {"hit": hit, "off": o} for g, o in zip("123", off_by_game, strict=True)}
    off = sum(off_by_game) / 3
    out["pooled"] = {"hit": hit, "off": off, "u": hit - 2 * off}
    return out


def test_an_arm_replaces_the_baseline_only_with_a_consistent_meaningful_fall_in_off() -> None:
    c = cfg()
    base = result([0.15, 0.28, 0.15])
    arms = {
        "B1": base,
        "B1a": result([0.10, 0.20, 0.12], hit=0.68),  # qualifies
        "B1b": result([0.16, 0.20, 0.10]),  # off up in game 1
        "B1c": result([0.14, 0.27, 0.14]),  # gain 0.01
    }
    chosen, why = bench.recommend(arms, list("123"), c)
    assert chosen == "B1a" and why["B1a"] == "qualifies"
    assert "game(s) 1" in why["B1b"] and "gain" in why["B1c"]
    # Within the tie of the best utility, the simpler (earlier) arm.
    arms["B1d"] = result([0.10, 0.20, 0.12], hit=0.685)
    assert bench.recommend(arms, list("123"), c)[0] == "B1a"
    assert bench.recommend({"B1": base, "B1c": arms["B1c"]}, list("123"), c)[0] == "B1"


# A run -----------------------------------------------------------------------------------


def small(tmp: Path) -> bench.BenchConfig:
    """The committed config on the tiny split: one chain point, two arms, and the motion
    of a small ball benchmark config written next to it."""
    ball_cfg = small_cfg()
    raw_ball = yaml.safe_load((ROOT / "configs" / "bench_ball.yaml").read_text())
    raw_ball["engine_bench_ball"]["detectors"] = {"S2": RFDETR_ARM}
    raw_ball["engine_bench_ball"]["workers"] = 1
    for arm in ("C0", "C1"):
        raw_ball["engine_bench_ball"]["motion"]["arms"][arm]["min_inliers"] = 10
    path = tmp / "ball_small.yaml"
    path.write_text(yaml.safe_dump(raw_ball))
    raw = raw_config()
    raw["ball"]["grid"] = {"min_score": [0.05], "start_score": [0.25], "max_bridge_s": [0.4]}
    raw["arms"] = {
        "B1": {"gap_fill_max_s": [None], "gap_check_diam": [None]},
        "B1a": {"gap_fill_max_s": [0.0], "gap_check_diam": [None]},
    }
    raw["sample"]["per_cell_game"] = 2
    raw["sample"]["static"] = 1
    assert ball_cfg.detections_dir == raw["detections_dir"]
    return bench.BenchConfig.from_dict(
        "gaps_test",
        {
            **raw,
            "detector": {"S2": RFDETR_ARM},
            "workers": 1,
            "speed_motion": {"config": str(path), "arm": "C0"},
        },
    )


def unlabel(gsr_dir: Path, clip: str, frames: range) -> None:
    """Drop GSR's ball label on ``frames`` of ``clip``."""
    path = gsr_dir / "gamestate-2024" / "valid" / clip / "Labels-GameState.json"
    labels = json.loads(path.read_text())
    drop = {f"{img['image_id']}" for img in labels["images"] if int(img["file_name"][:6]) in frames}
    labels["annotations"] = [
        a for a in labels["annotations"] if not (a["category_id"] == 4 and a["image_id"] in drop)
    ]
    path.write_text(json.dumps(labels))


def test_the_bench_scores_arms_recommends_and_draws_a_sample(
    gsr: dict[str, Any],  # noqa: F811
    tmp_path: Path,
) -> None:
    unlabel(gsr["gsr"], "SNGS-001", range(10, 15))
    c = small(tmp_path)
    result = bench.run_bench(c, gsr["workspace"], gsr["gsr"], REVISION, log=lambda _: None)
    value = pd.read_parquet(result.results).set_index(["variant", "metric"])["value"]
    # The rolling ball is seen on every frame: no gap, so both arms hit everything.
    for arm in ("B1", "B1a"):
        assert value[(f"{arm}/pooled", "hit")] == 1.0
        assert value[(f"{arm}/pooled", "precision")] == 1.0
        assert value[(f"{arm}/pooled", "u")] == 1.0
    assert result.recommended == "B1"  # B1a does not lower off
    card = json.loads((gsr["workspace"] / c.out_dir / "bench.json").read_text())
    assert card["unlabelled"]["positions"] == 5 and card["unlabelled"]["sample"] >= 1
    sample = pd.read_csv(gsr["workspace"] / c.out_dir / "adjudication" / "sample.csv")
    assert set(sample["clip"]) == {"SNGS-001"} and (sample["ball_state"] == "observed").all()
    assert sample["edge_diam"].notna().all()
    for page in card["unlabelled"]["pages"]:
        assert (gsr["workspace"] / page).is_file()
    assert "B1" in bench.summary_table(result.rows).index
