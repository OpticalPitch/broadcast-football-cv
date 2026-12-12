"""The teams benchmark (bfcv.engine.bench_teams): team identity across clips by kit and
by half, the scoring with one mapping per run, purity and flips per shot, temporal
changes, the impurity ceiling, leave one game out, the selection rule and the config."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv.engine import bench_teams
from bfcv.engine.bench_teams import Scored
from bfcv.engine.run import EngineError

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "bench_teams.yaml"


def load_config() -> bench_teams.BenchConfig:
    raw = yaml.safe_load(CONFIG.read_text())
    return bench_teams.BenchConfig.from_dict("bench_teams", raw[bench_teams.KIND])


def test_the_repo_config_parses_with_the_fixed_grid_and_rule() -> None:
    cfg = load_config()
    assert len(cfg.grid) == 16
    assert cfg.grid[0] == {"n_min": 1, "margin_min": 0.0, "occlusion_filter": False}
    assert cfg.incumbent == "T3" and cfg.simpler == ("T0", "T2")
    assert cfg.selection.wrong_weight == 2.0 and cfg.selection.coverage_min == 0.8
    assert cfg.checked == {"SNGS-092": "kit"}
    assert cfg.params("T0").umap is None and cfg.params("T3").kinds == ("dinov2", "colour")


def test_a_bad_config_is_refused() -> None:
    raw = yaml.safe_load(CONFIG.read_text())[bench_teams.KIND]
    with pytest.raises(EngineError, match="unknown keys"):
        bench_teams.BenchConfig.from_dict("x", {**raw, "typo": 1})
    with pytest.raises(EngineError, match="kit or half"):
        bench_teams.BenchConfig.from_dict(
            "x", {**raw, "identity": {"frames_per_clip": 5, "checked": {"a": "eye"}}}
        )


# Identity ------------------------------------------------------------------------------

RED, BLUE = np.array([60.0, 170.0, 150.0]), np.array([40.0, 140.0, 90.0])


def test_orient_follows_the_kits_not_the_labels() -> None:
    colours = {
        "c1": {"left": RED, "right": BLUE},
        "c2": {"left": RED + 3, "right": BLUE - 2},
        "c3": {"left": BLUE + 1, "right": RED},  # second half: sides swapped
        "c4": {"left": RED, "right": BLUE + 2},  # second half, labelled the other way
        "c5": {"left": RED},  # one side only: left as is
    }
    swap = bench_teams.orient(colours, ["c1", "c2", "c3", "c4", "c5"])
    assert swap == {"c1": False, "c2": False, "c3": True, "c4": False, "c5": False}


def test_identity_needs_every_disagreement_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    info = pd.DataFrame(
        {
            "clip": ["c1", "c2", "c3", "c4"],
            "game": ["g"] * 4,
            "half": [1, 1, 2, 2],
            "start_s": [10, 20, 10, 20],
        }
    )
    colours = {
        "c1": {"left": RED, "right": BLUE},
        "c2": {"left": RED, "right": BLUE},
        "c3": {"left": BLUE, "right": RED},
        "c4": {"left": RED, "right": BLUE},  # the half rule says swapped; the kits do not
    }
    monkeypatch.setattr(bench_teams, "side_colours", lambda split, people, clip, n: colours[clip])
    labels: Any = type("L", (), {"people": None})()
    with pytest.raises(EngineError, match="c4"):
        bench_teams.team_identity(Path("."), labels, info, 5, {})
    ident = bench_teams.team_identity(Path("."), labels, info, 5, {"c4": "kit"})
    assert ident.code[("c3", "left")] == 1 and ident.code[("c4", "left")] == 0
    assert ident.decision == {"c1": "agree", "c2": "agree", "c3": "agree", "c4": "kit"}
    ident = bench_teams.team_identity(Path("."), labels, info, 5, {"c4": "half"})
    assert ident.code[("c4", "left")] == 1


# Scoring -------------------------------------------------------------------------------


def rows_table(entries: list[tuple[str, int, int, int, str, int]]) -> pd.DataFrame:
    """``(clip, frame, track_id, gt_id, gt_cls, gt_team)``, all kept."""
    df = pd.DataFrame(entries, columns=["clip", "frame", "track_id", "gt_id", "gt_cls", "gt_team"])
    df["kept"] = True
    return df


def labels_table(teams_: dict[int, str], reason: str = "kit") -> pd.DataFrame:
    role = {t: ("referee" if v == "referee" else "player") for t, v in teams_.items()}
    why = {
        t: "referee_class" if v == "referee" else ("low_margin" if v == "unknown" else reason)
        for t, v in teams_.items()
    }
    return pd.DataFrame(
        {
            "track_id": list(teams_),
            "team": list(teams_.values()),
            "role": [role[t] for t in teams_],
            "reason": [why[t] for t in teams_],
        }
    )


def test_one_mapping_per_run_and_the_shares() -> None:
    rows = rows_table(
        [("c1", f, 1, 10, "player", 1) for f in range(4)]  # A is team 1 here
        + [("c1", f, 2, 11, "player", 0) for f in range(4)]
        + [("c2", f, 3, 12, "player", 1) for f in range(2)]  # but the run says A = 1
        + [("c2", f, 4, 13, "player", 0) for f in range(2)]  # B wrong here: c2 flipped
        + [("c2", f, 5, 14, "player", 0) for f in range(2)]  # unknown
        + [("c2", f, 6, 15, "referee", -2) for f in range(2)]  # leaked to A
        + [("c2", f, 7, -1, "none", -1) for f in range(2)]  # unmatched, labelled B
    )
    lab = labels_table({1: "A", 2: "B", 3: "B", 4: "A", 5: "unknown", 6: "A", 7: "B"})
    sc = bench_teams.score_run(rows, lab)
    m = bench_teams.metrics(sc, load_config().selection, 25.0, 1)
    assert m["field_rows"] == 14
    assert m["correct"] == pytest.approx(8 / 14)
    assert m["wrong"] == pytest.approx(4 / 14)
    assert m["unknown"] == pytest.approx(2 / 14)
    assert m["U"] == pytest.approx((8 - 2 * 4) / 14)
    assert m["referee_leak"] == 1.0 and m["unmatched_ab"] == pytest.approx(2 / 16)
    assert m["flips"] == 1 and m["shots"] == 2
    assert m["purity_median"] == 1.0
    assert m["consistency_gap"] == pytest.approx(4 / 12)


def test_changes_count_a_person_moving_between_tracklets_of_two_teams() -> None:
    rows = rows_table(
        [("c1", f, 1, 10, "player", 0) for f in range(3)]
        + [("c1", f, 2, 10, "player", 0) for f in range(3, 6)]  # same person, new tracklet
        + [("c1", f, 3, 11, "player", 1) for f in range(6)]
    )
    sc = bench_teams.score_run(rows, labels_table({1: "A", 2: "B", 3: "B"}))
    assert sc.counts["changes"] == 1 and sc.counts["changes_same_track"] == 0
    assert sc.counts["person_rows"] == 12


def test_the_impurity_ceiling_counts_rows_off_the_tracklet_majority() -> None:
    rows = rows_table(
        [("c1", f, 1, 10, "player", 0) for f in range(5)]
        + [("c1", f, 1, 11, "player", 1) for f in range(5, 7)]  # a switch to team 1
    )
    imp = bench_teams.impurity(rows)
    assert imp["impure_rows"] == 2 and imp["impure_of"] == 7


def as_scored(correct: int, wrong: int, n: int = 100) -> Scored:
    return Scored(Counter(n_field=n, field_correct=correct, field_assigned=correct + wrong))


def test_logo_picks_the_best_u_on_the_other_games_with_enough_coverage() -> None:
    sel = load_config().selection
    games = ["2", "3", "5"]
    # Point 0: full coverage, 90 right; point 1: 79 assigned, all right (U higher, but
    # coverage under 0.8); point 2: 85 assigned, 84 right.
    points = [
        {g: as_scored(90, 10) for g in games},
        {g: as_scored(79, 0) for g in games},
        {g: as_scored(84, 1) for g in games},
    ]
    assert bench_teams.logo_choice(points, games, sel) == {g: 2 for g in games}


def arm(u_by_game: dict[str, int]) -> bench_teams.ArmResult:
    scores = {g: as_scored(c, 0) for g, c in u_by_game.items()}
    scores[bench_teams.POOLED] = bench_teams.pool([scores[g] for g in u_by_game])
    return bench_teams.ArmResult("x", scores, {}, {}, {})


def test_the_feature_rule_keeps_the_incumbent_takes_a_clear_winner_or_a_simpler_tie() -> None:
    cfg = load_config()
    games = ["2", "3", "5"]
    runtime = {"T0": 1.0, "T1": 10.0, "T2": 1.0, "T3": 10.0}
    base = {
        "T0": arm({"2": 80, "3": 80, "5": 80}),
        "T1": arm({"2": 90, "3": 90, "5": 90}),
        "T2": arm({"2": 85, "3": 85, "5": 85}),
        "T3": arm({"2": 90, "3": 90, "5": 90}),
    }
    # Runtime rule: T2 is under 2 points behind? No (5 points): T3 stays.
    assert bench_teams.recommend_feature(base, cfg, runtime, games)[0] == "T3"
    tie = {**base, "T2": arm({"2": 90, "3": 89, "5": 90})}
    assert bench_teams.recommend_feature(tie, cfg, runtime, games)[0] == "T2"
    clear = {**base, "T1": arm({"2": 95, "3": 93, "5": 89})}
    assert bench_teams.recommend_feature(clear, cfg, {k: 10.0 for k in runtime}, games)[0] == "T1"
    # A tie in the pool but more than 2 points down in one game is no tie.
    lopsided = {**base, "T2": arm({"2": 95, "3": 87, "5": 88})}
    choice, notes = bench_teams.recommend_feature(lopsided, cfg, {k: 10.0 for k in runtime}, games)
    assert choice == "T3" and notes == ["T3 stays"]
