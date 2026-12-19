"""The tracklet cut benchmark (section 5.18's one follow-up): config, the cut of one game's
tracklets and the adoption rule, on constructed inputs (no GSR data)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from test_engine_teams import params

from bfcv.engine import bench_team_split as bs
from bfcv.engine import teams
from bfcv.engine.run import EngineError

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "bench_team_split.yaml"
GAMES = ["2", "3", "5"]


def raw() -> dict[str, Any]:
    return yaml.safe_load(CONFIG.read_text())[bs.KIND]


def test_the_config_holds_the_grid_of_section_5_18() -> None:
    cfg = bs.BenchConfig.from_dict("bench_team_split", raw())
    assert cfg.evidence_s == (6.0, 4.0, 3.0, 2.0, 1.0) and cfg.every_s == 0.4


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"surprise": 1}, "unknown keys"),
        ({"evidence_s": [1.0, 2.0]}, "fewest cuts first"),
        ({"evidence_s": []}, "evidence_s"),
        ({"every_s": 0.0}, "split"),
    ],
)
def test_a_bad_config_is_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(EngineError, match=message):
        bs.BenchConfig.from_dict("x", {**raw(), **change})


# One game: tracklets 0 to 5 wear kit A, 6 to 11 kit B, 12 changes from A to B at frame 50.
KIT_A, KIT_B = np.array([1.0, 0.0]), np.array([0.0, 1.0])


def game(referee: bool = False) -> dict[str, Any]:
    frames = list(range(0, 101, 10))
    cands, feats = [], []
    for t in range(13):
        for f in frames:
            kit = KIT_A if t < 6 or (t == 12 and f <= 50) else KIT_B
            cands.append({"track_id": t, "frame": f, "usable": True, "occluded": False})
            feats.append(kit + np.array([0.001, 0.0005]) * (t % 6))
    c, x = pd.DataFrame(cands), np.array(feats)
    p = params()
    f = {"colour": x}
    ids, mean, n = teams.tracklet_features(c, f, p)
    role = ["player"] * 12 + ["referee" if referee else "player"]
    fit = teams.fit_teams(ids, mean, role, np.arange(13) < 12, np.zeros(13, dtype=np.int64), p)
    rows = pd.DataFrame({"track_id": np.repeat(np.arange(13), 101), "frame": list(range(101)) * 13})
    info = pd.DataFrame({"track_id": ids, "role": role})
    return {"rows": rows, "cands": c, "feats": f, "fit": fit, "info": info, "n_crops": n,
            "params": p}  # fmt: skip


def test_only_the_tracklet_that_changes_kit_is_cut_and_each_part_gets_its_team() -> None:
    g = game()
    cut = teams.split_tracklets(**g, split=teams.SplitParams(1.0, 0.4), next_id=50)
    assert cut.parent == {50: 12} and cut.cuts == {12: [56]}
    lab = cut.labels.set_index("track_id")
    assert lab.loc[12, "team"] == "A" and lab.loc[50, "team"] == "B"
    moved = cut.track_id != g["rows"]["track_id"].to_numpy()
    assert g["rows"].loc[moved, "track_id"].unique().tolist() == [12]
    assert g["rows"].loc[moved, "frame"].min() == 56
    before = teams.label(g["fit"], g["info"]["role"].tolist(), g["n_crops"], g["params"])
    same = list(range(12))
    pd.testing.assert_frame_equal(lab.loc[same], before.set_index("track_id").loc[same])


def test_without_a_cut_every_label_is_the_stages_own() -> None:
    g = game()
    cut = teams.split_tracklets(**g, split=teams.SplitParams(6.0, 0.4), next_id=50)
    assert not cut.cuts
    before = teams.label(g["fit"], g["info"]["role"].tolist(), g["n_crops"], g["params"])
    pd.testing.assert_frame_equal(cut.labels, before)
    assert (cut.track_id == g["rows"]["track_id"].to_numpy()).all()


def test_occluded_crops_carry_no_evidence_and_referees_are_never_cut() -> None:
    g = game()
    g["cands"].loc[(g["cands"]["track_id"] == 12) & (g["cands"]["frame"] > 60), "occluded"] = True
    assert not teams.split_tracklets(**g, split=teams.SplitParams(1.0, 0.4), next_id=50).cuts
    ref = game(referee=True)
    assert not teams.split_tracklets(**ref, split=teams.SplitParams(1.0, 0.4), next_id=50).cuts


def test_a_cut_is_right_when_it_separates_two_teams_in_the_truth() -> None:
    rows = pd.DataFrame(
        {
            "track_id": [1] * 4 + [2] * 4 + [3] * 4,
            "frame": [1, 2, 3, 4] * 3,
            "gt_team": [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, -1, -1],
        }
    )
    c = bs.cut_truth(rows, {1: [3], 2: [3], 3: [3]})
    assert c == {"cuts": 3, "right": 1, "same_team": 1, "unmatched": 1}


def table(u: list[float], pt: list[float], impurity: float) -> dict[str, dict[str, float]]:
    out = {g: {"U": a, "U_pt": b} for g, a, b in zip(GAMES, u, pt, strict=True)}
    return {**out, "pooled": {"impurity_ceiling": impurity, "U": 0.0, "U_pt": 0.0}}


def test_adoption_needs_less_impurity_and_both_scores_up_in_every_game() -> None:
    base = table([0.8, 0.9, 0.85], [0.5, 0.7, 0.6], 0.038)
    up = table([0.81, 0.91, 0.86], [0.51, 0.71, 0.61], 0.030)
    assert bs.adopted(base, up, GAMES)["adopted"]
    assert not bs.adopted(base, {**up, "pooled": {"impurity_ceiling": 0.038}}, GAMES)["adopted"]
    for key in ("U", "U_pt"):
        level = {**up, "3": {**up["3"], key: base["3"][key]}}
        assert not bs.adopted(base, level, GAMES)["adopted"]
