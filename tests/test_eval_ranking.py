"""Ranking test (A4): random sets of clips, ranked by the pipeline and by GT."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from bfcv.eval.clip_level import METRICS
from bfcv.eval.ranking import RankingConfig, ranking_rows, sample_sets, set_ranking

CONFIG = RankingConfig(
    set_size=4,
    n_sets=50,
    top_k=2,
    seed=0,
    primary="pc_in_box",
    pass_rho_median=0.6,
    pass_top_k_overlap=1.5,
)


def _pc(values: dict[str, float], action: str = "Corner") -> pd.DataFrame:
    """One-frame clips where every metric takes the clip's value."""
    return pd.DataFrame(
        [
            {"split": "train", "clip_id": c, "frame_idx": 1, "action_class": action}
            | dict.fromkeys(METRICS, v)
            for c, v in values.items()
        ]
    )


def _values(rows: list[dict[str, object]]) -> dict[tuple[str, str], float]:
    assert {r["check"] for r in rows} == {"ranking_sets"}
    return {(r["variant"], r["metric"]): r["value"] for r in rows}


def test_sample_sets_draws_distinct_clips_per_set() -> None:
    sets = sample_sets(n_clips=12, set_size=5, n_sets=200, seed=3)
    assert sets.shape == (200, 5)
    assert sets.min() >= 0 and sets.max() < 12
    assert all(len(set(row)) == 5 for row in sets.tolist())


def test_sample_sets_is_seeded() -> None:
    a = sample_sets(n_clips=12, set_size=5, n_sets=200, seed=3)
    assert np.array_equal(a, sample_sets(n_clips=12, set_size=5, n_sets=200, seed=3))
    assert not np.array_equal(a, sample_sets(n_clips=12, set_size=5, n_sets=200, seed=4))


def test_identical_order_is_perfect() -> None:
    gt = np.linspace(0.1, 0.8, 8)
    out = set_ranking(gt + 0.1, gt, sample_sets(8, 4, 50, 0), top_k=2)
    assert out["n_sets"] == 50
    assert out["rho_median"] == pytest.approx(1.0)
    assert out["rho_p10"] == pytest.approx(1.0)
    assert out["frac_rho_pos"] == 1.0
    assert out["top_k_overlap_mean"] == 2.0


def test_reversed_order_shares_no_top_clip() -> None:
    gt = np.linspace(0.1, 0.8, 8)
    out = set_ranking(-gt, gt, sample_sets(8, 4, 50, 0), top_k=2)
    assert out["rho_median"] == pytest.approx(-1.0)
    assert out["frac_rho_pos"] == 0.0
    assert out["top_k_overlap_mean"] == 0.0


def test_one_set_matches_scipy_spearman() -> None:
    pipe = np.array([0.30, 0.10, 0.50, 0.20, 0.90, 0.40])
    gt = np.array([0.20, 0.30, 0.60, 0.10, 0.50, 0.40])
    sets = np.array([[0, 2, 3, 4, 5]])
    out = set_ranking(pipe, gt, sets, top_k=2)
    expected = stats.spearmanr(pipe[sets[0]], gt[sets[0]]).statistic
    assert out["rho_median"] == pytest.approx(expected)
    # Pipeline top 2: clips 4 and 2; GT top 2: clips 2 and 4.
    assert out["top_k_overlap_mean"] == 2.0


def test_constant_sets_give_nan_not_a_pass() -> None:
    gt = np.linspace(0.1, 0.8, 8)
    out = set_ranking(np.full(8, 0.5), gt, sample_sets(8, 4, 50, 0), top_k=2)
    assert np.isnan(out["rho_median"])
    assert out["frac_rho_pos"] == 0.0


def test_rows_cover_every_metric_and_stratum() -> None:
    corners = {f"c{i}": 0.1 * i for i in range(5)}
    kicks = {f"k{i}": 0.05 * i for i in range(3)}
    pc = pd.concat([_pc(corners), _pc(kicks, "Direct free-kick")])
    values = _values(ranking_rows(pc, pc, CONFIG))

    assert values["all", "pc_mean/n_clips"] == 8
    assert values["corner", "pc_in_box/n_clips"] == 5
    assert values["corner", "pc_in_box/rho_median"] == pytest.approx(1.0)
    assert values["all", "pc_at_ball/top_k_overlap_mean"] == 2.0
    assert values["all", "pc_in_box/passed"] == 1.0
    # Only the primary metric of the whole cohort carries the verdict.
    assert [k for k in values if k[1].endswith("/passed")] == [("all", "pc_in_box/passed")]
    # A stratum smaller than a set reports its size and nothing else.
    kick_rows = {m for s, m in values if s == "direct_free_kick"}
    assert kick_rows == {f"{m}/n_clips" for m in METRICS}
    assert values["direct_free_kick", "pc_mean/n_clips"] == 3


def test_reversed_pipeline_fails() -> None:
    gt = _pc({f"c{i}": 0.1 * i for i in range(6)})
    pipe = _pc({f"c{i}": 1.0 - 0.1 * i for i in range(6)})
    assert _values(ranking_rows(pipe, gt, CONFIG))["all", "pc_in_box/passed"] == 0.0


def test_pass_needs_both_thresholds() -> None:
    pc = _pc({f"c{i}": 0.1 * i for i in range(6)})
    for strict in [{"pass_rho_median": 1.1}, {"pass_top_k_overlap": 2.5}]:
        cfg = RankingConfig(**{**CONFIG.__dict__, **strict})
        assert _values(ranking_rows(pc, pc, cfg))["all", "pc_in_box/passed"] == 0.0


def test_clips_without_a_value_are_dropped_per_metric() -> None:
    pc = _pc({f"c{i}": 0.1 * i for i in range(6)})
    pipe = pc.copy()
    pipe.loc[pipe["clip_id"] == "c5", "pc_in_box"] = np.nan
    values = _values(ranking_rows(pipe, pc, CONFIG))
    assert values["all", "pc_in_box/n_clips"] == 5
    assert values["all", "pc_mean/n_clips"] == 6


def test_config_reads_the_eval_ranking_section() -> None:
    section = {
        "set_size": 10,
        "n_sets": 10000,
        "top_k": 3,
        "seed": 0,
        "primary": "pc_in_box",
        "pass_rho_median": 0.6,
        "pass_top_k_overlap": 2.0,
    }
    cfg = RankingConfig.from_dict(section)
    assert (cfg.set_size, cfg.n_sets, cfg.top_k, cfg.primary) == (10, 10000, 3, "pc_in_box")
    assert (cfg.pass_rho_median, cfg.pass_top_k_overlap) == (0.6, 2.0)
