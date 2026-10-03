"""Ranking test (A4): does the pipeline rank a set of set pieces as the GT reference does?

Check 3 gives one Spearman over the whole cohort. Here seeded random sets of
``set_size`` clips are each ranked twice, by the pipeline clip means and by the GT
clip means, and the agreement is summarised over the sets. The sets share clips (a
cohort of about 30), so their number is a sampling resolution, not a sample size.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from bfcv.eval.clip_level import CLIP_KEYS, METRICS, paired_clip_means

CHECK = "ranking_sets"
ALL_CLIPS = "all"


@dataclass(frozen=True)
class RankingConfig:
    """Settings of the ranking test, the ``eval.ranking`` section of a config.

    Attributes:
        set_size: clips per set.
        n_sets: number of random sets.
        top_k: size of the top group compared between the two rankings.
        seed: seed of the set sampling.
        primary: metric the pass rule is applied to.
        pass_rho_median: smallest median Spearman over the sets that passes.
        pass_top_k_overlap: smallest mean top-k overlap, in clips, that passes.
    """

    set_size: int
    n_sets: int
    top_k: int
    seed: int
    primary: str
    pass_rho_median: float
    pass_top_k_overlap: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> RankingConfig:
        return cls(
            set_size=int(d["set_size"]),
            n_sets=int(d["n_sets"]),
            top_k=int(d["top_k"]),
            seed=int(d["seed"]),
            primary=str(d["primary"]),
            pass_rho_median=float(d["pass_rho_median"]),
            pass_top_k_overlap=float(d["pass_top_k_overlap"]),
        )


def sample_sets(n_clips: int, set_size: int, n_sets: int, seed: int) -> np.ndarray:
    """(n_sets, set_size) clip indices in ``[0, n_clips)``, no clip twice in a set."""
    rng = np.random.default_rng(seed)
    clips = np.tile(np.arange(n_clips), (n_sets, 1))
    return rng.permuted(clips, axis=1)[:, :set_size]


def _top_k(values: np.ndarray, top_k: int) -> np.ndarray:
    """(n_sets, set_size) mask of each set's ``top_k`` highest values, ties by set order."""
    order = np.argsort(-values, axis=1, kind="stable")[:, :top_k]
    mask = np.zeros(values.shape, dtype=bool)
    np.put_along_axis(mask, order, True, axis=1)
    return mask


def set_ranking(pipe: np.ndarray, gt: np.ndarray, sets: np.ndarray, top_k: int) -> dict[str, float]:
    """Agreement of the pipeline and GT rankings over the sets.

    Returns ``n_sets``; ``rho_median`` and ``rho_p10``, median and 10th percentile of
    the per-set Spearman; ``frac_rho_pos``, fraction of sets with a positive Spearman;
    ``top_k_overlap_mean``, mean number of clips in both top-k groups (0 to ``top_k``,
    highest value first). A set where one side is constant has no Spearman: it is left
    out of the median and percentile and counts as not positive.

    Args:
        pipe: (n_clips,) pipeline clip means of one metric.
        gt: (n_clips,) GT clip means, same clip order.
        sets: (n_sets, set_size) clip indices, from ``sample_sets``.
        top_k: size of the top group.
    """
    p, g = pipe[sets], gt[sets]
    rp, rg = stats.rankdata(p, axis=1), stats.rankdata(g, axis=1)
    rp -= rp.mean(axis=1, keepdims=True)
    rg -= rg.mean(axis=1, keepdims=True)
    norm = np.sqrt((rp**2).sum(axis=1) * (rg**2).sum(axis=1))
    rho = np.divide((rp * rg).sum(axis=1), norm, out=np.full(len(sets), np.nan), where=norm > 0)
    defined = rho[np.isfinite(rho)]
    overlap = (_top_k(p, top_k) & _top_k(g, top_k)).sum(axis=1)
    return {
        "n_sets": float(len(sets)),
        "rho_median": float(np.median(defined)) if defined.size else float("nan"),
        "rho_p10": float(np.percentile(defined, 10)) if defined.size else float("nan"),
        "frac_rho_pos": float((defined > 0).sum() / len(sets)),
        "top_k_overlap_mean": float(overlap.mean()),
    }


def _stratum_name(action_class: str) -> str:
    return action_class.lower().replace(" ", "_").replace("-", "_")


def ranking_rows(
    pipe_pc: pd.DataFrame, gt_pc: pd.DataFrame, cfg: RankingConfig
) -> list[dict[str, object]]:
    """Result rows of the ranking test: ``variant`` the stratum, ``metric`` ``<metric>/<stat>``.

    Strata are ``all`` paired clips and one per ``action_class`` of the pipeline table.
    A clip without a value for a metric is dropped for that metric. A stratum with
    fewer than ``set_size`` clips gives only ``n_clips``. ``<primary>/passed`` (1 or 0)
    is the pass rule on the ``all`` stratum.

    Args:
        pipe_pc: per-frame pipeline pitch control, with ``action_class``.
        gt_pc: per-frame GT pitch control.
        cfg: ranking settings.
    """
    pipe_c, gt_c = paired_clip_means(pipe_pc, gt_pc)
    actions = pipe_pc.groupby(CLIP_KEYS)["action_class"].first().reindex(pipe_c.index)
    strata = {ALL_CLIPS: np.ones(len(pipe_c), dtype=bool)}
    strata |= {_stratum_name(a): (actions == a).to_numpy() for a in sorted(actions.unique())}

    rows: list[dict[str, object]] = []
    for stratum, in_stratum in strata.items():
        for metric in METRICS:
            p = pipe_c.loc[in_stratum, metric].to_numpy()
            g = gt_c.loc[in_stratum, metric].to_numpy()
            paired = np.isfinite(p) & np.isfinite(g)
            p, g = p[paired], g[paired]
            out = {"n_clips": float(len(p))}
            if len(p) >= cfg.set_size:
                sets = sample_sets(len(p), cfg.set_size, cfg.n_sets, cfg.seed)
                out |= set_ranking(p, g, sets, cfg.top_k)
                if stratum == ALL_CLIPS and metric == cfg.primary:
                    out["passed"] = float(
                        out["rho_median"] >= cfg.pass_rho_median
                        and out["top_k_overlap_mean"] >= cfg.pass_top_k_overlap
                    )
            rows += [
                {"check": CHECK, "variant": stratum, "metric": f"{metric}/{k}", "value": v}
                for k, v in out.items()
            ]
    return rows
