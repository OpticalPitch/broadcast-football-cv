"""Clip-level comparison of pipeline pitch control against the GT reference.

Ported from ``clip_means`` and ``compare_clip_level`` in the thesis
``scripts/clip_level_validation.py`` @ ``v1.0-thesis``, which wrote
``clip_level_validation.parquet``. The ~31 frames of a set piece are
near-replicates, so each clip collapses to one mean per metric and clips, not
frames, are compared. Only the columns the per-run checks need are kept (bias,
MAE, Spearman); the thesis bootstrap CI, Wilcoxon test and Pearson are
thesis-grade statistics and stay out of per-run eval. The kept columns use the
thesis operations unchanged, so they reproduce the thesis table bit for bit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["pc_mean", "pc_at_ball", "pc_in_box", "pc_in_third", "pc_area_gt_0p5"]
CLIP_KEYS = ["split", "clip_id"]
CLIP_LEVEL_COLUMNS = ["metric", "n_clips", "mean_pipe", "mean_gt", "bias", "mae", "spearman"]


def clip_means(pc: pd.DataFrame) -> pd.DataFrame:
    """One row per clip, indexed by ``(split, clip_id)``, with the frame mean of each metric.

    Args:
        pc: per-frame pitch control table with ``split``, ``clip_id`` and ``METRICS``.
    """
    return pc.groupby(CLIP_KEYS)[METRICS].mean()


def paired_clip_means(pipe: pd.DataFrame, gt: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clip means of both tables, restricted to their common clips, in sorted order.

    Args:
        pipe: per-frame pipeline pitch control.
        gt: per-frame GT pitch control.
    """
    pipe_c = clip_means(pipe)
    gt_c = clip_means(gt)
    common = pipe_c.index.intersection(gt_c.index)
    return pipe_c.loc[common].sort_index(), gt_c.loc[common].sort_index()


def _compare(pipe: pd.Series, gt: pd.Series, metric: str) -> dict[str, object]:
    diffs = (pipe - gt).to_numpy()
    return {
        "metric": metric,
        "n_clips": diffs.shape[0],
        "mean_pipe": float(pipe.mean()),
        "mean_gt": float(gt.mean()),
        "bias": float(diffs.mean()),
        "mae": float(np.abs(diffs).mean()),
        "spearman": float(stats.spearmanr(pipe.to_numpy(), gt.to_numpy()).statistic),
    }


def clip_level_table(pipe: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    """Paired clip-level comparison, one row per metric in ``METRICS`` order.

    Columns: ``n_clips`` paired clips; ``mean_pipe`` and ``mean_gt`` over clip means;
    ``bias`` mean of pipeline minus GT; ``mae`` mean absolute difference; ``spearman``
    rank correlation of the clip means. All in the metric's own unit (control
    probability or pitch fraction, both in [0, 1]).

    Args:
        pipe: per-frame pipeline pitch control.
        gt: per-frame GT pitch control.
    """
    pipe_c, gt_c = paired_clip_means(pipe, gt)
    return pd.DataFrame([_compare(pipe_c[m], gt_c[m], m) for m in METRICS])
