"""Per-run eval: the five checks listed in the Project 1 plan, nothing more.

1. ``pc_in_box_bias``: clip-level bias of ``pc_in_box`` (pipeline minus GT).
2. ``clip_mae``: clip-level MAE per metric vs GT.
3. ``spearman``: rank correlation of pipeline and GT clip means per metric.
4. ``ball_coverage``: autonomous ball coverage and fallback rate over the cohort.
5. ``gt_substitution``: clip-level MAE with one input replaced by GT, next to the
   plain pipeline MAE on the same clips. So far only the GT ball.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bfcv.eval.clip_level import CLIP_KEYS, clip_level_table
from bfcv.eval.config import EvalConfig
from bfcv.eval.coverage import ball_coverage
from bfcv.eval.substitution import with_gt_ball

Row = dict[str, object]


def _row(check: str, variant: str, metric: str, value: float) -> Row:
    return {"check": check, "variant": variant, "metric": metric, "value": value}


def _on_clips(pc: pd.DataFrame, clips: pd.DataFrame) -> pd.DataFrame:
    """Rows of ``pc`` whose clip is in ``clips``, so variants compare the same clips."""
    if pc.empty:
        return pc
    return pc.merge(clips[CLIP_KEYS].drop_duplicates(), on=CLIP_KEYS, how="inner")


def run_eval(cfg: EvalConfig, repo_root: Path) -> list[Row]:
    """Run the checks and return one row per ``(check, variant, metric)``.

    Args:
        cfg: eval settings; paths resolve against ``repo_root``.
        repo_root: repository root.
    """
    pipe_pc = pd.read_parquet(repo_root / cfg.pitch_control)
    gt_pc = pd.read_parquet(repo_root / cfg.gt_pitch_control)
    detections = pd.read_parquet(repo_root / cfg.detections)
    balls = pd.read_parquet(repo_root / cfg.ball_positions)
    gt_ball = pd.read_parquet(repo_root / cfg.gt_ball)
    cohort = pd.read_parquet(repo_root / cfg.cohort, columns=CLIP_KEYS)

    rows: list[Row] = []
    pipeline = clip_level_table(pipe_pc, gt_pc)
    by_metric = pipeline.set_index("metric")
    rows.append(_row("pc_in_box_bias", "pipeline", "pc_in_box", by_metric.at["pc_in_box", "bias"]))
    rows += [_row("clip_mae", "pipeline", m, v) for m, v in by_metric["mae"].items()]
    rows += [_row("spearman", "pipeline", m, v) for m, v in by_metric["spearman"].items()]
    coverage = ball_coverage(cohort, balls)
    rows += [_row("ball_coverage", "pipeline", k, v) for k, v in coverage.items()]

    sub_pc = _on_clips(with_gt_ball(detections, gt_ball, cfg.pitch_control_model), pipe_pc)
    for variant, table in [("pipeline", pipeline), ("gt_ball", clip_level_table(sub_pc, gt_pc))]:
        rows.append(_row("gt_substitution", variant, "n_clips", table["n_clips"].iloc[0]))
        rows += [
            _row("gt_substitution", variant, m, v)
            for m, v in zip(table["metric"], table["mae"], strict=True)
        ]
    return rows
