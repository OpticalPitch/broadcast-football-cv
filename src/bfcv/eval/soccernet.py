"""Per-run SoccerNet eval (research, `python -m bfcv.research_cli eval`): the six checks
listed in the Project 1 plan, nothing more.

1. ``pc_in_box_bias``: clip-level bias of ``pc_in_box`` (pipeline minus GT).
2. ``clip_mae``: clip-level MAE per metric vs GT.
3. ``spearman``: rank correlation of pipeline and GT clip means per metric.
4. ``ball_coverage``: autonomous ball coverage and fallback rate over the cohort,
   and the distance of the autonomous resting balls to the GT resting ball (and of
   the fallback ones, for configs with a fallback). With a per-frame ball track
   (A2), also its frame coverage and per-frame distance to the GT ball.
5. ``gt_substitution``: clip-level MAE with one input replaced by GT, next to the
   plain pipeline MAE on the same clips: GT ball, GT teams, GT positions, GT
   homography. The GT
   teams and GT positions rows also carry the player matching diagnostics. Check 1
   is repeated for every substitution variant.
6. ``ranking_sets``: the A4 ranking test. Random sets of clips ranked by the pipeline
   and by GT, per metric, over all clips and per action class, with the pass verdict
   of the primary metric.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bfcv.eval.clip_level import CLIP_KEYS, clip_level_table
from bfcv.eval.config import EvalConfig
from bfcv.eval.coverage import ball_accuracy, ball_coverage, ball_track_accuracy
from bfcv.eval.gt_homography import fit_cohort_from_labels, load_gt_homographies
from bfcv.eval.matching import match_players, match_stats
from bfcv.eval.ranking import ranking_rows
from bfcv.eval.substitution import (
    with_gt_ball,
    with_gt_homography,
    with_gt_positions,
    with_gt_teams,
    with_pipeline_ball,
)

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
    gt_detections = pd.read_parquet(repo_root / cfg.gt_detections)
    cohort = pd.read_parquet(repo_root / cfg.cohort, columns=CLIP_KEYS)
    gt_homographies = load_gt_homographies(
        repo_root / cfg.gt_homographies,
        lambda: fit_cohort_from_labels(cohort, repo_root / ".env"),
    )

    rows: list[Row] = []
    pipeline = clip_level_table(pipe_pc, gt_pc)
    by_metric = pipeline.set_index("metric")
    rows.append(_row("pc_in_box_bias", "pipeline", "pc_in_box", by_metric.at["pc_in_box", "bias"]))
    rows += [_row("clip_mae", "pipeline", m, v) for m, v in by_metric["mae"].items()]
    rows += [_row("spearman", "pipeline", m, v) for m, v in by_metric["spearman"].items()]
    rows += ranking_rows(pipe_pc, gt_pc, cfg.ranking)
    coverage = ball_coverage(cohort, balls)
    rows += [_row("ball_coverage", "pipeline", k, v) for k, v in coverage.items()]
    accuracy = ball_accuracy(cohort, balls, gt_ball, cfg.ball, cfg.ball_off_m)
    rows += [_row("ball_coverage", "pipeline", k, v) for k, v in accuracy.items()]
    if "autonomous" in balls.columns:  # only configs with a fallback write the column
        fallback = ball_accuracy(cohort, balls, gt_ball, cfg.ball, cfg.ball_off_m, False)
        rows += [_row("ball_coverage", "pipeline", k, v) for k, v in fallback.items()]
    if cfg.ball_track is not None:
        track = pd.read_parquet(repo_root / cfg.ball_track)
        track_accuracy = ball_track_accuracy(cohort, track, gt_ball, cfg.ball_off_m)
        rows += [_row("ball_coverage", "pipeline", k, v) for k, v in track_accuracy.items()]

    pcm = cfg.pitch_control_model
    matches = match_players(detections, gt_detections, cfg.match_gate_m)
    substituted = {
        "gt_ball": with_gt_ball(detections, gt_ball, pcm),
        "gt_teams": with_pipeline_ball(with_gt_teams(detections, matches), balls, pcm),
        "gt_positions": with_pipeline_ball(with_gt_positions(detections, matches), balls, pcm),
        "gt_homography": with_pipeline_ball(
            with_gt_homography(detections, gt_homographies), balls, pcm
        ),
    }
    rows += _substitution_rows("pipeline", pipeline)
    for variant, pc in substituted.items():
        table = clip_level_table(_on_clips(pc, pipe_pc), gt_pc)
        bias = table.set_index("metric").at["pc_in_box", "bias"]
        rows.append(_row("pc_in_box_bias", variant, "pc_in_box", bias))
        rows += _substitution_rows(variant, table)
    stats = match_stats(matches, detections, gt_detections)
    for variant in ["gt_teams", "gt_positions"]:
        rows += [_row("gt_substitution", variant, k, v) for k, v in stats.items()]
    return rows


def _substitution_rows(variant: str, table: pd.DataFrame) -> list[Row]:
    """``n_clips`` and the MAE per metric of one variant's clip-level table."""
    rows = [_row("gt_substitution", variant, "n_clips", table["n_clips"].iloc[0])]
    rows += [
        _row("gt_substitution", variant, m, v)
        for m, v in zip(table["metric"], table["mae"], strict=True)
    ]
    return rows
