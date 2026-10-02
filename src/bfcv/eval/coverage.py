"""Ball coverage: how many cohort clips get a ball position without help, how far the
autonomous ones are from the GT ball, and, for the per-frame ball track, how many
frames it covers and how far it is from the GT ball in each."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bfcv.ball import BallConfig

CLIP_KEYS = ["split", "clip_id"]


def ball_coverage(cohort: pd.DataFrame, balls: pd.DataFrame) -> dict[str, float | int]:
    """Autonomous ball coverage and fallback rate over the cohort's clips.

    A clip is autonomous if its ball row has ``autonomous`` True, fallback if False.
    Ball tables without the ``autonomous`` column (the thesis schema, which had no
    fallback) count every row as autonomous. Cohort clips without a ball row are
    neither. Rates are fractions of the cohort, in [0, 1].

    Args:
        cohort: one or more rows per clip, with ``split`` and ``clip_id``.
        balls: at most one row per clip, with ``split``, ``clip_id`` and optionally
            ``autonomous``.
    """
    clips = pd.MultiIndex.from_frame(cohort[CLIP_KEYS].drop_duplicates())
    n_cohort = len(clips)
    n_autonomous = n_fallback = 0
    if not balls.empty:
        in_cohort = pd.MultiIndex.from_frame(balls[CLIP_KEYS]).isin(clips)
        if "autonomous" in balls.columns:
            auto = balls["autonomous"].astype(bool)
        else:
            auto = pd.Series(True, index=balls.index)
        auto = auto[in_cohort]
        n_autonomous, n_fallback = int(auto.sum()), int((~auto).sum())
    return {
        "n_cohort": n_cohort,
        "n_autonomous": n_autonomous,
        "autonomous_coverage": n_autonomous / n_cohort if n_cohort else 0.0,
        "n_fallback": n_fallback,
        "fallback_rate": n_fallback / n_cohort if n_cohort else 0.0,
    }


def gt_resting_ball(gt_ball: pd.DataFrame, cfg: BallConfig) -> pd.DataFrame:
    """GT resting ball per clip: median over the rest window, else over all GT frames.

    The window is frames ``cfg.rest_frame..cfg.rest_window_end``, the frames the
    pipeline's resting ball is taken from. Frames without a GT ball are skipped.

    Args:
        gt_ball: per-frame GT ball, ``split, clip_id, frame_idx, ball_x_m, ball_y_m``
            in pitch metres.
        cfg: the rest window.

    Returns:
        ``ball_x_m, ball_y_m`` in pitch metres, indexed by ``split, clip_id``.
    """
    gt = gt_ball.dropna(subset=["ball_x_m", "ball_y_m"])
    in_window = gt["frame_idx"].between(cfg.rest_frame, cfg.rest_window_end)
    window = gt[in_window].groupby(CLIP_KEYS)[["ball_x_m", "ball_y_m"]].median()
    every = gt.groupby(CLIP_KEYS)[["ball_x_m", "ball_y_m"]].median()
    return window.combine_first(every)


def ball_accuracy(
    cohort: pd.DataFrame,
    balls: pd.DataFrame,
    gt_ball: pd.DataFrame,
    cfg: BallConfig,
    off_m: float,
    autonomous: bool = True,
) -> dict[str, float | int]:
    """Distance of the autonomous (or the fallback) resting balls to the GT resting ball.

    Pairs every autonomous cohort clip that has a GT ball (``gt_resting_ball``);
    fallback rows and clips without a GT ball are not paired. With ``autonomous``
    False it pairs the fallback rows instead, and the keys get a ``fallback_``
    prefix. The median error is NaN when nothing is paired.

    Args:
        cohort: one or more rows per clip, with ``split`` and ``clip_id``.
        balls: at most one row per clip, ``x_pitch, y_pitch`` in pitch metres and
            optionally ``autonomous`` (missing: every row is autonomous).
        gt_ball: per-frame GT ball, see ``gt_resting_ball``.
        cfg: the rest window of the GT resting ball.
        off_m: a clip whose error is above this many metres counts as off.
        autonomous: pair the autonomous rows (True) or the fallback rows (False).

    Returns:
        ``n_paired``, ``median_error_m`` (metres) and ``n_off_5m`` (paired clips with
        error above ``off_m``), each prefixed ``fallback_`` for the fallback rows.
    """
    errors = np.empty(0)
    if not balls.empty:
        clips = cohort[CLIP_KEYS].drop_duplicates()
        auto = balls.merge(clips, on=CLIP_KEYS, how="inner")
        if "autonomous" in auto.columns:
            auto = auto[auto["autonomous"].astype(bool) == autonomous]
        elif not autonomous:
            auto = auto.iloc[0:0]
        paired = auto.join(gt_resting_ball(gt_ball, cfg), on=CLIP_KEYS, how="inner")
        errors = np.hypot(
            (paired["x_pitch"] - paired["ball_x_m"]).to_numpy(),
            (paired["y_pitch"] - paired["ball_y_m"]).to_numpy(),
        )
    prefix = "" if autonomous else "fallback_"
    return {
        f"{prefix}n_paired": len(errors),
        f"{prefix}median_error_m": float(np.median(errors)) if len(errors) else float("nan"),
        f"{prefix}n_off_5m": int((errors > off_m).sum()),
    }


def ball_track_accuracy(
    cohort: pd.DataFrame, track: pd.DataFrame, gt_ball: pd.DataFrame, off_m: float
) -> dict[str, float | int]:
    """Per-frame distance of the ball track to the GT ball.

    Pairs every track row of a cohort clip with the GT ball of the same frame; frames
    without a GT ball are not paired. Lost frames count against the coverage and are
    left out of the errors. The median error is NaN when no paired frame is tracked.

    Args:
        cohort: one or more rows per clip, with ``split`` and ``clip_id``.
        track: per-frame ball track, ``split, clip_id, frame_idx, x_m, y_m,
            ball_lost`` in pitch metres.
        gt_ball: per-frame GT ball, ``split, clip_id, frame_idx, ball_x_m, ball_y_m``.
        off_m: a tracked frame whose error is above this many metres counts as off.

    Returns:
        ``track_n_gt_frames`` (paired frames), ``track_frame_coverage`` (fraction of
        them not lost, in [0, 1]), ``track_median_error_m`` (metres, over the tracked
        ones) and ``track_n_off_5m`` (tracked frames with error above ``off_m``).
    """
    keys = [*CLIP_KEYS, "frame_idx"]
    clips = cohort[CLIP_KEYS].drop_duplicates()
    gt = gt_ball.dropna(subset=["ball_x_m", "ball_y_m"])[[*keys, "ball_x_m", "ball_y_m"]]
    paired = track.merge(clips, on=CLIP_KEYS, how="inner").merge(gt, on=keys, how="inner")
    tracked = paired[~paired["ball_lost"].astype(bool)]
    errors = np.hypot(
        (tracked["x_m"] - tracked["ball_x_m"]).to_numpy(),
        (tracked["y_m"] - tracked["ball_y_m"]).to_numpy(),
    )
    n = len(paired)
    return {
        "track_n_gt_frames": n,
        "track_frame_coverage": len(tracked) / n if n else 0.0,
        "track_median_error_m": float(np.median(errors)) if len(errors) else float("nan"),
        "track_n_off_5m": int((errors > off_m).sum()),
    }
