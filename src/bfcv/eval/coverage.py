"""Ball coverage: how many cohort clips get a ball position without help."""

from __future__ import annotations

import pandas as pd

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
