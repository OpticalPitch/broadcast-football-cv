"""GT substitution: rerun pitch control with one pipeline input replaced by GT.

Comparing the clip-level MAE of each substituted run with the plain pipeline run
shows how much of the error that input causes. Implemented so far: the GT ball.
"""

from __future__ import annotations

import pandas as pd

from bfcv.pitch_control import PitchControlConfig, pitch_control_rows

FRAME_KEYS = ["split", "clip_id", "frame_idx"]


def with_gt_ball(
    detections: pd.DataFrame, gt_ball: pd.DataFrame, cfg: PitchControlConfig
) -> pd.DataFrame:
    """Pitch control of the pipeline players and teams with the per-frame GT ball.

    Each frame uses its own GT ball, as the GT reference does (thesis
    ``scripts/run_pc_gt_full.py``), instead of one resting position per clip.
    Frames without a GT ball give no row.

    Args:
        detections: rows of ``detections_soccana_tvcalib.parquet``.
        gt_ball: ``split, clip_id, frame_idx, ball_x_m, ball_y_m`` in pitch metres.
        cfg: pitch control settings.
    """
    balls = gt_ball.set_index(FRAME_KEYS)[["ball_x_m", "ball_y_m"]]
    parts = []
    for key, frame in detections.groupby(FRAME_KEYS):
        if key not in balls.index:
            continue
        bx, by = balls.loc[key]
        parts.append(pitch_control_rows(frame, (float(bx), float(by)), cfg))
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)
