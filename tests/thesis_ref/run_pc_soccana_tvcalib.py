"""Frozen thesis reference for cut point 4. Regression oracle only, do not edit.

``main`` of ``soccernet-setpiece-vision`` @ ``v1.0-thesis`` (8612380),
``scripts/run_pc_soccana_tvcalib.py`` lines 23-34, as a function. The only changes:
the two input tables come in as arguments instead of being read from ``outputs/``,
the result is returned instead of written, the prints are left out, and an empty
result is returned as is (``sort_values`` would raise on it; the thesis never had one).
"""

from __future__ import annotations

import pandas as pd

from thesis_ref.pipeline_core import expand_balls_to_frames, process_track


def pitch_control_table(det: pd.DataFrame, balls_raw: pd.DataFrame) -> pd.DataFrame:
    balls = expand_balls_to_frames(balls_raw, det)
    pc = process_track(det, track_name="soccana_tvcalib", team_col="team_kmeans", balls=balls)
    if pc.empty:
        return pc
    pc = pc.sort_values(["split", "clip_id", "frame_idx"]).reset_index(drop=True)
    return pc
