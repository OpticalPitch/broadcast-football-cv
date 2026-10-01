"""GT substitution: rerun pitch control with one pipeline input replaced by GT.

Comparing the clip-level MAE of each substituted run with the plain pipeline run
shows how much of the error that input causes: the GT ball, the GT teams, the
GT positions and the GT homography.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bfcv.calibration import project_points
from bfcv.eval.gt_homography import GT_H_COLUMNS
from bfcv.pitch_control import PitchControlConfig, clip_attacking_team, pitch_control_rows

CLIP_KEYS = ["split", "clip_id"]
FRAME_KEYS = ["split", "clip_id", "frame_idx"]


def with_gt_ball(
    detections: pd.DataFrame, gt_ball: pd.DataFrame, cfg: PitchControlConfig
) -> pd.DataFrame:
    """Pitch control of the pipeline players and teams with the per-frame GT ball.

    Each frame uses its own GT ball, as the GT reference does (thesis
    ``scripts/run_pc_gt_full.py``), instead of one resting position per clip.
    Frames without a GT ball give no row. With ``cfg.attack_team == "clip"`` the
    clip's attacking team is voted with each frame's own GT ball.

    Args:
        detections: rows of ``detections_soccana_tvcalib.parquet``.
        gt_ball: ``split, clip_id, frame_idx, ball_x_m, ball_y_m`` in pitch metres.
        cfg: pitch control settings.
    """
    balls_by_clip = {
        key: {
            int(f): (float(x), float(y))
            for f, x, y in g[["frame_idx", "ball_x_m", "ball_y_m"]].itertuples(index=False)
        }
        for key, g in gt_ball.groupby(CLIP_KEYS)
    }
    parts = []
    for key, clip in detections.groupby(CLIP_KEYS):
        clip_balls = balls_by_clip.get(key, {})
        att_team = None
        if cfg.attack_team == "clip":
            assert cfg.attack_gate_m is not None
            att_team = clip_attacking_team(clip, clip_balls, cfg.attack_gate_m)
        for frame_idx, frame in clip.groupby("frame_idx"):
            ball = clip_balls.get(int(frame_idx))
            if ball is None:
                continue
            parts.append(pitch_control_rows(frame, ball, cfg, att_team=att_team))
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def with_pipeline_ball(
    detections: pd.DataFrame, balls: pd.DataFrame, cfg: PitchControlConfig
) -> pd.DataFrame:
    """Pitch control of ``detections`` with each clip's resting pipeline ball.

    The pipeline's own pitch control step, for reruns on substituted detections.
    On unchanged detections it reproduces ``pitch_control_soccana_tvcalib.parquet``.
    Clips without a ball row give no rows.

    Args:
        detections: rows of ``detections_soccana_tvcalib.parquet``, possibly substituted.
        balls: rows of ``ball_positions.parquet``, ``x_pitch, y_pitch`` in pitch metres.
        cfg: pitch control settings.
    """
    ball_by_clip = balls.set_index(CLIP_KEYS)[["x_pitch", "y_pitch"]]
    parts = []
    for key, clip in detections.groupby(CLIP_KEYS):
        if key not in ball_by_clip.index:
            continue
        bx, by = ball_by_clip.loc[key]
        parts.append(pitch_control_rows(clip, (float(bx), float(by)), cfg))
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _majority_side(counts: pd.Series) -> int:
    """The side with the most matched rows, -1 on a tie."""
    winners = counts.index[counts == counts.max()]
    return int(winners[0]) if len(winners) == 1 else -1


def with_gt_teams(detections: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Detections with GT team labels; positions and the player set unchanged.

    Matched player rows take their GT side. Every other player row (unmatched, or
    matched to a GT row without a side) takes the side its KMeans cluster is
    matched to most often within the clip, or -1 when that is a tie or the
    cluster has no matched rows. Referee rows stay -1.

    Args:
        detections: rows of ``detections_soccana_tvcalib.parquet``.
        matches: ``match_players`` output for ``detections``, with ``det_row``
            (row position in ``detections``) and ``gt_side``.
    """
    out = detections.reset_index(drop=True)
    team = out["team_kmeans"].to_numpy().copy()
    players = ~out["is_referee"].astype(bool).to_numpy()
    known = matches[matches["gt_side"] >= 0]
    det_rows = known["det_row"].to_numpy(dtype=np.intp)

    labelled = out.loc[det_rows, [*CLIP_KEYS, "team_kmeans"]].assign(
        gt_side=known["gt_side"].to_numpy()
    )
    counts = labelled.groupby([*CLIP_KEYS, "team_kmeans", "gt_side"]).size()
    if counts.empty:
        cluster_side = pd.Series(dtype=np.int64)
    else:
        cluster_side = counts.unstack("gt_side", fill_value=0).apply(_majority_side, axis=1)

    keys = pd.MultiIndex.from_frame(out.loc[players, [*CLIP_KEYS, "team_kmeans"]])
    team[players] = cluster_side.reindex(keys, fill_value=-1).to_numpy()
    team[det_rows] = known["gt_side"].to_numpy()
    out["team_kmeans"] = team.astype(detections["team_kmeans"].dtype)
    out.index = detections.index
    return out


def with_gt_positions(detections: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Detections with GT positions; teams and the player set unchanged.

    Matched player rows take their GT ``x_m, y_m``. Unmatched rows and referees
    keep the pipeline position, and GT players the pipeline missed are not added,
    so the rung measures localisation error only, not detection recall.

    Args:
        detections: rows of ``detections_soccana_tvcalib.parquet``.
        matches: ``match_players`` output for ``detections``, with ``det_row``
            (row position in ``detections``), ``gt_x_m`` and ``gt_y_m``.
    """
    out = detections.copy()
    det_rows = matches["det_row"].to_numpy(dtype=np.intp)
    for col, gt_col in [("x_m", "gt_x_m"), ("y_m", "gt_y_m")]:
        values = out[col].to_numpy().copy()
        values[det_rows] = matches[gt_col].to_numpy()
        out[col] = values
    return out


def with_gt_homography(detections: pd.DataFrame, gt_homographies: pd.DataFrame) -> pd.DataFrame:
    """Detections re-projected to the pitch with the GT homography of their frame.

    Every row's foot point (bottom centre of its pixel box) is projected with the
    frame's GT homography, all rows of a frame in one call as the pipeline does.
    Frames without a GT homography are dropped. Teams and the rows of a frame are
    unchanged; rows that now land off the pitch are kept.

    Args:
        detections: rows of ``detections_soccana_tvcalib.parquet``, with
            ``x1_px, x2_px, y2_px`` in pixels.
        gt_homographies: ``split, clip_id, frame_idx, h00..h22``, image pixels to
            pitch metres.
    """
    H_by_frame = {
        key: H.reshape(3, 3)
        for key, H in zip(
            gt_homographies[FRAME_KEYS].itertuples(index=False, name=None),
            gt_homographies[GT_H_COLUMNS].to_numpy(dtype=np.float64),
            strict=True,
        )
    }
    parts = []
    for key, frame in detections.groupby(FRAME_KEYS, sort=False):
        H = H_by_frame.get(key)
        if H is None:
            continue
        feet = np.column_stack([(frame["x1_px"] + frame["x2_px"]) / 2, frame["y2_px"]])
        xy = project_points(H, feet)
        parts.append(frame.assign(x_m=xy[:, 0], y_m=xy[:, 1]))
    if not parts:
        return detections.iloc[0:0]
    return pd.concat(parts).sort_index()
