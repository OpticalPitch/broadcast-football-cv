"""Per-frame matching of pipeline players to GT players in pitch metres.

GT substitutions that replace a per-player input (team, position) need to know
which GT player a pipeline detection is. Within each frame, pipeline player rows
(referees left out) and GT rows are paired by Hungarian assignment on the
Euclidean distance; a pair counts only within the gate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

FRAME_KEYS = ["split", "clip_id", "frame_idx"]
# GT team labels are sides of the pitch; pitch control needs integer teams.
GT_SIDES = {"left": 0, "right": 1}
MATCH_COLUMNS = [*FRAME_KEYS, "det_row", "gt_row", "gt_x_m", "gt_y_m", "gt_side", "dist_m"]


def match_frame(
    pipe_xy: NDArray[np.float64], gt_xy: NDArray[np.float64], gate_m: float
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    """Pair pipeline and GT players of one frame, at most ``gate_m`` metres apart.

    Pairs beyond the gate cost more than all pairs within it together, so the
    assignment keeps as many pairs within the gate as it can, then minimises
    their total distance. Pairs beyond the gate are dropped from the result.

    Args:
        pipe_xy: (N, 2) pipeline positions in pitch metres.
        gt_xy: (M, 2) GT positions in pitch metres.
        gate_m: largest matched distance in metres; ``inf`` for no gate.

    Returns:
        ``(pipe_idx, gt_idx, dist_m)``, one entry per pair, rows into the inputs.
    """
    if len(pipe_xy) == 0 or len(gt_xy) == 0:
        return np.empty(0, np.intp), np.empty(0, np.intp), np.empty(0)
    dist = cdist(pipe_xy, gt_xy)
    within = dist <= gate_m
    cost = np.where(within, dist, float(dist[within].sum()) + 1.0)
    rows, cols = linear_sum_assignment(cost)
    keep = within[rows, cols]
    return rows[keep], cols[keep], dist[rows[keep], cols[keep]]


def match_players(
    detections: pd.DataFrame, gt_detections: pd.DataFrame, gate_m: float
) -> pd.DataFrame:
    """Matched pairs of pipeline player rows and GT rows, frame by frame.

    Args:
        detections: rows of ``detections_soccana_tvcalib.parquet``; referee rows
            (``is_referee``) are not matched.
        gt_detections: rows of ``detections_gt_full.parquet``, ``team`` is
            ``'left'``, ``'right'`` or None.
        gate_m: largest matched distance in metres.

    Returns:
        ``MATCH_COLUMNS``, one row per pair. ``det_row`` and ``gt_row`` are row
        positions in ``detections`` and ``gt_detections``; ``gt_side`` is the GT
        team as ``GT_SIDES`` id, -1 when the GT row has none.
    """
    det = detections.reset_index(drop=True)
    gt = gt_detections.reset_index(drop=True)
    gt_frames = {key: g.index.to_numpy() for key, g in gt.groupby(FRAME_KEYS)}
    gt_xy = gt[["x_m", "y_m"]].to_numpy()
    det_xy = det[["x_m", "y_m"]].to_numpy()

    parts: list[pd.DataFrame] = []
    for key, g in det[~det["is_referee"].astype(bool)].groupby(FRAME_KEYS):
        gt_rows = gt_frames.get(key)
        if gt_rows is None:
            continue
        det_rows = g.index.to_numpy()
        p, q, d = match_frame(det_xy[det_rows], gt_xy[gt_rows], gate_m)
        if len(p) == 0:
            continue
        pairs = pd.DataFrame(
            {"det_row": det_rows[p], "gt_row": gt_rows[q], "dist_m": d}
        ).sort_values("det_row")
        parts.append(pairs.assign(**dict(zip(FRAME_KEYS, key, strict=True))))
    if not parts:
        return pd.DataFrame(columns=MATCH_COLUMNS)

    m = pd.concat(parts, ignore_index=True)
    matched_gt = gt.loc[m["gt_row"]]
    m["gt_x_m"] = matched_gt["x_m"].to_numpy()
    m["gt_y_m"] = matched_gt["y_m"].to_numpy()
    m["gt_side"] = matched_gt["team"].map(GT_SIDES).fillna(-1).astype(np.int64).to_numpy()
    return m[MATCH_COLUMNS]


def match_stats(
    matches: pd.DataFrame, detections: pd.DataFrame, gt_detections: pd.DataFrame
) -> dict[str, float]:
    """How much of each side the matching covers, and how far apart pairs are.

    Returns:
        ``match_rate_pipe`` (matched pipeline player rows over all of them),
        ``match_rate_gt`` (matched GT rows over GT rows in frames that have
        pipeline players) and ``median_match_m`` (NaN without pairs).
    """
    players = detections[~detections["is_referee"].astype(bool)]
    frames = players[FRAME_KEYS].drop_duplicates()
    n_gt = len(gt_detections.merge(frames, on=FRAME_KEYS, how="inner"))
    n = len(matches)
    return {
        "match_rate_pipe": n / len(players) if len(players) else float("nan"),
        "match_rate_gt": n / n_gt if n_gt else float("nan"),
        "median_match_m": float(np.median(matches["dist_m"])) if n else float("nan"),
    }
