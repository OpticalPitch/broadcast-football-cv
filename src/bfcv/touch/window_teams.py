"""Teams of the pipeline's player boxes over a touch label window (NC1).

The applications take a player's team from the labels. ``assign_window_teams`` runs the
pipeline's team assigner on the tracks of one window instead, the window being its clip.
``paired_sides`` names each box by the ground-truth box it is paired with, for the eval
and for the applications run with the label teams on pipeline boxes (NC3, level L1).
The scoring maps each cluster of a clip to the side most of its boxes are on.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from bfcv.interfaces import Detections, Image, TeamAssigner, Tracks
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.labels import TouchLabel
from bfcv.touch.player_boxes import PLAYER_BOX_COLUMNS

# The box table with the team cluster of the box's track (-1 without one), and the
# ground-truth box it is paired with on its frame and that box's side (-1 and empty
# without a pair).
TEAM_COLUMNS = [*PLAYER_BOX_COLUMNS, "team", "gt_track_id", "gt_side"]


def window_tracks(rows: pd.DataFrame) -> Tracks:
    """The tracked boxes of one clip's box table as ``Tracks``, in table order.

    Args:
        rows: ``PLAYER_BOX_COLUMNS`` rows of one clip, ``track_id >= 0`` only.
    """
    detections = Detections(
        frame_idx=rows["frame_idx"].to_numpy(dtype=np.int64),
        bbox_xyxy_px=rows[["x1_px", "y1_px", "x2_px", "y2_px"]].to_numpy(dtype=np.float64),
        score=rows["conf"].to_numpy(dtype=np.float64),
        class_id=np.zeros(len(rows), dtype=np.int64),
    )
    return Tracks(detections=detections, track_id=rows["track_id"].to_numpy(dtype=np.int64))


def assign_window_teams(
    rows: pd.DataFrame, assigner: TeamAssigner, images: Mapping[int, Image]
) -> np.ndarray:
    """Team cluster of every box of one clip's window, fitted on its tracks only.

    Args:
        rows: ``PLAYER_BOX_COLUMNS`` rows of one clip.
        assigner: the team assigner.
        images: frame_idx -> (H, W, 3) BGR frame.

    Returns:
        (N,) int64 cluster per row; -1 for a box without a track id or a track the
        assigner gave no team.
    """
    team = np.full(len(rows), -1, dtype=np.int64)
    tracked = np.flatnonzero(rows["track_id"].to_numpy() >= 0)
    if len(tracked) == 0:
        return team
    labels = assigner.assign(window_tracks(rows.iloc[tracked]), images)
    team[tracked] = labels.team
    return team


def paired_sides(
    rows: pd.DataFrame, pairs: pd.DataFrame, gt: Mapping[int, Sequence[GtBox]]
) -> tuple[np.ndarray, list[str | None]]:
    """The ground-truth box each box of one clip is paired with, and its side.

    Args:
        rows: ``PLAYER_BOX_COLUMNS`` rows of one clip.
        pairs: ``player_boxes.PAIR_COLUMNS`` rows of the clip (``bfcv eval
            nb_player_boxes``); they hold tracked boxes only.
        gt: the clip's ground-truth boxes by frame.

    Returns:
        (N,) int64 ground-truth track id per row (-1 without a pair) and the side of
        that box (None without a pair or without a side).
    """
    gt_id = {
        (int(f), int(t)): int(g)
        for f, t, g in pairs[["frame_idx", "track_id", "gt_track_id"]].itertuples(index=False)
    }
    side = {(f, b.track_id): b.team for f, boxes in gt.items() for b in boxes}
    ids = np.full(len(rows), -1, dtype=np.int64)
    sides: list[str | None] = [None] * len(rows)
    for i, (frame, track) in enumerate(rows[["frame_idx", "track_id"]].itertuples(index=False)):
        g = gt_id.get((int(frame), int(track))) if track >= 0 else None
        if g is not None:
            ids[i] = g
            sides[i] = side.get((int(frame), g))
    return ids, sides


def cluster_sides(table: pd.DataFrame) -> dict[int, str]:
    """Per cluster of one clip, the side most of its paired boxes are on.

    Ties go to the side that sorts first, so the map does not depend on row order.
    """
    scored = table[(table["team"] >= 0) & table["gt_side"].notna()]
    counts = scored.groupby(["team", "gt_side"]).size().reset_index(name="n")
    counts = counts.sort_values(["team", "n", "gt_side"], ascending=[True, False, True])
    return {
        int(t): str(s)
        for t, s in counts.drop_duplicates("team")[["team", "gt_side"]].itertuples(index=False)
    }


def team_purity(table: pd.DataFrame) -> dict[str, float]:
    """Purity and lift of one clip over its paired boxes with a team and a side.

    Purity is the share of these boxes on their cluster's side; lift is purity minus
    the share of the larger side, what the clusters add over one team for all (as H1).

    Returns:
        ``n`` (boxes counted), ``purity``, ``lift``; NaN without a box.
    """
    scored = table[(table["team"] >= 0) & table["gt_side"].notna()]
    if scored.empty:
        return {"n": 0.0, "purity": float("nan"), "lift": float("nan")}
    sides = cluster_sides(table)
    right = (scored["team"].map(sides) == scored["gt_side"]).mean()
    larger = scored["gt_side"].value_counts(normalize=True).max()
    return {"n": float(len(scored)), "purity": float(right), "lift": float(right - larger)}


def touch_teams(table: pd.DataFrame, touches: Sequence[TouchLabel]) -> list[dict[str, object]]:
    """Whether the touching player's box has the right team, per labelled touch.

    The box is the pipeline box paired with the labelled player's ground-truth box on
    the touch frame. The first touch of a clip is its kick.

    Returns:
        One row per touch with a labelled player: ``kick`` (bool), ``status`` (``no
        box``, ``no team``, ``no side`` or ``scored``) and ``right`` (bool, False
        unless scored).
    """
    sides = cluster_sides(table)
    by_key = {
        (int(f), int(g)): (int(t), s)
        for f, g, t, s in table.loc[
            table["gt_track_id"] >= 0, ["frame_idx", "gt_track_id", "team", "gt_side"]
        ].itertuples(index=False)
    }
    out: list[dict[str, object]] = []
    for i, touch in enumerate(touches):
        if touch.track_id is None:
            continue
        found = by_key.get((touch.frame_idx, int(touch.track_id)))
        if found is None:
            status, right = "no box", False
        elif found[0] < 0:
            status, right = "no team", False
        elif found[1] is None or pd.isna(found[1]):
            status, right = "no side", False
        else:
            status, right = "scored", sides.get(found[0]) == found[1]
        out.append({"kick": i == 0, "status": status, "right": bool(right)})
    return out
