"""Pipeline player boxes over the touch label windows (NB), in place of the labels' boxes.

The touch chain takes its players from the GSR ground-truth boxes. ``track_clip`` runs
the pipeline's player tracker over a window instead, and ``boxes_by_frame`` hands the
result to the chain in the shape the ground-truth boxes have. The scoring pairs the two
per frame by box overlap: how many ground-truth boxes are found, whether the player of a
labelled touch has a box, and how well a pipeline track follows one player.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from bfcv.interfaces import Image, Tracker
from bfcv.io import ClipInfo
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.labels import TouchLabel

# One row per player box and frame. track_id is the pipeline's, -1 for a box the
# tracker gave no id.
PLAYER_BOX_COLUMNS = [
    "split",
    "clip_id",
    "action_class",
    "frame_idx",
    "track_id",
    "x1_px",
    "y1_px",
    "x2_px",
    "y2_px",
    "conf",
]
# One row per pair of a pipeline box and a ground-truth box on a frame.
PAIR_COLUMNS = ["clip_id", "frame_idx", "track_id", "gt_track_id", "iou"]
# Player id of a labelled touch whose player has no pipeline box on the touch frame. No
# track has it, so such a touch is never attributed to the right player.
NO_PIPELINE_BOX = -2
# Role of a pipeline box: the detector's player class holds goalkeepers too.
PIPELINE_ROLE = "player"


def track_clip(
    clip: ClipInfo,
    frames: Sequence[int],
    load: Callable[[int], Image | None],
    tracker: Tracker,
    player_class: int,
) -> pd.DataFrame:
    """Track the players of one clip over ``frames``, in order.

    Args:
        clip: the clip.
        frames: frame indices, ascending; a missing frame is skipped.
        load: frame_idx -> (H, W, 3) BGR image, None if the frame is missing.
        tracker: the player tracker; it is reset first.
        player_class: detector class id of players; other classes are dropped.

    Returns:
        ``PLAYER_BOX_COLUMNS``.
    """
    tracker.reset()
    parts: list[pd.DataFrame] = []
    for frame in frames:
        image = load(int(frame))
        if image is None:
            continue
        tracks = tracker.update(image, int(frame))
        keep = tracks.detections.class_id == player_class
        box = tracks.detections.bbox_xyxy_px[keep]
        parts.append(
            pd.DataFrame(
                {
                    "split": clip.split,
                    "clip_id": clip.clip_id,
                    "action_class": clip.action_class,
                    "frame_idx": int(frame),
                    "track_id": tracks.track_id[keep].astype(np.int64),
                    "x1_px": box[:, 0],
                    "y1_px": box[:, 1],
                    "x2_px": box[:, 2],
                    "y2_px": box[:, 3],
                    "conf": tracks.detections.score[keep],
                }
            )
        )
    if not parts:
        return pd.DataFrame(columns=PLAYER_BOX_COLUMNS)
    return pd.concat(parts, ignore_index=True)[PLAYER_BOX_COLUMNS]


def boxes_by_frame(rows: pd.DataFrame) -> dict[int, list[GtBox]]:
    """One clip's pipeline boxes in the shape of ``gt_boxes.gt_boxes_by_frame``.

    Boxes without a track id are left out: a touch names a player by its id. The
    boxes carry no team.

    Args:
        rows: ``PLAYER_BOX_COLUMNS`` rows of one clip.

    Returns:
        frame_idx -> boxes in table order; frames without a box are absent.
    """
    boxes: dict[int, list[GtBox]] = {}
    tracked = rows[rows["track_id"] >= 0]
    for r in tracked.itertuples(index=False):
        boxes.setdefault(int(r.frame_idx), []).append(
            GtBox(
                int(r.track_id),
                PIPELINE_ROLE,
                float(r.x1_px),
                float(r.y1_px),
                float(r.x2_px),
                float(r.y2_px),
            )
        )
    return dict(sorted(boxes.items()))


def iou_xyxy(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """(len(a), len(b)) intersection over union of two (N, 4) arrays of xyxy boxes."""
    w = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    h = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def iou_matrix(a: Sequence[GtBox], b: Sequence[GtBox]) -> NDArray[np.float64]:
    """(len(a), len(b)) intersection over union of two box lists."""
    if not a or not b:
        return np.zeros((len(a), len(b)))
    pa = np.array([[x.x1_px, x.y1_px, x.x2_px, x.y2_px] for x in a])
    pb = np.array([[x.x1_px, x.y1_px, x.x2_px, x.y2_px] for x in b])
    return iou_xyxy(pa, pb)


def pair_frame(
    pipeline: Sequence[GtBox], gt: Sequence[GtBox], min_iou: float
) -> list[tuple[int, int, float]]:
    """One-to-one pairs of pipeline and ground-truth boxes with the largest total IoU.

    Returns:
        ``(pipeline index, ground-truth index, iou)`` of every pair at ``min_iou`` or more.
    """
    iou = iou_matrix(pipeline, gt)
    if iou.size == 0:
        return []
    p, q = linear_sum_assignment(-iou)
    return [
        (int(i), int(j), float(iou[i, j]))
        for i, j in zip(p, q, strict=True)
        if iou[i, j] >= min_iou
    ]


def pair_clip(
    clip_id: str,
    pipeline: Mapping[int, Sequence[GtBox]],
    gt: Mapping[int, Sequence[GtBox]],
    frames: Sequence[int],
    min_iou: float,
) -> pd.DataFrame:
    """Pairs of one clip over ``frames``.

    Returns:
        ``PAIR_COLUMNS``.
    """
    rows = [
        (clip_id, int(f), pipeline[f][i].track_id, gt[f][j].track_id, iou)
        for f in frames
        if f in pipeline and f in gt
        for i, j, iou in pair_frame(pipeline[f], gt[f], min_iou)
    ]
    out = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    return out.astype({"frame_idx": "int64", "track_id": "int64", "gt_track_id": "int64"})


def paired_track(pairs: pd.DataFrame, frame_idx: int, gt_track_id: int) -> int | None:
    """The pipeline track paired with a ground-truth player on a frame, None for none.

    Args:
        pairs: ``PAIR_COLUMNS`` rows of one clip.
    """
    hit = pairs[(pairs["frame_idx"] == frame_idx) & (pairs["gt_track_id"] == gt_track_id)]
    return None if hit.empty else int(hit["track_id"].iloc[0])


def touches_covered(touches: Sequence[TouchLabel], pairs: pd.DataFrame) -> tuple[int, int]:
    """How many of a clip's labelled touches have their player paired on the touch frame.

    Returns:
        ``(touches with a player id, of those covered)``.
    """
    named = [t for t in touches if t.track_id is not None]
    covered = sum(paired_track(pairs, t.frame_idx, int(t.track_id)) is not None for t in named)
    return len(named), covered


def identity(pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How well pipeline tracks and ground-truth players follow each other.

    Args:
        pairs: ``PAIR_COLUMNS`` rows of any number of clips.

    Returns:
        Two tables. Per ground-truth player: ``clip_id, gt_track_id, n`` (paired
        frames), ``n_tracks`` (pipeline tracks it was paired with) and ``share`` (of
        its paired frames, those on its most frequent pipeline track). Per pipeline
        track: ``clip_id, track_id, n, share`` (those on its most frequent
        ground-truth player).
    """

    def side(key: str, other: str) -> pd.DataFrame:
        counts = pairs.groupby(["clip_id", key, other]).size()
        g = counts.groupby(level=[0, 1])
        out = pd.DataFrame({"n": g.sum(), "n_other": g.size(), "share": g.max() / g.sum()})
        return out.reset_index()

    players = side("gt_track_id", "track_id").rename(columns={"n_other": "n_tracks"})
    tracks = side("track_id", "gt_track_id").drop(columns="n_other")
    return players, tracks


def bridge_labels(
    touches: Sequence[TouchLabel],
    pipeline: Mapping[int, Sequence[GtBox]],
    gt: Mapping[int, Sequence[GtBox]],
    min_iou: float,
) -> list[TouchLabel]:
    """A clip's touch labels with the player named by its pipeline track.

    The labels name ground-truth track ids. Each is replaced by the pipeline track
    paired with that player's ground-truth box on the touch frame, or by
    ``NO_PIPELINE_BOX`` if there is none. A label without a player id keeps none.
    """
    out: list[TouchLabel] = []
    for t in touches:
        if t.track_id is None:
            out.append(t)
            continue
        f = t.frame_idx
        pairs = pair_frame(pipeline.get(f, ()), gt.get(f, ()), min_iou)
        track = next(
            (pipeline[f][i].track_id for i, j, _ in pairs if gt[f][j].track_id == t.track_id),
            NO_PIPELINE_BOX,
        )
        out.append(replace(t, track_id=track))
    return out
