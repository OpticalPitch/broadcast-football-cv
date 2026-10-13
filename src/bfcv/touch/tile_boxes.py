"""Player boxes from a tile around the ball, added to the tracker's boxes (NB step D2).

The tracker misses the touching player in about a tenth of the labelled touches; a
detection on a tile around the ball, at twice the scale, finds most of them. A tile box
is added to a frame where the tracker has no box on the same player, and takes an id
that holds from one frame to the next, since the attribution reads a player over
neighbouring frames.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.interfaces import Detector, Image
from bfcv.io import ClipInfo
from bfcv.touch.player_boxes import PLAYER_BOX_COLUMNS, iou_xyxy

_BOX = ["x1_px", "y1_px", "x2_px", "y2_px"]


@dataclass(frozen=True)
class TileBoxConfig:
    """The tile and the boxes taken from it.

    Attributes:
        tile_px: square tile side in frame pixels.
        overlap_iou: a tile box is added to a frame if it overlaps no tracker box of the
            frame with this IoU or more.
        link_min_iou: an added box takes the id of an added box of the previous frame
            from this IoU on.
        first_id: first id of an added box in a clip; the tracker's ids lie below it.
    """

    tile_px: int
    overlap_iou: float
    link_min_iou: float
    first_id: int


@dataclass(frozen=True)
class TileRelinkConfig:
    """Ids for the added boxes from the tracker's tracks (NB step D3).

    Attributes:
        first_id: ids from here on are added boxes; new ids start here again per clip.
        track_frames: a track is looked for up to this many frames before and after.
        track_min_iou: an added box takes a track's id from this IoU with the track's
            box on that frame.
        link_min_iou: without a track, an added box takes the id of an added box of the
            previous frame from this IoU on.
    """

    first_id: int
    track_frames: int
    track_min_iou: float
    link_min_iou: float


def tile_origin(
    ball_xy_px: tuple[float, float], width: int, height: int, tile_px: int
) -> tuple[int, int]:
    """Top-left ``(x, y)`` pixel of the tile centred on the ball, moved inside the frame.

    A frame smaller than the tile along an axis starts the tile at 0 there.
    """
    x = int(round(ball_xy_px[0] - tile_px / 2))
    y = int(round(ball_xy_px[1] - tile_px / 2))
    return max(0, min(x, width - tile_px)), max(0, min(y, height - tile_px))


def link_ids(
    prev_bbox_px: NDArray[np.float64],
    prev_ids: NDArray[np.int64],
    bbox_px: NDArray[np.float64],
    min_iou: float,
    next_id: int,
) -> tuple[NDArray[np.int64], int]:
    """Ids of a frame's added boxes, carried from the previous frame's where they overlap.

    Pairs are taken one to one, largest IoU first, from ``min_iou`` on; a box without a
    pair gets a new id, in box order.

    Args:
        prev_bbox_px: (M, 4) xyxy boxes added on the previous frame.
        prev_ids: (M,) their ids.
        bbox_px: (N, 4) xyxy boxes added on this frame.
        min_iou: lowest IoU of a pair.
        next_id: the next unused id.

    Returns:
        (N,) int64 ids and the next unused id after them.
    """
    ids = np.full(len(bbox_px), -1, dtype=np.int64)
    if len(bbox_px) and len(prev_bbox_px):
        iou = iou_xyxy(bbox_px, prev_bbox_px)
        taken: set[int] = set()
        for flat in np.argsort(-iou, axis=None, kind="stable"):
            i, j = divmod(int(flat), iou.shape[1])
            if iou[i, j] < min_iou:
                break
            if ids[i] < 0 and j not in taken:
                ids[i] = prev_ids[j]
                taken.add(j)
    for i in np.flatnonzero(ids < 0):
        ids[i] = next_id
        next_id += 1
    return ids, next_id


def add_tile_boxes(
    clip: ClipInfo,
    tracked: pd.DataFrame,
    frames: Sequence[int],
    ball_xy_px: Mapping[int, tuple[float, float]],
    load: Callable[[int], Image | None],
    detector: Detector,
    config: TileBoxConfig,
) -> pd.DataFrame:
    """One clip's tracker boxes with the boxes of a tile around the ball added.

    Args:
        clip: the clip.
        tracked: the tracker's ``PLAYER_BOX_COLUMNS`` rows of the clip; kept as they are.
        frames: frame indices, ascending. A frame without a ball position or without an
            image gets no tile.
        ball_xy_px: frame_idx -> ball centre in image pixels.
        load: frame_idx -> (H, W, 3) BGR image, None if the frame is missing.
        detector: run on the tile; every box it gives counts as a player.
        config: tile size, overlap bound and ids.

    Returns:
        ``PLAYER_BOX_COLUMNS``, by frame, the tracker's rows before the added ones.
    """
    if len(tracked) and int(tracked["track_id"].max()) >= config.first_id:
        raise ValueError(
            f"first_id {config.first_id} is not above the tracker's ids "
            f"(up to {int(tracked['track_id'].max())}) in {clip.clip_id}"
        )
    tracked_of = {
        int(f): rows[_BOX].to_numpy(dtype=np.float64) for f, rows in tracked.groupby("frame_idx")
    }
    next_id = config.first_id
    prev_frame: int | None = None
    prev_bbox = np.zeros((0, 4))
    prev_ids = np.zeros(0, dtype=np.int64)
    parts: list[pd.DataFrame] = [tracked[PLAYER_BOX_COLUMNS]]
    for frame in frames:
        frame = int(frame)
        ball = ball_xy_px.get(frame)
        image = None if ball is None else load(frame)
        if ball is None or image is None:
            continue
        height, width = image.shape[:2]
        x, y = tile_origin(ball, width, height, config.tile_px)
        crop = np.ascontiguousarray(image[y : y + config.tile_px, x : x + config.tile_px])
        dets = detector.detect(crop, frame)
        bbox = dets.bbox_xyxy_px + np.array([x, y, x, y], dtype=np.float64)
        score = dets.score
        on_frame = tracked_of.get(frame)
        if on_frame is not None and len(bbox):
            new = iou_xyxy(bbox, on_frame).max(axis=1) < config.overlap_iou
            bbox, score = bbox[new], score[new]
        if prev_frame != frame - 1:
            prev_bbox, prev_ids = np.zeros((0, 4)), np.zeros(0, dtype=np.int64)
        ids, next_id = link_ids(prev_bbox, prev_ids, bbox, config.link_min_iou, next_id)
        prev_frame, prev_bbox, prev_ids = frame, bbox, ids
        parts.append(
            pd.DataFrame(
                {
                    "split": clip.split,
                    "clip_id": clip.clip_id,
                    "action_class": clip.action_class,
                    "frame_idx": frame,
                    "track_id": ids,
                    "x1_px": bbox[:, 0],
                    "y1_px": bbox[:, 1],
                    "x2_px": bbox[:, 2],
                    "y2_px": bbox[:, 3],
                    "conf": score,
                }
            )[PLAYER_BOX_COLUMNS]
        )
    table = pd.concat([p for p in parts if len(p)] or parts[:1], ignore_index=True)
    table = table.astype({"frame_idx": "int64", "track_id": "int64"})
    return table.sort_values("frame_idx", kind="stable", ignore_index=True)


def relink_ids(rows: pd.DataFrame, config: TileRelinkConfig) -> pd.DataFrame:
    """One clip's box table with the added boxes named by the tracker's tracks.

    Frame by frame: an added box takes the id of a track that has no box on the frame
    and has one within ``track_frames`` frames that overlaps it; pairs are one to one,
    nearest frame first (the earlier one at equal distance), then largest IoU. An added
    box without a track takes the id of an added box of the previous frame
    (``link_ids``) unless that id is already on the frame, else a new id.

    Args:
        rows: ``PLAYER_BOX_COLUMNS`` rows of one clip, as ``add_tile_boxes`` wrote them:
            ids from ``first_id`` on are added boxes.
        config: reach and bounds.

    Returns:
        The rows in their order with ``track_id`` replaced on the added boxes.
    """
    is_added = (rows["track_id"] >= config.first_id).to_numpy()
    frame_idx = rows["frame_idx"].to_numpy(dtype=np.int64)
    bbox = rows[_BOX].to_numpy(dtype=np.float64)
    new_ids = rows["track_id"].to_numpy(dtype=np.int64).copy()
    tracks: dict[int, NDArray[np.int64]] = {}  # frame -> row positions of tracker boxes
    added: dict[int, NDArray[np.int64]] = {}  # frame -> row positions of added boxes
    for group, mask in ((tracks, ~is_added), (added, is_added)):
        positions = np.flatnonzero(mask)
        for f in np.unique(frame_idx[positions]):
            group[int(f)] = positions[frame_idx[positions] == f]

    next_id = config.first_id
    prev_frame: int | None = None
    for f in sorted(added):
        rows_f = added[f]
        boxes = bbox[rows_f]
        on_frame = {int(t) for t in new_ids[tracks[f]]} if f in tracks else set()
        ids = np.full(len(rows_f), -1, dtype=np.int64)

        # (frame distance, -IoU, added box, track) of every box and track that can pair,
        # at the nearest frame on which they overlap.
        candidates: list[tuple[int, float, int, int]] = []
        seen: set[tuple[int, int]] = set()
        for dist in range(1, config.track_frames + 1):
            for g in (f - dist, f + dist):
                if g not in tracks:
                    continue
                iou = iou_xyxy(boxes, bbox[tracks[g]])
                for i, j in zip(*np.nonzero(iou >= config.track_min_iou), strict=True):
                    track = int(new_ids[tracks[g][j]])
                    if track in on_frame or (int(i), track) in seen:
                        continue
                    seen.add((int(i), track))
                    candidates.append((dist, -float(iou[i, j]), int(i), track))
        for _, _, i, track in sorted(candidates):
            if ids[i] < 0 and track not in on_frame:
                ids[i] = track
                on_frame.add(track)

        rest = np.flatnonzero(ids < 0)
        prev = added[prev_frame] if prev_frame == f - 1 else np.zeros(0, dtype=np.int64)
        prev = prev[[int(t) not in on_frame for t in new_ids[prev]]]
        ids[rest], next_id = link_ids(
            bbox[prev], new_ids[prev], boxes[rest], config.link_min_iou, next_id
        )
        new_ids[rows_f] = ids
        prev_frame = f
    return rows.assign(track_id=new_ids.astype(rows["track_id"].dtype))
