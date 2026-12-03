"""Tiled detection behind `bfcv.interfaces.Detector`, for objects too small at full frame.

A2: the corner ball is 8 to 12 px wide at 1920 px, about 5 to 8 px at the 1280 input.
Overlapping 640 px tiles run through the inner detector at its own input size (1280,
so a 2x upscale), boxes are shifted back to frame pixels and merged. Own code, no SAHI
dependency; the inner detector can be any ``Detector``.

W2 (audit 2026-12-02): a player cut by an interior tile edge came back twice, whole from
the neighbouring tile and cut from its own, at an IoU of about 0.5 that NMS at 0.7 keeps.
The cut box now goes when a box of another tile holds it (intersection over the cut box,
IoS) and runs on past the edge that cut it. Plain IoS over all boxes would also drop a
player half hidden behind another in a crowded box, so only cut boxes are tested. Tiles
are spread evenly, all neighbours overlapping alike (at 4096 px the last tile overlapped
its neighbour by 914 of 1080 px, the others by 130).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bfcv.interfaces import Detections, Detector, Image


@dataclass(frozen=True)
class TileConfig:
    """Tile layout for ``TiledDetector``.

    Attributes:
        tile_px: square tile side in frame pixels.
        overlap: minimum overlap of neighbouring tiles, fraction of ``tile_px``.
        nms_iou: IoU above which boxes from overlapping tiles are merged.
        seam_px: a box edge this close to an interior tile edge is cut by it.
        seam_ios: a cut box goes when this share of it lies inside a box of another tile
            that runs on past the cutting edge.
    """

    tile_px: int
    overlap: float
    nms_iou: float
    seam_px: float = 2.0
    seam_ios: float = 0.8

    KEYS = frozenset({"tile_px", "overlap", "nms_iou", "seam_px", "seam_ios"})

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> TileConfig:
        if unknown := sorted(set(d) - cls.KEYS):
            raise ValueError(f"tiles: unknown keys {unknown}")
        cfg = cls(
            tile_px=int(d["tile_px"]),
            overlap=float(d["overlap"]),
            nms_iou=float(d["nms_iou"]),
            seam_px=float(d.get("seam_px", 2.0)),
            seam_ios=float(d.get("seam_ios", 0.8)),
        )
        if cfg.seam_px < 0 or not 0 < cfg.seam_ios <= 1:
            raise ValueError("tiles: seam_px at least 0, seam_ios in (0, 1]")
        return cfg


def _starts(length: int, tile_px: int, overlap: float, balanced: bool = True) -> list[int]:
    """Tile starts along one axis: the fewest tiles that overlap by at least ``overlap *
    tile_px``, spread evenly from 0 to flush with the far edge. ``balanced`` False: the
    layout before W2, tiles at a fixed stride and the last one flush with the edge
    (kept for the frozen research dataset build)."""
    if length <= tile_px:
        return [0]
    if not balanced:
        stride = max(1, int(tile_px * (1 - overlap)))
        return [*range(0, length - tile_px, stride), length - tile_px]
    min_overlap = overlap * tile_px
    n = 1 + math.ceil((length - tile_px) / (tile_px - min_overlap) - 1e-9)
    return [round(i * (length - tile_px) / (n - 1)) for i in range(n)]


def tile_origins(
    width: int, height: int, tile_px: int, overlap: float, balanced: bool = True
) -> NDArray[np.int64]:
    """(K, 2) int64 top-left ``(x, y)`` pixel origins of the tiles, row by row.

    Neighbouring tiles overlap by at least ``overlap * tile_px`` pixels, and alike along
    an axis (to a pixel). An image smaller than a tile along an axis gets one tile there,
    cut at the image edge. 1920x1080 with 640 px tiles and 0.2 overlap gives 4 x 2 = 8
    tiles; 4096x1080 with 1080 px tiles and 0.12 overlap gives 5 tiles, 326 px apart.
    ``balanced`` False gives the layout before W2 (``_starts``).
    """
    if not 0 <= overlap < 1:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    xs = _starts(width, tile_px, overlap, balanced)
    ys = _starts(height, tile_px, overlap, balanced)
    return np.array([(x, y) for y in ys for x in xs], dtype=np.int64)


def nms(
    bbox_xyxy_px: NDArray[np.float64], score: NDArray[np.float64], iou: float
) -> NDArray[np.int64]:
    """Greedy non-maximum suppression; indices of the kept boxes, best score first.

    Args:
        bbox_xyxy_px: (N, 4) boxes in pixels.
        score: (N,) scores; ties keep the earlier box.
        iou: a box is dropped if its IoU with a kept box is above this.
    """
    order = np.argsort(-score, kind="stable")
    x1, y1, x2, y2 = bbox_xyxy_px.T
    area = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    keep: list[int] = []
    while len(order) > 0:
        i, rest = int(order[0]), order[1:]
        keep.append(i)
        w = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        h = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = w * h
        union = area[i] + area[rest] - inter
        overlap = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[overlap <= iou]
    return np.array(keep, dtype=np.int64)


def seam_cut(
    bbox_xyxy_px: NDArray[np.float64],
    tile_xyxy_px: NDArray[np.float64],
    image_wh: tuple[int, int],
    seam_px: float,
) -> NDArray[np.bool_]:
    """(N, 4) bool: which of a box's left, top, right and bottom edges lie within
    ``seam_px`` of its tile's edge where that edge is inside the image (a seam).

    Args:
        bbox_xyxy_px: (N, 4) boxes in frame pixels.
        tile_xyxy_px: (N, 4) the tile each box was found in, frame pixels.
        image_wh: the frame's width and height.
    """
    w, h = image_wh
    b, t = bbox_xyxy_px, tile_xyxy_px
    return np.column_stack(
        [
            (b[:, 0] - t[:, 0] <= seam_px) & (t[:, 0] > 0),
            (b[:, 1] - t[:, 1] <= seam_px) & (t[:, 1] > 0),
            (t[:, 2] - b[:, 2] <= seam_px) & (t[:, 2] < w),
            (t[:, 3] - b[:, 3] <= seam_px) & (t[:, 3] < h),
        ]
    )


def seam_duplicates(
    bbox_xyxy_px: NDArray[np.float64],
    tile: NDArray[np.int64],
    tile_xyxy_px: NDArray[np.float64],
    image_wh: tuple[int, int],
    seam_px: float,
    seam_ios: float,
) -> NDArray[np.bool_]:
    """(N,) bool: the boxes that are the cut part of a box another tile holds whole.

    A box is dropped when an edge of it is cut by a seam (``seam_cut``) and a box of
    another tile covers at least ``seam_ios`` of it and runs on past that seam by more
    than ``seam_px``. Two players overlapping in a crowd are not cut boxes, so both stay.

    Args:
        bbox_xyxy_px: (N, 4) boxes of one merge group, frame pixels.
        tile: (N,) the index of the tile each box was found in.
        tile_xyxy_px: (N, 4) that tile, frame pixels.
        image_wh: the frame's width and height.
    """
    n = len(bbox_xyxy_px)
    drop = np.zeros(n, dtype=bool)
    if n < 2:
        return drop
    b, t = bbox_xyxy_px, tile_xyxy_px
    cut = seam_cut(b, t, image_wh, seam_px)
    area = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    for i in np.flatnonzero(cut.any(axis=1) & (area > 0)):
        iw = np.clip(np.minimum(b[i, 2], b[:, 2]) - np.maximum(b[i, 0], b[:, 0]), 0, None)
        ih = np.clip(np.minimum(b[i, 3], b[:, 3]) - np.maximum(b[i, 1], b[:, 1]), 0, None)
        holds = (iw * ih / area[i] >= seam_ios) & (tile != tile[i]) & ~drop
        past = np.ones(n, dtype=bool)  # runs on past every seam that cuts box i
        if cut[i, 0]:
            past &= b[:, 0] < t[i, 0] - seam_px
        if cut[i, 1]:
            past &= b[:, 1] < t[i, 1] - seam_px
        if cut[i, 2]:
            past &= b[:, 2] > t[i, 2] + seam_px
        if cut[i, 3]:
            past &= b[:, 3] > t[i, 3] + seam_px
        drop[i] = bool((holds & past).any())
    return drop


def detect_many(
    detector: Detector, images: Sequence[Image], frame_idx: Sequence[int], batch: int = 1
) -> list[Detections]:
    """``detector.detect`` of each image, in order: in calls of up to ``batch`` images
    through the detector's ``detect_batch`` when it has one and ``batch`` is over 1, else
    one ``detect`` call per image (the reference, and any detector without batches)."""
    if batch < 1:
        raise ValueError(f"batch must be at least 1, got {batch}")
    many = getattr(detector, "detect_batch", None)
    if batch == 1 or many is None:
        return [detector.detect(im, f) for im, f in zip(images, frame_idx, strict=True)]
    out: list[Detections] = []
    for k in range(0, len(images), batch):
        out += many(images[k : k + batch], frame_idx[k : k + batch])
    return out


class TiledDetector:
    """``Detector`` that runs an inner detector on overlapping tiles of the frame.

    Args:
        inner: the detector run on each tile.
        config: tile layout and merge IoU.
        merge_as: class id to the class whose boxes it is merged with; classes not named
            merge on their own. None (the default) merges every class on its own.
        batch: tiles per call of the inner detector's ``detect_batch`` (``detect_many``);
            1 (the default) runs ``detect`` once per tile.
    """

    def __init__(
        self,
        inner: Detector,
        config: TileConfig,
        merge_as: Mapping[int, int] | None = None,
        batch: int = 1,
    ) -> None:
        if batch < 1:
            raise ValueError(f"batch must be at least 1, got {batch}")
        self._inner = inner
        self._config = config
        self._merge_as = dict(merge_as or {})
        self._batch = batch

    def detect(self, image: Image, frame_idx: int) -> Detections:
        """Boxes in frame pixels, duplicates from overlapping tiles merged per class: cut
        parts of a box another tile holds whole first (``seam_duplicates``), then NMS at
        ``nms_iou``."""
        cfg = self._config
        height, width = image.shape[:2]
        parts: list[Detections] = []
        tiles: list[NDArray[np.int64]] = []
        rects = []
        origins = tile_origins(width, height, cfg.tile_px, cfg.overlap)
        crops = [np.ascontiguousarray(image[y : y + cfg.tile_px, x : x + cfg.tile_px])
                 for x, y in origins]  # fmt: skip
        found = detect_many(self._inner, crops, [frame_idx] * len(crops), self._batch)
        for k, ((x, y), crop, dets) in enumerate(zip(origins, crops, found, strict=True)):
            shift = np.array([x, y, x, y], dtype=np.float64)
            parts.append(
                Detections(
                    frame_idx=dets.frame_idx,
                    bbox_xyxy_px=dets.bbox_xyxy_px + shift,
                    score=dets.score,
                    class_id=dets.class_id,
                )
            )
            tiles.append(np.full(len(dets), k, dtype=np.int64))
            rects.append([x, y, x + crop.shape[1], y + crop.shape[0]])

        bbox = np.concatenate([p.bbox_xyxy_px for p in parts]).reshape(-1, 4)
        score = np.concatenate([p.score for p in parts])
        class_id = np.concatenate([p.class_id for p in parts]).astype(np.int64)
        tile = np.concatenate(tiles)
        tile_xyxy = np.asarray(rects, dtype=np.float64).reshape(-1, 4)[tile]
        group = np.array([self._merge_as.get(int(c), int(c)) for c in class_id], dtype=np.int64)
        kept = [np.zeros(0, dtype=np.int64)]
        for c in np.unique(group):
            idx = np.flatnonzero(group == c)
            cut = seam_duplicates(bbox[idx], tile[idx], tile_xyxy[idx], (width, height),
                                  cfg.seam_px, cfg.seam_ios)  # fmt: skip
            idx = idx[~cut]
            kept.append(idx[nms(bbox[idx], score[idx], cfg.nms_iou)])
        keep = np.concatenate(kept)
        keep = keep[np.argsort(-score[keep], kind="stable")]
        return Detections(
            frame_idx=np.full(len(keep), frame_idx, dtype=np.int64),
            bbox_xyxy_px=bbox[keep],
            score=score[keep],
            class_id=class_id[keep],
        )
