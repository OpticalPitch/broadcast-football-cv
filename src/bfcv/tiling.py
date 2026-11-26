"""Tiled detection behind `bfcv.interfaces.Detector`, for objects too small at full frame.

A2: the corner ball is 8 to 12 px wide at 1920 px, about 5 to 8 px at the 1280 input.
Overlapping 640 px tiles run through the inner detector at its own input size (1280,
so a 2x upscale), boxes are shifted back to frame pixels and merged by NMS. Own code,
no SAHI dependency; the inner detector can be any ``Detector``.
"""

from __future__ import annotations

from collections.abc import Mapping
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
    """

    tile_px: int
    overlap: float
    nms_iou: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> TileConfig:
        return cls(
            tile_px=int(d["tile_px"]), overlap=float(d["overlap"]), nms_iou=float(d["nms_iou"])
        )


def _starts(length: int, tile_px: int, stride: int) -> list[int]:
    """Tile starts along one axis; the last tile ends flush with the edge."""
    if length <= tile_px:
        return [0]
    starts = list(range(0, length - tile_px, stride))
    return [*starts, length - tile_px]


def tile_origins(width: int, height: int, tile_px: int, overlap: float) -> NDArray[np.int64]:
    """(K, 2) int64 top-left ``(x, y)`` pixel origins of the tiles, row by row.

    Neighbouring tiles overlap by at least ``overlap * tile_px`` pixels. An image
    smaller than a tile along an axis gets one tile there, cut at the image edge.
    1920x1080 with 640 px tiles and 0.2 overlap gives 4 x 2 = 8 tiles.
    """
    if not 0 <= overlap < 1:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    stride = max(1, int(tile_px * (1 - overlap)))
    xs = _starts(width, tile_px, stride)
    ys = _starts(height, tile_px, stride)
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


class TiledDetector:
    """``Detector`` that runs an inner detector on overlapping tiles of the frame.

    Args:
        inner: the detector run on each tile.
        config: tile layout and merge IoU.
        merge_as: class id to the class whose boxes it is merged with; classes not named
            merge on their own. None (the default) merges every class on its own.
    """

    def __init__(
        self, inner: Detector, config: TileConfig, merge_as: Mapping[int, int] | None = None
    ) -> None:
        self._inner = inner
        self._config = config
        self._merge_as = dict(merge_as or {})

    def detect(self, image: Image, frame_idx: int) -> Detections:
        """Boxes in frame pixels, duplicates from overlapping tiles merged per class."""
        cfg = self._config
        height, width = image.shape[:2]
        parts: list[Detections] = []
        for x, y in tile_origins(width, height, cfg.tile_px, cfg.overlap):
            crop = np.ascontiguousarray(image[y : y + cfg.tile_px, x : x + cfg.tile_px])
            dets = self._inner.detect(crop, frame_idx)
            shift = np.array([x, y, x, y], dtype=np.float64)
            parts.append(
                Detections(
                    frame_idx=dets.frame_idx,
                    bbox_xyxy_px=dets.bbox_xyxy_px + shift,
                    score=dets.score,
                    class_id=dets.class_id,
                )
            )

        bbox = np.concatenate([p.bbox_xyxy_px for p in parts]).reshape(-1, 4)
        score = np.concatenate([p.score for p in parts])
        class_id = np.concatenate([p.class_id for p in parts]).astype(np.int64)
        group = np.array([self._merge_as.get(int(c), int(c)) for c in class_id], dtype=np.int64)
        kept = [np.zeros(0, dtype=np.int64)]
        for c in np.unique(group):
            idx = np.flatnonzero(group == c)
            kept.append(idx[nms(bbox[idx], score[idx], cfg.nms_iou)])
        keep = np.concatenate(kept)
        keep = keep[np.argsort(-score[keep], kind="stable")]
        return Detections(
            frame_idx=np.full(len(keep), frame_idx, dtype=np.int64),
            bbox_xyxy_px=bbox[keep],
            score=score[keep],
            class_id=class_id[keep],
        )
