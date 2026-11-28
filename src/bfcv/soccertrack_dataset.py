"""The detector dataset of round R3 on SoccerTrack v2 (Project 1 plan, A5, SoccerTrack v2,
step 5).

A ``soccertrack_dataset:`` config takes the hand-corrected CVAT exports of the phase 2
pilots of a ``soccertrack_labels`` config, applies the two cleaning rules of the
labelling plan to the referees, and cuts every 4096 by 1080 panorama frame into the
square tiles the detector runs on. It writes the layout the ``train:`` kind reads
(``train/`` and ``valid/`` with ``_annotations.coco.json`` next to the tiles), the valid
frames whole for scoring (``frames/valid.json``) with their ignore regions
(``ignore/valid.json``), and a manifest with one checksum over all of it.

A test set (step 5b) is a config with only a ``test`` list: the test frames whole with
their labels and ignore regions (``frames/test.*``, ``ignore/test.json``), no tiles, and
its own checksum, so the training dataset stays as it is.

Pixels are video pixels of the labelled frame, or of the tile for the tile files.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv.eval.detection import box_iou

COORDS = ["x1_px", "y1_px", "x2_px", "y2_px"]
SCORED_SPLIT = "valid"
TEST_SPLIT = "test"


@dataclass(frozen=True)
class SoccerTrackDatasetConfig:
    """A ``soccertrack_dataset:`` run.

    Attributes:
        name: config name (file stem).
        labels_config: the ``soccertrack_labels`` config of the pilots, relative to the
            repo root.
        train: pilot names whose corrected exports form the train split.
        valid: pilot names whose corrected exports form the valid split.
        test: pilot names of a test set; with it, train and valid are empty and no tiles
            are written.
        tile_px: square tile side in frame pixels.
        overlap: minimum overlap of neighbouring tiles, fraction of ``tile_px``.
        min_visible: a box goes to a tile, clipped, if at least this share of its area
            lies inside the tile.
        min_new: a tile row or column is left out if it starts less than this share of
            ``tile_px`` after the one before (a frame a few pixels taller than a tile would
            otherwise be cut twice, nearly the same).
        referee_merge_iou: two ``referee`` boxes of a frame overlapping above this IoU
            are one official; one of them is dropped.
        referee_inside_share: a ``referee`` box with more than this share of its area
            inside one player or goalkeeper box of its frame is dropped.
        seed_tol_px: a box is the seed it was pre-labelled as when every coordinate lies
            within this many pixels of the seed's.
        jpeg_quality: quality of the written tiles.
        split_frozen: the split is approved; a ``train:`` run needs it.
        out_dir: where the dataset goes, relative to the repo root.
    """

    name: str
    labels_config: Path
    train: tuple[str, ...]
    valid: tuple[str, ...]
    tile_px: int
    overlap: float
    min_visible: float
    min_new: float
    referee_merge_iou: float
    referee_inside_share: float
    seed_tol_px: float
    jpeg_quality: int
    split_frozen: bool
    out_dir: Path
    test: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> SoccerTrackDatasetConfig:
        s = d["soccertrack_dataset"]
        clean, tiles = s["cleaning"], s["tiles"]
        cfg = cls(
            name=name,
            labels_config=Path(s["labels_config"]),
            train=tuple(str(p) for p in s["train"]),
            valid=tuple(str(p) for p in s["valid"]),
            tile_px=int(tiles["tile_px"]),
            overlap=float(tiles["overlap"]),
            min_visible=float(tiles["min_visible"]),
            min_new=float(tiles["min_new"]),
            referee_merge_iou=float(clean["referee_merge_iou"]),
            referee_inside_share=float(clean["referee_inside_share"]),
            seed_tol_px=float(clean["seed_tol_px"]),
            jpeg_quality=int(s["jpeg_quality"]),
            split_frozen=bool(s["split_frozen"]),
            out_dir=Path(s["out_dir"]),
            test=tuple(str(p) for p in s.get("test", [])),
        )
        if cfg.test:
            if cfg.train or cfg.valid:
                raise ValueError("soccertrack_dataset: a test set names no train or valid pilot")
            if len(set(cfg.test)) != len(cfg.test):
                raise ValueError("soccertrack_dataset: a pilot is named twice")
        elif not cfg.train or not cfg.valid:
            raise ValueError("soccertrack_dataset: train and valid each name a pilot")
        if set(cfg.train) & set(cfg.valid):
            raise ValueError("soccertrack_dataset: a pilot is in train and in valid")
        if len(set(cfg.train)) != len(cfg.train) or len(set(cfg.valid)) != len(cfg.valid):
            raise ValueError("soccertrack_dataset: a pilot is named twice")
        if not (0 < cfg.min_visible <= 1 and 0 <= cfg.overlap < 1 and cfg.tile_px > 0):
            raise ValueError("soccertrack_dataset.tiles: tile_px > 0, overlap in [0, 1), "
                             "min_visible in (0, 1]")  # fmt: skip
        if not 0 <= cfg.min_new < 1 - cfg.overlap:
            raise ValueError("soccertrack_dataset.tiles.min_new must be in [0, 1 - overlap)")
        if not (0 < cfg.referee_merge_iou <= 1 and 0 < cfg.referee_inside_share <= 1):
            raise ValueError("soccertrack_dataset.cleaning: IoU and share in (0, 1]")
        if not 1 <= cfg.jpeg_quality <= 100:
            raise ValueError("soccertrack_dataset.jpeg_quality must be in 1 to 100")
        return cfg

    @property
    def manifest(self) -> Path:
        """Checksums, the split and the cleaning counts."""
        return self.out_dir / "manifest.json"

    @property
    def tiles(self) -> Path:
        """The tile list (the frame list columns of ``bfcv.dataset`` plus the source)."""
        return self.out_dir / "tiles.parquet"

    @property
    def scored_split(self) -> str:
        """The split written whole for scoring: test for a test set, else valid."""
        return TEST_SPLIT if self.test else SCORED_SPLIT

    @property
    def splits(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """Split name and its pilots, in the order they are built."""
        if self.test:
            return ((TEST_SPLIT, self.test),)
        return (("train", self.train), (SCORED_SPLIT, self.valid))

    @property
    def scored_frames(self) -> Path:
        """The scored frames whole, in the frame list columns."""
        return self.out_dir / "frames" / f"{self.scored_split}.parquet"

    @property
    def scored_labels(self) -> Path:
        """The cleaned labels of the whole scored frames, COCO."""
        return self.out_dir / "frames" / f"{self.scored_split}.json"

    @property
    def ignore(self) -> Path:
        """The ignore regions of the whole scored frames, COCO."""
        return self.out_dir / "ignore" / f"{self.scored_split}.json"


def _same_as_seed(box: np.ndarray, seeds: np.ndarray, tol: float) -> bool:
    return bool(len(seeds)) and bool((np.abs(seeds - box).max(axis=1) <= tol).any())


def _inside_share(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n, m): the share of each box of ``a``'s area that lies inside each box of ``b``."""
    ix = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    iy = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.clip(ix, 0, None) * np.clip(iy, 0, None)
    area = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    return inter / np.maximum(area, 1e-9)[:, None]


def clean_referees(
    boxes: pd.DataFrame,
    seeds: pd.DataFrame,
    merge_iou: float,
    inside_share: float,
    tol_px: float,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """The two cleaning rules of the labelling plan, frame by frame.

    First, while two ``referee`` boxes of a frame overlap above ``merge_iou``, the pair
    with the highest IoU loses one box: the one identical to a referee seed (a track laid
    over a seed keeps the hand-drawn box), else the later one in file order. Then a
    ``referee`` box with more than ``inside_share`` of its area inside one player or
    goalkeeper box of its frame is dropped.

    Args:
        boxes: labels with ``BOX_COLUMNS``.
        seeds: the referee seeds of the pre-labels, with ``image`` and ``COORDS``.
        merge_iou, inside_share, tol_px: as in ``SoccerTrackDatasetConfig``.

    Returns:
        The kept boxes (same columns, same order) and how many each rule dropped.
    """
    drop: set[int] = set()
    merged = inside = 0
    seeds_of = {name: g[COORDS].to_numpy(float) for name, g in seeds.groupby("image")}
    for name, g in boxes.groupby("image", sort=False):
        own_seeds = seeds_of.get(name, np.zeros((0, 4)))
        refs = g[g["class"] == "referee"]
        alive = list(refs.index)
        while len(alive) > 1:
            xyxy = boxes.loc[alive, COORDS].to_numpy(float)
            iou = box_iou(xyxy, xyxy)
            np.fill_diagonal(iou, 0)
            i, j = np.unravel_index(int(np.argmax(iou)), iou.shape)
            if iou[i, j] <= merge_iou:
                break
            first, second = sorted((i, j))
            seed_first = _same_as_seed(xyxy[first], own_seeds, tol_px)
            seed_second = _same_as_seed(xyxy[second], own_seeds, tol_px)
            loser = first if seed_first and not seed_second else second
            drop.add(alive.pop(loser))
            merged += 1
        people = g[g["class"].isin(["player", "goalkeeper"])][COORDS].to_numpy(float)
        if alive and len(people):
            share = _inside_share(boxes.loc[alive, COORDS].to_numpy(float), people).max(axis=1)
            for k, s in zip(list(alive), share, strict=True):
                if s > inside_share:
                    drop.add(k)
                    inside += 1
    kept = boxes.drop(index=sorted(drop))
    return kept, {"referee_merged": merged, "referee_inside_player": inside}


def tile_boxes(
    boxes: pd.DataFrame, x0: int, y0: int, tile_px: int, min_visible: float
) -> pd.DataFrame:
    """The boxes of one frame that go to the tile with top-left ``(x0, y0)``: clipped to
    it and shifted to tile pixels, kept if at least ``min_visible`` of their area lies
    inside. Columns as given."""
    xyxy = boxes[COORDS].to_numpy(float).reshape(-1, 4)
    clipped = np.c_[
        np.clip(xyxy[:, 0], x0, x0 + tile_px),
        np.clip(xyxy[:, 1], y0, y0 + tile_px),
        np.clip(xyxy[:, 2], x0, x0 + tile_px),
        np.clip(xyxy[:, 3], y0, y0 + tile_px),
    ]
    area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    seen = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
    keep = (seen > 0) & (seen >= min_visible * area)
    out = boxes[keep].copy()
    out[COORDS] = clipped[keep] - np.array([x0, y0, x0, y0], dtype=float)
    return out


def distinct_origins(origins: np.ndarray, tile_px: int, min_new: float) -> np.ndarray:
    """``origins`` (K, 2) of ``bfcv.tiling.tile_origins`` without the rows and columns
    that start less than ``min_new * tile_px`` after the one kept before them."""

    def kept(starts: np.ndarray) -> list[int]:
        out: list[int] = []
        for v in sorted({int(x) for x in starts}):
            if not out or v - out[-1] >= min_new * tile_px:
                out.append(v)
        return out

    xs, ys = kept(origins[:, 0]), kept(origins[:, 1])
    return np.array([(x, y) for y in ys for x in xs], dtype=np.int64).reshape(-1, 2)


def tile_name(image: str, x0: int, y0: int) -> str:
    """``<frame stem>__x<x0>_y<y0>.jpg``."""
    return f"{Path(image).stem}__x{x0:04d}_y{y0:04d}.jpg"
