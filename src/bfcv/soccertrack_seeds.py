"""Detector seeds for phase 2 of the labelling plan on SoccerTrack v2.

The released COCO checkpoint of RF-DETR Medium runs on tiles of every labelled frame
(run kind ``soccertrack_seeds``, group ``rfdetr``) and its ``person`` and ``sports ball``
boxes are kept from a score floor. ``st2_labels`` reads that table and turns it into
pre-labels (its ``detector_seeds`` section): referee seeds from the persons no MOT box
covers on or beside the pitch, and ball seeds moved onto a detected ball near the
dataset's seed. Every seed is corrected by hand (owner decision 2026-11-27, labelling plan,
"Phase 2 with detector seeds").

Pixels are video pixels of the labelled frame; pitch metres have the origin at a corner.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv.eval.detection import box_iou
from bfcv.soccertrack_positions import PITCH_M
from bfcv.tiling import TileConfig

DETECTION_COLUMNS = [
    "split", "match", "image", "frame_idx", "class", "x1_px", "y1_px", "x2_px", "y2_px", "score",
]  # fmt: skip
COORDS = ["x1_px", "y1_px", "x2_px", "y2_px"]
# COCO category ids of the released checkpoint to the classes kept.
COCO_CLASSES = {1: "person", 37: "ball"}


@dataclass(frozen=True)
class SeedDetectionConfig:
    """A ``soccertrack_seeds:`` run.

    Attributes:
        name: config name (file stem).
        labels_config: the ``soccertrack_labels`` config whose frames are run, relative to
            the repo root.
        weights: checkpoint file under ``RFDETR_WEIGHTS_DIR``.
        sha256: its pinned checksum.
        resolution: model input size, None for the checkpoint's own.
        device: torch device.
        tiles: tile layout.
        score_floor: boxes under this score are not kept.
        out_dir: where the run writes, relative to the repo root.
    """

    name: str
    labels_config: Path
    weights: str
    sha256: str
    resolution: int | None
    device: str
    tiles: TileConfig
    score_floor: float
    out_dir: Path

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> SeedDetectionConfig:
        s = d["soccertrack_seeds"]
        res = s.get("resolution")
        cfg = cls(
            name=name,
            labels_config=Path(s["labels_config"]),
            weights=str(s["weights"]["file"]),
            sha256=str(s["weights"]["sha256"]),
            resolution=None if res is None else int(res),
            device=str(s["device"]),
            tiles=TileConfig.from_dict(s["tiles"]),
            score_floor=float(s["score_floor"]),
            out_dir=Path(s["out_dir"]),
        )
        if not 0 <= cfg.score_floor < 1:
            raise ValueError("soccertrack_seeds.score_floor must be in [0, 1)")
        if cfg.resolution is not None and cfg.resolution % 32:
            raise ValueError("soccertrack_seeds.resolution must be divisible by 32")
        return cfg

    @property
    def detections(self) -> Path:
        """Every kept box of every frame (``DETECTION_COLUMNS``)."""
        return self.out_dir / "detections.parquet"

    def part(self, match: str) -> Path:
        """One match's boxes, written as soon as the match is done (the run resumes)."""
        return self.out_dir / "parts" / f"{match}.parquet"


@dataclass(frozen=True)
class DetectorSeeds:
    """The ``detector_seeds`` section of a ``soccertrack_labels`` config.

    Attributes:
        detections: the table of a ``soccertrack_seeds`` run, relative to the repo root.
        person_score: a person box needs at least this score to seed a referee.
        mot_iou: and an IoU under this with every MOT box of the frame.
        pitch_margin_m: and its foot point on the pitch grown by this many metres.
        max_per_frame: of those, the best-scoring this many per frame are kept.
        ball_score: a ball box needs at least this score to replace the dataset's seed.
        ball_radius_px: and its centre at most this far from the seed's centre.
    """

    detections: Path
    person_score: float
    mot_iou: float
    pitch_margin_m: float
    max_per_frame: int
    ball_score: float
    ball_radius_px: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> DetectorSeeds:
        s = cls(
            detections=Path(d["detections"]),
            person_score=float(d["person_score"]),
            mot_iou=float(d["mot_iou"]),
            pitch_margin_m=float(d["pitch_margin_m"]),
            max_per_frame=int(d["max_per_frame"]),
            ball_score=float(d["ball_score"]),
            ball_radius_px=float(d["ball_radius_px"]),
        )
        if not (0 < s.mot_iou <= 1 and s.pitch_margin_m >= 0 and s.ball_radius_px > 0):
            raise ValueError("detector_seeds: mot_iou in (0, 1], margin >= 0, radius > 0")
        if s.max_per_frame < 1:
            raise ValueError("detector_seeds.max_per_frame must be at least 1")
        return s


def detection_rows(
    split: str, match: str, image: str, frame_idx: int, xyxy: np.ndarray, score: np.ndarray,
    class_id: np.ndarray, names: Mapping[int, str],
) -> pd.DataFrame:  # fmt: skip
    """One frame's boxes as ``DETECTION_COLUMNS``; ``names`` maps the detector's class id
    to ``person`` or ``ball``."""
    xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    return pd.DataFrame(
        {
            "split": split,
            "match": match,
            "image": image,
            "frame_idx": int(frame_idx),
            "class": [names[int(c)] for c in class_id],
            "x1_px": xyxy[:, 0],
            "y1_px": xyxy[:, 1],
            "x2_px": xyxy[:, 2],
            "y2_px": xyxy[:, 3],
            "score": np.asarray(score, dtype=np.float64),
        },
        columns=DETECTION_COLUMNS,
    )


def on_grown_pitch(xy_m: np.ndarray, margin_m: float) -> np.ndarray:
    """(n,) bool: points on the 105 by 68 m pitch grown by ``margin_m`` on every side."""
    xy = np.asarray(xy_m, dtype=np.float64).reshape(-1, 2)
    return (
        np.isfinite(xy).all(axis=1)
        & (xy[:, 0] >= -margin_m)
        & (xy[:, 0] <= PITCH_M[0] + margin_m)
        & (xy[:, 1] >= -margin_m)
        & (xy[:, 1] <= PITCH_M[1] + margin_m)
    )


def referee_seeds(
    persons: pd.DataFrame,
    mot: pd.DataFrame,
    to_pitch: Callable[[np.ndarray], np.ndarray],
    rule: DetectorSeeds,
) -> pd.DataFrame:
    """The person boxes of one match that seed a referee: score at least
    ``person_score``, IoU under ``mot_iou`` with every MOT box of their frame, foot point on
    the grown pitch; of those the best ``max_per_frame`` per frame.

    Args:
        persons: ``DETECTION_COLUMNS`` rows of class ``person``.
        mot: the frame's MOT boxes, with ``image`` and ``COORDS``.
        to_pitch: video pixels (n, 2) to pitch metres (n, 2).
        rule: the thresholds.

    Returns:
        The kept rows, class set to ``referee``.
    """
    cand = persons[persons["score"] >= rule.person_score]
    if cand.empty:
        return cand.assign(**{"class": "referee"})
    keep = np.zeros(len(cand), dtype=bool)
    mot_of = {name: g[COORDS].to_numpy(float) for name, g in mot.groupby("image")}
    for name, idx in cand.groupby("image").indices.items():
        boxes = cand.iloc[idx][COORDS].to_numpy(float)
        others = mot_of.get(name, np.zeros((0, 4)))
        free = (
            np.ones(len(boxes), dtype=bool)
            if len(others) == 0
            else box_iou(boxes, others).max(axis=1) < rule.mot_iou
        )
        keep[idx] = free
    cand = cand[keep]
    feet = np.c_[(cand["x1_px"] + cand["x2_px"]) / 2, cand["y2_px"]]
    on = on_grown_pitch(to_pitch(feet), rule.pitch_margin_m) if len(cand) else np.zeros(0, bool)
    cand = cand[on].sort_values(["image", "score"], ascending=[True, False], kind="stable")
    cand = cand.groupby("image", sort=False).head(rule.max_per_frame)
    return cand.sort_index().assign(**{"class": "referee"})


def moved_ball_seeds(
    seeds: pd.DataFrame, balls: pd.DataFrame, rule: DetectorSeeds
) -> tuple[pd.DataFrame, int]:
    """The dataset's ball seeds, each replaced by the best-scoring detected ball (score at
    least ``ball_score``) whose centre lies within ``ball_radius_px`` of the seed's centre.

    Returns:
        The seeds (same rows and columns) and how many were replaced.
    """
    out = seeds.copy()
    cand = balls[balls["score"] >= rule.ball_score]
    by_image = {name: g for name, g in cand.groupby("image")}
    moved = 0
    for i, row in out.iterrows():
        g = by_image.get(row["image"])
        if g is None:
            continue
        cx, cy = (row["x1_px"] + row["x2_px"]) / 2, (row["y1_px"] + row["y2_px"]) / 2
        gx = (g["x1_px"] + g["x2_px"]).to_numpy(float) / 2
        gy = (g["y1_px"] + g["y2_px"]).to_numpy(float) / 2
        near = np.hypot(gx - cx, gy - cy) <= rule.ball_radius_px
        if not near.any():
            continue
        best = g[near].sort_values("score", ascending=False).iloc[0]
        out.loc[i, COORDS] = best[COORDS].to_numpy(float)
        moved += 1
    return out, moved
