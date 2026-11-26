"""A5, SoccerTrack v2 step 1: the player detector on a fixed panoramic camera.

SoccerTrack v2 (CC BY 4.0, ``docs/licensing.md``) films university matches with one
stitched panorama per half. Its MOT file holds person boxes for the first minutes of a
match; its GSR files (SoccerNet GameState format) hold every player on every frame, with a
``bbox_image`` that is not a person box but sits with its bottom centre on the player.
This module finds which half and frame offset the MOT boxes belong to, reads the frames
to score, and scores player boxes against the MOT boxes (``bfcv.eval.detection``).

Frames of the video are 1-based. MOT frames are 0-based as in the file: MOT frame ``m``
is video frame ``m + 1 + offset`` of its half.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from bfcv.eval.detection import COORDS, box_iou, count_matches
from bfcv.interfaces import Detections, Image
from bfcv.tiling import TileConfig

# Ground truth and predictions of the detection scoring: ``image`` is the MOT frame.
BOX_COLUMNS = ["image", *COORDS]
PRED_COLUMNS = ["arm", "image", *COORDS, "score", "class_id"]


@dataclass(frozen=True)
class Half:
    """One half of the match.

    Attributes:
        name: ``1st`` or ``2nd``.
        video: video file, relative to the match directory.
        gsr: GSR file of the half, relative to the match directory.
    """

    name: str
    video: Path
    gsr: Path


@dataclass(frozen=True)
class Refinement:
    """Step 1b: the offset corrected by the detections (``alignment.by_detections``).

    Attributes:
        frames: MOT frames the tiles arm runs on for the correction, none of them scored.
        max_px: a MOT box is paired with the nearest player box by centre distance under this.
        span: the MOT box speed is taken between MOT frames ``m - span`` and ``m + span``.
        min_pairs: the run stops with fewer pairs.
    """

    frames: tuple[int, ...]
    max_px: float
    span: int
    min_pairs: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Refinement:
        f = d["frames"]
        return cls(
            frames=tuple(range(int(f["first"]), int(f["last"]) + 1, int(f["every"]))),
            max_px=float(d["max_px"]),
            span=int(d["span"]),
            min_pairs=int(d["min_pairs"]),
        )


@dataclass(frozen=True)
class PanoramaDetectionConfig:
    """The ``panorama_detection`` section and its scoring.

    Attributes:
        name: config name.
        match_dir: the match directory, relative to ``VIDEO_LOCAL_DIR``.
        halves: the halves the MOT boxes may belong to.
        mot: MOT file, relative to the match directory.
        frames: MOT frames to score, ascending.
        align_every: every this many MOT frames enter the alignment check.
        align_offsets: frame offsets tried, inclusive range.
        align_max_px: the run stops if the best median distance is larger.
        pipeline_config: pipeline config whose player detector is run, relative to the repo.
        device: torch device of the detector.
        tiles: tile layout of the ``tiles`` arm; the ``full`` arm runs on the whole frame.
        out_dir: outputs, relative to the repo root.
        ious: IoU thresholds of the scoring.
        player_class: pipeline class id scored against the MOT boxes.
        results_dir: directory of the eval results tables.
        refine: step 1b, or None for the GSR alignment alone.
    """

    name: str
    match_dir: Path
    halves: tuple[Half, ...]
    mot: Path
    frames: tuple[int, ...]
    align_every: int
    align_offsets: tuple[int, int]
    align_max_px: float
    pipeline_config: Path
    device: str
    tiles: TileConfig
    out_dir: Path
    ious: tuple[float, ...]
    player_class: int
    results_dir: Path
    refine: Refinement | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> PanoramaDetectionConfig:
        p, score = d["panorama_detection"], d["score"]
        f = p["frames"]
        frames = tuple(range(int(f["first"]), int(f["last"]) + 1, int(f["every"])))
        low, high = (int(v) for v in p["alignment"]["offsets"])
        cfg = cls(
            name=name,
            match_dir=Path(p["match_dir"]),
            halves=tuple(
                Half(str(h["name"]), Path(h["video"]), Path(h["gsr"])) for h in p["halves"]
            ),
            mot=Path(p["mot"]),
            frames=frames,
            align_every=int(p["alignment"]["every"]),
            align_offsets=(low, high),
            align_max_px=float(p["alignment"]["max_median_px"]),
            pipeline_config=Path(p["pipeline_config"]),
            device=str(p["device"]),
            tiles=TileConfig.from_dict(p["tiles"]),
            out_dir=Path(p["out_dir"]),
            ious=tuple(float(v) for v in score["ious"]),
            player_class=int(score["player_class"]),
            results_dir=Path(score["results_dir"]),
            refine=(
                Refinement.from_dict(p["alignment"]["by_detections"])
                if "by_detections" in p["alignment"]
                else None
            ),
        )
        if not cfg.frames or not cfg.halves or low > high or cfg.align_every < 1:
            raise ValueError("panorama_detection: frames, halves and alignment must be set")
        return cfg

    @property
    def predictions(self) -> Path:
        return self.out_dir / "predictions.parquet"

    @property
    def alignment(self) -> Path:
        return self.out_dir / "alignment.json"

    @property
    def refine_predictions(self) -> Path:
        return self.out_dir / "refine_predictions.parquet"


def load_mot(path: Path) -> pd.DataFrame:
    """MOT boxes as ``mot_frame, track_id`` and ``COORDS`` in image pixels."""
    raw = pd.read_csv(path, header=None)
    x, y, w, h = (raw[i].astype(float) for i in (2, 3, 4, 5))
    return pd.DataFrame(
        {
            "mot_frame": raw[0].astype(int),
            "track_id": raw[1].astype(int),
            "x1_px": x,
            "y1_px": y,
            "x2_px": x + w,
            "y2_px": y + h,
        }
    )


def gsr_feet(path: Path, last_frame: int) -> pd.DataFrame:
    """``frame``, ``x_px``, ``y_px``: the bottom centre of every GSR object box of video
    frames 1 to ``last_frame``. Reads the whole file (gigabytes for a half)."""
    labels = json.loads(path.read_text())
    frame_of = {img["image_id"]: int(Path(img["file_name"]).stem) for img in labels["images"]}
    rows = []
    for a in labels["annotations"]:
        if a.get("supercategory") != "object" or not a.get("bbox_image"):
            continue
        frame = frame_of.get(a["image_id"])
        if frame is None or frame > last_frame:
            continue
        b = a["bbox_image"]
        rows.append((frame, float(b["x"]) + float(b["w"]) / 2, float(b["y"]) + float(b["h"])))
    return pd.DataFrame(rows, columns=["frame", "x_px", "y_px"])


def median_foot_distance(mot: pd.DataFrame, feet: pd.DataFrame, offset: int, every: int) -> float:
    """Median over the MOT boxes of every ``every``-th MOT frame of the distance from
    each box's bottom centre to the nearest GSR foot point of video frame
    ``mot_frame + 1 + offset``; inf if no box has a GSR frame."""
    by_frame = {int(f): rows[["x_px", "y_px"]].to_numpy() for f, rows in feet.groupby("frame")}
    dists: list[np.ndarray] = []
    for m, boxes in mot[mot["mot_frame"] % every == 0].groupby("mot_frame"):
        gt = by_frame.get(int(m) + 1 + offset)
        if gt is None or len(gt) == 0:
            continue
        foot = np.stack(
            [(boxes["x1_px"] + boxes["x2_px"]).to_numpy() / 2, boxes["y2_px"].to_numpy()], axis=1
        )
        d = np.linalg.norm(foot[:, None, :] - gt[None, :, :], axis=2)
        dists.append(d.min(axis=1))
    return float(np.median(np.concatenate(dists))) if dists else float("inf")


@dataclass(frozen=True)
class Alignment:
    """The half and offset of the MOT boxes, and the median distance of every pair tried."""

    half: str
    offset: int
    median_px: float
    tried: dict[str, dict[int, float]]


def align(
    mot: pd.DataFrame, feet_of: Mapping[str, pd.DataFrame], offsets: tuple[int, int], every: int
) -> Alignment:
    """The (half, offset) with the smallest median foot distance; of equal ones the
    first half given and the smallest absolute offset."""
    tried = {
        half: {
            d: median_foot_distance(mot, feet, d, every) for d in range(offsets[0], offsets[1] + 1)
        }
        for half, feet in feet_of.items()
    }
    best = min(
        ((h, d, v) for h, row in tried.items() for d, v in row.items()),
        key=lambda t: (t[2], list(tried).index(t[0]), abs(t[1])),
    )
    return Alignment(best[0], best[1], best[2], tried)


def timing_pairs(mot: pd.DataFrame, pred: pd.DataFrame, max_px: float, span: int) -> pd.DataFrame:
    """``mot_frame, track_id, gap_px, speed_px``: each MOT box of the predicted frames
    paired with the nearest predicted box by centre distance, if under ``max_px``.
    ``gap_px`` is the horizontal centre of the predicted box minus that of the MOT box,
    ``speed_px`` the horizontal centre speed of the MOT track in px per frame between MOT
    frames ``m - span`` and ``m + span`` (boxes without both are left out).

    Args:
        pred: ``PRED_COLUMNS`` of one arm and class; ``image`` is the MOT frame.
    """
    cx = ((mot["x1_px"] + mot["x2_px"]) / 2).to_numpy()
    centre = dict(zip(zip(mot["track_id"], mot["mot_frame"], strict=True), cx, strict=True))
    rows = []
    for m, own in pred.groupby("image"):
        boxes = mot[mot["mot_frame"] == m]
        if boxes.empty:
            continue
        p = np.stack(
            [
                (own["x1_px"] + own["x2_px"]).to_numpy() / 2,
                (own["y1_px"] + own["y2_px"]).to_numpy() / 2,
            ],
            axis=1,
        )
        g = np.stack(
            [
                (boxes["x1_px"] + boxes["x2_px"]).to_numpy() / 2,
                (boxes["y1_px"] + boxes["y2_px"]).to_numpy() / 2,
            ],
            axis=1,
        )
        d = np.linalg.norm(g[:, None, :] - p[None, :, :], axis=2)
        nearest = d.argmin(axis=1)
        for i, track in enumerate(boxes["track_id"].to_numpy()):
            before = centre.get((track, int(m) - span))
            after = centre.get((track, int(m) + span))
            if d[i, nearest[i]] >= max_px or before is None or after is None:
                continue
            rows.append(
                (int(m), int(track), p[nearest[i], 0] - g[i, 0], (after - before) / (2 * span))
            )
    return pd.DataFrame(rows, columns=["mot_frame", "track_id", "gap_px", "speed_px"])


def timing_slope(pairs: pd.DataFrame, gap: str, speed: str) -> float:
    """Slope in frames of the least-squares line of ``gap`` on ``speed``: how many frames
    later the video shows the players than the reference; nan without spread in speed."""
    x, y = pairs[speed].to_numpy(float), pairs[gap].to_numpy(float)
    if len(x) < 2 or np.ptp(x) == 0:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])


def iter_frames(path: Path, frames: Iterable[int]) -> Iterator[tuple[int, Image]]:
    """The given 1-based frames of a video in ascending order, decoded in order from the
    start, one at a time; raises if the video ends before the last one."""
    wanted = sorted(set(frames))
    if not wanted:
        return
    targets = set(wanted)
    found = 0
    capture = cv2.VideoCapture(str(path))
    try:
        for index in range(1, wanted[-1] + 1):
            ok, image = capture.read()
            if not ok:
                break
            if index in targets:
                found += 1
                yield index, image
    finally:
        capture.release()
    if found < len(wanted):
        raise ValueError(f"{path}: frames not in the video: {wanted[found:][:5]}")


def read_frames(path: Path, frames: Iterable[int]) -> dict[int, Image]:
    """The given 1-based frames of a video, decoded in order from the start."""
    return dict(iter_frames(path, frames))


def prediction_rows(arm: str, mot_frame: int, found: Detections) -> pd.DataFrame:
    """One arm's boxes on one frame as ``PRED_COLUMNS`` rows."""
    bbox = np.asarray(found.bbox_xyxy_px, dtype=np.float64).reshape(-1, 4)
    return pd.DataFrame(
        {
            "arm": arm,
            "image": mot_frame,
            "x1_px": bbox[:, 0],
            "y1_px": bbox[:, 1],
            "x2_px": bbox[:, 2],
            "y2_px": bbox[:, 3],
            "score": np.asarray(found.score, dtype=np.float64),
            "class_id": np.asarray(found.class_id, dtype=np.int64),
        }
    )[PRED_COLUMNS]


def run_arms(
    images: Mapping[int, Image], detectors: Mapping[str, Callable[[Image, int], Detections]]
) -> pd.DataFrame:
    """Every arm on every frame; ``images`` maps the MOT frame to its image."""
    parts = [
        prediction_rows(arm, m, detect(images[m], m))
        for arm, detect in detectors.items()
        for m in sorted(images)
    ]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=PRED_COLUMNS)


def taken_boxes(gt: pd.DataFrame, pred: pd.DataFrame, iou: float) -> np.ndarray:
    """(len(gt),) bool: the ground-truth boxes a prediction takes, matched as
    ``bfcv.eval.detection`` matches (by falling score, each prediction to the free box of
    its image it overlaps most, if that IoU reaches ``iou``)."""
    taken = np.zeros(len(gt), dtype=bool)
    gt_rows = {img: np.flatnonzero(gt["image"].to_numpy() == img) for img in gt["image"].unique()}
    gt_boxes = gt[COORDS].to_numpy(float)
    order = np.argsort(-pred["score"].to_numpy(float), kind="stable")
    images, boxes = pred["image"].to_numpy(), pred[COORDS].to_numpy(float)
    for i in order:
        rows = gt_rows.get(images[i])
        if rows is None or len(rows) == 0:
            continue
        ious = box_iou(boxes[i : i + 1], gt_boxes[rows])[0]
        ious = np.where(taken[rows], -1.0, ious)
        best = int(np.argmax(ious))
        if ious[best] >= iou:
            taken[rows[best]] = True
    return taken


def height_thirds(gt: pd.DataFrame) -> tuple[float, float]:
    """The two cut points of the ground-truth box heights into thirds."""
    heights = (gt["y2_px"] - gt["y1_px"]).to_numpy()
    low, high = np.quantile(heights, [1 / 3, 2 / 3])
    return float(low), float(high)


def score_rows(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    ious: Sequence[float],
    player_class: int,
) -> list[dict[str, object]]:
    """Results rows (``check``, ``variant``, ``metric``, ``value``) per arm and IoU:
    true and false boxes, recall, precision, and recall by box height in thirds.

    Args:
        gt: ``BOX_COLUMNS`` of the scored frames.
        pred: ``PRED_COLUMNS``; only ``player_class`` boxes are scored.
    """
    gt = gt.reset_index(drop=True)
    low, high = height_thirds(gt)
    height = (gt["y2_px"] - gt["y1_px"]).to_numpy()
    bands = {
        f"h<{low:.0f}": height < low,
        f"h{low:.0f}-{high:.0f}": (height >= low) & (height < high),
        f"h>={high:.0f}": height >= high,
    }
    rows: list[dict[str, object]] = []
    for arm, own in pred[pred["class_id"] == player_class].groupby("arm", sort=False):
        boxes = own[["image", *COORDS, "score"]]
        for iou in ious:
            variant = f"{arm} iou{iou:g}"
            c = count_matches(gt, boxes, iou, 0.0)
            rows += [
                {"check": "detection", "variant": variant, "metric": m, "value": v}
                for m, v in (
                    ("tp", c.tp),
                    ("fp", c.fp),
                    ("fn", c.fn),
                    ("recall", c.recall),
                    ("precision", c.precision),
                )
            ]
            taken = taken_boxes(gt, boxes, iou)
            if int(taken.sum()) != c.tp:
                raise AssertionError("band matching differs from count_matches")
            for band, inside in bands.items():
                rows.append(
                    {
                        "check": "detection",
                        "variant": variant,
                        "metric": f"recall_{band}",
                        "value": float(taken[inside].mean()) if inside.any() else float("nan"),
                    }
                )
    return rows
