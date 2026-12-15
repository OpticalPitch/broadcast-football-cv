"""Detector metrics on labelled frames (A6, round R2). Own code on NumPy, no COCO package.

Boxes are ``(x1, y1, x2, y2)`` in pixels. Ground truth and predictions come as tables
with ``image`` and the four box columns, predictions with ``score``; a table holds one
class, or classes merged under one name (``merge_classes``).

- Average precision follows COCO: predictions by falling score over all images, each
  matched to the free ground-truth box of its image it overlaps most, if that IoU reaches
  the threshold; the precision envelope sampled at 101 recall levels.
- Counts at an operating threshold use the same matching on the predictions over it.
- The ball is too small for IoU to be a fair match at a few pixels of offset: its recall
  takes a prediction whose centre lies within a multiple of the ball's diameter, per bin
  of the ball's size in pixels.
- Ignore regions (``Ignore``) are coarse boxes over what the labels leave out, the bench
  and the crowd. A prediction that matches no ground-truth box and lies in one is left
  out: it is neither true nor false. A prediction that matches a labelled box counts,
  wherever it lies, so a player in front of the bench is still found.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

COORDS = ["x1_px", "y1_px", "x2_px", "y2_px"]
# IoU levels of the COCO average, 0.50 to 0.95.
COCO_IOUS = [0.5 + 0.05 * i for i in range(10)]
_RECALL_LEVELS = np.linspace(0.0, 1.0, 101)


def box_iou(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """(len(a), len(b)) IoU of two sets of ``(x1, y1, x2, y2)`` boxes."""
    a, b = a.reshape(-1, 4), b.reshape(-1, 4)
    w = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    h = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def merge_classes(boxes: pd.DataFrame, merged: Mapping[str, Sequence[str]]) -> pd.DataFrame:
    """A copy of ``boxes`` with the classes of each entry of ``merged`` renamed to its
    key, e.g. player, goalkeeper and referee to ``person``."""
    rename = {old: new for new, olds in merged.items() for old in olds}
    return boxes.assign(**{"class": boxes["class"].map(lambda c: rename.get(c, c))})


@dataclass(frozen=True)
class Ignore:
    """Regions whose unmatched predictions are left out.

    Attributes:
        regions: boxes with ``image`` and the box columns.
        min_share: a prediction lies in a region if at least this share of its own area
            does, in (0, 1].
    """

    regions: pd.DataFrame
    min_share: float

    def covers(self, pred: pd.DataFrame) -> NDArray[np.bool_]:
        """Per prediction, in row order: True if it lies in a region of its image."""
        inside = np.zeros(len(pred), dtype=bool)
        images = pred["image"].to_numpy()
        boxes = pred[COORDS].to_numpy(float).reshape(-1, 4)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        for name, rows in self.regions.groupby("image", sort=False):
            mine = np.flatnonzero(images == name)
            if len(mine) == 0:
                continue
            r = rows[COORDS].to_numpy(float)
            b = boxes[mine]
            w = np.minimum(b[:, None, 2], r[None, :, 2]) - np.maximum(b[:, None, 0], r[None, :, 0])
            h = np.minimum(b[:, None, 3], r[None, :, 3]) - np.maximum(b[:, None, 1], r[None, :, 1])
            inter = (np.clip(w, 0, None) * np.clip(h, 0, None)).max(axis=1)
            share = np.divide(inter, area[mine], out=np.zeros(len(mine)), where=area[mine] > 0)
            inside[mine] = share >= self.min_share
        return inside


def _score_order(pred: pd.DataFrame) -> NDArray[np.intp]:
    """Row positions of the predictions by falling score, ties in row order."""
    return np.argsort(-pred["score"].to_numpy(float), kind="stable")


def _match(
    gt: pd.DataFrame, pred: pd.DataFrame, iou: float
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Greedy matching by falling score: each prediction takes the free ground-truth box
    of its image it overlaps most, if that IoU is ``iou`` or more.

    Returns:
        ``hits`` per prediction by falling score, and ``found`` per ground-truth box in
        row order.
    """
    order = _score_order(pred)
    images = pred["image"].to_numpy()
    boxes = pred[COORDS].to_numpy(float)
    gt_rows = {
        name: np.flatnonzero(gt["image"].to_numpy() == name) for name in gt["image"].unique()
    }
    gt_all = gt[COORDS].to_numpy(float).reshape(-1, 4)
    gt_boxes = {name: gt_all[rows] for name, rows in gt_rows.items()}
    taken = {name: np.zeros(len(b), dtype=bool) for name, b in gt_boxes.items()}
    overlap = {name: box_iou(boxes[images == name], gt_boxes[name]) for name in gt_boxes}
    row_in_image = {name: np.flatnonzero(images == name) for name in gt_boxes}
    position = {
        name: {int(row): k for k, row in enumerate(rows)} for name, rows in row_in_image.items()
    }
    hits = np.zeros(len(pred), dtype=bool)
    for n, i in enumerate(order):
        name = images[i]
        if name not in gt_boxes:
            continue
        ious = np.where(taken[name], -1.0, overlap[name][position[name][int(i)]])
        if len(ious) == 0:
            continue
        best = int(np.argmax(ious))
        if ious[best] >= iou:
            taken[name][best] = True
            hits[n] = True
    found = np.zeros(len(gt), dtype=bool)
    for name, rows in gt_rows.items():
        found[rows] = taken[name]
    return hits, found


def _true_positives(gt: pd.DataFrame, pred: pd.DataFrame, iou: float) -> NDArray[np.bool_]:
    """Per prediction, by falling score: True if it takes a free ground-truth box of its
    image at an IoU of ``iou`` or more (the one it overlaps most)."""
    return _match(gt, pred, iou)[0]


def gt_found(
    gt: pd.DataFrame, pred: pd.DataFrame, iou: float, min_score: float
) -> NDArray[np.bool_]:
    """Per ground-truth box in row order: True if a prediction of at least ``min_score``
    takes it, matched as in ``count_matches``. For recall over a subset of the ground
    truth (a size bin) without changing the matching."""
    if len(gt) == 0:
        return np.zeros(0, dtype=bool)
    return _match(gt, pred[pred["score"] >= min_score], iou)[1]


def _judged(
    gt: pd.DataFrame, pred: pd.DataFrame, iou: float, ignore: Ignore | None
) -> NDArray[np.bool_]:
    """The predictions that count, by falling score: True for one that takes a
    ground-truth box, False for a false one. Unmatched predictions in an ignore region
    are not in the result."""
    hits = _true_positives(gt, pred, iou) if len(gt) else np.zeros(len(pred), dtype=bool)
    if ignore is None or len(pred) == 0:
        return hits
    return hits[hits | ~ignore.covers(pred)[_score_order(pred)]]


def average_precision(
    gt: pd.DataFrame, pred: pd.DataFrame, iou: float, ignore: Ignore | None = None
) -> float:
    """COCO average precision of one class at one IoU threshold.

    Args:
        gt: ground-truth boxes (``image`` and the box columns).
        pred: predicted boxes with ``score``.
        iou: least IoU for a match.
        ignore: regions whose unmatched predictions are left out, None for none.

    Returns:
        AP in [0, 1]; NaN without ground truth, 0 without predictions.
    """
    if len(gt) == 0:
        return math.nan
    hits = _judged(gt, pred, iou, ignore)
    if len(hits) == 0:
        return 0.0
    tp = np.cumsum(hits)
    fp = np.cumsum(~hits)
    recall = tp / len(gt)
    precision = tp / (tp + fp)
    # The envelope: at each recall, the best precision reachable at that recall or more.
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    first = np.searchsorted(recall, _RECALL_LEVELS, side="left")
    sampled = np.where(first < len(envelope), envelope[np.minimum(first, len(envelope) - 1)], 0.0)
    return float(np.mean(sampled))


@dataclass(frozen=True)
class Counts:
    """Matches at an operating threshold.

    Attributes:
        tp: predictions that took a ground-truth box.
        fp: predictions that took none.
        fn: ground-truth boxes no prediction took.
    """

    tp: int
    fp: int
    fn: int

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else math.nan

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else math.nan


def count_matches(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    iou: float,
    min_score: float,
    ignore: Ignore | None = None,
) -> Counts:
    """True and false boxes among the predictions of at least ``min_score``, and the
    ground-truth boxes they leave, matched as in ``average_precision``."""
    hits = _judged(gt, pred[pred["score"] >= min_score], iou, ignore)
    tp = int(hits.sum())
    return Counts(tp=tp, fp=len(hits) - tp, fn=len(gt) - tp)


def size_bin_labels(bins_px: Sequence[int]) -> list[str]:
    """Names of the size bins that ``bins_px`` cuts: ``<8``, ``8-11``, ``>=12``."""
    edges = list(bins_px)
    middle = [f"{lo}-{hi - 1}" for lo, hi in zip(edges, edges[1:], strict=False)]
    return [f"<{edges[0]}", *middle, f">={edges[-1]}"]


def _ball_matches(
    gt: pd.DataFrame, kept: pd.DataFrame, radius_diameters: float
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.float64]]:
    """The centre rule. Predictions are handed out by falling score, each to the nearest
    free ball of its image, which it finds if its centre lies within ``radius_diameters``
    times the ball's diameter of the ball's centre. The diameter is the longer side of
    the ground-truth box.

    Returns:
        ``found`` per ground-truth ball in row order, ``hit`` per prediction by falling
        score, and the diameters in pixels.
    """
    gt_boxes = gt[COORDS].to_numpy(float).reshape(-1, 4)
    diameter = np.maximum(gt_boxes[:, 2] - gt_boxes[:, 0], gt_boxes[:, 3] - gt_boxes[:, 1])
    centre = (gt_boxes[:, :2] + gt_boxes[:, 2:]) / 2
    gt_image = gt["image"].to_numpy()
    found = np.zeros(len(gt), dtype=bool)

    kept = kept.iloc[_score_order(kept)]
    p_boxes = kept[COORDS].to_numpy(float).reshape(-1, 4)
    p_centre = (p_boxes[:, :2] + p_boxes[:, 2:]) / 2
    hit = np.zeros(len(kept), dtype=bool)
    for n, (image, c) in enumerate(zip(kept["image"].to_numpy(), p_centre, strict=True)):
        free = np.flatnonzero((gt_image == image) & ~found)
        if len(free) == 0:
            continue
        distance = np.linalg.norm(centre[free] - c, axis=1)
        nearest = int(np.argmin(distance))
        if distance[nearest] <= radius_diameters * diameter[free[nearest]]:
            found[free[nearest]] = True
            hit[n] = True
    return found, hit, diameter


def ball_counts(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    min_score: float,
    radius_diameters: float,
    ignore: Ignore | None = None,
) -> Counts:
    """True and false ball boxes at an operating threshold by the centre rule, and the
    balls they leave. Unmatched boxes in an ignore region are left out."""
    kept = pred[pred["score"] >= min_score]
    _, hit, _ = _ball_matches(gt, kept, radius_diameters)
    if ignore is not None and len(kept):
        hit = hit[hit | ~ignore.covers(kept)[_score_order(kept)]]
    tp = int(hit.sum())
    return Counts(tp=tp, fp=len(hit) - tp, fn=len(gt) - tp)


def ball_recall_by_size(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    min_score: float,
    radius_diameters: float,
    bins_px: Sequence[int],
) -> pd.DataFrame:
    """Ball recall per bin of the ball's size.

    A ground-truth ball is found if a prediction of at least ``min_score`` in its image
    has its centre within ``radius_diameters`` times the ball's diameter of the ball's
    centre. The diameter is the longer side of the ground-truth box. Predictions are
    handed out by falling score, each to the nearest free ball it reaches, so one
    prediction finds one ball.

    Args:
        gt: ground-truth ball boxes.
        pred: predicted ball boxes with ``score``.
        min_score: operating threshold.
        radius_diameters: the reach, in ball diameters.
        bins_px: ascending bin edges of the diameter in pixels.

    Returns:
        One row per bin: ``size_px`` (label), ``n_gt``, ``n_found``, ``recall`` (NaN for
        a bin without balls).
    """
    labels = size_bin_labels(bins_px)
    found, _, diameter = _ball_matches(gt, pred[pred["score"] >= min_score], radius_diameters)

    which = np.searchsorted(np.asarray(bins_px, dtype=float), diameter, side="right")
    rows = []
    for i, label in enumerate(labels):
        in_bin = which == i
        n_gt = int(in_bin.sum())
        n_found = int(found[in_bin].sum())
        rows.append(
            {
                "size_px": label,
                "n_gt": n_gt,
                "n_found": n_found,
                "recall": n_found / n_gt if n_gt else math.nan,
            }
        )
    return pd.DataFrame(rows, columns=["size_px", "n_gt", "n_found", "recall"])
