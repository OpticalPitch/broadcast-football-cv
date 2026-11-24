"""Line points from a class mask, for TVCalib's optimiser (L1 calibration round).

Own code with the output and the settings of the extraction TVCalib's ``run_inference.py``
uses (``sn_segmentation``, no licence, not used here): per class, the mask is eroded once
by a 5 by 5 square; disks of ``radius`` pixels are placed on it until no pixel is left,
each moved to the centre of the class pixels under it until it moves by 1 pixel or less;
a disk under which fewer than ``min_support`` of its area are class pixels is dropped and
its pixels with it. The kept centres are chained into polylines, each growing at the end
nearer to the closest remaining centre while that is closer than ``max_dist`` pixels. The
longest polyline (by centres) gives the class's points: its two ends and evenly spaced
centres between them, ``n_line`` in all for a line and ``n_circle`` for a circle class,
as ``{"x": col / width, "y": row / height}`` in mask order.

The random start pixel of each disk comes from a generator seeded per call, so the same
mask always gives the same points.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from bfcv.lines.pitch import LINE_CLASSES

Points = dict[str, list[dict[str, float]]]


@dataclass(frozen=True)
class ExtractConfig:
    """Settings of the extraction; the defaults are TVCalib's ``run_inference.py``."""

    radius: int = 4
    min_support: float = 0.1
    max_dist: float = 30.0
    n_line: int = 4
    n_circle: int = 8
    max_steps: int = 100
    seed: int = 0


def _disk_offsets(radius: int) -> NDArray[np.int64]:
    r = np.arange(-radius, radius + 1)
    dy, dx = np.meshgrid(r, r, indexing="ij")
    inside = dy**2 + dx**2 < radius**2
    return np.stack([dy[inside], dx[inside]], axis=1)


def disk_centres(mask: NDArray[np.bool_], cfg: ExtractConfig, rng: np.random.Generator) -> list:
    """Centres (row, col) of the disks covering one class's pixels."""
    left = mask.astype(np.uint8)
    h, w = left.shape
    offsets = _disk_offsets(cfg.radius)
    need = cfg.min_support * np.pi * cfg.radius**2
    centres: list[NDArray[np.int64]] = []
    while True:
        rows, cols = np.nonzero(left)
        if len(rows) == 0:
            return centres
        i = int(rng.integers(len(rows)))
        centre = np.array([rows[i], cols[i]], dtype=np.float64)
        supported = True
        for _ in range(cfg.max_steps):
            at = np.floor(centre).astype(np.int64) + offsets
            at = at[(at[:, 0] >= 0) & (at[:, 0] < h) & (at[:, 1] >= 0) & (at[:, 1] < w)]
            under = at[left[at[:, 0], at[:, 1]] > 0]
            if len(under) < need:
                supported = False
                break
            moved = under.mean(axis=0)
            step = float(np.hypot(*(moved - centre)))
            centre = moved
            if step <= 1.0:
                break
        point = np.round(centre).astype(np.int64)
        cv2.circle(left, (int(point[1]), int(point[0])), cfg.radius, 0, -1)
        if supported:
            centres.append(point)
        elif left[rows[i], cols[i]]:
            left[rows[i], cols[i]] = 0  # the start pixel must go, or the loop never ends


def chain(centres: list, max_dist: float) -> list[list]:
    """Polylines through the centres, in the order the centres come."""
    if not centres:
        return []
    remaining = [np.asarray(c, dtype=np.float64) for c in centres]
    chains: list[list] = []
    line = deque([remaining.pop(0)])
    while remaining:
        pts = np.stack(remaining)
        d_head = np.hypot(*(pts - line[0]).T)
        d_tail = np.hypot(*(pts - line[-1]).T)
        h, t = int(np.argmin(d_head)), int(np.argmin(d_tail))
        if d_head[h] <= d_tail[t] and d_head[h] < max_dist:
            line.appendleft(remaining.pop(h))
        elif d_tail[t] < d_head[h] and d_tail[t] < max_dist:
            line.append(remaining.pop(t))
        else:
            chains.append(list(line))
            line = deque([remaining.pop(0)])
    chains.append(list(line))
    return chains


def class_points(polyline: list, n_points: int, width: int, height: int) -> list[dict[str, float]]:
    """The ends of a polyline and evenly spaced centres between them, normalised."""
    n = len(polyline)
    picks = [0, *(i * (n // n_points) for i in range(1, n_points - 1)), n - 1]
    return [
        {"x": float(polyline[k][1]) / width, "y": float(polyline[k][0]) / height} for k in picks
    ]


def extract_points(mask: NDArray[np.integer], cfg: ExtractConfig | None = None) -> Points:
    """Line points of every class in a mask.

    Args:
        mask: (h, w) class indices, 0 the background and ``k + 1`` for ``LINE_CLASSES[k]``.
        cfg: settings; TVCalib's by default.

    Returns:
        Class name to its points, normalised by the mask size; classes absent from the
        mask, or eroded away, are left out.
    """
    cfg = cfg or ExtractConfig()
    rng = np.random.default_rng(cfg.seed)
    h, w = mask.shape
    eroded = cv2.erode(np.asarray(mask, np.uint8), np.ones((5, 5), np.uint8), iterations=1)
    out: Points = {}
    for k, name in enumerate(LINE_CLASSES):
        blob = eroded == k + 1
        if not blob.any():
            continue
        centres = disk_centres(blob, cfg, rng)
        if not centres:
            continue
        longest = max(chain(centres, cfg.max_dist), key=len)
        n_points = cfg.n_circle if "Circle" in name else cfg.n_line
        out[name] = class_points(longest, n_points, w, h)
    return out
