"""GT homographies for the GT calibration substitution, fitted from the GSR labels.

The labels carry no camera annotations, but every person and ball box has its
image box and its pitch position (``bbox_pitch_raw``), the box bottom projected
through the annotated calibration. A per-frame least-squares fit of the box
bottoms (left, right and middle of each box) recovers that calibration: on the
33-clip cohort the fit reproduces the raw pitch points in the pitch control
window (frames 1 to 31) with a residual of p50 0.000 m and max 0.49 m. Outside
the window two of 23,649 frames reach 5.5 and 7.6 m, each from one off box.
``bbox_pitch`` is a refined position and fits worse (p99 0.74 m), so it is not
used here.

Fitting needs the raw labels (``SOCCERNET_LOCAL_DIR``); the result is cached so
later eval runs do not.
"""

from __future__ import annotations

import errno
import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.calibration import PITCH_LENGTH_M, PITCH_WIDTH_M
from bfcv.io import LABELS_FILE, frame_image_ids, gsr_root

GT_H_COLUMNS = ["h00", "h01", "h02", "h10", "h11", "h12", "h20", "h21", "h22"]
# Players, goalkeepers, referees and the ball; pitch lines and cameras have no box.
BOX_CATEGORIES = (1, 2, 3, 4)
# The three bottom points of one box are collinear, so a fit needs four boxes.
MIN_BOXES = 4
POINTS_PER_BOX = 3

Correspondences = tuple[NDArray[np.float64], NDArray[np.float64]]


def label_correspondences(labels: Mapping[str, Any]) -> dict[int, Correspondences]:
    """Image and pitch points of every labelled box bottom, per frame.

    Args:
        labels: a clip's ``Labels-GameState.json``.

    Returns:
        frame_idx -> ``(img_xy, pitch_xy)``, both (K, 2) float64: pixels and pitch
        metres (origin at a corner, as the pipeline), ``POINTS_PER_BOX`` rows per box.
    """
    frame_of = {img: f for f, img in frame_image_ids(labels).items() if img is not None}
    img: dict[int, list[tuple[float, float]]] = {}
    pitch: dict[int, list[tuple[float, float]]] = {}
    for a in labels["annotations"]:
        box, raw = a.get("bbox_image"), a.get("bbox_pitch_raw")
        frame = frame_of.get(a.get("image_id"))
        if a.get("category_id") not in BOX_CATEGORIES or not box or not raw or frame is None:
            continue
        bottom = box["y"] + box["h"]
        img.setdefault(frame, []).extend(
            [(box["x"], bottom), (box["x"] + box["w"], bottom), (box["x_center"], bottom)]
        )
        pitch.setdefault(frame, []).extend(
            (
                raw[f"x_bottom_{side}"] + PITCH_LENGTH_M / 2,
                raw[f"y_bottom_{side}"] + PITCH_WIDTH_M / 2,
            )
            for side in ("left", "right", "middle")
        )
    return {f: (np.array(img[f], np.float64), np.array(pitch[f], np.float64)) for f in sorted(img)}


def fit_homography(
    img_xy: NDArray[np.float64], pitch_xy: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """(3, 3) image pixels to pitch metres, least squares over all points.

    Args:
        img_xy: (K, 2) pixels, ``POINTS_PER_BOX`` per box.
        pitch_xy: (K, 2) pitch metres.

    Returns:
        The homography, or None with fewer than ``MIN_BOXES`` boxes or no finite fit.
    """
    if len(img_xy) < MIN_BOXES * POINTS_PER_BOX:
        return None
    H, _ = cv2.findHomography(img_xy, pitch_xy, 0)
    if H is None or not np.isfinite(H).all():
        return None
    return H


def fit_gt_homographies(clips: Iterable[tuple[str, str, Path]]) -> pd.DataFrame:
    """One row per labelled frame with a fit: ``split, clip_id, frame_idx, h00..h22``.

    Args:
        clips: ``(split, clip_id, clip_path)`` per clip.
    """
    rows = []
    for split, clip_id, clip_path in clips:
        with open(clip_path / LABELS_FILE) as f:
            labels = json.load(f)
        for frame_idx, (img, pitch) in label_correspondences(labels).items():
            H = fit_homography(img, pitch)
            if H is not None:
                rows.append([split, clip_id, frame_idx, *H.ravel()])
    return pd.DataFrame(rows, columns=["split", "clip_id", "frame_idx", *GT_H_COLUMNS])


def fit_cohort_from_labels(cohort: pd.DataFrame, env_file: Path) -> pd.DataFrame:
    """``fit_gt_homographies`` over the cohort clips, labels from ``SOCCERNET_LOCAL_DIR``.

    Args:
        cohort: table with a ``split, clip_id`` row for every cohort clip.
        env_file: ``.env`` that sets ``SOCCERNET_LOCAL_DIR``.

    Raises:
        RuntimeError: ``SOCCERNET_LOCAL_DIR`` is unset or does not exist.
    """
    root = gsr_root(env_file)
    clips = cohort[["split", "clip_id"]].drop_duplicates().itertuples(index=False, name=None)
    return fit_gt_homographies((split, clip_id, root / split / clip_id) for split, clip_id in clips)


def load_gt_homographies(path: Path, fit: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """Read the cached GT homographies, fitting and writing them on the first call.

    Args:
        path: cache parquet.
        fit: builds the table from the labels; raises ``RuntimeError`` when the
            labels are unavailable.

    Raises:
        FileNotFoundError: the cache is missing and the labels are unavailable.
    """
    if path.is_file():
        return pd.read_parquet(path)
    try:
        table = fit()
    except RuntimeError as e:
        raise FileNotFoundError(errno.ENOENT, f"not cached and cannot fit: {e}", str(path)) from e
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return table
