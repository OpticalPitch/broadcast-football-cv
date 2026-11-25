"""One detection pass, cached, read back as a ``Detector`` (ND step A).

The ND chain needs the RF-DETR boxes of every frame of the touch label windows twice:
the players for the tracker and the ball for the ball track. ``detect_frames`` runs the
detector once per frame with a low score floor and keeps every box of every class.
``CachedDetector`` hands a frame's boxes back behind the ``Detector`` protocol at the
threshold and with the merge of the live detector, and ``ball_box_arrays`` writes the
ball class in the format of the B3 ball box cache (``bfcv.touch.ball_boxes``).

A cache file holds, per clip: ``run_frames`` (T,) the 1-based frames the detector ran
on, ``load_s`` and ``detect_s`` (T,) the seconds per frame of loading and detecting,
``det_frame`` (N,), ``det_bbox`` (N, 4) xyxy image pixels, ``det_score`` (N,) and
``det_class`` (N,) pipeline class ids, boxes over the score floor, in the order the
detector returns them (best score first per frame).

The cache reproduces the live detector as long as the model's boxes over a threshold do
not depend on the threshold it is called with, which holds for a model that picks its
boxes first and then thresholds them (DETR's top-k). Greedy NMS on the boxes from the
floor and then the threshold gives what the threshold and then NMS gives: a box is only
ever removed by a box of higher score, and that one is over the threshold too.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from bfcv.interfaces import Detections, Detector, Image
from bfcv.tiling import nms


def detect_frames(
    detector: Detector, frames: Iterable[int], load_image: Callable[[int], Image | None]
) -> dict[str, NDArray]:
    """Run the detector on each frame and collect the arrays of a cache file.

    Args:
        detector: gives every class to keep, with the cache's score floor as threshold.
        frames: 1-based frames to run on, ascending.
        load_image: the (H, W, 3) BGR frame, or None for a frame without an image, which
            is skipped and not in ``run_frames``.
    """
    ran: list[int] = []
    load_s: list[float] = []
    detect_s: list[float] = []
    parts: list[Detections] = []
    for frame in frames:
        t0 = time.perf_counter()
        image = load_image(frame)
        t1 = time.perf_counter()
        if image is None:
            continue
        found = detector.detect(image, frame)
        t2 = time.perf_counter()
        ran.append(int(frame))
        load_s.append(t1 - t0)
        detect_s.append(t2 - t1)
        parts.append(found)
    return {
        "run_frames": np.array(ran, dtype=np.int64),
        "load_s": np.array(load_s, dtype=np.float64),
        "detect_s": np.array(detect_s, dtype=np.float64),
        "det_frame": _cat([p.frame_idx for p in parts], np.int64, (0,)),
        "det_bbox": _cat([p.bbox_xyxy_px for p in parts], np.float64, (0, 4)),
        "det_score": _cat([p.score for p in parts], np.float64, (0,)),
        "det_class": _cat([p.class_id for p in parts], np.int64, (0,)),
    }


def _cat(arrays: list[NDArray], dtype: type, empty: tuple[int, ...]) -> NDArray:
    if not arrays:
        return np.zeros(empty, dtype=dtype)
    return np.concatenate([np.asarray(a, dtype=dtype).reshape((-1, *empty[1:])) for a in arrays])


def save_cache(path: Path, arrays: dict[str, NDArray]) -> None:
    """Write the arrays of ``detect_frames`` as one uncompressed ``.npz``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def load_cache(path: Path) -> dict[str, NDArray]:
    """The arrays of one cache file."""
    if not path.is_file():
        raise FileNotFoundError(f"no cached detections: {path}")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


@dataclass(frozen=True)
class CachedDetectorConfig:
    """What the live detector would have been called with.

    Attributes:
        classes: pipeline class ids to keep.
        threshold: score a box must exceed; at least the cache's floor.
        agnostic_nms_iou: merge boxes of the kept classes that overlap by more than this
            IoU, keeping the better one; None for none. As ``RFDetrConfig``.
    """

    classes: tuple[int, ...]
    threshold: float
    agnostic_nms_iou: float | None


class CachedDetector:
    """``Detector`` over one clip's cache file; the image is not looked at.

    Raises on a frame the detector did not run on, so a run cannot quietly see a frame
    without boxes that the live detector would have given boxes for.
    """

    def __init__(self, arrays: dict[str, NDArray], config: CachedDetectorConfig) -> None:
        self._config = config
        self._ran = set(arrays["run_frames"].tolist())
        frame = arrays["det_frame"]
        order = np.argsort(frame, kind="stable")  # the detector's order within a frame
        self._frame = frame[order]
        self._bbox = arrays["det_bbox"][order]
        self._score = arrays["det_score"][order]
        self._class = arrays["det_class"][order]

    def detect(self, image: Image, frame_idx: int) -> Detections:
        """The frame's cached boxes of the configured classes over the threshold, best
        score first, merged as the live detector merges them."""
        if frame_idx not in self._ran:
            raise KeyError(f"frame {frame_idx} is not in the detection cache")
        cfg = self._config
        lo, hi = np.searchsorted(self._frame, [frame_idx, frame_idx + 1])
        idx = np.arange(lo, hi)
        idx = idx[np.isin(self._class[idx], cfg.classes) & (self._score[idx] > cfg.threshold)]
        idx = idx[np.argsort(-self._score[idx], kind="stable")]
        if cfg.agnostic_nms_iou is not None and len(idx) > 0:
            idx = idx[nms(self._bbox[idx], self._score[idx], cfg.agnostic_nms_iou)]
        return Detections(
            frame_idx=np.full(len(idx), frame_idx, dtype=np.int64),
            bbox_xyxy_px=self._bbox[idx],
            score=self._score[idx],
            class_id=self._class[idx],
        )


def ball_box_arrays(arrays: dict[str, NDArray], class_id: int, floor: float) -> dict[str, NDArray]:
    """One clip's ball boxes in the format of the B3 ball box cache.

    Args:
        arrays: a cache file.
        class_id: pipeline class id of the ball.
        floor: boxes are kept from this score, as the B3 cache's floor.
    """
    keep = (arrays["det_class"] == class_id) & (arrays["det_score"] >= floor)
    return {
        "run_frames": arrays["run_frames"],
        "load_s": arrays["load_s"],
        "detect_s": arrays["detect_s"],
        "det_frame": arrays["det_frame"][keep],
        "det_bbox": arrays["det_bbox"][keep],
        "det_score": arrays["det_score"][keep],
    }
