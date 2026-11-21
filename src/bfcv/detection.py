"""Ultralytics YOLO adapters: YOLO + ByteTrack behind `bfcv.interfaces.Tracker`, and
raw ``predict`` behind `bfcv.interfaces.Detector`.

Ported in Step 0, cut point 2, from the thesis ``track_frame``, ``detect_ball_frame``
and ``reset_tracker`` (``scripts/_pipeline_core.py`` @ ``v1.0-thesis``) and the Soccana
weight loading in ``scripts/run_optimized_pipeline.py``.

Ultralytics is AGPL-3.0: this is the only module that imports it. Detection and
tracking are fused here because the thesis ran ByteTrack inside ``YOLO.track``:

- Returned boxes are ByteTrack states (Kalman mean), not raw detections.
- If ByteTrack returns no tracks for a frame, the raw detections come back without
  ids (``track_id = -1``).
- Track ids come from one process-wide counter shared by every tracker instance.
  The thesis ran the player tracker and then the ball tracker on every frame, so
  ball tracks use up ids and shift player ids. Callers must keep that call order.
"""

from __future__ import annotations

import os

# Before the first ultralytics import: no online checks, no network in runs or tests.
os.environ.setdefault("YOLO_OFFLINE", "True")

from collections.abc import Iterator, Mapping  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import ultralytics.utils.torch_utils as _yolo_torch_utils  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.trackers.byte_tracker import BYTETracker  # noqa: E402

from bfcv.determinism import set_num_threads  # noqa: E402
from bfcv.interfaces import Detections, Image, Tracks  # noqa: E402


@dataclass(frozen=True)
class SoccanaWeights:
    """Hugging Face location of the detector weights, pinned to one commit."""

    repo_id: str
    filename: str
    revision: str


@dataclass(frozen=True)
class YoloTrackConfig:
    """Arguments for one ``YOLO.track`` call per frame.

    Attributes:
        classes: detector class ids to keep.
        conf: confidence threshold.
        imgsz: inference size in pixels (Soccana was trained at 1280).
        augment: test-time augmentation.
        agnostic_nms: class-agnostic NMS.
        tracker: ultralytics tracker config file, e.g. ``bytetrack.yaml``.
        device: torch device; ``cpu`` for bit-reproducible runs (one machine, fixed thread count).
    """

    classes: tuple[int, ...]
    conf: float
    imgsz: int
    augment: bool
    agnostic_nms: bool
    tracker: str
    device: str

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], device: str) -> YoloTrackConfig:
        return cls(
            classes=tuple(int(c) for c in d["classes"]),
            conf=float(d["conf"]),
            imgsz=int(d["imgsz"]),
            augment=bool(d["augment"]),
            agnostic_nms=bool(d["agnostic_nms"]),
            tracker=str(d["tracker"]),
            device=device,
        )


@dataclass(frozen=True)
class YoloPredictConfig:
    """Arguments for one ``YOLO.predict`` call per image, without a tracker.

    Attributes:
        classes: detector class ids to keep.
        conf: confidence threshold.
        imgsz: inference size in pixels; a 640 px tile at 1280 is upscaled 2x.
        augment: test-time augmentation.
        agnostic_nms: class-agnostic NMS.
        device: torch device; ``cpu`` for bit-reproducible runs (one machine, fixed thread count).
    """

    classes: tuple[int, ...]
    conf: float
    imgsz: int
    augment: bool
    agnostic_nms: bool
    device: str

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], device: str) -> YoloPredictConfig:
        return cls(
            classes=tuple(int(c) for c in d["classes"]),
            conf=float(d["conf"]),
            imgsz=int(d["imgsz"]),
            augment=bool(d["augment"]),
            agnostic_nms=bool(d["agnostic_nms"]),
            device=device,
        )


def resolve_weights(weights: SoccanaWeights, *, local_files_only: bool = False) -> Path:
    """Return the local path of the pinned weights, downloading them if allowed.

    Raises:
        huggingface_hub.errors.LocalEntryNotFoundError: if ``local_files_only`` and
            the file is not in the Hugging Face cache.
    """
    return Path(
        hf_hub_download(
            repo_id=weights.repo_id,
            filename=weights.filename,
            revision=weights.revision,
            local_files_only=local_files_only,
        )
    )


@contextmanager
def _full_pickle_torch_load() -> Iterator[None]:
    """Let ultralytics 8.3.107 unpickle its checkpoints under torch >= 2.6.

    torch 2.6 turned ``weights_only`` on by default, and ultralytics .pt files hold
    arbitrary globals. The thesis patched ``torch.load`` for the whole process; here
    the patch only lives while the checkpoint loads.
    """
    original = torch.load

    def load(*args: Any, **kwargs: Any) -> Any:
        return original(*args, **{**kwargs, "weights_only": False})

    torch.load = load
    try:
        yield
    finally:
        torch.load = original


def pin_ultralytics_threads(n: int) -> None:
    """Run YOLO at ``n`` torch threads.

    Ultralytics' ``select_device`` calls ``torch.set_num_threads(NUM_THREADS)`` whenever
    a predictor is set up, with ``NUM_THREADS = min(8, cpu_count - 1)``: 7 on the M3
    the goldens were written on, 8 on an M5 Pro. Setting the torch count alone is
    undone on the first frame, so the module global it reads is replaced too.

    Args:
        n: threads, at least 1.
    """
    set_num_threads(n)
    _yolo_torch_utils.NUM_THREADS = n


def load_yolo(weights_path: Path) -> YOLO:
    """Load a YOLO checkpoint (only trusted, pinned weights)."""
    with _full_pickle_torch_load():
        return YOLO(str(weights_path))


def tracks_from_arrays(
    xyxy: NDArray[np.float32],
    conf: NDArray[np.float32],
    cls: NDArray[np.integer],
    ids: NDArray[np.integer] | None,
    frame_idx: int,
) -> Tracks:
    """Pack one frame of ultralytics box arrays into ``Tracks``.

    Args:
        xyxy: (N, 4) float32 boxes in pixels.
        conf: (N,) float32 scores.
        cls: (N,) class ids.
        ids: (N,) track ids, or None when ByteTrack returned no tracks.
        frame_idx: frame the boxes belong to.

    Returns:
        Tracks with float64 boxes and scores (lossless copies of the float32 values)
        and ``track_id = -1`` where ``ids`` is None.
    """
    n = len(conf)
    track_id = np.full(n, -1, dtype=np.int64) if ids is None else ids.astype(np.int64)
    detections = Detections(
        frame_idx=np.full(n, frame_idx, dtype=np.int64),
        bbox_xyxy_px=np.asarray(xyxy, dtype=np.float32).reshape(n, 4).astype(np.float64),
        score=np.asarray(conf, dtype=np.float32).astype(np.float64),
        class_id=np.asarray(cls).astype(np.int64),
    )
    return Tracks(detections=detections, track_id=track_id)


class UltralyticsTracker:
    """``Tracker`` running ``YOLO.track(persist=True)`` with ByteTrack, one frame per call."""

    def __init__(self, model: YOLO, config: YoloTrackConfig) -> None:
        self._model = model
        self._config = config

    @classmethod
    def from_weights(cls, weights_path: Path, config: YoloTrackConfig) -> UltralyticsTracker:
        return cls(load_yolo(weights_path), config)

    def reset(self) -> None:
        """Clear ByteTrack state and restart the shared track id counter at 0.

        Before the first ``update`` there is no tracker yet; the thesis then relied on
        a fresh process. Resetting the counter anyway keeps ids independent of what
        ran earlier in the process.
        """
        predictor = getattr(self._model, "predictor", None)
        trackers = getattr(predictor, "trackers", None) if predictor is not None else None
        if trackers:
            trackers[0].reset()
        else:
            BYTETracker.reset_id()

    def update(self, image: Image, frame_idx: int) -> Tracks:
        cfg = self._config
        result = self._model.track(
            source=image,
            conf=cfg.conf,
            imgsz=cfg.imgsz,
            classes=list(cfg.classes),
            tracker=cfg.tracker,
            persist=True,
            device=cfg.device,
            verbose=False,
            augment=cfg.augment,
            agnostic_nms=cfg.agnostic_nms,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            empty = np.zeros(0)
            return tracks_from_arrays(np.zeros((0, 4)), empty, empty, None, frame_idx)
        return tracks_from_arrays(
            boxes.xyxy.cpu().numpy(),
            boxes.conf.cpu().numpy(),
            boxes.cls.cpu().numpy(),
            boxes.id.cpu().numpy() if boxes.id is not None else None,
            frame_idx,
        )


class UltralyticsDetector:
    """``Detector`` running ``YOLO.predict`` on one image per call: raw boxes, no ids."""

    def __init__(self, model: YOLO, config: YoloPredictConfig) -> None:
        self._model = model
        self._config = config

    @classmethod
    def from_weights(cls, weights_path: Path, config: YoloPredictConfig) -> UltralyticsDetector:
        return cls(load_yolo(weights_path), config)

    def detect(self, image: Image, frame_idx: int) -> Detections:
        cfg = self._config
        result = self._model.predict(
            source=image,
            conf=cfg.conf,
            imgsz=cfg.imgsz,
            classes=list(cfg.classes),
            device=cfg.device,
            verbose=False,
            augment=cfg.augment,
            agnostic_nms=cfg.agnostic_nms,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            empty = np.zeros(0)
            return tracks_from_arrays(np.zeros((0, 4)), empty, empty, None, frame_idx).detections
        return tracks_from_arrays(
            boxes.xyxy.cpu().numpy(),
            boxes.conf.cpu().numpy(),
            boxes.cls.cpu().numpy(),
            None,
            frame_idx,
        ).detections
