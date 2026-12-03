"""RF-DETR adapter behind `bfcv.interfaces.Detector` (L1 option (b), A6).

RF-DETR (the ``rfdetr`` package and its Nano to Large detection checkpoints) is Apache
2.0. It lives in the optional dependency group ``rfdetr``; this is the only module that
imports it, and only inside ``load_rfdetr``, so the module itself imports in the core
environment.

Weights are a local file under ``RFDETR_WEIGHTS_DIR``, downloaded once by hand and pinned
by its sha256 in the config. Nothing is downloaded here: a missing file is an error, and
``rfdetr`` fetches neither weights nor a backbone when it is handed an existing file.

The model's class ids are not the pipeline's: a config map takes them over (COCO person
to the player class, a fine-tuned goalkeeper to the player class as well).
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from dotenv import load_dotenv

from bfcv.interfaces import Detections, Image
from bfcv.tiling import nms

ENV_VAR = "RFDETR_WEIGHTS_DIR"


class RFDetrModel(Protocol):
    """What the adapter needs of an ``rfdetr`` model: ``predict`` on one RGB image,
    returning ``xyxy`` (N, 4), ``confidence`` (N,) and ``class_id`` (N,) of the boxes
    over the threshold (a ``supervision.Detections``); on a list of images, one forward
    call over the batch and a list of such results, one per image."""

    def predict(self, images: Any, threshold: float = ..., **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class RFDetrWeights:
    """A checkpoint file and its checksum.

    Attributes:
        file: file name under ``RFDETR_WEIGHTS_DIR``. A released checkpoint keeps its
            canonical name (e.g. ``rf-detr-medium.pth``), from which ``rfdetr`` tells
            the model size.
        sha256: checksum of the file; None while it is not pinned, which no run accepts.
    """

    file: str
    sha256: str | None


@dataclass(frozen=True)
class RFDetrConfig:
    """Arguments for one ``predict`` call per image.

    Attributes:
        classes: pipeline class ids to keep, after the map.
        threshold: confidence a box must exceed.
        class_map: model class id to pipeline class id; boxes of other classes are
            dropped.
        agnostic_nms_iou: merge boxes of different classes that overlap by more than
            this IoU, keeping the better one (a player and a referee on one person);
            None for none. The model itself needs no NMS.
    """

    classes: tuple[int, ...]
    threshold: float
    class_map: Mapping[int, int]
    agnostic_nms_iou: float | None

    @classmethod
    def from_dict(
        cls, d: Mapping[str, Any], class_map: Mapping[int, int], agnostic_nms_iou: float | None
    ) -> RFDetrConfig:
        """Read ``classes`` and ``conf`` of a detector section of the pipeline config."""
        cfg = cls(
            classes=tuple(int(c) for c in d["classes"]),
            threshold=float(d["conf"]),
            class_map=dict(class_map),
            agnostic_nms_iou=agnostic_nms_iou,
        )
        if not 0 <= cfg.threshold < 1:
            raise ValueError(f"conf must be in [0, 1), got {cfg.threshold}")
        return cfg


def weights_root(env_file: Path | None = None) -> Path:
    """Return the directory under ``RFDETR_WEIGHTS_DIR``.

    Raises:
        RuntimeError: if the variable is unset or the directory does not exist.
    """
    load_dotenv(env_file)
    base = os.environ.get(ENV_VAR)
    if not base:
        raise RuntimeError(f"{ENV_VAR} is not set; add it to .env")
    root = Path(base)
    if not root.is_dir():
        raise RuntimeError(f"RF-DETR weights directory not found at {root}")
    return root


def resolve_weights(weights: RFDetrWeights, root: Path) -> Path:
    """Return the local path of the pinned checkpoint. Never downloads.

    Raises:
        FileNotFoundError: if the file is not under ``root``.
        ValueError: if the name leaves ``root``, the checksum is not pinned, or the
            file has another checksum.
    """
    path = (root / weights.file).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"weights file must lie inside {root}: {weights.file}")
    if not path.is_file():
        raise FileNotFoundError(
            f"RF-DETR weights not found at {path}; download the file once by hand, "
            "the code downloads nothing"
        )
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    found = digest.hexdigest()
    if weights.sha256 is None:
        raise ValueError(
            f"the checksum of {weights.file} is not pinned in the config; "
            f"the file at {path} has sha256 {found}"
        )
    if found != weights.sha256:
        raise ValueError(
            f"{path} has another checksum than the config pins: {found} against {weights.sha256}"
        )
    return path


def load_rfdetr(path: Path, device: str, resolution: int | None) -> RFDetrModel:
    """Load an RF-DETR model from a local checkpoint, a released one or a fine-tuned one.

    ``rfdetr`` reads the model size from the checkpoint, or from the file name for a
    released checkpoint. The path must exist (``resolve_weights``): then ``rfdetr``
    downloads nothing.

    Args:
        path: checkpoint file.
        device: torch device.
        resolution: square input size in pixels, None for the checkpoint's own.
    """
    from rfdetr import RFDETR  # optional group `rfdetr`; imported nowhere else

    if not path.is_file():
        raise FileNotFoundError(path)
    kwargs: dict[str, Any] = {"device": device}
    if resolution is not None:
        kwargs["resolution"] = resolution
    # rfdetr keeps the weights on the CPU until the first predict moves them to the device;
    # RFDetrDetector checks the device after its first call (``check_device``).
    return RFDETR.from_checkpoint(str(path), **kwargs)


def model_device(model: Any) -> str | None:
    """The device type the weights of a loaded ``rfdetr`` model are on (``mps``, ``cuda``,
    ``cpu``); None for a model that is not a torch module inside (a test double)."""
    module = getattr(getattr(model, "model", None), "model", None)
    parameters = getattr(module, "parameters", None)
    if parameters is None:
        return None
    first = next(iter(parameters()), None)
    return None if first is None else str(first.device.type)


def check_device(model: Any, device: str) -> None:
    """Raise if the model's weights are not on the configured device type (after its first
    predict: ``rfdetr`` moves them there lazily).

    Raises:
        RuntimeError: e.g. ``mps`` configured and the weights on ``cpu``.
    """
    found = model_device(model)
    wanted = device.split(":")[0]
    if found is not None and found != wanted:
        raise RuntimeError(f"RF-DETR runs on {found}, the config asks for {device}")


class RFDetrDetector:
    """``Detector`` running ``predict`` on one image per call: raw boxes, no ids.

    ``detect_batch`` runs ``predict`` once on several images (one forward call), each
    image's boxes going through the same steps as ``detect``'s."""

    def __init__(self, model: RFDetrModel, config: RFDetrConfig, device: str | None = None) -> None:
        self._model = model
        self._config = config
        self._device = device  # checked after the first predict (rfdetr moves it then)

    @classmethod
    def from_weights(
        cls, path: Path, config: RFDetrConfig, device: str, resolution: int | None = None
    ) -> RFDetrDetector:
        return cls(load_rfdetr(path, device, resolution), config, device)

    def _predict(self, rgb: Any) -> Any:
        result = self._model.predict(rgb, threshold=self._config.threshold,
                                     include_source_image=False)  # fmt: skip
        if self._device is not None:
            check_device(self._model, self._device)
            self._device = None
        return result

    def detect(self, image: Image, frame_idx: int) -> Detections:
        """Boxes of the configured classes in frame pixels, best score first."""
        # The model takes RGB; frames are BGR.
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        return self._boxes(self._predict(rgb), frame_idx)

    def detect_batch(self, images: Sequence[Image], frame_idx: Sequence[int]) -> list[Detections]:
        """``detect`` of each image, from one ``predict`` call on all of them."""
        if len(images) != len(frame_idx):
            raise ValueError(f"{len(images)} images and {len(frame_idx)} frame indices")
        if not images:
            return []
        rgb = [np.ascontiguousarray(image[:, :, ::-1]) for image in images]
        results = self._predict(rgb)
        if not isinstance(results, list) or len(results) != len(images):
            raise RuntimeError(f"predict on {len(images)} images gave no list of as many results")
        return [self._boxes(r, f) for r, f in zip(results, frame_idx, strict=True)]

    def _boxes(self, result: Any, frame_idx: int) -> Detections:
        """One image's ``predict`` result as ``Detections``: classes mapped and kept,
        best score first, class-agnostic NMS."""
        cfg = self._config
        bbox = np.asarray(result.xyxy, dtype=np.float32).reshape(-1, 4).astype(np.float64)
        score = np.asarray(result.confidence, dtype=np.float32).astype(np.float64).reshape(-1)
        model_class = np.asarray(result.class_id).astype(np.int64).reshape(-1)

        class_id = np.array([cfg.class_map.get(int(c), -1) for c in model_class], dtype=np.int64)
        keep = np.flatnonzero(np.isin(class_id, cfg.classes))
        keep = keep[np.argsort(-score[keep], kind="stable")]
        if cfg.agnostic_nms_iou is not None and len(keep) > 0:
            keep = keep[nms(bbox[keep], score[keep], cfg.agnostic_nms_iou)]
        return Detections(
            frame_idx=np.full(len(keep), frame_idx, dtype=np.int64),
            bbox_xyxy_px=bbox[keep],
            score=score[keep],
            class_id=class_id[keep],
        )
