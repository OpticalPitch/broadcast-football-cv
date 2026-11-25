"""DeepLabV3-ResNet101 line segmenter behind ``bfcv.interfaces.LineSegmenter``.

The architecture and the input of TVCalib's segmenter: torchvision's DeepLabV3 with a
ResNet101 backbone (BSD-3 code), 29 outputs (``pitch.N_CLASSES``) and an auxiliary head,
fed the RGB frame resized to a short side of 256 px (455 by 256 for 16:9) and normalised
with the ImageNet mean and deviation. Two kinds of weights load into it: an own checkpoint
(``{"model": state_dict}``, tensors only) and, for the build check of the L1 calibration
round, TVCalib's ``train_59.pt``, which needs full unpickling and is loaded only after its
pinned checksum matched. Weights are local files; nothing is downloaded.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from numpy.typing import NDArray
from PIL import Image as PILImage
from torchvision.models.segmentation import DeepLabV3, deeplabv3_resnet101

from bfcv.interfaces import Image
from bfcv.lines.pitch import N_CLASSES
from bfcv.touch.skeleton import pinned_file

SHORT_SIDE_PX = 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_model(backbone: Path | None = None, backbone_sha256: str | None = None) -> DeepLabV3:
    """DeepLabV3-ResNet101 with ``N_CLASSES`` outputs and the auxiliary head.

    Args:
        backbone: a local torchvision ResNet101 state dict (``resnet101-63fe2227.pth``) to
            start the backbone from; random weights without one.
        backbone_sha256: its pinned checksum, required with ``backbone``.
    """
    model = deeplabv3_resnet101(
        weights=None, weights_backbone=None, num_classes=N_CLASSES, aux_loss=True
    )
    if backbone is not None:
        if backbone_sha256 is None:
            raise ValueError("a backbone file needs its sha256")
        state = torch.load(
            pinned_file(backbone, backbone_sha256), map_location="cpu", weights_only=True
        )
        state = {k: v for k, v in state.items() if not k.startswith("fc.")}
        missing, unexpected = model.backbone.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise ValueError(f"backbone does not fit: missing {missing}, unexpected {unexpected}")
    return model


def load_checkpoint(path: Path, sha256: str, trusted_pickle: bool = False) -> DeepLabV3:
    """A segmenter from a local checkpoint ``{"model": state_dict}``.

    Args:
        path: the file.
        sha256: its pinned checksum; checked before anything is read.
        trusted_pickle: unpickle in full (TVCalib's ``train_59.pt`` holds more than
            tensors). Only for a file whose checksum is pinned in the config.
    """
    pinned_file(path, sha256)
    state = torch.load(path, map_location="cpu", weights_only=not trusted_pickle)
    model = build_model()
    model.load_state_dict(state["model"])
    return model


def preprocess(images: Sequence[Image]) -> torch.Tensor:
    """(B, 3, 256, w) normalised tensor from BGR frames, as TVCalib feeds its segmenter."""
    tensors = []
    for image in images:
        pil = PILImage.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        t = TF.to_tensor(TF.resize(pil, SHORT_SIDE_PX))
        tensors.append(TF.normalize(t, MEAN, STD))
    return torch.stack(tensors)


class DeepLabLineSegmenter:
    """``LineSegmenter`` on a DeepLabV3-ResNet101; CPU is the reproducible device."""

    def __init__(self, model: DeepLabV3, device: str = "cpu", batch_size: int = 8) -> None:
        self._model = model.to(device).eval()
        self._device = device
        self._batch_size = batch_size

    def segment(self, images: list[Image]) -> NDArray[np.uint8]:
        masks = []
        with torch.no_grad():
            for i in range(0, len(images), self._batch_size):
                x = preprocess(images[i : i + self._batch_size]).to(self._device)
                masks.append(self._model(x)["out"].argmax(1).to(torch.uint8).cpu().numpy())
        if not masks:
            return np.zeros((0, SHORT_SIDE_PX, 0), dtype=np.uint8)
        return np.concatenate(masks)
