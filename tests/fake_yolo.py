"""Scripted stand-in for ``ultralytics.YOLO`` with the ``track`` surface the thesis uses,
plus ``predict`` for the raw A2 ball detector.

Two instances built with the same seed return the same boxes for the same call
sequence, so the thesis code and the port can be fed identical detector output
without weights.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


class FakeBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray, ids: Any) -> None:
        self.xyxy = torch.from_numpy(xyxy)
        self.conf = torch.from_numpy(conf)
        self.cls = torch.from_numpy(cls)
        self.id = None if ids is None else torch.from_numpy(ids)

    def __len__(self) -> int:
        return len(self.conf)


class FakeResult:
    def __init__(self, boxes: FakeBoxes | None) -> None:
        self.boxes = boxes


class FakeYolo:
    """Random boxes per call. About 10% of frames are empty, 15% have no ids."""

    def __init__(self, seed: int, width: int, height: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._width = width
        self._height = height
        self.predictor = None
        self.calls: list[dict[str, Any]] = []

    def track(self, source: np.ndarray, **kwargs: Any) -> list[FakeResult]:
        self.calls.append(kwargs)
        rng = self._rng
        if rng.random() < 0.1:
            return [FakeResult(None)]
        n = int(rng.integers(1, 10))
        x1 = rng.uniform(-20, self._width, n)
        y1 = rng.uniform(-20, self._height, n)
        w = rng.uniform(0, 50, n) * (rng.random(n) > 0.05)
        h = rng.uniform(5, 90, n)
        xyxy = np.column_stack([x1, y1, x1 + w, y1 + h]).astype(np.float32)
        conf = rng.uniform(kwargs["conf"], 1.0, n).astype(np.float32)
        cls = rng.choice(kwargs["classes"], size=n).astype(np.float32)
        ids = None
        if rng.random() >= 0.15:
            ids = rng.choice(np.arange(1, 13), size=n, replace=False).astype(np.float32)
        return [FakeResult(FakeBoxes(xyxy, conf, cls, ids))]

    def predict(self, source: np.ndarray, **kwargs: Any) -> list[FakeResult]:
        """Same boxes as ``track``, never with ids. Records the image shape too."""
        result = self.track(source, **kwargs)[0]
        self.calls[-1] = {**kwargs, "shape": source.shape}
        if result.boxes is not None:
            result.boxes.id = None
        return [result]
