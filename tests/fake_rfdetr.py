"""Scripted stand-in for an ``rfdetr`` model with the ``predict`` surface the adapter uses.

Two instances built with the same seed return the same boxes for the same call sequence,
so adapters can be tested without the ``rfdetr`` package or any weights.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# COCO category ids as the released checkpoints give them: person, sports ball, and one
# class the pipeline has no use for.
PERSON, BALL, BENCH = 1, 37, 15


class FakePrediction:
    """The fields of ``supervision.Detections`` the adapter reads."""

    def __init__(self, xyxy: np.ndarray, confidence: np.ndarray, class_id: np.ndarray) -> None:
        self.xyxy = xyxy
        self.confidence = confidence
        self.class_id = class_id


class FakeRfDetr:
    """Random boxes per call, only those over the threshold, as the model returns them.

    ``boxes`` scripts the answer in place of random boxes:
    ``(class_id, x1, y1, x2, y2, score)`` per box.
    """

    def __init__(
        self,
        seed: int,
        width: int,
        height: int,
        boxes: list[tuple[int, float, float, float, float, float]] | None = None,
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self._width = width
        self._height = height
        self._boxes = boxes
        self.calls: list[dict[str, Any]] = []
        self.batches: list[int] = []

    def predict(
        self, images: np.ndarray | list[np.ndarray], threshold: float = 0.5, **kwargs: Any
    ) -> FakePrediction | list[FakePrediction]:
        """One image: its prediction. A list (one forward call in ``rfdetr``): one
        prediction per image, drawing from the random stream in the same order as calls
        on the images one by one would; ``batches`` records the list's length."""
        if isinstance(images, list):
            self.batches.append(len(images))
            return [self._one(im, threshold, **kwargs) for im in images]
        return self._one(images, threshold, **kwargs)

    def _one(self, images: np.ndarray, threshold: float, **kwargs: Any) -> FakePrediction:
        self.calls.append(
            {"shape": images.shape, "pixel": images[0, 0].tolist(), "threshold": threshold} | kwargs
        )
        if self._boxes is not None:
            rows = np.array(self._boxes, dtype=np.float64).reshape(-1, 6)
            xyxy, score, cls = rows[:, 1:5], rows[:, 5], rows[:, 0].astype(np.int64)
        else:
            rng = self._rng
            n = int(rng.integers(0, 12))
            x1 = rng.uniform(0, self._width - 30, n)
            y1 = rng.uniform(0, self._height - 60, n)
            xyxy = np.column_stack(
                [x1, y1, x1 + rng.uniform(8, 30, n), y1 + rng.uniform(20, 60, n)]
            )
            score = rng.uniform(0.05, 1.0, n)
            cls = rng.choice([PERSON, BALL, BENCH], size=n, p=[0.8, 0.1, 0.1]).astype(np.int64)
        keep = score > threshold
        return FakePrediction(
            xyxy[keep].astype(np.float32), score[keep].astype(np.float32), cls[keep]
        )
