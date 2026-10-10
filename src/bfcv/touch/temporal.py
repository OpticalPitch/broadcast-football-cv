"""B5: a small temporal touch model over the feature rows of the frames around a frame.

The model sits behind ``FrameClassifier`` like the trees: a row holds the features of
``n_steps`` consecutive frames (``bfcv.touch.features.stack_window``), the frame to score
in the middle, and the model folds it back into a sequence. torch is used for this model
only here.
"""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from bfcv.touch.config import Conv1dConfig


class Conv1dFrameClassifier:
    """Two 1D convolutions over the frames of a window, then a linear layer over all of
    them, so the place of a pattern inside the window is kept.

    A missing feature (NaN) enters as 0 after standardising, with a second set of
    channels that marks it. Mean and spread come from the training rows of each fit.
    Runs on the CPU with fixed seeds.
    """

    def __init__(self, cfg: Conv1dConfig, n_steps: int) -> None:
        """
        Args:
            cfg: model and training settings.
            n_steps: frames per row; a row has ``n_steps * F`` columns, frame by frame.
        """
        self._cfg = cfg
        self._n_steps = n_steps
        self._net: nn.Module | None = None
        self._mean: NDArray[np.float64] | None = None
        self._std: NDArray[np.float64] | None = None

    def _tensor(self, x: NDArray[np.float64]) -> torch.Tensor:
        """(N, n_steps * F) rows as a (N, 2 * F, n_steps) float32 tensor."""
        assert self._mean is not None and self._std is not None
        seq = x.reshape(len(x), self._n_steps, -1)
        missing = np.isnan(seq)
        values = np.where(missing, 0.0, (seq - self._mean) / self._std)
        both = np.concatenate([values, missing.astype(np.float64)], axis=2)
        return torch.from_numpy(both.transpose(0, 2, 1).astype(np.float32))

    def fit(self, x: NDArray[np.float64], y: NDArray[np.bool_]) -> None:
        cfg = self._cfg
        seq = x.reshape(len(x), self._n_steps, -1)
        n_features = seq.shape[2]
        flat = seq.reshape(-1, n_features)
        seen = ~np.isnan(flat)
        count = np.maximum(seen.sum(axis=0), 1)
        self._mean = np.where(seen, flat, 0.0).sum(axis=0) / count
        spread = np.sqrt(np.where(seen, (flat - self._mean) ** 2, 0.0).sum(axis=0) / count)
        self._std = np.where(spread > 0, spread, 1.0)

        torch.manual_seed(cfg.seed)
        pad = cfg.kernel // 2
        net = nn.Sequential(
            nn.Conv1d(2 * n_features, cfg.channels, cfg.kernel, padding=pad),
            nn.ReLU(),
            nn.Conv1d(cfg.channels, cfg.channels, cfg.kernel, padding=pad),
            nn.ReLU(),
            nn.Flatten(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.channels * self._n_steps, 1),
        )
        inputs = self._tensor(x)
        target = torch.from_numpy(np.asarray(y, dtype=np.float32))
        n_positive = float(target.sum())
        # Positives weigh as much as negatives in total, as the trees' balanced weights.
        weight = torch.tensor((len(target) - n_positive) / max(n_positive, 1.0))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
        optimiser = torch.optim.Adam(
            net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        order = torch.Generator().manual_seed(cfg.seed)
        net.train()
        for _ in range(cfg.epochs):
            for rows in torch.randperm(len(target), generator=order).split(cfg.batch_size):
                optimiser.zero_grad()
                loss_fn(net(inputs[rows]).squeeze(1), target[rows]).backward()
                optimiser.step()
        self._net = net.eval()

    def score(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._net is None:
            raise RuntimeError("Conv1dFrameClassifier.score before fit")
        with torch.no_grad():
            logits = self._net(self._tensor(x)).squeeze(1)
        return torch.sigmoid(logits).numpy().astype(np.float64)
