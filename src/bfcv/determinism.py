"""Seeds, deterministic kernels and a fixed thread count for reproducible CPU runs.

A CPU run is bit-reproducible on one machine at one thread count. Across machines,
or at another thread count, the detector's floats drift in the last digits (owner
decision of 2026-11-21, Project 1 plan, Step 0).

Ported in Step 0, cut point 2, from the thesis ``set_deterministic``
(``scripts/_pipeline_core.py`` @ ``v1.0-thesis``).
"""

from __future__ import annotations

import random

import numpy as np
import torch


def set_deterministic(seed: int) -> None:
    """Seed ``random``, ``numpy`` and ``torch`` and force deterministic torch kernels.

    Call once at the start of a pipeline entry point, before any model runs. On CPU
    the YOLO forward pass is bit-deterministic; the seeds are hygiene.

    Args:
        seed: seed for all three RNGs (the thesis uses 10, same as TVCalib).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # warn_only: ops without a deterministic kernel warn instead of raising; on CPU
    # they are deterministic anyway.
    torch.use_deterministic_algorithms(True, warn_only=True)


def set_num_threads(n: int) -> None:
    """Fix torch's intra-op thread count, which changes the detector's float sums.

    Ultralytics resets the count whenever it sets up a predictor; on that path use
    ``bfcv.detection.pin_ultralytics_threads``, which calls this.

    Args:
        n: threads, at least 1.

    Raises:
        ValueError: if ``n`` is under 1.
        RuntimeError: if torch does not take the value.
    """
    if n < 1:
        raise ValueError(f"num_threads must be at least 1, got {n}")
    torch.set_num_threads(n)
    if torch.get_num_threads() != n:
        raise RuntimeError(f"torch runs {torch.get_num_threads()} threads, asked for {n}")
