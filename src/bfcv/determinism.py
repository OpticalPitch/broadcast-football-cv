"""Seeds and deterministic kernels for bit-reproducible CPU runs.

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
