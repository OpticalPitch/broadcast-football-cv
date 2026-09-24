"""Frozen thesis reference for cut point 1. Regression oracle only, do not edit.

Verbatim copy of ``T_CENTRED_TO_TOPLEFT`` and ``load_tvcalib_lookup`` from
``soccernet-setpiece-vision`` @ ``v1.0-thesis``, ``scripts/_pipeline_core.py``
lines 22-23, 100-106 and 178-218. The thesis never saved the transformed lookup,
so the port is checked against this function run on the golden parquet.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

T_CENTRED_TO_TOPLEFT = np.array(
    [
        [1.0, 0.0, PITCH_LENGTH_M / 2],
        [0.0, 1.0, PITCH_WIDTH_M / 2],
        [0.0, 0.0, 1.0],
    ]
)


def load_tvcalib_lookup(outputs_dir: Path) -> dict[tuple[str, str, int], np.ndarray]:
    """Load pre-computed TVCalib homographies and return a keyed lookup dict.

    Reads homographies_tvcalib.parquet, inverts each world-to-image matrix,
    and pre-multiplies by the centred-to-top-left coordinate transform so that
    callers receive a direct image-pixel-to-pitch-metres projection.

    Parameters
    ----------
    outputs_dir : Path
        Directory containing homographies_tvcalib.parquet.

    Returns
    -------
    dict
        Keys are (split, clip_id, frame_idx) tuples; values are 3x3 float64
        homography matrices (image pixels → pitch metres, top-left origin).
        Frames whose homography matrix is non-finite (TVCalib failed to
        converge) or singular are silently skipped.
    """
    df = pd.read_parquet(outputs_dir / "homographies_tvcalib.parquet")
    out: dict = {}
    for _, r in df.iterrows():
        H_world_to_image = np.array(
            [
                [r["h00"], r["h01"], r["h02"]],
                [r["h10"], r["h11"], r["h12"]],
                [r["h20"], r["h21"], r["h22"]],
            ]
        )
        # np.linalg.inv returns NaN (without raising) for non-finite input, so
        # reject those frames here rather than relying on downstream bounds
        # filtering to drop the resulting NaN-projected points.
        if not np.isfinite(H_world_to_image).all():
            continue
        try:
            H_image_to_world = np.linalg.inv(H_world_to_image)
        except np.linalg.LinAlgError:
            continue
        out[(r["split"], r["clip_id"], int(r["frame_idx"]))] = T_CENTRED_TO_TOPLEFT @ H_image_to_world
    return out
