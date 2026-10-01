"""TVCalib wrapper with cached homographies, behind `bfcv.interfaces.Calibrator`.

Ported in Step 0, cut point 1, from the thesis ``load_tvcalib_lookup``
(``scripts/_pipeline_core.py`` @ ``v1.0-thesis``). TVCalib itself is never rerun
here; homographies come from the cached ``homographies_tvcalib.parquet``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.interfaces import Homographies

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

# TVCalib pitch coordinates have their origin at the centre spot. This shifts
# them to the top-left pitch corner, so x is in [0, 105] and y in [0, 68].
T_CENTRED_TO_TOPLEFT = np.array(
    [
        [1.0, 0.0, PITCH_LENGTH_M / 2],
        [0.0, 1.0, PITCH_WIDTH_M / 2],
        [0.0, 0.0, 1.0],
    ]
)

_H_COLUMNS = ["h00", "h01", "h02", "h10", "h11", "h12", "h20", "h21", "h22"]


def on_pitch(x_m: float, y_m: float, margin_m: float = 0.0) -> bool:
    """True if a point in pitch metres lies on the pitch, edges included.

    Args:
        x_m, y_m: the point in pitch metres.
        margin_m: also accept points up to this far outside, in
            ``[-m, 105 + m] x [-m, 68 + m]``. 0 is the thesis check.
    """
    m = margin_m
    return -m <= x_m <= PITCH_LENGTH_M + m and -m <= y_m <= PITCH_WIDTH_M + m


def image_to_pitch(H_world_to_image: NDArray[np.float64]) -> NDArray[np.float64] | None:
    """Turn one cached TVCalib matrix into an image-pixel to pitch-metre homography.

    Args:
        H_world_to_image: (3, 3) float64, TVCalib world (centred, metres) to image
            pixels.

    Returns:
        (3, 3) float64 mapping homogeneous pixels to top-left pitch metres, or None
        if the input is non-finite or singular (TVCalib did not converge).
    """
    # np.linalg.inv returns NaN (without raising) for non-finite input, so reject
    # those frames here. Per-matrix inv and matmul keep results bit-identical to
    # the thesis; do not batch these.
    if not np.isfinite(H_world_to_image).all():
        return None
    try:
        H_image_to_world = np.linalg.inv(H_world_to_image)
    except np.linalg.LinAlgError:
        return None
    return T_CENTRED_TO_TOPLEFT @ H_image_to_world


def project_points(H: NDArray[np.float64], pts_xy: NDArray[np.floating]) -> NDArray[np.float64]:
    """Project image points to the pitch with one homography.

    Port of the thesis ``project_points``. Float32 input is upcast to float64 by the
    homogeneous stack, as in the thesis. Project all points of a frame in one call:
    the matmul result can depend on how many columns go through it at once.

    Args:
        H: (3, 3) float64, image pixels to pitch metres.
        pts_xy: (N, 2) points in pixels.

    Returns:
        (N, 2) float64 pitch metres, or ``pts_xy`` unchanged when N is 0.
    """
    if len(pts_xy) == 0:
        return pts_xy
    homo = np.column_stack([pts_xy, np.ones(len(pts_xy))])
    out = (H @ homo.T).T
    return out[:, :2] / out[:, 2:3]


def valid_by_frame(homographies: Homographies) -> dict[int, NDArray[np.float64]]:
    """Map frame_idx to its (3, 3) homography, for valid frames only."""
    return {
        int(frame): H
        for frame, H, ok in zip(
            homographies.frame_idx, homographies.H, homographies.valid, strict=True
        )
        if ok
    }


class TVCalibCache:
    """Calibrator that serves homographies from a cached TVCalib parquet.

    The parquet has one row per (split, clip_id, frame_idx) with the world-to-image
    matrix in columns ``h00`` to ``h22``. Frames whose matrix is non-finite or
    singular are kept with ``valid=False`` and a NaN ``H``.
    """

    def __init__(self, cache_path: Path) -> None:
        df = pd.read_parquet(cache_path)

        splits_per_clip = df.groupby("clip_id")["split"].nunique()
        ambiguous = sorted(splits_per_clip.index[splits_per_clip > 1])
        if ambiguous:
            raise ValueError(f"clip_id appears in more than one split: {ambiguous}")
        duplicated = df.duplicated(["clip_id", "frame_idx"])
        if duplicated.any():
            pairs = df.loc[duplicated, ["clip_id", "frame_idx"]].values.tolist()
            raise ValueError(f"duplicate (clip_id, frame_idx) rows: {pairs[:10]}")

        matrices = df[_H_COLUMNS].to_numpy(dtype=np.float64).reshape(-1, 3, 3)
        frame_idx = df["frame_idx"].to_numpy(dtype=np.int64)

        self._clips: dict[str, Homographies] = {}
        for clip_id, rows in df.groupby("clip_id").indices.items():
            rows = rows[np.argsort(frame_idx[rows], kind="stable")]
            H = np.full((len(rows), 3, 3), np.nan)
            valid = np.zeros(len(rows), dtype=bool)
            for i, row in enumerate(rows):
                H_pitch = image_to_pitch(matrices[row])
                if H_pitch is not None:
                    H[i] = H_pitch
                    valid[i] = True
            clip_frames = frame_idx[rows]
            for array in (clip_frames, H, valid):
                array.flags.writeable = False
            self._clips[str(clip_id)] = Homographies(
                clip_id=str(clip_id), frame_idx=clip_frames, H=H, valid=valid
            )

    @property
    def clip_ids(self) -> list[str]:
        """Clip ids present in the cache, sorted."""
        return sorted(self._clips)

    def homographies(self, clip_id: str) -> Homographies:
        """Return the cached homographies of a clip, sorted by frame_idx.

        Raises:
            KeyError: if the clip is not in the cache.
        """
        try:
            return self._clips[clip_id]
        except KeyError:
            raise KeyError(f"no cached homographies for clip {clip_id!r}") from None
