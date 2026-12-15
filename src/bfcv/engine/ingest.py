"""Ingest stage: the time base of a run, ``frames`` (``docs/plans/ACTIVE.md``, step 1.2).

The video is decoded once, without converting frames to images, to read each frame's
presentation time as OpenCV's FFmpeg decoder gives it. That gives the frames that exist
after the container's edit list, which the header's frame count does not (an NPL Victoria
stream window: 3,804 in the header, 3,600 decoded, 60.0 s), and it proves the frame rate
constant: a variable-rate video is refused, never resampled on a wrong clock.

The decoded frames are resampled to the run's processed rate, nearest frame
(``bfcv.video.resample_indices``). ``frames`` maps each processed ``frame`` (1-based) to
its ``source_frame`` (0-based in decoding order) and ``t_s`` (its presentation time).
Later stages read frames through this table, so every stage sees the same ones.

Core dependencies only (OpenCV, NumPy, pandas).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.engine.run import EngineError, Stage, StageContext
from bfcv.video import resample_indices

# Largest deviation of one frame interval from the nominal one, as a share of it.
# Decoded timestamps of a constant-rate file agree to well under a microsecond.
MAX_INTERVAL_DEVIATION = 0.01


def decoded_timestamps_ms(path: Path) -> NDArray[np.float64]:
    """Presentation time in milliseconds of every frame the decoder gives, in order.

    Raises:
        EngineError: if the file cannot be opened or holds no frame.
    """
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise EngineError(f"cannot open video: {path}")
        stamps = []
        while capture.grab():
            stamps.append(capture.get(cv2.CAP_PROP_POS_MSEC))
    finally:
        capture.release()
    if not stamps:
        raise EngineError(f"no frame decoded from {path}")
    return np.asarray(stamps, dtype=np.float64)


def check_constant_rate(stamps_ms: NDArray[np.floating], fps: float) -> None:
    """Raise ``EngineError`` unless every frame lasts ``1 / fps`` seconds.

    Args:
        stamps_ms: (T,) decoded presentation times in milliseconds.
        fps: the container's nominal frame rate.
    """
    if len(stamps_ms) < 2:
        return
    nominal = 1000.0 / fps
    intervals = np.diff(stamps_ms)
    worst = float(np.max(np.abs(intervals - nominal)))
    if worst > MAX_INTERVAL_DEVIATION * nominal:
        i = int(np.argmax(np.abs(intervals - nominal)))
        raise EngineError(
            f"variable frame rate: frame {i + 1} lasts {intervals[i]:.3f} ms, "
            f"the nominal {fps:g} fps gives {nominal:.3f} ms; transcode to a constant "
            "rate first"
        )


def frames_table(
    run_id: str, stamps_ms: NDArray[np.floating], fps_in: float, fps_out: float
) -> pd.DataFrame:
    """The ``frames`` table of decoded frames with times ``stamps_ms`` at ``fps_out``.

    Raises:
        EngineError: if the times are not a constant ``fps_in`` or start below zero.
    """
    check_constant_rate(stamps_ms, fps_in)
    if stamps_ms[0] < 0:
        raise EngineError(f"the first frame is presented at {stamps_ms[0]:.3f} ms, before 0")
    picks = resample_indices(0, len(stamps_ms), fps_in, fps_out)
    return pd.DataFrame(
        {
            "run_id": run_id,
            "frame": np.arange(1, len(picks) + 1, dtype=np.int64),
            "source_frame": np.asarray(picks, dtype=np.int64),
            "t_s": stamps_ms[picks] / 1000.0,
        }
    )


def run(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
    stamps = decoded_timestamps_ms(ctx.video)
    return {
        "frames": frames_table(ctx.run_id, stamps, ctx.source.native_fps, ctx.source.processed_fps)
    }


INGEST = Stage(name="ingest", version="1", outputs=("frames",), run=run)
