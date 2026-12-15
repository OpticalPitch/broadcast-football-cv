"""TVCalib wrapper with cached homographies, behind `bfcv.interfaces.Calibrator`.

Ported in Step 0, cut point 1, from the thesis ``load_tvcalib_lookup``
(``scripts/_pipeline_core.py`` @ ``v1.0-thesis``). For the SoccerNet cohort TVCalib is
never rerun; homographies come from the cached ``homographies_tvcalib.parquet``.

A5 adds the live run for clips that have no cache (plain video files): ``calibrate``
calls an external TVCalib checkout as the thesis ``run_tvcalib_batch.py`` did and
returns rows in the cache's format, so ``TVCalibCache`` serves both.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from numpy.typing import NDArray

from bfcv.interfaces import Homographies
from bfcv.io import ClipInfo, frame_path
from bfcv.pitch import PITCH_LENGTH_M, PITCH_WIDTH_M  # re-exported for the research line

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
# Columns of a homography cache, the thesis ``homographies_tvcalib.parquet``.
CACHE_COLUMNS = ["split", "clip_id", "frame_idx", *_H_COLUMNS, "loss_ndc_total"]
TVCALIB_ENV = "TVCALIB_DIR"
_TVCALIB_PYTHON = Path(".venv/bin/python")
_TVCALIB_SCRIPT = "run_inference.py"
_TVCALIB_RESULTS = "calib.json"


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

    With ``max_loss_ndc`` (the loss guard, H1c) a frame whose ``loss_ndc_total`` is
    over it is kept the same way: TVCalib returns a finite matrix also for a fit that
    did not converge, and its loss is what shows it. A frame without a loss stays.
    """

    def __init__(self, cache_path: Path, max_loss_ndc: float | None = None) -> None:
        df = pd.read_parquet(cache_path)
        if max_loss_ndc is None:
            over = np.zeros(len(df), dtype=bool)
        elif "loss_ndc_total" not in df.columns:
            raise ValueError(f"max_loss_ndc is set but {cache_path} has no loss_ndc_total")
        else:
            over = df["loss_ndc_total"].to_numpy(dtype=np.float64) > max_loss_ndc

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
                H_pitch = None if over[row] else image_to_pitch(matrices[row])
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


@dataclass(frozen=True)
class TVCalibRunConfig:
    """Settings of a live TVCalib run; the values of the thesis batch run by default.

    Attributes:
        max_frame: frames ``1..max_frame`` of a clip are calibrated.
        optim_steps: optimiser steps per batch.
        batch_size_seg, batch_size_calib: batch sizes of the line segmentation and of
            the camera optimisation.
        device: ``cpu`` is the only bit-reproducible one (on one machine).
    """

    max_frame: int
    optim_steps: int
    batch_size_seg: int
    batch_size_calib: int
    device: str

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> TVCalibRunConfig:
        cfg = cls(
            max_frame=int(d["max_frame"]),
            optim_steps=int(d["optim_steps"]),
            batch_size_seg=int(d["batch_size_seg"]),
            batch_size_calib=int(d["batch_size_calib"]),
            device=str(d["device"]),
        )
        if min(cfg.max_frame, cfg.optim_steps, cfg.batch_size_seg, cfg.batch_size_calib) < 1:
            raise ValueError("calibration: max_frame, optim_steps and batch sizes must be >= 1")
        return cfg


def tvcalib_root(env_file: Path | None = None) -> Path:
    """Return the TVCalib checkout under ``TVCALIB_DIR``, with its own environment.

    Raises:
        RuntimeError: if the variable is unset or the checkout is not runnable.
    """
    load_dotenv(env_file)
    base = os.environ.get(TVCALIB_ENV)
    if not base:
        raise RuntimeError(f"{TVCALIB_ENV} is not set; add it to .env")
    root = Path(base)
    for needed in (_TVCALIB_PYTHON, Path(_TVCALIB_SCRIPT)):
        if not (root / needed).is_file():
            raise RuntimeError(f"TVCalib checkout at {root} has no {needed}")
    return root


def tvcalib_command(
    root: Path,
    images_dir: Path,
    out_dir: Path,
    size_px: tuple[int, int],
    cfg: TVCalibRunConfig,
    checkpoint: Path | None = None,
) -> list[str]:
    """The inference call of the thesis batch run, with the image size of the clip.

    Args:
        root: the TVCalib checkout.
        images_dir: directory of the staged frames.
        out_dir: where TVCalib writes ``calib.json``.
        size_px: (width, height) of the frames.
        cfg: run settings.
        checkpoint: the segmenter's weights, passed explicitly (engine step 1.7, after
            their hash was checked); None leaves TVCalib's default, as the thesis run.
    """
    command = [
        str(root / _TVCALIB_PYTHON),
        str(root / _TVCALIB_SCRIPT),
        "--images_path",
        str(images_dir),
        "--output_dir",
        str(out_dir),
        "--image_width",
        str(size_px[0]),
        "--image_height",
        str(size_px[1]),
        "--batch_size_seg",
        str(cfg.batch_size_seg),
        "--batch_size_calib",
        str(cfg.batch_size_calib),
        "--optim_steps",
        str(cfg.optim_steps),
        "--device",
        cfg.device,
    ]
    if checkpoint is not None:
        command += ["--checkpoint", str(checkpoint)]
    return command


def _staged_name(clip: ClipInfo, frame_idx: int) -> str:
    return f"{clip.split}__{clip.clip_id}__{frame_idx:06d}.jpg"


def parse_tvcalib(results: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    """Turn TVCalib's ``calib.json`` into cache rows (``CACHE_COLUMNS``).

    Keys are the staged file names, ``<split>__<clip_id>__<frame>.jpg``. Entries with
    another name or without a 3 by 3 matrix are left out, as in the thesis.
    """
    rows = []
    for image_id, payload in results.items():
        parts = image_id.removesuffix(".jpg").split("__")
        if len(parts) != 3 or not parts[2].isdigit():
            continue
        H = np.array(payload.get("H_world_to_image"), dtype=np.float64)
        if H.shape != (3, 3):
            continue
        rows.append(
            {
                "split": parts[0],
                "clip_id": parts[1],
                "frame_idx": int(parts[2]),
                **dict(zip(_H_COLUMNS, H.ravel().tolist(), strict=True)),
                "loss_ndc_total": float(payload.get("loss_ndc_total", float("nan"))),
            }
        )
    table = pd.DataFrame(rows, columns=CACHE_COLUMNS)
    return table.sort_values(["clip_id", "frame_idx"]).reset_index(drop=True)


def calibrate(
    clip: ClipInfo,
    size_px: tuple[int, int],
    root: Path,
    work_dir: Path,
    cfg: TVCalibRunConfig,
    run: Callable[..., Any] = subprocess.run,
    frames: Sequence[int] | None = None,
    checkpoint: Path | None = None,
) -> pd.DataFrame:
    """Run TVCalib on the first frames of one clip, or on the frames given.

    Args:
        clip: the clip; frames ``1..cfg.max_frame`` that exist on disk are calibrated.
        size_px: (width, height) of its frames.
        root: the TVCalib checkout (``tvcalib_root``).
        work_dir: scratch directory of this clip; emptied first.
        cfg: run settings.
        run: ``subprocess.run``; replaced in tests.
        frames: the frames to calibrate in place of ``1..cfg.max_frame`` (NC2, key
            frames of a window); those that exist on disk are staged.
        checkpoint: the segmenter's weights (``tvcalib_command``).

    Returns:
        Cache rows (``CACHE_COLUMNS``), one per frame TVCalib returned a matrix for.

    Raises:
        RuntimeError: if the clip has no frame or TVCalib wrote no result.
    """
    images_dir, out_dir = work_dir / "in", work_dir / "out"
    shutil.rmtree(work_dir, ignore_errors=True)
    images_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    n_staged = 0
    for frame_idx in range(1, cfg.max_frame + 1) if frames is None else frames:
        source = frame_path(clip.clip_path, frame_idx)
        if source.is_file():
            shutil.copy(source, images_dir / _staged_name(clip, frame_idx))
            n_staged += 1
    if n_staged == 0:
        raise RuntimeError(f"{clip.clip_id}: no frame to calibrate in {clip.clip_path}")
    run(tvcalib_command(root, images_dir, out_dir, size_px, cfg, checkpoint), cwd=root, check=True)
    results = out_dir / _TVCALIB_RESULTS
    if not results.is_file():
        raise RuntimeError(f"{clip.clip_id}: TVCalib wrote no {_TVCALIB_RESULTS}")
    return parse_tvcalib(json.loads(results.read_text()))


def calibrate_images(
    images: Iterable[tuple[str, int, NDArray[np.uint8]]],
    size_px: tuple[int, int],
    root: Path,
    work_dir: Path,
    cfg: TVCalibRunConfig,
    run: Callable[..., Any] = subprocess.run,
    checkpoint: Path | None = None,
    jpeg_quality: int = 95,
) -> pd.DataFrame:
    """Run TVCalib on decoded images (engine step 1.7: key frames of a video).

    TVCalib reads image files, so each image is staged as a JPEG in ``work_dir``, which is
    removed when the call returns, whatever happens.

    Args:
        images: ``(name, frame, image)``: a name without ``__`` (the split column of the
            rows), the frame number (the frame column) and the (H, W, 3) uint8 BGR image.
        size_px: (width, height) of the images.
        root: the TVCalib checkout (``tvcalib_root``).
        work_dir: scratch directory; emptied first, removed after.
        cfg: run settings (``max_frame`` is not read).
        run: ``subprocess.run``; replaced in tests.
        checkpoint: the segmenter's weights (``tvcalib_command``).
        jpeg_quality: quality of the staged JPEGs.

    Returns:
        Cache rows (``CACHE_COLUMNS``; ``split`` is the name, ``clip_id`` ``frames``), one
        per image TVCalib returned a matrix for.

    Raises:
        RuntimeError: if there is no image or TVCalib wrote no result.
        ValueError: if a name holds ``__``.
    """
    import cv2

    images_dir, out_dir = work_dir / "in", work_dir / "out"
    shutil.rmtree(work_dir, ignore_errors=True)
    try:
        images_dir.mkdir(parents=True)
        out_dir.mkdir(parents=True)
        n_staged = 0
        for name, frame, image in images:
            if "__" in name:
                raise ValueError(f"image name may not hold '__': {name!r}")
            path = images_dir / f"{name}__frames__{int(frame):06d}.jpg"
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]):
                raise RuntimeError(f"cannot write {path}")
            n_staged += 1
        if n_staged == 0:
            raise RuntimeError("no image to calibrate")
        command = tvcalib_command(root, images_dir, out_dir, size_px, cfg, checkpoint)
        run(command, cwd=root, check=True)
        results = out_dir / _TVCALIB_RESULTS
        if not results.is_file():
            raise RuntimeError(f"TVCalib wrote no {_TVCALIB_RESULTS}")
        return parse_tvcalib(json.loads(results.read_text()))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


OPTIM_SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "tvcalib_optim.py"


def optim_command(
    root: Path, keypoints: Path, out_dir: Path, size_px: tuple[int, int], cfg: TVCalibRunConfig
) -> list[str]:
    """The call of ``tools/tvcalib_optim.py`` in TVCalib's environment (L1 calibration
    round): the optimiser alone on line points from a file."""
    return [
        str(root / _TVCALIB_PYTHON),
        str(OPTIM_SCRIPT),
        "--keypoints",
        str(keypoints),
        "--output_dir",
        str(out_dir),
        "--image_width",
        str(size_px[0]),
        "--image_height",
        str(size_px[1]),
        "--batch_size_calib",
        str(cfg.batch_size_calib),
        "--optim_steps",
        str(cfg.optim_steps),
        "--device",
        cfg.device,
    ]


def calibrate_points(
    points: Mapping[str, Mapping[str, Any]],
    size_px: tuple[int, int],
    root: Path,
    work_dir: Path,
    cfg: TVCalibRunConfig,
    run: Callable[..., Any] = subprocess.run,
) -> pd.DataFrame:
    """TVCalib's optimiser on line points found by bfcv's own segmenter and extraction.

    Args:
        points: staged name (``<split>__<clip_id>__<frame>.jpg``) to the frame's line
            points, ``bfcv.lines.extract.extract_points``.
        size_px: (width, height) of the frames.
        root: the TVCalib checkout (``tvcalib_root``).
        work_dir: scratch directory; emptied first.
        cfg: run settings (``max_frame`` and ``batch_size_seg`` are not read).
        run: ``subprocess.run``; replaced in tests.

    Returns:
        Cache rows (``CACHE_COLUMNS``), one per frame the optimiser returned a matrix for.

    Raises:
        RuntimeError: if there are no points or the optimiser wrote no result.
    """
    if not points:
        raise RuntimeError("no frame to calibrate")
    out_dir = work_dir / "out"
    shutil.rmtree(work_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    keypoints = work_dir / "keypoints.json"
    keypoints.write_text(json.dumps(points))
    env = {**os.environ, "PYTHONPATH": str(root)}
    run(optim_command(root, keypoints, out_dir, size_px, cfg), cwd=root, check=True, env=env)
    results = out_dir / _TVCALIB_RESULTS
    if not results.is_file():
        raise RuntimeError(f"the optimiser wrote no {_TVCALIB_RESULTS} in {out_dir}")
    return parse_tvcalib(json.loads(results.read_text()))


def staged_name(clip: ClipInfo, frame_idx: int) -> str:
    """The frame's file name in a TVCalib run, ``<split>__<clip_id>__<frame>.jpg``."""
    return _staged_name(clip, frame_idx)


def cached_clip_ids(cache_path: Path) -> set[str]:
    """Clip ids a homography cache already holds; empty if the file does not exist."""
    if not cache_path.is_file():
        return set()
    return set(pd.read_parquet(cache_path, columns=["clip_id"])["clip_id"].astype(str))


def add_to_cache(cache_path: Path, rows: pd.DataFrame, clip_ids: Sequence[str]) -> None:
    """Write ``rows`` into a homography cache, replacing the rows of ``clip_ids``."""
    parts = [rows[CACHE_COLUMNS]]
    if cache_path.is_file():
        old = pd.read_parquet(cache_path)
        parts.insert(0, old[~old["clip_id"].astype(str).isin(set(clip_ids))])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    parts = [p for p in parts if not p.empty] or [rows[CACHE_COLUMNS]]
    pd.concat(parts, ignore_index=True).to_parquet(cache_path, index=False)
