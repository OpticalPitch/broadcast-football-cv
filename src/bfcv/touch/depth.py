"""B4: monocular depth of the ball and of the players nearest it.

Where players stand close in the image, the body point nearest the ball is often not the
toucher's: the two are at different distances from the camera. A depth model gives a
relative depth per pixel. Here it runs on a crop around the ball, and the depth of the
ball and of each candidate's torso is read from it. The values are relative inverse depth
(larger is nearer the camera) and comparable only inside one frame. Frame indices are
1-based.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.interfaces import DepthEstimator, Image
from bfcv.io import ClipInfo
from bfcv.touch.ball_series import BallSeries
from bfcv.touch.config import DepthConfig, DepthModelConfig
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.pose import nearest_players

# One row per candidate of a frame. box_rank is 1 for the box nearest the ball.
# player_depth, ball_depth and ring_depth are relative inverse depth of the frame's crop,
# NaN where the region lies outside the crop; ball_depth and ring_depth repeat over the
# candidates of a frame.
DEPTH_COLUMNS = [
    "split",
    "clip_id",
    "action_class",
    "frame_idx",
    "track_id",
    "box_rank",
    "player_depth",
    "ball_depth",
    "ring_depth",
    "ball_diameter_px",
    "crop_side_px",
]


@dataclass(frozen=True)
class ClipDepthRun:
    """Depth rows of one clip and what the run saw.

    Attributes:
        rows: ``DEPTH_COLUMNS``.
        n_frames: frames asked for.
        n_no_image, n_no_ball, n_no_player: of those, frames without an image, without a
            ball position, and without a player box.
        depth_s: seconds spent in the depth model.
    """

    rows: pd.DataFrame
    n_frames: int
    n_no_image: int
    n_no_ball: int
    n_no_player: int
    depth_s: float


class TransformersDepthEstimator:
    """``DepthEstimator`` running a depth model of the ``transformers`` library."""

    def __init__(self, processor: Any, model: Any, input_px: int, device: str) -> None:
        self._processor = processor
        self._model = model
        self._input_px = input_px
        self._device = device

    @classmethod
    def from_config(cls, cfg: DepthModelConfig) -> TransformersDepthEstimator:
        """Load the pinned revision, downloading it into the Hugging Face cache on first use."""
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        processor = AutoImageProcessor.from_pretrained(cfg.model_id, revision=cfg.revision)
        model = AutoModelForDepthEstimation.from_pretrained(cfg.model_id, revision=cfg.revision)
        return cls(processor, model.to(cfg.device).eval(), cfg.input_px, cfg.device)

    def estimate(self, image: Image) -> NDArray[np.float64]:
        import torch

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        size = {"height": self._input_px, "width": self._input_px}
        inputs = self._processor(images=rgb, size=size, return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = self._model(**inputs)
        depth = self._processor.post_process_depth_estimation(
            outputs, target_sizes=[image.shape[:2]]
        )[0]["predicted_depth"]
        return depth.cpu().numpy().astype(np.float64)


def ball_crop(
    ball_xy_px: tuple[float, float],
    boxes: Sequence[GtBox],
    image_wh: tuple[int, int],
    cfg: DepthConfig,
) -> tuple[int, int, int]:
    """The square crop of a frame that the depth model sees.

    It is centred on the ball and wide enough to hold the given boxes: its side is twice
    the largest distance, along x or y, from the ball to an edge of a box, kept within
    ``cfg.crop_min_px`` and ``cfg.crop_max_px`` and within the image. A crop that would
    leave the image is shifted inside, so the ball is off its centre near the border.

    Returns:
        ``(x0, y0, side)`` in image pixels, the top-left corner and the side.
    """
    x, y = ball_xy_px
    reach = max(
        (
            max(abs(b.x1_px - x), abs(b.x2_px - x), abs(b.y1_px - y), abs(b.y2_px - y))
            for b in boxes
        ),
        default=0.0,
    )
    width, height = image_wh
    side = int(np.ceil(min(max(2 * reach, cfg.crop_min_px), cfg.crop_max_px, width, height)))
    x0 = int(np.clip(round(x - side / 2), 0, width - side))
    y0 = int(np.clip(round(y - side / 2), 0, height - side))
    return x0, y0, side


def torso_region(box: GtBox, cfg: DepthConfig) -> tuple[float, float, float, float]:
    """The part of a player box read as the player's depth, ``(x1, y1, x2, y2)`` in image
    pixels: the middle of the box, where the body is and the background is not."""
    w, h = box.x2_px - box.x1_px, box.y2_px - box.y1_px
    return (
        box.x1_px + cfg.torso_x[0] * w,
        box.y1_px + cfg.torso_y[0] * h,
        box.x1_px + cfg.torso_x[1] * w,
        box.y1_px + cfg.torso_y[1] * h,
    )


def _pixels(
    rect: tuple[float, float, float, float], shape: tuple[int, int]
) -> tuple[slice, slice] | None:
    """Row and column slices of the pixels a rectangle covers, None if it is outside."""
    x1, y1, x2, y2 = rect
    c0, c1 = max(int(np.floor(x1)), 0), min(int(np.ceil(x2)), shape[1])
    r0, r1 = max(int(np.floor(y1)), 0), min(int(np.ceil(y2)), shape[0])
    return (slice(r0, r1), slice(c0, c1)) if r1 > r0 and c1 > c0 else None


def region_depth(
    depth: NDArray[np.float64],
    rect: tuple[float, float, float, float],
    hole: tuple[float, float, float, float] | None = None,
) -> float:
    """Median depth over the pixels a rectangle covers, NaN if none is inside the map.

    Args:
        depth: (H, W) depth map.
        rect: ``(x1, y1, x2, y2)`` in the map's pixels.
        hole: a rectangle inside ``rect`` whose pixels are left out, for a ring.
    """
    found = _pixels(rect, depth.shape)
    if found is None:
        return float("nan")
    keep = np.zeros(depth.shape, dtype=bool)
    keep[found] = True
    inner = None if hole is None else _pixels(hole, depth.shape)
    if inner is not None:
        keep[inner] = False
    return float(np.median(depth[keep])) if keep.any() else float("nan")


def frame_depths(
    image: Image,
    ball_xy_px: tuple[float, float],
    diameter_px: float,
    candidates: Sequence[GtBox],
    estimator: DepthEstimator,
    cfg: DepthConfig,
) -> tuple[list[float], float, float, int]:
    """Depth of the candidates, the ball and the ring around the ball on one frame.

    The ball is read over a square of its diameter, the ring over the square
    ``1 + 2 * cfg.ring_diam`` diameters wide without the ball's square.

    Returns:
        ``(player depths in candidate order, ball depth, ring depth, crop side)``.
    """
    x0, y0, side = ball_crop(ball_xy_px, candidates, (image.shape[1], image.shape[0]), cfg)
    depth = estimator.estimate(image[y0 : y0 + side, x0 : x0 + side])

    def local(rect: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        return rect[0] - x0, rect[1] - y0, rect[2] - x0, rect[3] - y0

    def square(half: float) -> tuple[float, float, float, float]:
        x, y = ball_xy_px
        return local((x - half, y - half, x + half, y + half))

    ball = square(diameter_px / 2)
    players = [region_depth(depth, local(torso_region(b, cfg))) for b in candidates]
    ring = region_depth(depth, square(diameter_px * (0.5 + cfg.ring_diam)), hole=ball)
    return players, region_depth(depth, ball), ring, side


def depth_clip(
    clip: ClipInfo,
    frames: Iterable[int],
    series: BallSeries,
    boxes: Mapping[int, Sequence[GtBox]],
    load: Callable[[int], Image | None],
    estimator: DepthEstimator,
    cfg: DepthConfig,
) -> ClipDepthRun:
    """Depth of the ball and of the ``cfg.n_candidates`` boxes nearest it on the frames.

    Args:
        clip: the clip.
        frames: the frames to run on.
        series: ball positions of the clip. A frame without an observed diameter takes
            the median observed diameter of the series.
        boxes: player boxes per frame.
        load: frame_idx -> (H, W, 3) BGR image, None if the frame is missing.
        estimator: the depth stage.
        cfg: settings.
    """
    row_of = {int(f): i for i, f in enumerate(series.frame_idx)}
    typical = float(np.nanmedian(series.diameter_px)) if series.observed.any() else float("nan")
    parts: list[dict[str, object]] = []
    n_frames = n_no_image = n_no_ball = n_no_player = 0
    depth_s = 0.0
    for frame in sorted(set(frames)):
        n_frames += 1
        i = row_of.get(frame)
        if i is None or np.isnan(series.xy_px[i]).any() or np.isnan(typical):
            n_no_ball += 1
            continue
        ball = (float(series.xy_px[i][0]), float(series.xy_px[i][1]))
        picked = nearest_players(ball, boxes.get(frame, ()), cfg.n_candidates)
        if not picked:
            n_no_player += 1
            continue
        image = load(frame)
        if image is None:
            n_no_image += 1
            continue
        diameter = float(series.diameter_px[i])
        diameter = typical if np.isnan(diameter) else diameter
        t0 = time.perf_counter()
        players, ball_depth, ring_depth, side = frame_depths(
            image, ball, diameter, [b for b, _ in picked], estimator, cfg
        )
        depth_s += time.perf_counter() - t0
        for rank, ((box, _), player_depth) in enumerate(zip(picked, players, strict=True), 1):
            parts.append(
                {
                    "split": clip.split,
                    "clip_id": clip.clip_id,
                    "action_class": clip.action_class,
                    "frame_idx": frame,
                    "track_id": box.track_id,
                    "box_rank": rank,
                    "player_depth": player_depth,
                    "ball_depth": ball_depth,
                    "ring_depth": ring_depth,
                    "ball_diameter_px": diameter,
                    "crop_side_px": side,
                }
            )
    return ClipDepthRun(depth_table(parts), n_frames, n_no_image, n_no_ball, n_no_player, depth_s)


def depth_table(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """``DEPTH_COLUMNS`` with fixed dtypes, also for no row."""
    df = pd.DataFrame(list(rows), columns=DEPTH_COLUMNS)
    return df.astype(
        {
            "split": "string",
            "clip_id": "string",
            "action_class": "string",
            "frame_idx": "int64",
            "track_id": "int64",
            "box_rank": "int64",
            "player_depth": "float64",
            "ball_depth": "float64",
            "ring_depth": "float64",
            "ball_diameter_px": "float64",
            "crop_side_px": "int64",
        }
    )


def summary_lines(runs: Sequence[tuple[ClipInfo, ClipDepthRun]]) -> list[str]:
    """Aggregates per action class and over all clips, one line each."""
    lines = []
    actions = sorted({clip.action_class for clip, _ in runs})
    for name, part in [(a, [r for c, r in runs if c.action_class == a]) for a in actions] + [
        ("All", [r for _, r in runs])
    ]:
        rows = pd.concat([r.rows for r in part], ignore_index=True)
        per_frame = rows.drop_duplicates(["clip_id", "frame_idx"])
        n_run = len(per_frame)
        seconds = sum(r.depth_s for r in part)

        def share(mask: pd.Series) -> str:
            return f"{100 * mask.mean():.1f}%" if len(mask) else "n/a"

        lines.append(
            f"{name}: {len(part)} clips, {sum(r.n_frames for r in part)} frames, "
            f"{sum(r.n_no_ball for r in part)} without a ball position, "
            f"{sum(r.n_no_player for r in part)} without a player box, "
            f"{sum(r.n_no_image for r in part)} without an image, {n_run} run, "
            f"{len(rows)} candidates, with a player depth {share(rows['player_depth'].notna())}, "
            f"frames with a ball depth {share(per_frame['ball_depth'].notna())}, "
            f"median crop side {per_frame['crop_side_px'].median():.0f} px, "
            f"median ball diameter {per_frame['ball_diameter_px'].median():.1f} px, "
            + (f"{1000 * seconds / n_run:.0f} ms per frame" if n_run else "no frame run")
        )
    return lines
