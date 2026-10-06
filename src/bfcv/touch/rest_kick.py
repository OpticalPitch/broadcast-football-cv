"""B5: the set-piece kick as the end of the ball's rest.

After a corner kick the detector often has no box on the ball for many frames, so there
is no trajectory change to find. What the boxes do hold is the resting ball right up to
the kick. The ball locator of Project 1 gives the resting position on the first frames of
a clip; carried to the label window by the camera motion, it picks the resting ball among
the tracklets that rest, and the kick is the frame after that rest ends. Frame indices
are 1-based.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.interfaces import FrameMotion, Homographies
from bfcv.io import BallClick, ClipInfo
from bfcv.touch.ball_track import Tracklet
from bfcv.touch.camera_motion import carry, stabilise
from bfcv.touch.config import RestKickConfig
from bfcv.touch.contact import touch_table
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.pose import nearest_players

# One row per clip. status is "picked" or the reason there is no kick; the other columns
# are empty where they do not apply.
KICK_COLUMNS = [
    "split",
    "clip_id",
    "action_class",
    "status",
    "seed_source",
    "seed_frame",
    "n_candidates",
    "seed_dist_diam",
    "n_rest_boxes",
    "kick_frame",
    "track_id",
]


@dataclass(frozen=True)
class Seed:
    """Where the ball rests, from Project 1.

    Attributes:
        frame_idx: the frame the position is given on.
        xy_px: (2,) position in that frame's pixels.
        source: ``locator`` or ``click``.
    """

    frame_idx: int
    xy_px: NDArray[np.float64]
    source: str


@dataclass(frozen=True)
class Rest:
    """The rest of a tracklet: its boxes from the first one on that do not move.

    Attributes:
        start_frame, end_frame: frames of the first and the last box at rest.
        n_boxes: boxes at rest.
        xy_px: (2,) rest position in the pixels of ``start_frame``.
        end_xy_px: (2,) centre of the last box at rest, in the pixels of ``end_frame``.
        diameter_px: median ball diameter of the tracklet.
    """

    start_frame: int
    end_frame: int
    n_boxes: int
    xy_px: NDArray[np.float64]
    end_xy_px: NDArray[np.float64]
    diameter_px: float


@dataclass(frozen=True)
class RestKick:
    """The kick of one clip, or why there is none.

    Attributes:
        status: ``picked``, ``no seed``, ``no candidate`` (no tracklet rests long enough
            on a frame the seed was carried to) or ``beyond bound``.
        seed: the resting position used, None without one.
        n_candidates: tracklets that rest long enough.
        seed_dist_diam: distance from the carried seed to the nearest candidate, in ball
            diameters; NaN without a candidate.
        rest: the picked rest, None unless ``status`` is ``picked``.
    """

    status: str
    seed: Seed | None
    n_candidates: int
    seed_dist_diam: float
    rest: Rest | None

    @property
    def kick_frame(self) -> int | None:
        """The frame after the rest ends."""
        return None if self.rest is None else self.rest.end_frame + 1


def seed_from_pitch(
    xy_m: tuple[float, float], homographies: Homographies, frames: Sequence[int]
) -> Seed | None:
    """The resting position of the ball locator in the pixels of a calibrated frame.

    Args:
        xy_m: resting position in pitch metres.
        homographies: cached image-to-pitch homographies of the clip.
        frames: frames to try, in order; the first with a valid homography is used.

    Returns:
        The seed, or None if none of ``frames`` has a valid homography.
    """
    for frame in frames:
        rows = np.flatnonzero((homographies.frame_idx == frame) & homographies.valid)
        if len(rows) == 0:
            continue
        p = np.linalg.inv(homographies.H[rows[0]]) @ np.array([xy_m[0], xy_m[1], 1.0])
        if np.isfinite(p).all() and p[2] != 0:
            return Seed(int(frame), p[:2] / p[2], "locator")
    return None


def seed_from_click(click: BallClick) -> Seed:
    """The analyst's click on the resting ball as a seed."""
    return Seed(click.frame_idx, np.array([click.x_px, click.y_px]), "click")


def tracklet_rest(tracklet: Tracklet, motion: FrameMotion | None, cfg: RestKickConfig) -> Rest:
    """The rest of a tracklet from its first box.

    The rest position is the median of the first ``cfg.seed_boxes`` box centres. The
    rest lasts while every box stays within ``cfg.rest_diam`` median ball diameters of
    it, and always holds the first box. With camera motion over the tracklet's whole
    span the positions are taken in the pixels of its first frame, so a pan is no
    departure; otherwise in the image.
    """
    xy, frames = np.array(tracklet.xy_px), np.array(tracklet.frames)
    stable = stabilise(xy, frames, motion) if motion is not None else None
    pos = xy if stable is None else stable
    home = np.median(pos[: cfg.seed_boxes], axis=0)
    away = np.hypot(*(pos - home).T) > cfg.rest_diam * tracklet.median_diameter_px
    n = max(1, int(np.argmax(away))) if away.any() else len(tracklet)
    return Rest(
        start_frame=int(frames[0]),
        end_frame=int(frames[n - 1]),
        n_boxes=n,
        xy_px=home,
        end_xy_px=xy[n - 1],
        diameter_px=tracklet.median_diameter_px,
    )


def kick_from_rest(
    tracklets: Sequence[Tracklet], seed: Seed | None, motion: FrameMotion, cfg: RestKickConfig
) -> RestKick:
    """Pick the resting ball among the tracklets and take the kick from the end of its rest.

    Candidates are the tracklets that rest for ``cfg.min_rest_boxes`` boxes or more and
    start on a frame the seed can be carried to. The one whose rest position is nearest
    the carried seed is the ball if it lies within ``cfg.max_seed_dist_diam`` of its own
    ball diameters; of equal distances the earlier start.

    Args:
        tracklets: all tracklets of the clip (``ChainBallTracker.tracklets``).
        seed: where the ball rests, None if Project 1 has no position.
        motion: camera motion from the seed frame through the label window.
        cfg: settings.
    """
    rests = [tracklet_rest(t, motion, cfg) for t in tracklets]
    rests = [r for r in rests if r.n_boxes >= cfg.min_rest_boxes]
    if seed is None:
        return RestKick("no seed", None, len(rests), float("nan"), None)
    carried = carry(seed.xy_px, seed.frame_idx, motion)
    ranked = sorted(
        (float(np.hypot(*(r.xy_px - carried[r.start_frame])) / r.diameter_px), r.start_frame, i)
        for i, r in enumerate(rests)
        if r.start_frame in carried
    )
    if not ranked:
        return RestKick("no candidate", seed, len(rests), float("nan"), None)
    dist, _, i = ranked[0]
    if dist > cfg.max_seed_dist_diam:
        return RestKick("beyond bound", seed, len(rests), dist, None)
    return RestKick("picked", seed, len(rests), dist, rests[i])


def kick_touch(
    clip: ClipInfo, kick: RestKick, boxes: Mapping[int, Sequence[GtBox]]
) -> pd.DataFrame:
    """The kick as a touch row (``TOUCH_COLUMNS``), empty without a kick.

    It goes to the player whose box is nearest the resting ball on the last frame of
    the rest. There is no trajectory change and no body point.
    """
    if kick.rest is None:
        return touch_table([])
    x, y = kick.rest.end_xy_px
    picked = nearest_players((float(x), float(y)), boxes.get(kick.rest.end_frame, ()), 1)
    return touch_table(
        [
            {
                "split": clip.split,
                "clip_id": clip.clip_id,
                "action_class": clip.action_class,
                "frame_idx": kick.kick_frame,
                "track_id": picked[0][0].track_id if picked else pd.NA,
                "body_point": pd.NA,
                "dist_norm": np.nan,
                "change_diam_per_frame": np.nan,
            }
        ]
    )


def merge_kick(touches: pd.DataFrame, kick: pd.DataFrame, replace_radius: int) -> pd.DataFrame:
    """The touches of one clip with the kick put in.

    Touches within ``replace_radius`` frames of the kick are the same event and are
    replaced by it; without a kick the touches are returned as they are.
    """
    if len(kick) == 0:
        return touches.reset_index(drop=True)
    frame = int(kick["frame_idx"].iloc[0])
    keep = (touches["frame_idx"] - frame).abs() > replace_radius
    merged = pd.concat([touches[keep], kick], ignore_index=True)
    return merged.sort_values("frame_idx", kind="stable").reset_index(drop=True)


def kick_row(clip: ClipInfo, kick: RestKick, touch: pd.DataFrame) -> dict[str, object]:
    """The clip's row of the kick table (``KICK_COLUMNS``)."""
    return {
        "split": clip.split,
        "clip_id": clip.clip_id,
        "action_class": clip.action_class,
        "status": kick.status,
        "seed_source": pd.NA if kick.seed is None else kick.seed.source,
        "seed_frame": pd.NA if kick.seed is None else kick.seed.frame_idx,
        "n_candidates": kick.n_candidates,
        "seed_dist_diam": kick.seed_dist_diam,
        "n_rest_boxes": pd.NA if kick.rest is None else kick.rest.n_boxes,
        "kick_frame": pd.NA if kick.kick_frame is None else kick.kick_frame,
        "track_id": touch["track_id"].iloc[0] if len(touch) else pd.NA,
    }


def kick_table(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """``KICK_COLUMNS`` with fixed dtypes, also for no row."""
    df = pd.DataFrame(list(rows), columns=KICK_COLUMNS)
    return df.astype(
        {
            "split": "string",
            "clip_id": "string",
            "action_class": "string",
            "status": "string",
            "seed_source": "string",
            "seed_frame": "Int64",
            "n_candidates": "int64",
            "seed_dist_diam": "float64",
            "n_rest_boxes": "Int64",
            "kick_frame": "Int64",
            "track_id": "Int64",
        }
    )
