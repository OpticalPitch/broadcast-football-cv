"""B5: which player touched the ball, learned over the boxes nearest the ball.

The B3 rule gives a touch to the player whose box is nearest the ball. It is wrong where
players stand close: mostly the right player is the second nearest box, and at the first
contact after a set piece, in a crowd and at head height, often further. Here the boxes
nearest the ball are candidates, each gets features of its box, its size against the
ball, the ball's motion and its pose, and a model scores them; the touch goes to the
candidate with the highest score. Whole clips or matches are held out as for the touch
classifier. Features are relative: no frame index, clip, player id or team. Frame
indices are 1-based.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.interfaces import FrameClassifier, FrameMotion
from bfcv.touch.ball_series import BallSeries
from bfcv.touch.config import AttributionConfig, ContactConfig, ProximityConfig
from bfcv.touch.contact import body_distances, velocity_pair
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.labels import TouchLabel
from bfcv.touch.pose import nearest_players

# Feature columns of a candidate per group, in table order. ``pose`` needs a pose of the
# candidate, the other groups only its box and the ball.
ATTRIBUTION_FEATURE_GROUPS = {
    "box": [
        "box_dist",
        "box_rank",
        "box_dist_min",
        "box_dist_mean",
        "nearest_share",
        "box_dist_gap",
        "ball_inside",
        "ball_height_in_box",
        "box_dist_before",
        "box_dist_after",
        "n_near",
    ],
    "size": ["size_ratio"],
    "motion": ["away_cos"],
    "pose": ["foot_dist", "head_dist", "foot_dist_min", "head_dist_min", "has_pose"],
}
ATTRIBUTION_FEATURES = [name for names in ATTRIBUTION_FEATURE_GROUPS.values() for name in names]

# One row per candidate of a touch. picked is True for the candidate the touch goes to.
CANDIDATE_COLUMNS = [
    "split",
    "clip_id",
    "action_class",
    "frame_idx",
    "track_id",
    "box_rank",
    "score",
    "picked",
]

_FEET = ("left_foot", "right_foot")


@dataclass(frozen=True)
class Scene:
    """What the features of a clip are read from.

    Attributes:
        series: ball positions of the clip over consecutive frames.
        boxes: player boxes per frame.
        v_after_px: (T, 2) ball velocity after each frame of the series, pixels per
            frame with the camera motion taken out, NaN where not measurable.
        diameter_px: (T,) median observed ball diameter around each frame.
        body: (frame, track_id) -> (smallest foot distance, head distance) in keypoint
            heights, NaN for a body point without a score; only posed players.
    """

    series: BallSeries
    boxes: Mapping[int, Sequence[GtBox]]
    v_after_px: NDArray[np.float64]
    diameter_px: NDArray[np.float64]
    body: Mapping[tuple[int, int], tuple[float, float]]


def build_scene(
    series: BallSeries,
    motion: FrameMotion | None,
    pose: pd.DataFrame,
    boxes: Mapping[int, Sequence[GtBox]],
    contact: ContactConfig,
    proximity: ProximityConfig,
) -> Scene:
    """The ball's velocity and every posed player's body distances, once per clip.

    Args:
        series: ball positions of the clip.
        motion: camera motion of the clip, None for image pixels.
        pose: the clip's rows of a pose table (``bfcv.touch.run.POSE_COLUMNS``).
        boxes: player boxes per frame.
        contact: trajectory settings (``velocity_pair``).
        proximity: body distance settings (``body_distances``).
    """
    _, after, diameter = velocity_pair(series, motion, contact)
    body: dict[tuple[int, int], tuple[float, float]] = {}
    table = body_distances(series, pose, boxes, proximity)
    for (frame, track_id), rows in table.groupby(["frame_idx", "track_id"]):
        dist = dict(zip(rows["body_point"], rows["dist_norm"], strict=True))
        foot = min((dist[p] for p in _FEET if p in dist), default=float("nan"))
        body[(int(frame), int(track_id))] = (foot, float(dist.get("head", float("nan"))))
    return Scene(series, boxes, after, diameter, body)


def _nan_min(values: Sequence[float]) -> float:
    kept = [v for v in values if not np.isnan(v)]
    return min(kept) if kept else float("nan")


def candidate_features(
    scene: Scene, frame: int, cfg: AttributionConfig
) -> tuple[list[int], NDArray[np.float64]] | None:
    """The candidates of a touch on ``frame`` and their features.

    Candidates are the ``cfg.n_candidates`` boxes nearest the ball on the frame, nearest
    first. Per candidate (``ATTRIBUTION_FEATURES``):

    - ``box_dist``: distance from the ball centre to its box in heights of that box, 0
      inside; ``box_rank``: 1 for the nearest.
    - ``box_dist_min``, ``box_dist_mean``: the same distance over the frames within
      ``cfg.window_radius``; ``nearest_share``: share of those frames on which it is the
      nearest box of all.
    - ``box_dist_gap``: its distance minus the nearest candidate's.
    - ``ball_inside``: 1 if the ball centre is inside the box; ``ball_height_in_box``:
      the ball centre between the top (0) and the bottom (1) of the box.
    - ``box_dist_before``, ``box_dist_after``: the distance ``cfg.trend_offset`` frames
      before and after, minus the distance on the frame.
    - ``n_near``: candidates within ``cfg.near_height`` box heights of the ball.
    - ``size_ratio``: ball diameter over box height, over the same ratio of the real
      sizes; near 1 where ball and player are at the same depth.
    - ``away_cos``: cosine between the ball's velocity after the frame and the direction
      from the box centre to the ball; 1 if the ball leaves straight away from the player.
    - ``foot_dist``, ``head_dist``: body distances in keypoint heights on the frame;
      ``foot_dist_min``, ``head_dist_min``: the smallest within ``cfg.pose_radius``
      frames; ``has_pose``: 1 if the candidate has a usable pose on the frame.

    Args:
        scene: the clip.
        frame: the touch frame.
        cfg: settings.

    Returns:
        ``(track ids, (K, F) float64 features)`` in candidate order, or None if the
        frame has no ball position or no player box.
    """
    series = scene.series
    row_of = {int(f): i for i, f in enumerate(series.frame_idx)}
    i = row_of.get(frame)
    if i is None or np.isnan(series.xy_px[i]).any():
        return None
    ball = series.xy_px[i]
    picked = nearest_players(
        (float(ball[0]), float(ball[1])), scene.boxes.get(frame, ()), cfg.n_candidates
    )
    if not picked:
        return None

    def dist_on(f: int, track_id: int) -> tuple[float, bool]:
        """Distance of the player's box to the ball on a frame in box heights, and
        whether it is the nearest box of the frame; NaN without a box or a ball."""
        j = row_of.get(f)
        if j is None or np.isnan(series.xy_px[j]).any():
            return float("nan"), False
        x, y = (float(v) for v in series.xy_px[j])
        ranked = nearest_players((x, y), scene.boxes.get(f, ()), len(scene.boxes.get(f, ())))
        for box, d in ranked:
            if box.track_id == track_id:
                height = box.y2_px - box.y1_px
                return (d / height if height > 0 else float("nan")), d <= ranked[0][1]
        return float("nan"), False

    rows = []
    nearest = None
    for rank, (box, d_px) in enumerate(picked, start=1):
        height = box.y2_px - box.y1_px
        dist = d_px / height if height > 0 else float("nan")
        nearest = dist if nearest is None else nearest
        around = [
            dist_on(f, box.track_id)
            for f in range(frame - cfg.window_radius, frame + cfg.window_radius + 1)
        ]
        seen = [(d, first) for d, first in around if not np.isnan(d)]
        before, _ = dist_on(frame - cfg.trend_offset, box.track_id)
        after, _ = dist_on(frame + cfg.trend_offset, box.track_id)
        centre = np.array([(box.x1_px + box.x2_px) / 2, (box.y1_px + box.y2_px) / 2])
        away, v = ball - centre, scene.v_after_px[i]
        norm = float(np.hypot(*away) * np.hypot(*v))
        real = cfg.ball_diameter_m / cfg.player_height_m
        feet, heads = [], []
        for f in range(frame - cfg.pose_radius, frame + cfg.pose_radius + 1):
            foot, head = scene.body.get((f, box.track_id), (float("nan"), float("nan")))
            feet.append(foot)
            heads.append(head)
        foot_now, head_now = scene.body.get((frame, box.track_id), (float("nan"), float("nan")))
        rows.append(
            {
                "box_dist": dist,
                "box_rank": float(rank),
                "box_dist_min": _nan_min([d for d, _ in seen]),
                "box_dist_mean": float(np.mean([d for d, _ in seen])) if seen else float("nan"),
                "nearest_share": float(np.mean([first for _, first in seen]))
                if seen
                else float("nan"),
                "box_dist_gap": dist - nearest,
                "ball_inside": float(d_px == 0.0),
                "ball_height_in_box": (float(ball[1]) - box.y1_px) / height
                if height > 0
                else float("nan"),
                "box_dist_before": before - dist,
                "box_dist_after": after - dist,
                "n_near": float("nan"),
                "size_ratio": scene.diameter_px[i] / height / real if height > 0 else float("nan"),
                "away_cos": float(away @ v) / norm if norm > 0 else float("nan"),
                "foot_dist": foot_now,
                "head_dist": head_now,
                "foot_dist_min": _nan_min(feet),
                "head_dist_min": _nan_min(heads),
                "has_pose": float((frame, box.track_id) in scene.body),
            }
        )
    n_near = float(sum(r["box_dist"] <= cfg.near_height for r in rows))
    for r in rows:
        r["n_near"] = n_near
    x = np.array([[r[name] for name in ATTRIBUTION_FEATURES] for r in rows], dtype=np.float64)
    return [box.track_id for box, _ in picked], x


def training_rows(
    scene: Scene, labels: Sequence[TouchLabel], cfg: AttributionConfig
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Candidate rows of the labels of a clip, and which candidate is the labelled player.

    Each label with a player id gives its candidates on its own frame shifted by every
    offset of ``cfg.train_offsets``. A shifted frame whose candidates do not hold the
    labelled player gives no rows: there is nothing right to choose.

    Returns:
        ``((N, F) features, (N,) targets)``; N is 0 for a clip without usable labels.
    """
    xs: list[NDArray[np.float64]] = []
    ys: list[NDArray[np.bool_]] = []
    for label in labels:
        if label.track_id is None:
            continue
        for offset in cfg.train_offsets:
            found = candidate_features(scene, label.frame_idx + offset, cfg)
            if found is None or label.track_id not in found[0]:
                continue
            xs.append(found[1])
            ys.append(np.array([t == label.track_id for t in found[0]]))
    if not xs:
        return np.zeros((0, len(ATTRIBUTION_FEATURES))), np.zeros(0, dtype=bool)
    return np.concatenate(xs), np.concatenate(ys)


@dataclass(frozen=True)
class TouchCandidates:
    """The candidates of one detected touch.

    Attributes:
        index: row of the touch in its clip's touch table.
        frame_idx: the touch frame.
        track_ids: candidate players, nearest box first.
        x: (K, F) features, ``ATTRIBUTION_FEATURES``.
    """

    index: int
    frame_idx: int
    track_ids: Sequence[int]
    x: NDArray[np.float64]


@dataclass(frozen=True)
class ClipAttribution:
    """One clip for the held-out attribution.

    Attributes:
        clip_id: clip identifier.
        group: the unit the clip is held out with (the clip itself, or its match).
        train_x, train_y: ``training_rows`` of the clip's labels.
        touches: the detected touches that have candidates.
    """

    clip_id: str
    group: str
    train_x: NDArray[np.float64]
    train_y: NDArray[np.bool_]
    touches: Sequence[TouchCandidates]


@dataclass(frozen=True)
class Attribution:
    """The result for one detected touch.

    Attributes:
        index: row of the touch in its clip's touch table.
        track_id: the candidate with the highest score; of equal scores the nearer box.
        scores: (K,) score per candidate, in candidate order.
    """

    index: int
    track_id: int
    scores: NDArray[np.float64]


def held_out_attribution(
    clips: Sequence[ClipAttribution],
    make_model: Callable[[], FrameClassifier],
    columns: Sequence[int] | None = None,
) -> dict[str, list[Attribution]]:
    """Attribute the touches of every clip with a model that saw no label of its group.

    Args:
        clips: all clips, each with the group it is held out with.
        make_model: returns a new untrained model.
        columns: feature columns the model sees, all if None.

    Returns:
        clip_id -> one ``Attribution`` per touch with candidates, in their order.
    """
    cols = list(range(len(ATTRIBUTION_FEATURES))) if columns is None else list(columns)
    out: dict[str, list[Attribution]] = {c.clip_id: [] for c in clips}
    for group in sorted({c.group for c in clips}):
        train = [c for c in clips if c.group != group and len(c.train_y)]
        test = [c for c in clips if c.group == group]
        if not train:
            raise ValueError(f"no training rows outside the group {group!r}")
        model = make_model()
        model.fit(
            np.concatenate([c.train_x[:, cols] for c in train]),
            np.concatenate([c.train_y for c in train]),
        )
        for clip in test:
            out[clip.clip_id] = attribute(model, clip.touches, cols)
    return out


def attribute(
    model: FrameClassifier, touches: Sequence[TouchCandidates], columns: Sequence[int]
) -> list[Attribution]:
    """Give each touch to its candidate with the highest score of a fitted model."""
    out = []
    for touch in touches:
        scores = model.score(touch.x[:, list(columns)])
        best = int(np.argmax(scores))  # the first of equal scores: the nearer box
        out.append(Attribution(touch.index, touch.track_ids[best], scores))
    return out


def fit_ranker(
    clips: Sequence[ClipAttribution],
    make_model: Callable[[], FrameClassifier],
    columns: Sequence[int] | None = None,
) -> FrameClassifier:
    """The ranker for clips outside the labelled ones (E1): trained on the rows of all
    clips, as ``held_out_attribution`` trains on the clips outside a group."""
    cols = list(range(len(ATTRIBUTION_FEATURES))) if columns is None else list(columns)
    train = [c for c in clips if len(c.train_y)]
    if not train:
        raise ValueError("no training rows")
    model = make_model()
    model.fit(
        np.concatenate([c.train_x[:, cols] for c in train]),
        np.concatenate([c.train_y for c in train]),
    )
    return model


def pose_rule_pick(touch: TouchCandidates) -> int:
    """The plain pose rule, for comparison: the candidate with the nearest foot or head
    around the frame, or the nearest box if no candidate has a pose."""
    names = ATTRIBUTION_FEATURES
    body = np.fmin(
        touch.x[:, names.index("foot_dist_min")], touch.x[:, names.index("head_dist_min")]
    )
    if np.isnan(body).all():
        return touch.track_ids[0]
    return touch.track_ids[int(np.nanargmin(body))]


def candidate_rows(
    split: str,
    clip_id: str,
    action_class: str,
    touch: TouchCandidates,
    result: Attribution,
) -> pd.DataFrame:
    """The candidates of one touch as ``CANDIDATE_COLUMNS`` rows."""
    return pd.DataFrame(
        {
            "split": split,
            "clip_id": clip_id,
            "action_class": action_class,
            "frame_idx": touch.frame_idx,
            "track_id": list(touch.track_ids),
            "box_rank": np.arange(1, len(touch.track_ids) + 1),
            "score": result.scores,
            "picked": [t == result.track_id for t in touch.track_ids],
        }
    )[CANDIDATE_COLUMNS]
