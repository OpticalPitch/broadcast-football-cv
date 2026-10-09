"""Ground-truth player and ball boxes from the GSR labels, per frame.

The touch annotator draws the player boxes so a click on a player gives the GSR
``track_id``, which is the player id of a touch label. B2 poses the players nearest
the ground-truth ball.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from bfcv.io import frame_image_ids

# Players and goalkeepers; referees and the ball are not touch candidates.
PLAYER_CATEGORIES = (1, 2)
BALL_CATEGORY = 4


@dataclass(frozen=True)
class GtBox:
    """One labelled player box on one frame.

    Attributes:
        track_id: GSR track id, constant for a player over the clip.
        role: ``player`` or ``goalkeeper``.
        x1_px, y1_px, x2_px, y2_px: top-left and bottom-right corner, image pixels.
        team: ``left`` or ``right``, the side the label gives the player; None without one.
    """

    track_id: int
    role: str
    x1_px: float
    y1_px: float
    x2_px: float
    y2_px: float
    team: str | None = None

    @property
    def area_px2(self) -> float:
        return (self.x2_px - self.x1_px) * (self.y2_px - self.y1_px)

    def contains(self, x_px: float, y_px: float) -> bool:
        return self.x1_px <= x_px <= self.x2_px and self.y1_px <= y_px <= self.y2_px


def gt_boxes_by_frame(labels: Mapping[str, Any]) -> dict[int, list[GtBox]]:
    """Player and goalkeeper boxes of every labelled frame.

    Args:
        labels: a clip's ``Labels-GameState.json``.

    Returns:
        frame_idx -> boxes in label order; frames without a box are absent.
    """
    frame_of = {img: f for f, img in frame_image_ids(labels).items() if img is not None}
    boxes: dict[int, list[GtBox]] = {}
    for a in labels["annotations"]:
        box, track_id = a.get("bbox_image"), a.get("track_id")
        frame = frame_of.get(a.get("image_id"))
        if a.get("category_id") not in PLAYER_CATEGORIES or not box or track_id is None:
            continue
        if frame is None:
            continue
        x, y = float(box["x"]), float(box["y"])
        attributes = a.get("attributes") or {}
        team = attributes.get("team")
        boxes.setdefault(frame, []).append(
            GtBox(
                int(track_id),
                str(attributes.get("role")),
                x,
                y,
                x + float(box["w"]),
                y + float(box["h"]),
                None if team is None else str(team),
            )
        )
    return dict(sorted(boxes.items()))


@dataclass(frozen=True)
class GtBall:
    """The labelled ball box on one frame.

    Attributes:
        x1_px, y1_px, x2_px, y2_px: top-left and bottom-right corner, image pixels.
    """

    x1_px: float
    y1_px: float
    x2_px: float
    y2_px: float

    @property
    def centre_px(self) -> tuple[float, float]:
        return ((self.x1_px + self.x2_px) / 2, (self.y1_px + self.y2_px) / 2)

    @property
    def diameter_px(self) -> float:
        """The longer box side; motion blur stretches the box along one axis."""
        return max(self.x2_px - self.x1_px, self.y2_px - self.y1_px)


def gt_ball_by_frame(labels: Mapping[str, Any]) -> dict[int, GtBall]:
    """The ball box of every frame that has one.

    Args:
        labels: a clip's ``Labels-GameState.json``.

    Returns:
        frame_idx -> the first ball box in label order; frames without one are absent.
    """
    frame_of = {img: f for f, img in frame_image_ids(labels).items() if img is not None}
    balls: dict[int, GtBall] = {}
    for a in labels["annotations"]:
        box = a.get("bbox_image")
        frame = frame_of.get(a.get("image_id"))
        if a.get("category_id") != BALL_CATEGORY or not box or frame is None or frame in balls:
            continue
        x, y = float(box["x"]), float(box["y"])
        balls[frame] = GtBall(x, y, x + float(box["w"]), y + float(box["h"]))
    return dict(sorted(balls.items()))


def box_at(boxes: Sequence[GtBox], x_px: float, y_px: float) -> GtBox | None:
    """The smallest box containing the point, None if no box does.

    In a crowd the boxes overlap; the smallest one under a click on a player's body is
    the best guess, and the annotator shows it so a wrong pick is seen.
    """
    hit = [b for b in boxes if b.contains(x_px, y_px)]
    return min(hit, key=lambda b: b.area_px2) if hit else None
