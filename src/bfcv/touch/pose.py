"""B2: which players get a pose, the ones nearest the ball in the image."""

from __future__ import annotations

from collections.abc import Sequence

from bfcv.touch.gt_boxes import GtBox


def box_distance_px(box: GtBox, x_px: float, y_px: float) -> float:
    """Distance from an image point to a box in pixels, 0 inside the box or on its edge."""
    dx = max(box.x1_px - x_px, 0.0, x_px - box.x2_px)
    dy = max(box.y1_px - y_px, 0.0, y_px - box.y2_px)
    return (dx * dx + dy * dy) ** 0.5


def nearest_players(
    ball_xy_px: tuple[float, float], boxes: Sequence[GtBox], k: int
) -> list[tuple[GtBox, float]]:
    """The ``k`` player boxes nearest the ball, nearest first, with their distance.

    Args:
        ball_xy_px: ball centre, image pixels.
        boxes: player boxes of the frame.
        k: number of players to keep; fewer are returned if the frame has fewer boxes.

    Returns:
        ``(box, distance in pixels)`` by ascending ``box_distance_px``; equal distances
        (e.g. the ball inside several boxes) are ordered by ``track_id``.
    """
    ranked = sorted(
        ((b, box_distance_px(b, *ball_xy_px)) for b in boxes),
        key=lambda bd: (bd[1], bd[0].track_id),
    )
    return ranked[:k]
