"""B2: the players nearest the ball in the image."""

import pytest

from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.pose import box_distance_px, nearest_players

BOX = GtBox(1, "player", 100.0, 200.0, 140.0, 300.0)


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        ((120.0, 250.0), 0.0),  # inside
        ((140.0, 300.0), 0.0),  # corner
        ((150.0, 250.0), 10.0),  # right of the box
        ((120.0, 190.0), 10.0),  # above
        ((97.0, 304.0), 5.0),  # diagonal from the bottom-left corner
    ],
)
def test_box_distance(point: tuple[float, float], expected: float) -> None:
    assert box_distance_px(BOX, *point) == pytest.approx(expected)


def test_nearest_players_rank_by_distance_then_track_id() -> None:
    far = GtBox(3, "player", 500.0, 200.0, 540.0, 300.0)
    near = GtBox(7, "goalkeeper", 160.0, 200.0, 200.0, 300.0)
    over = GtBox(9, "player", 90.0, 180.0, 150.0, 320.0)  # also contains the ball
    ranked = nearest_players((120.0, 250.0), [far, over, near, BOX], k=3)
    assert [b.track_id for b, _ in ranked] == [1, 9, 7]
    assert [d for _, d in ranked] == pytest.approx([0.0, 0.0, 40.0])


def test_nearest_players_with_fewer_boxes_than_k() -> None:
    assert nearest_players((0.0, 0.0), [BOX], k=3) == [(BOX, pytest.approx(223.60679))]
    assert nearest_players((0.0, 0.0), [], k=3) == []
