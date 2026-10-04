"""GT player and ball boxes from the GSR labels."""

from bfcv.touch.gt_boxes import GtBall, GtBox, box_at, gt_ball_by_frame, gt_boxes_by_frame


def _ann(
    image_id: str,
    track_id: int | None,
    box: tuple[float, float, float, float] | None,
    cat: int = 1,
    role: str = "player",
) -> dict:
    ann: dict = {"image_id": image_id, "category_id": cat, "attributes": {"role": role}}
    if track_id is not None:
        ann["track_id"] = track_id
    if box is not None:
        x, y, w, h = box
        ann["bbox_image"] = {"x": x, "y": y, "w": w, "h": h}
    return ann


def _labels() -> dict:
    return {
        "images": [
            {"file_name": "000001.jpg", "image_id": "img1"},
            {"file_name": "000002.jpg", "image_id": "img2"},
            {"file_name": "000003.jpg", "image_id": "img3"},
        ],
        "annotations": [
            _ann("img1", 4, (100, 200, 30, 80)),
            _ann("img2", 4, (110, 200, 30, 80)),
            _ann("img2", 9, (500, 300, 40, 90), cat=2, role="goalkeeper"),
            _ann("img2", 11, (700, 300, 40, 90), cat=3, role="referee"),
            _ann("img2", 12, (800, 300, 10, 14), cat=4, role="ball"),
            _ann("img2", 15, (850, 300, 10, 10), cat=4, role="ball"),
            _ann("img3", None, (820, 310, 12, 8), cat=4, role="ball"),
            _ann("gone", 12, (800, 300, 10, 10), cat=4, role="ball"),
            _ann("img2", 13, None),
            _ann("img2", None, (900, 300, 40, 90)),
            _ann("gone", 14, (900, 300, 40, 90)),
        ],
    }


def test_boxes_per_frame_keep_players_and_goalkeepers_with_a_track() -> None:
    boxes = gt_boxes_by_frame(_labels())
    assert boxes == {
        1: [GtBox(4, "player", 100.0, 200.0, 130.0, 280.0)],
        2: [
            GtBox(4, "player", 110.0, 200.0, 140.0, 280.0),
            GtBox(9, "goalkeeper", 500.0, 300.0, 540.0, 390.0),
        ],
    }


def test_box_at_picks_the_smallest_box_under_the_click() -> None:
    big = GtBox(1, "player", 0.0, 0.0, 100.0, 200.0)
    small = GtBox(2, "player", 40.0, 50.0, 80.0, 150.0)
    assert box_at([big, small], 50.0, 100.0) == small
    assert box_at([small, big], 50.0, 100.0) == small
    assert box_at([big, small], 10.0, 10.0) == big
    assert box_at([big, small], 100.0, 200.0) == big  # the edge counts
    assert box_at([big, small], 101.0, 10.0) is None
    assert box_at([], 1.0, 1.0) is None


def test_ball_per_frame_is_the_first_ball_box() -> None:
    balls = gt_ball_by_frame(_labels())
    assert balls == {
        2: GtBall(800.0, 300.0, 810.0, 314.0),
        3: GtBall(820.0, 310.0, 832.0, 318.0),  # the ball needs no track id
    }
    assert balls[2].centre_px == (805.0, 307.0)
    assert balls[2].diameter_px == 14.0
    assert balls[3].diameter_px == 12.0
