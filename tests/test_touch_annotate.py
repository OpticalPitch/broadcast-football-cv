"""Touch annotation session, without a window."""

from pathlib import Path

import pytest

from bfcv.io import ClipInfo
from bfcv.touch.annotate import TouchSession
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.labels import TouchLabel, TouchWindow

CLIP = ClipInfo("valid", "SNGS-050", Path("/nowhere"), "Corner", 375)
BODY_PARTS = ("foot", "head", "other")
BOXES = {
    3: [GtBox(7, "player", 100.0, 100.0, 140.0, 200.0)],
    5: [GtBox(9, "goalkeeper", 100.0, 100.0, 140.0, 200.0)],
}


def _session(**kwargs: object) -> TouchSession:
    return TouchSession.start(CLIP, list(range(1, 11)), BOXES, **kwargs)


def _touch(frame: int, track_id: int | None = 7, part: str = "foot") -> TouchLabel:
    return TouchLabel("valid", "SNGS-050", frame, track_id, 120.0, 150.0, part)


def test_session_needs_frames() -> None:
    with pytest.raises(ValueError, match="no frames"):
        TouchSession.start(CLIP, [], {})


def test_step_and_seek_are_clamped_to_the_clip() -> None:
    session = _session()
    assert session.frame_idx == 1
    session.step(3)
    assert session.frame_idx == 4
    session.step(50)
    assert session.frame_idx == 10
    session.step(-99)
    assert session.frame_idx == 1
    session.seek(6)
    assert session.frame_idx == 6
    session.seek(99)
    assert session.frame_idx == 10


def test_start_frame_and_saved_labels_are_restored() -> None:
    window = TouchWindow("valid", "SNGS-050", 2, 8)
    session = _session(start_frame=4, window=window, touches=[_touch(3)])
    assert session.frame_idx == 4
    assert (session.start_frame, session.end_frame) == (2, 8)
    assert session.touches == [_touch(3)]
    assert not session.dirty


def test_click_on_a_box_selects_its_track_in_full_resolution() -> None:
    session = _session(start_frame=3)
    session.click(60.0, 75.0, scale=0.5)
    assert session.selection == (120.0, 150.0, 7)
    session.click(5.0, 5.0, scale=0.5)  # beside every box
    assert session.selection == (10.0, 10.0, None)


def test_selection_belongs_to_its_frame() -> None:
    session = _session(start_frame=3)
    session.click(120.0, 150.0, scale=1.0)
    session.step(1)
    assert session.selection is None


def test_commit_needs_a_selection_and_stores_the_touch() -> None:
    session = _session(start_frame=3)
    assert not session.commit("foot")
    session.click(120.0, 150.0, scale=1.0)
    assert session.commit("foot")
    assert session.touches == [_touch(3)]
    assert session.selection is None
    assert session.dirty


def test_commit_replaces_the_same_player_on_the_same_frame_and_keeps_order() -> None:
    session = _session(start_frame=5, touches=[_touch(3)])
    session.click(120.0, 150.0, scale=1.0)
    session.commit("other")
    session.seek(3)
    session.click(120.0, 150.0, scale=1.0)
    session.commit("head")
    assert session.touches == [_touch(3, 7, "head"), _touch(5, 9, "other")]


def test_delete_removes_the_touches_of_the_frame_on_screen() -> None:
    session = _session(start_frame=4, touches=[_touch(3), _touch(5, 9)])
    assert not session.delete()
    assert not session.dirty
    session.seek(5)
    assert session.delete()
    assert session.touches == [_touch(3)]
    assert session.dirty


def test_next_and_previous_touch() -> None:
    session = _session(start_frame=4, touches=[_touch(3), _touch(5, 9), _touch(8)])
    session.go_to_touch(1)
    assert session.frame_idx == 5
    session.go_to_touch(1)
    assert session.frame_idx == 8
    session.go_to_touch(1)
    assert session.frame_idx == 8  # no later touch
    session.go_to_touch(-1)
    assert session.frame_idx == 5
    session.go_to_touch(-1)
    session.go_to_touch(-1)
    assert session.frame_idx == 3


def test_window_bounds_come_from_the_frame_on_screen() -> None:
    session = _session(start_frame=2)
    assert session.window() is None
    session.set_start()
    assert session.window() is None  # no end yet
    session.seek(8)
    session.set_end()
    assert session.window() == TouchWindow("valid", "SNGS-050", 2, 8)
    assert session.dirty


def test_result_is_the_validated_window_and_touches() -> None:
    session = _session(window=TouchWindow("valid", "SNGS-050", 2, 8), touches=[_touch(3)])
    assert session.result(BODY_PARTS) == (TouchWindow("valid", "SNGS-050", 2, 8), [_touch(3)])


def test_result_without_a_window_or_with_a_touch_outside_it_is_an_error() -> None:
    with pytest.raises(ValueError, match="window"):
        _session(touches=[_touch(3)]).result(BODY_PARTS)
    session = _session(window=TouchWindow("valid", "SNGS-050", 4, 8), touches=[_touch(3)])
    with pytest.raises(ValueError, match="outside the window"):
        session.result(BODY_PARTS)


def test_quit_asks_once_more_only_with_unsaved_changes() -> None:
    session = _session(start_frame=3)
    assert session.request_quit()  # nothing changed
    session.set_start()
    assert not session.request_quit()
    assert session.request_quit()  # second time in a row
