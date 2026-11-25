"""E1 task 2: set pieces of a match, their clips and their windows."""

from pathlib import Path

import pytest

from bfcv.match import (
    SetPiece,
    anchor_frame,
    load_setpieces,
    setpiece_clips,
    setpiece_window,
    write_windows,
)
from bfcv.shots import Shot
from bfcv.touch.labels import TouchWindow, load_windows
from bfcv.video import VIDEO_SPLIT, plan_clips


def _shot(first: int, last: int, main: bool) -> Shot:
    return Shot(first, last, 0.5, float("nan"), float("nan"), main)


def _csv(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "setpieces.csv"
    path.write_text(text)
    return path


def test_set_pieces_are_numbered_by_time(tmp_path: Path) -> None:
    path = _csv(tmp_path, "time_s,action_class\n812.4,Corner\n95.0,Direct free-kick\n")
    assert load_setpieces(path, "m1") == [
        SetPiece("m1-sp01", 95.0, "Direct free-kick"),
        SetPiece("m1-sp02", 812.4, "Corner"),
    ]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("time_s\n1.0\n", "missing columns"),
        ("time_s,action_class\n", "no set piece"),
        ("time_s,action_class\n-1,Corner\n", "finite number"),
        ("time_s,action_class\nabc,Corner\n", "finite number"),
        ("time_s,action_class\n3,Corner\n3,Direct free-kick\n", "given twice"),
        ("time_s,action_class\n3,Throw-in\n", "action_class"),
    ],
)
def test_a_bad_set_piece_file_is_refused(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_setpieces(_csv(tmp_path, text), "m1")


def test_a_bad_match_name_is_refused(tmp_path: Path) -> None:
    path = _csv(tmp_path, "time_s,action_class\n1,Corner\n")
    for name in ("", "a__b", "a/b"):
        with pytest.raises(ValueError, match="match name"):
            load_setpieces(path, name)


def test_the_anchor_is_the_file_frame_at_the_dead_ball() -> None:
    assert anchor_frame(0.0, 25.0) == 1
    assert anchor_frame(10.0, 25.0) == 251
    assert anchor_frame(10.0, 29.97) == 301  # 299.7 rounds to 300, 0-based
    with pytest.raises(ValueError, match="positive"):
        anchor_frame(1.0, 0.0)


def test_each_set_piece_is_a_clip_cut_from_its_anchor_to_the_end_of_its_shot() -> None:
    pieces = [SetPiece("m1-sp01", 4.0, "Corner"), SetPiece("m1-sp02", 20.0, "Direct free-kick")]
    clips = setpiece_clips(pieces, Path("matches/m1/match.mp4"), 50.0)
    assert [(c.clip_id, c.anchor_frame, c.action_class, c.split) for c in clips] == [
        ("m1-sp01", 201, "Corner", VIDEO_SPLIT),
        ("m1-sp02", 1001, "Direct free-kick", VIDEO_SPLIT),
    ]
    shots = [_shot(1, 150, True), _shot(151, 600, True), _shot(601, 1200, False)]
    cuts, skipped = plan_clips(clips[0], shots)
    assert [(c.first_frame, c.last_frame) for c in cuts] == [(201, 600)] and not skipped
    cuts, skipped = plan_clips(clips[1], shots)
    assert not cuts and "not main camera" in skipped[0]


def test_the_window_runs_from_the_dead_ball_for_its_length_within_the_clip() -> None:
    assert setpiece_window("m1-sp01", 900, 520) == TouchWindow(VIDEO_SPLIT, "m1-sp01", 1, 520)
    assert setpiece_window("m1-sp02", 300, 520) == TouchWindow(VIDEO_SPLIT, "m1-sp02", 1, 300)
    with pytest.raises(ValueError, match="at least 1"):
        setpiece_window("m1-sp03", 0, 520)


def test_windows_are_written_as_a_window_file(tmp_path: Path) -> None:
    windows = [setpiece_window("m1-sp02", 300, 520), setpiece_window("m1-sp01", 900, 520)]
    path = tmp_path / "out" / "touch_windows.csv"
    write_windows(path, windows)
    assert load_windows(path) == {w.clip_id: w for w in windows}
    assert path.read_text().splitlines()[1].startswith("video,m1-sp01,1,520")
    with pytest.raises(ValueError, match="two windows"):
        write_windows(path, [windows[0], windows[0]])
