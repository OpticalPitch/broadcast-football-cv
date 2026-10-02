"""Analyst ball click session, without a window."""

from pathlib import Path

import numpy as np
import pytest

from bfcv.click import ClickSession, display_scale
from bfcv.interfaces import Homographies
from bfcv.io import BallClick, ClipInfo

CLIP = ClipInfo("train", "SNGS-067", Path("/nowhere"), "Corner", 375)


def _homographies(valid: list[bool]) -> Homographies:
    """Frame f (1-based) maps pixels to metres scaled by 1 / f."""
    frames = list(range(1, len(valid) + 1))
    H = [
        np.diag([1.0 / f, 1.0 / f, 1.0]) if ok else np.full((3, 3), np.nan)
        for f, ok in zip(frames, valid, strict=True)
    ]
    return Homographies("SNGS-067", np.array(frames, dtype=np.int64), np.stack(H), np.array(valid))


def test_session_steps_only_frames_with_a_homography() -> None:
    session = ClickSession.start(CLIP, _homographies([False, True, False, True, True]), 1)
    assert session.frames == [2, 4, 5] and session.frame_idx == 2
    session.step(1)
    assert session.frame_idx == 4
    session.step(5)
    assert session.frame_idx == 5  # clamped
    session.step(-9)
    assert session.frame_idx == 2


def test_session_starts_at_or_after_the_start_frame() -> None:
    H = _homographies([True, False, False, True])
    assert ClickSession.start(CLIP, H, 2).frame_idx == 4
    assert ClickSession.start(CLIP, H, 9).frame_idx == 4  # past the end: last valid


def test_click_maps_display_pixels_back_and_projects_with_the_frame() -> None:
    session = ClickSession.start(CLIP, _homographies([True, True]), 2)
    assert session.result() is None and session.pitch_xy() is None
    session.click(400.0, 300.0, scale=0.5)
    assert session.click_px == (800.0, 600.0)
    assert session.pitch_xy() == (400.0, 300.0)
    assert session.result() == BallClick("train", "SNGS-067", 2, 800.0, 600.0)


def test_changing_frame_drops_the_click() -> None:
    session = ClickSession.start(CLIP, _homographies([True, True]), 1)
    session.click(10.0, 10.0, scale=1.0)
    session.step(1)
    assert session.click_px is None
    session.step(1)  # already on the last frame: nothing changes
    assert session.frame_idx == 2


def test_previous_click_is_shown_again() -> None:
    previous = BallClick("train", "SNGS-067", 3, 5.0, 6.0)
    session = ClickSession.start(CLIP, _homographies([True, True, True]), 1, previous)
    assert session.frame_idx == 3 and session.click_px == (5.0, 6.0)


def test_clip_without_homography_raises() -> None:
    with pytest.raises(ValueError, match="no frame with a valid homography"):
        ClickSession.start(CLIP, _homographies([False, False]), 1)


def test_display_scale_fits_wide_frames_only() -> None:
    assert display_scale(1920) == pytest.approx(1600 / 1920)
    assert display_scale(1280) == 1.0
