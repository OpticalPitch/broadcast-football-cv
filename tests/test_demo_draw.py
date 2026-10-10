"""Demo drawing: the three images come out with the right size and marks."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
from test_demo_scene import GRID, PC, H, _boxes, _story

from bfcv.demo.draw import BALL_RGB, FOUND_RGB, TEAM_RGB, draw_frame, draw_pitch, draw_timeline
from bfcv.demo.scene import frame_scene
from bfcv.touch.gt_boxes import GtBall


def _scene(homography=H):
    return frame_scene(10, _boxes(), lambda f: homography, "left", GRID, PC)


def test_draw_frame_marks_players_ball_and_toucher() -> None:
    image = np.zeros((400, 1000, 3), dtype=np.uint8)
    out = draw_frame(image, _scene(), GtBall(196, 296, 204, 304), toucher=1, labelled=None)
    assert out.shape == image.shape and out.dtype == np.uint8
    assert not image.any()
    colours = {tuple(c) for c in out.reshape(-1, 3)}
    assert {TEAM_RGB["left"], TEAM_RGB["right"], FOUND_RGB, BALL_RGB} <= colours


def test_draw_frame_takes_a_tracked_ball_or_none() -> None:
    image = np.zeros((400, 1000, 3), dtype=np.uint8)
    tracked = draw_frame(image, _scene(), (200.0, 300.0), None, None)
    assert BALL_RGB in {tuple(c) for c in tracked.reshape(-1, 3)}
    bare = draw_frame(image, _scene(), None, None, None)
    assert BALL_RGB not in {tuple(c) for c in bare.reshape(-1, 3)}


def test_draw_pitch_and_timeline_render() -> None:
    story = _story()
    for scene in (_scene(), _scene(None)):
        fig = draw_pitch(scene, story, show_control=True, toucher=1, labelled=1)
        fig.canvas.draw()
        assert fig.canvas.get_width_height()[0] > 0
    fig = draw_timeline(story, 10, show_labels=True)
    fig.canvas.draw()
    assert len(fig.axes[0].lines) >= 3
