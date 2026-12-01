"""B8: the attacked box as SVG (bfcv.render.topview)."""

from __future__ import annotations

import pandas as pd

from bfcv.pilot_report import ATTACK, DEFENCE, analyse_kick
from bfcv.pitch_control import PitchControlConfig
from bfcv.render.theme import DARK, LIGHT
from bfcv.render.topview import BoxScene, Marker, box_view_svg, scene_from_analysis

PC = PitchControlConfig("gsr", 60, 40, 5.0, 0.7, 0.45)


def _view_box(svg: str) -> tuple[float, float, float, float]:
    x0, y0, w, h = (float(v) for v in svg.split('viewBox="')[1].split('"')[0].split())
    return x0, y0, w, h


def test_a_marker_lands_where_its_pitch_position_says() -> None:
    scene = BoxScene((Marker(34.0, 11.0, "A", True, False),), (), (), None)
    svg = box_view_svg(scene, DARK)
    assert 'cx="34' in svg and 'cy="11' in svg and DARK.team["A"] in svg


def test_shapes_follow_role_and_side() -> None:
    scene = BoxScene(
        (
            Marker(30, 8, "A", True, False),
            Marker(32, 8, "B", False, False),
            Marker(34, 1, "B", False, True),
        ),
        (),
        ((0, 1),),
        None,
    )
    svg = box_view_svg(scene, LIGHT)
    markers = svg.split('class="markers"')[1]
    assert markers.count("<circle") == 2 and markers.count("<rect") == 1
    assert 'fill="none"' in markers  # the defender's ring
    assert "stroke-dasharray" in svg  # the mark
    assert LIGHT.team["B"] in markers


def test_the_taker_at_either_flag_is_inside_the_view() -> None:
    scene = BoxScene(
        (Marker(0.3, 0.2, "A", True, False), Marker(67.8, 0.4, "A", True, False)), (), (), None
    )
    x0, y0, w, _ = _view_box(box_view_svg(scene, DARK))
    assert x0 < 0.3 - 0.9 and x0 + w > 67.8 + 0.9 and y0 < 0.2 - 0.9


def test_scene_from_analysis_colours_the_taking_team_and_keeps_empty_boxes() -> None:
    objects = pd.DataFrame(
        {
            "role": ["player", "player", "goalkeeper", "player"],
            "side": [ATTACK, DEFENCE, DEFENCE, ATTACK],
            "x_m": [60.0, 70.0, 104.0, 50.0],  # nobody attacking inside the right box
            "y_m": [30.0, 40.0, 34.0, 20.0],
        }
    )
    a = analyse_kick(objects, "right", PC, 0.5, (0.5, 0.8), 2.0)
    scene = scene_from_analysis(a, "B")
    attackers = [m for m in scene.markers if m.attacking]
    assert len(attackers) == 2 and {m.team for m in attackers} == {"B"}
    assert {m.team for m in scene.markers if not m.attacking} == {"A"}
    assert [m.keeper for m in scene.markers].count(True) == 1
    svg = box_view_svg(scene, DARK)
    assert 'd=""' not in svg and "http" not in svg


def test_band_strength_becomes_the_themes_green_opacity() -> None:
    scene = BoxScene((), ((0.0, "M0 0H5V5Z"), (1.0, "M5 5H9V9Z")), (), None)
    dark, light = box_view_svg(scene, DARK), box_view_svg(scene, LIGHT)
    assert 'fill-opacity="0.55"' in dark and 'fill-opacity="0.95"' in dark
    assert 'fill-opacity="0.38"' in light and 'fill-opacity="0.80"' in light


def test_the_view_reaches_the_deepest_player_within_bounds() -> None:
    from bfcv.render.topview import view_depth

    near = BoxScene((Marker(30, 10, "A", True, False),), (), (), None)
    far = BoxScene((Marker(30, 36, "A", True, False),), (), (), None)
    very_far = BoxScene((Marker(30, 70, "A", True, False),), (), (), None)
    assert view_depth(near) == 32.0 and view_depth(far) == 38.5 and view_depth(very_far) == 40.0


def test_players_beyond_the_view_are_counted_at_its_edge() -> None:
    from bfcv.render.topview import view_depth

    scene = BoxScene(
        (Marker(30, 10, "A", True, False), Marker(20, 46, "B", False, False),
         Marker(40, 61, "A", True, False)),
        (), (), None,
    )  # fmt: skip
    depth = view_depth(scene)
    assert depth == 40.0
    svg = box_view_svg(scene, DARK, depth_m=depth)
    assert "2 players further out" in svg
    assert "further out" not in box_view_svg(scene, DARK, depth_m=65.0)
