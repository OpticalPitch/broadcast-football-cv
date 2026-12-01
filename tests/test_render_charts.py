"""B8: box control and counts over time as SVG (bfcv.render.charts)."""

from __future__ import annotations

from bfcv.render.charts import control_curve_svg
from bfcv.render.theme import DARK, LIGHT


def test_curve_maps_time_and_share_into_the_box() -> None:
    svg = control_curve_svg([0, 3, 6], [0.4, 0.6, 0.5], None, None, DARK, marks_s=(1, 2, 4))
    assert DARK.accent in svg and svg.count('class="mark"') == 3
    assert "50%" in svg and "http" not in svg
    assert "<polyline" in svg and "data-cursor" in svg


def test_counts_are_drawn_in_the_team_colours() -> None:
    svg = control_curve_svg(
        [0, 1, 2], [0.5, 0.5, 0.5], [5, 6, 6], [7, 7, 6], LIGHT,
        attack_colour=LIGHT.team["B"], defence_colour=LIGHT.team["A"],
    )  # fmt: skip
    assert LIGHT.team["B"] in svg and LIGHT.team["A"] in svg
    assert svg.count("<polyline") == 3


def test_an_empty_curve_renders_a_frame_without_a_line() -> None:
    svg = control_curve_svg([], [], None, None, LIGHT)
    assert "<polyline" not in svg and svg.startswith("<svg")
