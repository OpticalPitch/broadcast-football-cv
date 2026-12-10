"""B8: the demo page, the real clip and the animated top view in sync (bfcv.render.demo)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from bfcv.render.demo import (
    DemoDoc,
    DemoSetPiece,
    demo_html,
    doc_from_json,
    doc_to_json,
    track_positions,
)
from bfcv.render.theme import DARK
from bfcv.render.topview import BoxScene, Marker


def _set_piece(
    key: str, n_tracks: int = 4, n_frames: int = 3, path: str = "M0 0H5V5Z"
) -> DemoSetPiece:
    markers = tuple(
        Marker(10.0 + 3 * i, 8.0 + i, "A" if i % 2 else "B", bool(i % 2), i == 0)
        for i in range(n_tracks)
    )
    positions = tuple(
        tuple((10.0 + 3 * i + f, 8.0 + i) if i != 2 or f == 0 else None for i in range(n_tracks))
        for f in range(n_frames)
    )
    return DemoSetPiece(
        key=key,
        heading=f"Corner, 1st half 12:{len(key):02d}",
        taking="A",
        clip=f"clips/{key}.mp4",
        fps=12.5,
        scene=BoxScene(markers, ((0.0, path), (1.0, path)), ((1, 0),), (34.0, 0.0)),
        positions=positions,
        ball=tuple((34.0, 0.0 + f) for f in range(n_frames)),
        bands_fps=5.0,
        band_frames=tuple(((0.0, path), (1.0, path)) for _ in range(max(1, n_frames // 2))),
        curve_t_s=tuple(f / 12.5 for f in range(n_frames)),
        curve=tuple(0.5 for _ in range(n_frames)),
        stats=(("7 v 7", "attackers v defenders in the box"), ("43%", "box control")),
    )


@pytest.fixture()
def doc() -> DemoDoc:
    return DemoDoc(
        title="Set pieces, 1st half",
        eyebrow="SoccerTrack v2, match 132877",
        intro="Each set piece: the match video and the top view, in step.",
        note="Positions and teams: SoccerTrack v2 annotations.",
        attribution="SoccerTrack v2 (Scott et al.), CC BY 4.0",
        team_names={"A": "Team A", "B": "Team B"},
        key_figures=(("12", "Set pieces"), ("2", "Near the box")),
        near=(_set_piece("03_corner"), _set_piece("09_corner")),
        deep=(("1st half 00:13", "Free kick", "A"),),
    )


def test_demo_page_has_a_clip_and_an_animated_view_per_near_set_piece(doc) -> None:
    html = demo_html(doc, DARK)
    assert html.count("<video") == 2 and html.count('class="topview"') == 2
    assert 'src="clips/03_corner.mp4"' in html and "Free kick" in html


def test_frames_reach_the_script_and_the_page_has_no_url(doc) -> None:
    html = demo_html(doc, DARK)
    assert '"positions"' in html and "<script>" in html
    assert "http" not in html


def test_text_is_escaped(doc) -> None:
    from dataclasses import replace

    html = demo_html(replace(doc, title="A & B <x>"), DARK)
    assert "A &amp; B &lt;x&gt;" in html and "<x>" not in html


def test_doc_round_trips_through_json(doc) -> None:
    assert doc_from_json(json.loads(json.dumps(doc_to_json(doc)))) == doc


def test_track_positions_keep_one_index_per_player_and_mark_absence() -> None:
    def frame(ids: list[int], xs: list[float]) -> pd.DataFrame:
        return pd.DataFrame({"track_id": ids, "x_m": xs, "y_m": [34.0] * len(ids)})

    by_frame = {1: frame([9, 7], [100.0, 90.0]), 3: frame([9], [101.0])}
    ids, positions = track_positions(by_frame, [1, 3, 5], "right")
    assert ids == (7, 9)
    assert positions[0][0] == pytest.approx((34.0, 15.0))  # x 90 is 15 m from the right line
    assert positions[1][0] is None and positions[1][1] == pytest.approx((34.0, 4.0))
    assert positions[2] == (None, None)  # a frame without GSR objects


def test_the_page_stays_light() -> None:
    big = DemoDoc(
        title="t", eyebrow="e", intro="i", note="n", attribution="a",
        team_names={"A": "Team A", "B": "Team B"}, key_figures=(),
        near=tuple(_set_piece(f"{i:02d}_corner", 22, 125, "M0 0" + "L1.23 4.56" * 150)
                   for i in range(12)),
        deep=(),
    )  # fmt: skip
    assert len(demo_html(big, DARK).encode()) < 10_000_000


def test_the_clip_and_the_top_view_start_playback_on_click(doc) -> None:
    html = demo_html(doc, DARK)
    # A visible play symbol over each clip; the clip and the top view are click targets.
    assert html.count('class="clip"') == 2 and html.count('class="overlay"') == 2
    assert "sec.querySelector('.clip').addEventListener('click'" in html
    assert "sec.querySelector('.view').addEventListener('click'" in html


def test_the_speed_can_be_slowed_for_analysis(doc) -> None:
    html = demo_html(doc, DARK)
    for rate in ("0.25", "0.5", "1"):
        assert html.count(f'data-rate="{rate}"') == 2
    # 1x is the default; the video's rate and the fallback clock both follow the choice.
    assert html.count('data-rate="1" aria-pressed="true"') == 2
    assert "video.playbackRate = rate" in html and "* rate" in html
