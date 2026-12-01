"""B8: the pilot report as one HTML document in two themes (bfcv.render.report)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfcv.pilot_report import ATTACK, DEFENCE, SET_PIECE_COLUMNS, AfterKick, analyse_kick
from bfcv.pitch_control import PitchControlConfig
from bfcv.render.report import build_report_doc, doc_from_json, doc_to_json, report_html
from bfcv.render.theme import DARK, LIGHT

PC = PitchControlConfig("gsr", 60, 40, 5.0, 0.7, 0.45)


def _objects(attack_x: list[float], defend_x: list[float]) -> pd.DataFrame:
    """Attackers and defenders at the given pitch x (y spread round the middle) and a
    goalkeeper in the right goal."""
    xs = attack_x + defend_x + [104.0]
    ys = [26.0 + 2 * i for i in range(len(attack_x))] + [27.0 + 2 * i for i in range(len(defend_x))]
    return pd.DataFrame(
        {
            "role": ["player"] * (len(attack_x) + len(defend_x)) + ["goalkeeper"],
            "side": [ATTACK] * len(attack_x) + [DEFENCE] * (len(defend_x) + 1),
            "x_m": xs,
            "y_m": [*ys, 34.0],
        }
    )


def _row(set_piece: str, kind: str, taking: str, a, near: bool, game_time: str) -> dict:
    return {
        "half": "1st", "set_piece": set_piece, "kind": kind, "frame": 100,
        "game_time": game_time, "attacks": "right", "taking": taking, **asdict(a.shape),
        "box_control": a.box_control, "players": 10, "keepers": 1, "dropped_duplicates": 0,
        "near_box": near, "team_over_11": False, "control_peak": np.nan,
        "control_peak_s": np.nan, "tracked_share": np.nan,
    }  # fmt: skip


@pytest.fixture(scope="module")
def parts():
    corner = analyse_kick(_objects([95, 97, 99], [96, 98, 100]), "right", PC, 0.5, (0.5, 0.8), 2.0)
    empty = analyse_kick(_objects([60, 62], [70, 72]), "right", PC, 0.5, (0.5, 0.8), 2.0)
    deep = analyse_kick(_objects([40], [50]), "right", PC, 0.5, (0.5, 0.8), 2.0)
    table = pd.DataFrame(
        [
            _row("03_corner", "corner", "A", corner, True, "12:36"),
            _row("05_free_kick", "free_kick", "A", empty, True, "25:18"),
            _row("07_free_kick", "free_kick", "B", deep, False, "33:02"),
        ]
    )[SET_PIECE_COLUMNS]
    analyses = {
        ("1st", "03_corner"): corner,
        ("1st", "05_free_kick"): empty,
        ("1st", "07_free_kick"): deep,
    }
    curve = pd.DataFrame(
        {
            "frame": [100, 125, 150], "t_s": [0.0, 1.0, 2.0], "box_control": [0.5, 0.6, 0.4],
            "attackers_box": [3, 3, 2], "defenders_box": [3, 4, 4], "players": [7, 7, 6],
        }
    )  # fmt: skip
    after = {("1st", "03_corner"): AfterKick(curve, [(1.0, corner), (2.0, corner)], 0.9)}
    return table, analyses, after


@pytest.fixture(scope="module")
def doc(parts):
    table, analyses, after = parts
    return build_report_doc("Set-piece report", "Match x", "Source note", table, analyses,
                            after, None)  # fmt: skip


def test_report_has_cover_a_page_per_near_set_piece_and_method(doc) -> None:
    html = report_html(doc, DARK)
    # the corner: its page, then the seconds after the kick on a page of their own
    assert html.count('<section class="page') == 1 + 3 + 1
    assert "1 / 5" in html and "5 / 5" in html
    assert "1 free kick from deep" in html


def test_team_summary_means_and_empty_means(doc) -> None:
    a = next(t for t in doc.teams if t.team == "A")
    b = next(t for t in doc.teams if t.team == "B")
    assert dict(a.attacking)["Set pieces"] == "2"
    assert (
        dict(b.attacking)["Box control of the attacking side"] == "n/a"
    )  # B takes nothing near the box
    assert dict(b.defending)["Set pieces"] == "2"


def test_text_is_escaped(parts) -> None:
    table, analyses, after = parts
    doc = build_report_doc("A & B <x>", "s", 'note "q"', table, analyses, after, None)
    html = report_html(doc, LIGHT)
    assert "A &amp; B &lt;x&gt;" in html and "<x>" not in html


def test_no_set_piece_near_the_box_gives_cover_and_method_only(parts) -> None:
    table, analyses, _ = parts
    deep_only = table[~table["near_box"]]
    doc = build_report_doc("T", "s", "n", deep_only, analyses, None, None)
    html = report_html(doc, DARK)
    assert html.count('<section class="page') == 2 and "2 / 2" in html


def test_doc_round_trips_through_json(doc) -> None:
    assert doc_from_json(json.loads(json.dumps(doc_to_json(doc)))) == doc


def test_pages_are_self_contained_and_use_the_team_colours(doc) -> None:
    for theme in (DARK, LIGHT):
        html = report_html(doc, theme)
        assert "http" not in html
        assert theme.team["A"] in html and theme.team["B"] in html


def test_a_still_is_embedded_and_a_missing_one_is_left_out(parts, tmp_path) -> None:
    import cv2

    table, analyses, after = parts
    still = tmp_path / "stills" / "1st_03_corner.jpg"
    still.parent.mkdir()
    cv2.imwrite(str(still), np.full((90, 160, 3), 120, np.uint8))
    doc = build_report_doc("T", "s", "n", table, analyses, after,
                           {("1st", "03_corner"): "stills/1st_03_corner.jpg"})  # fmt: skip
    html = report_html(doc, LIGHT, base=tmp_path)
    assert "data:image/jpeg;base64," in html
    assert html.count('<section class="page') == 1 + 3 + 1
    missing = report_html(doc, LIGHT, base=Path(tmp_path / "elsewhere"))
    assert "data:image/jpeg" not in missing
