"""The opponent corner briefing (``bfcv.pilot.briefing``, ``bfcv.render.briefing``) on small
fixture workspaces: completed pilot reports written as files, no video and no model.

The football logic under test: match-local labels that swap between matches and between
halves, set-piece ids repeated across matches, corners from an unknown side, corners the
report left out, missing clips, and one match never read as a pattern over matches.
"""

from __future__ import annotations

import csv
import json
import re
import urllib.parse
from pathlib import Path
from typing import Any

import pytest
import yaml

from bfcv import cli
from bfcv.pilot import PilotError
from bfcv.pilot.briefing import (
    UNKNOWN,
    CornerBriefingConfig,
    build_briefing,
    corner_side,
    make_briefing,
)
from bfcv.pilot_report import SET_PIECE_COLUMNS
from bfcv.render import pdf
from bfcv.render.topview import BoxScene, Marker
from bfcv.workspace import CONFIG_DIR_ENV, WORKSPACE_ENV

REPO = Path(__file__).resolve().parents[1]
FLAG = {"left": (0.6, 0.4), "right": (67.5, 0.8)}  # an attacker at the flag, still frame
CHROME = pdf.chrome_binary()  # read before any test points CHROME_BIN elsewhere
needs_chrome = pytest.mark.skipif(CHROME is None, reason="no Chrome; set CHROME_BIN")


def _raw(name: str) -> dict:
    return yaml.safe_load((REPO / "configs" / f"{name}.yaml").read_text())


def _corner(half: str, sp: str, taking: str | None, attacks: str = "right", *,
            side: str | None = "right", over_11: bool = False, box: int = 6, six: int = 1,
            frame: int = 1000) -> dict:  # fmt: skip
    """A corner of the inventory. ``taking`` None: the report left it out. ``side`` None:
    no attacker near a flag in the report's top view."""
    return {"half": half, "set_piece": sp, "taking": taking, "attacks": attacks,
            "side": side, "over_11": over_11, "box": box, "six": six, "frame": frame}  # fmt: skip


def _marker(u: float, v: float, attacking: bool, keeper: bool = False) -> dict:
    return {"u": u, "v": v, "team": "A", "attacking": attacking, "keeper": keeper}


def write_match(ws: Path, name: str, match: str, corners: list[dict], *,
                left: dict[str, str] | None = None, missing_clips: tuple[str, ...] = (),
                skip_reason: str | None = None) -> str:  # fmt: skip
    """A completed pilot report of ``match`` under ``ws``: its review config and run card
    (the inventory), its report config, ``run.json``, ``set_pieces.csv``,
    ``report_doc.json`` and clips. Returns the report config's name."""
    review_out, report_out = f"outputs/review_{name}", f"outputs/report_{name}"
    review = _raw("setpiece_team_check_118578_club")
    review["team_review"] |= {"match": match, "out_dir": review_out,
                              "clicks": f"data/clicks/review_{name}.json",
                              "kinds": ["free_kick", "corner"]}  # fmt: skip
    (ws / "configs" / f"review_{name}.yaml").write_text(yaml.safe_dump(review))
    report = _raw("setpiece_report_118578_club")
    report["pilot_report"] |= {"review_config": f"configs/review_{name}.yaml",
                               "out_dir": report_out, "attacks": "review"}  # fmt: skip
    (ws / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(report))

    (ws / review_out).mkdir(parents=True)
    pieces = [{"half": c["half"], "set_piece": c["set_piece"], "kind": "corner",
               "frame": c["frame"], "team": "", "attacks": c["attacks"],
               "source": "the analyst's kicks CSV"} for c in corners]  # fmt: skip
    pieces.append({"half": "1st", "set_piece": "99_free_kick", "kind": "free_kick",
                   "frame": 5, "team": "", "attacks": "left", "source": "kicks"})  # fmt: skip
    (ws / review_out / "run.json").write_text(json.dumps({"set_pieces": pieces}))
    (ws / review_out / "sides.json").write_text(json.dumps({"1st": "A", "2nd": "B"}))
    (ws / "data" / "clicks").mkdir(parents=True, exist_ok=True)
    (ws / "data" / "clicks" / f"review_{name}.json").write_text(
        json.dumps({"left": left or {"1st": "A", "2nd": "B"}, "frames": {}})
    )

    out = ws / report_out
    (out / "clips").mkdir(parents=True)
    rows, pages, skipped = [], [], []
    for c in corners:
        key = f"{c['half']}_{c['set_piece']}"
        if c["taking"] is None:
            skipped.append(f"{c['half']} {c['set_piece']}"
                           + (f" ({skip_reason})" if skip_reason else ""))  # fmt: skip
            continue
        rows.append({k: None for k in SET_PIECE_COLUMNS} | {
            "half": c["half"], "set_piece": c["set_piece"], "kind": "corner",
            "frame": c["frame"], "game_time": "10:00", "attacks": c["attacks"],
            "taking": c["taking"], "attackers_box": c["box"], "defenders_box": 7,
            "attackers_six": c["six"], "defenders_six": 2, "line_height_m": 2.0,
            "attackers_marked": 3, "box_control": 0.4, "players": 20, "keepers": 2,
            "dropped_duplicates": 0, "near_box": True, "team_over_11": c["over_11"],
        })  # fmt: skip
        taker = [_marker(*FLAG[c["side"]], True)] if c["side"] else [_marker(30, 20, True)]
        markers = [*taker, _marker(34, 6, True), _marker(33, 5, False), _marker(34, 1, False, True)]
        scene = {"markers": markers, "bands": [], "marks": [], "ball": None}
        pages.append({"key": key, "heading": "h", "subheading": "s", "taking": c["taking"],
                      "stats": [], "still": None, "after": None, "scene": scene})  # fmt: skip
        if key not in missing_clips:
            (out / "clips" / f"{key}.mp4").write_bytes(b"\x00")
    with (out / "set_pieces.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*SET_PIECE_COLUMNS, "calibration_drift_m"])
        w.writeheader()
        w.writerows(rows)
    doc = {"title": "t", "subtitle": "s", "note": "n", "team_names": {"A": "A", "B": "B"},
           "summary": [], "teams": [], "rows": [], "deep": "", "pages": pages,
           "method": []}  # fmt: skip
    (out / "report_doc.json").write_text(json.dumps(doc))
    (out / "run.json").write_text(json.dumps(
        {"config": name, "review_config": f"configs/review_{name}.yaml", "skipped": skipped}
    ))  # fmt: skip
    return name


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "configs").mkdir()
    monkeypatch.setenv(WORKSPACE_ENV, str(tmp_path))
    monkeypatch.delenv(CONFIG_DIR_ENV, raising=False)
    # `bfcv run` looks for Chrome to measure the printed pages: only the tests that ask
    # for it start one.
    monkeypatch.setenv("CHROME_BIN", str(tmp_path / "no-chrome"))
    return tmp_path


def _cfg(matches: list[dict[str, Any]], **extra: Any) -> CornerBriefingConfig:
    raw = {"corner_briefing": {"opponent": "Rovers", "out_dir": "outputs/briefing",
                               "matches": matches, **extra}}  # fmt: skip
    return CornerBriefingConfig.from_dict("briefing", raw)


def _side(b, side: str):
    return next(s for s in b.sides if s.side == side)


# ---- corner side --------------------------------------------------------------------------


def test_corner_side_is_the_flag_an_attacker_stands_at() -> None:
    def scene(*markers: Marker) -> BoxScene:
        return BoxScene(markers, (), (), None)

    # u = 0 is the attackers' left: the top view is a rotation with the goal at the top
    assert corner_side(scene(Marker(0.5, 0.3, "A", True, False))) == "left"
    assert corner_side(scene(Marker(67.2, 1.0, "A", True, False))) == "right"
    # a defender or a goalkeeper at the flag, or an attacker too far away: unknown
    assert corner_side(scene(Marker(0.5, 0.3, "B", False, False))) == UNKNOWN
    assert corner_side(scene(Marker(0.5, 0.3, "A", True, True))) == UNKNOWN
    assert corner_side(scene(Marker(4.0, 2.0, "A", True, False))) == UNKNOWN
    assert corner_side(None) == UNKNOWN


# ---- football logic -----------------------------------------------------------------------


def test_labels_that_swap_between_matches_and_halves_follow_the_opponent(ws: Path) -> None:
    # Match 1: the opponent is A in both halves. Match 2: B in the 1st half, A in the 2nd
    # (the check labelled by goal, not by kit). The other side's corners never count.
    m1 = write_match(ws, "m1", "1001", [
        _corner("1st", "01_corner", "A"), _corner("1st", "02_corner", "B"),
        _corner("2nd", "01_corner", "A", side="left"),
    ])  # fmt: skip
    m2 = write_match(ws, "m2", "1002", [
        _corner("1st", "01_corner", "B"), _corner("1st", "02_corner", "A"),
        _corner("2nd", "01_corner", "A"), _corner("2nd", "02_corner", "B"),
    ])  # fmt: skip
    b = build_briefing(_cfg([
        {"report": m1, "opponent": {"1st": "A", "2nd": "A"}},
        {"report": m2, "opponent": {"1st": "B", "2nd": "A"}},
    ]), ws)  # fmt: skip
    assert sorted(c.key for c in b.opponent_corners) == [
        "1001/1st/01_corner", "1001/2nd/01_corner", "1002/1st/01_corner", "1002/2nd/01_corner",
    ]  # fmt: skip
    assert [(m.recorded, m.other_team) for m in b.matches] == [(2, 1), (2, 2)]
    assert (_side(b, "right").recorded, _side(b, "left").recorded) == (3, 1)


def test_set_piece_ids_repeated_across_matches_stay_apart(ws: Path) -> None:
    m1 = write_match(ws, "m1", "1001", [_corner("1st", "01_corner", "A")])
    m2 = write_match(ws, "m2", "1002", [_corner("1st", "01_corner", "A")])
    b = build_briefing(_cfg([{"report": m1, "opponent": {"1st": "A"}},
                             {"report": m2, "opponent": {"1st": "A"}}]), ws)  # fmt: skip
    keys = [c.key for c in b.opponent_corners]
    assert keys == ["1001/1st/01_corner", "1002/1st/01_corner"]
    assert len(set(keys)) == 2


def test_a_tag_is_a_pattern_across_matches_only_from_two_matches(ws: Path) -> None:
    m1 = write_match(ws, "m1", "1001", [
        _corner("1st", "01_corner", "A"), _corner("1st", "02_corner", "A"),
    ])  # fmt: skip
    m2 = write_match(ws, "m2", "1002", [_corner("1st", "01_corner", "A")])
    tags = {"1st/01_corner": {"tags": ["near-post screen", "short"]},
            "1st/02_corner": {"tags": ["short"]}}  # fmt: skip
    b = build_briefing(_cfg([
        {"report": m1, "opponent": {"1st": "A"}, "label": "v Town", "corners": tags},
        {"report": m2, "opponent": {"1st": "A"}, "label": "v City",
         "corners": {"1st/01_corner": {"tags": ["near-post screen"]}}},
    ]), ws)  # fmt: skip
    found = {t.tag: t for t in _side(b, "right").tags}
    # once in each of two matches is seen twice, not a pattern
    assert found["near-post screen"].span == "seen in 2 matches"
    assert found["near-post screen"].matches == ("v Town", "v City")
    assert (found["near-post screen"].count, found["near-post screen"].denominator) == (2, 3)
    assert found["short"].span == "repeated in one match"
    assert found["short"].matches == ("v Town",)
    # the numbers keep their match: two values from one match are not two matches
    box = _side(b, "right").findings[0]
    assert box.values == (("v Town", (6.0, 6.0)), ("v City", (6.0,)))


def test_a_pattern_needs_two_corners_from_the_side_in_each_of_two_matches(ws: Path) -> None:
    two = [_corner("1st", "01_corner", "A"), _corner("1st", "02_corner", "A")]
    m1 = write_match(ws, "m1", "1001", two)
    m2 = write_match(ws, "m2", "1002", two)
    m3 = write_match(ws, "m3", "1003", [_corner("1st", "01_corner", "A")])
    both = {"1st/01_corner": {"tags": ["screen", "short"]},
            "1st/02_corner": {"tags": ["screen"]}}  # fmt: skip
    b = build_briefing(_cfg([
        {"report": m1, "opponent": {"1st": "A"}, "label": "v Town", "corners": both},
        {"report": m2, "opponent": {"1st": "A"}, "label": "v City",
         "corners": {"1st/01_corner": {"tags": ["screen", "short"]},
                     "1st/02_corner": {"tags": ["screen", "short"]}}},
        {"report": m3, "opponent": {"1st": "A"}, "label": "v Rovers",
         "corners": {"1st/01_corner": {"tags": ["screen"]}}},
    ]), ws)  # fmt: skip
    found = {t.tag: t for t in _side(b, "right").tags}
    # 2 + 2 (+ 1): a pattern; 1 + 2: seen in two matches only
    assert found["screen"].span == "across matches"
    assert found["screen"].matches == ("v Town", "v City", "v Rovers")
    assert found["short"].span == "seen in 2 matches"


def test_one_match_is_never_read_as_a_pattern(ws: Path) -> None:
    m1 = write_match(ws, "m1", "1001", [
        _corner("1st", "01_corner", "A"), _corner("1st", "02_corner", "A"),
    ])  # fmt: skip
    tags = {k: {"tags": ["short"]} for k in ("1st/01_corner", "1st/02_corner")}
    b = build_briefing(_cfg([{"report": m1, "opponent": {"1st": "A"}, "corners": tags}]), ws)
    assert [t.span for t in _side(b, "right").tags] == ["repeated in one match"]


@pytest.mark.parametrize("second", ["same_report", "same_match"])
def test_the_same_match_twice_is_refused(ws: Path, second: str) -> None:
    m1 = write_match(ws, "m1", "1001", [_corner("1st", "01_corner", "A")])
    # a second report of the same match (as setpiece_report_118578 and setpiece_report_118578_club)
    m2 = m1 if second == "same_report" else write_match(
        ws, "m2", "1001", [_corner("1st", "01_corner", "A")])  # fmt: skip
    cfg = _cfg([{"report": m1, "opponent": {"1st": "A"}, "label": "one"},
                {"report": m2, "opponent": {"1st": "A"}, "label": "two"}])  # fmt: skip
    with pytest.raises(PilotError, match="each match once"):
        build_briefing(cfg, ws)


def test_a_corner_from_an_unknown_side_stays_visible(ws: Path) -> None:
    m1 = write_match(ws, "m1", "1001", [
        _corner("1st", "01_corner", "A", side=None), _corner("1st", "02_corner", "A"),
    ])  # fmt: skip
    cfg = _cfg([{"report": m1, "opponent": {"1st": "A"}}])
    b = build_briefing(cfg, ws)
    unknown = _side(b, UNKNOWN)
    assert (unknown.recorded, unknown.usable) == (1, 1)
    assert _side(b, "right").recorded == 1
    run = make_briefing(cfg, ws, log=lambda _: None)
    page = run.html.read_text()
    assert "Corners from an unknown side" in page and "1001/1st/01_corner" in page


def test_the_analyst_side_wins_and_the_disagreement_shows(ws: Path) -> None:
    m1 = write_match(ws, "m1", "1001", [_corner("1st", "01_corner", "A", side="right")])
    cfg = _cfg([{"report": m1, "opponent": {"1st": "A"},
                 "corners": {"1st/01_corner": {"side": "left"}}}])  # fmt: skip
    c = build_briefing(cfg, ws).opponent_corners[0]
    assert (c.side, c.side_source, c.derived_side) == ("left", "analyst", "right")
    assert "positions say right" in make_briefing(cfg, ws, log=lambda _: None).html.read_text()


def test_a_skipped_corner_is_kept_in_the_count_not_in_the_findings(ws: Path) -> None:
    # 1st 02 left out by the report; its taker from the kicks' direction and the check's
    # left goal: attacking right in the 1st half, A defends the left goal, so A took it
    m1 = write_match(ws, "m1", "1001", [
        _corner("1st", "01_corner", "A"),
        _corner("1st", "02_corner", None, attacks="right"),
        _corner("1st", "03_corner", "A", over_11=True),
    ], skip_reason="a side without a checked player")  # fmt: skip
    b = build_briefing(_cfg([{"report": m1, "opponent": {"1st": "A"}}]), ws)
    skipped = next(c for c in b.corners if c.set_piece == "02_corner")
    assert (skipped.status, skipped.taking, skipped.by_opponent) == ("skipped", "A", True)
    assert skipped.status_note == "a side without a checked player"
    assert (skipped.side, skipped.usable, skipped.clip) == (UNKNOWN, False, None)
    assert skipped.time == "frame 1000"
    m = b.matches[0]
    assert (m.recorded, m.reported, m.usable) == (3, 2, 1)
    # findings count usable corners only: the over-11 corner and the skipped one are out
    right = _side(b, "right")
    assert (right.recorded, right.usable, right.findings[0].denominator) == (2, 1, 1)


def test_a_skipped_corner_takes_its_taker_from_the_left_goal_the_report_used(ws: Path) -> None:
    # a step 9 review writes no sides; the report records the left defenders it derived
    # from the checked keepers, and the briefing reads them from the report's run card
    m1 = write_match(ws, "m1", "1001", [
        _corner("1st", "01_corner", "A"),
        _corner("1st", "02_corner", None, attacks="right"),
    ])  # fmt: skip
    (ws / "outputs/review_m1/sides.json").unlink()
    (ws / "data/clicks/review_m1.json").write_text(json.dumps({"frames": {}}))
    run_card = ws / "outputs/report_m1/run.json"
    run = json.loads(run_card.read_text())
    cfg = _cfg([{"report": m1, "opponent": {"1st": "B"}}])
    skipped = next(c for c in build_briefing(cfg, ws).corners if c.set_piece == "02_corner")
    assert skipped.taking == UNKNOWN  # no sides anywhere: unknown, not guessed
    run_card.write_text(json.dumps(run | {"left": {"1st": "B"}}))
    skipped = next(c for c in build_briefing(cfg, ws).corners if c.set_piece == "02_corner")
    assert (skipped.taking, skipped.by_opponent) == ("B", True)


def test_a_missing_clip_is_shown_and_reported_not_dropped(ws: Path) -> None:
    m1 = write_match(ws, "m1", "1001", [
        _corner("1st", "01_corner", "A"), _corner("1st", "02_corner", "A"),
    ], missing_clips=("1st_02_corner",))  # fmt: skip
    cfg = _cfg([{"report": m1, "opponent": {"1st": "A"},
                 "corners": {"1st/01_corner": {"clip": True, "shows": "the short option"},
                             "1st/02_corner": {"clip": True}}}])  # fmt: skip
    run = make_briefing(cfg, ws, log=lambda _: None)
    page = run.html.read_text()
    assert run.missing_clips == ["1001/1st/02_corner"]
    assert "Clip missing: ../report_m1/clips/1st_02_corner.mp4" in page
    assert "the short option" in page and "Starting shape: 6 attackers in the box" in page
    # every link in the page resolves from the briefing's folder
    out = ws / "outputs" / "briefing"
    links = re.findall(r'href="([^"]+)"', page)
    assert links and all((out / urllib.parse.unquote(h)).is_file() for h in links)


def test_the_csv_denominators_match_the_inventory(ws: Path) -> None:
    m1 = write_match(ws, "m1", "1001", [
        _corner("1st", "01_corner", "A"), _corner("1st", "02_corner", "B"),
        _corner("2nd", "01_corner", None, attacks="left"),
    ])  # fmt: skip
    cfg = _cfg([{"report": m1, "opponent": {"1st": "A", "2nd": "A"}}])
    run = make_briefing(cfg, ws, log=lambda _: None)
    rows = list(csv.DictReader(run.csv.open()))
    inventory = json.loads((ws / "outputs/review_m1/run.json").read_text())["set_pieces"]
    assert len(rows) == sum(p["kind"] == "corner" for p in inventory) == 3
    # 2nd half: attacking left, B defends the left goal, so A took it: the opponent's
    assert [r["by_opponent"] for r in rows] == ["True", "False", "True"]
    assert run.opponent_corners == 2 and run.usable == 1
    b = build_briefing(cfg, ws)
    assert sum(s.recorded for s in b.sides) == run.opponent_corners
    assert b.count_label == "recorded corners"


def test_a_match_without_any_corner_is_flagged(ws: Path) -> None:
    # a club kick list typed with free kicks only: zero corners is a gap, not a finding
    m1 = write_match(ws, "m1", "1001", [])
    lines: list[str] = []
    run = make_briefing(_cfg([{"report": m1, "opponent": {"1st": "A"}}]), ws, log=lines.append)
    assert run.opponent_corners == 0
    assert any("no corner in its review's list" in line for line in lines)
    assert "No corner by either team in this list" in run.html.read_text()


def test_counts_read_corners_only_when_every_list_is_confirmed(ws: Path) -> None:
    m1 = write_match(ws, "m1", "1001", [_corner("1st", "01_corner", "A")])
    cfg = _cfg([{"report": m1, "opponent": {"1st": "A"}, "corners_complete": True}])
    assert build_briefing(cfg, ws).count_label == "corners"


# ---- loud failures ------------------------------------------------------------------------


def test_a_half_without_an_opponent_label_is_refused(ws: Path) -> None:
    m1 = write_match(ws, "m1", "1001", [_corner("2nd", "01_corner", "A")])
    with pytest.raises(PilotError, match="no opponent label for half"):
        build_briefing(_cfg([{"report": m1, "opponent": {"1st": "A"}}]), ws)


def test_a_note_on_a_corner_not_in_the_inventory_is_refused(ws: Path) -> None:
    m1 = write_match(ws, "m1", "1001", [_corner("1st", "01_corner", "A")])
    cfg = _cfg([{"report": m1, "opponent": {"1st": "A"},
                 "corners": {"1st/1_corner": {"clip": True}}}])  # fmt: skip
    with pytest.raises(PilotError, match="not in the inventory"):
        build_briefing(cfg, ws)


def test_a_note_on_the_other_teams_corner_is_refused(ws: Path) -> None:
    m1 = write_match(ws, "m1", "1001", [_corner("1st", "01_corner", "B")])
    cfg = _cfg([{"report": m1, "opponent": {"1st": "A"},
                 "corners": {"1st/01_corner": {"tags": ["short"]}}}])  # fmt: skip
    with pytest.raises(PilotError, match="not the opponent"):
        build_briefing(cfg, ws)


def test_a_report_that_has_not_run_is_refused(ws: Path) -> None:
    m1 = write_match(ws, "m1", "1001", [_corner("1st", "01_corner", "A")])
    (ws / "outputs/report_m1/run.json").unlink()
    with pytest.raises(PilotError, match="no completed report"):
        build_briefing(_cfg([{"report": m1, "opponent": {"1st": "A"}}]), ws)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"colour": "red"}, "unknown keys"),
        ({"matches": []}, "1 to 3 matches"),
        ({"matches": [{"report": "x", "opponent": {"1st": "A"}}] * 4}, "1 to 3 matches"),
        ({"matches": [{"report": "x", "opponent": {"1st": "home"}}]}, "one of"),
        ({"matches": [{"report": "x", "opponent": {"1st": "A"}, "corners": {
            f"1st/0{i}_corner": {"clip": True} for i in range(6)}}]}, "at most 5"),
        ({"matches": [{"report": "x", "opponent": {"1st": "A"},
                       "corners": {"1st/01_corner": {"side": "near"}}}]}, "side"),
    ],
)  # fmt: skip
def test_a_malformed_config_fails_loudly(change: dict, message: str) -> None:
    raw = {"opponent": "Rovers", "out_dir": "o", "matches": [{"report": "x",
           "opponent": {"1st": "A"}}]} | change  # fmt: skip
    with pytest.raises(ValueError, match=message):
        CornerBriefingConfig.from_dict("b", {"corner_briefing": raw})


def test_bfcv_run_writes_the_briefing(ws: Path, capsys) -> None:
    m1 = write_match(ws, "m1", "1001", [_corner("1st", "01_corner", "A")])
    raw = {"corner_briefing": {"opponent": "Rovers", "out_dir": "outputs/briefing",
                               "matches": [{"report": m1, "opponent": {"1st": "A"}}]}}  # fmt: skip
    (ws / "configs" / "rovers.yaml").write_text(yaml.safe_dump(raw))
    assert cli.main(["run", "rovers"]) == 0
    assert "1 opponent corners (1 usable)" in capsys.readouterr().out
    assert (ws / "outputs/briefing/briefing.html").is_file()
    assert (ws / "outputs/briefing/corners.csv").is_file()


def test_the_briefing_is_never_written_under_data(ws: Path) -> None:
    m1 = write_match(ws, "m1", "1001", [_corner("1st", "01_corner", "A")])
    raw = {"corner_briefing": {"opponent": "R", "out_dir": "data/briefing",
                               "matches": [{"report": m1, "opponent": {"1st": "A"}}]}}  # fmt: skip
    with pytest.raises(PilotError, match="not be under data"):
        make_briefing(CornerBriefingConfig.from_dict("b", raw), ws, log=lambda _: None)


def test_the_side_summary_has_a_page_of_its_own(ws: Path) -> None:
    # A4 pages clip what does not fit (overflow: hidden): the match table and the side
    # table together ran into the footer with two real matches, and three cannot fit.
    names = [write_match(ws, f"m{i}", f"100{i}", [_corner("1st", "01_corner", "A")])
             for i in (1, 2, 3)]  # fmt: skip
    cfg = _cfg([{"report": n, "opponent": {"1st": "A"}, "label": f"v Team {n}",
                 "note": "a note long enough to wrap over two or three lines of the column"}
                for n in names])  # fmt: skip
    page = make_briefing(cfg, ws, log=lambda _: None).html.read_text()
    pages = re.findall(r'<section class="page">(.*?)</section>', page, flags=re.S)
    matches = [p for p in pages if "<th>Corner list</th>" in p]
    sides = [p for p in pages if "Box control at the kick" in p]
    assert len(matches) == 1 and len(sides) == 1 and matches[0] is not sides[0]
    assert "Findings by side" in sides[0]


def _fullest(ws: Path) -> CornerBriefingConfig:
    """Twelve corners, every one tagged, five clips: the most a page has to hold."""
    corners = [_corner("1st", f"{i:02d}_corner", "A") for i in range(1, 13)]
    m1 = write_match(ws, "m1", "1001", corners)
    notes = {f"1st/{i:02d}_corner": {"tags": ["cross: central", "lands in the six-yard box"]}
             for i in range(1, 13)}  # fmt: skip
    for i in range(1, 6):
        notes[f"1st/{i:02d}_corner"] |= {"clip": True}
    return _cfg([{"report": m1, "opponent": {"1st": "A"}, "corners": notes}])


def test_no_printed_page_holds_more_than_fits(ws: Path) -> None:
    # The pages clip what does not fit (overflow: hidden). On the Tsukuba B briefing the
    # fifth clip, three inventory rows and the side page's footnote were cut from print.
    page = make_briefing(_fullest(ws), ws, log=lambda _: None).html.read_text()
    pages = re.findall(r'<section class="page">(.*?)</section>', page, flags=re.S)
    clips = [p.count('<div class="clip">') for p in pages if 'class="clip"' in p]
    assert sum(clips) == 5 and max(clips) <= 3
    rows = [p.count("<tr>") - 1 for p in pages if "Every recorded corner" in p]
    assert sum(rows) == 12 and max(rows) <= 9
    # the tags have a page of their own, apart from the counts by side
    tags = [p for p in pages if "Analyst tags by side" in p]
    assert len(tags) == 1 and "Attackers in the box" not in tags[0]
    assert all("Analyst tags</td>" not in p for p in pages)


def test_an_overflowing_briefing_page_fails_and_keeps_the_html(ws: Path, monkeypatch) -> None:
    m1 = write_match(ws, "m1", "1001", [_corner("1st", "01_corner", "A")])
    cfg = _cfg([{"report": m1, "opponent": {"1st": "A"}}])
    cut = [pdf.Overflow(4, "tr", "1001/1st", 6.0, 0.0)]
    monkeypatch.setattr(pdf, "find_overflow", lambda html, chrome: cut)
    with pytest.raises(PilotError, match="page 4: tr"):
        make_briefing(cfg, ws, log=lambda _: None, chrome=Path("/x/chrome"))
    assert (ws / cfg.out_dir / "briefing.html").is_file()


def test_bfcv_run_says_the_print_check_was_skipped_without_chrome(ws: Path, capsys) -> None:
    m1 = write_match(ws, "m1", "1001", [_corner("1st", "01_corner", "A")])
    raw = {"corner_briefing": {"opponent": "Rovers", "out_dir": "outputs/briefing",
                               "matches": [{"report": m1, "opponent": {"1st": "A"}}]}}  # fmt: skip
    (ws / "configs" / "rovers.yaml").write_text(yaml.safe_dump(raw))
    assert cli.main(["run", "rovers"]) == 0
    assert "print check: skipped (no Chrome)" in capsys.readouterr().out


@needs_chrome
def test_the_fullest_fixture_briefing_fits_its_pages(ws: Path) -> None:
    run = make_briefing(_fullest(ws), ws, log=lambda _: None, chrome=CHROME)
    assert run.print_check == "ok"


@needs_chrome
def test_five_clips_on_one_page_are_caught_in_chrome(ws: Path, monkeypatch) -> None:
    # The Tsukuba B incident: before CLIPS_PER_PAGE was 3, the fifth clip was cut from print.
    from bfcv.render import briefing as render_briefing

    monkeypatch.setattr(render_briefing, "CLIPS_PER_PAGE", 5)
    with pytest.raises(PilotError, match="content cut off in print: page"):
        make_briefing(_fullest(ws), ws, log=lambda _: None, chrome=CHROME)
