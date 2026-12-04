"""``bfcv eval`` of a review: box counts at corner kicks against GSR (bfcv.pilot.evaluation)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bfcv.pilot.evaluation import box_count_rows, box_count_table, goal_line_sensitivity_rows
from bfcv.soccertrack_positions import GSR_COLUMNS

NAMES = {("1st", 0): "left", ("1st", 1): "right"}


def _ours(frame: int, kind: str, players: list[tuple[int, bool, float, float]]) -> pd.DataFrame:
    """Labelled players of one frame: (team, keeper, x_m, y_m), boxes side by side."""
    rows = []
    for i, (team, keeper, x, y) in enumerate(players):
        rows.append({"half": "1st", "frame": frame, "kind": kind, "box": i, "team": team,
                     "keeper": keeper, "score": 0.9, "x1_px": 40.0 * i, "y1_px": 100.0,
                     "x2_px": 40.0 * i + 20, "y2_px": 160.0, "x_m": x, "y_m": y,
                     "added": False})  # fmt: skip
    return pd.DataFrame(rows)


def _gsr(frame: int, players: list[tuple[str, str, float, float]]) -> pd.DataFrame:
    """GSR of one frame: (role, side, x_m, y_m)."""
    rows = [("1st", frame, i, role, side, x, y) for i, (role, side, x, y) in enumerate(players)]
    return pd.DataFrame(rows, columns=GSR_COLUMNS)


def _corner() -> tuple[pd.DataFrame, pd.DataFrame]:
    """GSR: 4 left (defending) and 2 right outfield players in the right box, the left
    goalkeeper, one more left player in midfield. Ours: 2 of team 0 (left) and 2 of team
    1 (right) in that box, our keeper, a player in midfield."""
    gsr = _gsr(10, [("player", "left", 95.0, 30.0), ("player", "left", 96.0, 34.0),
                    ("player", "left", 97.0, 38.0), ("player", "left", 99.0, 34.0),
                    ("player", "right", 94.0, 32.0), ("player", "right", 95.0, 36.0),
                    ("goalkeeper", "left", 104.0, 34.0),
                    ("player", "left", 60.0, 34.0)])  # fmt: skip
    ours = _ours(10, "corner", [(0, False, 95.0, 30.0), (0, False, 96.0, 34.0),
                                (1, False, 94.0, 32.0), (1, False, 95.0, 36.0),
                                (0, True, 104.0, 34.0), (0, False, 60.0, 34.0)])  # fmt: skip
    return ours, gsr


def test_box_counts_compare_outfield_players_in_the_crowded_box() -> None:
    ours, gsr = _corner()
    rows = {r["metric"]: r["value"] for r in box_count_rows(ours, gsr, NAMES, "checked")}
    assert rows["defenders_undercount_mean"] == 2.0 and rows["defenders_exact"] == 0.0
    assert rows["attackers_exact"] == 1.0 and rows["attackers_within_1"] == 1.0
    assert rows["team_frames"] == 2.0 and rows["undercount_mean"] == 1.0
    assert rows["within_1"] == 0.5
    table = box_count_table(ours, gsr, NAMES)
    assert table[["side", "ours", "gsr"]].values.tolist() == [
        ["defenders", 2, 4],
        ["attackers", 2, 2],
    ]
    assert {r["check"] for r in box_count_rows(ours, gsr, NAMES, "checked")} == {"box_counts"}


def test_box_counts_count_the_players_the_report_shows() -> None:
    """The report's filter: a part box goes only from a team over ``max_field`` (10)."""
    ours, gsr = _corner()
    part = ours.iloc[[0]].assign(box=99, x1_px=2.0, x2_px=18.0, y1_px=105.0, score=0.4)
    doubled = pd.concat([ours, part], ignore_index=True)
    table = box_count_table(doubled, gsr, NAMES)
    assert table.loc[table["side"] == "defenders", "ours"].item() == 3  # under the cap: kept
    crowd = _ours(10, "corner", [(0, False, 50.0, 10.0)] * 8)
    crowd = crowd.assign(box=crowd["box"] + 50, x1_px=crowd["x1_px"] + 1000,
                         x2_px=crowd["x2_px"] + 1000)  # fmt: skip
    over = pd.concat([doubled, crowd], ignore_index=True)  # team 0: 12 field boxes
    table = box_count_table(over, gsr, NAMES)
    assert table.loc[table["side"] == "defenders", "ours"].item() == 2


def test_box_counts_skip_free_kicks_and_the_empty_box() -> None:
    ours, gsr = _corner()
    free = ours.assign(kind="free_kick")
    assert box_count_table(free, gsr, NAMES).empty
    far = _gsr(10, [("player", "left", 50.0, 30.0), ("player", "right", 55.0, 34.0)])
    rows = {r["metric"]: r["value"] for r in box_count_rows(ours, far, NAMES, "checked")}
    assert rows["team_frames"] == 0.0 and np.isnan(rows["undercount_mean"])


def test_a_player_behind_the_goal_line_is_not_in_the_box() -> None:
    """As in the report (``kick_shape``): the area ends at the goal line."""
    ours, gsr = _corner()
    behind = _ours(10, "corner", [(0, False, 105.5, 34.0)]).assign(box=60, x1_px=3000.0,
                                                                    x2_px=3020.0)  # fmt: skip
    table = box_count_table(pd.concat([ours, behind], ignore_index=True), gsr, NAMES)
    assert table.loc[table["side"] == "defenders", "ours"].item() == 2


def test_a_gsr_player_behind_the_goal_line_counts_as_in_the_box() -> None:
    """GSR is the truth: a defender on the line that GSR places just behind it is in the
    box (the 2026-12-04 comparison counted so); ours stay as the report counts them."""
    ours, gsr = _corner()
    on_line = _gsr(10, [("player", "left", 105.4, 33.0)]).assign(track_id=50)
    table = box_count_table(ours, pd.concat([gsr, on_line], ignore_index=True), NAMES)
    assert table.loc[table["side"] == "defenders", "gsr"].item() == 5


def test_one_goal_line_tolerance_applies_to_both_sides() -> None:
    """Sensitivity (``behind_goal_m``): ours and GSR's counted alike, in the area or
    behind its goal line by at most that much within its width."""
    ours, gsr = _corner()
    ours_behind = _ours(10, "corner", [(0, False, 105.15, 34.0)]).assign(
        box=60, x1_px=3000.0, x2_px=3020.0)  # fmt: skip
    gsr_behind = _gsr(10, [("player", "left", 105.4, 33.0)]).assign(track_id=50)
    ours, gsr = pd.concat([ours, ours_behind], ignore_index=True), pd.concat(
        [gsr, gsr_behind], ignore_index=True)  # fmt: skip

    def defenders(t: float | None) -> list[int]:
        table = box_count_table(ours, gsr, NAMES, behind_goal_m=t)
        return table.loc[table["side"] == "defenders", ["ours", "gsr"]].values.tolist()[0]

    assert defenders(None) == [2, 5]  # the report's area, GSR also behind the line
    assert defenders(0.0) == [2, 4]
    assert defenders(0.2) == [3, 4]
    assert defenders(0.5) == [3, 5]


def test_goal_line_sensitivity_rows_report_every_tolerance() -> None:
    ours, gsr = _corner()
    rows = goal_line_sensitivity_rows(ours, gsr, NAMES, "checked_added")
    assert {r["check"] for r in rows} == {"box_counts_goal_line"}
    assert {r["metric"].split("/")[0] for r in rows} == {
        "behind_0.0m",
        "behind_0.1m",
        "behind_0.2m",
        "behind_0.3m",
        "behind_0.5m",
    }
    by = {r["metric"]: r["value"] for r in rows}
    assert by["behind_0.3m/defenders_undercount_mean"] == 2.0
    assert by["behind_0.3m/team_frames"] == 2.0
