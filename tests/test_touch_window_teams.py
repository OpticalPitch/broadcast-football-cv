"""Teams of the pipeline's player boxes over a label window (NC1)."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv.interfaces import Image, TeamLabels, Tracks
from bfcv.team_embedding import EmbeddingTeamConfig
from bfcv.touch.config import WindowTeamsRunConfig
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.labels import TouchLabel
from bfcv.touch.player_boxes import PAIR_COLUMNS, PLAYER_BOX_COLUMNS
from bfcv.touch.window_teams import (
    TEAM_COLUMNS,
    assign_window_teams,
    cluster_sides,
    paired_sides,
    team_purity,
    touch_teams,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _boxes(rows: list[tuple[int, int]]) -> pd.DataFrame:
    """Rows ``(frame, track id)`` of 40 by 100 px boxes, one box width apart per id."""
    table = pd.DataFrame(rows, columns=["frame_idx", "track_id"]).astype("int64")
    x1 = table["track_id"].clip(lower=0) * 50.0
    table = table.assign(
        split="valid",
        clip_id="SNGS-001",
        action_class="Corner",
        x1_px=x1,
        y1_px=0.0,
        x2_px=x1 + 40.0,
        y2_px=100.0,
        conf=0.9,
    )
    return table[PLAYER_BOX_COLUMNS]


class _ByParity:
    """Team assigner stand-in: team is the track id's parity; records what it was given."""

    def __init__(self) -> None:
        self.seen: Tracks | None = None

    def assign(self, tracks: Tracks, images: Mapping[int, Image]) -> TeamLabels:
        self.seen = tracks
        team = tracks.track_id % 2
        return TeamLabels(team=team, features=np.empty((len(team), 0)))


def _teams(rows: list[tuple[int, int, int, str | None]]) -> pd.DataFrame:
    """Rows ``(frame, team, gt track id, gt side)`` of a team table."""
    table = _boxes([(f, 1) for f, *_ in rows])
    return table.assign(
        team=np.array([r[1] for r in rows], dtype=np.int64),
        gt_track_id=np.array([r[2] for r in rows], dtype=np.int64),
        gt_side=pd.array([r[3] for r in rows], dtype="string"),
    )[TEAM_COLUMNS]


def test_the_assigner_sees_the_tracked_boxes_only_and_untracked_get_none() -> None:
    rows = _boxes([(1, 3), (1, -1), (2, 4), (2, 3)])
    assigner = _ByParity()
    team = assign_window_teams(rows, assigner, {})
    assert team.tolist() == [1, -1, 0, 1]
    assert team.dtype == np.int64
    assert assigner.seen is not None
    assert assigner.seen.track_id.tolist() == [3, 4, 3]
    assert assigner.seen.detections.frame_idx.tolist() == [1, 2, 2]
    assert assigner.seen.detections.bbox_xyxy_px[0].tolist() == [150.0, 0.0, 190.0, 100.0]


def test_a_window_without_a_track_gets_no_team() -> None:
    assigner = _ByParity()
    assert assign_window_teams(_boxes([(1, -1)]), assigner, {}).tolist() == [-1]
    assert assigner.seen is None


def test_each_box_takes_the_side_of_the_ground_truth_box_it_is_paired_with() -> None:
    rows = _boxes([(1, 3), (1, 4), (1, -1), (2, 3)])
    pairs = pd.DataFrame(
        [("SNGS-001", 1, 3, 20, 0.8), ("SNGS-001", 1, 4, 21, 0.7), ("SNGS-001", 2, 3, 22, 0.6)],
        columns=PAIR_COLUMNS,
    )
    gt = {
        1: [GtBox(20, "player", 0, 0, 1, 1, "left"), GtBox(21, "goalkeeper", 0, 0, 1, 1, None)],
        2: [GtBox(22, "player", 0, 0, 1, 1, "right")],
    }
    ids, sides = paired_sides(rows, pairs, gt)
    assert ids.tolist() == [20, 21, -1, 22]
    assert sides == ["left", None, None, "right"]


def test_each_cluster_goes_to_its_majority_side_and_purity_counts_against_it() -> None:
    table = _teams(
        [
            (1, 0, 1, "left"),
            (1, 0, 2, "left"),
            (1, 0, 3, "right"),
            (1, 1, 4, "right"),
            (2, 1, 5, "right"),
            (2, -1, 6, "left"),  # no team: not counted
            (2, 1, -1, None),  # no pair: not counted
        ]
    )
    assert cluster_sides(table) == {0: "left", 1: "right"}
    scores = team_purity(table)
    assert scores["n"] == 5
    assert scores["purity"] == pytest.approx(4 / 5)
    assert scores["lift"] == pytest.approx(4 / 5 - 3 / 5)


def test_a_tied_cluster_goes_to_the_side_that_sorts_first() -> None:
    table = _teams([(1, 0, 1, "right"), (1, 0, 2, "left")])
    assert cluster_sides(table) == {0: "left"}


def test_purity_of_a_clip_without_a_scored_box_is_empty() -> None:
    scores = team_purity(_teams([(1, -1, 1, "left")]))
    assert scores["n"] == 0
    assert np.isnan(scores["purity"]) and np.isnan(scores["lift"])


def test_the_touching_players_box_is_right_if_its_cluster_maps_to_his_side() -> None:
    table = _teams(
        [
            (10, 0, 1, "left"),
            (10, 0, 2, "left"),
            (10, 1, 3, "right"),
            (20, 0, 3, "right"),  # player 3 in the wrong cluster on frame 20
            (30, -1, 4, "right"),
            (40, 1, 5, None),
        ]
    )

    def touch(frame: int, player: int | None) -> TouchLabel:
        return TouchLabel("valid", "SNGS-001", frame, player, 0.0, 0.0, "foot")

    touches = [
        touch(10, 1),
        touch(20, 3),
        touch(25, None),
        touch(30, 4),
        touch(40, 5),
        touch(50, 6),
    ]
    assert touch_teams(table, touches) == [
        {"kick": True, "status": "scored", "right": True},
        {"kick": False, "status": "scored", "right": False},
        {"kick": False, "status": "no team", "right": False},
        {"kick": False, "status": "no side", "right": False},
        {"kick": False, "status": "no box", "right": False},
    ]


def test_the_config_takes_the_team_section_of_pipeline_team_colour_unchanged() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "touch_soccana_window_teams.yaml").read_text())
    cfg = WindowTeamsRunConfig.from_dict("touch_soccana_window_teams", raw)
    a2 = yaml.safe_load((REPO_ROOT / "configs" / "pipeline_team_colour.yaml").read_text())
    assert raw["window_teams"]["team"] == a2["team"]
    assert cfg.team == EmbeddingTeamConfig.from_dict(a2["team"])
    assert cfg.boxes == Path("outputs/touch_soccana_player_boxes/player_boxes.parquet")
    assert not cfg.output.is_relative_to("data")


def test_the_config_takes_no_other_team_method() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "touch_soccana_window_teams.yaml").read_text())
    raw["window_teams"]["team"] = {"method": "hsv_kmeans"}
    with pytest.raises(ValueError, match="embedding_kmeans"):
        WindowTeamsRunConfig.from_dict("x", raw)
