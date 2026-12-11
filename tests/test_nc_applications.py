"""The applications on the pipeline's inputs (NC3): boxes with teams, the label bridge
for the reference, and the configs, which are their L0 originals with the inputs moved."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv.touch.config import (
    AppBoxes,
    FirstContactRunConfig,
    PassReceptionRunConfig,
    PressureRunConfig,
    WindowHomographies,
)
from bfcv.touch.player_boxes import NO_PIPELINE_BOX, PLAYER_BOX_COLUMNS
from bfcv.touch.window_teams import TEAM_COLUMNS, team_boxes_by_frame, to_pipeline_ids

REPO_ROOT = Path(__file__).resolve().parents[1]
TEAMS = "outputs/touch_soccana_window_teams/player_teams.parquet"
KEY_FRAMES = "outputs/touch_soccana_window_calib/homographies.parquet"
MOTION = "outputs/touch_camera_motion/camera_motion.parquet"


def _table(rows: list[tuple[int, int, int, int, str | None]]) -> pd.DataFrame:
    """Rows ``(frame, track id, team, gt track id, gt side)`` of a team table."""
    t = pd.DataFrame(rows, columns=["frame_idx", "track_id", "team", "gt_track_id", "gt_side"])
    t = t.astype({c: "int64" for c in ["frame_idx", "track_id", "team", "gt_track_id"]})
    t = t.assign(
        split="valid",
        clip_id="SNGS-001",
        action_class="Corner",
        x1_px=t["track_id"] * 50.0,
        y1_px=0.0,
        x2_px=t["track_id"] * 50.0 + 40.0,
        y2_px=100.0,
        conf=0.9,
        gt_side=pd.array(t["gt_side"], dtype="string"),
    )
    assert set(PLAYER_BOX_COLUMNS) <= set(t.columns)
    return t[TEAM_COLUMNS]


def test_boxes_carry_the_cluster_or_the_paired_side_as_their_team() -> None:
    table = _table(
        [
            (1, 3, 0, 20, "left"),
            (1, 4, 1, -1, None),
            (1, -1, -1, 21, "right"),
            (2, 3, -1, 22, "right"),
        ]
    )
    clusters = team_boxes_by_frame(table, "team")
    assert [(b.track_id, b.team) for b in clusters[1]] == [(3, "0"), (4, "1")]
    assert [(b.track_id, b.team) for b in clusters[2]] == [(3, None)]
    assert clusters[1][0].x1_px == 150.0 and clusters[1][0].y2_px == 100.0
    sides = team_boxes_by_frame(table, "gt_side")
    assert [(b.track_id, b.team) for b in sides[1]] == [(3, "left"), (4, None)]
    assert [(b.track_id, b.team) for b in sides[2]] == [(3, "right")]
    with pytest.raises(ValueError, match="team_column"):
        team_boxes_by_frame(table, "side")


def test_the_reference_names_each_labelled_player_by_his_paired_pipeline_box() -> None:
    table = _table([(10, 3, 0, 20, "left"), (12, 4, 1, 21, "left"), (12, 3, 0, 22, "right")])
    reference = pd.DataFrame(
        {
            "clip_id": "SNGS-001",
            "pass_frame": [10, 10],
            "reception_frame": [12, 12],
            "passer_id": [20, 20],
            "receiver_id": [21, 23],
            "opponent_id": pd.array([22, None], dtype="Int64"),
        }
    )
    named = to_pipeline_ids(
        reference,
        table,
        {
            "passer_id": "pass_frame",
            "receiver_id": "reception_frame",
            "opponent_id": "reception_frame",
        },
    )
    assert named["passer_id"].tolist() == [3, 3]
    assert named["receiver_id"].tolist() == [4, NO_PIPELINE_BOX]  # player 23 has no box
    assert named["opponent_id"].tolist() == [3, pd.NA]
    assert named["passer_id"].dtype == np.int64 and str(named["opponent_id"].dtype) == "Int64"
    assert reference["passer_id"].tolist() == [20, 20]  # the input is left alone


def test_a_player_is_bridged_only_on_his_own_frame() -> None:
    table = _table([(10, 3, 0, 20, "left")])
    reference = pd.DataFrame(
        {"contact_frame": pd.array([11], dtype="Int64"), "track_id": pd.array([20], dtype="Int64")}
    )
    named = to_pipeline_ids(reference, table, {"track_id": "contact_frame"})
    assert named["track_id"].tolist() == [NO_PIPELINE_BOX]


def _load(name: str) -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())


def _boxes(column: str) -> dict:
    return {"table": TEAMS, "team_column": column}


def _l1(original: str, app: str) -> dict:
    """The L0 config on the touches of the chain without ground-truth boxes, the label
    teams on the pipeline boxes, outputs moved."""
    text = (REPO_ROOT / "configs" / f"{original}.yaml").read_text()
    text = text.replace(
        "outputs/touch_attr_trackball_stacked/", "outputs/touch_soccana_attr_trackball/"
    )
    text = text.replace(f"outputs/{original}/", f"outputs/{app}_level1/")
    text = text.replace(
        "outputs/touch_app_pass_reception_trackball_stacked/",
        "outputs/touch_soccana_app_pass_reception_level1/",
    )
    expected = yaml.safe_load(text)
    expected["pipeline_boxes"] = _boxes("gt_side")
    return expected


@pytest.mark.parametrize(
    ("original", "app"),
    [
        ("touch_app_first_contact_trackball_stacked", "touch_soccana_app_first_contact"),
        ("touch_app_pass_reception_trackball_stacked", "touch_soccana_app_pass_reception"),
        ("touch_app_pressure_trackball_stacked", "touch_soccana_app_pressure"),
    ],
)
def test_an_l1_config_is_its_l0_config_on_the_pipeline_boxes(original: str, app: str) -> None:
    assert _load(f"{app}_level1") == _l1(original, app)


def test_the_l2_configs_change_the_teams_and_the_homography_only() -> None:
    window = {"window_homographies": KEY_FRAMES, "camera_motion": MOTION}

    fc = _l1("touch_app_first_contact_trackball_stacked", "touch_soccana_app_first_contact")
    fc = yaml.safe_load(
        yaml.safe_dump(fc).replace(
            "touch_soccana_app_first_contact_level1", "touch_soccana_app_first_contact"
        )
    )
    fc["pipeline_boxes"] = _boxes("team")
    for key in ("homographies", "lead_in_motion", "camera_motion"):
        del fc["paths"][key]
    fc["paths"] |= window
    fc["first_contact"] = {"homography": "window"}
    assert _load("touch_soccana_app_first_contact") == fc

    pr = _l1("touch_app_pass_reception_trackball_stacked", "touch_soccana_app_pass_reception")
    pr = yaml.safe_load(
        yaml.safe_dump(pr).replace(
            "touch_soccana_app_pass_reception_level1", "touch_soccana_app_pass_reception"
        )
    )
    pr["pipeline_boxes"] = _boxes("team")
    pr["paths"] |= window
    pr["pass_reception"]["homography"] = "window"
    assert _load("touch_soccana_app_pass_reception") == pr

    pp = _l1("touch_app_pressure_trackball_stacked", "touch_soccana_app_pressure")
    pp = yaml.safe_load(yaml.safe_dump(pp).replace("_level1/", "/"))
    pp["pipeline_boxes"] = _boxes("team")
    pp["paths"] |= window
    pp["pressure"]["homography"] = "window"
    assert _load("touch_soccana_app_pressure") == pp


def test_the_configs_load_with_their_inputs() -> None:
    teams = AppBoxes(Path(TEAMS), "team")
    window = WindowHomographies(Path(KEY_FRAMES), Path(MOTION))
    fc = FirstContactRunConfig.from_dict(
        "touch_soccana_app_first_contact", _load("touch_soccana_app_first_contact")
    )
    assert (fc.homography, fc.pipeline_boxes, fc.window) == ("window", teams, window)
    assert fc.homographies is None and fc.camera_motion is None
    fc1 = FirstContactRunConfig.from_dict(
        "touch_soccana_app_first_contact_level1", _load("touch_soccana_app_first_contact_level1")
    )
    assert fc1.homography == "carried" and fc1.window is None
    assert fc1.pipeline_boxes == AppBoxes(Path(TEAMS), "gt_side")
    pr = PassReceptionRunConfig.from_dict(
        "touch_soccana_app_pass_reception", _load("touch_soccana_app_pass_reception")
    )
    assert (pr.pipeline_boxes, pr.window) == (teams, window)
    pp = PressureRunConfig.from_dict(
        "touch_soccana_app_pressure", _load("touch_soccana_app_pressure")
    )
    assert (pp.pipeline_boxes, pp.window) == (teams, window)
    l0 = PressureRunConfig.from_dict("x", _load("touch_app_pressure_trackball_stacked"))
    assert l0.pipeline_boxes is None and l0.window is None


def test_a_window_homography_needs_its_table_and_nothing_else_takes_one() -> None:
    raw = _load("touch_soccana_app_pass_reception")
    del raw["paths"]["window_homographies"]
    with pytest.raises(ValueError, match="window_homographies"):
        PassReceptionRunConfig.from_dict("x", raw)
    raw = _load("touch_soccana_app_pass_reception_level1")
    raw["paths"]["window_homographies"] = KEY_FRAMES
    with pytest.raises(ValueError, match="window_homographies"):
        PassReceptionRunConfig.from_dict("x", raw)
    raw = _load("touch_soccana_app_first_contact")
    raw["pipeline_boxes"]["team_column"] = "side"
    with pytest.raises(ValueError, match="team_column"):
        FirstContactRunConfig.from_dict("x", raw)
