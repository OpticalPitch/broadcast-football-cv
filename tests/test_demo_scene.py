"""Demo scene: config, the clip's cut of the stored tables, the frame on the pitch."""

from pathlib import Path

import numpy as np
import pandas as pd

from bfcv.demo.scene import (
    attacking_team,
    clip_story,
    demo_clips,
    frame_scene,
    load_demo_config,
    pipeline_player,
)
from bfcv.pitch_control import PitchControlConfig, PitchGrid
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.labels import TouchLabel, TouchWindow

REPO_ROOT = Path(__file__).resolve().parents[1]
PC = PitchControlConfig(
    track="test", grid_nx=12, grid_ny=8, max_speed=5.0, reaction_time=0.7, sigma=0.45
)
GRID = PitchGrid.build(PC.grid_nx, PC.grid_ny)
# One pixel is 0.1 m: the image covers the pitch.
H = np.diag([0.1, 0.1, 1.0])


def _boxes() -> dict[int, list[GtBox]]:
    return {
        10: [
            GtBox(1, "player", 90, 280, 110, 340, "left"),
            GtBox(2, "player", 890, 280, 910, 340, "right"),
            GtBox(3, "referee", 490, 280, 510, 340, None),
        ]
    }


def _tables() -> dict[str, pd.DataFrame]:
    def clips(rows: list[dict]) -> pd.DataFrame:
        return pd.DataFrame(rows)

    passes = {"pass_frame": 10, "reception_frame": 30, "passer_id": 1, "receiver_id": 4}
    return {
        "touches": clips(
            [
                {"clip_id": "SNGS-1", "frame_idx": 30, "track_id": 4},
                {"clip_id": "SNGS-1", "frame_idx": 10, "track_id": 1},
                {"clip_id": "SNGS-2", "frame_idx": 12, "track_id": 9},
            ]
        ),
        "frame_scores": clips(
            [
                {"clip_id": "SNGS-1", "frame_idx": f, "score": 0.1 * f, "threshold": 0.75}
                for f in (10, 11)
            ]
            + [{"clip_id": "SNGS-2", "frame_idx": 12, "score": 0.9, "threshold": 0.8}]
        ),
        "first_contacts": clips(
            [
                {
                    "clip_id": "SNGS-1",
                    "status": "ok",
                    "kick_frame": 10,
                    "contact_frame": 30,
                    "x_m": 40.0,
                    "y_m": 30.0,
                }
            ]
        ),
        "passes": clips([{"clip_id": "SNGS-1", **passes, "team": "left", "pc_reception": 0.9}]),
        "pressure": clips([{"clip_id": "SNGS-1", **passes, "opponent_id": 2, "opp_dist_m": 3.5}]),
        "ball_track": clips(
            [
                {"clip_id": "SNGS-1", "frame_idx": 10, "x_px": 100.0, "y_px": 300.0},
                {"clip_id": "SNGS-1", "frame_idx": 11, "x_px": np.nan, "y_px": np.nan},
            ]
        ),
    }


def _story(tables: dict[str, pd.DataFrame] | None = None):
    labels = [
        TouchLabel("train", "SNGS-1", 31, 4, 0.0, 0.0, "foot"),
        TouchLabel("train", "SNGS-1", 10, 1, 0.0, 0.0, "foot"),
    ]
    return clip_story("SNGS-1", TouchWindow("train", "SNGS-1", 5, 40), labels, tables or _tables())


def test_the_demo_config_loads() -> None:
    cfg = load_demo_config(REPO_ROOT / "configs" / "touch_demo.yaml")
    assert list(cfg.balls) == ["pipeline", "gt", "track"]
    assert cfg.balls["gt"].ball_track is None
    assert cfg.balls["gt"].pipeline is None and cfg.balls["track"].pipeline is None
    scene = cfg.balls["pipeline"].pipeline
    assert scene is not None
    assert scene.player_teams == Path("outputs/touch_soccana_window_teams/player_teams.parquet")
    assert set(scene.paths()) == {"player_teams", "window_homographies", "camera_motion"}
    assert cfg.balls["pipeline"].touches == Path(
        "outputs/touch_soccana_attr_trackball/touches.parquet"
    )
    assert "ball_track" in cfg.balls["track"].tables()
    assert "ball_track" not in cfg.balls["gt"].tables()
    assert (cfg.pitch_control.grid_nx, cfg.pitch_control.grid_ny) == (60, 40)


def test_a_variant_names_the_tables_it_lacks(tmp_path: Path) -> None:
    cfg = load_demo_config(REPO_ROOT / "configs" / "touch_demo.yaml")
    gt, pipeline = cfg.balls["gt"], cfg.balls["pipeline"]
    assert gt.missing(tmp_path) == list(gt.tables().values())
    for path in list(gt.tables().values()) + [pipeline.touches]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).touch()
    assert gt.missing(tmp_path) == []
    # The pipeline variant also needs its scene tables.
    assert pipeline.pipeline is not None
    assert pipeline.pipeline.player_teams in pipeline.missing(tmp_path)
    assert pipeline.touches not in pipeline.missing(tmp_path)


def test_clip_story_keeps_only_the_clip_in_frame_order() -> None:
    story = _story()
    assert story.touch_frames == [10, 30]
    assert [t.frame_idx for t in story.labels] == [10, 31]
    assert list(story.scores["frame_idx"]) == [10, 11]
    assert story.first_contact is not None and story.first_contact["contact_frame"] == 30
    assert story.ball_px == {10: (100.0, 300.0)}


def test_clip_story_joins_the_pressure_onto_the_pass() -> None:
    passes = _story().passes
    assert len(passes) == 1
    assert passes["opp_dist_m"].iloc[0] == 3.5 and passes["pc_reception"].iloc[0] == 0.9


def test_clip_story_without_a_ball_track_or_a_first_contact() -> None:
    tables = _tables()
    del tables["ball_track"]
    tables["first_contacts"] = tables["first_contacts"].iloc[0:0]
    story = _story(tables)
    assert story.ball_px == {} and story.first_contact is None


def test_story_lookups_by_frame() -> None:
    story = _story()
    assert story.toucher(30) == 4 and story.toucher(31) is None
    assert story.labelled_toucher(31) == 4 and story.labelled_toucher(30) is None
    assert len(story.active_passes(10)) == 1 and len(story.active_passes(30)) == 1
    assert story.active_passes(31).empty


def test_attacking_team_is_the_taker_of_the_earliest_touch() -> None:
    assert attacking_team([(30, 2), (10, 1)], _boxes()) == "left"
    assert attacking_team([(10, 7)], _boxes()) is None
    assert attacking_team([], _boxes()) is None


def test_frame_scene_puts_the_players_on_the_pitch() -> None:
    scene = frame_scene(10, _boxes(), lambda f: H, "left", GRID, PC)
    assert scene.xy_m is not None and scene.control is not None
    np.testing.assert_allclose(scene.xy_m, [[10.0, 34.0], [90.0, 34.0], [50.0, 34.0]])
    np.testing.assert_allclose(scene.position(2), [90.0, 34.0])
    assert scene.position(99) is None and scene.position(None) is None
    assert scene.control.shape == (PC.grid_ny, PC.grid_nx)
    # The attacking player stands at x = 10 m, the defender at x = 90 m.
    assert scene.control[4, 0] > 0.9 and scene.control[4, -1] < 0.1


def test_frame_scene_without_a_homography_or_an_attacking_team() -> None:
    blind = frame_scene(10, _boxes(), lambda f: None, "left", GRID, PC)
    assert blind.xy_m is None and blind.control is None and len(blind.boxes) == 3
    unknown = frame_scene(10, _boxes(), lambda f: H, None, GRID, PC)
    assert unknown.xy_m is not None and unknown.control is None
    empty = frame_scene(11, _boxes(), lambda f: H, "left", GRID, PC)
    assert empty.boxes == () and empty.xy_m is None


def test_demo_clips_come_from_the_first_contact_table() -> None:
    table = pd.DataFrame(
        [
            {"split": "valid", "clip_id": "SNGS-2", "action_class": "Corner"},
            {"split": "train", "clip_id": "SNGS-1", "action_class": "Direct free-kick"},
        ]
    )
    clips = demo_clips(table, Path("/gsr"))
    assert [c.clip_id for c in clips] == ["SNGS-1", "SNGS-2"]
    assert clips[0].clip_path == Path("/gsr/train/SNGS-1") and clips[1].action_class == "Corner"


def test_a_labelled_player_is_shown_as_the_pipeline_box_paired_with_him() -> None:
    rows = pd.DataFrame(
        {"frame_idx": [10, 10, 11], "track_id": [3, 4, 3], "gt_track_id": [20, -1, 21]}
    )
    assert pipeline_player(rows, 10, 20) == 3
    assert pipeline_player(rows, 11, 20) is None  # paired with another player there
    assert pipeline_player(rows, 10, None) is None
