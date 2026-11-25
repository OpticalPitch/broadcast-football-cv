"""The ND chain (Project 2 plan, ND step B): each config is its NB, NC or L1 pose round 2
original with the boxes, ball track, resting ball and outputs moved, and nothing else."""

from pathlib import Path

import pytest
import yaml
from nd_chain import CHAIN, FOURTH

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())


@pytest.mark.parametrize("config", sorted(CHAIN))
def test_an_nd_config_is_its_original_with_the_paths_moved(config: str) -> None:
    original, moves = CHAIN[config]
    text = (REPO_ROOT / "configs" / f"{original}.yaml").read_text()
    for old, new in moves:
        text = text.replace(old, new)
    assert _load(config) == yaml.safe_load(text)


@pytest.mark.parametrize("config", sorted(CHAIN))
def test_an_nd_config_reads_no_soccana_table_and_writes_only_its_own(config: str) -> None:
    text = (REPO_ROOT / "configs" / f"{config}.yaml").read_text()
    body = "\n".join(line.split("#")[0] for line in text.splitlines())
    for soccana in (
        "nb_player_boxes",
        "b3_ball_track_stab",
        "a2_ball_fallback",
        "data/cache/b3_ball_boxes",
        "nc_window_teams",
    ):
        assert soccana not in body, soccana
    for other in ("nb_pose", "nb_touch", "nb_attr", "nb_rfkp", "nc_first", "nc_pass", "nc_press"):
        assert f"outputs/{other}" not in body, other
    # Shared inputs without boxes in them are kept.
    assert "outputs/nc_window_calib/" in body or "window_homographies" not in body
    outputs = [v for v in _flat(_load(config).get("outputs", {})) if isinstance(v, str)]
    assert outputs and all(Path(v).parts[1] == config for v in outputs), outputs


def _flat(d: dict) -> list:
    return [x for v in d.values() for x in (_flat(v) if isinstance(v, dict) else [v])]


def test_the_rfkp_arm_differs_from_the_body7_arm_in_the_pose_model_only() -> None:
    body7, rfkp = _load("nd_pose_track"), _load("nd_rfkp_pose_track")
    assert rfkp["pose"]["backend"] == "rfdetr_keypoint"
    for cfg in (body7, rfkp):
        del cfg["pose"], cfg["outputs"]
    assert body7 == rfkp
    for stage in ("touch_track", "touch_track_kick", "attr_track", "first_contact"):
        text = (REPO_ROOT / "configs" / f"nd_{stage}.yaml").read_text()
        text = text.replace("outputs/nd_", "outputs/nd_rfkp_").replace(
            "outputs/nd_rfkp_window_teams/", "outputs/nd_window_teams/"
        )
        text = text.replace("outputs/nd_rfkp_player_boxes/", "outputs/nd_player_boxes/")
        text = text.replace("outputs/nd_rfkp_ball_track/", "outputs/nd_ball_track/")
        assert yaml.safe_load(text) == _load(f"nd_rfkp_{stage}"), stage


def test_the_kick_reads_the_nd_ball_cache_and_the_rfdetr_resting_ball() -> None:
    for arm in ("nd", "nd_rfkp"):
        paths = _load(f"{arm}_touch_track_kick")["paths"]
        assert paths["ball_track_config"] == "configs/nd_ball_track.yaml"
        assert paths["ball_positions"] == "outputs/l1_rfdetr_medium_a6/ball_positions.parquet"


@pytest.mark.parametrize("config", sorted(FOURTH))
def test_a_fourth_arm_config_is_its_nd_config_with_the_soccana_ball(config: str) -> None:
    original, moves = FOURTH[config]
    text = (REPO_ROOT / "configs" / f"{original}.yaml").read_text()
    for old, new in moves:
        text = text.replace(old, new)
    assert _load(config) == yaml.safe_load(text)
    body = "\n".join(line.split("#")[0] for line in text.splitlines())
    assert "nd_ball_track" not in body
    for nb in ("nb_player_boxes", "a2_ball_fallback", "nc_window_teams"):
        assert nb not in body, nb
    for nd_stage in ("pose_track", "touch_track", "attr_track"):
        assert f"outputs/nd_{nd_stage}" not in body and f"outputs/nd_rfkp_{nd_stage}" not in body
    outputs = [v for v in _flat(_load(config).get("outputs", {})) if isinstance(v, str)]
    assert outputs and all(Path(v).parts[1] == config for v in outputs), outputs


def test_the_fourth_arm_reads_the_reference_ball_and_the_nd_boxes() -> None:
    for arm in ("ndt", "ndt_rfkp"):
        assert _load(f"{arm}_pose_track")["paths"]["ball_track"] == (
            "outputs/b3_ball_track_stab/ball_track.parquet"
        )
        assert _load(f"{arm}_pose_track")["pipeline_boxes"]["table"] == (
            "outputs/nd_player_boxes/player_boxes.parquet"
        )
        paths = _load(f"{arm}_touch_track_kick")["paths"]
        assert paths["ball_track_config"] == "configs/b3_ball_track_stab.yaml"
        assert paths["ball_positions"] == "outputs/l1_rfdetr_medium_a6/ball_positions.parquet"
