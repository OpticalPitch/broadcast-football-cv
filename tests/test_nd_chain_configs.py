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
        "touch_soccana_player_boxes",
        "touch_ball_track_stab",
        "pipeline_ball_click_fallback",
        "data/cache/b3_ball_boxes",
        "touch_soccana_window_teams",
    ):
        assert soccana not in body, soccana
    for other in (
        "touch_soccana_pose",
        "touch_soccana_classifier",
        "touch_soccana_attr",
        "touch_soccana_rfkpose",
        "touch_soccana_app",
    ):
        assert f"outputs/{other}" not in body, other
    # Shared inputs without boxes in them are kept.
    assert "outputs/touch_soccana_window_calib/" in body or "window_homographies" not in body
    outputs = [v for v in _flat(_load(config).get("outputs", {})) if isinstance(v, str)]
    assert outputs and all(Path(v).parts[1] == config for v in outputs), outputs


def _flat(d: dict) -> list:
    return [x for v in d.values() for x in (_flat(v) if isinstance(v, dict) else [v])]


def test_the_rfkp_arm_differs_from_the_body7_arm_in_the_pose_model_only() -> None:
    body7, rfkp = _load("touch_rfdetr_pose_trackball"), _load("touch_rfdetr_rfkpose_pose_trackball")
    assert rfkp["pose"]["backend"] == "rfdetr_keypoint"
    for cfg in (body7, rfkp):
        del cfg["pose"], cfg["outputs"]
    assert body7 == rfkp
    stages = (
        "classifier_trackball",
        "classifier_trackball_kick",
        "attr_trackball",
        "app_first_contact",
    )
    for stage in stages:
        text = (REPO_ROOT / "configs" / f"touch_rfdetr_{stage}.yaml").read_text()
        text = text.replace("outputs/touch_rfdetr_", "outputs/touch_rfdetr_rfkpose_")
        for shared in ("window_teams", "player_boxes", "ball_track"):
            text = text.replace(
                f"outputs/touch_rfdetr_rfkpose_{shared}/", f"outputs/touch_rfdetr_{shared}/"
            )
        assert yaml.safe_load(text) == _load(f"touch_rfdetr_rfkpose_{stage}"), stage


def test_the_kick_reads_the_nd_ball_cache_and_the_rfdetr_resting_ball() -> None:
    for arm in ("touch_rfdetr", "touch_rfdetr_rfkpose"):
        paths = _load(f"{arm}_classifier_trackball_kick")["paths"]
        assert paths["ball_track_config"] == "configs/touch_rfdetr_ball_track.yaml"
        assert paths["ball_positions"] == "outputs/pipeline_rfdetr_s2/ball_positions.parquet"


@pytest.mark.parametrize("config", sorted(FOURTH))
def test_a_fourth_arm_config_is_its_nd_config_with_the_soccana_ball(config: str) -> None:
    original, moves = FOURTH[config]
    text = (REPO_ROOT / "configs" / f"{original}.yaml").read_text()
    for old, new in moves:
        text = text.replace(old, new)
    assert _load(config) == yaml.safe_load(text)
    body = "\n".join(line.split("#")[0] for line in text.splitlines())
    assert "touch_rfdetr_ball_track" not in body
    for nb in (
        "touch_soccana_player_boxes",
        "pipeline_ball_click_fallback",
        "touch_soccana_window_teams",
    ):
        assert nb not in body, nb
    for nd_stage in ("pose_trackball", "classifier_trackball", "attr_trackball"):
        assert f"outputs/touch_rfdetr_{nd_stage}" not in body
        assert f"outputs/touch_rfdetr_rfkpose_{nd_stage}" not in body
    outputs = [v for v in _flat(_load(config).get("outputs", {})) if isinstance(v, str)]
    assert outputs and all(Path(v).parts[1] == config for v in outputs), outputs


def test_the_fourth_arm_reads_the_reference_ball_and_the_nd_boxes() -> None:
    for arm in ("touch_rfdetr_soccanaball", "touch_rfdetr_soccanaball_rfkpose"):
        assert _load(f"{arm}_pose_trackball")["paths"]["ball_track"] == (
            "outputs/touch_ball_track_stab/ball_track.parquet"
        )
        assert _load(f"{arm}_pose_trackball")["pipeline_boxes"]["table"] == (
            "outputs/touch_rfdetr_player_boxes/player_boxes.parquet"
        )
        paths = _load(f"{arm}_classifier_trackball_kick")["paths"]
        assert paths["ball_track_config"] == "configs/touch_ball_track_stab.yaml"
        assert paths["ball_positions"] == "outputs/pipeline_rfdetr_s2/ball_positions.parquet"
