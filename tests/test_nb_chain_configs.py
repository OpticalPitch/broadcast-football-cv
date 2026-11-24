"""The chain configs on the pipeline player boxes (NB) are their originals with the paths
moved and the box source added."""

import json
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
with open(Path(__file__).with_name("nb_chain.json")) as _f:
    CHAIN: dict[str, list] = json.load(_f)
BOXES = {"table": "outputs/nb_player_boxes/player_boxes.parquet", "label_min_iou": 0.5}


@pytest.mark.parametrize("original", sorted(CHAIN))
def test_an_nb_config_is_its_original_on_the_pipeline_boxes(original: str) -> None:
    rerun, moved = CHAIN[original]
    text = (REPO_ROOT / "configs" / f"{original}.yaml").read_text()
    for old, new in moved:
        assert old in text
        text = text.replace(old, new)
    expected = yaml.safe_load(text)
    assert "pipeline_boxes" not in expected
    expected["pipeline_boxes"] = BOXES
    assert yaml.safe_load((REPO_ROOT / "configs" / f"{rerun}.yaml").read_text()) == expected


def test_the_chain_reads_only_its_own_tables_and_the_shared_ball_inputs() -> None:
    reruns = {rerun for rerun, _ in CHAIN.values()}
    originals = set(CHAIN) | {"b5_pose_gt_k5", "b5_pose_track_k5"}
    for rerun in reruns:
        text = (REPO_ROOT / "configs" / f"{rerun}.yaml").read_text()
        body = "\n".join(line.split("#")[0] for line in text.splitlines())
        for original in originals:
            assert f"outputs/{original}/" not in body, (rerun, original)


@pytest.mark.parametrize("ball", ["gt", "track"])
def test_the_looser_bridge_changes_the_iou_and_the_outputs_only(ball: str) -> None:
    text = (REPO_ROOT / "configs" / f"nb_attr_{ball}.yaml").read_text()
    expected = yaml.safe_load(
        text.replace(f"outputs/nb_attr_{ball}/", f"outputs/nb_attr_{ball}_iou03/")
    )
    expected["pipeline_boxes"]["label_min_iou"] = 0.3
    loose = yaml.safe_load((REPO_ROOT / "configs" / f"nb_attr_{ball}_iou03.yaml").read_text())
    assert loose == expected


TILE_CHAIN = {
    "gt": ["pose_gt", "touch_gt", "attr_gt"],
    "track": ["pose_track", "touch_track", "touch_track_kick", "attr_track"],
}


@pytest.mark.parametrize("step", ["tile", "tilelink"])
@pytest.mark.parametrize(
    ("ball", "stage"), [(ball, stage) for ball, stages in TILE_CHAIN.items() for stage in stages]
)
def test_a_tile_config_is_its_nb_config_on_the_tile_box_table(
    step: str, ball: str, stage: str
) -> None:
    text = (REPO_ROOT / "configs" / f"nb_{stage}.yaml").read_text()
    for other in (s for stages in TILE_CHAIN.values() for s in stages):
        text = text.replace(f"outputs/nb_{other}/", f"outputs/nb_{step}_{other}/")
    expected = yaml.safe_load(text)
    expected["pipeline_boxes"]["table"] = f"outputs/nb_{step}_boxes_{ball}/player_boxes.parquet"
    tile = (REPO_ROOT / "configs" / f"nb_{step}_{stage}.yaml").read_text()
    assert yaml.safe_load(tile) == expected
    body = "\n".join(line.split("#")[0] for line in tile.splitlines())
    assert "outputs/nb_player_boxes/" not in body
    for other in (s for stages in TILE_CHAIN.values() for s in stages):
        assert f"outputs/nb_{other}/" not in body, other


MIX = {
    "nb_mix_touch_track_kick": (
        "nb_touch_track_kick",
        [
            (
                "outputs/nb_touch_track/touches.parquet",
                "outputs/nb_tile_touch_track/touches.parquet",
            ),
            ("outputs/nb_touch_track_kick/", "outputs/nb_mix_touch_track_kick/"),
        ],
    ),
    "nb_mix_attr_track": (
        "nb_attr_track",
        [
            ("outputs/nb_touch_track_kick/", "outputs/nb_mix_touch_track_kick/"),
            ("outputs/nb_attr_track/", "outputs/nb_mix_attr_track/"),
        ],
    ),
    "nb_mix_attr_gt": (
        "nb_attr_gt",
        [
            ("outputs/nb_touch_gt/touches.parquet", "outputs/nb_tile_touch_gt/touches.parquet"),
            ("outputs/nb_attr_gt/", "outputs/nb_mix_attr_gt/"),
        ],
    ),
}


@pytest.mark.parametrize("mix", sorted(MIX))
def test_a_mix_config_takes_the_tile_touches_and_keeps_the_tracker_boxes(mix: str) -> None:
    original, moved = MIX[mix]
    text = (REPO_ROOT / "configs" / f"{original}.yaml").read_text()
    for old, new in moved:
        assert old in text
        text = text.replace(old, new)
    config = yaml.safe_load((REPO_ROOT / "configs" / f"{mix}.yaml").read_text())
    assert config == yaml.safe_load(text)
    assert config["pipeline_boxes"] == BOXES


# L1 pose round: each no-pose config is its nb config without the pose table, with the
# feature groups that read no pose, and with its own and its inputs' outputs moved.
NOPOSE = {
    "touch_track": ["touch_track"],
    "touch_gt": ["touch_gt"],
    "touch_track_kick": ["touch_track", "touch_track_kick"],
    "attr_track": ["touch_track_kick", "attr_track"],
    "attr_gt": ["touch_gt", "attr_gt"],
}


@pytest.mark.parametrize("stage", sorted(NOPOSE))
def test_a_nopose_config_is_its_nb_config_without_the_pose(stage: str) -> None:
    text = (REPO_ROOT / "configs" / f"nb_{stage}.yaml").read_text()
    for moved in NOPOSE[stage]:
        assert f"outputs/nb_{moved}/" in text
        text = text.replace(f"outputs/nb_{moved}/", f"outputs/nb_nopose_{moved}/")
    expected = yaml.safe_load(text)
    expected["paths"].pop("pose", None)
    if "classifier" in expected:
        assert expected["classifier"]["feature_groups"] == ["trajectory", "proximity"]
        expected["classifier"]["feature_groups"] = ["trajectory", "box"]
    if "attribution" in expected:
        assert "feature_groups" not in expected["attribution"]
        expected["attribution"]["feature_groups"] = ["box", "size", "motion"]
    nopose = yaml.safe_load((REPO_ROOT / "configs" / f"nb_nopose_{stage}.yaml").read_text())
    assert nopose == expected
    assert "pose" not in nopose["paths"]


# L1 pose round 2: each arm's pose configs are the nb pose configs with only the pose model
# swapped, and its chain configs the nb ones with only the paths moved.
ROUND2_ARMS = ("mppose", "rfkp", "b7coco")
POSE_MODEL_KEYS = {"model_url", "sha256", "input_size", "device"}


@pytest.mark.parametrize("ball", ["track", "gt"])
@pytest.mark.parametrize("arm", ROUND2_ARMS)
def test_a_round2_pose_config_is_its_nb_pose_config_with_another_model(arm: str, ball: str) -> None:
    def load(name: str) -> dict:
        return yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())

    original, config = load(f"nb_pose_{ball}"), load(f"nb_{arm}_pose_{ball}")
    assert config["outputs"] == {"pose": f"outputs/nb_{arm}_pose_{ball}/pose.parquet"}
    shared = set(original["pose"]) - POSE_MODEL_KEYS
    assert {k: config["pose"][k] for k in shared} == {k: original["pose"][k] for k in shared}
    assert not POSE_MODEL_KEYS & set(config["pose"]) - {"sha256", "device"}
    assert (
        config["pose"]["backend"]
        == {
            "mppose": "mediapipe",
            "rfkp": "rfdetr_keypoint",
            "b7coco": "table",
        }[arm]
    )
    for key in ("pose", "outputs"):
        del original[key], config[key]
    assert config == original


@pytest.mark.parametrize("stage", sorted(NOPOSE))
@pytest.mark.parametrize("arm", ROUND2_ARMS)
def test_a_round2_chain_config_is_its_nb_config_on_the_arm_poses(arm: str, stage: str) -> None:
    text = (REPO_ROOT / "configs" / f"nb_{stage}.yaml").read_text()
    for ball in ("track", "gt"):
        text = text.replace(f"outputs/nb_pose_{ball}/", f"outputs/nb_{arm}_pose_{ball}/")
    for moved in NOPOSE[stage]:
        text = text.replace(f"outputs/nb_{moved}/", f"outputs/nb_{arm}_{moved}/")
    config = (REPO_ROOT / "configs" / f"nb_{arm}_{stage}.yaml").read_text()
    assert yaml.safe_load(config) == yaml.safe_load(text)
    body = "\n".join(line.split("#")[0] for line in config.splitlines())
    for other in ("pose_track", "pose_gt", *NOPOSE[stage]):
        assert f"outputs/nb_{other}/" not in body, other
