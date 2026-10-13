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
