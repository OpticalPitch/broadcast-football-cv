"""The chain configs on the stacked-tree touches differ from their originals in paths only."""

import json
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
with open(Path(__file__).with_name("stacked_chain.json")) as _f:
    CHAIN: dict[str, list] = json.load(_f)


@pytest.mark.parametrize("original", sorted(CHAIN))
def test_a_chain_config_is_its_original_with_the_paths_moved(original: str) -> None:
    rerun, moved = CHAIN[original]
    text = (REPO_ROOT / "configs" / f"{original}.yaml").read_text()
    for old, new in moved:
        assert old in text
        text = text.replace(old, new)
    assert yaml.safe_load((REPO_ROOT / "configs" / f"{rerun}.yaml").read_text()) == yaml.safe_load(
        text
    )
