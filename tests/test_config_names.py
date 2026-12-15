"""Config names: every config is in the rename map and starts with a documented prefix."""

import csv
import importlib.util
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "rename_outputs", REPO_ROOT / "tools" / "rename_outputs.py"
)
assert _spec is not None and _spec.loader is not None
tool = importlib.util.module_from_spec(_spec)
sys.modules["rename_outputs"] = tool
_spec.loader.exec_module(tool)

MAP = REPO_ROOT / "docs" / "config-names.csv"


def _rows() -> list[dict[str, str]]:
    with open(MAP, newline="") as f:
        return list(csv.DictReader(f))


def _configs() -> set[str]:
    return {p.stem for p in (REPO_ROOT / "configs").glob("*.yaml")}


def _prefixes() -> list[str]:
    """The prefixes of the table in configs/README.md, e.g. ``engine_`` or ``thesis_baseline``."""
    text = (REPO_ROOT / "configs" / "README.md").read_text()
    table = text.split("## Prefixes", 1)[1].split("###", 1)[0]
    return re.findall(r"^\| `([a-z0-9_]+)` \|", table, re.M)


def test_the_map_names_every_config_once() -> None:
    rows = _rows()
    new = [r["new_name"] for r in rows]
    assert len(new) == len(set(new))
    assert len({r["old_name"] for r in rows}) == len(rows)
    assert set(new) == _configs()


def test_no_config_keeps_a_renamed_name() -> None:
    renamed = {r["old_name"] for r in _rows() if r["old_name"] != r["new_name"]}
    assert not renamed & _configs()


def test_every_config_starts_with_a_documented_prefix() -> None:
    prefixes = tuple(_prefixes())
    assert "engine_" in prefixes and "thesis_baseline" in prefixes
    assert sorted(c for c in _configs() if not c.startswith(prefixes)) == []


def test_the_outputs_tool_moves_old_folders_and_refuses_clashes(tmp_path: Path) -> None:
    names = tool.load_map(MAP)
    old_a, old_b = sorted(names)[:2]
    for folder in (old_a, old_b, names[old_b], "eval", "not_a_config"):
        (tmp_path / folder).mkdir()
    moves, clashes = tool.plan(tmp_path, names)
    assert moves == [(tmp_path / old_a, tmp_path / names[old_a])]
    assert clashes == [f"{old_b} -> {names[old_b]}: both exist, left as they are"]
