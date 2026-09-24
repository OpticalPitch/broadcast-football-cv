from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = REPO_ROOT / "data" / "golden"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip golden regression tests when the golden outputs are not available (e.g. CI)."""
    if GOLDEN_DIR.is_dir():
        return
    skip = pytest.mark.skip(reason=f"{GOLDEN_DIR.relative_to(REPO_ROOT)} is missing")
    for item in items:
        if item.get_closest_marker("golden"):
            item.add_marker(skip)
