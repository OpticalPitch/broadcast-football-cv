from collections.abc import Iterator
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


@pytest.fixture(autouse=True)
def _restore_thread_count() -> Iterator[None]:
    """Configs pin ``num_threads`` (2026-11-21), and a pin is process-wide: restore
    torch's count and Ultralytics' ``NUM_THREADS`` after every test."""
    import torch
    import ultralytics.utils.torch_utils as yolo_torch_utils

    torch_threads, yolo_threads = torch.get_num_threads(), yolo_torch_utils.NUM_THREADS
    yield
    torch.set_num_threads(torch_threads)
    yolo_torch_utils.NUM_THREADS = yolo_threads
