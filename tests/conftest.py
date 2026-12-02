import importlib.util
from collections.abc import Iterator
from pathlib import Path

import pytest
from import_graph import is_research_test

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = REPO_ROOT / "data" / "golden"
# The `research` dependency group (Ultralytics, AGPL-3.0, and the other research-only
# packages). The product CI job runs without it: test modules that reach research code
# are then not collected, and the import firewall tests run instead.
RESEARCH_INSTALLED = importlib.util.find_spec("ultralytics") is not None
_left_out: set[str] = set()


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Leave out research test modules when the `research` group is not installed."""
    if RESEARCH_INSTALLED or collection_path.suffix != ".py":
        return None
    if not collection_path.name.startswith("test_") or collection_path.parent.name != "tests":
        return None
    if is_research_test(collection_path):
        _left_out.add(collection_path.name)
        return True
    return None


def pytest_report_header(config: pytest.Config) -> str:
    if RESEARCH_INSTALLED:
        return "research group: installed (all tests)"
    return "research group: not installed (product tests only; research modules left out)"


def pytest_terminal_summary(terminalreporter, exitstatus: int, config: pytest.Config) -> None:
    if _left_out:
        terminalreporter.write_line(
            f"research group not installed: {len(_left_out)} research test modules left out"
        )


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

    torch_threads = torch.get_num_threads()
    if not RESEARCH_INSTALLED:
        yield
        torch.set_num_threads(torch_threads)
        return
    import ultralytics.utils.torch_utils as yolo_torch_utils

    yolo_threads = yolo_torch_utils.NUM_THREADS
    yield
    torch.set_num_threads(torch_threads)
    yolo_torch_utils.NUM_THREADS = yolo_threads
