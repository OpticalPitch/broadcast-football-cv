"""The thread count of the detector (owner decision 2026-11-21, Project 1 plan, Step 0)."""

import pytest
import torch
import ultralytics.utils.torch_utils as yolo_torch_utils
from conftest import REPO_ROOT

from bfcv import pipeline
from bfcv.detection import pin_ultralytics_threads
from bfcv.determinism import set_num_threads
from bfcv.pipeline import PipelineConfig, build_stages, load_config


def _other_than_default() -> int:
    """A thread count that is not Ultralytics' default, so a reset would show."""
    return 3 if yolo_torch_utils.NUM_THREADS != 3 else 2


def test_set_num_threads_sets_torch() -> None:
    set_num_threads(2)
    assert torch.get_num_threads() == 2
    with pytest.raises(ValueError, match="at least 1"):
        set_num_threads(0)


def test_torch_alone_is_undone_by_ultralytics() -> None:
    """Why the adapter overrides NUM_THREADS: select_device resets torch's count."""
    n = _other_than_default()
    torch.set_num_threads(n)
    yolo_torch_utils.select_device("cpu", verbose=False)
    assert torch.get_num_threads() == yolo_torch_utils.NUM_THREADS != n


def test_pin_survives_ultralytics_select_device() -> None:
    n = _other_than_default()
    pin_ultralytics_threads(n)
    yolo_torch_utils.select_device("cpu", verbose=False)
    assert torch.get_num_threads() == n


def test_config_reads_num_threads() -> None:
    raw = load_config(REPO_ROOT / "configs" / "thesis_baseline.yaml")
    assert raw.num_threads == 8
    import yaml

    d = yaml.safe_load((REPO_ROOT / "configs" / "thesis_baseline.yaml").read_text())
    del d["num_threads"]
    assert PipelineConfig.from_dict("x", d).num_threads is None


@pytest.mark.parametrize("num_threads", [None, 3])
def test_build_stages_pins_the_ultralytics_path(
    monkeypatch: pytest.MonkeyPatch, num_threads: int | None
) -> None:
    pinned: list[int] = []
    monkeypatch.setattr(pipeline, "pin_ultralytics_threads", pinned.append)

    class Stop(Exception):
        pass

    def stop(*args: object, **kwargs: object) -> None:
        raise Stop

    monkeypatch.setattr(pipeline, "resolve_weights", stop)
    cfg = load_config(REPO_ROOT / "configs" / "thesis_baseline.yaml")
    import dataclasses

    with pytest.raises(Stop):  # pinned before any weights are touched
        build_stages(dataclasses.replace(cfg, num_threads=num_threads), REPO_ROOT)
    assert pinned == ([] if num_threads is None else [num_threads])
