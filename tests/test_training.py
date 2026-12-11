"""A6: the fine-tuning entry point. Fake model in the fast tests, one real dry run as slow."""

import hashlib
import json
import socket
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.dataset import BOX_COLUMNS, FRAME_COLUMNS, coco_dict, dataset_checksum, frames_checksum
from bfcv.detection_rfdetr import RFDetrConfig, RFDetrDetector, load_rfdetr
from bfcv.eval.results import Revision
from bfcv.training import (
    RUN_CARD,
    TrainRefused,
    TrainRunConfig,
    check_dataset,
    fine_tune,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
A6_DATASET_SHA256 = "bedd170e48807fdb6f1ba21967336043fe82ef31de53e905ad3e27d7462ed1f7"
SHA = "fedcba9876543210fedcba9876543210fedcba98"
CLEAN = Revision(SHA, dirty=False)
CLASSES = ("player", "goalkeeper", "referee", "ball")
WEIGHTS_SHA = hashlib.sha256(b"start weights").hexdigest()


def _raw(dataset_sha256: str | None = "d" * 64) -> dict[str, Any]:
    return {
        "seed": 7,
        "device": "cpu",
        "train": {
            "dataset": "outputs/ds",
            "dataset_sha256": dataset_sha256,
            "base_weights": {"file": "rf-detr-nano.pth", "sha256": WEIGHTS_SHA},
            "out_dir": "weights/a6/run",
            "resolution": 192,
            "epochs": 1,
            "batch_size": 2,
            "grad_accum_steps": 1,
            "lr": 1.0e-4,
            "lr_encoder": 1.5e-4,
            "num_workers": 0,
            "checkpoint_interval": 1,
            "early_stopping": False,
            "early_stopping_patience": 10,
            "allow_dirty": False,
        },
    }


def _manifest(
    repo: Path, *, complete: bool = True, frozen: bool = True, sha: str = "d" * 64
) -> None:
    out = repo / "outputs" / "ds"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "frames_sha256": "f" * 64,
        "labels_sha256": {"train": "1", "valid": "2", "test": "3"} if complete else {"train": "1"},
        "dataset_sha256": sha if complete else None,
        "split_frozen": frozen,
    }
    (out / "manifest.json").write_text(json.dumps(manifest))


class FakeModel:
    """Stands in for an rfdetr model: records the call and leaves two checkpoints."""

    def __init__(self) -> None:
        self.kwargs: dict[str, Any] | None = None

    def train(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        out = Path(kwargs["output_dir"])
        (out / "checkpoint_best_total.pth").write_bytes(b"best")
        (out / "last_ema.pth").write_bytes(b"last")


def test_config_reads_its_section_and_keeps_the_loggers_off() -> None:
    cfg = TrainRunConfig.from_dict("run", _raw())
    assert cfg.dataset == Path("outputs/ds") and cfg.out_dir == Path("weights/a6/run")
    assert (cfg.seed, cfg.device, cfg.epochs, cfg.resolution) == (7, "cpu", 1, 192)
    kwargs = cfg.train_kwargs(Path("/repo"))
    assert (
        kwargs["dataset_dir"] == "/repo/outputs/ds"
        and kwargs["output_dir"] == "/repo/weights/a6/run"
    )
    assert kwargs["seed"] == 7 and kwargs["device"] == "cpu" and kwargs["resolution"] == 192
    # Nothing that would report a run to a service.
    assert not any(kwargs[k] for k in ("tensorboard", "wandb", "mlflow", "clearml"))
    none = _raw()
    none["train"]["resolution"] = None
    assert "resolution" not in TrainRunConfig.from_dict("run", none).train_kwargs(Path("/repo"))


def test_checkpoints_go_under_weights_only() -> None:
    raw = _raw()
    raw["train"]["out_dir"] = "outputs/run"
    with pytest.raises(ValueError, match="under weights/"):
        TrainRunConfig.from_dict("run", raw)
    raw["train"]["out_dir"] = "weights/../data/run"
    with pytest.raises(ValueError, match="under weights/"):
        TrainRunConfig.from_dict("run", raw)


def test_training_is_refused_without_a_frozen_pinned_dataset(tmp_path: Path) -> None:
    cfg = TrainRunConfig.from_dict("run", _raw())
    with pytest.raises(TrainRefused, match="no dataset"):
        check_dataset(cfg, tmp_path)
    _manifest(tmp_path, complete=False)
    with pytest.raises(TrainRefused, match="not every split"):
        check_dataset(cfg, tmp_path)
    _manifest(tmp_path, frozen=False)
    with pytest.raises(TrainRefused, match="split is not frozen"):
        check_dataset(cfg, tmp_path)
    _manifest(tmp_path, sha="e" * 64)
    with pytest.raises(TrainRefused, match="another dataset"):
        check_dataset(cfg, tmp_path)
    # Not pinned in the config yet: refused, with the checksum to pin.
    unpinned = TrainRunConfig.from_dict("run", _raw(dataset_sha256=None))
    with pytest.raises(TrainRefused, match=f"not pinned.*{'e' * 64}"):
        check_dataset(unpinned, tmp_path)
    _manifest(tmp_path)
    assert check_dataset(cfg, tmp_path)["dataset_sha256"] == "d" * 64


def test_fine_tune_trains_and_leaves_a_run_card(tmp_path: Path) -> None:
    _manifest(tmp_path)
    cfg = TrainRunConfig.from_dict("run", _raw())
    model = FakeModel()
    seen: list[Any] = []

    def load(path: Path, device: str, resolution: int | None) -> FakeModel:
        seen.append((path, device, resolution))
        return model

    out = fine_tune(cfg, tmp_path, Path("/w/rf-detr-nano.pth"), CLEAN, "the: config\n", load)
    assert out == tmp_path / "weights" / "a6" / "run"
    assert seen == [(Path("/w/rf-detr-nano.pth"), "cpu", None)]
    assert model.kwargs == cfg.train_kwargs(tmp_path)
    # Next to the checkpoints: the config, the commit and the dataset checksum.
    assert (out / "config.yaml").read_text() == "the: config\n"
    card = json.loads((out / RUN_CARD).read_text())
    assert card["config"] == "run" and card["commit"] == SHA and card["dirty"] is False
    assert card["dataset_sha256"] == "d" * 64 and card["frames_sha256"] == "f" * 64
    assert card["base_weights"] == {"file": "rf-detr-nano.pth", "sha256": WEIGHTS_SHA}
    assert card["finished"] is True and card["seed"] == 7 and card["device"] == "cpu"
    assert card["checkpoints"] == {
        "checkpoint_best_total.pth": hashlib.sha256(b"best").hexdigest(),
        "last_ema.pth": hashlib.sha256(b"last").hexdigest(),
    }
    assert "not bit-reproducible" in card["note"]
    # A finished run is not trained over.
    with pytest.raises(TrainRefused, match="already holds a finished run"):
        fine_tune(cfg, tmp_path, Path("/w/rf-detr-nano.pth"), CLEAN, "the: config\n", load)


def test_a_failed_run_leaves_a_card_that_says_so(tmp_path: Path) -> None:
    _manifest(tmp_path)
    cfg = TrainRunConfig.from_dict("run", _raw())

    class Broken:
        def train(self, **kwargs: Any) -> None:
            raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        fine_tune(cfg, tmp_path, Path("/w/x.pth"), CLEAN, "", lambda *a: Broken())
    card = json.loads((tmp_path / "weights" / "a6" / "run" / RUN_CARD).read_text())
    assert card["finished"] is False and card["commit"] == SHA


@pytest.fixture
def train_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root with a train config, a checked dataset and start weights on disk."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "run.yaml").write_text(yaml.safe_dump(_raw()))
    _manifest(tmp_path)
    weights = tmp_path / "start"
    weights.mkdir()
    (weights / "rf-detr-nano.pth").write_bytes(b"start weights")
    monkeypatch.setenv("RFDETR_WEIGHTS_DIR", str(weights))
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "git_revision", lambda _: CLEAN)
    monkeypatch.setattr(cli, "load_rfdetr", lambda path, device, resolution: FakeModel())
    return tmp_path


def test_bfcv_run_trains_from_a_train_config(
    train_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["run", "run"]) == 0
    out = train_repo / "weights" / "a6" / "run"
    assert (out / "checkpoint_best_total.pth").is_file()
    assert yaml.safe_load((out / "config.yaml").read_text()) == _raw()
    printed = capsys.readouterr().out
    assert "checkpoint_best_total.pth" in printed and SHA[:12] in printed


def test_bfcv_run_refuses_a_dirty_tree_unless_allowed(
    train_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "git_revision", lambda _: Revision(SHA, dirty=True))
    assert cli.main(["run", "run"]) == 1
    assert "uncommitted changes" in capsys.readouterr().err
    raw = _raw()
    raw["train"]["allow_dirty"] = True
    (train_repo / "configs" / "run.yaml").write_text(yaml.safe_dump(raw))
    assert cli.main(["run", "run"]) == 0
    card = json.loads((train_repo / "weights" / "a6" / "run" / RUN_CARD).read_text())
    assert card["dirty"] is True


def test_bfcv_run_says_why_training_cannot_start(
    train_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _manifest(train_repo, frozen=False)
    assert cli.main(["run", "run"]) == 1
    assert "split is not frozen" in capsys.readouterr().err
    _manifest(train_repo)
    (train_repo / "start" / "rf-detr-nano.pth").write_bytes(b"other weights")
    assert cli.main(["run", "run"]) == 1
    assert "checksum" in capsys.readouterr().err
    assert not (train_repo / "weights").exists()


def test_the_train_config_of_the_repo_loads_and_waits_for_its_dataset() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "detector_train_s2_576.yaml").read_text())
    cfg = TrainRunConfig.from_dict("detector_train_s2_576", raw)
    assert cfg.dataset == Path("outputs/detector_dataset_s2")
    # Pinned 2026-11-22 after valid and test were corrected (plan, A6, PR 3).
    assert cfg.dataset_sha256 == A6_DATASET_SHA256
    assert cfg.base_weights.file == "rf-detr-medium.pth"
    # The start weights are pinned since 2026-11-16.
    assert cfg.base_weights.sha256 == (
        "749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8"
    )
    assert cfg.out_dir == Path("weights/a6/a6_train_rfdetr_medium") and not cfg.allow_dirty


@pytest.mark.parametrize(
    ("name", "resolution", "batch_size", "grad_accum_steps"),
    [("detector_train_s2_576", 576, 4, 1), ("detector_train_s2", 1120, 1, 4)],
)
def test_the_train_configs_of_the_repo_hold_the_owner_decision_of_pr5(
    name: str, resolution: int, batch_size: int, grad_accum_steps: int
) -> None:
    """Owner decision of 2026-11-21 (plan, A6, PR 5): two runs, 576 and 1120 px, optimizer
    steps over 4 frames each, a cap of 50 epochs with early stopping, patience 10; the rest
    of the two configs is the same."""
    raw = yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())
    cfg = TrainRunConfig.from_dict(name, raw)
    assert (cfg.resolution, cfg.batch_size, cfg.grad_accum_steps) == (
        resolution,
        batch_size,
        grad_accum_steps,
    )
    assert (cfg.epochs, cfg.early_stopping, cfg.early_stopping_patience) == (50, True, 10)
    # The weights folders keep their names from before the config rename.
    old = {
        "detector_train_s2_576": "a6_train_rfdetr_medium",
        "detector_train_s2": "a6_train_rfdetr_medium_1120",
    }
    assert cfg.out_dir == Path("weights/a6") / old[name]
    twin = yaml.safe_load((REPO_ROOT / "configs" / "detector_train_s2_576.yaml").read_text())
    differ = {"resolution", "batch_size", "grad_accum_steps", "out_dir"}
    assert {k: v for k, v in raw["train"].items() if k not in differ} == {
        k: v for k, v in twin["train"].items() if k not in differ
    }
    assert {k: v for k, v in raw.items() if k != "train"} == {
        k: v for k, v in twin.items() if k != "train"
    }


def _synthetic_dataset(root: Path) -> str:
    """20 frames, rectangles on green, in the layout ``bfcv eval`` on a dataset config
    writes: ``<split>/<image>.jpg`` and ``<split>/_annotations.coco.json``. Returns the
    dataset checksum."""
    rng = np.random.default_rng(0)
    colours = {"player": (200, 30, 30), "goalkeeper": (30, 200, 200), "referee": (20, 20, 20)}
    frames, boxes = [], []
    for split, n in (("train", 12), ("valid", 4), ("test", 4)):
        (root / split).mkdir(parents=True)
        for i in range(1, n + 1):
            image = np.full((180, 320, 3), (40, 160, 40), dtype=np.uint8)
            name = f"{split}_{i:03d}.jpg"
            for cls in ("player", "player", "goalkeeper", "referee", "ball"):
                w, h = (8, 8) if cls == "ball" else (14, 36)
                x, y = int(rng.integers(0, 320 - w)), int(rng.integers(0, 180 - h))
                image[y : y + h, x : x + w] = colours.get(cls, (255, 255, 255))
                boxes.append((split, name, cls, float(x), float(y), float(x + w), float(y + h)))
            cv2.imwrite(str(root / split / name), image)
            sha = hashlib.sha256((root / split / name).read_bytes()).hexdigest()
            frames.append((split, "synthetic", "none", 1, i, name, 320, 180, sha))
    frame_table = pd.DataFrame(frames, columns=FRAME_COLUMNS)
    box_table = pd.DataFrame(boxes, columns=BOX_COLUMNS)
    labels = {}
    for split in ("train", "valid", "test"):
        text = json.dumps(coco_dict(frame_table[frame_table["split"] == split], box_table, CLASSES))
        (root / split / "_annotations.coco.json").write_text(text)
        labels[split] = hashlib.sha256(text.encode()).hexdigest()
    checksum = dataset_checksum(frames_checksum(frame_table), labels)
    manifest = {
        "frames_sha256": frames_checksum(frame_table),
        "labels_sha256": labels,
        "dataset_sha256": checksum,
        "split_frozen": True,
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return checksum


@pytest.mark.slow
def test_dry_run_on_twenty_synthetic_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One epoch on CPU with the real training stack, and the fine-tuned checkpoint back
    through the detector adapter. Needs the ``rfdetr`` group and a released checkpoint
    (``rf-detr-*.pth``, any size) under RFDETR_WEIGHTS_DIR; skipped otherwise. Not a
    measurement: the start weights are not pinned here."""
    pytest.importorskip("rfdetr")
    pytest.importorskip("pytorch_lightning")
    from bfcv.detection_rfdetr import weights_root

    try:
        candidates = sorted(weights_root(REPO_ROOT / ".env").glob("rf-detr-*.pth"))
    except RuntimeError as e:
        pytest.skip(str(e))
    if not candidates:
        pytest.skip("no released RF-DETR checkpoint under RFDETR_WEIGHTS_DIR")
    start = min(candidates, key=lambda p: p.stat().st_size)

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("training opened a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)

    raw = _raw(_synthetic_dataset(tmp_path / "outputs" / "ds"))
    cfg = TrainRunConfig.from_dict("dry", raw)
    out = fine_tune(cfg, tmp_path, start, CLEAN, yaml.safe_dump(raw), load_rfdetr)

    card = json.loads((out / RUN_CARD).read_text())
    assert card["finished"] is True and "checkpoint_best_total.pth" in card["checkpoints"]
    assert card["versions"]["rfdetr"] and card["versions"]["torch"]
    # The fine-tuned checkpoint answers in rfdetr's label indices, not in the category ids:
    # on this layout the package remaps the ids 1 to 4 to 0 to 3 in category order
    # (`CocoDetection.cat2label`), goalkeeper included though train holds none. Read so on
    # the real 576 px checkpoint on 2026-11-22. A one-epoch model answers with random ids
    # from all of its outputs (the four labels and the no-object slot), so its ids prove
    # nothing about the map; the map is taken from the package itself.
    from rfdetr.datasets.coco import CocoDetection

    train = tmp_path / "outputs" / "ds" / "train"
    remap = CocoDetection(train, train / "_annotations.coco.json", None, remap_category_ids=True)
    assert remap.cat2label == {1: 0, 2: 1, 3: 2, 4: 3}
    model = load_rfdetr(out / "checkpoint_best_total.pth", "cpu", None)
    image = cv2.imread(str(tmp_path / "outputs" / "ds" / "test" / "test_001.jpg"))
    raw_ids = model.predict(
        np.ascontiguousarray(image[:, :, ::-1]), threshold=0.05, include_source_image=False
    ).class_id
    assert set(int(c) for c in raw_ids) <= set(range(len(CLASSES) + 1))
    class_map = {0: 0, 1: 0, 2: 2, 3: 1}
    found = RFDetrDetector(model, RFDetrConfig((0, 1, 2), 0.05, class_map, None)).detect(image, 1)
    assert found.bbox_xyxy_px.shape[1] == 4 and set(found.class_id.tolist()) <= {0, 1, 2}
