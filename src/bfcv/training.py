"""Fine-tuning the RF-DETR detector on the dataset of a ``dataset:`` run (A6).

A ``train:`` config names the dataset directory with its pinned checksum, the start
weights with theirs, and where the checkpoints go, always under ``weights/``. Training is
refused unless the dataset is complete, its split is frozen and its checksum is the one
the config pins. Next to the checkpoints go a copy of the config, and a run card with the
commit hash and the dataset checksum.

``rfdetr`` and its training stack (optional group ``rfdetr``) are reached only through
the model that ``bfcv.detection_rfdetr.load_rfdetr`` returns; nothing is imported here
that the core environment lacks. No logger that reports to a service is switched on.

Seeds are fixed. Training on ``mps`` or ``cuda`` is still not bit-reproducible, and the run
card says so.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from bfcv.detection_rfdetr import RFDetrWeights
from bfcv.eval.results import Revision

RUN_CARD = "run.json"
CONFIG_COPY = "config.yaml"
WEIGHTS_DIR = "weights"
# The dataset directory holds this file, written by a ``dataset:`` run and its eval.
MANIFEST = "manifest.json"

_NOTE = (
    "Seeds are fixed. Training on mps or cuda is not bit-reproducible: a second run of "
    "this config gives other weights."
)


class TrainRefused(ValueError):
    """Training must not start: the dataset or the output directory is not as required."""


@dataclass(frozen=True)
class TrainRunConfig:
    """A ``train:`` run.

    Attributes:
        name: config name (file stem).
        seed: seed of ``random``, ``numpy``, ``torch`` and the training stack.
        device: ``mps``, ``cuda`` or ``cpu``.
        dataset: the dataset directory (``<split>/_annotations.coco.json`` and images),
            relative to the repo root.
        dataset_sha256: checksum of the dataset the run may train on, from its
            manifest; None while it is not pinned, which no run accepts.
        base_weights: start checkpoint under ``RFDETR_WEIGHTS_DIR``, pinned by checksum.
        out_dir: where the checkpoints and the run card go, under ``weights/``.
        resolution: square training input size in pixels, None for the checkpoint's own.
        epochs, batch_size, grad_accum_steps, lr, lr_encoder, num_workers: as the
            training stack takes them.
        checkpoint_interval: epochs between kept checkpoints.
        early_stopping, early_stopping_patience: stop when the validation mAP has not
            improved for that many epochs.
        allow_dirty: train with uncommitted changes in the working tree.
    """

    name: str
    seed: int
    device: str
    dataset: Path
    dataset_sha256: str | None
    base_weights: RFDetrWeights
    out_dir: Path
    resolution: int | None
    epochs: int
    batch_size: int
    grad_accum_steps: int
    lr: float
    lr_encoder: float
    num_workers: int
    checkpoint_interval: int
    early_stopping: bool
    early_stopping_patience: int
    allow_dirty: bool

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> TrainRunConfig:
        t = d["train"]
        resolution, pinned = t["resolution"], t["dataset_sha256"]
        sha = t["base_weights"]["sha256"]
        cfg = cls(
            name=name,
            seed=int(d["seed"]),
            device=str(d["device"]),
            dataset=Path(t["dataset"]),
            dataset_sha256=None if pinned is None else str(pinned),
            base_weights=RFDetrWeights(
                file=str(t["base_weights"]["file"]), sha256=None if sha is None else str(sha)
            ),
            out_dir=Path(t["out_dir"]),
            resolution=None if resolution is None else int(resolution),
            epochs=int(t["epochs"]),
            batch_size=int(t["batch_size"]),
            grad_accum_steps=int(t["grad_accum_steps"]),
            lr=float(t["lr"]),
            lr_encoder=float(t["lr_encoder"]),
            num_workers=int(t["num_workers"]),
            checkpoint_interval=int(t["checkpoint_interval"]),
            early_stopping=bool(t["early_stopping"]),
            early_stopping_patience=int(t["early_stopping_patience"]),
            allow_dirty=bool(t["allow_dirty"]),
        )
        parts = cfg.out_dir.parts
        if (
            cfg.out_dir.is_absolute()
            or ".." in parts
            or parts[:1] != (WEIGHTS_DIR,)
            or len(parts) < 2
        ):
            raise ValueError(f"train.out_dir must lie under {WEIGHTS_DIR}/, got {cfg.out_dir}")
        if min(cfg.epochs, cfg.batch_size, cfg.grad_accum_steps, cfg.checkpoint_interval) < 1:
            raise ValueError(
                "train: epochs, batch_size, grad_accum_steps, checkpoint_interval >= 1"
            )
        return cfg

    def train_kwargs(self, repo_root: Path) -> dict[str, Any]:
        """The arguments of the training call, with every reporting logger off."""
        kwargs: dict[str, Any] = {
            "dataset_dir": str(repo_root / self.dataset),
            "output_dir": str(repo_root / self.out_dir),
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "grad_accum_steps": self.grad_accum_steps,
            "lr": self.lr,
            "lr_encoder": self.lr_encoder,
            "num_workers": self.num_workers,
            "checkpoint_interval": self.checkpoint_interval,
            "early_stopping": self.early_stopping,
            "early_stopping_patience": self.early_stopping_patience,
            "seed": self.seed,
            "device": self.device,
            "tensorboard": False,
            "wandb": False,
            "mlflow": False,
            "clearml": False,
            "progress_bar": False,
        }
        if self.resolution is not None:
            kwargs["resolution"] = self.resolution
        return kwargs


def check_dataset(cfg: TrainRunConfig, repo_root: Path) -> dict[str, Any]:
    """The manifest of the dataset, if the run may train on it.

    Raises:
        TrainRefused: without a dataset, with a split that is not checked or not
            frozen, or with another checksum than the config pins. A config that pins
            none is refused with the checksum of the dataset found.
    """
    path = repo_root / cfg.dataset / MANIFEST
    if not path.is_file():
        raise TrainRefused(f"no dataset at {cfg.dataset}: {MANIFEST} is missing")
    manifest = json.loads(path.read_text())
    found = manifest.get("dataset_sha256")
    if found is None:
        raise TrainRefused(
            f"not every split of {cfg.dataset} has checked labels yet; "
            "run `bfcv eval` on the dataset config once all three are corrected"
        )
    if not manifest.get("split_frozen"):
        raise TrainRefused(
            f"the split is not frozen: set dataset.split_frozen in the dataset config "
            f"once it is approved, then `bfcv eval` on it again ({cfg.dataset})"
        )
    if cfg.dataset_sha256 is None:
        raise TrainRefused(
            f"train.dataset_sha256 is not pinned in the config; the dataset at {cfg.dataset} "
            f"has {found}"
        )
    if found != cfg.dataset_sha256:
        raise TrainRefused(
            f"{cfg.dataset} is another dataset than the config pins: {found} against "
            f"{cfg.dataset_sha256}"
        )
    return manifest


def _versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in ("rfdetr", "torch", "pytorch-lightning"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def fine_tune(
    cfg: TrainRunConfig,
    repo_root: Path,
    weights_path: Path,
    revision: Revision,
    config_text: str,
    load_model: Callable[[Path, str, int | None], Any],
) -> Path:
    """Fine-tune from the start weights on the dataset and return the run directory.

    Before training starts, the run directory gets a copy of the config and a run card
    (commit, dirty flag, dataset checksum, start weights, seed, arguments). After it,
    the card lists the checkpoints with their checksums and says the run finished; a run
    that fails leaves the card unfinished.

    Args:
        cfg: the run.
        repo_root: repository root; dataset and output directory are relative to it.
        weights_path: the start checkpoint, already checked against its pinned checksum.
        revision: code state the run is recorded with.
        config_text: the config file as it was read.
        load_model: loads the model to train from ``(path, device, resolution)``; the
            training resolution goes to the training call, so None is passed here.

    Raises:
        TrainRefused: if the dataset may not be trained on (``check_dataset``) or the
            run directory already holds a finished run.
    """
    manifest = check_dataset(cfg, repo_root)
    out = repo_root / cfg.out_dir
    card_path = out / RUN_CARD
    if card_path.is_file() and json.loads(card_path.read_text()).get("finished"):
        raise TrainRefused(
            f"{cfg.out_dir} already holds a finished run; give the new run another out_dir"
        )
    out.mkdir(parents=True, exist_ok=True)
    kwargs = cfg.train_kwargs(repo_root)
    card: dict[str, Any] = {
        "config": cfg.name,
        "commit": revision.commit,
        "dirty": revision.dirty,
        "dataset": cfg.dataset.as_posix(),
        "dataset_sha256": manifest["dataset_sha256"],
        "frames_sha256": manifest.get("frames_sha256"),
        "labels_sha256": manifest.get("labels_sha256"),
        "base_weights": {"file": cfg.base_weights.file, "sha256": cfg.base_weights.sha256},
        "seed": cfg.seed,
        "device": cfg.device,
        "versions": _versions(),
        "train_kwargs": kwargs,
        "note": _NOTE,
        "finished": False,
        "checkpoints": {},
    }
    (out / CONFIG_COPY).write_text(config_text)
    card_path.write_text(json.dumps(card, indent=2))

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    model = load_model(weights_path, cfg.device, None)
    model.train(**kwargs)

    card["checkpoints"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.pth"))
    }
    card["finished"] = True
    card_path.write_text(json.dumps(card, indent=2))
    return out
