"""Training the line segmenter on rendered frames (L1 calibration round).

A config with a top-level ``line_train`` section trains ``bfcv.lines.segmenter``'s
DeepLabV3-ResNet101 on frames from ``bfcv.lines.render``, each frame fixed by its seed:
the training set is the seeds ``train_seeds[0]`` up to ``train_seeds[1]``, the validation
set a disjoint range. Frames are rendered on the fly, so an epoch sees the same frames
every time; there is no other augmentation (a flip would swap left and right classes).
The input is the segmenter's own preprocessing, so training and inference see the same
tensors. The loss is cross entropy on the main head plus ``aux_weight`` times that on the
auxiliary head; SGD with momentum and a polynomial decay of the learning rate, as
torchvision's segmentation reference.

After every epoch the mean IoU over the line classes present in the validation set picks
the checkpoint (no SoccerNet frame is seen). Written under ``out_dir``: ``best.pth``
(``{"model": state_dict}``, tensors only), ``last.pth``, ``history.json`` and ``run.json``
with the commit, the machine, the checksums of the settings, of the renderer's source and
of the validation set, and the checksum of ``best.pth``.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from bfcv.eval.results import git_revision, machine_id
from bfcv.lines import pitch, render
from bfcv.lines.pitch import LINE_CLASSES, N_CLASSES
from bfcv.lines.render import RenderConfig
from bfcv.lines.segmenter import build_model, preprocess


@dataclass(frozen=True)
class TrainConfig:
    name: str
    seed: int
    render: RenderConfig
    render_checksum: str | None
    train_seeds: tuple[int, int]
    val_seeds: tuple[int, int]
    backbone: Path | None
    backbone_sha256: str | None
    epochs: int
    batch_size: int
    lr: float
    momentum: float
    weight_decay: float
    aux_weight: float
    device: str
    num_workers: int
    out_dir: Path

    @classmethod
    def from_dict(cls, name: str, raw: Mapping[str, Any]) -> TrainConfig:
        d = raw["line_train"]
        backbone = d.get("backbone")
        cfg = cls(
            name=name,
            seed=int(raw["seed"]),
            render=RenderConfig.from_dict(d.get("render", {})),
            render_checksum=d.get("render_checksum"),
            train_seeds=(int(d["train_seeds"][0]), int(d["train_seeds"][1])),
            val_seeds=(int(d["val_seeds"][0]), int(d["val_seeds"][1])),
            backbone=None if backbone is None else Path(backbone["path"]),
            backbone_sha256=None if backbone is None else str(backbone["sha256"]),
            epochs=int(d["epochs"]),
            batch_size=int(d["batch_size"]),
            lr=float(d["lr"]),
            momentum=float(d["momentum"]),
            weight_decay=float(d["weight_decay"]),
            aux_weight=float(d["aux_weight"]),
            device=str(d["device"]),
            num_workers=int(d["num_workers"]),
            out_dir=Path(d["out_dir"]),
        )
        a, b = cfg.train_seeds
        c, e = cfg.val_seeds
        if not (a < b and c < e) or (a < e and c < b):
            raise ValueError("line_train: seed ranges must be non-empty and disjoint")
        if cfg.epochs < 1 or cfg.batch_size < 1:
            raise ValueError("line_train: epochs and batch_size must be >= 1")
        return cfg


def source_checksum() -> str:
    """sha256 of the renderer's and the pitch model's source files."""
    digest = hashlib.sha256()
    for module in (pitch, render):
        digest.update(Path(module.__file__).read_bytes())
    return digest.hexdigest()


def render_checksum(cfg: RenderConfig) -> str:
    """What a config pins: the settings and the renderer's source together."""
    return hashlib.sha256((cfg.checksum() + source_checksum()).encode()).hexdigest()


class RenderedFrames(Dataset):
    """Frames of a seed range as ``(input tensor, mask tensor)``."""

    def __init__(self, seeds: tuple[int, int], cfg: RenderConfig) -> None:
        self.start, self.stop = seeds
        self.cfg = cfg

    def __len__(self) -> int:
        return self.stop - self.start

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = render.render(self.start + i, self.cfg)
        x = preprocess([sample.image])[0]
        if tuple(x.shape[1:]) != sample.mask.shape:
            raise ValueError(f"input {tuple(x.shape[1:])} and mask {sample.mask.shape} differ")
        return x, torch.from_numpy(sample.mask.astype(np.int64))


def confusion(pred: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    """(N_CLASSES, N_CLASSES) counts, rows the target."""
    k = target * N_CLASSES + pred
    return torch.bincount(k.ravel().cpu(), minlength=N_CLASSES**2).reshape(N_CLASSES, -1).numpy()


def mean_iou(conf: np.ndarray) -> tuple[float, dict[str, float]]:
    """Mean IoU over the line classes present in the targets, and the IoU per class."""
    inter = np.diag(conf).astype(np.float64)
    union = conf.sum(0) + conf.sum(1) - np.diag(conf)
    present = conf.sum(1) > 0
    per = {
        name: float(inter[k + 1] / union[k + 1]) if present[k + 1] else float("nan")
        for k, name in enumerate(LINE_CLASSES)
    }
    vals = [v for v in per.values() if not np.isnan(v)]
    return (float(np.mean(vals)) if vals else float("nan")), per


def validation_checksum(seeds: tuple[int, int], cfg: RenderConfig) -> str:
    """sha256 over the rendered validation frames and masks: the frozen set itself."""
    digest = hashlib.sha256()
    for s in range(*seeds):
        sample = render.render(s, cfg)
        digest.update(sample.image.tobytes())
        digest.update(sample.mask.tobytes())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train(cfg: TrainConfig, repo_root: Path) -> dict[str, Any]:
    """Train, validate every epoch, keep the best; returns the run card."""
    got = render_checksum(cfg.render)
    if cfg.render_checksum is not None and got != cfg.render_checksum:
        raise ValueError(
            f"line_train: renderer checksum {got} is not the pinned {cfg.render_checksum}"
        )
    revision = git_revision(repo_root)  # the code the run starts on
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    out = repo_root / cfg.out_dir
    out.mkdir(parents=True, exist_ok=True)
    backbone = None if cfg.backbone is None else repo_root / cfg.backbone
    model = build_model(backbone, cfg.backbone_sha256).to(cfg.device)
    loader = DataLoader(
        RenderedFrames(cfg.train_seeds, cfg.render),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        persistent_workers=cfg.num_workers > 0,
        drop_last=True,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    val_loader = DataLoader(
        RenderedFrames(cfg.val_seeds, cfg.render),
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        persistent_workers=cfg.num_workers > 0,
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    total = cfg.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: (1 - it / total) ** 0.9)
    loss_fn = torch.nn.CrossEntropyLoss()
    history: list[dict[str, Any]] = []
    best = -1.0
    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        te = time.perf_counter()
        losses = []
        for x, y in loader:
            x, y = x.to(cfg.device), y.to(cfg.device)
            o = model(x)
            loss = loss_fn(o["out"], y) + cfg.aux_weight * loss_fn(o["aux"], y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss))
        train_s = time.perf_counter() - te
        model.eval()
        conf = np.zeros((N_CLASSES, N_CLASSES), np.int64)
        with torch.no_grad():
            for x, y in val_loader:
                pred = model(x.to(cfg.device))["out"].argmax(1)
                conf += confusion(pred, y.to(cfg.device))
        miou, per = mean_iou(conf)
        entry = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "val_miou": miou,
            "val_iou": per,
            "train_s": train_s,
            "epoch_s": time.perf_counter() - te,
        }
        history.append(entry)
        state = {"model": {k: v.cpu() for k, v in model.state_dict().items()}}
        torch.save(state, out / "last.pth")
        if miou > best:
            best = miou
            torch.save(state, out / "best.pth")
            entry["best"] = True
        (out / "history.json").write_text(json.dumps(history, indent=2))
        print(
            f"epoch {epoch}/{cfg.epochs}: loss {entry['loss']:.4f}, val mIoU {miou:.4f}"
            f"{' (best)' if entry.get('best') else ''}, {entry['epoch_s']:.0f} s",
            flush=True,
        )
    card = {
        "config": cfg.name,
        "commit": revision.commit,
        "dirty": revision.dirty,
        "machine": machine_id(),
        "device": cfg.device,
        "render_checksum": got,
        "validation_checksum": validation_checksum(cfg.val_seeds, cfg.render),
        "best_val_miou": best,
        "best_epoch": max(history, key=lambda h: h["val_miou"])["epoch"],
        "best_sha256": _file_sha256(out / "best.pth"),
        "train_s": time.perf_counter() - t0,
        "frames": {"train": list(cfg.train_seeds), "val": list(cfg.val_seeds)},
    }
    (out / "run.json").write_text(json.dumps(card, indent=2))
    return card
