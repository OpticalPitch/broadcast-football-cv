"""Step 8 on SoccerTrack v2 (docs/archive/plans/soccertrack-v2-plan.md): a learned team feature.

A small CNN, trained from scratch, maps a player box to a unit vector such that, within
one frame of one match, boxes of the same kit lie close together and boxes of different
kits far apart (supervised contrastive loss, SupCon, Khosla et al. 2020, with positives
and negatives only inside one match). Five kit groups per match: field players of each
GSR side, the goalkeeper of each side, and the referees. The network is never told which
kit is which, so the split per match stays unsupervised: KMeans with k = 2 over track
features, the goalkeeper the track far from both team centres.

A ``team_feature:`` config trains it on the labelled frames of the train matches of a
``soccertrack_labels`` config: ``bfcv run`` cuts the crops once, trains one model per
held-out train match (leave one match out) and one on all of them, and writes the
features of the held-out boxes; ``bfcv eval`` is stage A: per held-out match, field
player purity and goalkeeper separation of the learned feature against step 3d's torso
HSV mean on the same tracks, the goalkeeper threshold fixed from those folds, and the
gate of the plan.

Pixels are video pixels of the labelled frame; pitch metres have the origin at a corner,
105 by 68. Frames are 1-based video frames of the half.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score
from torch import nn

from bfcv.team import HsvCrop, KMeansParams, jersey_hsv, thesis_xywh

COORDS = ["x1_px", "y1_px", "x2_px", "y2_px"]
GROUPS = ("player_left", "player_right", "goalkeeper_left", "goalkeeper_right", "referee")
CROP_COLUMNS = ["row", "match", "image", "frame_idx", "mot_track", "role", "side", "group", *COORDS]
ToPitch = Callable[[np.ndarray], np.ndarray]


# Config ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Augment:
    """Training augmentation.

    Attributes:
        hue: one random hue rotation (full circle) per batch, the same for every crop.
        saturation, value: ranges of one scale per batch for HSV saturation and value.
        flip: probability of a horizontal flip, per crop.
        shift: the box moved by up to this share of its width and height, per crop.
        scale: the box scaled by up to this share, per crop.
        blur_p, blur_sigma: probability and sigma of a 3 by 3 Gaussian blur, per crop.
        low_res_p, low_res_min: probability, per crop, of a smaller box: the view shrunk
            by a factor from ``low_res_min`` to 1 and grown back (step 8, decision (b));
            0 for none, which draws nothing from the generator.
    """

    hue: bool
    saturation: tuple[float, float]
    value: tuple[float, float]
    flip: float
    shift: float
    scale: float
    blur_p: float
    blur_sigma: float
    low_res_p: float = 0.0
    low_res_min: float = 1.0


@dataclass(frozen=True)
class TrainParams:
    """Training of one model; a batch is ``batch_frames`` frames of one match."""

    batch_frames: int
    temperature: float
    epochs: int
    lr: float
    weight_decay: float
    seed: int
    device: str


@dataclass(frozen=True)
class StageA:
    """Stage A, the feature alone on MOT boxes.

    Attributes:
        window_frames: a track is one MOT track over this many consecutive labelled frames.
        thirds_m: a goalkeeper candidate's mean foot x lies under the first or from the
            second value (the goal's third).
        keypoints: each match's keypoints file, relative to its folder (``{match}``).
        smoothing: smoothing of the ``keypoints`` arm, as steps 2 to 7.
        tau_grid: the goalkeeper thresholds tried, (start, stop, step), stop included.
        team_config: the config whose ``team`` section gives the torso band and KMeans of
            the HSV reference (k set to 2, as step 3d).
    """

    window_frames: int
    thirds_m: tuple[float, float]
    keypoints: str
    smoothing: float
    tau_grid: tuple[float, float, float]
    team_config: Path

    @property
    def taus(self) -> NDArray[np.float64]:
        start, stop, step = self.tau_grid
        n = int(round((stop - start) / step)) + 1
        return np.round(start + step * np.arange(n), 10)


@dataclass(frozen=True)
class TeamFeatureConfig:
    """A ``team_feature:`` config. Paths are relative to the repo root.

    Attributes:
        name: config name.
        labels_config: the ``soccertrack_labels`` config (frames, ``derived.parquet``, pilots).
        dataset_config: the ``soccertrack_dataset`` config whose referee cleaning rules
            are applied to the pilots' referees, as for R3's dataset.
        referee_pilots: pilots whose corrected exports give the referees (train only).
        train_matches: the matches the feature learns from, each held out once.
        report_matches: matches scored once with the model trained on all train matches.
        crop_hw: network input, height and width in pixels.
        context: crops are cut this many times the box size, for the shift and scale.
        channels, dim: the network's conv channels and output size.
        augment, train, stage_a: as their classes.
        weights: the model trained on all train matches (its card next to it).
        out_dir: crops, held-out models and features.
        results_dir: where ``eval`` writes its results table.
    """

    name: str
    labels_config: Path
    dataset_config: Path
    referee_pilots: tuple[str, ...]
    train_matches: tuple[str, ...]
    report_matches: tuple[str, ...]
    crop_hw: tuple[int, int]
    context: float
    channels: tuple[int, ...]
    dim: int
    augment: Augment
    train: TrainParams
    stage_a: StageA
    weights: Path
    out_dir: Path
    results_dir: Path

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> TeamFeatureConfig:
        s = d["team_feature"]
        crop, model, aug, tr, sa = s["crop"], s["model"], s["augment"], s["train"], s["stage_a"]
        grid = sa["tau_grid"]
        cfg = cls(
            name=name,
            labels_config=Path(s["labels_config"]),
            dataset_config=Path(s["dataset_config"]),
            referee_pilots=tuple(str(p) for p in s["referee_pilots"]),
            train_matches=tuple(str(m) for m in s["train_matches"]),
            report_matches=tuple(str(m) for m in s["report_matches"]),
            crop_hw=(int(crop["height_px"]), int(crop["width_px"])),
            context=float(crop["context"]),
            channels=tuple(int(c) for c in model["channels"]),
            dim=int(model["dim"]),
            augment=Augment(
                hue=bool(aug["hue"]),
                saturation=(float(aug["saturation"][0]), float(aug["saturation"][1])),
                value=(float(aug["value"][0]), float(aug["value"][1])),
                flip=float(aug["flip"]),
                shift=float(aug["shift"]),
                scale=float(aug["scale"]),
                blur_p=float(aug["blur"]["p"]),
                blur_sigma=float(aug["blur"]["sigma"]),
                low_res_p=float(aug.get("low_res", {}).get("p", 0.0)),
                low_res_min=float(aug.get("low_res", {}).get("min_scale", 1.0)),
            ),
            train=TrainParams(
                batch_frames=int(tr["batch_frames"]),
                temperature=float(tr["temperature"]),
                epochs=int(tr["epochs"]),
                lr=float(tr["lr"]),
                weight_decay=float(tr["weight_decay"]),
                seed=int(tr["seed"]),
                device=str(tr["device"]),
            ),
            stage_a=StageA(
                window_frames=int(sa["window_frames"]),
                thirds_m=(float(sa["thirds_m"][0]), float(sa["thirds_m"][1])),
                keypoints=str(sa["keypoints"]),
                smoothing=float(sa["smoothing"]),
                tau_grid=(float(grid["start"]), float(grid["stop"]), float(grid["step"])),
                team_config=Path(sa["team_config"]),
            ),
            weights=Path(s["weights"]),
            out_dir=Path(s["out_dir"]),
            results_dir=Path(s["results_dir"]),
        )
        if len(cfg.train_matches) < 2 or len(set(cfg.train_matches)) != len(cfg.train_matches):
            raise ValueError("team_feature.train_matches: at least two distinct matches")
        if set(cfg.train_matches) & set(cfg.report_matches):
            raise ValueError("team_feature: a report match is a train match")
        if cfg.context < 1 or min(cfg.crop_hw) <= 0 or not cfg.channels or cfg.dim <= 0:
            raise ValueError("team_feature: crop sizes, channels and dim > 0, context >= 1")
        if cfg.train.batch_frames < 1 or cfg.train.epochs < 1 or cfg.train.temperature <= 0:
            raise ValueError("team_feature.train: batch_frames, epochs >= 1, temperature > 0")
        a = cfg.augment
        if not (0 <= a.low_res_p <= 1 and 0 < a.low_res_min <= 1):
            raise ValueError("team_feature.augment.low_res: p in [0, 1], min_scale in (0, 1]")
        if cfg.stage_a.window_frames < 1 or not cfg.stage_a.taus.size:
            raise ValueError("team_feature.stage_a: window_frames >= 1 and a tau grid")
        return cfg

    @property
    def crops(self) -> Path:
        """(N, H, W, 3) uint8 BGR crops, the box times ``context`` (``crops.npy``)."""
        return self.out_dir / "crops.npy"

    @property
    def crop_table(self) -> Path:
        """One row per crop (``CROP_COLUMNS``) plus the torso HSV mean of the box."""
        return self.out_dir / "crops.parquet"

    @property
    def manifest(self) -> Path:
        return self.out_dir / "manifest.json"

    def fold_weights(self, match: str) -> Path:
        return self.out_dir / "folds" / f"{match}.pt"

    def features(self, match: str) -> Path:
        """The learned features of a held-out or report match's boxes, row order of
        the crop table's rows of that match."""
        return self.out_dir / "features" / f"{match}.npy"

    @property
    def card(self) -> Path:
        return self.weights.with_suffix(".json")

    def settings(self) -> dict[str, Any]:
        """What fixes a model: everything but where it goes."""
        out = asdict(self)
        for k in ("name", "weights", "out_dir", "results_dir"):
            out.pop(k)
        if self.augment.low_res_p == 0:  # configs from before the key keep their settings
            for k in ("low_res_p", "low_res_min"):
                out["augment"].pop(k)
        return json.loads(json.dumps(out, default=str))


# Crops and augmentation ----------------------------------------------------------------


def context_crop(
    image: NDArray[np.uint8], xyxy: Sequence[float], crop_hw: tuple[int, int], context: float
) -> NDArray[np.uint8]:
    """The box with its surroundings, ``context`` times its width and height, resized to
    ``crop_hw`` times ``context`` (rounded); outside the image the border is repeated.

    Args:
        image: (H, W, 3) uint8 BGR frame.
        xyxy: the box in pixels.
        crop_hw: the network's input height and width.
        context: >= 1.

    Returns:
        (round(h * context), round(w * context), 3) uint8.
    """
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    out_h, out_w = (int(round(v * context)) for v in crop_hw)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = max(x2 - x1, 1.0) * context, max(y2 - y1, 1.0) * context
    sx, sy = bw / out_w, bh / out_h
    # dst (u, v) samples src (x0 + (u + 0.5) * sx - 0.5, ...): pixel centres line up.
    m = np.array(
        [[sx, 0, cx - bw / 2 + 0.5 * sx - 0.5], [0, sy, cy - bh / 2 + 0.5 * sy - 0.5]],
        dtype=np.float64,
    )
    return cv2.warpAffine(
        image,
        m,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _box_view(
    crop: NDArray[np.uint8],
    crop_hw: tuple[int, int],
    context: float,
    scale: float = 1.0,
    dx: float = 0.0,
    dy: float = 0.0,
    flip: bool = False,
) -> NDArray[np.uint8]:
    """The box out of a context crop, ``crop_hw``; ``scale``, ``dx`` and ``dy`` (shares of
    the box) move and grow the window, ``flip`` mirrors it."""
    h, w = crop_hw
    ch, cw = crop.shape[:2]
    bw, bh = cw / context * scale, ch / context * scale
    x0 = cw / 2 + dx * cw / context - bw / 2
    y0 = ch / 2 + dy * ch / context - bh / 2
    sx, sy = bw / w, bh / h
    m = np.array([[sx, 0, x0 + 0.5 * sx - 0.5], [0, sy, y0 + 0.5 * sy - 0.5]], dtype=np.float64)
    out = cv2.warpAffine(
        crop, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )  # fmt: skip
    return out[:, ::-1].copy() if flip else out


def centre_views(
    crops: NDArray[np.uint8], crop_hw: tuple[int, int], context: float
) -> NDArray[np.uint8]:
    """(N, h, w, 3): the boxes themselves, no augmentation (what is embedded)."""
    return np.stack([_box_view(c, crop_hw, context) for c in crops]) if len(crops) else (
        np.zeros((0, *crop_hw, 3), np.uint8)
    )  # fmt: skip


def shift_colours(
    crops: NDArray[np.uint8], hue: int, saturation: float, value: float
) -> NDArray[np.uint8]:
    """One HSV change for every crop: hue rotated by ``hue`` (OpenCV units, 0 to 179),
    saturation and value scaled and clipped."""
    if not len(crops):
        return crops
    n, h, w, _ = crops.shape
    hsv = cv2.cvtColor(crops.reshape(n * h, w, 3), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = np.mod(hsv[..., 0] + hue, 180)
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * value, 0, 255)
    bgr = cv2.cvtColor(hsv.round().astype(np.uint8), cv2.COLOR_HSV2BGR)
    return bgr.reshape(n, h, w, 3)


def augment_batch(
    crops: NDArray[np.uint8],
    crop_hw: tuple[int, int],
    context: float,
    aug: Augment,
    rng: np.random.Generator,
) -> NDArray[np.uint8]:
    """A training batch: one colour change for all crops (relations inside the frame
    stay), then per crop a shift, scale, flip and blur. Returns (N, h, w, 3) uint8."""
    hue = int(rng.integers(0, 180)) if aug.hue else 0
    sat = float(rng.uniform(*aug.saturation))
    val = float(rng.uniform(*aug.value))
    coloured = shift_colours(crops, hue, sat, val)
    out = []
    for c in coloured:
        view = _box_view(
            c,
            crop_hw,
            context,
            scale=float(rng.uniform(1 - aug.scale, 1 + aug.scale)),
            dx=float(rng.uniform(-aug.shift, aug.shift)),
            dy=float(rng.uniform(-aug.shift, aug.shift)),
            flip=bool(rng.random() < aug.flip),
        )
        if rng.random() < aug.blur_p:
            view = cv2.GaussianBlur(view, (3, 3), aug.blur_sigma)
        if aug.low_res_p > 0 and rng.random() < aug.low_res_p:
            view = shrink(view, float(rng.uniform(aug.low_res_min, 1.0)))
        out.append(view)
    return np.stack(out)


def shrink(view: NDArray[np.uint8], factor: float) -> NDArray[np.uint8]:
    """The view at ``factor`` of its size and back, as a box that many times smaller
    would look after the resize to the network's input."""
    h, w = view.shape[:2]
    small = cv2.resize(
        view, (max(1, round(w * factor)), max(1, round(h * factor))), interpolation=cv2.INTER_AREA
    )
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def to_tensor(views: NDArray[np.uint8]) -> torch.Tensor:
    """(N, h, w, 3) uint8 BGR to (N, 3, h, w) float32, about zero mean."""
    x = torch.from_numpy(np.ascontiguousarray(views)).permute(0, 3, 1, 2).float().contiguous()
    return (x / 255.0 - 0.5) / 0.25


# Network and loss ------------------------------------------------------------------


class TeamFeatureNet(nn.Module):
    """Conv blocks (3 by 3 conv, batch norm, ReLU; 2 by 2 max pool between blocks),
    global average pooling and a linear layer to a unit vector of ``dim``."""

    def __init__(self, channels: Sequence[int], dim: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c_in = 3
        for i, c in enumerate(channels):
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU()]
            if i < len(channels) - 1:
                layers.append(nn.MaxPool2d(2))
            c_in = c
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(c_in, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.body(x).mean(dim=(2, 3))), dim=1)


def supcon_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al. 2020, L_out) over one batch.

    Args:
        z: (N, D) unit vectors.
        labels: (N,) group of each; all of one match, so every pair is inside it.
        temperature: > 0.

    Returns:
        The mean over anchors with at least one positive; 0 if there is none.
    """
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = (z @ z.T / temperature).masked_fill(eye, float("-inf"))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    n_pos = pos.sum(dim=1)
    has = n_pos > 0
    if not bool(has.any()):
        return z.sum() * 0.0
    total = log_prob.masked_fill(~pos, 0.0).sum(dim=1)
    return -(total[has] / n_pos[has]).mean()


def frame_index(table: pd.DataFrame) -> dict[str, list[NDArray[np.int64]]]:
    """Per match, the positions in ``table`` of each frame's rows, frames in name order."""
    pos = pd.Series(np.arange(len(table)), index=table.index)
    out: dict[str, list[NDArray[np.int64]]] = {}
    for (match, _), g in table.groupby(["match", "image"], sort=True):
        out.setdefault(str(match), []).append(pos[g.index].to_numpy(np.int64))
    return out


def frame_batches(
    index: Mapping[str, Sequence[NDArray[np.int64]]], batch_frames: int, rng: np.random.Generator
) -> list[NDArray[np.int64]]:
    """One epoch: per match the frames shuffled and cut into batches of ``batch_frames``
    (the last one may be smaller), the batches of all matches shuffled together, so a
    batch never mixes matches. Each batch is row positions (see ``frame_index``)."""
    batches: list[NDArray[np.int64]] = []
    for match in sorted(index):
        frames = index[match]
        order = rng.permutation(len(frames))
        for k in range(0, len(order), batch_frames):
            batches.append(np.concatenate([frames[i] for i in order[k : k + batch_frames]]))
    return [batches[i] for i in rng.permutation(len(batches))]


def train_model(
    crops: NDArray[np.uint8],
    table: pd.DataFrame,
    cfg: TeamFeatureConfig,
    log: Callable[[str], None] = print,
) -> TeamFeatureNet:
    """Train one model on ``crops`` (rows of ``table``, positional) with fixed seeds.

    ``table`` needs ``match``, ``image`` and ``group``; the last epoch is the model.
    """
    t = cfg.train
    rng = np.random.default_rng(t.seed)
    torch.manual_seed(t.seed)
    device = torch.device(t.device)
    table = table.reset_index(drop=True)
    groups = torch.tensor(table["group"].map(GROUPS.index).to_numpy(np.int64))
    net = TeamFeatureNet(cfg.channels, cfg.dim).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=t.lr, weight_decay=t.weight_decay)
    index = frame_index(table)
    per_epoch = sum(-(-len(v) // t.batch_frames) for v in index.values())
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t.epochs * per_epoch)
    net.train()
    for epoch in range(t.epochs):
        start, losses = time.monotonic(), []
        for idx in frame_batches(index, t.batch_frames, rng):
            x = to_tensor(augment_batch(crops[idx], cfg.crop_hw, cfg.context, cfg.augment, rng))
            z = net(x.to(device))
            loss = supcon_loss(z, groups[idx].to(device), t.temperature)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
        log(f"    epoch {epoch + 1}/{t.epochs}: loss {np.mean(losses):.4f} "
            f"({time.monotonic() - start:.0f} s)")  # fmt: skip
    return net.eval()


@torch.no_grad()
def embed(
    net: TeamFeatureNet, crops: NDArray[np.uint8], cfg: TeamFeatureConfig, batch: int = 1024
) -> NDArray[np.float32]:
    """(N, dim) unit vectors of the boxes of ``crops`` (no augmentation)."""
    net.eval()
    device = next(net.parameters()).device
    out = [
        net(to_tensor(centre_views(crops[k : k + batch], cfg.crop_hw, cfg.context)).to(device))
        .cpu()
        .numpy()
        for k in range(0, len(crops), batch)
    ]
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, cfg.dim), np.float32)


def load_model(path: Path, cfg: TeamFeatureConfig, device: str = "cpu") -> TeamFeatureNet:
    net = TeamFeatureNet(cfg.channels, cfg.dim)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(torch.device(device)).eval()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# Training rows -------------------------------------------------------------------------


def label_rows(
    derived: pd.DataFrame, referees: pd.DataFrame, matches: Iterable[str]
) -> pd.DataFrame:
    """The boxes the feature sees, one row each (``CROP_COLUMNS`` but ``row``).

    Args:
        derived: ``derived.parquet`` of the labels config (MOT boxes with GSR role and side).
        referees: cleaned ``referee`` boxes of the pilots, with ``image`` and ``COORDS``.
        matches: the matches to take.

    Returns:
        Players and goalkeepers with group ``<role>_<side>``, then the referees of those
        matches' frames with group ``referee`` (no track, no side), in frame order.
    """
    keep = {str(m) for m in matches}
    people = derived[derived["match"].astype(str).isin(keep)].copy()
    bad = sorted(set(people["role"]) - {"player", "goalkeeper"}) + sorted(
        set(people["side"]) - {"left", "right"}
    )
    if bad:
        raise ValueError(f"derived: unexpected role or side {bad[0]!r}")
    people["match"] = people["match"].astype(str)
    people["group"] = people["role"] + "_" + people["side"]
    frame_of = people.drop_duplicates("image").set_index("image")[["match", "frame_idx"]]
    refs = referees[referees["image"].isin(frame_of.index)].copy()
    refs["match"] = frame_of.loc[refs["image"], "match"].to_numpy()
    refs["frame_idx"] = frame_of.loc[refs["image"], "frame_idx"].to_numpy()
    refs = refs.assign(mot_track=-1, role="referee", side="", group="referee")
    cols = [c for c in CROP_COLUMNS if c != "row"]
    rows = pd.concat([people[cols], refs[cols]], ignore_index=True)
    return rows.sort_values(["match", "frame_idx", "group"], kind="stable").reset_index(drop=True)


# Stage A -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Tracks:
    """Window tracks of one match: one row each (``window``, ``mot_track``, ``role``,
    ``side``, ``x_m`` the mean foot x) and their features (N, D)."""

    table: pd.DataFrame
    features: NDArray[np.float64]


def window_tracks(
    rows: pd.DataFrame, features: NDArray[np.floating], window_frames: int, unit: bool
) -> Tracks:
    """Players and goalkeepers of one match as tracks over blocks of ``window_frames``
    consecutive labelled frames.

    Args:
        rows: the match's crop rows with ``x_m`` (foot on the pitch), positional with
            ``features``; referees are left out.
        features: (N, D) per row.
        window_frames: frames per block.
        unit: the track feature is the unit-norm mean (learned) or the plain mean (HSV).
    """
    keep = rows["role"].isin(["player", "goalkeeper"]).to_numpy()
    r = rows[keep].reset_index(drop=True)
    f = np.asarray(features, dtype=np.float64)[keep]
    rank = {fr: i for i, fr in enumerate(sorted(r["frame_idx"].unique()))}
    r = r.assign(window=r["frame_idx"].map(rank) // window_frames)
    tab, feats = [], []
    for (w, t), g in r.groupby(["window", "mot_track"], sort=True):
        m = np.nanmean(f[g.index], axis=0)
        if unit:
            m = m / max(float(np.linalg.norm(m)), 1e-12)
        feats.append(m)
        tab.append({"window": int(w), "mot_track": int(t), "role": g["role"].iloc[0],
                    "side": g["side"].iloc[0], "x_m": float(g["x_m"].mean())})  # fmt: skip
    return Tracks(pd.DataFrame(tab), np.array(feats).reshape(len(tab), -1))


def _distances(f: NDArray[np.float64], centres: NDArray[np.float64], cosine: bool) -> NDArray:
    """(N, K) distances: cosine distance of unit vectors or Euclidean."""
    if cosine:
        return 1.0 - f @ centres.T
    return np.linalg.norm(f[:, None, :] - centres[None, :, :], axis=2)


def team_fit(
    f: NDArray[np.float64], kmeans: KMeansParams, cosine: bool
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """KMeans with k = 2; centres unit-norm for the learned feature. Returns centres
    (2, D) and labels (N,)."""
    km = kmeans.build(2).fit(f)
    c = km.cluster_centers_.astype(np.float64)
    if cosine:
        c = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
    return c, km.labels_.astype(np.int64)


def outlier_scores(f: NDArray[np.float64], centres: NDArray[np.float64], cosine: bool) -> NDArray:
    """Distance of each track to the nearer team centre."""
    return _distances(f, centres, cosine).min(axis=1)


def pick_keepers(
    tracks: pd.DataFrame,
    f: NDArray[np.float64],
    centres: NDArray[np.float64],
    tau: float,
    thirds_m: tuple[float, float],
    cosine: bool = True,
) -> NDArray[np.bool_]:
    """Passes 1 and 2 of step 8: the goalkeeper tracks.

    1. Per window and goal, among the tracks whose mean foot lies in that goal's third,
       the one farthest from both team centres is the goalkeeper if that distance is at
       least ``tau``.
    2. Per goal, the mean feature of the pass 1 picks is its goalkeeper's kit; in every
       window without a pick, the candidate nearest to that kit becomes the goalkeeper if
       it lies nearer to it than to both team centres.

    Returns:
        (N,) bool, positional with ``tracks``.
    """
    score = outlier_scores(f, centres, cosine)
    to_team = _distances(f, centres, cosine).min(axis=1)
    x = tracks["x_m"].to_numpy(float)
    windows = tracks["window"].to_numpy()
    picked = np.zeros(len(tracks), dtype=bool)
    in_goal = {0: x < thirds_m[0], 1: x >= thirds_m[1]}
    first: dict[int, dict[int, int]] = {0: {}, 1: {}}
    for goal in (0, 1):
        for w in np.unique(windows):
            cand = np.flatnonzero((windows == w) & in_goal[goal])
            if cand.size:
                best = int(cand[np.argmax(score[cand])])
                if score[best] >= tau:
                    first[goal][int(w)] = best
                    picked[best] = True
    for goal in (0, 1):
        if not first[goal]:
            continue
        kit = f[list(first[goal].values())].mean(axis=0, keepdims=True)
        if cosine:
            kit = kit / max(float(np.linalg.norm(kit)), 1e-12)
        to_kit = _distances(f, kit, cosine)[:, 0]
        for w in np.unique(windows):
            if int(w) in first[goal]:
                continue
            cand = np.flatnonzero((windows == w) & in_goal[goal] & ~picked)
            if cand.size:
                best = int(cand[np.argmin(to_kit[cand])])
                if to_kit[best] < to_team[best]:
                    picked[best] = True
    return picked


def window_keepers(
    tracks: pd.DataFrame,
    f: NDArray[np.float64],
    kmeans: KMeansParams,
    tau: float,
    thirds_m: tuple[float, float],
) -> dict[int, dict[int, int]]:
    """Step 8 (c) in the chain: the goalkeeper per window and goal of one half.

    Args:
        tracks: one row per track and window, ``window`` (the scored frame), ``uid`` and
            ``x_m`` (the track's mean foot x in that window).
        f: (N, D) unit-norm track features, positional with ``tracks``.
        kmeans, tau, thirds_m: the team fit, threshold and goal thirds.

    Returns:
        scored frame -> {goal (0 at x = 0, 1 at x = 105): uid}; a goal without a pick is
        absent.
    """
    if len(tracks) < 2:
        return {}
    centres, _ = team_fit(f, kmeans, cosine=True)
    picked = pick_keepers(tracks, f, centres, tau, thirds_m, cosine=True)
    out: dict[int, dict[int, int]] = {}
    for r in tracks[picked].itertuples():
        goal = 0 if r.x_m < thirds_m[0] else 1
        out.setdefault(int(r.window), {})[goal] = int(r.uid)
    return out


def side_purity(labels: NDArray[np.int64], sides: NDArray[np.str_]) -> float:
    """Share of tracks whose cluster, named by the majority, is their side."""
    if not len(labels):
        return float("nan")
    right = np.mean(labels == (sides == "right").astype(np.int64))
    return float(max(right, 1 - right))


def keeper_counts(picked: NDArray[np.bool_], roles: NDArray[np.str_]) -> dict[str, float]:
    is_gk = roles == "goalkeeper"
    tp = float((picked & is_gk).sum())
    precision = tp / picked.sum() if picked.any() else float("nan")
    recall = tp / is_gk.sum() if is_gk.any() else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"picks": float(picked.sum()), "precision": precision, "recall": recall, "f1": f1}


def f1_curve(
    tracks: Tracks, kmeans: KMeansParams, taus: NDArray[np.float64], thirds_m: tuple[float, float]
) -> NDArray[np.float64]:
    """Goalkeeper F1 of the learned feature at each threshold of ``taus``."""
    centres, _ = team_fit(tracks.features, kmeans, cosine=True)
    roles = tracks.table["role"].to_numpy()
    f1 = []
    for t in taus:
        picked = pick_keepers(tracks.table, tracks.features, centres, float(t), thirds_m)
        f1.append(keeper_counts(picked, roles)["f1"])
    return np.array(f1)


def choose_tau(curves: Sequence[NDArray[np.float64]], taus: NDArray[np.float64]) -> float:
    """The threshold with the highest mean F1 over the folds; the smallest on a tie."""
    mean = np.mean(np.vstack(curves), axis=0)
    return float(taus[int(np.argmax(mean))])


def stage_a_rows(
    variant: str,
    learned: Tracks,
    hsv: Tracks,
    kmeans: KMeansParams,
    tau: float,
    thirds_m: tuple[float, float],
) -> list[dict[str, Any]]:
    """Stage A on one match: for both features field purity (KMeans k = 2 over all
    tracks) and the goalkeepers' ROC AUC on the outlier score; for the learned feature
    also the picks at ``tau`` and field purity after refitting without them."""
    rows: list[dict[str, Any]] = []
    for feature, tr, cosine in (("learned", learned, True), ("hsv", hsv, False)):
        roles = tr.table["role"].to_numpy()
        sides = tr.table["side"].to_numpy()
        field = roles == "player"
        centres, labels = team_fit(tr.features, kmeans, cosine)
        is_gk = (roles == "goalkeeper").astype(int)
        auc = (
            float(roc_auc_score(is_gk, outlier_scores(tr.features, centres, cosine)))
            if 0 < is_gk.sum() < len(is_gk)
            else float("nan")
        )
        rows += [
            {
                "metric": f"{feature}_field_purity",
                "value": side_purity(labels[field], sides[field]),
            },
            {"metric": f"{feature}_goalkeeper_auc", "value": auc},
        ]
        if feature != "learned":
            continue
        picked = pick_keepers(tr.table, tr.features, centres, tau, thirds_m, cosine)
        rows += [{"metric": f"learned_goalkeeper_{k}", "value": v}
                 for k, v in keeper_counts(picked, roles).items()]  # fmt: skip
        rest = ~picked
        centres2, _ = team_fit(tr.features[rest], kmeans, cosine)
        labels2 = _distances(tr.features, centres2, cosine).argmin(axis=1)
        rows.append({"metric": "learned_field_purity_refit",
                     "value": side_purity(labels2[field & rest], sides[field & rest])})  # fmt: skip
    rows += [
        {"metric": "n_tracks", "value": float(len(learned.table))},
        {"metric": "n_goalkeeper_tracks",
         "value": float((learned.table["role"] == "goalkeeper").sum())},
    ]  # fmt: skip
    return [{"check": "stage_a", "variant": variant, **r} for r in rows]


def gate_rows(rows: Sequence[Mapping[str, Any]], folds: Sequence[str]) -> list[dict[str, Any]]:
    """The gate after stage A: over the held-out train matches, the mean field purity
    and the mean goalkeeper AUC of the learned feature both above the HSV reference's."""
    value = {(r["variant"], r["metric"]): float(r["value"]) for r in rows}
    out, met = [], True
    for metric in ("field_purity", "goalkeeper_auc"):
        learned = float(np.mean([value[(m, f"learned_{metric}")] for m in folds]))
        hsv = float(np.mean([value[(m, f"hsv_{metric}")] for m in folds]))
        ok = bool(learned > hsv)
        met = met and ok
        out += [
            {"check": "gate", "variant": "folds", "metric": f"learned_{metric}", "value": learned},
            {"check": "gate", "variant": "folds", "metric": f"hsv_{metric}", "value": hsv},
            {"check": "gate", "variant": "folds", "metric": f"{metric}_above", "value": float(ok)},
        ]
    out.append({"check": "gate", "variant": "folds", "metric": "met", "value": float(met)})
    return out


def cut_crops(
    images: Mapping[str, Path], rows: pd.DataFrame, cfg: TeamFeatureConfig, band: HsvCrop
) -> tuple[NDArray[np.uint8], NDArray[np.float64]]:
    """Every row's context crop and the torso HSV mean of its box (step 3d's feature),
    reading each frame once.

    Returns:
        (N, round(h * context), round(w * context), 3) uint8 crops and (N, 3) HSV means,
        positional with ``rows``.
    """
    out_h, out_w = (int(round(v * cfg.context)) for v in cfg.crop_hw)
    crops = np.zeros((len(rows), out_h, out_w, 3), np.uint8)
    hsv = np.full((len(rows), 3), np.nan)
    pos = pd.Series(np.arange(len(rows)), index=rows.index)
    for image, g in rows.groupby("image", sort=False):
        frame = cv2.imread(str(images[image]))
        if frame is None:
            raise FileNotFoundError(images[image])
        xyxy = g[COORDS].to_numpy(np.float64)
        for k, box, xywh in zip(pos[g.index], xyxy, thesis_xywh(xyxy), strict=True):
            crops[k] = context_crop(frame, box, cfg.crop_hw, cfg.context)
            hsv[k] = jersey_hsv(frame, xywh, band)
    return crops, hsv
