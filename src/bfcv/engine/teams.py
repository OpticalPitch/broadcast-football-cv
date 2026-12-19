"""Teams stage: a team for every tracklet (``docs/plans/ACTIVE.md``, step 1.6, section 5.5).

The stage reads ``tracklets`` and the video and writes ``tracklet_teams``: one row per
tracklet with its team (A, B, referee or unknown), the stage's role, the margin between
the two team prototypes and the reason for the label.

1. Sampler. Per tracklet up to ``candidates`` rows, evenly spaced. A candidate is usable
   when its box is at least ``min_box_h_px`` tall and its torso band has pixels. It is
   occluded when the other person boxes of its frame cover more than ``occlusion_share``
   of its torso band (the sum of their intersections with the band, capped at the band:
   an upper bound of their union). At most ``crops`` usable candidates (unoccluded ones
   with ``occlusion_filter``) are used, evenly spaced.
2. Features of the torso band (``crop``): ``hsv``, the mean HSV (``team.jersey_hsv``, the
   thesis feature); ``colour``, the grass-masked Lab a by b histogram (H1g,
   ``team_embedding.ColourHistEmbedder``); ``dinov2``, DINOv2-small's pooled embedding
   (``team_embedding.HfImageEmbedder``, local weights pinned by SHA-256, on CPU);
   ``dinov2_colour``, the two side by side (H1g's rule: unit means, joined, divided by
   the square root of two). A tracklet's feature is the mean over its crops (unit length
   for embeddings and histograms; HSV raw, as the thesis).
3. Fit. The fit set: player tracklets in shots of ``fit_shot_types``, with at least
   ``fit_min_crops`` crops and at least ``fit_min_s`` long. UMAP (when set and the fit set
   has ``min_tracks``) and KMeans with two clusters on the fit set give two prototypes;
   every other tracklet with a feature is placed by UMAP's ``transform``. ``scope: shot``
   fits each shot with at least ``shot_min_fit`` fit tracklets on its own and aligns its
   two clusters to the run's by the nearer feature means (the cheaper of the two
   pairings); other shots use the run's prototypes.
4. Labels, in this order: the detector's referee is ``referee`` (``referee_class``); a
   tracklet with fewer than ``n_min`` crops is unknown (``few_crops``); no fit, unknown
   (``no_fit``); with ``referee_kit``, a tracklet nearer the mean of the run's referee
   tracklets than to both prototypes is a referee (``referee_kit``); an outlier (its
   distance to the nearer prototype over the ``outlier_quantile`` of the fit set's own,
   in its space) is handled by ``keeper``: ``none`` keeps its team, ``unknown`` makes team
   and role unknown (``outlier``), ``side`` takes the side vote below (``keeper_side``,
   role goalkeeper) or else unknown; a margin under ``margin_min`` is unknown
   (``low_margin``); otherwise the nearer prototype's team (``kit``). A tracklet the
   detector called a goalkeeper takes the keeper path whether or not it is an outlier.
5. Side vote: in each frame of a keeper candidate where both teams have at least
   ``side_min_players`` tracklets labelled by kit, the team whose median foot x lies
   nearer the candidate's foot x gets the vote; the majority team with at least
   ``side_min_share`` of the votes, else none.
6. Names: A is the cluster of the fitted tracklet with the smallest ``track_id``. A and B
   hold within a run only.
7. Cut (``split``, off by default; section 5.18). Every player tracklet gets a crop every
   ``every_s`` seconds. Each unoccluded crop's place on the line between the two teams' mean
   features (+1 at A's, -1 at B's, limited to that range) is evidence worth ``every_s``
   seconds; the tracklet is cut where its kit changes and both sides carry at least
   ``evidence_s``. The parts are placed in the same fit (nothing is fitted again) and get
   steps 4 to 6 on their own crops; every other tracklet keeps its label exactly.
   ``tracklet_teams`` then holds one row per part, with the tracklet's ``track_id`` and
   the part's frames.

The margin is ``(d_far - d_near) / (d_far + d_near)`` in the clustering space, in [0, 1]:
a raw score, not a probability. Module-level imports are core dependencies only;
transformers and umap are imported inside ``team_embedding`` when a feature needs them.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv import registry
from bfcv.engine import schema
from bfcv.engine.run import EngineError, Stage, StageContext
from bfcv.interfaces import Image
from bfcv.team import HsvCrop, KMeansParams, jersey_hsv, thesis_xywh
from bfcv.team_embedding import (
    ColourHistConfig,
    ColourHistEmbedder,
    CropBand,
    UmapParams,
    crop_box,
    sample_rows,
)

FEATURES = ("hsv", "colour", "dinov2", "dinov2_colour")
KINDS: dict[str, tuple[str, ...]] = {
    "hsv": ("hsv",),
    "colour": ("colour",),
    "dinov2": ("dinov2",),
    "dinov2_colour": ("dinov2", "colour"),
}
SCOPES = ("run", "shot")
KEEPER_RULES = ("none", "unknown", "side")
MODEL_FILE = "model.safetensors"
BOX = ["x1_px", "y1_px", "x2_px", "y2_px"]
TEAM_NAMES = ("A", "B")

KEYS = frozenset(
    {
        "feature",
        "scope",
        "crop",
        "candidates",
        "crops",
        "min_box_h_px",
        "occlusion_share",
        "occlusion_filter",
        "n_min",
        "margin_min",
        "fit_min_crops",
        "fit_min_s",
        "fit_shot_types",
        "shot_min_fit",
        "referee_kit",
        "outlier_quantile",
        "keeper",
        "side_min_players",
        "side_min_share",
        "colour",
        "umap",
        "kmeans",
        "model",
        "batch_size",
        "reader",
        "split",
    }
)
REQUIRED = frozenset({"feature", "kmeans"})
TORSO = {"x_lo": 0.25, "x_hi": 0.75, "y_lo": 0.15, "y_hi": 0.45}


@dataclass(frozen=True)
class ModelRef:
    """A local Hugging Face model folder and the SHA-256 of its weight file."""

    dir: str
    sha256: str

    def path(self) -> Path:
        """The folder, with ``~`` and variables expanded, its weights checked.

        Raises:
            EngineError: if a variable is unset.
            registry.RegistryError: if the weight file is missing or has another hash.
        """
        expanded = os.path.expandvars(os.path.expanduser(self.dir))
        if "$" in expanded:
            raise EngineError(f"teams: model dir has an unset variable: {self.dir}")
        folder = Path(expanded)
        registry.pinned_weights(folder / MODEL_FILE, self.sha256)
        return folder


@dataclass(frozen=True)
class SplitParams:
    """``evidence_s``: seconds of clear evidence both sides of a cut need; ``every_s``: one
    crop per this many seconds."""

    evidence_s: float
    every_s: float = 0.4

    def __post_init__(self) -> None:
        if not 0 < self.every_s <= self.evidence_s:
            raise EngineError("teams: split needs 0 < every_s <= evidence_s")

    @classmethod
    def from_dict(cls, d: Any) -> SplitParams:
        if not isinstance(d, Mapping) or not {"evidence_s"} <= set(d) <= {"evidence_s", "every_s"}:
            raise EngineError("teams: split needs evidence_s and at most every_s beside it")
        return cls(**{k: float(v) for k, v in d.items()})


@dataclass(frozen=True)
class TeamParams:
    """The stage's parameters (module docstring)."""

    feature: str
    kmeans: KMeansParams
    scope: str = "run"
    crop: CropBand = field(default_factory=lambda: CropBand(**TORSO))
    candidates: int = 16
    crops: int = 8
    min_box_h_px: float = 24.0
    occlusion_share: float = 0.3
    occlusion_filter: bool = False
    n_min: int = 1
    margin_min: float = 0.0
    fit_min_crops: int = 3
    fit_min_s: float = 1.0
    fit_shot_types: tuple[str, ...] = ("main_wide",)
    shot_min_fit: int = 6
    referee_kit: bool = False
    outlier_quantile: float | None = None
    keeper: str = "none"
    side_min_players: int = 3
    side_min_share: float = 0.7
    colour: ColourHistConfig | None = None
    umap: UmapParams | None = None
    model: ModelRef | None = None
    batch_size: int = 32
    reader: str = "seek"
    split: SplitParams | None = None

    @property
    def kinds(self) -> tuple[str, ...]:
        return KINDS[self.feature]

    @classmethod
    def from_dict(cls, d: Any) -> TeamParams:
        """Raises ``EngineError`` on a missing, unknown or bad key."""
        if not isinstance(d, Mapping):
            raise EngineError("teams: parameters must be a mapping")
        if unknown := sorted(set(d) - KEYS):
            raise EngineError(f"teams: unknown keys {unknown}; known: {sorted(KEYS)}")
        if missing := sorted(REQUIRED - set(d)):
            raise EngineError(f"teams: missing keys {missing}")
        feature = str(d["feature"])
        if feature not in FEATURES:
            raise EngineError(f"teams: feature must be one of {FEATURES}")
        km = d["kmeans"]
        try:
            kmeans = KMeansParams(
                n_clusters=int(km["n_clusters"]),
                n_init=int(km["n_init"]),
                random_state=int(km["random_state"]),
                init=str(km["init"]),
                max_iter=int(km["max_iter"]),
                tol=float(km["tol"]),
                algorithm=str(km["algorithm"]),
            )
            colour = ColourHistConfig.from_dict(d["colour"]) if d.get("colour") else None
            umap = (
                UmapParams(**{k: int(v) for k, v in d["umap"].items()}) if d.get("umap") else None
            )
            model = (
                ModelRef(str(d["model"]["dir"]), str(d["model"]["sha256"]).lower())
                if (d.get("model"))
                else None
            )
            crop = CropBand(**{k: float(v) for k, v in (d.get("crop") or TORSO).items()})
        except (KeyError, TypeError, ValueError) as err:
            raise EngineError(f"teams: bad sub-section: {err}") from err
        q = d.get("outlier_quantile")
        p = cls(
            feature=feature,
            kmeans=kmeans,
            scope=str(d.get("scope", "run")),
            crop=crop,
            candidates=int(d.get("candidates", 16)),
            crops=int(d.get("crops", 8)),
            min_box_h_px=float(d.get("min_box_h_px", 24.0)),
            occlusion_share=float(d.get("occlusion_share", 0.3)),
            occlusion_filter=bool(d.get("occlusion_filter", False)),
            n_min=int(d.get("n_min", 1)),
            margin_min=float(d.get("margin_min", 0.0)),
            fit_min_crops=int(d.get("fit_min_crops", 3)),
            fit_min_s=float(d.get("fit_min_s", 1.0)),
            fit_shot_types=tuple(str(s) for s in d.get("fit_shot_types", ["main_wide"])),
            shot_min_fit=int(d.get("shot_min_fit", 6)),
            referee_kit=bool(d.get("referee_kit", False)),
            outlier_quantile=None if q is None else float(q),
            keeper=str(d.get("keeper", "none")),
            side_min_players=int(d.get("side_min_players", 3)),
            side_min_share=float(d.get("side_min_share", 0.7)),
            colour=colour,
            umap=umap,
            model=model,
            batch_size=int(d.get("batch_size", 32)),
            reader=str(d.get("reader", "seek")),
            split=SplitParams.from_dict(d["split"]) if d.get("split") is not None else None,
        )
        p.check()
        return p

    def check(self) -> None:
        if self.kmeans.n_clusters != 2:
            raise EngineError("teams: kmeans.n_clusters must be 2 (two teams)")
        if self.scope not in SCOPES:
            raise EngineError(f"teams: scope must be one of {SCOPES}")
        if self.keeper not in KEEPER_RULES:
            raise EngineError(f"teams: keeper must be one of {KEEPER_RULES}")
        if "colour" in self.kinds and self.colour is None:
            raise EngineError(f"teams: feature {self.feature} needs colour")
        if "dinov2" in self.kinds and self.model is None:
            raise EngineError(f"teams: feature {self.feature} needs model")
        if not 1 <= self.crops <= self.candidates:
            raise EngineError("teams: need 1 <= crops <= candidates")
        if self.n_min < 1 or self.fit_min_crops < 1 or self.shot_min_fit < 2:
            raise EngineError("teams: n_min and fit_min_crops at least 1, shot_min_fit 2")
        if not 0 <= self.margin_min < 1 or not 0 < self.occlusion_share <= 1:
            raise EngineError("teams: margin_min in [0, 1), occlusion_share in (0, 1]")
        if self.outlier_quantile is not None and not 0 < self.outlier_quantile < 1:
            raise EngineError("teams: outlier_quantile in (0, 1) or null")
        if self.keeper != "none" and self.outlier_quantile is None:
            raise EngineError("teams: a keeper rule needs outlier_quantile")
        if not 0.5 <= self.side_min_share <= 1 or self.side_min_players < 1:
            raise EngineError("teams: side_min_share in [0.5, 1], side_min_players at least 1")
        if self.split is not None and (
            self.scope != "run" or self.keeper != "none" or self.referee_kit
        ):
            raise EngineError("teams: split needs scope run, keeper none and no referee_kit")
        bad = set(self.fit_shot_types) - set(schema.SHOT_TYPES)
        if bad:
            raise EngineError(f"teams: unknown shot types {sorted(bad)}")


def check_params(params: Mapping[str, Any]) -> None:
    TeamParams.from_dict(params)


def weights(params: Mapping[str, Any]) -> tuple[str, ...]:
    p = TeamParams.from_dict(params)
    return (p.model.sha256,) if p.model is not None and "dinov2" in p.kinds else ()


# ---------------------------------------------------------------------------------------
# Sampler


def band_box(box: NDArray[np.float64], band: CropBand) -> NDArray[np.float64]:
    """The torso band of xyxy boxes, (N, 4) xyxy."""
    w, h = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
    return np.column_stack(
        [
            box[:, 0] + band.x_lo * w,
            box[:, 1] + band.y_lo * h,
            box[:, 0] + band.x_hi * w,
            box[:, 1] + band.y_hi * h,
        ]
    )


def occluded_share(rows: pd.DataFrame, picked: NDArray[np.intp], band: CropBand) -> NDArray:
    """For rows ``picked`` of ``rows`` (``frame``, ``track_id``, box), the share of their
    torso band covered by the other boxes of their frame: the sum of the intersections,
    capped at 1."""
    out = np.zeros(len(picked))
    boxes = rows[BOX].to_numpy(np.float64)
    frames = rows["frame"].to_numpy()
    by_frame = pd.Series(np.arange(len(rows))).groupby(frames).indices
    bands = band_box(boxes[picked], band)
    for i, (k, b) in enumerate(zip(picked, bands, strict=True)):
        others = by_frame[frames[k]]
        others = others[others != k]
        area = (b[2] - b[0]) * (b[3] - b[1])
        if not len(others) or area <= 0:
            continue
        o = boxes[others]
        w = np.minimum(o[:, 2], b[2]) - np.maximum(o[:, 0], b[0])
        h = np.minimum(o[:, 3], b[3]) - np.maximum(o[:, 1], b[1])
        inter = (np.clip(w, 0, None) * np.clip(h, 0, None)).sum()
        out[i] = min(1.0, inter / area)
    return out


def candidates(
    rows: pd.DataFrame, params: TeamParams, counts: Mapping[int, int] | None = None
) -> pd.DataFrame:
    """The sampler's candidates of ``rows`` (``frame``, ``track_id``, box; frames unique
    within the rows given): ``track_id``, ``frame``, box, ``usable``, ``occluded``, in
    track then frame order. ``row`` is the candidate's index in ``rows``. ``counts`` gives
    the number per tracklet instead of ``params.candidates``; one it does not name gets
    none."""
    rows = rows.reset_index(drop=True)
    order = np.lexsort((rows["frame"].to_numpy(), rows["track_id"].to_numpy()))
    tid = rows["track_id"].to_numpy()[order]
    starts = np.flatnonzero(np.r_[True, tid[1:] != tid[:-1]])
    ends = np.r_[starts[1:], len(tid)]
    spans = zip(starts, ends, strict=True)
    if counts is None:
        wanted = [(s, e, params.candidates) for s, e in spans]
    else:
        wanted = [(s, e, counts[int(tid[s])]) for s, e in spans if int(tid[s]) in counts]
    parts = [order[sample_rows(np.arange(s, e), n)] for s, e, n in wanted]
    picked = np.concatenate(parts) if parts else np.zeros(0, dtype=np.intp)
    out = rows.loc[picked, ["track_id", "frame", *BOX]].reset_index(drop=True)
    out.insert(0, "row", picked)
    h = out["y2_px"] - out["y1_px"]
    out["usable"] = (h >= params.min_box_h_px).to_numpy()
    out["occluded"] = occluded_share(rows, picked, params.crop) > params.occlusion_share
    return out


# ---------------------------------------------------------------------------------------
# Features


class Embedder:
    """Features of crops by kind; DINOv2 built on first use."""

    def __init__(self, params: TeamParams) -> None:
        self._params = params
        self._colour = ColourHistEmbedder(params.colour) if params.colour else None
        self._dino: Any = None
        self.seconds: dict[str, float] = {"crop": 0.0, "hsv": 0.0, "colour": 0.0, "dinov2": 0.0}

    def _dinov2(self) -> Any:
        if self._dino is None:
            from bfcv.team_embedding import HfImageEmbedder, HfModel

            assert self._params.model is not None
            folder = self._params.model.path()
            self._dino = HfImageEmbedder(
                HfModel(repo_id=str(folder), revision="local"), local_files_only=True
            )
        return self._dino

    def embed(self, kind: str, crops: list[Image]) -> NDArray[np.float64]:
        start = time.perf_counter()
        if kind == "colour":
            assert self._colour is not None
            out = self._colour.embed(crops) if crops else np.zeros((0, 0))
        elif kind == "dinov2":
            model, size = self._dinov2(), self._params.batch_size
            parts = [model.embed(crops[i : i + size]) for i in range(0, len(crops), size)]
            out = np.concatenate(parts) if parts else np.zeros((0, 0))
        else:
            raise EngineError(f"teams: no embedder for {kind}")
        self.seconds[kind] += time.perf_counter() - start
        return out


def crop_features(
    cands: pd.DataFrame,
    images: Iterable[tuple[int, Image]],
    kinds: Sequence[str],
    params: TeamParams,
    embedder: Embedder,
) -> dict[str, NDArray[np.float64]]:
    """Per kind, (len(cands), D) features of the usable candidates (NaN rows elsewhere).

    Args:
        images: ``(frame, BGR image)`` for every frame of the candidates, any order;
            each image is used once and dropped.
    """
    xywh = thesis_xywh(cands[BOX].to_numpy(np.float64))
    hsv_crop = HsvCrop(params.crop.x_lo, params.crop.x_hi, params.crop.y_lo, params.crop.y_hi)
    by_frame = pd.Series(np.arange(len(cands))).groupby(cands["frame"].to_numpy()).indices
    usable = cands["usable"].to_numpy().copy()
    crops: dict[int, Image] = {}
    hsv = np.full((len(cands), 3), np.nan)
    for frame, image in images:
        start = time.perf_counter()
        for k in by_frame.get(frame, ()):
            if not usable[k]:
                continue
            crop = crop_box(image, xywh[k], params.crop)
            if crop is None or crop.size == 0:
                usable[k] = False
                continue
            crops[int(k)] = np.ascontiguousarray(crop)
        embedder.seconds["crop"] += time.perf_counter() - start
        if "hsv" in kinds:
            start = time.perf_counter()
            for k in by_frame.get(frame, ()):
                if usable[k]:
                    hsv[k] = jersey_hsv(image, xywh[k], hsv_crop)
            embedder.seconds["hsv"] += time.perf_counter() - start
    cands["usable"] = usable
    keys = sorted(crops)
    out: dict[str, NDArray[np.float64]] = {}
    for kind in kinds:
        if kind == "hsv":
            out[kind] = hsv
            continue
        emb = embedder.embed(kind, [crops[k] for k in keys])
        full = np.full((len(cands), emb.shape[1] if len(keys) else 1), np.nan)
        if len(keys):
            full[keys] = emb
        out[kind] = full
    return out


def tracklet_features(
    cands: pd.DataFrame,
    feats: Mapping[str, NDArray[np.float64]],
    params: TeamParams,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]:
    """Per tracklet of the candidates: ids, the feature (NaN row without a crop) and the
    number of crops used (module docstring, steps 1 and 2)."""
    ok = cands["usable"].to_numpy(dtype=bool, copy=True)
    if params.occlusion_filter:
        ok &= ~cands["occluded"].to_numpy(bool)
    for kind in params.kinds:
        ok &= ~np.isnan(feats[kind]).any(axis=1)
    tids = cands["track_id"].to_numpy(np.int64)
    ids = np.unique(tids)
    by_tid = pd.Series(np.arange(len(cands))).groupby(tids).indices
    dims = [feats[k].shape[1] for k in params.kinds]
    x = np.full((len(ids), sum(dims)), np.nan)
    n = np.zeros(len(ids), dtype=np.int64)
    for i, t in enumerate(ids):
        rows = by_tid[t]
        rows = sample_rows(rows[ok[rows]], params.crops)
        n[i] = len(rows)
        if not len(rows):
            continue
        parts = []
        for kind in params.kinds:
            mean = feats[kind][rows].mean(axis=0)
            if kind != "hsv":
                norm = np.linalg.norm(mean)
                mean = mean / norm if norm > 0 else mean
            parts.append(mean)
        x[i] = parts[0] if len(parts) == 1 else np.concatenate(parts) / np.sqrt(len(parts))
    return ids, x, n


# ---------------------------------------------------------------------------------------
# Fit


@dataclass(frozen=True)
class Fit:
    """Each tracklet's place relative to the two prototypes, before any label rule.

    Attributes:
        cluster: 0 or 1 (run numbering), -1 without a feature or without a fit.
        d_near, d_far: distances to the nearer and the farther prototype (NaN for none).
        rank: share of its space's fit set whose own nearer distance is at most this
            tracklet's (the outlier test compares it with ``outlier_quantile``).
        d_ref: distance to the mean of the run's referee tracklets (NaN for none).
        fitted: in the fit set.
        names: cluster to team name (A, B).
        means: (2, D) mean feature of the fit set's tracklets per cluster; none without a fit.
        space: the run's fitted space, to place more features in it.
    """

    track_id: NDArray[np.int64]
    cluster: NDArray[np.int64]
    d_near: NDArray[np.float64]
    d_far: NDArray[np.float64]
    rank: NDArray[np.float64]
    d_ref: NDArray[np.float64]
    fitted: NDArray[np.bool_]
    names: dict[int, str]
    means: NDArray[np.float64] | None = None
    space: Any = None


class _Space:
    """UMAP (optional) and KMeans with two clusters, fitted on some points."""

    def __init__(self, x: NDArray, params: TeamParams) -> None:
        self._reducer = None
        um = params.umap
        if um is not None and len(x) >= um.min_tracks:
            from bfcv.team_embedding import require_embedding_group

            require_embedding_group("umap")
            import umap

            self._reducer = umap.UMAP(
                n_components=um.n_components,
                n_neighbors=min(um.n_neighbors, len(x) - 1),
                random_state=um.random_state,
            )
            coords = self._reducer.fit_transform(x).astype(np.float64)
        else:
            coords = np.asarray(x, dtype=np.float64)
        km = params.kmeans.build(2).fit(coords)
        self.centres = km.cluster_centers_.astype(np.float64)
        self.fit_coords = coords
        self.labels = km.labels_.astype(np.int64)

    def place(self, x: NDArray) -> NDArray[np.float64]:
        if not len(x):
            return np.zeros((0, self.centres.shape[1]))
        if self._reducer is None:
            return np.asarray(x, dtype=np.float64)
        return self._reducer.transform(x).astype(np.float64)


def _distances(coords: NDArray, centres: NDArray) -> NDArray[np.float64]:
    return np.linalg.norm(coords[:, None, :] - centres[None, :, :], axis=2)


def fit_teams(
    track_id: NDArray[np.int64],
    x: NDArray[np.float64],
    role: Sequence[str],
    fittable: NDArray[np.bool_],
    shot_id: NDArray[np.int64],
    params: TeamParams,
) -> Fit:
    """Prototypes and every tracklet's distances to them (module docstring, step 3).

    Args:
        x: features, NaN rows for tracklets without one.
        role: the detector's role per tracklet.
        fittable: tracklets that may enter the fit set by shot type, crops and length.
    """
    n = len(track_id)
    role = np.asarray(role, dtype=object)
    has = ~np.isnan(x).any(axis=1)
    player = (role != "referee") & (role != "goalkeeper")
    assignable = has & player
    fit_mask = assignable & fittable
    referee = has & (role == "referee")
    cluster = np.full(n, -1, dtype=np.int64)
    d_near = np.full(n, np.nan)
    d_far = np.full(n, np.nan)
    rank = np.full(n, np.nan)
    d_ref = np.full(n, np.nan)
    if fit_mask.sum() < 2:
        return Fit(track_id, cluster, d_near, d_far, rank, d_ref, fit_mask, {})
    place = assignable | (has & ~player)

    def fill(sel: NDArray[np.bool_], fit_sel: NDArray[np.bool_], order: Sequence[int]) -> _Space:
        """Fit a space on ``fit_sel``, place ``sel``; clusters renumbered by ``order``."""
        space = _Space(x[fit_sel], params)
        idx = np.flatnonzero(sel)
        coords = space.place(x[idx])
        fit_idx = np.flatnonzero(fit_sel)
        pos = {int(k): i for i, k in enumerate(fit_idx)}
        for j, k in enumerate(idx):
            if int(k) in pos:  # the fit set keeps its own coordinates
                coords[j] = space.fit_coords[pos[int(k)]]
        d = _distances(coords, space.centres)[:, list(order)]
        own = np.sort(_distances(space.fit_coords, space.centres).min(axis=1))
        cluster[idx] = d.argmin(axis=1)
        d_near[idx] = d.min(axis=1)
        d_far[idx] = d.max(axis=1)
        rank[idx] = np.searchsorted(own, d_near[idx], side="right") / len(own)
        ref = referee & sel
        if ref.any():
            ref_coords = coords[np.isin(idx, np.flatnonzero(ref))]
            d_ref[idx] = np.linalg.norm(coords - ref_coords.mean(axis=0), axis=1)
        return space

    run_space = fill(place, fit_mask, (0, 1))
    run_cluster = cluster.copy()
    if params.scope == "shot":
        for shot in np.unique(shot_id):
            in_shot = shot_id == shot
            shot_fit = fit_mask & in_shot
            if shot_fit.sum() < params.shot_min_fit:
                continue
            # The shot's clusters, numbered by the nearer run cluster's raw feature mean.
            space = _Space(x[shot_fit], params)
            means_run = [x[fit_mask & (run_cluster == c)].mean(axis=0) for c in (0, 1)]
            means_shot = [x[shot_fit][space.labels == c].mean(axis=0) for c in (0, 1)]
            cost = np.array([[np.linalg.norm(s - r) for r in means_run] for s in means_shot])
            order = (0, 1) if cost[0, 0] + cost[1, 1] <= cost[0, 1] + cost[1, 0] else (1, 0)
            # order[j] = shot cluster that plays run cluster j
            fill(place & in_shot, shot_fit, order)
            if params.referee_kit and not (referee & in_shot).any() and referee.any():
                d_ref[in_shot] = np.nan  # no referee seen in this shot's own space
    first = np.flatnonzero(fit_mask)[np.argmin(track_id[fit_mask])]
    a = int(run_cluster[first])
    names = {a: TEAM_NAMES[0], 1 - a: TEAM_NAMES[1]}
    means = np.stack([x[fit_mask & (run_cluster == c)].mean(axis=0) for c in (0, 1)])
    return Fit(track_id, cluster, d_near, d_far, rank, d_ref, fit_mask, names, means, run_space)


# ---------------------------------------------------------------------------------------
# Labels


def side_vote(
    rows: pd.DataFrame,
    teams: Mapping[int, str],
    targets: Iterable[int],
    min_players: int,
    min_share: float,
    x_col: str = "foot_x_px",
) -> dict[int, str | None]:
    """The side vote of each target tracklet (module docstring, step 5).

    Args:
        rows: ``frame``, ``track_id`` and ``x_col`` for every tracked box (frames unique
            within the rows given).
        teams: tracklets labelled A or B by kit.
    """
    team_of = rows["track_id"].map(teams)
    labelled = rows.assign(team=team_of)[team_of.notna()]
    medians = labelled.groupby(["frame", "team"])[x_col].agg(["median", "size"])
    medians = medians[medians["size"] >= min_players]["median"].unstack("team")
    out: dict[int, str | None] = {}
    for t in targets:
        own = rows[rows["track_id"] == t][["frame", x_col]].set_index("frame")[x_col]
        votes: list[str] = []
        if set(TEAM_NAMES) <= set(medians.columns):
            m = medians.reindex(own.index).dropna()
            if len(m):
                x = own.loc[m.index].to_numpy()
                da = np.abs(m["A"].to_numpy() - x)
                db = np.abs(m["B"].to_numpy() - x)
                votes = np.where(da <= db, "A", "B").tolist()
        if not votes:
            out[int(t)] = None
            continue
        share_a = votes.count("A") / len(votes)
        if share_a >= min_share:
            out[int(t)] = "A"
        elif 1 - share_a >= min_share:
            out[int(t)] = "B"
        else:
            out[int(t)] = None
    return out


def label(
    fit: Fit,
    role: Sequence[str],
    n_crops: NDArray[np.int64],
    params: TeamParams,
    vote: Callable[[Mapping[int, str], Sequence[int]], Mapping[int, str | None]] | None = None,
) -> pd.DataFrame:
    """``track_id``, ``team``, ``role``, ``team_conf_raw``, ``reason``, ``n_crops``,
    ``fitted`` of every tracklet (module docstring, step 4).

    Args:
        vote: the side vote, given the kit labels and the keeper candidates; needed with
            ``keeper: side``.
    """
    n = len(fit.track_id)
    det_role = np.asarray(role, dtype=object)
    team = np.full(n, "unknown", dtype=object)
    out_role = np.where(det_role == "unknown", "player", det_role).astype(object)
    reason = np.full(n, "", dtype=object)
    with np.errstate(invalid="ignore", divide="ignore"):
        margin = (fit.d_far - fit.d_near) / (fit.d_far + fit.d_near)
    margin = np.where(np.isfinite(margin), margin, np.where(fit.cluster >= 0, 0.0, np.nan))
    keeper_candidates: list[int] = []
    q = params.outlier_quantile
    for i in range(n):
        if det_role[i] == "referee":
            team[i], out_role[i], reason[i] = "referee", "referee", "referee_class"
            continue
        if n_crops[i] < params.n_min:
            team[i], reason[i] = "unknown", "few_crops"
            out_role[i] = "unknown" if det_role[i] == "goalkeeper" else out_role[i]
            continue
        if det_role[i] == "goalkeeper":
            keeper_candidates.append(i)
            continue
        if fit.cluster[i] < 0:
            team[i], reason[i] = "unknown", "no_fit"
            continue
        if params.referee_kit and fit.d_ref[i] < fit.d_near[i]:
            team[i], out_role[i], reason[i] = "referee", "referee", "referee_kit"
            continue
        if params.keeper != "none" and q is not None and fit.rank[i] > q:
            keeper_candidates.append(i)
            continue
        if margin[i] < params.margin_min:
            team[i], reason[i] = "unknown", "low_margin"
            continue
        team[i], reason[i] = fit.names[int(fit.cluster[i])], "kit"
    votes: Mapping[int, str | None] = {}
    if keeper_candidates and params.keeper == "side":
        if vote is None:
            raise EngineError("teams: keeper side needs the side vote")
        kit = {int(fit.track_id[i]): str(team[i]) for i in range(n) if reason[i] == "kit"}
        votes = vote(kit, [int(fit.track_id[i]) for i in keeper_candidates])
    for i in keeper_candidates:
        side = votes.get(int(fit.track_id[i]))
        if side is not None:
            team[i], out_role[i], reason[i] = side, "goalkeeper", "keeper_side"
        else:
            team[i], out_role[i], reason[i] = "unknown", "unknown", "outlier"
    conf = np.where(fit.cluster >= 0, margin, np.nan)
    return pd.DataFrame(
        {
            "track_id": fit.track_id,
            "team": team.astype(str),
            "role": out_role.astype(str),
            "team_conf_raw": np.clip(conf, 0.0, 1.0),
            "reason": reason.astype(str),
            "n_crops": n_crops.astype(np.int64),
            "fitted": fit.fitted.astype(bool),
        }
    )


# ---------------------------------------------------------------------------------------
# Cutting a tracklet where its kit changes team (module docstring, step 7)


def split_candidates(
    rows: pd.DataFrame, params: TeamParams, split: SplitParams, fps: float
) -> pd.DataFrame:
    """``candidates`` every ``every_s`` seconds of the tracklets long enough to be cut."""
    g = rows.groupby("track_id")["frame"]
    seconds = (g.max() - g.min()) / fps
    long = seconds[seconds >= 2 * split.evidence_s]
    counts = {int(t): round(s / split.every_s) + 1 for t, s in long.items()}
    return candidates(rows, params, counts)


def crop_vectors(
    feats: Mapping[str, NDArray[np.float64]], params: TeamParams
) -> NDArray[np.float64]:
    """Each crop's feature in the space of ``tracklet_features``."""
    parts = [feats[k] for k in params.kinds]
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1) / np.sqrt(len(parts))


def kit_scores(fit: Fit, x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Each feature's place on the line between the two teams' mean features: +1 at A's,
    -1 at B's."""
    if fit.means is None:
        raise EngineError("teams: no fit to score crops against")
    a = next(c for c, name in fit.names.items() if name == TEAM_NAMES[0])
    half = (fit.means[a] - fit.means[1 - a]) / 2
    return (x - fit.means.mean(axis=0)) @ half / (half @ half)


def change_points(scores: NDArray[np.float64], split: SplitParams) -> list[int]:
    """Where the kit changes: the first crop of every later stretch.

    The division of the crops into stretches of team A (+) and team B (-) with the most
    evidence, each crop worth its score, limited to [-1, 1], times ``every_s``, each change
    costing ``2 * evidence_s``. So one change needs ``evidence_s`` on both its sides.
    """
    gain = np.clip(scores, -1.0, 1.0) * split.every_s
    cost = 2 * split.evidence_s - 1e-9
    best = np.zeros(2)  # evidence up to here, ending in team A, in team B
    came = np.zeros((len(gain), 2), dtype=np.int64)
    for i, v in enumerate(gain):
        for_state = best.copy()
        for k in (0, 1):
            switch = best[1 - k] - cost > best[k]
            came[i, k] = 1 - k if switch else k
            for_state[k] = max(best[k], best[1 - k] - cost) + (v if k == 0 else -v)
        best = for_state
    out: list[int] = []
    k = int(best[1] > best[0])
    for i in range(len(gain) - 1, 0, -1):
        if came[i, k] != k:
            out.append(i)
            k = int(came[i, k])
    return out[::-1]


def cut_frames(frames: NDArray[np.int64], points: Sequence[int]) -> list[int]:
    """The first frame of every later part, midway between the crops around the change."""
    return [int(frames[i - 1] + frames[i]) // 2 + 1 for i in points]


def cut_ids(
    track_id: Iterable[int], frame: Iterable[int], cuts: Mapping[int, Sequence[int]], next_id: int
) -> tuple[NDArray[np.int64], dict[int, int]]:
    """Every row's id after the cuts (the first part keeps its tracklet's id, later parts
    count up from ``next_id``) and the new ids' tracklets."""
    tid = np.array(track_id, dtype=np.int64)
    at = np.asarray(frame, dtype=np.int64)
    out = tid.copy()
    parent: dict[int, int] = {}
    for t in sorted(cuts):
        own = np.flatnonzero(tid == t)
        for first in sorted(cuts[t]):
            out[own[at[own] >= first]] = next_id
            parent[next_id] = int(t)
            next_id += 1
    return out, parent


def place_parts(fit: Fit, part_id: NDArray[np.int64], x: NDArray[np.float64]) -> Fit:
    """``fit`` with the parts of cut tracklets placed in its space: a part whose id it knows
    replaces that tracklet, the others follow at the end. Nothing is fitted again and no
    other tracklet moves."""
    if fit.space is None:
        raise EngineError("teams: no fit to place parts in")
    has = ~np.isnan(x).any(axis=1)
    cluster = np.full(len(x), -1, dtype=np.int64)
    near, far, rank = (np.full(len(x), np.nan) for _ in range(3))
    if has.any():
        d = _distances(fit.space.place(x[has]), fit.space.centres)
        own = np.sort(_distances(fit.space.fit_coords, fit.space.centres).min(axis=1))
        cluster[has], near[has], far[has] = d.argmin(axis=1), d.min(axis=1), d.max(axis=1)
        rank[has] = np.searchsorted(own, near[has], side="right") / len(own)
    at = {int(t): i for i, t in enumerate(fit.track_id)}
    known = np.array([int(t) in at for t in part_id], dtype=bool)
    to = np.array([at[int(t)] for t in part_id[known]], dtype=np.int64)

    def merged(old: NDArray, new: NDArray) -> NDArray:
        out = old.copy()
        out[to] = new[known]
        return np.concatenate([out, new[~known]])

    return Fit(
        merged(fit.track_id, np.asarray(part_id, dtype=np.int64)),
        merged(fit.cluster, cluster),
        merged(fit.d_near, near),
        merged(fit.d_far, far),
        merged(fit.rank, rank),
        merged(fit.d_ref, np.full(len(x), np.nan)),
        merged(fit.fitted, np.zeros(len(x), dtype=bool)),
        fit.names,
        fit.means,
        fit.space,
    )


@dataclass(frozen=True)
class Cut:
    """``track_id``: every row's id after the cuts; ``labels``: ``label``'s table of
    tracklets and parts; ``cuts``: per cut tracklet the first frames of its later parts;
    ``parent``: each new id's tracklet."""

    track_id: NDArray
    labels: pd.DataFrame
    cuts: dict[int, list[int]]
    parent: dict[int, int]


def split_tracklets(
    rows: pd.DataFrame,
    cands: pd.DataFrame,
    feats: Mapping[str, NDArray],
    fit: Fit,
    info: pd.DataFrame,
    n_crops: NDArray,
    params: TeamParams,
    split: SplitParams,
    next_id: int,
) -> Cut:
    """Cut one run's tracklets (module docstring, step 7).

    Args:
        rows: ``track_id``, ``frame``; a tracklet's frames are unique.
        cands, feats: the dense crops (``split_candidates``) and their features.
        info: ``track_id``, ``role``, in the fit's order, with ``n_crops`` of the fit.
    """
    role = dict(zip(info["track_id"].astype(int), info["role"], strict=True))
    x = crop_vectors(feats, params)
    clear = cands["usable"].to_numpy(bool) & ~cands["occluded"].to_numpy(bool)
    clear &= ~np.isnan(x).any(axis=1)
    frames = cands["frame"].to_numpy(np.int64)
    cuts: dict[int, list[int]] = {}
    for t, idx in cands.groupby("track_id", sort=True).indices.items():
        if role[int(t)] in ("referee", "goalkeeper"):
            continue
        own = idx[clear[idx]]
        if len(own) < 2:
            continue
        own = own[np.argsort(frames[own])]
        points = change_points(kit_scores(fit, x[own]), split)
        if points:
            cuts[int(t)] = cut_frames(frames[own], points)
    ids, parent = cut_ids(rows["track_id"], rows["frame"], cuts, next_id)
    roles = info["role"].tolist()
    if not cuts:
        return Cut(ids, label(fit, roles, n_crops, params), cuts, parent)
    mine = cands["track_id"].isin(cuts).to_numpy()
    part = cands[mine].reset_index(drop=True)
    part["track_id"], _ = cut_ids(part["track_id"], part["frame"], cuts, next_id)
    part_id, part_x, part_n = tracklet_features(
        part, {k: v[mine] for k, v in feats.items()}, params
    )
    placed = place_parts(fit, part_id, part_x)
    n_of = {**dict(zip(info["track_id"].astype(int), n_crops, strict=True)),
            **dict(zip(part_id.tolist(), part_n, strict=True))}  # fmt: skip
    all_ids = placed.track_id.tolist()
    labels = label(
        placed,
        [role[parent.get(t, t)] for t in all_ids],
        np.array([n_of[t] for t in all_ids], dtype=np.int64),
        params,
    )
    return Cut(ids, labels, cuts, parent)


# ---------------------------------------------------------------------------------------
# The stage


def tracklet_info(tracklets: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    """Per tracklet: ``shot_id``, ``first_frame``, ``last_frame``, ``duration_s``,
    ``role`` (the detector's) and ``shot_type``, by ``track_id``."""
    g = tracklets.groupby("track_id", sort=True)
    info = pd.DataFrame(
        {
            "shot_id": g["shot_id"].first(),
            "first_frame": g["frame"].min(),
            "last_frame": g["frame"].max(),
            "duration_s": g["t_s"].max() - g["t_s"].min(),
            "role": g["role"].first(),
        }
    ).reset_index()
    types = dict(zip(shots["shot_id"], shots["shot_type"], strict=True))
    info["shot_type"] = info["shot_id"].map(types).fillna("unknown")
    return info


def fittable_of(info: pd.DataFrame, n_crops: NDArray[np.int64], params: TeamParams) -> NDArray:
    return (
        info["shot_type"].isin(params.fit_shot_types).to_numpy()
        & (n_crops >= params.fit_min_crops)
        & (info["duration_s"].to_numpy() >= params.fit_min_s)
    )


def fit_info(
    info: pd.DataFrame, x: NDArray[np.float64], n_crops: NDArray[np.int64], params: TeamParams
) -> Fit:
    """One run's fit (``info`` and ``x`` in the same order)."""
    return fit_teams(
        info["track_id"].to_numpy(np.int64),
        x,
        info["role"].tolist(),
        fittable_of(info, n_crops, params),
        info["shot_id"].to_numpy(np.int64),
        params,
    )


def label_info(
    fit: Fit,
    info: pd.DataFrame,
    n_crops: NDArray[np.int64],
    rows: pd.DataFrame,
    params: TeamParams,
) -> pd.DataFrame:
    """The labels of one run's tracklets."""

    def vote(kit: Mapping[int, str], targets: Sequence[int]) -> Mapping[int, str | None]:
        return side_vote(rows, kit, targets, params.side_min_players, params.side_min_share)

    return label(fit, info["role"].tolist(), n_crops, params, vote)


def frame_images(
    video: Path, frames: pd.DataFrame, wanted: Iterable[int], reader: str
) -> Iterator[tuple[int, Image]]:
    """``(frame, image)`` of the processed frames ``wanted``, in frame order."""
    from bfcv.engine.detect import read_frames

    sel = frames[frames["frame"].isin(set(wanted))].sort_values("frame")
    images = read_frames(video, sel["source_frame"].tolist(), reader)
    yield from zip(sel["frame"].astype(int).tolist(), images, strict=True)


def teams_table(run_id: str, info: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    out = info[["shot_id", "track_id", "first_frame", "last_frame"]].merge(
        labels, on="track_id", validate="1:1"
    )
    out.insert(0, "run_id", run_id)
    cols = schema.TRACKLET_TEAMS.names
    if out.empty:
        return schema.empty_table("tracklet_teams")
    return out[cols]


def part_info(tracklets: pd.DataFrame, cut: Cut) -> pd.DataFrame:
    """Ids, shots and frames of every tracklet, a row per part of a cut one."""
    g = tracklets.groupby(cut.track_id, sort=True)
    return (
        pd.DataFrame(
            {
                "shot_id": g["shot_id"].first(),
                "first_frame": g["frame"].min(),
                "last_frame": g["frame"].max(),
            }
        )
        .rename_axis("track_id")
        .reset_index()
    )


def run(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
    params = TeamParams.from_dict(ctx.params)
    tracklets = ctx.table("tracklets")
    if tracklets.empty:
        return {"tracklet_teams": schema.empty_table("tracklet_teams")}
    info = tracklet_info(tracklets, ctx.table("shots"))
    embedder = Embedder(params)

    def features(cands: pd.DataFrame) -> dict[str, NDArray[np.float64]]:
        wanted = cands.loc[cands["usable"], "frame"].unique().tolist()
        images = frame_images(ctx.video, ctx.table("frames"), wanted, params.reader)
        return crop_features(cands, images, params.kinds, params, embedder)

    cands = candidates(tracklets, params)
    feats = features(cands)
    ids, x, n_crops = tracklet_features(cands, feats, params)
    if not np.array_equal(ids, info["track_id"].to_numpy()):
        raise EngineError("teams: candidates do not cover every tracklet")
    fit = fit_info(info, x, n_crops, params)
    if params.split is None or fit.means is None:
        labels = label_info(fit, info, n_crops, tracklets, params)
        return {"tracklet_teams": teams_table(ctx.run_id, info, labels)}
    # A pass of its own, so the fit's crops and their features stay as they are without it.
    dense = split_candidates(tracklets, params, params.split, float(ctx.source.processed_fps))
    next_id = int(tracklets["track_id"].max()) + 1
    cut = split_tracklets(
        tracklets, dense, features(dense), fit, info, n_crops, params, params.split, next_id
    )
    table = teams_table(ctx.run_id, part_info(tracklets, cut), cut.labels)
    table["track_id"] = [cut.parent.get(int(t), int(t)) for t in table["track_id"]]
    return {"tracklet_teams": table.sort_values(["track_id", "first_frame"], ignore_index=True)}


TEAMS = Stage(
    name="teams",
    version="1",
    outputs=("tracklet_teams",),
    run=run,
    needs=("ingest", "shots", "track"),
    keys=KEYS,
    weights=weights,
    check=check_params,
)
