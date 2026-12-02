"""Team assignment from appearance embeddings, behind `bfcv.interfaces.TeamAssigner`.

A1 replacement for the thesis HSV/KMeans assigner: a few crops per track (full box
or a band of it) go through an image encoder, each track gets the mean of its crop
embeddings, optionally UMAP reduces them per clip, and KMeans with k=2 splits the
tracks into the two teams. The recipe follows the roboflow/sports
``TeamClassifier`` (MIT, SigLIP embeddings, UMAP, KMeans k=2,
https://github.com/roboflow/sports); no code is taken from it.

The encoder is an adapter behind ``CropEmbedder``. ``HfImageEmbedder`` runs a
Hugging Face vision encoder (SigLIP or DINOv2, both Apache 2.0) through
``transformers``, which is imported only there. ``transformers``, torchvision,
Pillow and ``umap-learn`` are the opt-in ``embedding`` dependency group; the rest of
the module runs on the core dependencies. ``ColourHistEmbedder`` (H1g) is a
second feature of the same crops that does not depend on their size; with it a
track's feature is the two side by side.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from bfcv.interfaces import Image, TeamLabels, Tracks
from bfcv.team import KMeansParams, thesis_xywh


class CropEmbedder(Protocol):
    def embed(self, crops: list[Image]) -> NDArray[np.float64]:
        """(n, D) unit-norm embeddings of ``n`` BGR uint8 crops."""
        ...


@dataclass(frozen=True)
class HfModel:
    """Hugging Face model pinned to one commit."""

    repo_id: str
    revision: str


@dataclass(frozen=True)
class CropBand:
    """Part of the box that is embedded, as fractions of its width (x) and height (y)."""

    x_lo: float = 0.0
    x_hi: float = 1.0
    y_lo: float = 0.0
    y_hi: float = 1.0


@dataclass(frozen=True)
class UmapParams:
    """UMAP of the track embeddings of one clip before KMeans.

    Attributes:
        n_components: output dimensions.
        n_neighbors: neighbourhood size, capped at the number of tracks minus one.
        random_state: seed; with it UMAP runs single-threaded and is deterministic.
        min_tracks: clips with fewer tracks skip UMAP.
    """

    n_components: int
    n_neighbors: int
    random_state: int
    min_tracks: int


@dataclass(frozen=True)
class ColourHistConfig:
    """Settings of ``ColourHistEmbedder`` (``team.colour``).

    Attributes:
        bins: bins per axis of the Lab ``a`` by ``b`` histogram.
        grass_hue_lo, grass_hue_hi: OpenCV HSV hue range (0 to 179) of grass.
        grass_min_sat, grass_min_val: a pixel in the hue range is grass only with a
            saturation and a value over these (0 to 255).
    """

    bins: int
    grass_hue_lo: int
    grass_hue_hi: int
    grass_min_sat: int
    grass_min_val: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ColourHistConfig:
        return cls(**{k: int(v) for k, v in d.items()})


@dataclass(frozen=True)
class EmbeddingTeamConfig:
    """Settings of ``EmbeddingKMeansTeamAssigner`` (``team`` section, ``method: embedding_kmeans``).

    Attributes:
        model: image encoder weights.
        crop: band of the box that is embedded; the full box by default.
        crops_per_track: most crops embedded per track, evenly spaced over its rows.
        batch_size: crops per encoder forward pass.
        umap: reduction before KMeans, or None for KMeans on the embeddings.
        kmeans: clustering of the track embeddings; ``n_clusters`` is 2 for two teams.
        colour: H1g, a colour histogram of the same crops next to the embedding, or
            None for the embedding alone.
    """

    model: HfModel
    crop: CropBand
    crops_per_track: int
    batch_size: int
    umap: UmapParams | None
    kmeans: KMeansParams
    colour: ColourHistConfig | None = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> EmbeddingTeamConfig:
        km = d["kmeans"]
        um = d.get("umap")
        return cls(
            model=HfModel(repo_id=str(d["model"]["repo_id"]), revision=str(d["model"]["revision"])),
            crop=CropBand(**{k: float(v) for k, v in (d.get("crop") or {}).items()}),
            crops_per_track=int(d["crops_per_track"]),
            batch_size=int(d["batch_size"]),
            umap=None if um is None else UmapParams(**{k: int(v) for k, v in um.items()}),
            kmeans=KMeansParams(
                n_clusters=int(km["n_clusters"]),
                n_init=int(km["n_init"]),
                random_state=int(km["random_state"]),
                init=str(km["init"]),
                max_iter=int(km["max_iter"]),
                tol=float(km["tol"]),
                algorithm=str(km["algorithm"]),
            ),
            colour=ColourHistConfig.from_dict(d["colour"]) if d.get("colour") else None,
        )


def sample_rows(rows: NDArray[np.intp], n: int) -> NDArray[np.intp]:
    """At most ``n`` of ``rows``, evenly spaced, first and last included."""
    if len(rows) <= n:
        return rows
    return rows[np.linspace(0, len(rows) - 1, n).round().astype(np.intp)]


def crop_box(image: Image, bbox_xywh: NDArray[np.float32], band: CropBand) -> Image | None:
    """``band`` of the box, clipped to the image, or None if the box has no area.

    The band is cut from the clipped box and keeps at least one pixel per side.
    """
    x, y, w, h = bbox_xywh
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(image.shape[1], int(x + w)), min(image.shape[0], int(y + h))
    if x2 <= x1 or y2 <= y1:
        return None
    box = image[y1:y2, x1:x2]
    bh, bw = box.shape[:2]
    r0, c0 = int(band.y_lo * bh), int(band.x_lo * bw)
    return box[r0 : max(int(band.y_hi * bh), r0 + 1), c0 : max(int(band.x_hi * bw), c0 + 1)]


def require_embedding_group(*modules: str) -> None:
    """Fail with the install command if a module of the ``embedding`` group is missing.

    transformers imports without torchvision and Pillow and fails only when an image
    processor loads, deep inside ``from_pretrained``; checking up front says why.
    """
    # A spec without an origin is a bare namespace package: a folder left behind by an
    # uninstall (macOS writes .DS_Store into it), not the package.
    missing = [m for m in modules if getattr(importlib.util.find_spec(m), "origin", None) is None]
    if missing:
        raise ImportError(
            f"{', '.join(missing)} not installed: embedding team assignment needs the "
            "`embedding` dependency group (uv sync --group embedding)"
        )


def reduce_dims(vectors: NDArray[np.float64], params: UmapParams | None) -> NDArray[np.float64]:
    """UMAP of one clip's track embeddings, or the embeddings unchanged."""
    if params is None or len(vectors) < params.min_tracks:
        return vectors
    require_embedding_group("umap")
    import umap

    reducer = umap.UMAP(
        n_components=params.n_components,
        n_neighbors=min(params.n_neighbors, len(vectors) - 1),
        random_state=params.random_state,
    )
    return reducer.fit_transform(vectors).astype(np.float64)


class EmbeddingKMeansTeamAssigner:
    """Team per track from the mean embedding of its crops, KMeans over tracks.

    Rows with ``track_id < 0`` get -1. ``features`` is (N, 0): embeddings are not
    stored with the detections.

    With ``extra`` embedders a track has one unit-length mean per embedder; its
    feature is these side by side, divided by the square root of their number.
    """

    def __init__(
        self,
        config: EmbeddingTeamConfig,
        embedder: CropEmbedder,
        extra: Sequence[CropEmbedder] = (),
    ) -> None:
        self._config = config
        self._embedders = (embedder, *extra)

    def assign(self, tracks: Tracks, images: Mapping[int, Image]) -> TeamLabels:
        track_id = tracks.track_id
        frame_idx = tracks.detections.frame_idx
        xywh = thesis_xywh(tracks.detections.bbox_xyxy_px)
        team = np.full(len(tracks), -1, dtype=np.int64)
        features = np.empty((len(tracks), 0))

        # Rows to embed per track, then decode each frame once for all its crops.
        picked: dict[int, NDArray[np.intp]] = {}
        for tid in np.unique(track_id[track_id >= 0]):
            rows = np.flatnonzero(track_id == tid)
            rows = rows[np.argsort(frame_idx[rows], kind="stable")]
            picked[int(tid)] = sample_rows(rows, self._config.crops_per_track)
        if not picked:
            return TeamLabels(team=team, features=features)
        all_rows = np.sort(np.concatenate(list(picked.values())))
        crops: dict[int, Image] = {}
        for frame in dict.fromkeys(frame_idx[all_rows].tolist()):
            image = images[frame]
            for k in all_rows[frame_idx[all_rows] == frame]:
                crop = crop_box(image, xywh[k], self._config.crop)
                if crop is not None:
                    crops[int(k)] = crop

        embed_rows = [k for k in all_rows.tolist() if k in crops]
        if not embed_rows:
            return TeamLabels(team=team, features=features)
        embedded = [crops[k] for k in embed_rows]
        row_pos = {k: i for i, k in enumerate(embed_rows)}
        embeddings = [self._embed(embedder, embedded) for embedder in self._embedders]

        tids, means = [], []
        for tid, rows in picked.items():
            at = [row_pos[k] for k in rows.tolist() if k in row_pos]
            if at:
                parts = []
                for emb in embeddings:
                    mean = np.mean(emb[at], axis=0)
                    parts.append(mean / np.linalg.norm(mean))
                tids.append(tid)
                means.append(
                    parts[0] if len(parts) == 1 else np.concatenate(parts) / np.sqrt(len(parts))
                )
        k = min(len(means), self._config.kmeans.n_clusters)
        points = reduce_dims(np.array(means), self._config.umap)
        labels = self._config.kmeans.build(k).fit_predict(points)
        for tid, label in zip(tids, labels, strict=True):
            team[track_id == tid] = int(label)
        return TeamLabels(team=team, features=features)

    def _embed(self, embedder: CropEmbedder, crops: list[Image]) -> NDArray[np.float64]:
        size = self._config.batch_size
        parts = [embedder.embed(crops[i : i + size]) for i in range(0, len(crops), size)]
        return np.concatenate(parts)


class ColourHistEmbedder:
    """``CropEmbedder`` of the crop's colours: a Lab ``a`` by ``b`` histogram.

    Pixels that are grass (HSV hue in the grass range, saturated and bright enough)
    are left out; a crop that is all grass keeps every pixel. The histogram is
    L1-normalised and its square root taken, which makes it unit length. Unlike an
    image encoder it does not depend on how large the crop is.
    """

    def __init__(self, config: ColourHistConfig) -> None:
        self._config = config

    def embed(self, crops: list[Image]) -> NDArray[np.float64]:
        c = self._config
        out = np.empty((len(crops), c.bins * c.bins))
        for i, crop in enumerate(crops):
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
            lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
            grass = (
                (hsv[:, 0] >= c.grass_hue_lo)
                & (hsv[:, 0] <= c.grass_hue_hi)
                & (hsv[:, 1] > c.grass_min_sat)
                & (hsv[:, 2] > c.grass_min_val)
            )
            kept = lab[~grass] if not grass.all() else lab
            hist, _, _ = np.histogram2d(
                kept[:, 1], kept[:, 2], bins=c.bins, range=[[0, 256], [0, 256]]
            )
            root = np.sqrt(hist.ravel() / hist.sum())
            out[i] = root / np.linalg.norm(root)
        return out


class HfImageEmbedder:
    """``CropEmbedder`` adapter for a Hugging Face vision encoder on CPU.

    SigLIP checkpoints load their vision tower only; other models (DINOv2) load
    with ``AutoModel``. Crops are converted BGR to RGB, preprocessed by the model's
    image processor and embedded with the pooled output, L2-normalised.
    """

    def __init__(self, model: HfModel, *, local_files_only: bool = False) -> None:
        require_embedding_group("transformers", "torchvision", "PIL")
        import torch
        from transformers import AutoConfig, AutoImageProcessor, AutoModel, SiglipVisionModel

        kwargs = {"revision": model.revision, "local_files_only": local_files_only}
        model_type = AutoConfig.from_pretrained(model.repo_id, **kwargs).model_type
        loader = SiglipVisionModel if model_type == "siglip" else AutoModel
        self._torch = torch
        self._processor = AutoImageProcessor.from_pretrained(model.repo_id, **kwargs)
        self._model = loader.from_pretrained(model.repo_id, **kwargs).eval()

    def embed(self, crops: list[Image]) -> NDArray[np.float64]:
        rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops]
        with self._torch.no_grad():
            inputs = self._processor(images=rgb, return_tensors="pt")
            out = self._model(**inputs).pooler_output.numpy().astype(np.float64)
        return out / np.linalg.norm(out, axis=1, keepdims=True)
