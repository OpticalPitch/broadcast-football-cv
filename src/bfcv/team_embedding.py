"""Team assignment from appearance embeddings, behind `bfcv.interfaces.TeamAssigner`.

A1 replacement for the thesis HSV/KMeans assigner: a few full-box crops per track
go through an image encoder, each track gets the mean of its crop embeddings, and
KMeans with k=2 splits the tracks into the two teams. The recipe follows the
roboflow/sports ``TeamClassifier`` (MIT, SigLIP embeddings then KMeans k=2,
https://github.com/roboflow/sports); no code is taken from it.

The encoder is an adapter behind ``CropEmbedder``. ``SiglipEmbedder`` runs
``google/siglip-base-patch16-224`` (Apache 2.0) through ``transformers``, which is
imported only there.
"""

from __future__ import annotations

from collections.abc import Mapping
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
class EmbeddingTeamConfig:
    """Settings of ``EmbeddingKMeansTeamAssigner`` (``team`` section, ``method: siglip_kmeans``).

    Attributes:
        model: image encoder weights.
        crops_per_track: most crops embedded per track, evenly spaced over its rows.
        batch_size: crops per encoder forward pass.
        kmeans: clustering of the track embeddings; ``n_clusters`` is 2 for two teams.
    """

    model: HfModel
    crops_per_track: int
    batch_size: int
    kmeans: KMeansParams

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> EmbeddingTeamConfig:
        km = d["kmeans"]
        return cls(
            model=HfModel(repo_id=str(d["model"]["repo_id"]), revision=str(d["model"]["revision"])),
            crops_per_track=int(d["crops_per_track"]),
            batch_size=int(d["batch_size"]),
            kmeans=KMeansParams(
                n_clusters=int(km["n_clusters"]),
                n_init=int(km["n_init"]),
                random_state=int(km["random_state"]),
                init=str(km["init"]),
                max_iter=int(km["max_iter"]),
                tol=float(km["tol"]),
                algorithm=str(km["algorithm"]),
            ),
        )


def sample_rows(rows: NDArray[np.intp], n: int) -> NDArray[np.intp]:
    """At most ``n`` of ``rows``, evenly spaced, first and last included."""
    if len(rows) <= n:
        return rows
    return rows[np.linspace(0, len(rows) - 1, n).round().astype(np.intp)]


def crop_box(image: Image, bbox_xywh: NDArray[np.float32]) -> Image | None:
    """The full box, clipped to the image, or None if nothing is left."""
    x, y, w, h = bbox_xywh
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(image.shape[1], int(x + w)), min(image.shape[0], int(y + h))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


class EmbeddingKMeansTeamAssigner:
    """Team per track from the mean embedding of its crops, KMeans over tracks.

    Rows with ``track_id < 0`` get -1. ``features`` is (N, 0): embeddings are not
    stored with the detections.
    """

    def __init__(self, config: EmbeddingTeamConfig, embedder: CropEmbedder) -> None:
        self._config = config
        self._embedder = embedder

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
                crop = crop_box(image, xywh[k])
                if crop is not None:
                    crops[int(k)] = crop

        embed_rows = [k for k in all_rows.tolist() if k in crops]
        if not embed_rows:
            return TeamLabels(team=team, features=features)
        emb = self._embed([crops[k] for k in embed_rows])
        row_emb = dict(zip(embed_rows, emb, strict=True))

        tids, means = [], []
        for tid, rows in picked.items():
            vecs = [row_emb[k] for k in rows.tolist() if k in row_emb]
            if vecs:
                mean = np.mean(vecs, axis=0)
                tids.append(tid)
                means.append(mean / np.linalg.norm(mean))
        k = min(len(means), self._config.kmeans.n_clusters)
        labels = self._config.kmeans.build(k).fit_predict(np.array(means))
        for tid, label in zip(tids, labels, strict=True):
            team[track_id == tid] = int(label)
        return TeamLabels(team=team, features=features)

    def _embed(self, crops: list[Image]) -> NDArray[np.float64]:
        size = self._config.batch_size
        parts = [self._embedder.embed(crops[i : i + size]) for i in range(0, len(crops), size)]
        return np.concatenate(parts)


class SiglipEmbedder:
    """``CropEmbedder`` adapter for a SigLIP vision encoder on CPU.

    Crops are converted BGR to RGB, preprocessed by the model's image processor
    (resize to 224, normalise) and embedded with the pooled output, L2-normalised.
    """

    def __init__(self, model: HfModel, batch_size: int, *, local_files_only: bool = False) -> None:
        import torch
        from transformers import AutoImageProcessor, SiglipVisionModel

        kwargs = {"revision": model.revision, "local_files_only": local_files_only}
        self._torch = torch
        self._processor = AutoImageProcessor.from_pretrained(model.repo_id, **kwargs)
        self._model = SiglipVisionModel.from_pretrained(model.repo_id, **kwargs).eval()
        self._batch_size = batch_size

    def embed(self, crops: list[Image]) -> NDArray[np.float64]:
        rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops]
        with self._torch.no_grad():
            inputs = self._processor(images=rgb, return_tensors="pt")
            out = self._model(**inputs).pooler_output.numpy().astype(np.float64)
        return out / np.linalg.norm(out, axis=1, keepdims=True)
