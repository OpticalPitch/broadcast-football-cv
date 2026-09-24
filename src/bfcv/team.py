"""Team assignment behind `bfcv.interfaces.TeamAssigner`.

Ported in Step 0, cut point 2, from the thesis ``jersey_hsv``, ``fit_global_kmeans``
and ``assign_teams_global_consensus`` (``scripts/_pipeline_core.py`` @ ``v1.0-thesis``)
and the HSV sampling in ``run_optimized_clip``.

Thesis behaviour kept on purpose (fixed later in A1, measured through eval): KMeans
runs with k=3 and nothing merges the third cluster, so labels are 0, 1 or 2.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans

from bfcv.interfaces import Image, TeamLabels, Tracks


@dataclass(frozen=True)
class HsvCrop:
    """Torso band of a bounding box, as fractions of its width and height.

    Values must be Python floats: a NumPy float64 would promote the float32 box
    arithmetic to float64 and move crop edges off the thesis pixels.
    """

    x_lo: float
    x_hi: float
    y_lo: float
    y_hi: float


@dataclass(frozen=True)
class KMeansParams:
    """``sklearn.cluster.KMeans`` arguments, all passed explicitly."""

    n_clusters: int
    n_init: int
    random_state: int
    init: str
    max_iter: int
    tol: float
    algorithm: str

    def build(self, n_clusters: int) -> KMeans:
        return KMeans(
            n_clusters=n_clusters,
            n_init=self.n_init,
            random_state=self.random_state,
            init=self.init,
            max_iter=self.max_iter,
            tol=self.tol,
            algorithm=self.algorithm,
        )


@dataclass(frozen=True)
class HsvKMeansConfig:
    crop: HsvCrop
    kmeans: KMeansParams

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> HsvKMeansConfig:
        crop = {k: float(v) for k, v in d["crop"].items()}
        km = d["kmeans"]
        return cls(
            crop=HsvCrop(**crop),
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


def thesis_xywh(bbox_xyxy_px: NDArray[np.float64]) -> NDArray[np.float32]:
    """Rebuild the thesis float32 (x, y, w, h) boxes from xyxy.

    The thesis kept boxes as float32 ``[x, y, w, h]`` with ``w = x2 - x1`` computed in
    float32, and derived crops, foot points and ``x2_px = x + w`` from that. ``x + w``
    can differ from the detector's x2 in the last bit, so every consumer of box
    geometry goes through this helper.

    Args:
        bbox_xyxy_px: (N, 4) float64 holding float32 detector values (lossless).

    Returns:
        (N, 4) float32 ``[x, y, w, h]`` in pixels.
    """
    b = bbox_xyxy_px.astype(np.float32)
    x, y = b[:, 0], b[:, 1]
    w = b[:, 2] - b[:, 0]
    h = b[:, 3] - b[:, 1]
    return np.column_stack([x, y, w, h])


def jersey_hsv(image_bgr: Image, bbox_xywh: NDArray[np.float32], crop: HsvCrop) -> NDArray:
    """Mean HSV of a player's torso band.

    Args:
        image_bgr: (H, W, 3) uint8 BGR frame.
        bbox_xywh: (4,) float32 box ``[x, y, w, h]`` in pixels (see ``thesis_xywh``).
        crop: torso band fractions.

    Returns:
        (3,) float64 mean ``[H, S, V]`` in OpenCV ranges (H 0..179, S and V 0..255),
        or NaN if the band has no area.
    """
    x, y, w, h = bbox_xywh
    x1 = int(x + crop.x_lo * w)
    x2 = int(x + crop.x_hi * w)
    y1 = int(y + crop.y_lo * h)
    y2 = int(y + crop.y_hi * h)
    x1, y1 = max(0, x1), max(0, y1)
    x2 = min(image_bgr.shape[1] - 1, x2)
    y2 = min(image_bgr.shape[0] - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return np.array([np.nan, np.nan, np.nan])
    band = image_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    return hsv.reshape(-1, 3).mean(axis=0)


def fit_global_kmeans(
    track_hsv_samples: Mapping[int, list[NDArray]], params: KMeansParams
) -> tuple[NDArray[np.float64], dict[int, int]]:
    """Cluster tracks on their mean HSV.

    Args:
        track_hsv_samples: track_id -> HSV samples, in first-seen order. The order
            sets the KMeans row order and so the result.
        params: KMeans arguments. With fewer valid tracks than ``params.n_clusters``,
            k drops to the number of tracks.

    Returns:
        ``(centroids, label_map)``: (k, 3) float64 cluster centres and
        track_id -> cluster id. Both empty when no track has a valid sample.
    """
    track_ids: list[int] = []
    track_means: list[NDArray] = []
    for tid, samples in track_hsv_samples.items():
        if not samples:
            continue
        stacked = np.array(samples)
        valid_mask = ~np.isnan(stacked).any(axis=1)
        if not valid_mask.any():
            continue
        track_ids.append(tid)
        track_means.append(stacked[valid_mask].mean(axis=0))

    if not track_means:
        return np.empty((0, 3), dtype=np.float64), {}
    k = min(len(track_means), params.n_clusters)
    km = params.build(k)
    labels = km.fit_predict(np.array(track_means))
    label_map = {tid: int(lbl) for tid, lbl in zip(track_ids, labels, strict=True)}
    return km.cluster_centers_, label_map


def assign_teams_global_consensus(
    per_frame_labels: Mapping[int, Mapping[int, int]],
) -> dict[int, int]:
    """Most frequent label per track across frames, ties to the smallest label.

    Args:
        per_frame_labels: frame_idx -> {track_id: cluster id}.

    Returns:
        track_id -> consensus cluster id.
    """
    track_labels: dict[int, list[int]] = {}
    for frame_map in per_frame_labels.values():
        for track_id, label in frame_map.items():
            track_labels.setdefault(track_id, []).append(label)

    consensus: dict[int, int] = {}
    for track_id, labels in track_labels.items():
        counts = Counter(labels)
        max_count = max(counts.values())
        consensus[track_id] = min(lbl for lbl, cnt in counts.items() if cnt == max_count)
    return consensus


class HsvKMeansTeamAssigner:
    """Thesis team assignment: torso HSV, KMeans over track means, per-track consensus.

    ``assign`` expects player rows only (no referees), from every frame the clip
    should be fitted on. The thesis fits on all frames 1..250 that have a valid
    homography and labels the PC-window rows. Each track has one KMeans label, so
    the consensus over all fitted frames equals the thesis consensus over the window.
    """

    def __init__(self, config: HsvKMeansConfig) -> None:
        self._config = config

    def assign(self, tracks: Tracks, images: Mapping[int, Image]) -> TeamLabels:
        frame_idx = tracks.detections.frame_idx
        track_id = tracks.track_id
        xywh = thesis_xywh(tracks.detections.bbox_xyxy_px)

        features = np.full((len(tracks), 3), np.nan)
        samples: dict[int, list[NDArray]] = {}
        for frame in dict.fromkeys(frame_idx.tolist()):
            rows = np.flatnonzero(frame_idx == frame)
            image = images[frame]
            for k in rows:
                features[k] = jersey_hsv(image, xywh[k], self._config.crop)
                tid = int(track_id[k])
                if tid < 0:
                    continue
                if not np.isnan(features[k]).any():
                    samples.setdefault(tid, []).append(features[k])

        _centroids, label_map = fit_global_kmeans(samples, self._config.kmeans)

        per_frame_labels: dict[int, dict[int, int]] = {}
        for frame, tid in zip(frame_idx.tolist(), track_id.tolist(), strict=True):
            if tid in label_map:
                per_frame_labels.setdefault(frame, {})[tid] = label_map[tid]
        consensus = assign_teams_global_consensus(per_frame_labels)

        team = np.array([consensus.get(tid, -1) for tid in track_id.tolist()], dtype=np.int64)
        return TeamLabels(team=team, features=features)
