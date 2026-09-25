"""Embedding team assignment: crops per track, one embedding per track, KMeans."""

from collections.abc import Iterator, Mapping

import numpy as np
import pytest

from bfcv.interfaces import Detections, Image, TeamAssigner, Tracks
from bfcv.team_embedding import (
    EmbeddingKMeansTeamAssigner,
    EmbeddingTeamConfig,
    sample_rows,
)

RED, BLUE = (0, 0, 200), (200, 0, 0)  # BGR kits


class MeanColourEmbedder:
    """Stand-in for SigLIP: the mean BGR colour of a crop, unit norm."""

    def __init__(self) -> None:
        self.n_crops = 0

    def embed(self, crops: list[Image]) -> np.ndarray:
        self.n_crops += len(crops)
        out = np.array([c.reshape(-1, 3).mean(axis=0) for c in crops], dtype=np.float64)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class CountingFrames(Mapping[int, Image]):
    """Frames with coloured player boxes; counts decodes."""

    def __init__(self, boxes: dict[int, list[tuple[tuple[int, int, int, int], tuple]]]) -> None:
        self._boxes = boxes
        self.loads: list[int] = []

    def __getitem__(self, frame_idx: int) -> Image:
        self.loads.append(frame_idx)
        image = np.full((100, 200, 3), 60, dtype=np.uint8)
        for (x1, y1, x2, y2), colour in self._boxes[frame_idx]:
            image[y1:y2, x1:x2] = colour
        return image

    def __iter__(self) -> Iterator[int]:
        return iter(self._boxes)

    def __len__(self) -> int:
        return len(self._boxes)


CONFIG = EmbeddingTeamConfig.from_dict(
    {
        "method": "siglip_kmeans",
        "model": {"repo_id": "google/siglip-base-patch16-224", "revision": "abc"},
        "crops_per_track": 3,
        "batch_size": 4,
        "kmeans": {
            "n_clusters": 2,
            "n_init": 10,
            "random_state": 42,
            "init": "k-means++",
            "max_iter": 300,
            "tol": 1.0e-4,
            "algorithm": "lloyd",
        },
    }
)


def _scene(n_frames: int = 6) -> tuple[Tracks, CountingFrames]:
    """Tracks 1, 2 wear red, tracks 3, 4 blue; one untracked row (track -1) per frame."""
    players = [(1, (10, 10, 30, 60), RED), (2, (40, 10, 60, 60), RED),
               (3, (100, 10, 120, 60), BLUE), (4, (140, 10, 160, 60), BLUE),
               (-1, (170, 10, 190, 60), BLUE)]  # fmt: skip
    frame_idx, boxes, track_id = [], [], []
    per_frame: dict[int, list] = {}
    for f in range(1, n_frames + 1):
        for tid, box, colour in players:
            frame_idx.append(f)
            boxes.append(box)
            track_id.append(tid)
            per_frame.setdefault(f, []).append((box, colour))
    n = len(frame_idx)
    det = Detections(
        frame_idx=np.array(frame_idx, dtype=np.int64),
        bbox_xyxy_px=np.array(boxes, dtype=np.float64),
        score=np.ones(n),
        class_id=np.zeros(n, dtype=np.int64),
    )
    return Tracks(det, np.array(track_id, dtype=np.int64)), CountingFrames(per_frame)


def test_assigner_satisfies_the_interface() -> None:
    assert isinstance(EmbeddingKMeansTeamAssigner(CONFIG, MeanColourEmbedder()), TeamAssigner)


def test_kits_split_into_two_teams_one_label_per_track() -> None:
    tracks, frames = _scene()
    labels = EmbeddingKMeansTeamAssigner(CONFIG, MeanColourEmbedder()).assign(tracks, frames)
    by_track = {int(t): set(labels.team[tracks.track_id == t]) for t in (1, 2, 3, 4)}
    assert all(len(v) == 1 for v in by_track.values())
    assert by_track[1] == by_track[2] != by_track[3] == by_track[4]
    assert set(labels.team[tracks.track_id == -1]) == {-1}
    assert labels.features.shape == (len(tracks), 0)


def test_crops_per_track_are_capped_and_frames_decoded_once() -> None:
    tracks, frames = _scene(n_frames=6)
    embedder = MeanColourEmbedder()
    EmbeddingKMeansTeamAssigner(CONFIG, embedder).assign(tracks, frames)
    assert embedder.n_crops == 4 * 3  # four tracks, three crops each
    assert len(frames.loads) == len(set(frames.loads))


def test_sample_rows_is_evenly_spaced_and_deterministic() -> None:
    rows = np.array([5, 9, 13, 17, 21, 25, 29])
    assert list(sample_rows(rows, 3)) == [5, 17, 29]
    assert list(sample_rows(rows[:2], 3)) == [5, 9]


def test_fewer_tracks_than_clusters() -> None:
    tracks, frames = _scene(n_frames=1)
    keep = np.isin(tracks.track_id, [1, -1])
    one = Tracks(
        Detections(
            frame_idx=tracks.detections.frame_idx[keep],
            bbox_xyxy_px=tracks.detections.bbox_xyxy_px[keep],
            score=tracks.detections.score[keep],
            class_id=tracks.detections.class_id[keep],
        ),
        tracks.track_id[keep],
    )
    labels = EmbeddingKMeansTeamAssigner(CONFIG, MeanColourEmbedder()).assign(one, frames)
    assert list(labels.team) == [0, -1]


def test_no_tracks_gives_no_labels() -> None:
    tracks, frames = _scene(n_frames=1)
    untracked = Tracks(tracks.detections, np.full(len(tracks), -1, dtype=np.int64))
    labels = EmbeddingKMeansTeamAssigner(CONFIG, MeanColourEmbedder()).assign(untracked, frames)
    assert set(labels.team) == {-1}


def test_config_reads_model_and_kmeans() -> None:
    assert CONFIG.model.repo_id == "google/siglip-base-patch16-224"
    assert CONFIG.model.revision == "abc"
    assert (CONFIG.crops_per_track, CONFIG.batch_size) == (3, 4)
    assert CONFIG.kmeans.n_clusters == 2


def test_siglip_embedder_on_cached_model() -> None:
    from huggingface_hub.errors import LocalEntryNotFoundError

    from bfcv.team_embedding import SiglipEmbedder

    real = CONFIG.model.__class__(
        repo_id="google/siglip-base-patch16-224",
        revision="7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
    )
    try:
        embedder = SiglipEmbedder(real, batch_size=2, local_files_only=True)
    except (LocalEntryNotFoundError, OSError):
        pytest.skip("SigLIP is not in the Hugging Face cache")
    crops = [np.full((40, 20, 3), c, dtype=np.uint8) for c in (30, 120, 220)]
    out = embedder.embed(crops)
    assert out.shape == (3, 768) and out.dtype == np.float64
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, rtol=1e-6)
    np.testing.assert_array_equal(embedder.embed(crops), out)
