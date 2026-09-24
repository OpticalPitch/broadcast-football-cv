from pathlib import Path

import numpy as np
import pytest
from thesis_ref import pipeline_core as thesis

from bfcv.interfaces import Detections, TeamAssigner, Tracks
from bfcv.pipeline import load_config
from bfcv.team import (
    HsvKMeansTeamAssigner,
    assign_teams_global_consensus,
    fit_global_kmeans,
    jersey_hsv,
    thesis_xywh,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TEAM_CONFIG = load_config(REPO_ROOT / "configs" / "thesis_baseline.yaml").team


def _random_xyxy(rng: np.random.Generator, n: int, width: int, height: int) -> np.ndarray:
    x1 = rng.uniform(-30, width + 10, n)
    y1 = rng.uniform(-30, height + 10, n)
    w = rng.uniform(0, 80, n) * (rng.random(n) > 0.1)  # some zero-width boxes
    h = rng.uniform(0, 120, n)
    return np.column_stack([x1, y1, x1 + w, y1 + h]).astype(np.float32)


def _thesis_dets(xyxy: np.ndarray) -> np.ndarray:
    """The float32 [x, y, w, h, conf, id] array ``track_frame`` builds."""
    x, y = xyxy[:, 0], xyxy[:, 1]
    w = xyxy[:, 2] - xyxy[:, 0]
    h = xyxy[:, 3] - xyxy[:, 1]
    conf = np.full(len(xyxy), 0.5, dtype=np.float32)
    ids = np.arange(len(xyxy))
    return np.column_stack([x, y, w, h, conf, ids]).astype(np.float32)


def test_thesis_xywh_matches_track_frame_arrays() -> None:
    rng = np.random.default_rng(10)
    xyxy = _random_xyxy(rng, 500, 1920, 1080)
    expected = _thesis_dets(xyxy)[:, :4]
    actual = thesis_xywh(xyxy.astype(np.float64))
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)


def test_jersey_hsv_matches_thesis() -> None:
    rng = np.random.default_rng(10)
    image = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
    xyxy = _random_xyxy(rng, 400, 320, 240)
    dets = _thesis_dets(xyxy)
    ours = thesis_xywh(xyxy.astype(np.float64))
    n_nan = 0
    for k in range(len(dets)):
        expected = thesis.jersey_hsv(image, dets[k, :4])
        actual = jersey_hsv(image, ours[k], TEAM_CONFIG.crop)
        np.testing.assert_array_equal(actual, expected)
        n_nan += int(np.isnan(expected).any())
    assert 0 < n_nan < len(dets)


@pytest.mark.parametrize("n_tracks", [0, 1, 2, 3, 20])
def test_fit_global_kmeans_matches_thesis(n_tracks: int) -> None:
    rng = np.random.default_rng(n_tracks)
    samples: dict[int, list[np.ndarray]] = {}
    for tid in rng.permutation(100)[:n_tracks].tolist():
        rows = [rng.uniform(0, 255, 3) for _ in range(int(rng.integers(0, 6)))]
        if rows and rng.random() < 0.3:
            rows[0] = np.array([np.nan, np.nan, np.nan])
        samples[tid] = rows
    samples[999] = [np.array([np.nan, np.nan, np.nan])]  # only invalid samples

    expected_centroids, expected_map = thesis.fit_global_kmeans(samples)
    centroids, label_map = fit_global_kmeans(samples, TEAM_CONFIG.kmeans)
    assert label_map == expected_map
    np.testing.assert_array_equal(centroids, expected_centroids)


def test_consensus_matches_thesis_with_ties() -> None:
    rng = np.random.default_rng(10)
    per_frame = {
        frame: {int(t): int(rng.integers(0, 3)) for t in rng.choice(12, size=6, replace=False)}
        for frame in range(1, 32)
    }
    per_frame[40] = {77: 2}
    per_frame[41] = {77: 1}  # 1-1 tie, smallest label wins
    expected = thesis.assign_teams_global_consensus(per_frame)
    assert assign_teams_global_consensus(per_frame) == expected
    assert expected[77] == 1


def test_assigner_labels_rows_and_keeps_features() -> None:
    rng = np.random.default_rng(10)
    images = {f: rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8) for f in (1, 2)}
    xyxy = np.array(
        [[10, 10, 60, 110], [100, 20, 150, 120], [10, 10, 10, 10], [200, 30, 250, 130]],
        dtype=np.float32,
    )
    tracks = Tracks(
        detections=Detections(
            frame_idx=np.array([1, 1, 2, 2], dtype=np.int64),
            bbox_xyxy_px=np.vstack([xyxy[:2], xyxy[2:]]).astype(np.float64),
            score=np.ones(4),
            class_id=np.zeros(4, dtype=np.int64),
        ),
        track_id=np.array([5, 6, 5, -1], dtype=np.int64),
    )
    assigner = HsvKMeansTeamAssigner(TEAM_CONFIG)
    assert isinstance(assigner, TeamAssigner)
    labels = assigner.assign(tracks, images)
    assert labels.team[3] == -1  # untracked row
    assert labels.team[0] == labels.team[2]  # one label per track
    assert np.isnan(labels.features[2]).all()  # zero-area box
    assert np.isfinite(labels.features[[0, 1, 3]]).all()
