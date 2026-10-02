from collections.abc import Mapping

import numpy as np
import pytest

from bfcv.interfaces import (
    BallPosition,
    BallTrack,
    BallTracker,
    BallTrackFilter,
    Calibrator,
    Detections,
    Detector,
    Homographies,
    Image,
    TeamAssigner,
    TeamLabels,
    Tracker,
    Tracks,
)


def _detections(n: int = 3) -> Detections:
    return Detections(
        frame_idx=np.arange(n, dtype=np.int64),
        bbox_xyxy_px=np.zeros((n, 4), dtype=np.float64),
        score=np.ones(n, dtype=np.float64),
        class_id=np.zeros(n, dtype=np.int64),
    )


def _homographies(t: int = 2) -> Homographies:
    return Homographies(
        clip_id="clip",
        frame_idx=np.arange(t, dtype=np.int64),
        H=np.tile(np.eye(3), (t, 1, 1)),
        valid=np.ones(t, dtype=bool),
    )


def test_valid_outputs_construct() -> None:
    dets = _detections()
    tracks = Tracks(detections=dets, track_id=np.array([1, 1, 2], dtype=np.int64))
    assert len(dets) == len(tracks) == 3
    labels = TeamLabels(team=np.array([0, 1, -1], dtype=np.int64), features=np.zeros((3, 3)))
    assert len(labels) == 3
    assert len(_homographies()) == 2


def test_detections_reject_bad_bbox_shape() -> None:
    with pytest.raises(ValueError, match="bbox_xyxy_px"):
        Detections(
            frame_idx=np.arange(3, dtype=np.int64),
            bbox_xyxy_px=np.zeros((3, 5)),
            score=np.ones(3),
            class_id=np.zeros(3, dtype=np.int64),
        )


def test_detections_reject_length_mismatch() -> None:
    with pytest.raises(ValueError, match="score"):
        Detections(
            frame_idx=np.arange(3, dtype=np.int64),
            bbox_xyxy_px=np.zeros((3, 4)),
            score=np.ones(2),
            class_id=np.zeros(3, dtype=np.int64),
        )


def test_team_labels_reject_feature_length_mismatch() -> None:
    with pytest.raises(ValueError, match="features"):
        TeamLabels(team=np.zeros(3, dtype=np.int64), features=np.zeros((2, 3)))


def test_tracks_reject_length_mismatch() -> None:
    with pytest.raises(ValueError, match="track_id"):
        Tracks(detections=_detections(3), track_id=np.array([1, 2], dtype=np.int64))


def test_homographies_reject_bad_matrix_shape() -> None:
    with pytest.raises(ValueError, match="H"):
        Homographies(
            clip_id="clip",
            frame_idx=np.arange(2, dtype=np.int64),
            H=np.zeros((2, 2, 3)),
            valid=np.ones(2, dtype=bool),
        )


def _ball_track(t: int = 3, **override: np.ndarray) -> BallTrack:
    fields = {
        "frame_idx": np.arange(1, t + 1, dtype=np.int64),
        "xy_m": np.zeros((t, 2)),
        "v_mps": np.zeros((t, 2)),
        "a_mps2": np.zeros((t, 2)),
        "observed": np.ones(t, dtype=bool),
        "lost": np.zeros(t, dtype=bool),
    }
    return BallTrack(clip_id="clip", **(fields | override))


def test_ball_track_constructs_and_rejects_bad_shapes() -> None:
    assert len(_ball_track()) == 3
    with pytest.raises(ValueError, match="v_mps"):
        _ball_track(v_mps=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="lost"):
        _ball_track(lost=np.zeros(2, dtype=bool))


def test_outputs_are_frozen() -> None:
    ball = BallPosition(
        clip_id="clip", x_m=0.0, y_m=0.0, n_raw_detections=1, n_interpolated=0, autonomous=True
    )
    with pytest.raises(AttributeError):
        ball.x_m = 1.0  # type: ignore[misc]


class _Calibrator:
    def homographies(self, clip_id: str) -> Homographies:
        return _homographies()


class _Detector:
    def detect(self, image: Image, frame_idx: int) -> Detections:
        return _detections()


class _Tracker:
    def reset(self) -> None:
        pass

    def update(self, image: Image, frame_idx: int) -> Tracks:
        detections = _detections()
        return Tracks(detections, np.zeros(len(detections), dtype=np.int64))


class _TeamAssigner:
    def assign(self, tracks: Tracks, images: Mapping[int, Image]) -> TeamLabels:
        return TeamLabels(
            np.full(len(tracks), -1, dtype=np.int64), np.full((len(tracks), 3), np.nan)
        )


class _BallTracker:
    def locate(
        self, clip_id: str, detections: Detections, homographies: Homographies
    ) -> BallPosition | None:
        return None


class _BallTrackFilter:
    def track(
        self,
        clip_id: str,
        detections: Detections,
        homographies: Homographies,
        frames: np.ndarray,
    ) -> BallTrack:
        return _ball_track()


@pytest.mark.parametrize(
    ("impl", "protocol"),
    [
        (_Calibrator(), Calibrator),
        (_Detector(), Detector),
        (_Tracker(), Tracker),
        (_TeamAssigner(), TeamAssigner),
        (_BallTracker(), BallTracker),
        (_BallTrackFilter(), BallTrackFilter),
    ],
)
def test_adapters_satisfy_protocols(impl: object, protocol: type) -> None:
    assert isinstance(impl, protocol)


def test_protocols_reject_unrelated_objects() -> None:
    assert not isinstance(object(), Detector)
