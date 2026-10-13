from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from thesis_ref.calibration import load_tvcalib_lookup

from bfcv.calibration import T_CENTRED_TO_TOPLEFT, TVCalibCache, on_pitch
from bfcv.interfaces import Calibrator

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PARQUET = REPO_ROOT / "data" / "golden" / "homographies_tvcalib.parquet"

H_COLUMNS = ["h00", "h01", "h02", "h10", "h11", "h12", "h20", "h21", "h22"]


def _row(split: str, clip_id: str, frame_idx: int, matrix: np.ndarray) -> dict:
    flat = np.asarray(matrix, dtype=float).ravel()
    return {
        "split": split,
        "clip_id": clip_id,
        "frame_idx": frame_idx,
        **dict(zip(H_COLUMNS, flat, strict=True)),
    }


def _write(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "homographies_tvcalib.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def test_non_finite_and_singular_frames_are_invalid(tmp_path: Path) -> None:
    inf = np.eye(3)
    inf[0, 0] = np.inf
    path = _write(
        tmp_path,
        [
            _row("test", "SNGS-001", 5, np.eye(3)),
            _row("test", "SNGS-001", 6, np.full((3, 3), np.nan)),
            _row("test", "SNGS-001", 7, inf),
            _row("test", "SNGS-001", 8, np.zeros((3, 3))),
        ],
    )
    hom = TVCalibCache(path).homographies("SNGS-001")
    assert hom.frame_idx.tolist() == [5, 6, 7, 8]
    assert hom.valid.tolist() == [True, False, False, False]
    assert np.isfinite(hom.H[0]).all()
    assert np.isnan(hom.H[1:]).all()


def test_a_frame_over_the_loss_threshold_is_invalid(tmp_path: Path) -> None:
    losses = [0.01, 0.03, 0.02, np.nan]
    rows = [
        {**_row("test", "SNGS-001", f, np.eye(3)), "loss_ndc_total": loss}
        for f, loss in enumerate(losses, start=1)
    ]
    path = _write(tmp_path, rows)
    assert TVCalibCache(path).homographies("SNGS-001").valid.all()
    hom = TVCalibCache(path, max_loss_ndc=0.02).homographies("SNGS-001")
    # Over the threshold only: a frame at it and one without a loss stay.
    assert hom.valid.tolist() == [True, False, True, True]
    assert np.isnan(hom.H[1]).all() and np.isfinite(hom.H[[0, 2, 3]]).all()


def test_the_loss_guard_needs_the_loss_column(tmp_path: Path) -> None:
    path = _write(tmp_path, [_row("test", "SNGS-001", 1, np.eye(3))])
    with pytest.raises(ValueError, match="no loss_ndc_total"):
        TVCalibCache(path, max_loss_ndc=0.02)


def test_identity_maps_pixel_origin_to_pitch_centre(tmp_path: Path) -> None:
    path = _write(tmp_path, [_row("test", "SNGS-001", 1, np.eye(3))])
    H = TVCalibCache(path).homographies("SNGS-001").H[0]
    np.testing.assert_array_equal(H, T_CENTRED_TO_TOPLEFT)
    x, y, w = H @ np.array([0.0, 0.0, 1.0])
    assert (x / w, y / w) == (52.5, 34.0)


def test_frames_are_sorted_and_split_by_clip(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        [
            _row("test", "SNGS-002", 3, np.eye(3)),
            _row("test", "SNGS-001", 9, np.eye(3)),
            _row("test", "SNGS-001", 2, np.eye(3)),
        ],
    )
    cache = TVCalibCache(path)
    assert cache.clip_ids == ["SNGS-001", "SNGS-002"]
    assert cache.homographies("SNGS-001").frame_idx.tolist() == [2, 9]
    assert cache.homographies("SNGS-002").frame_idx.tolist() == [3]


def test_returned_arrays_are_read_only(tmp_path: Path) -> None:
    path = _write(tmp_path, [_row("test", "SNGS-001", 1, np.eye(3))])
    hom = TVCalibCache(path).homographies("SNGS-001")
    with pytest.raises(ValueError):
        hom.H[0, 0, 0] = 1.0


def test_unknown_clip_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, [_row("test", "SNGS-001", 1, np.eye(3))])
    with pytest.raises(KeyError, match="SNGS-999"):
        TVCalibCache(path).homographies("SNGS-999")


def test_clip_id_in_two_splits_raises(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        [_row("train", "SNGS-001", 1, np.eye(3)), _row("test", "SNGS-001", 2, np.eye(3))],
    )
    with pytest.raises(ValueError, match="more than one split"):
        TVCalibCache(path)


def test_duplicate_frame_raises(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        [_row("test", "SNGS-001", 1, np.eye(3)), _row("test", "SNGS-001", 1, np.eye(3))],
    )
    with pytest.raises(ValueError, match="duplicate"):
        TVCalibCache(path)


def test_is_a_calibrator(tmp_path: Path) -> None:
    path = _write(tmp_path, [_row("test", "SNGS-001", 1, np.eye(3))])
    assert isinstance(TVCalibCache(path), Calibrator)


def test_matches_thesis_on_synthetic_matrices(tmp_path: Path) -> None:
    rng = np.random.default_rng(10)
    rows = [_row("test", "SNGS-001", i, rng.normal(size=(3, 3))) for i in range(1, 51)]
    path = _write(tmp_path, rows)
    expected = load_tvcalib_lookup(tmp_path)
    hom = TVCalibCache(path).homographies("SNGS-001")
    assert hom.valid.all()
    for frame, H in zip(hom.frame_idx.tolist(), hom.H, strict=True):
        np.testing.assert_array_equal(H, expected[("test", "SNGS-001", frame)])


@pytest.mark.golden
def test_golden_matches_thesis_exactly() -> None:
    """Exact equality with the thesis lookup on the cached TVCalib parquet. No tolerance."""
    expected = load_tvcalib_lookup(GOLDEN_PARQUET.parent)
    n_rows = len(pd.read_parquet(GOLDEN_PARQUET, columns=["frame_idx"]))
    expected_by_clip_frame = {(clip, frame): H for (_, clip, frame), H in expected.items()}
    assert len(expected_by_clip_frame) == len(expected)

    cache = TVCalibCache(GOLDEN_PARQUET)
    n_frames = 0
    ported: dict[tuple[str, int], np.ndarray] = {}
    invalid: set[tuple[str, int]] = set()
    for clip_id in cache.clip_ids:
        hom = cache.homographies(clip_id)
        n_frames += len(hom)
        for frame, H, ok in zip(hom.frame_idx.tolist(), hom.H, hom.valid, strict=True):
            if ok:
                ported[(clip_id, frame)] = H
            else:
                invalid.add((clip_id, frame))

    assert n_frames == n_rows
    assert ported.keys() == expected_by_clip_frame.keys()
    assert len(invalid) == n_rows - len(expected)
    mismatched = [
        key for key, H in ported.items() if not np.array_equal(H, expected_by_clip_frame[key])
    ]
    assert not mismatched, f"{len(mismatched)} homographies differ, first: {mismatched[:5]}"


def test_on_pitch_without_margin_is_the_thesis_check() -> None:
    rng = np.random.default_rng(0)
    points = np.concatenate(
        [rng.uniform(-10, 115, (2000, 2)), [[0, 0], [105, 68], [-1e-9, 0], [105, 68 + 1e-9]]]
    )
    for x, y in points:
        assert on_pitch(x, y) == (0 <= x <= 105 and 0 <= y <= 68)


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (-1.5, 30.0, True),  # 1.5 m behind the goal line
        (106.5, 67.0, True),
        (50.0, 70.0, True),  # on the margin edge
        (-2.5, 30.0, False),
        (50.0, 70.5, False),
    ],
)
def test_on_pitch_with_margin(x: float, y: float, expected: bool) -> None:
    assert on_pitch(x, y, margin_m=2.0) is expected
