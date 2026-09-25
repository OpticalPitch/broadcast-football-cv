"""GT homographies fitted from the GSR label boxes, and their cache."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfcv.calibration import project_points
from bfcv.eval.gt_homography import (
    GT_H_COLUMNS,
    fit_gt_homographies,
    fit_homography,
    label_correspondences,
    load_gt_homographies,
)

# Image pixels to pitch metres, a mild perspective like a broadcast camera.
H_TRUE = np.array([[0.06, 0.01, -5.0], [0.002, 0.09, -20.0], [0.00001, 0.0004, 1.0]])


def _points(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    img = rng.uniform([0, 300], [1920, 1080], size=(n, 2))
    return img, project_points(H_TRUE, img)


def test_fit_recovers_a_known_homography() -> None:
    img, pitch = _points(12, np.random.default_rng(0))
    H = fit_homography(img, pitch)
    assert H is not None
    np.testing.assert_allclose(project_points(H, img), pitch, atol=1e-6)


def test_fewer_than_four_boxes_give_no_homography() -> None:
    img, pitch = _points(9, np.random.default_rng(0))  # three boxes of three points
    assert fit_homography(img, pitch) is None


def _box(image_id: str, x: float, y: float, w: float, h: float, cat: int = 1) -> dict:
    bottom = y + h
    img = [(x, bottom), (x + w, bottom), (x + w / 2, bottom)]
    # Centred pitch coordinates, as the labels store them.
    left, right, middle = project_points(H_TRUE, np.array(img)) - [52.5, 34.0]
    return {
        "image_id": image_id,
        "category_id": cat,
        "bbox_image": {
            "x": x,
            "y": y,
            "x_center": x + w / 2,
            "y_center": y + h / 2,
            "w": w,
            "h": h,
        },
        "bbox_pitch_raw": {
            "x_bottom_left": left[0],
            "y_bottom_left": left[1],
            "x_bottom_right": right[0],
            "y_bottom_right": right[1],
            "x_bottom_middle": middle[0],
            "y_bottom_middle": middle[1],
        },
    }


def _labels() -> dict:
    boxes = [(100, 400, 30, 80), (900, 500, 40, 90), (1500, 350, 20, 60), (600, 700, 50, 120)]
    anns = [_box("img2", *b) for b in boxes]
    anns += [_box("img1", *b) for b in boxes[:3]]
    anns.append(_box("img2", 10, 10, 5, 5, cat=5))  # pitch lines: not a box
    anns.append({**_box("img2", 1, 1, 1, 1), "bbox_pitch_raw": None})
    images = [
        {"file_name": "000001.jpg", "image_id": "img1"},
        {"file_name": "000002.jpg", "image_id": "img2"},
    ]
    return {"images": images, "annotations": anns}


def test_label_correspondences_use_box_bottoms_in_pitch_metres() -> None:
    corr = label_correspondences(_labels())
    assert sorted(corr) == [1, 2]
    img, pitch = corr[2]
    assert img.shape == pitch.shape == (12, 2)
    np.testing.assert_allclose(img[:3], [[100, 480], [130, 480], [115, 480]])
    np.testing.assert_allclose(pitch, project_points(H_TRUE, img), atol=1e-9)


def test_fit_gt_homographies_one_row_per_frame_with_enough_boxes(tmp_path: Path) -> None:
    import json

    clip = tmp_path / "SNGS-001"
    clip.mkdir()
    (clip / "Labels-GameState.json").write_text(json.dumps(_labels()))
    df = fit_gt_homographies([("train", "SNGS-001", clip)])
    assert list(df.columns) == ["split", "clip_id", "frame_idx", *GT_H_COLUMNS]
    assert list(df["frame_idx"]) == [2]  # frame 1 has three boxes only
    H = df[GT_H_COLUMNS].to_numpy().reshape(3, 3)
    img = np.array([[500.0, 600.0], [1200.0, 800.0]])
    np.testing.assert_allclose(project_points(H, img), project_points(H_TRUE, img), atol=1e-6)


def test_cache_is_fitted_once_then_read(tmp_path: Path) -> None:
    path = tmp_path / "ref" / "gt_h.parquet"
    calls = []
    table = pd.DataFrame(
        [["train", "a", 1, *H_TRUE.ravel()]],
        columns=["split", "clip_id", "frame_idx", *GT_H_COLUMNS],
    )

    def fit() -> pd.DataFrame:
        calls.append(1)
        return table

    pd.testing.assert_frame_equal(load_gt_homographies(path, fit), table)
    assert path.is_file()
    pd.testing.assert_frame_equal(load_gt_homographies(path, fit), table)
    assert len(calls) == 1


def test_missing_cache_without_labels_is_a_missing_input(tmp_path: Path) -> None:
    def fit() -> pd.DataFrame:
        raise RuntimeError("SOCCERNET_LOCAL_DIR is not set; add it to .env")

    path = tmp_path / "gt_h.parquet"
    with pytest.raises(FileNotFoundError) as exc:
        load_gt_homographies(path, fit)
    assert exc.value.filename == str(path)
    assert not path.exists()
