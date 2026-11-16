"""A6, R2: detector metrics against hand-computed cases."""

import math

import numpy as np
import pandas as pd
import pytest

from bfcv.eval.detection import (
    COCO_IOUS,
    average_precision,
    ball_recall_by_size,
    box_iou,
    count_matches,
    merge_classes,
    size_bin_labels,
)

GT_COLUMNS = ["image", "class", "x1_px", "y1_px", "x2_px", "y2_px"]
PRED_COLUMNS = [*GT_COLUMNS, "score"]


def _gt(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=GT_COLUMNS)


def _pred(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=PRED_COLUMNS)


A = ("a", "player", 0.0, 0.0, 10.0, 20.0)
B = ("a", "player", 50.0, 0.0, 60.0, 20.0)
FAR = ("a", "player", 200.0, 100.0, 210.0, 120.0)


def test_box_iou_of_known_boxes() -> None:
    a = np.array([[0.0, 0.0, 10.0, 10.0]])
    b = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    assert box_iou(a, b).tolist() == [[1.0, pytest.approx(1 / 3), 0.0]]
    assert box_iou(np.empty((0, 4)), b).shape == (0, 3)


def test_every_box_found_first_is_an_ap_of_one() -> None:
    assert average_precision(_gt([A, B]), _pred([(*A, 0.9), (*B, 0.8)]), 0.5) == 1.0


def test_a_false_box_ahead_of_the_true_one_halves_the_precision() -> None:
    # One GT; the false box scores higher: precision 0.5 at every recall level.
    pred = _pred([(*FAR, 0.9), (*A, 0.8)])
    assert average_precision(_gt([A]), pred, 0.5) == pytest.approx(0.5)


def test_ap_is_the_101_point_interpolation() -> None:
    # Two GT; true, false, true by falling score. Precision 1 up to recall 0.5 (51 of the
    # 101 recall levels), 2/3 beyond (50 levels).
    pred = _pred([(*A, 0.9), (*FAR, 0.8), (*B, 0.7)])
    assert average_precision(_gt([A, B]), pred, 0.5) == pytest.approx((51 + 50 * 2 / 3) / 101)


def test_a_second_box_on_the_same_object_is_false() -> None:
    pred = _pred([(*A, 0.9), (*A, 0.8), (*B, 0.7)])
    # true, false, true: as the case above.
    assert average_precision(_gt([A, B]), pred, 0.5) == pytest.approx((51 + 50 * 2 / 3) / 101)


def test_a_box_under_the_iou_threshold_does_not_count() -> None:
    shifted = ("a", "player", 4.0, 0.0, 14.0, 20.0)  # IoU 6/14 with A
    assert average_precision(_gt([A]), _pred([(*shifted, 0.9)]), 0.5) == 0.0
    assert average_precision(_gt([A]), _pred([(*shifted, 0.9)]), 0.4) == 1.0


def test_boxes_only_match_inside_their_image() -> None:
    other = ("b", "player", 0.0, 0.0, 10.0, 20.0)
    assert average_precision(_gt([A]), _pred([(*other, 0.9)]), 0.5) == 0.0


def test_ap_without_ground_truth_is_nan_and_without_boxes_zero() -> None:
    assert math.isnan(average_precision(_gt([]), _pred([(*A, 0.9)]), 0.5))
    assert average_precision(_gt([A]), _pred([]), 0.5) == 0.0


def test_the_coco_iou_levels() -> None:
    assert COCO_IOUS == pytest.approx([0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95])


def test_counts_at_an_operating_threshold() -> None:
    pred = _pred([(*A, 0.9), (*FAR, 0.6), (*B, 0.2)])
    counts = count_matches(_gt([A, B]), pred, iou=0.5, min_score=0.5)
    assert (counts.tp, counts.fp, counts.fn) == (1, 1, 1)
    assert counts.recall == 0.5 and counts.precision == 0.5
    low = count_matches(_gt([A, B]), pred, iou=0.5, min_score=0.1)
    assert (low.tp, low.fp, low.fn) == (2, 1, 0) and low.recall == 1.0
    empty = count_matches(_gt([]), _pred([]), iou=0.5, min_score=0.5)
    assert math.isnan(empty.recall) and math.isnan(empty.precision)


def test_merged_classes_put_three_labels_under_one_name() -> None:
    gt = _gt([A, ("a", "goalkeeper", 1.0, 1.0, 5.0, 9.0), ("a", "ball", 1.0, 1.0, 3.0, 3.0)])
    merged = merge_classes(gt, {"person": ("player", "goalkeeper", "referee")})
    assert merged["class"].tolist() == ["person", "person", "ball"]
    assert gt["class"].tolist() == ["player", "goalkeeper", "ball"]  # the input is left alone


def _ball(image: str, x: float, y: float, size: float) -> tuple:
    return (image, "ball", x, y, x + size, y + size)


def test_ball_recall_is_counted_per_size_bin_by_the_centre_rule() -> None:
    gt = _gt(
        [
            _ball("a", 100, 100, 6),
            _ball("b", 100, 100, 10),
            _ball("c", 100, 100, 15),
            _ball("d", 100, 100, 25),
            _ball("e", 100, 100, 10),
        ]
    )
    pred = _pred(
        [
            (*_ball("a", 104, 100, 6), 0.9),  # centre 4 px off a 6 px ball: inside one diameter
            (*_ball("b", 115, 100, 10), 0.9),  # 15 px off a 10 px ball: outside
            (*_ball("c", 100, 100, 15), 0.2),  # right, but under the operating threshold
            (*_ball("d", 110, 110, 25), 0.9),  # 14 px off a 25 px ball: inside
            (*_ball("d", 100, 100, 25), 0.8),  # a second box on the same ball changes nothing
        ]
    )
    table = ball_recall_by_size(gt, pred, min_score=0.5, radius_diameters=1.0, bins_px=(8, 12, 20))
    assert table["size_px"].tolist() == ["<8", "8-11", "12-19", ">=20"]
    assert table["n_gt"].tolist() == [1, 2, 1, 1]
    assert table["n_found"].tolist() == [1, 0, 0, 1]
    assert table["recall"].tolist() == [1.0, 0.0, 0.0, 1.0]
    # A wider radius finds the ball that was 15 px off.
    wide = ball_recall_by_size(gt, pred, min_score=0.5, radius_diameters=2.0, bins_px=(8, 12, 20))
    assert wide["n_found"].tolist() == [1, 1, 0, 1]


def test_a_bin_without_balls_has_no_recall() -> None:
    table = ball_recall_by_size(
        _gt([_ball("a", 0, 0, 10)]), _pred([]), min_score=0.5, radius_diameters=1.0, bins_px=(8, 12)
    )
    assert table["n_gt"].tolist() == [0, 1, 0]
    assert math.isnan(table["recall"].iloc[0]) and table["recall"].iloc[1] == 0.0
    assert size_bin_labels((8, 12)) == ["<8", "8-11", ">=12"]


def test_ap_agrees_with_pycocotools_on_random_boxes() -> None:
    """The reference implementation, where it is installed (the ``rfdetr`` group)."""
    pytest.importorskip("pycocotools")
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    rng = np.random.default_rng(3)
    gt_rows, pred_rows = [], []
    for image in range(12):
        for _ in range(int(rng.integers(0, 9))):
            x, y = rng.uniform(0, 250, 2)
            w, h = rng.uniform(15, 60, 2)
            gt_rows.append((image, "player", x, y, x + w, y + h))
            if rng.random() < 0.8:  # found, with some jitter
                dx, dy, dw, dh = rng.normal(0, 4, 4)
                pred_rows.append(
                    (
                        image,
                        "player",
                        x + dx,
                        y + dy,
                        x + w + dx + dw,
                        y + h + dy + dh,
                        rng.random(),
                    )
                )
        for _ in range(int(rng.integers(0, 4))):  # false boxes
            x, y = rng.uniform(0, 250, 2)
            pred_rows.append((image, "player", x, y, x + 30, y + 40, rng.random()))
    gt, pred = _gt(gt_rows), _pred(pred_rows)

    def xywh(r: tuple) -> list[float]:
        return [float(r[2]), float(r[3]), float(r[4] - r[2]), float(r[5] - r[3])]

    dataset = {
        "images": [{"id": i, "width": 320, "height": 320} for i in range(12)],
        "categories": [{"id": 1, "name": "player"}],
        "annotations": [
            {
                "id": k + 1,
                "image_id": r[0],
                "category_id": 1,
                "bbox": xywh(r),
                "area": xywh(r)[2] * xywh(r)[3],
                "iscrowd": 0,
            }
            for k, r in enumerate(gt_rows)
        ],
    }
    results = [
        {"image_id": r[0], "category_id": 1, "bbox": xywh(r), "score": float(r[6])}
        for r in pred_rows
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = dataset
        coco.createIndex()
        ev = COCOeval(coco, coco.loadRes(results), "bbox")
        ev.params.maxDets = [1, 10, 1000]
        ev.params.areaRng = [[0, 1e10]]
        ev.params.areaRngLbl = ["all"]
        ev.evaluate()
        ev.accumulate()
    precision = ev.eval["precision"][:, :, 0, 0, -1]  # IoU level by recall level
    for t, iou in enumerate(COCO_IOUS):
        assert average_precision(gt, pred, iou) == pytest.approx(precision[t].mean(), abs=1e-9)
