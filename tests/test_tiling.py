import numpy as np
import pytest

from bfcv.interfaces import Detections, Detector, Image
from bfcv.tiling import TileConfig, TiledDetector, nms, tile_origins

TILES = TileConfig(tile_px=640, overlap=0.2, nms_iou=0.5)


class _BlobDetector:
    """Finds the bright blob(s) in an image: one box per non-zero 10 px blob."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []

    def detect(self, image: Image, frame_idx: int) -> Detections:
        self.shapes.append(image.shape)
        boxes = []
        mask = image[:, :, 0] > 0
        ys, xs = np.nonzero(mask)
        seen = np.zeros_like(mask)
        for y, x in zip(ys, xs, strict=True):
            if seen[y, x]:
                continue
            ye, xe = y, x
            while ye + 1 < mask.shape[0] and mask[ye + 1, x]:
                ye += 1
            while xe + 1 < mask.shape[1] and mask[y, xe + 1]:
                xe += 1
            seen[y : ye + 1, x : xe + 1] = True
            boxes.append([x, y, xe + 1, ye + 1])
        n = len(boxes)
        return Detections(
            frame_idx=np.full(n, frame_idx, dtype=np.int64),
            bbox_xyxy_px=np.array(boxes, dtype=np.float64).reshape(n, 4),
            score=np.array([float(image[b[1], b[0], 0]) / 255 for b in boxes]).reshape(n),
            class_id=np.ones(n, dtype=np.int64),
        )


def test_broadcast_frame_gives_eight_tiles() -> None:
    origins = tile_origins(1920, 1080, 640, 0.2)
    assert origins.tolist() == [
        [0, 0], [512, 0], [1024, 0], [1280, 0],
        [0, 440], [512, 440], [1024, 440], [1280, 440],
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        (640, 640, [[0, 0]]),  # exact fit
        (320, 200, [[0, 0]]),  # smaller than a tile
        (1152, 640, [[0, 0], [512, 0]]),  # second tile ends flush with the edge
    ],
)
def test_tile_origins_edge_cases(width: int, height: int, expected: list[list[int]]) -> None:
    assert tile_origins(width, height, 640, 0.2).tolist() == expected


def test_tile_origins_reject_bad_overlap() -> None:
    with pytest.raises(ValueError, match="overlap"):
        tile_origins(1920, 1080, 640, 1.0)


def test_nms_keeps_highest_of_overlapping_boxes() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float64)
    keep = nms(boxes, np.array([0.3, 0.9, 0.5]), iou=0.5)
    assert keep.tolist() == [1, 2]


def test_nms_keeps_boxes_at_or_below_iou() -> None:
    boxes = np.array([[0, 0, 10, 10], [5, 0, 15, 10]], dtype=np.float64)  # IoU 1/3
    assert nms(boxes, np.array([0.9, 0.8]), iou=0.5).tolist() == [0, 1]
    assert nms(boxes, np.array([0.9, 0.8]), iou=0.3).tolist() == [0]


def test_tiled_detector_shifts_and_merges_tile_duplicates() -> None:
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    image[295:305, 595:605] = 128  # in tiles x=0 and x=512 of the top row
    image[1060:1070, 1900:1910] = 200  # near the bottom-right corner, one tile only
    inner = _BlobDetector()
    assert isinstance(inner, Detector)
    tiled = TiledDetector(inner, TILES)
    assert isinstance(tiled, Detector)

    dets = tiled.detect(image, frame_idx=7)

    assert inner.shapes == [(640, 640, 3)] * 8
    assert dets.frame_idx.tolist() == [7, 7]
    assert dets.bbox_xyxy_px.tolist() == [[1900, 1060, 1910, 1070], [595, 295, 605, 305]]
    assert dets.score.tolist() == pytest.approx([200 / 255, 128 / 255])
    assert dets.class_id.tolist() == [1, 1]


def test_tiled_detector_without_boxes() -> None:
    dets = TiledDetector(_BlobDetector(), TILES).detect(np.zeros((1080, 1920, 3), np.uint8), 1)
    assert len(dets) == 0
    assert dets.bbox_xyxy_px.shape == (0, 4)


def test_merge_as_merges_two_classes_across_tiles() -> None:
    class _FirstTileOther(_BlobDetector):
        """The blob detector, but its boxes on the first tile are of class 4."""

        def detect(self, image: np.ndarray, frame_idx: int) -> Detections:
            dets = super().detect(image, frame_idx)
            cls = 4 if len(self.shapes) == 1 else int(dets.class_id[0]) if len(dets) else 1
            return Detections(dets.frame_idx, dets.bbox_xyxy_px, dets.score,
                              np.full(len(dets), cls, np.int64))  # fmt: skip

    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    image[295:305, 595:605] = 128  # in tiles x=0 and x=512 of the top row
    apart = TiledDetector(_FirstTileOther(), TILES).detect(image, 1)
    assert sorted(apart.class_id.tolist()) == [1, 4]  # one person, two boxes
    merged = TiledDetector(_FirstTileOther(), TILES, merge_as={4: 1}).detect(image, 1)
    assert len(merged) == 1 and merged.class_id.tolist() == [4]  # the first, equal score
