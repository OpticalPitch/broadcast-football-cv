import numpy as np
import pytest

from bfcv.interfaces import Detections, Detector, Image
from bfcv.tiling import TileConfig, TiledDetector, nms, seam_cut, tile_origins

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
        [0, 0], [427, 0], [853, 0], [1280, 0],
        [0, 440], [427, 440], [853, 440], [1280, 440],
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


# W2: tile seams -----------------------------------------------------------------------

PANORAMA = TileConfig(tile_px=1080, overlap=0.12, nms_iou=0.7)  # the product's tiles


def test_panorama_tiles_overlap_alike() -> None:
    """Audit appendix 2: before W2 the starts were [0, 950, 1900, 2850, 3016], the last
    two tiles overlapping by 914 px and the others by 130."""
    xs = tile_origins(4096, 1080, 1080, 0.12)[:, 0]
    assert xs.tolist() == [0, 754, 1508, 2262, 3016]
    assert set((xs[:-1] + 1080 - xs[1:]).tolist()) == {326}
    old = tile_origins(4096, 1080, 1080, 0.12, balanced=False)[:, 0]
    assert old.tolist() == [0, 950, 1900, 2850, 3016]  # the frozen dataset's layout


class _Players:
    """Inner detector over a frame of known players: per tile, each player's box clipped
    to the tile, scored 0.9 times the share of it inside the tile (as a detector scores a
    cut player lower). ``hidden``: (player, tile) pairs the detector misses."""

    def __init__(
        self, frame_wh: tuple[int, int], tiles: TileConfig, players: list[list[float]],
        hidden: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:  # fmt: skip
        self._origins = tile_origins(*frame_wh, tiles.tile_px, tiles.overlap)
        self._players = np.asarray(players, dtype=np.float64)
        self._hidden = hidden
        self._calls = 0

    def detect(self, image: Image, frame_idx: int) -> Detections:
        x0, y0 = self._origins[self._calls]
        k, self._calls = self._calls, self._calls + 1
        h, w = image.shape[:2]
        boxes, scores = [], []
        for j, b in enumerate(self._players):
            c = np.clip(b - [x0, y0, x0, y0], 0, [w, h, w, h])
            share = (c[2] - c[0]) * (c[3] - c[1]) / ((b[2] - b[0]) * (b[3] - b[1]))
            if share > 0 and (j, k) not in self._hidden:
                boxes.append(c)
                scores.append(0.9 * share)
        n = len(boxes)
        return Detections(
            frame_idx=np.full(n, frame_idx, dtype=np.int64),
            bbox_xyxy_px=np.array(boxes, dtype=np.float64).reshape(n, 4),
            score=np.array(scores, dtype=np.float64),
            class_id=np.zeros(n, dtype=np.int64),
        )


def _detect(players: list[list[float]], hidden=frozenset()) -> Detections:
    inner = _Players((4096, 1080), PANORAMA, players, hidden)
    return TiledDetector(inner, PANORAMA).detect(np.zeros((1080, 4096, 3), np.uint8), 1)


def test_a_player_across_a_seam_comes_back_once() -> None:
    """Audit appendix 3: one 60 px player at x 1050 to 1110 came back as two boxes,
    [1050, 400, 1110, 560] at 0.90 and the cut [1050, 400, 1080, 560] at 0.45 (IoU 0.5,
    kept by NMS at 0.7 and above ByteTrack's activation threshold of 0.25)."""
    dets = _detect([[1050, 400, 1110, 560]])
    assert dets.bbox_xyxy_px.tolist() == [[1050, 400, 1110, 560]]
    assert dets.score.tolist() == pytest.approx([0.9])


@pytest.mark.parametrize("seam", [754, 1080, 1508, 1834, 2262, 2588, 3016, 3342])
def test_every_seam_gives_one_box_per_player(seam: int) -> None:
    for left in (seam - 50, seam - 30, seam - 10):  # cut at 50, 30 and 10 px of 60
        dets = _detect([[left, 300, left + 60, 470]])
        assert dets.bbox_xyxy_px.tolist() == [[left, 300, left + 60, 470]], left


def test_players_overlapping_in_a_crowd_both_stay() -> None:
    """Plain IoS would drop the half-hidden player: neither box is cut by a seam."""
    front, behind = [1000, 400, 1060, 560], [1020, 420, 1068, 560]  # IoU 0.52
    dets = _detect([front, behind])
    assert sorted(dets.bbox_xyxy_px.tolist()) == [front, behind]


def test_a_cut_box_stays_when_no_box_runs_on_past_its_seam() -> None:
    """Player 0 crosses x = 1080 but the next tile misses it; the only box holding its cut
    part belongs to player 1, who ends before the seam, so the cut part is kept."""
    cut_player, neighbour = [1062, 400, 1100, 560], [1040, 380, 1079, 580]
    dets = _detect([cut_player, neighbour], hidden=frozenset({(0, 1)}))
    assert sorted(dets.bbox_xyxy_px.tolist()) == [[1040, 380, 1079, 580], [1062, 400, 1080, 560]]


def test_only_tile_edges_inside_the_image_are_seams() -> None:
    boxes = np.array([[0, 0, 10, 10], [1070, 5, 1080, 15], [760, 0, 800, 1080]], dtype=float)
    tiles = np.array([[0, 0, 1080, 1080], [0, 0, 1080, 1080], [754, 0, 1834, 1080]], dtype=float)
    cut = seam_cut(boxes, tiles, (4096, 1080), seam_px=2.0)
    # left, top, right, bottom: the image's own edges never cut
    assert cut.tolist() == [[False] * 4, [False, False, True, False], [False] * 4]
    assert seam_cut(boxes[2:], tiles[2:], (4096, 1080), seam_px=6.0).tolist() == [
        [True, False, False, False]
    ]


def test_tile_config_reads_seam_settings_and_refuses_unknown_keys() -> None:
    cfg = TileConfig.from_dict({"tile_px": 1080, "overlap": 0.12, "nms_iou": 0.7})
    assert (cfg.seam_px, cfg.seam_ios) == (2.0, 0.8)
    cfg = TileConfig.from_dict(
        {"tile_px": 1080, "overlap": 0.12, "nms_iou": 0.7, "seam_px": 4, "seam_ios": 0.9}
    )
    assert (cfg.seam_px, cfg.seam_ios) == (4.0, 0.9)
    with pytest.raises(ValueError, match="unknown keys"):
        TileConfig.from_dict({"tile_px": 1080, "overlap": 0.12, "nms_iou": 0.7, "seam": 2})
    with pytest.raises(ValueError, match="seam_ios"):
        TileConfig.from_dict({"tile_px": 1080, "overlap": 0.12, "nms_iou": 0.7, "seam_ios": 0})
