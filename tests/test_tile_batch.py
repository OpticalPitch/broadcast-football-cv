"""Perf branch: tiles through the detector in batches give what one tile per call gives."""

import numpy as np
import pytest
import torch
from fake_rfdetr import BALL, PERSON, FakeRfDetr

from bfcv.detection_rfdetr import RFDetrConfig, RFDetrDetector, check_device, model_device
from bfcv.interfaces import Detections, Image
from bfcv.player_detector import player_detectors
from bfcv.runtime import RuntimeConfig
from bfcv.tiling import TileConfig, TiledDetector, detect_many

# 4096 x 1080 in 1080 px tiles, as the pilot: 5 tiles in a row.
FRAME = np.zeros((1080, 4096, 3), dtype=np.uint8)
TILES = TileConfig(tile_px=1080, overlap=0.12, nms_iou=0.7)
PLAYER = RFDetrConfig(classes=(0, 2), threshold=0.3, class_map={PERSON: 0, BALL: 2},
                      agnostic_nms_iou=0.7)  # fmt: skip


def same(a: Detections, b: Detections) -> None:
    assert np.array_equal(a.frame_idx, b.frame_idx)
    assert np.array_equal(a.bbox_xyxy_px, b.bbox_xyxy_px)
    assert np.array_equal(a.score, b.score)
    assert np.array_equal(a.class_id, b.class_id)


@pytest.mark.parametrize("batch", [2, 3, 5, 8])
def test_batched_tiles_give_the_boxes_of_one_tile_per_call(batch: int) -> None:
    one = TiledDetector(RFDetrDetector(FakeRfDetr(3, 1080, 1080), PLAYER), TILES)
    model = FakeRfDetr(3, 1080, 1080)
    many = TiledDetector(RFDetrDetector(model, PLAYER), TILES, batch=batch)
    for frame in (1, 2, 5, 70350):
        same(one.detect(FRAME, frame), many.detect(FRAME, frame))
    # 5 tiles a frame: full batches then a partial one, never a call of more than `batch`
    per_frame = [min(batch, 5 - k) for k in range(0, 5, batch)]
    assert model.batches == per_frame * 4


def test_batches_keep_tile_order_and_the_bgr_to_rgb_swap() -> None:
    frame = FRAME.copy()
    for k, x in enumerate((0, 754, 1508, 2262, 3016)):  # the five tiles' origins
        frame[0, x] = (k, 10 + k, 20 + k)  # BGR at each tile's top-left pixel
    model = FakeRfDetr(0, 1080, 1080, [])
    TiledDetector(RFDetrDetector(model, PLAYER), TILES, batch=5).detect(frame, 9)
    assert [c["pixel"] for c in model.calls] == [[20 + k, 10 + k, k] for k in range(5)]
    assert all(c["include_source_image"] is False and c["threshold"] == 0.3
               for c in model.calls)  # fmt: skip


class _Scripted:
    """A ``detect_batch`` detector: tile k of a call gets ``script[k]`` boxes."""

    def __init__(self, script: list[list[tuple[float, float, float, float, float]]]) -> None:
        self.script = script
        self.seen = 0
        self.calls: list[int] = []

    def _one(self, frame_idx: int) -> Detections:
        rows = np.array(self.script[self.seen % len(self.script)], dtype=np.float64).reshape(-1, 5)
        self.seen += 1
        n = len(rows)
        return Detections(np.full(n, frame_idx, dtype=np.int64), rows[:, :4], rows[:, 4],
                          np.zeros(n, dtype=np.int64))  # fmt: skip

    def detect(self, image: Image, frame_idx: int) -> Detections:
        self.calls.append(1)
        return self._one(frame_idx)

    def detect_batch(self, images: list[Image], frame_idx: list[int]) -> list[Detections]:
        self.calls.append(len(images))
        return [self._one(f) for f in frame_idx]


def test_empty_and_mixed_tiles_merge_as_one_by_one() -> None:
    # tiles 0 and 3 empty; a player across the seam of tiles 1 and 2, cut in tile 1
    script = [[], [(300, 100, 326, 180, 0.8)], [(10, 100, 60, 180, 0.9)], [],
              [(500, 500, 540, 600, 0.5), (510, 505, 545, 600, 0.45)]]  # fmt: skip
    a = TiledDetector(_Scripted(script), TILES)
    b_inner = _Scripted(script)
    b = TiledDetector(b_inner, TILES, batch=2)
    same(a.detect(FRAME, 4), b.detect(FRAME, 4))
    assert b_inner.calls == [2, 2, 1]
    empty = [[], [], [], [], []]
    found = TiledDetector(_Scripted(empty), TILES, batch=5).detect(FRAME, 4)
    assert len(found) == 0 and found.bbox_xyxy_px.shape == (0, 4)


class _OneByOne:
    def __init__(self) -> None:
        self.frames: list[int] = []

    def detect(self, image: Image, frame_idx: int) -> Detections:
        self.frames.append(frame_idx)
        return Detections(np.zeros(0, np.int64), np.zeros((0, 4)), np.zeros(0),
                          np.zeros(0, np.int64))  # fmt: skip


def test_a_detector_without_batches_runs_one_call_per_image() -> None:
    inner = _OneByOne()
    out = detect_many(inner, [FRAME[:10, :10]] * 3, [7, 8, 9], batch=4)
    assert inner.frames == [7, 8, 9] and len(out) == 3
    with pytest.raises(ValueError, match="at least 1"):
        detect_many(inner, [], [], batch=0)
    with pytest.raises(ValueError, match="at least 1"):
        TiledDetector(inner, TILES, batch=0)


def test_detect_batch_matches_detect_and_refuses_mismatched_inputs() -> None:
    images = [np.full((240, 320, 3), k, np.uint8) for k in range(3)]
    one, many = FakeRfDetr(9, 320, 240), FakeRfDetr(9, 320, 240)
    a = [RFDetrDetector(one, PLAYER).detect(im, f) for im, f in zip(images, [4, 5, 6], strict=True)]
    b = RFDetrDetector(many, PLAYER).detect_batch(images, [4, 5, 6])
    for x, y in zip(a, b, strict=True):
        same(x, y)
    assert many.batches == [3]
    assert RFDetrDetector(many, PLAYER).detect_batch([], []) == []
    with pytest.raises(ValueError):
        RFDetrDetector(many, PLAYER).detect_batch(images, [1])


def test_player_detectors_pass_the_tile_batch() -> None:
    from bfcv.player_detector import PlayerDetectorConfig

    cfg = PlayerDetectorConfig.from_dict({
        "weights": {"file": "x.pth", "sha256": "0" * 64}, "resolution": 1120,
        "class_map": {PERSON: 0}, "agnostic_nms_iou": 0.7, "classes": [0, 2], "conf": 0.25,
        "seed": 10, "tracker": {"lost_track_buffer": 30, "frame_rate": 25.0,
                                "track_activation_threshold": 0.25,
                                "minimum_consecutive_frames": 1, "minimum_iou_threshold": 0.1,
                                "high_conf_det_threshold": 0.6, "prime_first_frame": True},
    })  # fmt: skip
    model = FakeRfDetr(1, 1080, 1080)
    _, tiled = player_detectors(cfg, model, TILES, tile_batch=5)
    tiled.detect(FRAME, 1)
    assert model.batches == [5]


def test_the_device_is_checked_once_loaded() -> None:
    class Wrapper:
        def __init__(self) -> None:
            self.model = type("Inner", (), {"model": torch.nn.Linear(1, 1)})()

    model = Wrapper()
    assert model_device(model) == "cpu"
    check_device(model, "cpu")
    with pytest.raises(RuntimeError, match="runs on cpu"):
        check_device(model, "mps")
    assert model_device(FakeRfDetr(0, 1, 1)) is None
    check_device(FakeRfDetr(0, 1, 1), "mps")  # a test double has no device to check


def test_the_detector_checks_the_device_after_its_first_predict() -> None:
    class OnCpu(FakeRfDetr):
        def __init__(self) -> None:
            super().__init__(0, 32, 32, [])
            self.model = type("Inner", (), {"model": torch.nn.Linear(1, 1)})()

    image = np.zeros((32, 32, 3), np.uint8)
    RFDetrDetector(OnCpu(), PLAYER, "cpu").detect(image, 1)
    with pytest.raises(RuntimeError, match="runs on cpu, the config asks for mps"):
        RFDetrDetector(OnCpu(), PLAYER, "mps").detect(image, 1)
    with pytest.raises(RuntimeError, match="runs on cpu"):
        RFDetrDetector(OnCpu(), PLAYER, "mps").detect_batch([image, image], [1, 1])


def test_runtime_section_defaults_to_seek_and_refuses_unknowns() -> None:
    assert RuntimeConfig.from_dict(None) == RuntimeConfig("seek", 1)
    assert RuntimeConfig.from_dict({"video_reader": "sequential"}).video_reader == "sequential"
    assert RuntimeConfig.from_dict({"video_reader": "seek", "tile_batch": 5}) == RuntimeConfig(
        "seek", 5
    )
    for bad in ({"reader": "seek"}, {"video_reader": "pyav"}, {"tile_batch": 0}):
        with pytest.raises(ValueError, match="runtime"):
            RuntimeConfig.from_dict(bad)
