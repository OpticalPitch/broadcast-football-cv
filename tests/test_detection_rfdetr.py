"""L1/A6: the RF-DETR adapter behind ``Detector``, with a fake model and no weights."""

import hashlib
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fake_rfdetr import BALL, BENCH, PERSON, FakeRfDetr

from bfcv.detection_rfdetr import (
    ENV_VAR,
    RFDetrConfig,
    RFDetrDetector,
    RFDetrWeights,
    load_rfdetr,
    resolve_weights,
    weights_root,
)
from bfcv.interfaces import Detector

WIDTH, HEIGHT = 320, 240
IMAGE = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
# COCO ids to the pipeline's: person is the player class 0, sports ball the ball class 1.
CLASS_MAP = {PERSON: 0, BALL: 1}
PLAYER = RFDetrConfig(classes=(0, 2), threshold=0.4, class_map=CLASS_MAP, agnostic_nms_iou=None)
BALL_CFG = RFDetrConfig(classes=(1,), threshold=0.2, class_map=CLASS_MAP, agnostic_nms_iou=None)


def test_is_a_detector() -> None:
    assert isinstance(RFDetrDetector(FakeRfDetr(0, WIDTH, HEIGHT), PLAYER), Detector)


def test_boxes_are_mapped_to_pipeline_classes_and_filtered() -> None:
    boxes = [
        (PERSON, 10, 20, 30, 80, 0.9),
        (BALL, 100, 100, 108, 108, 0.8),
        (BENCH, 0, 0, 50, 50, 0.95),  # a class the map does not name
        (PERSON, 200, 20, 220, 80, 0.6),
    ]
    found = RFDetrDetector(FakeRfDetr(0, WIDTH, HEIGHT, boxes), PLAYER).detect(IMAGE, 7)
    assert found.frame_idx.tolist() == [7, 7] and found.class_id.tolist() == [0, 0]
    assert found.score.tolist() == pytest.approx([0.9, 0.6])  # best first
    assert found.bbox_xyxy_px.tolist() == [[10, 20, 30, 80], [200, 20, 220, 80]]
    assert found.bbox_xyxy_px.dtype == np.float64 and found.score.dtype == np.float64
    assert found.class_id.dtype == np.int64 and found.frame_idx.dtype == np.int64
    ball = RFDetrDetector(FakeRfDetr(0, WIDTH, HEIGHT, boxes), BALL_CFG).detect(IMAGE, 7)
    assert ball.class_id.tolist() == [1] and ball.bbox_xyxy_px.tolist() == [[100, 100, 108, 108]]


def test_the_model_gets_rgb_and_the_threshold() -> None:
    image = IMAGE.copy()
    image[0, 0] = (10, 20, 30)  # BGR
    model = FakeRfDetr(0, WIDTH, HEIGHT)
    RFDetrDetector(model, PLAYER).detect(image, 1)
    assert model.calls == [
        {
            "shape": (HEIGHT, WIDTH, 3),
            "pixel": [30, 20, 10],
            "threshold": 0.4,
            "include_source_image": False,
        }
    ]


def test_no_box_gives_empty_detections() -> None:
    found = RFDetrDetector(FakeRfDetr(0, WIDTH, HEIGHT, []), PLAYER).detect(IMAGE, 3)
    assert len(found) == 0 and found.bbox_xyxy_px.shape == (0, 4)


def test_the_same_seed_gives_the_same_detections() -> None:
    a = RFDetrDetector(FakeRfDetr(5, WIDTH, HEIGHT), PLAYER)
    b = RFDetrDetector(FakeRfDetr(5, WIDTH, HEIGHT), PLAYER)
    for frame in range(1, 6):
        x, y = a.detect(IMAGE, frame), b.detect(IMAGE, frame)
        assert np.array_equal(x.bbox_xyxy_px, y.bbox_xyxy_px) and np.array_equal(x.score, y.score)


def test_class_agnostic_nms_merges_a_player_and_a_referee_on_one_person() -> None:
    boxes = [(1, 10, 20, 30, 80, 0.9), (2, 11, 21, 31, 81, 0.7), (1, 200, 20, 220, 80, 0.6)]
    both = {1: 0, 2: 2}  # a fine-tuned model: player and referee
    plain = RFDetrConfig((0, 2), 0.4, both, agnostic_nms_iou=None)
    merged = RFDetrConfig((0, 2), 0.4, both, agnostic_nms_iou=0.7)
    model = FakeRfDetr(0, WIDTH, HEIGHT, boxes)
    assert RFDetrDetector(model, plain).detect(IMAGE, 1).class_id.tolist() == [0, 2, 0]
    assert RFDetrDetector(model, merged).detect(IMAGE, 1).class_id.tolist() == [0, 0]


def test_config_reads_its_section() -> None:
    cfg = RFDetrConfig.from_dict({"classes": [0, 2], "conf": 0.4}, CLASS_MAP, 0.7)
    assert cfg == RFDetrConfig((0, 2), 0.4, CLASS_MAP, 0.7)
    with pytest.raises(ValueError, match="conf"):
        RFDetrConfig.from_dict({"classes": [0], "conf": 1.5}, CLASS_MAP, None)


def test_weights_come_from_a_local_file_with_a_pinned_checksum(tmp_path: Path) -> None:
    file = tmp_path / "rf-detr-medium.pth"
    file.write_bytes(b"weights")
    sha = hashlib.sha256(b"weights").hexdigest()
    assert resolve_weights(RFDetrWeights("rf-detr-medium.pth", sha), tmp_path) == file
    with pytest.raises(ValueError, match="checksum"):
        resolve_weights(RFDetrWeights("rf-detr-medium.pth", "0" * 64), tmp_path)
    # Not pinned yet: refused, with the checksum of the file to pin.
    with pytest.raises(ValueError, match=f"not pinned.*{sha}"):
        resolve_weights(RFDetrWeights("rf-detr-medium.pth", None), tmp_path)
    # A missing file is an error, never a download.
    with pytest.raises(FileNotFoundError, match="by hand"):
        resolve_weights(RFDetrWeights("missing.pth", sha), tmp_path)
    with pytest.raises(ValueError, match="inside"):
        resolve_weights(RFDetrWeights("../elsewhere.pth", sha), tmp_path)


def test_weights_root_needs_the_variable_and_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = tmp_path / ".env"
    env.write_text("")
    monkeypatch.delenv(ENV_VAR, raising=False)
    with pytest.raises(RuntimeError, match=f"{ENV_VAR} is not set"):
        weights_root(env)
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "nowhere"))
    with pytest.raises(RuntimeError, match="not found"):
        weights_root(env)
    monkeypatch.setenv(ENV_VAR, str(tmp_path))
    assert weights_root(env) == tmp_path


def test_the_adapters_import_without_the_optional_packages() -> None:
    # Importing the adapter modules and the product wiring pulls in neither rfdetr nor
    # trackers nor supervision, so the core environment and CI need none of them.
    code = (
        "import sys, bfcv.detection_rfdetr, bfcv.tracking, bfcv.player_detector, bfcv.cli\n"
        "loaded = [m for m in ('rfdetr', 'trackers', 'supervision') if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_detection_opens_no_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the adapter opened a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    found = RFDetrDetector(FakeRfDetr(1, WIDTH, HEIGHT), PLAYER).detect(IMAGE, 1)
    assert found.bbox_xyxy_px.shape[1] == 4


@pytest.mark.slow
def test_the_real_model_loads_and_detects_without_the_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Needs the ``rfdetr`` group and a pinned checkpoint under RFDETR_WEIGHTS_DIR."""
    pytest.importorskip("rfdetr")
    import yaml

    repo = Path(__file__).resolve().parents[1]
    raw = yaml.safe_load((repo / "configs" / "pipeline_rfdetr_coco.yaml").read_text())
    weights = RFDetrWeights(**raw["detector"]["weights"])
    try:
        path = resolve_weights(weights, weights_root(repo / ".env"))
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        pytest.skip(f"no pinned RF-DETR checkpoint: {e}")

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("loading or running the model opened a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    model = load_rfdetr(path, device="cpu", resolution=None)
    found = RFDetrDetector(model, PLAYER).detect(IMAGE, 1)
    assert found.bbox_xyxy_px.shape[1] == 4
