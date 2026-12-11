"""ND step A: one detection pass, cached, read back as the live detector would give it."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from fake_rfdetr import BALL, PERSON, FakeRfDetr
from test_pipeline import _make_clip
from test_tracking_bytetrack import CONFIG as BYTETRACK
from test_tracking_bytetrack import _Boxes, _InnerStub

from bfcv import research_cli as cli
from bfcv.detection_cache import (
    CachedDetector,
    CachedDetectorConfig,
    ball_box_arrays,
    detect_frames,
    load_cache,
    save_cache,
)
from bfcv.detection_rfdetr import RFDetrConfig, RFDetrDetector
from bfcv.eval.results import Revision
from bfcv.interfaces import Detector
from bfcv.touch.ball_boxes import load_ball_boxes, save_ball_boxes
from bfcv.touch.config import (
    BallTrackRunConfig,
    DetectionCacheRunConfig,
    PlayerBoxesRunConfig,
)
from bfcv.tracking import ByteTrackTracker

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE = np.zeros((240, 320, 3), dtype=np.uint8)
CLASS_MAP = {PERSON: 0, BALL: 1}  # BENCH is dropped, as an unmapped class
FRAMES = list(range(1, 41))


def _raw(seed: int = 3, floor: float = 0.01) -> RFDetrDetector:
    return RFDetrDetector(FakeRfDetr(seed, 320, 240), RFDetrConfig((0, 1), floor, CLASS_MAP, None))


def _yaml(name: str) -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())


def test_cached_detector_is_a_detector() -> None:
    arrays = detect_frames(_raw(), [1], lambda f: IMAGE)
    assert isinstance(CachedDetector(arrays, CachedDetectorConfig((0,), 0.25, None)), Detector)


@pytest.mark.parametrize(
    ("classes", "threshold", "nms_iou"), [((0,), 0.25, None), ((0, 1), 0.4, 0.3), ((1,), 0.1, None)]
)
def test_the_cache_gives_what_the_live_detector_gives(
    classes: tuple[int, ...], threshold: float, nms_iou: float | None
) -> None:
    # The fake picks its boxes before it thresholds them, as DETR's top-k does: two
    # fakes of one seed give the same boxes over any threshold.
    arrays = detect_frames(_raw(), FRAMES, lambda f: IMAGE)
    cached = CachedDetector(arrays, CachedDetectorConfig(classes, threshold, nms_iou))
    live = RFDetrDetector(
        FakeRfDetr(3, 320, 240), RFDetrConfig(classes, threshold, CLASS_MAP, nms_iou)
    )
    n = 0
    for f in FRAMES:
        a, b = cached.detect(IMAGE, f), live.detect(IMAGE, f)
        for field in ("frame_idx", "bbox_xyxy_px", "score", "class_id"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
        n += len(a)
    assert n > 10  # the comparison saw boxes


def test_the_cache_keeps_every_mapped_class_from_the_floor() -> None:
    arrays = detect_frames(_raw(), FRAMES, lambda f: IMAGE)
    assert set(np.unique(arrays["det_class"])) == {0, 1}
    assert arrays["det_score"].min() > 0.01
    assert arrays["det_bbox"].shape == (len(arrays["det_frame"]), 4)
    assert len(arrays["load_s"]) == len(arrays["detect_s"]) == len(FRAMES)


def test_a_frame_without_an_image_is_not_run_and_cannot_be_read() -> None:
    arrays = detect_frames(_raw(), [1, 2, 3], lambda f: None if f == 2 else IMAGE)
    assert arrays["run_frames"].tolist() == [1, 3]
    cached = CachedDetector(arrays, CachedDetectorConfig((0, 1), 0.01, None))
    with pytest.raises(KeyError, match="frame 2"):
        cached.detect(IMAGE, 2)


def test_an_empty_frame_list_gives_empty_arrays(tmp_path: Path) -> None:
    arrays = detect_frames(_raw(), [], lambda f: IMAGE)
    assert arrays["det_bbox"].shape == (0, 4) and len(arrays["det_class"]) == 0
    save_cache(tmp_path / "c.npz", arrays)
    assert load_cache(tmp_path / "c.npz")["det_bbox"].shape == (0, 4)


def test_the_ball_class_goes_into_the_b3_cache_format(tmp_path: Path) -> None:
    arrays = detect_frames(_raw(), FRAMES, lambda f: IMAGE)
    path = tmp_path / "SNGS-001__rfdetr1120.npz"
    save_ball_boxes(path, ball_box_arrays(arrays, 1, 0.05))
    detections, frames = load_ball_boxes(tmp_path, "SNGS-001", "rfdetr1120", 1)
    keep = (arrays["det_class"] == 1) & (arrays["det_score"] >= 0.05)
    assert keep.sum() > 0 and len(detections) == keep.sum()
    np.testing.assert_array_equal(detections.bbox_xyxy_px, arrays["det_bbox"][keep])
    np.testing.assert_array_equal(frames, FRAMES)


def test_the_nd_configs_take_the_detector_and_tracker_of_pipeline_rfdetr_s2() -> None:
    a6 = _yaml("pipeline_rfdetr_s2")
    cache = DetectionCacheRunConfig.from_dict(
        "touch_rfdetr_detections", _yaml("touch_rfdetr_detections")
    )
    assert cache.pipeline_config == Path("configs/pipeline_rfdetr_s2.yaml")
    assert (cache.pad_frames, cache.conf_floor, cache.device, cache.clips) == (5, 0.01, "cpu", None)
    assert (cache.ball_variant, cache.ball_class, cache.ball_floor) == ("rfdetr1120", 1, 0.05)
    assert cache.ball_dir.parts[:2] == cache.out_dir.parts == ("outputs", "touch_rfdetr_detections")
    assert a6["detector"]["class_map"][3] == cache.ball_class

    raw = _yaml("touch_rfdetr_player_boxes")
    players = PlayerBoxesRunConfig.from_dict("touch_rfdetr_player_boxes", raw)
    assert players.weights is None and players.tracker is None and players.cached is not None
    assert players.cached.parts_dir == cache.parts_dir
    assert raw["player_tracker"]["bytetrack"] == a6["detector"]["tracker"]
    assert players.cached.detector.agnostic_nms_iou == a6["detector"]["agnostic_nms_iou"]
    assert players.cached.detector.classes == tuple(a6["player_tracker"]["classes"])
    nb = _yaml("touch_soccana_player_boxes")
    for key in ("seed", "cohort", "touch_labels", "player_class", "referee_class", "score"):
        assert raw[key] == nb[key], key
    assert raw["player_boxes"]["pad_frames"] == nb["player_boxes"]["pad_frames"]
    for path in (players.parts_dir, players.output, players.pairs):
        assert path.parts[:2] == ("outputs", "touch_rfdetr_player_boxes")

    for dev in ("cpu", "mps"):
        timing = _yaml(f"touch_rfdetr_detections_timing_{dev}")
        base = _yaml("touch_rfdetr_detections")
        section, base_section = timing.pop("detection_cache"), base.pop("detection_cache")
        assert timing == base
        assert (section.pop("device"), section.pop("clips")) == (dev, ["SNGS-066"])
        for key in ("device", "clips"):
            base_section.pop(key)
        assert json.dumps(section).replace(
            f"touch_rfdetr_detections_timing_{dev}", "touch_rfdetr_detections"
        ) == (json.dumps(base_section))


def test_touch_rfdetr_ball_track_is_touch_ball_track_stab_but_for_the_boxes() -> None:
    nd, b3 = _yaml("touch_rfdetr_ball_track"), _yaml("touch_ball_track_stab")
    assert nd["ball_boxes"] == {
        "dir": "outputs/touch_rfdetr_detections/ball_boxes",
        "variant": "rfdetr1120",
        "class_id": b3["ball_boxes"]["class_id"],
    }
    assert nd["outputs"] == {"ball_track": "outputs/touch_rfdetr_ball_track/ball_track.parquet"}
    for key in set(nd) | set(b3):
        if key not in ("ball_boxes", "outputs"):
            assert nd[key] == b3[key], key
    cfg = BallTrackRunConfig.from_dict("touch_rfdetr_ball_track", _yaml("touch_rfdetr_ball_track"))
    assert cfg.boxes_dir == Path("outputs/touch_rfdetr_detections/ball_boxes")


def test_the_detection_cache_config_refuses_bad_floors() -> None:
    raw = _yaml("touch_rfdetr_detections")
    raw["detection_cache"]["ball_boxes"]["conf_floor"] = 0.001
    with pytest.raises(ValueError, match="under the cache's floor"):
        DetectionCacheRunConfig.from_dict("x", raw)
    raw = _yaml("touch_rfdetr_player_boxes")
    raw["weights"] = {"repo_id": "a", "filename": "b", "revision": "c"}
    with pytest.raises(ValueError, match="runs no weights"):
        PlayerBoxesRunConfig.from_dict("x", raw)


def _labelled_clip(tmp_path: Path) -> tuple[Path, Any]:
    root = tmp_path / "gsr"
    clip, _ = _make_clip(root, 12, 1)
    (tmp_path / "labels").mkdir()
    pd.DataFrame(
        [("valid", clip.clip_id, 3, 6)], columns=["split", "clip_id", "start_frame", "end_frame"]
    ).to_csv(tmp_path / "labels" / "windows.csv", index=False)
    pd.DataFrame(
        [("valid", clip.clip_id, 4, 4, 1.0, 1.0, "foot")],
        columns=["split", "clip_id", "frame_idx", "track_id", "x_px", "y_px", "body_part"],
    ).to_csv(tmp_path / "labels" / "touches.csv", index=False)
    return root, clip


def test_run_writes_the_cache_and_the_ball_boxes_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root, clip = _labelled_clip(tmp_path)
    loaded: list[tuple[Path, str, int | None]] = []

    def fake_load(path: Path, device: str, resolution: int | None) -> FakeRfDetr:
        loaded.append((path, device, resolution))
        return FakeRfDetr(5, 320, 240)

    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env=None: root)
    monkeypatch.setattr(cli, "rfdetr_weights_root", lambda env=None: tmp_path)
    monkeypatch.setattr(cli, "resolve_rfdetr_weights", lambda w, r: tmp_path / w.file)
    monkeypatch.setattr(cli, "load_rfdetr", fake_load)
    monkeypatch.setattr(cli, "set_num_threads", lambda n: None)
    monkeypatch.setattr(cli, "git_revision", lambda repo: Revision("c" * 40, False))
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "pipeline_rfdetr_s2.yaml").write_text(
        (REPO_ROOT / "configs" / "pipeline_rfdetr_s2.yaml").read_text()
    )
    raw = _yaml("touch_rfdetr_detections_timing_mps")
    raw["touch_labels"] = {"windows": "labels/windows.csv"}
    raw["cohort"] = {"splits": ["valid"], "actions": ["Corner"]}
    raw["detection_cache"]["clips"] = [clip.clip_id]
    raw["detection_cache"]["pad_frames"] = 1
    cfg = DetectionCacheRunConfig.from_dict("nd", raw)

    assert cli._run_detection_cache(cfg) == 0
    assert loaded == [(tmp_path / "a6_train_rfdetr_medium_1120.pth", "mps", 1120)]
    arrays = load_cache(tmp_path / cfg.parts_dir / f"{clip.clip_id}.npz")
    # Frames 2 to 7, the window padded by one; frame 7 has no JPEG.
    assert arrays["run_frames"].tolist() == [2, 3, 4, 5, 6]
    assert set(np.unique(arrays["det_class"])) <= {0, 1, 2}
    ball, _ = load_ball_boxes(tmp_path / cfg.ball_dir, clip.clip_id, "rfdetr1120", 1)
    assert len(ball) == int(((arrays["det_class"] == 1) & (arrays["det_score"] >= 0.05)).sum())
    card = json.loads((tmp_path / cfg.out_dir / "card.json").read_text())
    assert (card["frames"], card["devices"], card["clips"]) == (5, ["mps"], 1)
    assert card["weights_sha256"] == _yaml("pipeline_rfdetr_s2")["detector"]["weights"]["sha256"]

    assert cli._run_detection_cache(cfg) == 0  # the part is kept, the model not loaded again
    assert len(loaded) == 1
    np.testing.assert_array_equal(
        load_cache(tmp_path / cfg.parts_dir / f"{clip.clip_id}.npz")["det_bbox"], arrays["det_bbox"]
    )
    assert "s per frame" in capsys.readouterr().out

    raw["detection_cache"]["clips"] = ["SNGS-999"]
    assert cli._run_detection_cache(DetectionCacheRunConfig.from_dict("nd", raw)) == 1
    raw["detection_cache"]["clips"] = None
    raw["detection_cache"]["out_dir"] = "data/nd"
    assert cli._run_detection_cache(DetectionCacheRunConfig.from_dict("nd", raw)) == 1
    assert "nothing under data/" in capsys.readouterr().err


def test_eval_refuses_a_detection_cache(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli._eval("touch_rfdetr_detections") == 1
    assert "nothing to score" in capsys.readouterr().err


def test_player_boxes_read_the_cache_through_bytetrack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, clip = _labelled_clip(tmp_path)
    arrays = detect_frames(
        RFDetrDetector(
            FakeRfDetr(
                0, 320, 240, boxes=[(PERSON, 10, 20, 30, 80, 0.9), (PERSON, 50, 20, 70, 80, 0.2)]
            ),
            RFDetrConfig((0, 1), 0.01, CLASS_MAP, None),
        ),
        range(2, 8),
        lambda f: IMAGE if f < 7 else None,
    )
    save_cache(
        tmp_path / "outputs" / "touch_rfdetr_detections" / "parts" / f"{clip.clip_id}.npz", arrays
    )
    made: list[CachedDetector] = []

    def stubbed(detector: CachedDetector, config: Any) -> ByteTrackTracker:
        expected = PlayerBoxesRunConfig.from_dict("x", _yaml("touch_rfdetr_player_boxes")).cached
        assert expected is not None and config == expected.tracker
        made.append(detector)
        return ByteTrackTracker(detector, BYTETRACK, new_tracker=_InnerStub, new_detections=_Boxes)

    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env=None: root)
    monkeypatch.setattr(cli, "ByteTrackTracker", stubbed)
    raw = _yaml("touch_rfdetr_player_boxes")
    raw["touch_labels"] = {"touches": "labels/touches.csv", "windows": "labels/windows.csv"}
    raw["cohort"] = {"splits": ["valid"], "actions": ["Corner"]}
    raw["player_boxes"]["pad_frames"] = 1
    cfg = PlayerBoxesRunConfig.from_dict("nd", raw)

    assert cli._run_player_boxes(cfg) == 0
    assert len(made) == 1
    table = pd.read_parquet(tmp_path / cfg.output)
    # Only the box over the threshold of 0.25, on every frame of the padded window.
    assert sorted(table["frame_idx"]) == [2, 3, 4, 5, 6]
    assert (table["x1_px"] == 10).all() and (table["track_id"] >= 0).all()

    (tmp_path / cfg.output).unlink()
    for part in (tmp_path / cfg.parts_dir).glob("*.parquet"):
        part.unlink()
    (tmp_path / "outputs" / "touch_rfdetr_detections" / "parts" / f"{clip.clip_id}.npz").unlink()
    assert cli._run_player_boxes(cfg) == 1  # no cache file: refused, nothing tracked
