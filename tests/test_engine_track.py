"""The tracking stage (bfcv.engine.track): parameters, replay of the detections through a
tracker (every frame fed with its time, empty ones included), births backfilled, a fresh
tracker per shot with run-wide ids, roles, the table contract and the stage in a run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from test_engine_detect import RFDETR_ARM, dets
from test_engine_ingest_shots import GREEN_PARAMS, write_segments
from test_engine_run import VIDEO, write_registry

from bfcv import registry
from bfcv.engine import detect, schema, track
from bfcv.engine.run import EngineConfig, EngineError, available_stages, plan_stages, run_engine
from bfcv.eval.results import Revision

REVISION = Revision(commit="0" * 40, dirty=False)
BYTETRACK: dict[str, Any] = {
    "tracker": "bytetrack",
    "score_floor": 0.1,
    "buffer_s": 1.0,
    "minimum_consecutive_frames": 1,
    "minimum_iou_threshold": 0.1,
    "high_conf_det_threshold": 0.6,
    "track_activation_threshold": 0.25,
    "backfill": True,
}
OCSORT: dict[str, Any] = {
    "tracker": "ocsort",
    "score_floor": 0.1,
    "buffer_s": 1.0,
    "minimum_consecutive_frames": 3,
    "minimum_iou_threshold": 0.3,
    "high_conf_det_threshold": 0.6,
    "direction_consistency_weight": 0.2,
    "delta_t": 3,
    "backfill": True,
}


def params(**change: Any) -> track.TrackerParams:
    return track.TrackerParams.from_dict({**BYTETRACK, **change})


def boxes_table(rows: list[tuple[int, float, float]], score: float = 0.9) -> pd.DataFrame:
    """Boxes 40 by 100 px at ``(frame, x1, y1)``, det ids in row order within a frame."""
    df = pd.DataFrame(rows, columns=["frame", "x1_px", "y1_px"])
    df["x2_px"], df["y2_px"] = df["x1_px"] + 40, df["y1_px"] + 100
    df["score_raw"] = score
    df["det_id"] = df.groupby("frame").cumcount()
    return df


def frames_table(n: int, fps: float = 25.0, first: int = 1) -> pd.DataFrame:
    f = np.arange(first, first + n)
    return pd.DataFrame({"frame": f, "t_s": (f - 1) / fps})


# Parameters --------------------------------------------------------------------------


def test_both_trackers_parse_and_the_buffer_is_in_seconds() -> None:
    assert params().lost_track_buffer == 30  # the package's frames at 30 fps
    assert params(buffer_s=2.5).lost_track_buffer == 75
    oc = track.TrackerParams.from_dict(OCSORT)
    assert oc.delta_t == 3 and oc.track_activation_threshold is None


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"tracker": "botsort"}, "tracker must be"),
        ({"delta_t": 3}, "unknown keys"),
        ({"buffer_s": 0}, "buffer_s"),
        ({"score_floor": 1.5}, "score_floor"),
        ({"minimum_consecutive_frames": 0}, "minimum_consecutive_frames"),
    ],
)
def test_bad_parameters_are_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(EngineError, match=message):
        track.TrackerParams.from_dict({**BYTETRACK, **change})


def test_a_missing_key_is_refused() -> None:
    raw = {k: v for k, v in BYTETRACK.items() if k != "backfill"}
    with pytest.raises(EngineError, match="missing keys"):
        track.TrackerParams.from_dict(raw)


# Replay through a stand-in tracker -----------------------------------------------------


class Recorder:
    """Stands in for a ``trackers`` tracker: records each update and gives every box the
    id of its position in the frame."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, float]] = []

    def update(self, detections: Any, timestamp: float | None = None) -> Any:
        assert timestamp is not None
        self.calls.append((len(detections), timestamp))
        detections.tracker_id = np.arange(len(detections))
        return detections


class Boxes:
    """A minimal ``supervision.Detections``: boxes, scores and per-box data."""

    def __init__(
        self,
        xyxy: np.ndarray,
        confidence: np.ndarray,
        class_id: np.ndarray,
        data: dict[str, np.ndarray],
    ) -> None:
        self.xyxy, self.confidence, self.class_id, self.data = xyxy, confidence, class_id, data
        self.tracker_id: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.xyxy)


def test_every_frame_is_fed_in_order_with_its_time_empty_ones_too() -> None:
    rec = Recorder()
    boxes = boxes_table([(1, 0, 0), (1, 100, 0), (3, 0, 0)])
    frames = frames_table(4)
    out = track.run_tracker(frames, boxes, params(), 25.0, lambda: rec, Boxes)
    assert rec.calls == [(2, 0.0), (0, 0.04), (1, 0.08), (0, 0.12)]
    assert out[["frame", "det_id", "local_id"]].values.tolist() == [[1, 0, 0], [1, 1, 1], [3, 0, 0]]
    assert not out["backfilled"].any()


def test_backfill_gives_a_birth_its_unassigned_boxes_back() -> None:
    # The tracker confirmed id 7 on frame 3; frames 1 and 2 hold its box (and a far one).
    boxes = boxes_table([(1, 0, 0), (1, 500, 0), (2, 2, 0), (2, 500, 0), (3, 4, 0)])
    followed = pd.DataFrame({"frame": [3], "det_id": [0], "local_id": [7], "backfilled": [False]})
    out = track.backfill_births(followed, boxes, [1, 2, 3], max_frames=3, min_iou=0.3)
    assert sorted(out[["frame", "det_id", "local_id"]].values.tolist()) == [
        [1, 0, 7],
        [2, 0, 7],
        [3, 0, 7],
    ]
    assert out["backfilled"].tolist() == [False, True, True]
    # Never further back than asked, never a box with too little overlap.
    one = track.backfill_births(followed, boxes, [1, 2, 3], max_frames=1, min_iou=0.3)
    assert len(one) == 2
    far = track.backfill_births(followed, boxes, [1, 2, 3], max_frames=3, min_iou=0.99)
    assert len(far) == 1


def test_a_box_is_backfilled_into_one_tracklet_only() -> None:
    boxes = boxes_table([(1, 0, 0), (2, 0, 0), (2, 3, 0)])
    followed = pd.DataFrame(
        {"frame": [2, 2], "det_id": [0, 1], "local_id": [1, 2], "backfilled": [False, False]}
    )
    out = track.backfill_births(followed, boxes, [1, 2], max_frames=2, min_iou=0.1)
    assert len(out) == 3 and out.duplicated(["frame", "det_id"]).sum() == 0


def test_roles_are_one_score_weighted_vote_per_tracklet() -> None:
    roles = track.tracklet_roles(
        pd.Series(["player", "goalkeeper", "goalkeeper", "referee", "player"]),
        pd.Series([0.9, 0.5, 0.5, 0.4, 0.4]),
        pd.Series([1, 1, 1, 2, 2]),
    )
    # Track 1: goalkeeper 1.0 over player 0.9. Track 2: a tie goes to schema.ROLES order.
    assert roles.tolist() == ["goalkeeper"] * 3 + ["player"] * 2


# The table over shots --------------------------------------------------------------------


def detections_of(boxes: pd.DataFrame, frames: pd.DataFrame, cls: str = "player") -> pd.DataFrame:
    f = frames.set_index("frame")
    return pd.DataFrame(
        {
            "run_id": "r",
            "frame": boxes["frame"],
            "source_frame": boxes["frame"] - 1,
            "t_s": f.loc[boxes["frame"], "t_s"].to_numpy(),
            "shot_id": 0,
            "det_id": boxes["det_id"],
            "cls": cls,
            **{c: boxes[c] for c in ("x1_px", "y1_px", "x2_px", "y2_px")},
            "score_raw": boxes["score_raw"],
            "detector_sha": "abc",
        }
    )


def two_shots() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_id": "r",
            "shot_id": [0, 1],
            "first_frame": [1, 4],
            "last_frame": [3, 6],
            "first_source_frame": [0, 3],
            "last_source_frame": [2, 5],
            "shot_type": "main_wide",
            "live_candidate": True,
            "green_share": 0.5,
            "box_height_share": 0.1,
            "n_boxes": 1.0,
        }
    )


def test_a_fresh_tracker_per_shot_and_ids_unique_across_the_run() -> None:
    frames = frames_table(6).assign(run_id="r", source_frame=np.arange(6))
    # The same box on every frame, plus a ball and a weak person box that are not tracked.
    boxes = boxes_table([(f, 10, 10) for f in range(1, 7)])
    dets_ = pd.concat(
        [
            detections_of(boxes, frames),
            detections_of(boxes_table([(2, 300, 0)], 0.05), frames).assign(det_id=1),
            detections_of(boxes_table([(5, 600, 0)]), frames, "ball").assign(det_id=1),
        ],
        ignore_index=True,
    )
    built: list[Recorder] = []

    def new() -> Recorder:
        built.append(Recorder())
        return built[-1]

    table = track.tracklets_table(
        "r", frames, two_shots(), dets_, params(backfill=False), 25.0, new, Boxes
    )
    schema.validate("tracklets", table)
    assert len(built) == 2  # one tracker per shot
    assert [len(r.calls) for r in built] == [3, 3]
    # Both trackers call their box id 0; the run gives them 0 and 1.
    assert table.groupby("track_id")["shot_id"].unique().map(list).to_dict() == {0: [0], 1: [1]}
    assert table["det_id"].tolist() == [0] * 6
    assert set(table["role"]) == {"player"}
    assert table["foot_x_px"].tolist() == [30.0] * 6 and table["foot_y_px"].tolist() == [110.0] * 6


def test_no_boxes_give_an_empty_valid_table() -> None:
    frames = frames_table(6).assign(run_id="r", source_frame=np.arange(6))
    table = track.tracklets_table(
        "r", frames, two_shots(), schema.empty_table("detections"), params(), 25.0, Recorder, Boxes
    )
    schema.validate("tracklets", table)
    assert table.empty


# The real trackers -----------------------------------------------------------------------


def moving(n: int, gap: range = range(0), fps: float = 25.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One person walking right at 75 px/s, absent on the frames of ``gap``."""
    rows = [(f, 100 + 75 * (f - 1) / fps, 100) for f in range(1, n + 1) if f not in gap]
    return frames_table(n, fps), boxes_table(rows)


def test_the_same_ids_as_the_set_piece_bytetrack_on_the_same_boxes() -> None:
    pytest.importorskip("trackers")
    from bfcv.interfaces import Detections
    from bfcv.tracking import ByteTrackConfig, ByteTrackTracker

    frames, a = moving(30, gap=range(10, 13))
    b = boxes_table([(f, 600, 100) for f in range(5, 31)])
    boxes = pd.concat([a, b]).sort_values("frame", kind="stable")
    boxes["det_id"] = boxes.groupby("frame").cumcount()

    class Replay:
        def detect(self, image: Any, f: int) -> Detections:
            g = boxes[boxes["frame"] == f]
            return Detections(
                frame_idx=np.full(len(g), f),
                bbox_xyxy_px=g[["x1_px", "y1_px", "x2_px", "y2_px"]].to_numpy(float),
                score=g["score_raw"].to_numpy(float),
                class_id=np.zeros(len(g), dtype=np.int64),
            )

    app = ByteTrackTracker(Replay(), ByteTrackConfig(30, 25.0, 0.25, 1, 0.1, 0.6, False))
    theirs = set()
    for f in frames["frame"]:
        with np.errstate(all="ignore"):  # Accelerate's spurious flags (bfcv.engine.track)
            t = app.update(None, int(f))
        theirs |= {
            (int(f), float(x), int(i))
            for x, i in zip(t.detections.bbox_xyxy_px[:, 0], t.track_id, strict=True)
            if i >= 0
        }
    mine = track.run_tracker(frames, boxes, params(backfill=False), 25.0)
    mine = mine.merge(boxes, on=["frame", "det_id"])
    assert set(zip(mine["frame"], mine["x1_px"], mine["local_id"], strict=True)) == theirs


def test_a_gap_shorter_than_the_buffer_keeps_the_id_a_longer_one_does_not() -> None:
    pytest.importorskip("trackers")
    for fps in (25.0, 50.0):  # the budget is in seconds at any frame rate
        short = range(10, 10 + int(0.6 * fps))  # 0.6 s without a box
        frames, boxes = moving(int(3 * fps), gap=short, fps=fps)
        out = track.track_shot(frames, boxes, params(buffer_s=1.0), fps)
        assert out["local_id"].nunique() == 1
        long = range(10, 10 + int(1.6 * fps))
        frames, boxes = moving(int(3 * fps), gap=long, fps=fps)
        out = track.track_shot(frames, boxes, params(buffer_s=1.0), fps)
        assert out["local_id"].nunique() == 2


def test_births_are_backfilled_so_every_box_is_followed() -> None:
    pytest.importorskip("trackers")
    frames, boxes = moving(20)
    plain = track.track_shot(frames, boxes, params(backfill=False), 25.0)
    assert plain["frame"].min() == 2  # the package confirms a track on its second box
    full = track.track_shot(frames, boxes, params(), 25.0)
    assert sorted(full["frame"]) == list(range(1, 21))
    assert full["backfilled"].sum() == 1
    oc = track.track_shot(frames, boxes, track.TrackerParams.from_dict(OCSORT), 25.0)
    assert sorted(oc["frame"]) == list(range(1, 21)) and oc["local_id"].nunique() == 1


# The stage in a run ----------------------------------------------------------------------


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    workspace, videos = tmp_path / "ws", tmp_path / "videos"
    write_segments(videos / VIDEO)
    write_registry(workspace / registry.REGISTRY_DIR)
    # One person box on every frame, in the same place through all three shots.
    monkeypatch.setattr(
        detect,
        "build_detector",
        lambda arm, device: lambda image: dets([[1, 2, 20, 40]], [0.9], [0]),
    )
    return {"workspace": workspace, "videos": videos}


def engine_run(ws: dict[str, Any], track_params: dict[str, Any]) -> Any:
    stages = {
        "ingest": {},
        "shots": GREEN_PARAMS,
        "detect": {"arm": RFDETR_ARM},
        "track": track_params,
    }
    cfg = EngineConfig.from_dict("synthetic", {"video": VIDEO, "stages": stages})
    return run_engine(cfg, ws["workspace"], ws["videos"], available_stages(), REVISION)


def test_the_stage_is_registered_and_needs_detections() -> None:
    assert available_stages()["track"] is track.TRACK
    cfg = EngineConfig.from_dict("x", {"video": VIDEO, "stages": {"track": BYTETRACK}})
    with pytest.raises(EngineError, match="needs"):
        plan_stages(cfg, available_stages())


def test_no_tracklet_spans_a_cut(ws: dict[str, Any]) -> None:
    pytest.importorskip("trackers")
    result = engine_run(ws, BYTETRACK)
    table = schema.read_table("tracklets", result.run_dir / "track")
    shots = schema.read_table("shots", result.run_dir / "shots")
    frames = schema.read_table("frames", result.run_dir / "ingest")
    assert len(shots) == 3
    # The box never moves, yet each shot has its own tracklet, covering all its frames.
    assert table.groupby("track_id")["shot_id"].nunique().max() == 1
    assert table["track_id"].nunique() == 3
    assert len(table) == len(frames)
    for s in shots.itertuples():
        mine = table[table["shot_id"] == s.shot_id]
        assert mine["frame"].min() == s.first_frame and mine["frame"].max() == s.last_frame


def test_a_changed_tracker_parameter_reruns_tracking_only(ws: dict[str, Any]) -> None:
    pytest.importorskip("trackers")
    engine_run(ws, BYTETRACK)
    result = engine_run(ws, {**BYTETRACK, "buffer_s": 2.0})
    assert [r.cache_hit for r in result.stages] == [True, True, True, False]
