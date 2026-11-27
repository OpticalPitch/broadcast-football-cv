"""Labelling plan on SoccerTrack v2, phase 1: MOT boxes with the role and side of their
tied GSR track, as pre-labels in the A6 dataset layout."""

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from test_soccertrack_positions import _calibration, _video_px

from bfcv import cli
from bfcv.eval.results import Revision
from bfcv.soccertrack_labels import (
    DERIVED_COLUMNS,
    SoccerTrackLabelsConfig,
    attach_attributes,
    match_labels,
    motion_ties,
)
from bfcv.soccertrack_positions import GSR_COLUMNS

ROLES = {"player": "player", "goalkeeper": "goalkeeper"}
# GSR track: role and side.
TRACKS = {1: ("player", "left"), 2: ("player", "right"), 3: ("goalkeeper", "left"),
          4: ("player", "right")}  # fmt: skip


def _xy(track: int, frame: int) -> tuple[float, float]:
    """Pitch position (corner origin) of a GSR track: each moves on its own path."""
    return (
        20.0 + 15 * track + 3 * np.sin(0.2 * frame + track),
        15.0 + 8 * track + 2 * np.cos(0.15 * frame + 2 * track),
    )


def _gsr(frames: range, sides: dict[int, str] | None = None) -> pd.DataFrame:
    rows = []
    for f in frames:
        for t, (role, side) in TRACKS.items():
            s = (
                side
                if sides is None
                else sides.get(t, side)
                if f > frames[len(frames) // 2]
                else side
            )
            rows.append(("1st", f, t, role, s, *_xy(t, f)))
    return pd.DataFrame(rows, columns=GSR_COLUMNS)


def _mot(frames: range, offset: int, to_px: Any, bias_m: float = 0.0) -> pd.DataFrame:
    """MOT boxes of the GSR tracks (ids 10 + the GSR id), MOT frame m at GSR frame
    m + 1 + offset, the feet drawn ``bias_m`` metres off in x (a calibration error)."""
    rows = []
    for m in frames:
        for t in TRACKS:
            x, y = _xy(t, m + 1 + offset)
            u, v = to_px(x + bias_m, y)
            rows.append((m, 10 + t, u - 4.0, v - 20.0, u + 4.0, v))
    return pd.DataFrame(rows, columns=["mot_frame", "track_id", "x1_px", "y1_px", "x2_px", "y2_px"])


def _tenfold(x: float, y: float) -> tuple[float, float]:
    return 10 * x, 10 * y


def _to_pitch(px: np.ndarray) -> np.ndarray:
    return np.asarray(px, dtype=np.float64).reshape(-1, 2) / 10


def _raw() -> dict[str, Any]:
    return yaml.safe_load((cli.REPO_ROOT / "configs" / "st2_labels.yaml").read_text())


def test_the_config_reads_and_refuses_what_it_cannot_label() -> None:
    cfg = SoccerTrackLabelsConfig.from_dict("st2_labels", _raw())
    assert [m.name for m in cfg.matches if m.split != "train"] == ["118578", "128057", "132831"]
    assert cfg.label_names == ("player", "goalkeeper", "referee", "ball", "ignore")
    assert cfg.prelabels("valid") == Path("outputs/st2_labels/prelabels/valid.json")

    raw = _raw()
    raw["soccertrack_labels"]["roles"]["goalkeeper"] = "keeper"
    with pytest.raises(ValueError, match="not one of the classes"):
        SoccerTrackLabelsConfig.from_dict("x", raw)
    raw = _raw()
    raw["soccertrack_labels"]["matches"] = [
        m for m in raw["soccertrack_labels"]["matches"] if m["split"] != "valid"
    ]
    with pytest.raises(ValueError, match="no match in valid"):
        SoccerTrackLabelsConfig.from_dict("x", raw)
    raw = _raw()
    raw["soccertrack_labels"]["matches"].append(raw["soccertrack_labels"]["matches"][0])
    with pytest.raises(ValueError, match="listed twice"):
        SoccerTrackLabelsConfig.from_dict("x", raw)
    raw = _raw()
    raw["soccertrack_labels"]["matches"][0]["split"] = "val"
    with pytest.raises(ValueError, match="split must be"):
        SoccerTrackLabelsConfig.from_dict("x", raw)


def test_the_tie_by_motion_holds_where_the_positions_are_off() -> None:
    gsr = _gsr(range(1, 61))
    # Every foot 20 m off in x: by position, MOT track 11 would sit on GSR track 2 and so on.
    feet = gsr.rename(columns={"track_id": "mot_track"}).assign(
        mot_track=lambda d: d["mot_track"] + 10, x_m=lambda d: d["x_m"] + 20.0
    )
    assert motion_ties(feet, gsr, min_steps=10) == {11: 1, 12: 2, 13: 3, 14: 4}
    # Too few displacements in common: nothing is tied.
    assert motion_ties(feet, gsr, min_steps=100) == {}


def test_each_mot_box_takes_the_role_and_side_of_its_tied_track() -> None:
    offset = 3
    frames = list(range(0, 60, 5))
    mot = _mot(range(0, 60), offset, _tenfold, bias_m=0.5)
    # Track 14's feet (450 to 490 px) reach past the bottom of a 480 px high image.
    found = match_labels(
        mot, _gsr(range(1, 70)), frames, offset, _to_pitch, ROLES, (1000, 480), 4, 5
    )
    assert found.problems == []
    boxes = found.boxes
    assert len(boxes) == 4 * len(frames)
    assert set(DERIVED_COLUMNS) - set(boxes.columns) == {"split", "match", "image"}
    assert (boxes["frame_idx"] == boxes["mot_frame"] + 1 + offset).all()
    by_track = boxes.groupby("mot_track")[["gsr_track", "role", "side", "class"]].first()
    assert by_track.loc[13].tolist() == [3, "goalkeeper", "left", "goalkeeper"]
    assert by_track.loc[12].tolist() == [2, "player", "right", "player"]
    assert boxes["x2_px"].max() <= 1000 and boxes["y2_px"].max() <= 480
    c = found.checks
    assert (c["tied"], c["tied_share"], c["motion_agree"]) == (4, 1.0, 4)
    assert c["tie_median_m"] == pytest.approx(0.5, abs=1e-6)
    assert c["boxes_goalkeeper"] == len(frames) and c["boxes_player"] == 3 * len(frames)
    assert c["goalkeeper_per_frame_max"] == 1 and c["frames_under_min_boxes"] == 0
    assert c["boxes_clipped"] > 0 and c["boxes_dropped"] == 0
    # A box wholly outside the image is dropped, not clipped.
    found = match_labels(
        mot, _gsr(range(1, 70)), frames, offset, _to_pitch, ROLES, (500, 600), 4, 5
    )
    assert found.checks["boxes_dropped"] > 0 and (found.boxes["x1_px"] < 500).all()


def test_a_track_that_changes_side_or_is_left_untied_stops_the_set() -> None:
    offset = 0
    frames = list(range(0, 60, 5))
    mot = _mot(range(0, 60), offset, _tenfold)
    found = match_labels(
        mot,
        _gsr(range(1, 70), sides={2: "left"}),
        frames,
        offset,
        _to_pitch,
        ROLES,
        (2000, 900),
        4,
        5,
    )
    assert any("more than one role or side: [2]" in p for p in found.problems)

    extra = mot[mot["track_id"] == 11].assign(track_id=99, x1_px=lambda d: d["x1_px"] + 300)
    gsr = _gsr(range(1, 70))
    found = match_labels(
        pd.concat([mot, extra]), gsr, frames, offset, _to_pitch, ROLES, (2000, 900), 4, 5
    )
    assert any("not tied to a GSR track: [99]" in p for p in found.problems)
    assert found.checks["tied_share"] == pytest.approx(4 / 5)


def test_attributes_follow_the_annotations_in_order() -> None:
    coco = {"images": [], "categories": [], "annotations": [{"id": 1}, {"id": 2}]}
    boxes = pd.DataFrame({"side": ["left", "right"], "mot_track": np.array([3, 4])})
    out = attach_attributes(coco, boxes, ["side", "mot_track"])
    assert out["annotations"][1] == {"id": 2, "attributes": {"side": "right", "mot_track": 4}}
    assert "attributes" not in coco["annotations"][0]  # the input is left alone
    with pytest.raises(ValueError, match="2 annotations against 1 boxes"):
        attach_attributes(coco, boxes.head(1), ["side"])


def _gsr_json(frames: range) -> dict[str, Any]:
    images, annotations = [], []
    for f in frames:
        image_id = f"39{f:06d}"
        images.append({"image_id": image_id, "file_name": f"{f:06d}.jpg"})
        for t, (role, side) in TRACKS.items():
            x, y = _xy(t, f)
            annotations.append(
                {"image_id": image_id, "supercategory": "object", "track_id": t,
                 "attributes": {"role": role, "team": side},
                 "bbox_pitch": {"x_bottom_middle": x - 52.5, "y_bottom_middle": y - 34.0}}
            )  # fmt: skip
    return {"images": images, "annotations": annotations}


def _write_video(path: Path, n_frames: int, size: tuple[int, int]) -> None:
    """Frame i has brightness 3 * i + 10."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, size)
    assert writer.isOpened()
    for i in range(n_frames):
        writer.write(np.full((size[1], size[0], 3), 3 * i + 10, dtype=np.uint8))
    writer.release()


def _synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Three matches, one per split, each a copy of the same synthetic one: GSR on frames
    1 to 60, the MOT clip from video frame 4 (offset 3), MOT frames 0 to 39."""
    raw = _raw()
    entries = []
    for name, split in (("900001", "train"), ("900002", "valid"), ("900003", "test")):
        match = tmp_path / "videos" / "soccertrack_v2" / name
        (match / "raw").mkdir(parents=True)
        (match / "mot").mkdir()
        _calibration(match / "raw")
        _write_video(match / "half.avi", 60, (1000, 800))
        (match / "gsr.json").write_text(json.dumps(_gsr_json(range(1, 61))))
        mot = _mot(range(0, 40), 3, lambda x, y: tuple(_video_px([x, y])[0]))
        lines = [
            f"{r.mot_frame},{r.track_id},{r.x1_px},{r.y1_px},{r.x2_px - r.x1_px},"
            f"{r.y2_px - r.y1_px},-1,-1,-1,-1"
            for r in mot.itertuples()
        ]
        (match / "mot" / "clip.txt").write_text("\n".join(lines) + "\n")
        entries.append(
            {"match_dir": f"soccertrack_v2/{name}", "split": split, "half": "1st", "offset": 3,
             "video": "half.avi", "gsr": "gsr.json", "mot": "mot/clip.txt",
             "intrinsics": "raw/intrinsics.npz", "homography": "raw/h.npy"}
        )  # fmt: skip
    s = raw["soccertrack_labels"]
    s |= {"matches": entries, "every": 5, "min_boxes": 4, "min_steps": 5}
    s |= {"out_dir": "out/st2_labels", "results_dir": "out/eval"}
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(cli, "video_root", lambda env=None: tmp_path / "videos")
    monkeypatch.setattr(cli, "git_revision", lambda repo: Revision("c" * 40, False))
    return raw


def test_run_writes_the_a6_layout_and_eval_its_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _synthetic(tmp_path, monkeypatch)
    cfg = SoccerTrackLabelsConfig.from_dict("st2_labels", raw)
    assert cli._eval_soccertrack_labels(cfg) == 1  # nothing written yet
    assert cli._run_soccertrack_labels(cfg) == 0
    out = tmp_path / "out" / "st2_labels"
    frames = pd.read_parquet(out / "frames.parquet")
    assert len(frames) == 3 * 8  # MOT frames 0, 5, ..., 35
    assert sorted(frames["frame_idx"].unique()) == [4, 9, 14, 19, 24, 29, 34, 39]
    train = frames[frames["split"] == "train"].iloc[1]
    image = cv2.imread(str(out / "train" / train["image"]))
    assert round((image.mean() - 10) / 3) == train["frame_idx"] - 1  # video frame 9 is index 8
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["dataset_sha256"] is None and manifest["split_frozen"] is False
    coco = json.loads((out / "prelabels" / "valid.json").read_text())
    assert [c["name"] for c in coco["categories"]] == [
        "player", "goalkeeper", "referee", "ball", "ignore",
    ]  # fmt: skip
    assert len(coco["images"]) == 8 and len(coco["annotations"]) == 8 * 4
    derived = pd.read_parquet(out / "derived.parquet")
    first = coco["annotations"][0]
    row = derived[derived["split"] == "valid"].iloc[0]
    assert first["attributes"] == {
        "side": row["side"], "mot_track": int(row["mot_track"]), "gsr_track": int(row["gsr_track"]),
    }  # fmt: skip
    assert set(zip(derived["gsr_track"], derived["role"], derived["side"], strict=True)) == {
        (t, role, side) for t, (role, side) in TRACKS.items()
    }
    prelabels = pd.read_parquet(out / "prelabels.parquet")
    assert len(prelabels) == len(derived) and (prelabels["score"] == 1.0).all()

    assert cli._eval_soccertrack_labels(cfg) == 0
    results = pd.read_parquet(tmp_path / "out" / "eval" / f"st2_labels__{'c' * 12}.parquet")
    value = results.set_index(["variant", "metric"])["value"]
    assert value[("900001", "tied_share")] == 1.0 and value[("valid", "boxes_goalkeeper")] == 8

    # Same settings: the frozen frames are kept; other settings: refused.
    assert cli._run_soccertrack_labels(cfg) == 0
    assert "8 frames kept" in capsys.readouterr().out
    raw["soccertrack_labels"]["every"] = 10
    assert cli._run_soccertrack_labels(SoccerTrackLabelsConfig.from_dict("st2_labels", raw)) == 1
    assert "frozen" in capsys.readouterr().err


def test_nothing_is_written_when_a_match_fails_its_ties(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _synthetic(tmp_path, monkeypatch)
    gsr = tmp_path / "videos" / "soccertrack_v2" / "900002" / "gsr.json"
    labels = json.loads(gsr.read_text())
    for a in labels["annotations"]:
        if a["track_id"] == 2 and int(a["image_id"][2:]) > 20:
            a["attributes"]["team"] = "left"
    gsr.write_text(json.dumps(labels))
    cfg = SoccerTrackLabelsConfig.from_dict("st2_labels", raw)
    assert cli._run_soccertrack_labels(cfg) == 1
    err = capsys.readouterr().err
    assert "900002: GSR tracks with more than one role or side: [2]" in err
    assert "no labels written" in err
    assert not (tmp_path / "out" / "st2_labels").exists()
