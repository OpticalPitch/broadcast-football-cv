"""Ids for the tile boxes from the tracker's tracks (NB step D3)."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.touch.config import TileRelinkRunConfig
from bfcv.touch.player_boxes import PLAYER_BOX_COLUMNS
from bfcv.touch.tile_boxes import TileRelinkConfig, relink_ids

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG = TileRelinkConfig(first_id=100000, track_frames=3, track_min_iou=0.3, link_min_iou=0.3)
BOX = ["x1_px", "y1_px", "x2_px", "y2_px"]
ADDED = 100000


def _rows(rows: list[tuple[int, int, float]], clip_id: str = "SNGS-001") -> pd.DataFrame:
    """Rows ``(frame, track id, x1)`` of 40 by 100 px boxes at y 0; an id from ``ADDED``
    on is an added box, each with an id of its own as the test needs it."""
    table = pd.DataFrame(rows, columns=["frame_idx", "track_id", "x1_px"]).astype(
        {"frame_idx": "int64", "track_id": "int64", "x1_px": "float64"}
    )
    table = table.assign(
        split="valid",
        clip_id=clip_id,
        action_class="Corner",
        y1_px=0.0,
        x2_px=table["x1_px"] + 40.0,
        y2_px=100.0,
        conf=0.9,
    )
    return table[PLAYER_BOX_COLUMNS]


def _ids(table: pd.DataFrame) -> list[list[int]]:
    return table[["frame_idx", "track_id"]].values.tolist()


def test_an_added_box_takes_the_track_that_is_missing_on_its_frame() -> None:
    # Track 7 has no box on frame 2; the added box there lies where it was and will be.
    rows = _rows([(1, 7, 0.0), (1, 8, 500.0), (2, ADDED, 4.0), (2, 8, 500.0), (3, 7, 8.0)])
    out = relink_ids(rows, CFG)
    assert _ids(out) == [[1, 7], [1, 8], [2, 7], [2, 8], [3, 7]]
    pd.testing.assert_frame_equal(out.drop(columns="track_id"), rows.drop(columns="track_id"))
    assert out["track_id"].dtype == rows["track_id"].dtype


def test_a_track_that_has_a_box_on_the_frame_is_not_taken() -> None:
    # Track 7 is on frame 2 itself, loosely; the added box stays a second box.
    rows = _rows([(1, 7, 0.0), (2, 7, 30.0), (2, ADDED, 0.0)])
    assert _ids(relink_ids(rows, CFG)) == [[1, 7], [2, 7], [2, ADDED]]


def test_the_track_is_looked_for_three_frames_around_and_no_further() -> None:
    near = _rows([(1, 7, 0.0), (4, ADDED, 0.0)])
    assert _ids(relink_ids(near, CFG)) == [[1, 7], [4, 7]]
    far = _rows([(1, 7, 0.0), (5, ADDED, 0.0)])
    assert _ids(relink_ids(far, CFG)) == [[1, 7], [5, ADDED]]
    after = _rows([(4, ADDED, 0.0), (7, 7, 0.0)])
    assert _ids(relink_ids(after, CFG)) == [[4, 7], [7, 7]]
    loose = _rows([(1, 7, 0.0), (2, ADDED, 25.0)])  # IoU 15 / 65
    assert _ids(relink_ids(loose, CFG)) == [[1, 7], [2, ADDED]]


def test_the_nearest_frame_decides_and_a_track_is_on_a_frame_once() -> None:
    # Track 7 overlaps the first added box more, but two frames away; track 9 is one
    # frame away and is taken. The second added box overlaps track 9 too, less, and track 7
    # too little: a new id.
    rows = _rows([(1, 7, 0.0), (2, 9, 10.0), (3, ADDED, 0.0), (3, ADDED + 1, 22.0), (3, 8, 500.0)])
    assert _ids(relink_ids(rows, CFG)) == [[1, 7], [2, 9], [3, 9], [3, ADDED], [3, 8]]
    two = _rows([(2, 9, 10.0), (3, ADDED, 0.0), (3, ADDED + 1, 12.0)])
    assert _ids(relink_ids(two, CFG)) == [[2, 9], [3, ADDED], [3, 9]]


def test_without_a_track_the_id_of_the_previous_added_box_is_carried() -> None:
    # Track 7 ends on frame 1. Frames 2 to 4 take it from the track, 5 and 6 from the
    # added box of the frame before. The box at x 300 never has a track.
    rows = _rows(
        [(1, 7, 0.0)]
        + [(f, ADDED + f, 0.0) for f in range(2, 7)]
        + [(5, ADDED + 50, 300.0), (6, ADDED + 60, 302.0), (8, ADDED + 80, 302.0)]
    )
    out = relink_ids(rows, CFG).sort_values(["frame_idx", "x1_px"])
    assert _ids(out) == [
        [1, 7],
        [2, 7],
        [3, 7],
        [4, 7],
        [5, 7],
        [5, ADDED],
        [6, 7],
        [6, ADDED],
        [8, ADDED + 1],  # frame 7 has no added box, so nothing is carried
    ]


def test_a_carried_id_that_is_already_on_the_frame_is_not_carried() -> None:
    # The added box of frame 2 takes track 7. On frame 3 the tracker has 7 again,
    # elsewhere, so the added box of frame 3 cannot carry it.
    rows = _rows([(1, 7, 0.0), (2, ADDED, 0.0), (3, 7, 300.0), (3, ADDED + 1, 0.0)])
    assert _ids(relink_ids(rows, CFG)) == [[1, 7], [2, 7], [3, 7], [3, ADDED]]


@pytest.mark.parametrize("ball", ["gtball", "trackball"])
def test_the_config_reads_the_table_of_d2(ball: str) -> None:
    raw = yaml.safe_load(
        (REPO_ROOT / "configs" / f"touch_soccana_tilelink_boxes_{ball}.yaml").read_text()
    )
    base = yaml.safe_load(
        (REPO_ROOT / "configs" / f"touch_soccana_tile_boxes_{ball}.yaml").read_text()
    )
    for key in ("cohort", "touch_labels", "score"):
        assert raw[key] == base[key], key
    cfg = TileRelinkRunConfig.from_dict(f"touch_soccana_tilelink_boxes_{ball}", raw)
    assert cfg.source == Path(base["outputs"]["player_boxes"])
    assert cfg.relink == CFG and cfg.relink.first_id == base["tile_boxes"]["first_id"]
    for path in (cfg.output, cfg.pairs):
        assert path.parts[:2] == ("outputs", f"touch_soccana_tilelink_boxes_{ball}")


def test_run_writes_the_table_with_the_new_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = yaml.safe_load(
        (REPO_ROOT / "configs" / "touch_soccana_tilelink_boxes_gtball.yaml").read_text()
    )
    raw["paths"]["tile_boxes"] = "outputs/tile.parquet"
    cfg = TileRelinkRunConfig.from_dict("link", raw)
    a = _rows([(1, 7, 0.0), (2, ADDED, 4.0)], "SNGS-001")
    b = _rows([(1, ADDED, 0.0), (2, ADDED + 1, 2.0)], "SNGS-002")
    (tmp_path / "outputs").mkdir()
    pd.concat([a, b]).to_parquet(tmp_path / "outputs" / "tile.parquet", index=False)
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)

    assert cli._run_tile_relink(cfg) == 0
    table = pd.read_parquet(tmp_path / cfg.output)
    assert list(table.columns) == PLAYER_BOX_COLUMNS
    assert table[["clip_id", "frame_idx", "track_id"]].values.tolist() == [
        ["SNGS-001", 1, 7],
        ["SNGS-001", 2, 7],
        ["SNGS-002", 1, ADDED],
        ["SNGS-002", 2, ADDED],
    ]
    out = capsys.readouterr().out
    assert "3 added boxes, 1 with a tracker's id" in out

    raw["outputs"]["player_boxes"] = "data/player_boxes.parquet"
    assert cli._run_tile_relink(TileRelinkRunConfig.from_dict("link", raw)) == 1
    assert "nothing under data/" in capsys.readouterr().err
    raw["outputs"]["player_boxes"] = "outputs/link/player_boxes.parquet"
    raw["paths"]["tile_boxes"] = "outputs/none.parquet"
    assert cli._run_tile_relink(TileRelinkRunConfig.from_dict("link", raw)) == 1
    assert "no tile box table" in capsys.readouterr().err
