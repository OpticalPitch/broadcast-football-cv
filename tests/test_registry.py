"""The footage and weights registry: parsing, lookup and the permission gates."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from bfcv.registry import (
    RESEARCH_ONLY,
    UNVERIFIED,
    FootageSource,
    RegistryError,
    WeightsEntry,
    commercial_status,
    footage_columns,
    footage_for,
    load_registry,
    provenance,
    require_analysis,
    require_training,
    weights_columns,
    weights_for,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def footage_row(**over: str) -> dict[str, str]:
    row = dict.fromkeys(footage_columns(), "")
    row.update(
        source_id="streams_all",
        root="VIDEO_LOCAL_DIR",
        local_path="streams",
        camera_type="broadcast",
        analysis="owner-research-decision",
        training="owner-research-decision",
        redistribution="no",
        permission_evidence="docs/archive/plans/project1-pitch-control-plan.md",
    )
    row.update(over)
    return row


def weights_row(**over: str) -> dict[str, str]:
    row = dict.fromkeys(weights_columns(), "")
    row.update(
        weights_id="rfdetr_m_coco",
        sha256=SHA_A,
        status="unverified",
        permission_evidence="docs/licensing-register.md",
    )
    row.update(over)
    return row


def write(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def reg_dir(tmp_path: Path) -> Path:
    write(
        tmp_path / "footage.csv",
        [
            footage_row(),
            footage_row(source_id="npl_vic", local_path="streams/npl_vic__HbeU2pQQuas"),
            footage_row(
                source_id="st2",
                local_path="soccertrack_v2",
                camera_type="panoramic",
                analysis="yes-written",
                training="yes-written",
                redistribution="yes-written",
                permission_evidence="CC BY 4.0",
            ),
            footage_row(source_id="banned", local_path="banned", analysis="no", training="no"),
        ],
        footage_columns(),
    )
    write(
        tmp_path / "weights.csv",
        [weights_row(), weights_row(weights_id="s2", sha256=SHA_B, status="research-only")],
        weights_columns(),
    )
    return tmp_path


def test_load_and_lookup_by_longest_prefix(reg_dir: Path, tmp_path: Path) -> None:
    reg = load_registry(reg_dir)
    root = tmp_path / "videos"
    video = root / "streams" / "npl_vic__HbeU2pQQuas" / "w.mp4"
    assert footage_for(video, root, reg).source_id == "npl_vic"
    other = root / "streams" / "lithuania" / "w.mp4"
    assert footage_for(other, root, reg).source_id == "streams_all"


def test_an_unregistered_video_is_refused(reg_dir: Path, tmp_path: Path) -> None:
    reg = load_registry(reg_dir)
    root = tmp_path / "videos"
    with pytest.raises(RegistryError, match="no row"):
        footage_for(root / "wyscout" / "a.mp4", root, reg)
    with pytest.raises(RegistryError, match="not under"):
        footage_for(tmp_path / "elsewhere.mp4", root, reg)


def test_a_prefix_must_match_whole_path_parts(reg_dir: Path, tmp_path: Path) -> None:
    reg = load_registry(reg_dir)
    root = tmp_path / "videos"
    with pytest.raises(RegistryError, match="no row"):
        footage_for(root / "streamsX" / "a.mp4", root, reg)


def test_analysis_and_training_gates(reg_dir: Path) -> None:
    reg = load_registry(reg_dir)
    by_id = {s.source_id: s for s in reg.footage}
    require_analysis(by_id["streams_all"])
    require_training(by_id["streams_all"])
    with pytest.raises(RegistryError, match="analysis is not permitted"):
        require_analysis(by_id["banned"])
    with pytest.raises(RegistryError, match="training permission"):
        require_training(by_id["banned"])
    unknown = FootageSource(**{**footage_row(), "training": "unknown"})
    with pytest.raises(RegistryError, match="training permission is 'unknown'"):
        require_training(unknown)


def test_commercial_status_is_never_a_clearance(reg_dir: Path) -> None:
    reg = load_registry(reg_dir)
    by_id = {s.source_id: s for s in reg.footage}
    coco = weights_for(SHA_A, reg)
    s2 = weights_for(SHA_B.upper(), reg)
    assert commercial_status([by_id["st2"]], [coco]) == UNVERIFIED
    assert commercial_status([by_id["st2"]], [s2]) == RESEARCH_ONLY
    assert commercial_status([by_id["npl_vic"]], [coco]) == RESEARCH_ONLY
    record = provenance([by_id["st2"]], [coco])
    assert record["commercial_status"] == UNVERIFIED
    assert record["footage"][0]["source_id"] == "st2"


def test_unknown_weights_are_refused(reg_dir: Path) -> None:
    with pytest.raises(RegistryError, match="no row"):
        weights_for("c" * 64, load_registry(reg_dir))


@pytest.mark.parametrize(
    ("over", "message"),
    [
        ({"analysis": "maybe"}, "analysis 'maybe'"),
        ({"camera_type": "drone"}, "camera_type"),
        ({"permission_evidence": ""}, "permission_evidence is empty"),
        ({"local_path": "/abs/path"}, "relative"),
        ({"local_path": "../up"}, "relative"),
    ],
)
def test_bad_footage_rows_fail(tmp_path: Path, over: dict[str, str], message: str) -> None:
    write(tmp_path / "footage.csv", [footage_row(**over)], footage_columns())
    write(tmp_path / "weights.csv", [weights_row()], weights_columns())
    with pytest.raises(RegistryError, match=message):
        load_registry(tmp_path)


def test_duplicate_ids_fail(tmp_path: Path) -> None:
    write(tmp_path / "footage.csv", [footage_row(), footage_row()], footage_columns())
    write(tmp_path / "weights.csv", [weights_row()], weights_columns())
    with pytest.raises(RegistryError, match="duplicate source_id"):
        load_registry(tmp_path)


@pytest.mark.parametrize(
    ("over", "message"),
    [
        ({"sha256": "abc"}, "64 lower-case hex"),
        ({"sha256": "A" * 64}, "64 lower-case hex"),
        ({"status": "cleared"}, "status 'cleared'"),
    ],
)
def test_bad_weights_rows_fail(tmp_path: Path, over: dict[str, str], message: str) -> None:
    write(tmp_path / "footage.csv", [footage_row()], footage_columns())
    write(tmp_path / "weights.csv", [weights_row(**over)], weights_columns())
    with pytest.raises(RegistryError, match=message):
        load_registry(tmp_path)


def test_an_unknown_or_missing_column_fails(tmp_path: Path) -> None:
    columns = [*footage_columns(), "comercial"]
    write(tmp_path / "footage.csv", [{**footage_row(), "comercial": "yes"}], columns)
    write(tmp_path / "weights.csv", [weights_row()], weights_columns())
    with pytest.raises(RegistryError, match="unknown \\['comercial'\\]"):
        load_registry(tmp_path)
    write(tmp_path / "footage.csv", [footage_row()], footage_columns()[:-1])
    with pytest.raises(RegistryError, match="missing \\['notes'\\]"):
        load_registry(tmp_path)


def test_a_missing_file_fails(tmp_path: Path) -> None:
    with pytest.raises(RegistryError, match="not found"):
        load_registry(tmp_path)


def test_dataclass_columns_match_the_documented_order() -> None:
    assert footage_columns()[:4] == ["source_id", "root", "local_path", "source_url"]
    assert weights_columns()[:2] == ["weights_id", "sha256"]
    assert WeightsEntry.__dataclass_fields__.keys() == set(weights_columns())


def test_a_row_under_another_root_never_covers_a_video(tmp_path: Path) -> None:
    rows = [
        footage_row(),
        footage_row(source_id="gsr_valid", root="SOCCERNET_LOCAL_DIR", local_path="streams/x"),
    ]
    write(tmp_path / "footage.csv", rows, footage_columns())
    write(tmp_path / "weights.csv", [weights_row()], weights_columns())
    reg = load_registry(tmp_path)
    root = tmp_path / "videos"
    assert footage_for(root / "streams" / "x" / "w.mp4", root, reg).source_id == "streams_all"


def test_an_unknown_root_is_refused(tmp_path: Path) -> None:
    write(tmp_path / "footage.csv", [footage_row(root="DATA_DIR")], footage_columns())
    write(tmp_path / "weights.csv", [weights_row()], weights_columns())
    with pytest.raises(RegistryError, match="root 'DATA_DIR'"):
        load_registry(tmp_path)
