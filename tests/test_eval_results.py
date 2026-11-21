"""Results store: long format, one file per run, tagged with config and commit."""

import subprocess
from pathlib import Path

import pandas as pd
import pytest

from bfcv.eval.results import (
    RESULT_COLUMNS,
    Revision,
    RunInfo,
    git_revision,
    machine_id,
    read_run_card,
    results_path,
    results_table,
    write_results,
    write_run_card,
)

SHA = "0123456789abcdef0123456789abcdef01234567"


def test_results_table_tags_every_row() -> None:
    rows = [
        {"check": "spearman", "variant": "pipeline", "metric": "pc_mean", "value": 0.5},
        {"check": "ball_coverage", "variant": "pipeline", "metric": "n_cohort", "value": 33},
    ]
    df = results_table(rows, "baseline", Revision(SHA, dirty=True))
    assert list(df.columns) == RESULT_COLUMNS
    assert set(df["config"]) == {"baseline"}
    assert set(df["commit"]) == {SHA}
    assert df["dirty"].all()
    assert df["value"].dtype == "float64"


@pytest.mark.parametrize(
    ("dirty", "name"),
    [(False, "baseline__0123456789ab.parquet"), (True, "baseline__0123456789ab-dirty.parquet")],
)
def test_results_path(tmp_path: Path, dirty: bool, name: str) -> None:
    assert results_path(tmp_path, "baseline", Revision(SHA, dirty)) == tmp_path / name


def test_write_results_round_trips(tmp_path: Path) -> None:
    rows = [{"check": "clip_mae", "variant": "gt_ball", "metric": "pc_in_box", "value": 0.1}]
    revision = Revision(SHA, dirty=False)
    df = results_table(rows, "baseline", revision)
    path = write_results(df, tmp_path / "eval", "baseline", revision)
    assert path.parent == tmp_path / "eval"
    pd.testing.assert_frame_equal(pd.read_parquet(path), df)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def test_git_revision_reads_head_and_dirty_state(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "f.txt").write_text("a")
    _git(tmp_path, "add", "f.txt")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    head = _git(tmp_path, "rev-parse", "HEAD")

    assert git_revision(tmp_path) == Revision(head, dirty=False)
    (tmp_path / "f.txt").write_text("b")
    assert git_revision(tmp_path) == Revision(head, dirty=True)


def test_results_table_carries_machine_and_threads() -> None:
    rows = [{"check": "spearman", "variant": "pipeline", "metric": "pc_mean", "value": 0.5}]
    df = results_table(rows, "c", Revision(SHA, dirty=False), RunInfo("Apple M5 Pro (arm64)", 8))
    assert list(df.columns) == RESULT_COLUMNS
    assert set(df["machine"]) == {"Apple M5 Pro (arm64)"} and set(df["num_threads"]) == {8}
    bare = results_table(rows, "c", Revision(SHA, dirty=False))
    assert bare["machine"].isna().all() and bare["num_threads"].isna().all()
    assert (
        results_table(rows, "c", Revision(SHA, False), RunInfo("m", None))["num_threads"]
        .isna()
        .all()
    )


def test_run_card_round_trips(tmp_path: Path) -> None:
    assert read_run_card(tmp_path) is None
    path = write_run_card(tmp_path / "out", Revision(SHA, dirty=True), 8)
    assert path == tmp_path / "out" / "run.json"
    assert read_run_card(tmp_path / "out") == RunInfo(machine_id(), 8)
    write_run_card(tmp_path / "out", Revision(SHA, dirty=False), None)
    assert read_run_card(tmp_path / "out") == RunInfo(machine_id(), None)


def test_machine_id_names_the_architecture() -> None:
    import platform

    assert machine_id().endswith(f"({platform.machine()})") and len(machine_id()) > 3
