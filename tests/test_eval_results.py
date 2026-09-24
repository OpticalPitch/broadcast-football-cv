"""Results store: long format, one file per run, tagged with config and commit."""

import subprocess
from pathlib import Path

import pandas as pd
import pytest

from bfcv.eval.results import (
    RESULT_COLUMNS,
    Revision,
    git_revision,
    results_path,
    results_table,
    write_results,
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
