"""Results store: one long-format parquet per eval run, tagged with config and commit."""

from __future__ import annotations

import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RESULT_COLUMNS = ["config", "commit", "dirty", "check", "variant", "metric", "value"]


@dataclass(frozen=True)
class Revision:
    """Code state an eval ran on.

    Attributes:
        commit: full hash of ``HEAD``.
        dirty: True if the working tree had uncommitted changes.
    """

    commit: str
    dirty: bool


def git_revision(repo_root: Path) -> Revision:
    """``HEAD`` commit and dirty state of the repository at ``repo_root``."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo_root), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    return Revision(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")))


def results_table(
    rows: Iterable[Mapping[str, object]], config: str, revision: Revision
) -> pd.DataFrame:
    """Long-format results, one row per ``(check, variant, metric)``, float values.

    Args:
        rows: dicts with ``check``, ``variant``, ``metric`` and ``value``.
        config: config name.
        revision: code state of the run.
    """
    df = pd.DataFrame(list(rows), columns=["check", "variant", "metric", "value"])
    df.insert(0, "config", config)
    df.insert(1, "commit", revision.commit)
    df.insert(2, "dirty", revision.dirty)
    return df.astype({"dirty": bool, "value": "float64"})[RESULT_COLUMNS]


def results_path(results_dir: Path, config: str, revision: Revision) -> Path:
    """``<results_dir>/<config>__<commit[:12]>[-dirty].parquet``."""
    suffix = "-dirty" if revision.dirty else ""
    return results_dir / f"{config}__{revision.commit[:12]}{suffix}.parquet"


def write_results(df: pd.DataFrame, results_dir: Path, config: str, revision: Revision) -> Path:
    """Write the results table of one run and return its path. Overwrites a rerun."""
    path = results_path(results_dir, config, revision)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path
