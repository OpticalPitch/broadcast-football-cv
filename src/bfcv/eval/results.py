"""Results store: one long-format parquet per eval run, tagged with config and commit,
and with the machine and thread count the outputs were made on where that is known."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RESULT_COLUMNS = [
    "config",
    "commit",
    "dirty",
    "machine",
    "num_threads",
    "check",
    "variant",
    "metric",
    "value",
]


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


@dataclass(frozen=True)
class RunInfo:
    """Where the scored outputs were made: floats differ between machines and thread
    counts (owner decision of 2026-11-21, Project 1 plan, Step 0).

    Attributes:
        machine: ``machine_id()`` of the run.
        num_threads: torch threads the detector ran at; None for the library default.
    """

    machine: str
    num_threads: int | None


def machine_id() -> str:
    """CPU model and architecture, e.g. ``Apple M5 Pro (arm64)``."""
    brand = ""
    if sys.platform == "darwin":
        try:
            brand = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            brand = ""
    brand = brand or platform.processor() or "unknown"
    return f"{brand} ({platform.machine()})"


RUN_CARD = "run.json"


def write_run_card(directory: Path, revision: Revision, num_threads: int | None) -> Path:
    """Write ``run.json`` (commit, dirty, machine, thread count) into ``directory``."""
    path = directory / RUN_CARD
    path.parent.mkdir(parents=True, exist_ok=True)
    card = {
        "commit": revision.commit,
        "dirty": revision.dirty,
        "machine": machine_id(),
        "num_threads": num_threads,
    }
    path.write_text(json.dumps(card, indent=2))
    return path


def read_run_card(directory: Path) -> RunInfo | None:
    """The machine and thread count of ``directory/run.json``; None without a card."""
    path = directory / RUN_CARD
    if not path.is_file():
        return None
    card = json.loads(path.read_text())
    threads = card.get("num_threads")
    return RunInfo(
        machine=str(card["machine"]), num_threads=None if threads is None else int(threads)
    )


def results_table(
    rows: Iterable[Mapping[str, object]],
    config: str,
    revision: Revision,
    run: RunInfo | None = None,
) -> pd.DataFrame:
    """Long-format results, one row per ``(check, variant, metric)``, float values.

    Args:
        rows: dicts with ``check``, ``variant``, ``metric`` and ``value``.
        config: config name.
        revision: code state of the eval.
        run: machine and thread count of the scored outputs; None leaves both null.
    """
    df = pd.DataFrame(list(rows), columns=["check", "variant", "metric", "value"])
    df.insert(0, "config", config)
    df.insert(1, "commit", revision.commit)
    df.insert(2, "dirty", revision.dirty)
    df.insert(3, "machine", None if run is None else run.machine)
    df.insert(4, "num_threads", None if run is None else run.num_threads)
    return df.astype(
        {"dirty": bool, "machine": "string", "num_threads": "Int64", "value": "float64"}
    )[RESULT_COLUMNS]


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
