"""``python -m bfcv.engine run <config>``: run an ``engine_run`` config.
``python -m bfcv.engine bench <config> [--arm NAME ...]``: run a benchmark config.

A config is ``<config dir>/<name>.yaml`` or a path to a YAML file, with exactly one
top-level key: ``engine_run`` (``bfcv.engine.run.EngineConfig``) or
``engine_bench_detection`` (``bfcv.engine.bench_detection.BenchConfig``). A video is
resolved under ``VIDEO_LOCAL_DIR``, a GSR split under ``SOCCERNET_LOCAL_DIR`` (``.env`` in
the workspace); each must have a footage registry row.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from dotenv import load_dotenv

from bfcv.engine import bench_detection
from bfcv.engine.run import (
    EngineConfig,
    EngineError,
    RunResult,
    available_stages,
    run_engine,
)
from bfcv.engine.schema import SchemaError
from bfcv.registry import RegistryError
from bfcv.video import video_root
from bfcv.workspace import code_revision, config_path, workspace_root

PROG = "python -m bfcv.engine"
KIND = "engine_run"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG, description="Research engine: one video in, football data out."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run the stages of an engine_run config.")
    run.add_argument("config", help="Config name (<config dir>/<name>.yaml) or a .yaml path.")
    bench = sub.add_parser(
        "bench", help="Run a benchmark: predict the arms not cached, then score all of them."
    )
    bench.add_argument("config", help="Config name (<config dir>/<name>.yaml) or a .yaml path.")
    bench.add_argument(
        "--arm",
        action="append",
        help="Predict only this arm (repeatable); one arm per process gives its own peak memory.",
    )
    return parser


def _load(config: str, workspace: Path, kind: str) -> tuple[str, Any]:
    path = config_path(config, workspace)
    if not path.is_file():
        raise EngineError(f"config not found: {path}")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, Mapping) or set(raw) != {kind}:
        keys = sorted(raw) if isinstance(raw, Mapping) else type(raw).__name__
        raise EngineError(f"{path.stem}: expected exactly one top-level key {kind!r}, got {keys}")
    return path.stem, raw[kind]


def load_engine_config(config: str, workspace: Path) -> EngineConfig:
    """The ``engine_run`` config named by ``config``.

    Raises:
        EngineError: if the file is missing or not an ``engine_run`` config.
    """
    return EngineConfig.from_dict(*_load(config, workspace, KIND))


def load_bench_config(config: str, workspace: Path) -> bench_detection.BenchConfig:
    """The ``engine_bench_detection`` config named by ``config``.

    Raises:
        EngineError: if the file is missing or not such a config.
    """
    return bench_detection.BenchConfig.from_dict(*_load(config, workspace, bench_detection.KIND))


def gsr_dir(env_file: Path) -> Path:
    """The directory ``SOCCERNET_LOCAL_DIR`` names (``.env`` loaded first).

    Raises:
        EngineError: if it is unset or missing.
    """
    load_dotenv(env_file)
    base = os.environ.get(bench_detection.GSR_ROOT)
    if not base or not Path(base).is_dir():
        raise EngineError(f"{bench_detection.GSR_ROOT} is unset or not a directory")
    return Path(base)


def _bench(args: argparse.Namespace, workspace: Path) -> int:
    cfg = load_bench_config(args.config, workspace)
    result = bench_detection.run_bench(
        cfg, workspace, gsr_dir(workspace / ".env"), code_revision(), args.arm
    )
    if result.missing:
        print(f"predicted: {list(result.ran)}; still missing: {list(result.missing)}")
        return 0
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(bench_detection.summary_table(result.rows).round(3))
    print(f"results: {result.results}")
    return 0


def summary(result: RunResult) -> str:
    lines = [f"run: {result.run_dir}", f"source: {result.source.source_id}"]
    for rec in result.stages:
        state = "cached" if rec.cache_hit else f"ran in {rec.seconds:.1f} s"
        lines.append(f"  {rec.name}: {state}")
    lines.append(f"commercial_status: {result.commercial_status}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workspace = workspace_root()
    try:
        if args.command == "bench":
            return _bench(args, workspace)
        cfg = load_engine_config(args.config, workspace)
        try:
            root = video_root(workspace / ".env")
        except RuntimeError as err:
            raise EngineError(str(err)) from err
        result = run_engine(cfg, workspace, root, available_stages(), code_revision())
    except (EngineError, RegistryError, SchemaError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    print(summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
