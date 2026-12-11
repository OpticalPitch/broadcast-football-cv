"""``python -m bfcv.engine run <config>``: run an ``engine_run`` config.

The config is ``<config dir>/<name>.yaml`` or a path to a YAML file, with exactly one
top-level key, ``engine_run`` (``bfcv.engine.run.EngineConfig``). The video is resolved
under ``VIDEO_LOCAL_DIR`` (``.env`` in the workspace) and must have a footage registry row.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml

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
    return parser


def load_engine_config(config: str, workspace: Path) -> EngineConfig:
    """The ``engine_run`` config named by ``config``.

    Raises:
        EngineError: if the file is missing or not an ``engine_run`` config.
    """
    path = config_path(config, workspace)
    if not path.is_file():
        raise EngineError(f"config not found: {path}")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, Mapping) or set(raw) != {KIND}:
        keys = sorted(raw) if isinstance(raw, Mapping) else type(raw).__name__
        raise EngineError(f"{path.stem}: expected exactly one top-level key {KIND!r}, got {keys}")
    return EngineConfig.from_dict(path.stem, raw[KIND])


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
