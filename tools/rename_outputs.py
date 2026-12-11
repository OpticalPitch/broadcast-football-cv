"""Rename a workspace's output folders after the config rename of 2026-12-11.

The configs were renamed (``docs/config-names.csv``); their output folders sit in the
gitignored ``outputs/`` of each workspace and keep the old names until this tool moves
them. It moves ``outputs/<old_name>`` to ``outputs/<new_name>`` only. Results tables in
``outputs/eval/`` keep their names: they are a record of past runs, and configs cite some
of them by name. Weights and data files keep theirs too.

Dry run by default; ``--apply`` moves the folders.

    uv run python tools/rename_outputs.py --workspace ~/path/to/workspace
    uv run python tools/rename_outputs.py --workspace ~/path/to/workspace --apply
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

MAP = Path(__file__).resolve().parents[1] / "docs" / "config-names.csv"


def load_map(path: Path = MAP) -> dict[str, str]:
    """Old config name to new, for the configs whose name changed."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {r["old_name"]: r["new_name"] for r in rows if r["old_name"] != r["new_name"]}


def plan(outputs: Path, names: dict[str, str]) -> tuple[list[tuple[Path, Path]], list[str]]:
    """The folder moves to make, and the ones refused because both names exist."""
    moves, clashes = [], []
    for old, new in sorted(names.items()):
        src, dst = outputs / old, outputs / new
        if not src.is_dir():
            continue
        if dst.exists():
            clashes.append(f"{old} -> {new}: both exist, left as they are")
        else:
            moves.append((src, dst))
    return moves, clashes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--workspace",
        type=Path,
        default=os.environ.get("BFCV_WORKSPACE"),
        help="workspace holding outputs/ (default: $BFCV_WORKSPACE)",
    )
    parser.add_argument("--apply", action="store_true", help="move the folders")
    args = parser.parse_args(argv)
    if args.workspace is None:
        print("rename_outputs: give --workspace or set BFCV_WORKSPACE", file=sys.stderr)
        return 2
    outputs = Path(args.workspace).expanduser() / "outputs"
    if not outputs.is_dir():
        print(f"rename_outputs: {outputs} is not a folder", file=sys.stderr)
        return 2
    moves, clashes = plan(outputs, load_map())
    for src, dst in moves:
        print(f"{'moved' if args.apply else 'would move'} {src.name} -> {dst.name}")
        if args.apply:
            src.rename(dst)
    for line in clashes:
        print(line, file=sys.stderr)
    print(f"{len(moves)} folders {'moved' if args.apply else 'to move'}, {len(clashes)} clashes")
    return 1 if clashes else 0


if __name__ == "__main__":
    raise SystemExit(main())
