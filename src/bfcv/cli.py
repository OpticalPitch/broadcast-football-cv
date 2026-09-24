"""Command line entry point: ``bfcv run | eval | render <config>``."""

from __future__ import annotations

import argparse
import sys

COMMANDS = {
    "run": "Run the pipeline for an experiment config.",
    "eval": "Evaluate a run against ground truth and write a results table.",
    "render": "Render pitch-view visuals for a run.",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bfcv", description="Broadcast pitch control pipeline.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in COMMANDS.items():
        sub = subparsers.add_parser(name, help=help_text, description=help_text)
        sub.add_argument("config", help="Config name, resolved to configs/<config>.yaml.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(f"bfcv {args.command}: not implemented yet (config={args.config})", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
