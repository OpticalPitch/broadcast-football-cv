"""Command line entry point: ``bfcv run | eval | render <config>``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bfcv.eval import run_eval
from bfcv.eval.config import load_eval_config
from bfcv.eval.results import git_revision, results_table, write_results

REPO_ROOT = Path(__file__).resolve().parents[2]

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


def _eval(config: str) -> int:
    path = REPO_ROOT / "configs" / f"{config}.yaml"
    if not path.is_file():
        print(f"bfcv eval: config not found: {path}", file=sys.stderr)
        return 1
    cfg = load_eval_config(path)
    try:
        rows = run_eval(cfg, REPO_ROOT)
    except FileNotFoundError as e:
        print(f"bfcv eval: missing input: {e.filename or e}", file=sys.stderr)
        return 1
    revision = git_revision(REPO_ROOT)
    df = results_table(rows, cfg.name, revision)
    out = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}")
    print(df[["check", "variant", "metric", "value"]].to_string(index=False))
    print(f"results: {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "eval":
        return _eval(args.config)
    print(f"bfcv {args.command}: not implemented yet (config={args.config})", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
