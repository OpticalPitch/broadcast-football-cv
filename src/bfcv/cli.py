"""``bfcv``: the product commands, and nothing else.

    bfcv run <config>      a team_review config (pre-labels), a pilot_report config (report)
                           or a corner_briefing config (an opponent's corners over matches)
    bfcv teams <config>    a team_review config: lock its kick frames (before run), then
                           the analyst's check of its pre-labels; --recheck KIND reopens
                           the confirmed frames of a set-piece kind (or all)
    bfcv eval <config>     a team_review config against SoccerTrack v2 GSR
    bfcv render <config>   a pilot_report or panorama_demo document redrawn

A config is ``<config_dir>/<name>.yaml`` or a path to a ``.yaml`` file; relative paths in
it resolve against the workspace (``bfcv.workspace``). A config of any other kind is an
error: research configs (SoccerNet, detector rounds, touch, lines, SoccerTrack development)
run with ``python -m bfcv.research_cli`` from the source tree.

This module stays thin: it parses the arguments and the config and hands them to the
commands in ``bfcv.pilot_runs``, which print and set the exit code; the work itself is
done by the library functions of ``bfcv.pilot``. It imports no research module and never
loads Ultralytics (``tests/test_import_firewall.py``).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from bfcv import pilot_runs
from bfcv.pilot.briefing import CornerBriefingConfig
from bfcv.pilot_report import PilotReportConfig
from bfcv.soccertrack_demo import PanoramaDemoConfig
from bfcv.team_review import TeamReviewConfig
from bfcv.workspace import config_path, workspace_root

PROG = "bfcv"
COMMANDS = {
    "run": "Run a team_review (pre-labels), pilot_report (report) or corner_briefing config.",
    "teams": "Lock a team_review config's kick frames (before run), then check the teams "
    "at every set piece (window, timed).",
    "eval": "Score a team_review config against SoccerTrack v2 GSR.",
    "lines": "Check a team_review's calibration against the painted lines of its saved kick "
    "frames (after run).",
    "render": "Redraw a pilot_report's report or a panorama_demo's page from its document.",
}
# The config kinds (top-level keys) each command takes.
KINDS: Mapping[str, tuple[str, ...]] = {
    "run": ("team_review", "pilot_report", "corner_briefing"),
    "teams": ("team_review",),
    "eval": ("team_review",),
    "lines": ("team_review",),
    "render": ("pilot_report", "panorama_demo"),
}


class ConfigError(ValueError):
    """A config that is missing, unreadable or of a kind the command does not take."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Set-piece analysis: pre-labels, the analyst's check, reports.",
        epilog="Research configs run with `python -m bfcv.research_cli`.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in COMMANDS.items():
        sub = subparsers.add_parser(name, help=help_text, description=help_text)
        sub.add_argument(
            "config", help="Config name (<config dir>/<name>.yaml) or a path to a .yaml file."
        )
        if name == "teams":
            sub.add_argument(
                "--recheck",
                metavar="KIND",
                help="Reopen the confirmed frames of this set-piece kind (corner, free_kick, "
                "...) or all, to add missed players; timed apart from the first check.",
            )
    return parser


def config_kind(command: str, name: str, raw: Any) -> str:
    """The one kind of ``KINDS[command]`` that ``raw`` is.

    Raises:
        ConfigError: if ``raw`` is not a mapping, or has none or more than one such kind.
    """
    allowed = KINDS[command]
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{name} is not a YAML mapping")
    found = [k for k in allowed if k in raw]
    if len(found) == 1:
        return found[0]
    if found:
        raise ConfigError(f"{name} has more than one kind: {found}")
    raise ConfigError(
        f"{name} is not a config `bfcv {command}` takes (top-level keys {sorted(raw)}; "
        f"expected one of {list(allowed)}). Research configs run with "
        "`python -m bfcv.research_cli`."
    )


def load_config(command: str, config: str, workspace: Path) -> tuple[Path, str, Mapping]:
    """The path, kind and contents of ``config`` for ``command``.

    Raises:
        ConfigError: if the file is missing or not a config ``command`` takes.
    """
    path = config_path(config, workspace)
    if not path.is_file():
        raise ConfigError(f"config not found: {path}")
    raw = yaml.safe_load(path.read_text())
    return path, config_kind(command, path.stem, raw), raw


def parse_config(kind: str, name: str, raw: Mapping) -> Any:
    """The config object of ``kind``.

    Raises:
        ValueError: if a section is missing, malformed or has an unknown key.
    """
    if kind == "team_review":
        return TeamReviewConfig.from_dict(name, raw)
    if kind == "pilot_report":
        return PilotReportConfig.from_dict(name, raw)
    if kind == "panorama_demo":
        return PanoramaDemoConfig.from_dict(name, raw)
    if kind == "corner_briefing":
        return CornerBriefingConfig.from_dict(name, raw)
    raise ValueError(f"unknown config kind {kind!r}")


def dispatch(command: str, cfg: Any, workspace: Path, recheck: str | None = None) -> int:
    """Run ``command`` on a parsed config (``recheck``: ``bfcv teams --recheck``)."""
    if isinstance(cfg, TeamReviewConfig):
        if command == "run":
            return pilot_runs.run_team_review(cfg, workspace)
        if command == "teams":
            return pilot_runs.check_teams(cfg, workspace, recheck)
        if command == "lines":
            return pilot_runs.check_lines(cfg, workspace)
        return pilot_runs.eval_team_review(cfg, workspace)
    if isinstance(cfg, CornerBriefingConfig):
        return pilot_runs.run_corner_briefing(cfg, workspace)
    if isinstance(cfg, PilotReportConfig):
        if command == "run":
            return pilot_runs.run_pilot_report(cfg, workspace)
        from bfcv.render.pdf import chrome_binary

        return pilot_runs.render_report_files(workspace / cfg.out_dir, chrome_binary())
    return pilot_runs.render_demo_files(workspace / cfg.out_dir)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        workspace = workspace_root()
        path, kind, raw = load_config(args.command, args.config, workspace)
        cfg = parse_config(kind, path.stem, raw)
    except (ConfigError, RuntimeError, ValueError, KeyError) as e:
        what = f"missing key {e}" if isinstance(e, KeyError) else str(e)
        print(f"{PROG} {args.command}: {args.config}: {what}", file=sys.stderr)
        return 1
    return dispatch(args.command, cfg, workspace, getattr(args, "recheck", None))


if __name__ == "__main__":
    sys.exit(main())
