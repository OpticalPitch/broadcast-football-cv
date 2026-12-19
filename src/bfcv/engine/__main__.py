"""``python -m bfcv.engine run <config>``: run an ``engine_run`` config.
``python -m bfcv.engine bench <config> [--arm NAME ...] [--step NAME]``: run a benchmark config.
``python -m bfcv.engine view <run folder> [--from S] [--to S] [--width PX]``: render a run
(``bfcv.render.clip_view``): annotated MP4, HTML page and ``view.json`` in ``<run>/view/``.
``python -m bfcv.engine annotations [FOLDER] [--final] [--no-video] [--init]``: check the
owner's possession labels (``bfcv.engine.annotations``); exit status 1 on any error.

A config is ``<config dir>/<name>.yaml`` or a path to a YAML file, with exactly one
top-level key: ``engine_run`` (``bfcv.engine.run.EngineConfig``),
``engine_bench_detection`` (``bfcv.engine.bench_detection.BenchConfig``) or
``engine_bench_tracking`` (``bfcv.engine.bench_tracking.BenchConfig``; ``--arm`` names
the detectors whose boxes to predict, the expensive part), ``engine_bench_ball``
(``bfcv.engine.bench_ball.BenchConfig``; reads the tracking benchmark's cached boxes) or
``engine_bench_ball_gaps`` (``bfcv.engine.bench_ball_gaps.BenchConfig``; the same boxes) or
``engine_bench_teams`` (``bfcv.engine.bench_teams.BenchConfig``; the same boxes) or
``engine_bench_calibration`` (``bfcv.engine.bench_calibration.BenchConfig``; ``--arm
tvcalib`` runs only the TVCalib fits) or ``engine_bench_assembly``
(``bfcv.engine.bench_assembly.BenchConfig``; reads the earlier benchmarks' caches) or
``engine_bench_pipeline`` (``bfcv.engine.bench_pipeline.BenchConfig``; the same caches,
every stage end to end) or ``engine_bench_frozen`` (``bfcv.engine.bench_frozen.BenchConfig``;
one pipeline arm on one split against section 8's targets) or ``engine_bench_runtime``
(``bfcv.engine.bench_runtime.BenchConfig``; the whole engine on stream windows, cold and
warm) or ``engine_bench_possession_g`` (``bfcv.engine.bench_possession_g.BenchConfig``;
possession condition G on SoccerTrack v2 annotations) or ``engine_bench_possession_e``
(``bfcv.engine.bench_possession_e.BenchConfig``; possession condition E on the broadcast
windows, one ``--step`` at a time: ``runs``, ``inputs``, ``sheets``, ``score``, ``image``)
or ``engine_bench_team_split`` (``bfcv.engine.bench_team_split.BenchConfig``; tracklets cut
where their kit changes team). A video is resolved under ``VIDEO_LOCAL_DIR``, a GSR split
under ``SOCCERNET_LOCAL_DIR`` (``.env`` in the workspace); each must have a footage registry
row.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from dotenv import load_dotenv

from bfcv.engine import (
    annotations,
    bench_assembly,
    bench_ball,
    bench_ball_gaps,
    bench_calibration,
    bench_detection,
    bench_frozen,
    bench_pipeline,
    bench_possession_e,
    bench_possession_g,
    bench_runtime,
    bench_team_split,
    bench_teams,
    bench_tracking,
)
from bfcv.engine.run import (
    EngineConfig,
    EngineError,
    RunResult,
    available_stages,
    run_engine,
)
from bfcv.engine.schema import SchemaError
from bfcv.registry import REGISTRY_DIR, RegistryError
from bfcv.render import clip_view
from bfcv.render.clip_view import DEFAULT_WIDTH_PX, ViewError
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
    bench.add_argument(
        "--step",
        choices=bench_possession_e.STEPS,
        help="Possession condition E only: which of its steps to run.",
    )
    view = sub.add_parser(
        "view", help="Render a run folder: annotated MP4, HTML page and view.json."
    )
    view.add_argument(
        "run", help="The run folder, absolute or relative to the workspace (outputs/engine/<id>)."
    )
    view.add_argument("--from", dest="start", type=float, help="First second (default: start).")
    view.add_argument("--to", dest="end", type=float, help="End second, exclusive (default: end).")
    view.add_argument(
        "--width", type=int, default=DEFAULT_WIDTH_PX, help="Picture width in pixels."
    )
    notes = sub.add_parser(
        "annotations",
        help="Check the possession labels of docs/possession-annotation.md.",
    )
    notes.add_argument(
        "folder",
        nargs="?",
        help=f"The labels' folder, absolute or relative to the workspace (default: "
        f"{annotations.DEV_FOLDER}, with --final {annotations.FINAL_FOLDER}).",
    )
    notes.add_argument(
        "--final",
        action="store_true",
        help="The final segment (step 2.6): prints issues, row counts and SHA-256 only.",
    )
    notes.add_argument(
        "--no-video",
        action="store_true",
        help="Skip the video files, their registry rows and the playable end.",
    )
    notes.add_argument(
        "--init",
        action="store_true",
        help="Write the three files with their header rows; refuses if any exists.",
    )
    return parser


def _annotations(args: argparse.Namespace, workspace: Path) -> int:
    default = annotations.FINAL_FOLDER if args.final else annotations.DEV_FOLDER
    folder = Path(args.folder or default).expanduser()
    if not folder.is_absolute():
        folder = workspace / folder
    if args.init:
        for path in annotations.init_folder(folder, final=args.final):
            print(f"wrote {path}")
        return 0
    videos = reg = None
    if not args.no_video:
        try:
            videos = video_root(workspace / ".env")
        except RuntimeError as err:
            raise EngineError(f"{err}; or pass --no-video") from err
        reg = workspace / REGISTRY_DIR
    report = annotations.check(folder, videos, reg, final=args.final)
    print(annotations.format_report(report))
    return 0 if report.ok else 1


def _view(args: argparse.Namespace, workspace: Path) -> int:
    run_dir = Path(args.run).expanduser()
    if not run_dir.is_absolute():
        run_dir = workspace / run_dir
    if args.width < 64:
        raise EngineError(f"--width must be at least 64 pixels, got {args.width}")
    card = run_dir / "run.json"
    if not card.is_file():
        raise EngineError(f"{run_dir}: no run.json; not an engine run folder")
    reg = json.loads(card.read_text()).get("config", {}).get("registry_dir", "data/registry")
    try:
        root = video_root(workspace / ".env")
    except RuntimeError as err:
        raise EngineError(str(err)) from err
    view = clip_view.load_run(run_dir, root, workspace / reg)
    first, last = clip_view.frame_range(view, args.start, args.end)
    out = run_dir / clip_view.VIEW_DIR
    card_path = clip_view.write_view(view, first, last, out, args.width, code_revision())
    print(f"frames {first} to {last}: {out / clip_view.CLIP_FILE}")
    print(f"page: {out / clip_view.PAGE_FILE}")
    print(f"card: {card_path}")
    return 0


def _load(config: str, workspace: Path, kind: str | Sequence[str]) -> tuple[str, Any]:
    kinds = (kind,) if isinstance(kind, str) else tuple(kind)
    path = config_path(config, workspace)
    if not path.is_file():
        raise EngineError(f"config not found: {path}")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, Mapping) or len(raw) != 1 or next(iter(raw)) not in kinds:
        keys = sorted(raw) if isinstance(raw, Mapping) else type(raw).__name__
        want = kinds[0] if len(kinds) == 1 else f"one of {list(kinds)}"
        raise EngineError(f"{path.stem}: expected exactly one top-level key {want!r}, got {keys}")
    return path.stem, raw


def bench_kind(config: str, workspace: Path) -> str:
    """The top-level key of a benchmark config."""
    kinds = (
        bench_detection.KIND,
        bench_tracking.KIND,
        bench_ball.KIND,
        bench_ball_gaps.KIND,
        bench_teams.KIND,
        bench_calibration.KIND,
        bench_assembly.KIND,
        bench_pipeline.KIND,
        bench_frozen.KIND,
        bench_runtime.KIND,
        bench_possession_g.KIND,
        bench_possession_e.KIND,
        bench_team_split.KIND,
    )
    _, raw = _load(config, workspace, kinds)
    return str(next(iter(raw)))


def load_engine_config(config: str, workspace: Path) -> EngineConfig:
    """The ``engine_run`` config named by ``config``.

    Raises:
        EngineError: if the file is missing or not an ``engine_run`` config.
    """
    name, raw = _load(config, workspace, KIND)
    return EngineConfig.from_dict(name, raw[KIND])


def load_bench_config(config: str, workspace: Path) -> bench_detection.BenchConfig:
    """The ``engine_bench_detection`` config named by ``config``.

    Raises:
        EngineError: if the file is missing or not such a config.
    """
    name, raw = _load(config, workspace, bench_detection.KIND)
    return bench_detection.BenchConfig.from_dict(name, raw[bench_detection.KIND])


def load_tracking_bench_config(config: str, workspace: Path) -> bench_tracking.BenchConfig:
    """The ``engine_bench_tracking`` config named by ``config``.

    Raises:
        EngineError: if the file is missing or not such a config.
    """
    name, raw = _load(config, workspace, bench_tracking.KIND)
    return bench_tracking.BenchConfig.from_dict(name, raw[bench_tracking.KIND])


def load_ball_bench_config(config: str, workspace: Path) -> bench_ball.BenchConfig:
    """The ``engine_bench_ball`` config named by ``config``.

    Raises:
        EngineError: if the file is missing or not such a config.
    """
    name, raw = _load(config, workspace, bench_ball.KIND)
    return bench_ball.BenchConfig.from_dict(name, raw[bench_ball.KIND])


def load_gaps_bench_config(config: str, workspace: Path) -> bench_ball_gaps.BenchConfig:
    """The ``engine_bench_ball_gaps`` config named by ``config``.

    Raises:
        EngineError: if the file is missing or not such a config.
    """
    name, raw = _load(config, workspace, bench_ball_gaps.KIND)
    return bench_ball_gaps.BenchConfig.from_dict(name, raw[bench_ball_gaps.KIND])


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


def _bench_tracking(args: argparse.Namespace, workspace: Path) -> int:
    cfg = load_tracking_bench_config(args.config, workspace)
    result = bench_tracking.run_bench(
        cfg, workspace, gsr_dir(workspace / ".env"), code_revision(), args.arm
    )
    if result.missing:
        print(f"predicted: {list(result.ran)}; still missing: {list(result.missing)}")
        return 0
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(bench_tracking.summary_table(result.rows).round(3))
    print(f"results: {result.results}")
    return 0


def _bench_ball(args: argparse.Namespace, workspace: Path) -> int:
    if args.arm:
        raise EngineError("bench_ball runs no detector: --arm does not apply")
    cfg = load_ball_bench_config(args.config, workspace)
    result = bench_ball.run_bench(cfg, workspace, gsr_dir(workspace / ".env"), code_revision())
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(bench_ball.summary_table(result.rows).round(3))
    print(f"results: {result.results}")
    return 0


def _bench_ball_gaps(args: argparse.Namespace, workspace: Path) -> int:
    if args.arm:
        raise EngineError("bench_ball_gaps runs no detector: --arm does not apply")
    cfg = load_gaps_bench_config(args.config, workspace)
    result = bench_ball_gaps.run_bench(cfg, workspace, gsr_dir(workspace / ".env"), code_revision())
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(bench_ball_gaps.summary_table(result.rows).round(3))
    print(f"recommended: {result.recommended}")
    print(f"results: {result.results}")
    return 0


def load_teams_bench_config(config: str, workspace: Path) -> bench_teams.BenchConfig:
    """The ``engine_bench_teams`` config named by ``config``.

    Raises:
        EngineError: if it is missing or invalid.
    """
    name, raw = _load(config, workspace, bench_teams.KIND)
    return bench_teams.BenchConfig.from_dict(name, raw[bench_teams.KIND])


def _bench_teams(args: argparse.Namespace, workspace: Path) -> int:
    if args.arm:
        raise EngineError("bench_teams runs no detector: --arm does not apply")
    cfg = load_teams_bench_config(args.config, workspace)
    result = bench_teams.run_bench(cfg, workspace, gsr_dir(workspace / ".env"), code_revision())
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(bench_teams.summary_table(result.rows).round(3))
    print(f"recommended: {result.recommended}")
    print(f"results: {result.results}")
    return 0


def _bench_calibration(args: argparse.Namespace, workspace: Path) -> int:
    name, raw = _load(args.config, workspace, bench_calibration.KIND)
    cfg = bench_calibration.BenchConfig.from_dict(name, raw[bench_calibration.KIND])
    result = bench_calibration.run_bench(
        cfg, workspace, gsr_dir(workspace / ".env"), code_revision(), args.arm
    )
    if result.results is None:
        print("TVCalib fits done")
        return 0
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(bench_calibration.summary_table(result.rows).round(3))
    print(f"recommended: {result.recommended}")
    print(f"results: {result.results}")
    return 0


def _bench_assembly(args: argparse.Namespace, workspace: Path) -> int:
    if args.arm:
        raise EngineError("bench_assembly runs no model: --arm does not apply")
    name, raw = _load(args.config, workspace, bench_assembly.KIND)
    cfg = bench_assembly.BenchConfig.from_dict(name, raw[bench_assembly.KIND])
    result = bench_assembly.run_bench(cfg, workspace, gsr_dir(workspace / ".env"), code_revision())
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(bench_assembly.summary_table(result.rows).round(3))
    print(f"decisions: {result.decisions}")
    print(f"results: {result.results}")
    return 0


def _bench_pipeline(args: argparse.Namespace, workspace: Path) -> int:
    if args.arm:
        raise EngineError("bench_pipeline runs no model: --arm does not apply")
    name, raw = _load(args.config, workspace, bench_pipeline.KIND)
    cfg = bench_pipeline.BenchConfig.from_dict(name, raw[bench_pipeline.KIND])
    result = bench_pipeline.run_bench(cfg, workspace, gsr_dir(workspace / ".env"), code_revision())
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(bench_pipeline.summary_table(result.rows).round(3))
    print(f"decisions: {result.decisions}")
    print(f"results: {result.results}")
    return 0


def _bench_team_split(args: argparse.Namespace, workspace: Path) -> int:
    if args.arm:
        raise EngineError("bench_team_split runs its whole grid: --arm does not apply")
    name, raw = _load(args.config, workspace, bench_team_split.KIND)
    cfg = bench_team_split.BenchConfig.from_dict(name, raw[bench_team_split.KIND])
    result = bench_team_split.run_bench(
        cfg, workspace, gsr_dir(workspace / ".env"), code_revision()
    )
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 60):
        print(bench_team_split.summary_table(result.rows).round(4))
    print(f"decisions: {result.decisions}")
    print(f"results: {result.results}")
    return 0


def _bench_frozen(args: argparse.Namespace, workspace: Path) -> int:
    if args.arm:
        raise EngineError("bench_frozen runs one fixed arm: --arm does not apply")
    name, raw = _load(args.config, workspace, bench_frozen.KIND)
    cfg = bench_frozen.BenchConfig.from_dict(name, raw[bench_frozen.KIND])
    result = bench_frozen.run_bench(cfg, workspace, gsr_dir(workspace / ".env"), code_revision())
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(bench_frozen.summary_table(result.rows).round(3))
    for metric, j in result.judged.items():
        print(f"{metric}: {j['value']:.4f} {j['target']}: {'met' if j['met'] else 'MISSED'}")
    print(f"results: {result.results}")
    return 0


def _bench_runtime(args: argparse.Namespace, workspace: Path) -> int:
    if args.arm:
        raise EngineError("bench_runtime runs the whole engine: --arm does not apply")
    name, raw = _load(args.config, workspace, bench_runtime.KIND)
    cfg = bench_runtime.BenchConfig.from_dict(name, raw[bench_runtime.KIND])
    result = bench_runtime.run_bench(
        cfg, workspace, lambda c: config_path(c, workspace), code_revision()
    )
    for phase, t in result.totals.items():
        print(f"{phase}: {json.dumps({k: round(v, 1) for k, v in t.items()})}")
    print(f"results: {result.results}")
    return 0


def _bench_possession_g(args: argparse.Namespace, workspace: Path) -> int:
    if args.arm:
        raise EngineError("bench_possession_g runs no model: --arm does not apply")
    name, raw = _load(args.config, workspace, bench_possession_g.KIND)
    cfg = bench_possession_g.BenchConfig.from_dict(name, raw[bench_possession_g.KIND])
    result = bench_possession_g.run_bench(
        cfg, workspace, video_root(workspace / ".env"), code_revision()
    )
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(bench_possession_g.summary_table(result.rows).round(3))
    print(f"results: {result.results}")
    return 0


def _bench_possession_e(args: argparse.Namespace, workspace: Path) -> int:
    if args.arm:
        raise EngineError("bench_possession_e scores all arms together: --arm does not apply")
    if args.step is None:
        raise EngineError(f"needs --step, one of {list(bench_possession_e.STEPS)}, in that order")
    name, raw = _load(args.config, workspace, bench_possession_e.KIND)
    cfg = bench_possession_e.BenchConfig.from_dict(name, raw[bench_possession_e.KIND])
    result = bench_possession_e.run_step(
        args.step,
        cfg,
        workspace,
        video_root(workspace / ".env"),
        lambda c: config_path(c, workspace),
        code_revision(),
        available_stages(),
    )
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        if args.step == "runs":
            print(f"engine runs made: {list(result.ran) or 'none, all windows hold'}")
        elif result.table is not None:
            print(result.table.round(3))
        elif result.folder is not None:
            print(f"sheets: {result.folder}")
        elif result.decisions is not None:
            print(bench_possession_e.summary_table(result.rows).round(3))
            for metric, row in result.decisions["section_8"].items():
                print(f"{metric}: {row['value']:.4f}: {'met' if row['met'] else 'MISSED'}")
            if args.step == "image":
                from bfcv.engine.bench_possession_e2 import bar_lines

                print("\n".join(bar_lines(result.decisions)))
            print(f"next: {result.decisions['next']}")
    if result.results is not None:
        print(f"results: {result.results}")
    return 0


def _bench(args: argparse.Namespace, workspace: Path) -> int:
    kind = bench_kind(args.config, workspace)
    if kind == bench_possession_e.KIND:
        return _bench_possession_e(args, workspace)
    if args.step:
        raise EngineError(f"{kind} runs in one go: --step does not apply")
    if kind == bench_possession_g.KIND:
        return _bench_possession_g(args, workspace)
    if kind == bench_runtime.KIND:
        return _bench_runtime(args, workspace)
    if kind == bench_team_split.KIND:
        return _bench_team_split(args, workspace)
    if kind == bench_frozen.KIND:
        return _bench_frozen(args, workspace)
    if kind == bench_pipeline.KIND:
        return _bench_pipeline(args, workspace)
    if kind == bench_assembly.KIND:
        return _bench_assembly(args, workspace)
    if kind == bench_calibration.KIND:
        return _bench_calibration(args, workspace)
    if kind == bench_teams.KIND:
        return _bench_teams(args, workspace)
    if kind == bench_ball_gaps.KIND:
        return _bench_ball_gaps(args, workspace)
    if kind == bench_tracking.KIND:
        return _bench_tracking(args, workspace)
    if kind == bench_ball.KIND:
        return _bench_ball(args, workspace)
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
        if args.command == "view":
            return _view(args, workspace)
        if args.command == "annotations":
            return _annotations(args, workspace)
        cfg = load_engine_config(args.config, workspace)
        try:
            root = video_root(workspace / ".env")
        except RuntimeError as err:
            raise EngineError(str(err)) from err
        result = run_engine(cfg, workspace, root, available_stages(), code_revision())
    except (EngineError, RegistryError, SchemaError, ViewError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    print(summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
