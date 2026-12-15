"""Runtime and memory of the frozen engine on stream windows (``docs/plans/ACTIVE.md``,
section 5.8, step 1.8, Part C).

Each window in ``windows`` runs the full engine at ``engine_config``'s stages (only the
video and the output folder change) in its own process, twice: cold, into a fresh
output root (``<out_dir>/runs``; refused if it exists), then warm (the same config again,
every stage a cache hit). Reported per window and summed: seconds by stage (``run.json``),
the process's wall seconds (model loading and imports included), peak RSS; per window
also the main-camera share of frames and the calibration's valid share (over all frames
and over main-camera frames). A window that the engine refuses is recorded with its
error and replaced by the next one of ``replacements`` for its match, if any.

The sum over windows of about 60 s stands in for one 10 min video: each run loads the
models again and none shows memory growth over a long run (section 5.8). Nothing is
scored against labels; the shares are a first look at coverage, not an error.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
import yaml

from bfcv.engine.run import EngineError
from bfcv.eval.results import Revision, machine_id, results_table, write_results

KIND = "engine_bench_runtime"
RUN_KIND = "engine_run"
BENCH_KEYS = frozenset(
    {"engine_config", "windows", "replacements", "out_dir", "results_dir", "targets"}
)
TARGET_KEYS = frozenset({"video_s", "cold_s", "warm_s", "peak_rss_mib"})
MAIN = "main_wide"


@dataclass(frozen=True)
class BenchConfig:
    """An ``engine_bench_runtime`` config (module docstring)."""

    name: str
    engine_config: str
    windows: tuple[str, ...]
    replacements: Mapping[str, tuple[str, ...]]
    out_dir: str
    results_dir: str
    targets: Mapping[str, float]

    @classmethod
    def from_dict(cls, name: str, d: Any) -> BenchConfig:
        """Raises ``EngineError`` on a missing or unknown key or a bad value."""
        if not isinstance(d, Mapping):
            raise EngineError(f"{name}: {KIND} must be a mapping")
        missing, unknown = sorted(BENCH_KEYS - set(d)), sorted(set(d) - BENCH_KEYS)
        if missing or unknown:
            raise EngineError(f"{name}: missing keys {missing}, unknown keys {unknown}")
        windows = tuple(str(w) for w in d["windows"] or ())
        if not windows or len(set(windows)) != len(windows):
            raise EngineError(f"{name}: windows must name distinct videos")
        stems = [PurePosixPath(w).stem for w in windows]
        if len(set(stems)) != len(stems):
            raise EngineError(f"{name}: two windows share a file name")
        raw_repl = dict(d["replacements"] or {})
        repl = {str(m): tuple(str(v) for v in vs) for m, vs in raw_repl.items()}
        targets = {str(k): float(v) for k, v in dict(d["targets"]).items()}
        if set(targets) != TARGET_KEYS:
            raise EngineError(f"{name}: targets needs exactly {sorted(TARGET_KEYS)}")
        return cls(
            name=name,
            engine_config=str(d["engine_config"]),
            windows=windows,
            replacements=repl,
            out_dir=str(d["out_dir"]),
            results_dir=str(d["results_dir"]),
            targets=targets,
        )


def match_of(video: str) -> str:
    """The match folder of a stream window (``streams/<match>/<file>``)."""
    return PurePosixPath(video).parent.name


def window_config(base: Mapping[str, Any], video: str, output_dir: str) -> dict[str, Any]:
    """``base`` (an ``engine_run`` mapping) with only the video and output folder set."""
    out = {k: v for k, v in base.items()}
    out["video"] = video
    out["output_dir"] = output_dir
    return {RUN_KIND: out}


def coverage(run_dir: Path) -> dict[str, float]:
    """Main-camera share of processed frames and the calibration's valid share."""
    frames = pd.read_parquet(run_dir / "ingest" / "frames.parquet", columns=["frame"])
    shots = pd.read_parquet(run_dir / "shots" / "shots.parquet")
    cal = pd.read_parquet(run_dir / "calibrate" / "calibration.parquet", columns=["frame", "valid"])
    main = shots[shots["shot_type"] == MAIN]
    in_main = pd.Series(False, index=frames["frame"].to_numpy())
    for s in main.itertuples(index=False):
        in_main.loc[s.first_frame : s.last_frame] = True
    valid = cal.set_index("frame")["valid"].reindex(in_main.index, fill_value=False)
    n_main = int(in_main.sum())
    return {
        "frames": float(len(frames)),
        "main_share": float(in_main.mean()) if len(in_main) else float("nan"),
        "calib_valid_share": float(valid.mean()) if len(valid) else float("nan"),
        "calib_valid_of_main": float(valid[in_main].mean()) if n_main else float("nan"),
        "shots": float(len(shots)),
        "main_shots": float(len(main)),
    }


def run_summary(run_json: Mapping[str, Any]) -> dict[str, float]:
    """Seconds per stage, their sum, peak RSS and cache hits from a ``run.json``."""
    out: dict[str, float] = {}
    for s in run_json["stages"]:
        out[f"s_{s['name']}"] = float(s["seconds"])
    out["s_stages"] = float(sum(s["seconds"] for s in run_json["stages"]))
    out["cache_hits"] = float(sum(bool(s["cache_hit"]) for s in run_json["stages"]))
    out["n_stages"] = float(len(run_json["stages"]))
    out["peak_rss_mib"] = float(run_json["peak_rss_mib"])
    return out


def _engine(config_path: Path, log: Callable[[str], None]) -> tuple[int, float, str]:
    start = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "bfcv.engine", "run", str(config_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    wall = time.perf_counter() - start
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or [""]
    log(f"  exit {proc.returncode} in {wall:.0f} s")
    return proc.returncode, wall, tail[0]


def totals(per: Sequence[Mapping[str, float]], phase: str) -> dict[str, float]:
    """Seconds summed over windows for one phase; the largest peak RSS."""
    rows = [p for p in per if p["phase"] == phase]
    keys = {k for p in rows for k in p if k.startswith("s_") or k == "wall_s"}
    out = {k: float(sum(p.get(k, 0.0) for p in rows)) for k in sorted(keys)}
    out["peak_rss_mib_max"] = float(max((p["peak_rss_mib"] for p in rows), default=0.0))
    out["windows"] = float(len(rows))
    out["video_s"] = float(sum(p.get("video_s", 0.0) for p in rows))
    return out


@dataclass(frozen=True)
class BenchResult:
    results: Path
    per_window: tuple[dict[str, Any], ...]
    totals: Mapping[str, Mapping[str, float]]


def run_bench(
    cfg: BenchConfig,
    workspace: Path,
    config_path: Callable[[str], Path],
    revision: Revision,
    log: Callable[[str], None] = print,
) -> BenchResult:
    """Every window cold, then warm; per window and summed (module docstring).

    Args:
        config_path: resolves a config name to its YAML file.
    """
    base_path = config_path(cfg.engine_config)
    base = yaml.safe_load(base_path.read_text())[RUN_KIND]
    fps = float(base.get("fps", 25.0))
    out_dir = workspace / cfg.out_dir
    runs = out_dir / "runs"
    if runs.exists():
        raise EngineError(f"{runs} exists: a cold run needs a fresh output root")
    configs = out_dir / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    rel_runs = str(runs.relative_to(workspace)) if runs.is_relative_to(workspace) else str(runs)

    queue = list(cfg.windows)
    spare = {m: list(v) for m, v in cfg.replacements.items()}
    per: list[dict[str, Any]] = []
    refused: list[dict[str, str]] = []
    while queue:
        video = queue.pop(0)
        stem = PurePosixPath(video).stem
        path = configs / f"{stem}.yaml"
        path.write_text(yaml.safe_dump(window_config(base, video, rel_runs), sort_keys=False))
        run_dir = runs / stem
        ok = True
        for phase in ("cold", "warm"):
            log(f"{stem}: {phase}")
            code, wall, tail = _engine(path, log)
            if code != 0:
                refused.append({"video": video, "phase": phase, "error": tail})
                nxt = spare.get(match_of(video), [])
                if nxt:
                    queue.insert(0, nxt.pop(0))
                ok = False
                break
            summary = run_summary(json.loads((run_dir / "run.json").read_text()))
            row: dict[str, Any] = {"window": stem, "phase": phase, "wall_s": wall, **summary}
            per.append(row)
        if ok:
            cov = coverage(run_dir)
            cov["video_s"] = cov["frames"] / fps  # processed seconds of video
            for row in per[-2:]:
                row.update(cov)
    tot = {phase: totals(per, phase) for phase in ("cold", "warm")}
    scale = cfg.targets["video_s"] / tot["cold"]["video_s"] if tot["cold"]["video_s"] else 0.0
    judged = {
        "cold_s_per_target_video": tot["cold"]["wall_s"] * scale,
        "warm_s_per_target_video": tot["warm"]["wall_s"] * scale,
        "cold_met": tot["cold"]["wall_s"] * scale <= cfg.targets["cold_s"],
        "warm_met": tot["warm"]["wall_s"] * scale <= cfg.targets["warm_s"],
        "memory_met": tot["cold"]["peak_rss_mib_max"] <= cfg.targets["peak_rss_mib"],
    }
    rows: list[dict[str, Any]] = []
    for p in per:
        for k, v in p.items():
            if k not in ("window", "phase"):
                rows.append({"check": "runtime", "variant": f"{p['window']}/{p['phase']}",
                             "metric": k, "value": float(v)})  # fmt: skip
    for phase, t in tot.items():
        for k, v in t.items():
            rows.append({"check": "runtime", "variant": f"sum/{phase}", "metric": k,
                         "value": float(v)})  # fmt: skip
    results = write_results(
        results_table(rows, cfg.name, revision), workspace / cfg.results_dir, cfg.name, revision
    )
    card = {
        "config": cfg.name,
        "engine_config": cfg.engine_config,
        "commit": revision.commit,
        "dirty": revision.dirty,
        "machine": machine_id(),
        "windows": [p["window"] for p in per if p["phase"] == "cold"],
        "refused": refused,
        "totals": tot,
        "judged": judged,
        "results": str(results.relative_to(workspace)),
    }
    (out_dir / "bench.json").write_text(json.dumps(card, indent=2, default=str) + "\n")
    return BenchResult(results, tuple(per), tot)
