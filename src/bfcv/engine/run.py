"""The stage runner: a config and a video in, contract tables and provenance out.

A run lives in ``<workspace>/<output_dir>/<run_id>/``:

- ``source.json``: the video (path relative to ``VIDEO_LOCAL_DIR``, fingerprint, size,
  frame rate), its registry row, the processed frame rate, pitch size and team setup.
- ``<stage>/``: one folder per stage with its tables (``bfcv.engine.schema``) and a
  ``stage.json`` card.
- ``run.json``: code revision, config and its hash, registry rows, per-stage key, cache
  hit, seconds and peak memory, the run's ``commercial_status`` and the exports written.
- ``possession_spans.csv``, ``match_stats.json``, ``quality_report.json``: the analyst
  exports (``bfcv.engine.exports``, step 2.4), written after every run whose stages write
  both ``possession`` and ``ball``, from those tables only; removed from a run that no
  longer writes them, so a stale export never sits beside a new ``run.json``.

Caching is content-addressed: a stage's key hashes its name and version, the engine and
schema versions, its parameters, the video fingerprint, the SHA-256 of the weights it
uses and the keys of the stages it reads. A stage whose card holds the same key and all
its tables is not run again, so a changed possession parameter reruns only possession
and what reads it. Outputs are written to a partial folder first and moved into place
with the card last: an interrupted stage reruns.

Gate (``docs/decisions.md``, D3): the video must have a footage registry row whose
analysis permission is not ``no``, and every weight file a stage uses a weights row.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import resource
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

from bfcv import registry
from bfcv.engine import exports, schema
from bfcv.eval.results import Revision, machine_id
from bfcv.video import probe, video_fingerprint

# Bump when a change to shared engine code changes any stage's output: it is part of
# every cache key. A stage's own ``version`` covers changes to that stage alone.
ENGINE_VERSION = "0.2.0.dev1"
RUN_FILE = "run.json"
SOURCE_FILE = "source.json"
STAGE_CARD = "stage.json"
PARTIAL_SUFFIX = ".partial"

DEFAULT_FPS = 25.0
PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
ATTACK_DIRECTIONS = ("left_to_right", "right_to_left", "unknown")

# Stages by name, as ``module:attribute``, imported only when a config names them so the
# engine core never imports an adapter's optional package. Filled from step 1.2 on.
STAGE_MODULES: dict[str, str] = {
    "ingest": "bfcv.engine.ingest:INGEST",
    "shots": "bfcv.engine.shots:SHOTS",
    "detect": "bfcv.engine.detect:DETECT",
    "track": "bfcv.engine.track:TRACK",
    "motion": "bfcv.engine.motion:MOTION",
    "ball": "bfcv.engine.ball:BALL",
    "teams": "bfcv.engine.teams:TEAMS",
    "calibrate": "bfcv.engine.calibrate:CALIBRATE",
    "assemble": "bfcv.engine.assemble:ASSEMBLE",
    "possession": "bfcv.engine.possession:POSSESSION",
}


class EngineError(ValueError):
    """A config, stage or run that cannot go ahead."""


def _no_weights(params: Mapping[str, Any]) -> tuple[str, ...]:
    return ()


def _no_check(params: Mapping[str, Any]) -> None:
    return None


@dataclass(frozen=True)
class Stage:
    """One engine stage.

    Attributes:
        name: stage name, also its output folder.
        version: bump when the stage's output changes; part of its cache key.
        outputs: the contract tables it writes.
        run: computes its tables from a ``StageContext``.
        needs: stages whose tables it reads; they must run before it.
        keys: the parameters it takes; any other key is an error.
        weights: the SHA-256 of each weight file its parameters select.
        check: raises ``EngineError`` on bad parameters; called before any stage runs,
            so a typo fails the run at once, not after hours of earlier stages.
    """

    name: str
    version: str
    outputs: tuple[str, ...]
    run: Callable[[StageContext], Mapping[str, pd.DataFrame]]
    needs: tuple[str, ...] = ()
    keys: frozenset[str] = frozenset()
    weights: Callable[[Mapping[str, Any]], tuple[str, ...]] = _no_weights
    check: Callable[[Mapping[str, Any]], None] = _no_check


@dataclass(frozen=True)
class EngineConfig:
    """An ``engine_run`` config.

    Attributes:
        name: the run id: the config's file stem.
        video: the video, relative to ``VIDEO_LOCAL_DIR``.
        output_dir: where runs go, relative to the workspace.
        registry_dir: the footage and weights registry, relative to the workspace.
        fps: the processed frame rate every stage works at.
        device: passed to stages that run models (``auto``, ``cpu``, ``mps``, ``cuda``).
        team_a, team_b: kit descriptions; empty when not set.
        attack_first_half: team A's direction in the first half, as filmed.
        stages: stage names in run order, each with its parameters.
    """

    name: str
    video: str
    output_dir: str = "outputs/engine"
    registry_dir: str = registry.REGISTRY_DIR
    fps: float = DEFAULT_FPS
    device: str = "auto"
    team_a: str = ""
    team_b: str = ""
    attack_first_half: str = "unknown"
    stages: tuple[tuple[str, Mapping[str, Any]], ...] = ()

    KEYS = frozenset(
        {
            "video",
            "output_dir",
            "registry_dir",
            "fps",
            "device",
            "team_a",
            "team_b",
            "attack_first_half",
            "stages",
        }
    )

    @classmethod
    def from_dict(cls, name: str, d: Any) -> EngineConfig:
        """Raises ``EngineError`` on a missing video, an unknown key or a bad value."""
        if not isinstance(d, Mapping):
            raise EngineError(f"{name}: engine_run must be a mapping")
        if unknown := sorted(set(d) - cls.KEYS):
            raise EngineError(f"{name}: unknown keys {unknown}; known: {sorted(cls.KEYS)}")
        if "video" not in d:
            raise EngineError(f"{name}: engine_run.video is required")
        video = PurePosixPath(str(d["video"]))
        if video.is_absolute() or ".." in video.parts:
            raise EngineError(f"{name}: video must be relative to VIDEO_LOCAL_DIR: {video}")
        raw_stages = d.get("stages") or {}
        if not isinstance(raw_stages, Mapping):
            raise EngineError(f"{name}: stages must map stage names to their parameters")
        stages = []
        for stage, params in raw_stages.items():
            params = params or {}
            if not isinstance(params, Mapping):
                raise EngineError(f"{name}: parameters of stage {stage!r} must be a mapping")
            stages.append((str(stage), dict(params)))
        cfg = cls(
            name=name,
            video=video.as_posix(),
            output_dir=str(d.get("output_dir", cls.output_dir)),
            registry_dir=str(d.get("registry_dir", cls.registry_dir)),
            fps=float(d.get("fps", cls.fps)),
            device=str(d.get("device", cls.device)),
            team_a=str(d.get("team_a", cls.team_a)),
            team_b=str(d.get("team_b", cls.team_b)),
            attack_first_half=str(d.get("attack_first_half", cls.attack_first_half)),
            stages=tuple(stages),
        )
        if cfg.fps <= 0:
            raise EngineError(f"{name}: fps must be positive, got {cfg.fps}")
        if cfg.attack_first_half not in ATTACK_DIRECTIONS:
            raise EngineError(f"{name}: attack_first_half must be one of {ATTACK_DIRECTIONS}")
        return cfg

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["stages"] = {stage: dict(params) for stage, params in self.stages}
        return d


@dataclass(frozen=True)
class SourceInfo:
    """``source.json``: the video a run analysed and what the run assumed about it.

    ``container_n_frames`` and ``container_duration_s`` are what the container header
    says; an edit list can make the decoder give fewer frames (an NPL Victoria stream
    window: 3,804 in the header, 3,600 decoded). The frames a run uses are the ingest
    stage's ``frames`` table.
    """

    source_id: str
    path: str
    fingerprint: str
    camera_type: str
    width_px: int
    height_px: int
    native_fps: float
    container_n_frames: int
    container_duration_s: float
    processed_fps: float
    pitch_length_m: float
    pitch_width_m: float
    team_a: str
    team_b: str
    teams_source: str
    attack_first_half: str


@dataclass(frozen=True)
class StageContext:
    """What a stage gets: the video, its parameters and the tables of earlier stages.

    ``run_dir`` is the run's folder: a stage may keep a content-addressed cache of its own
    under ``<run_dir>/.cache/<stage>/`` (the calibration stage keeps its key frame fits
    there, so a new interval or guard does not refit a frame already done).
    """

    run_id: str
    video: Path
    source: SourceInfo
    params: Mapping[str, Any]
    device: str
    inputs: Mapping[str, Path] = field(default_factory=dict)
    run_dir: Path | None = None

    def table(self, name: str) -> pd.DataFrame:
        """An earlier stage's table, validated.

        Raises:
            EngineError: if no stage this one needs wrote ``name``.
        """
        if name not in self.inputs:
            raise EngineError(f"table {name!r} is not written by a stage this one needs")
        return schema.read_table(name, self.inputs[name])


@dataclass(frozen=True)
class StageRecord:
    """One stage's line in ``run.json``."""

    name: str
    key: str
    cache_hit: bool
    seconds: float
    peak_rss_mib: float


@dataclass(frozen=True)
class RunResult:
    run_dir: Path
    source: SourceInfo
    stages: tuple[StageRecord, ...]
    commercial_status: str


def available_stages() -> dict[str, Stage]:
    """Every registered stage, imported now (``STAGE_MODULES``)."""
    out: dict[str, Stage] = {}
    for name, target in STAGE_MODULES.items():
        module, attr = target.split(":")
        out[name] = getattr(importlib.import_module(module), attr)
    return out


def peak_rss_mib() -> float:
    """The process's peak resident memory so far, in MiB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Bytes on macOS, KiB on Linux.
    return peak / (1 << 20) if sys.platform == "darwin" else peak / (1 << 10)


def _sha256_json(value: Any) -> str:
    try:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    except TypeError as err:
        raise EngineError(f"not JSON-serialisable: {err}") from err
    return hashlib.sha256(text.encode()).hexdigest()


def stage_key(
    stage: Stage,
    params: Mapping[str, Any],
    fingerprint: str,
    processed_fps: float,
    weights: Sequence[str],
    inputs: Mapping[str, str],
) -> str:
    """The content address of a stage's outputs (module docstring)."""
    return _sha256_json(
        {
            "stage": stage.name,
            "stage_version": stage.version,
            "engine_version": ENGINE_VERSION,
            "schema_version": schema.SCHEMA_VERSION,
            "params": dict(params),
            "source": fingerprint,
            "fps": processed_fps,
            "weights": sorted(weights),
            "inputs": dict(sorted(inputs.items())),
        }
    )


def plan_stages(
    cfg: EngineConfig, available: Mapping[str, Stage]
) -> list[tuple[Stage, Mapping[str, Any]]]:
    """The config's stages in order, checked: known names, known parameters, every needed
    stage earlier in the list, known output tables, no table written twice.

    Raises:
        EngineError: on the first problem found.
    """
    planned: list[tuple[Stage, Mapping[str, Any]]] = []
    seen: set[str] = set()
    tables: set[str] = set()
    for name, params in cfg.stages:
        if name not in available:
            raise EngineError(f"{cfg.name}: unknown stage {name!r}; known: {sorted(available)}")
        stage = available[name]
        if unknown := sorted(set(params) - stage.keys):
            raise EngineError(f"{cfg.name}: stage {name}: unknown parameters {unknown}")
        try:
            stage.check(params)
        except (KeyError, TypeError, ValueError) as err:
            raise EngineError(f"{cfg.name}: stage {name}: {err}") from err
        if missing := [n for n in stage.needs if n not in seen]:
            raise EngineError(f"{cfg.name}: stage {name} needs {missing} to run before it")
        try:
            schema.check_tables(stage.outputs)
        except schema.SchemaError as err:
            raise EngineError(f"stage {name}: {err}") from err
        if twice := sorted(tables & set(stage.outputs)):
            raise EngineError(f"{cfg.name}: tables {twice} written by two stages")
        seen.add(name)
        tables |= set(stage.outputs)
        planned.append((stage, params))
    return planned


def plan_keys(
    planned: Sequence[tuple[Stage, Mapping[str, Any]]], fingerprint: str, processed_fps: float
) -> dict[str, str]:
    """Each planned stage's key, by stage name; a stage's key holds those it reads."""
    keys: dict[str, str] = {}
    for stage, params in planned:
        inputs = {need: keys[need] for need in stage.needs}
        weights = tuple(stage.weights(params))
        keys[stage.name] = stage_key(stage, params, fingerprint, processed_fps, weights, inputs)
    return keys


def uncached_stages(
    cfg: EngineConfig, workspace: Path, video_root: Path, available: Mapping[str, Stage]
) -> list[str]:
    """The stages ``run_engine`` would compute for ``cfg``, in order; empty when its run
    folder already holds all of them under their current keys. Runs and writes nothing.

    Raises:
        EngineError: on a bad config, an unknown stage or a missing video.
    """
    planned = plan_stages(cfg, available)
    video = video_root / cfg.video
    if not video.is_file():
        raise EngineError(f"video not found: {video}")
    keys = plan_keys(planned, video_fingerprint(video), cfg.fps)
    run_dir = workspace / cfg.output_dir / cfg.name
    return [s.name for s, _ in planned if not _cached(run_dir / s.name, keys[s.name], s.outputs)]


def _source_info(cfg: EngineConfig, video: Path, row: registry.FootageSource) -> SourceInfo:
    try:
        info = probe(video)
    except ValueError as err:
        raise EngineError(str(err)) from err
    teams_set = bool(cfg.team_a and cfg.team_b)
    return SourceInfo(
        source_id=row.source_id,
        path=cfg.video,
        fingerprint=video_fingerprint(video),
        camera_type=row.camera_type,
        width_px=info.width_px,
        height_px=info.height_px,
        native_fps=info.fps,
        container_n_frames=info.n_frames,
        container_duration_s=info.n_frames / info.fps,
        processed_fps=cfg.fps,
        pitch_length_m=PITCH_LENGTH_M,
        pitch_width_m=PITCH_WIDTH_M,
        team_a=cfg.team_a,
        team_b=cfg.team_b,
        teams_source="config" if teams_set else "unset",
        attack_first_half=cfg.attack_first_half,
    )


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=False) + "\n")


def _cached(out: Path, key: str, outputs: Sequence[str]) -> bool:
    card = out / STAGE_CARD
    if not card.is_file():
        return False
    try:
        stored = json.loads(card.read_text()).get("key")
    except json.JSONDecodeError:
        return False
    return stored == key and all(schema.table_path(out, t).is_file() for t in outputs)


def _run_stage(
    stage: Stage,
    params: Mapping[str, Any],
    key: str,
    run_dir: Path,
    ctx: StageContext,
    weights: Sequence[str],
) -> StageRecord:
    out = run_dir / stage.name
    if _cached(out, key, stage.outputs):
        return StageRecord(stage.name, key, True, 0.0, round(peak_rss_mib(), 1))
    if out.exists() and not (out / STAGE_CARD).is_file():
        raise EngineError(f"{out} exists and was not written by the engine; not replacing it")
    partial = run_dir / f".{stage.name}{PARTIAL_SUFFIX}"
    if partial.exists():
        shutil.rmtree(partial)
    start = time.perf_counter()
    tables = stage.run(ctx)
    if set(tables) != set(stage.outputs):
        raise EngineError(
            f"stage {stage.name} returned tables {sorted(tables)}, declared {sorted(stage.outputs)}"
        )
    for name in stage.outputs:
        df = tables[name]
        if "run_id" in df.columns and len(df) and (df["run_id"] != ctx.run_id).any():
            raise EngineError(f"stage {stage.name}: {name}.run_id is not {ctx.run_id!r}")
        schema.write_table(df, name, partial)
    seconds = round(time.perf_counter() - start, 3)
    card = {
        "key": key,
        "stage": stage.name,
        "stage_version": stage.version,
        "engine_version": ENGINE_VERSION,
        "schema_version": schema.SCHEMA_VERSION,
        "params": dict(params),
        "weights": sorted(weights),
        "inputs": {name: str(path) for name, path in sorted(ctx.inputs.items())},
        "tables": list(stage.outputs),
        "seconds": seconds,
    }
    _write_json(partial / STAGE_CARD, card)
    if out.exists():
        shutil.rmtree(out)
    partial.rename(out)
    return StageRecord(stage.name, key, False, seconds, round(peak_rss_mib(), 1))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_exports(
    run_dir: Path,
    planned: Sequence[tuple[Stage, Mapping[str, Any]]],
    table_dirs: Mapping[str, Path],
    keys: Mapping[str, str],
    source: SourceInfo,
    status: str,
) -> dict[str, Any]:
    """The analyst exports of a run that wrote ``possession`` and ``ball``: their export
    and schema versions (the CSV cannot carry them) and each file's SHA-256; an empty
    mapping (and no export files left) otherwise."""
    if not {"possession", "ball"} <= set(table_dirs):
        for name in exports.FILES:
            (run_dir / name).unlink(missing_ok=True)
        return {}
    stage, params = next((s, p) for s, p in planned if "possession" in s.outputs)
    paths = exports.write_exports(
        run_dir,
        schema.read_table("possession", table_dirs["possession"]),
        schema.read_table("ball", table_dirs["ball"]),
        params=params,
        source=asdict(source),
        stage_key=keys[stage.name],
        commercial_status=status,
    )
    return {
        "export_version": exports.EXPORT_VERSION,
        "schema_version": schema.SCHEMA_VERSION,
        "files": {name: _sha256_file(path) for name, path in paths.items()},
    }


def run_engine(
    cfg: EngineConfig,
    workspace: Path,
    video_root: Path,
    available: Mapping[str, Stage],
    revision: Revision,
) -> RunResult:
    """Check the config and the registry, then run every stage (cached where unchanged)
    and write ``source.json`` and ``run.json``.

    Raises:
        EngineError: on a bad config, an unknown stage or a video that cannot be read.
        registry.RegistryError: if the video or a weight file is unregistered, or the
            video may not be analysed.
        schema.SchemaError: if a stage writes a table that breaks its contract.
    """
    planned = plan_stages(cfg, available)
    reg = registry.load_registry(workspace / cfg.registry_dir)
    video = video_root / cfg.video
    if not video.is_file():
        raise EngineError(f"video not found: {video}")
    row = registry.footage_for(video, video_root, reg)
    registry.require_analysis(row)
    stage_weights = {stage.name: tuple(stage.weights(params)) for stage, params in planned}
    weight_rows = {
        sha: registry.weights_for(sha, reg) for shas in stage_weights.values() for sha in shas
    }
    source = _source_info(cfg, video, row)
    run_dir = workspace / cfg.output_dir / cfg.name
    _write_json(run_dir / SOURCE_FILE, asdict(source))

    keys = plan_keys(planned, source.fingerprint, source.processed_fps)
    table_dirs: dict[str, Path] = {}
    records: list[StageRecord] = []
    start = time.perf_counter()
    for stage, params in planned:
        inputs = {
            table: table_dirs[table] for need in stage.needs for table in available[need].outputs
        }
        key = keys[stage.name]
        ctx = StageContext(cfg.name, video, source, params, cfg.device, inputs, run_dir)
        records.append(_run_stage(stage, params, key, run_dir, ctx, stage_weights[stage.name]))
        for table in stage.outputs:
            table_dirs[table] = run_dir / stage.name

    provenance = registry.provenance([row], list(weight_rows.values()))
    status = str(provenance["commercial_status"])
    written = _write_exports(run_dir, planned, table_dirs, keys, source, status)
    run_card = {
        "run_id": cfg.name,
        "engine_version": ENGINE_VERSION,
        "schema_version": schema.SCHEMA_VERSION,
        "commit": revision.commit,
        "dirty": revision.dirty,
        "machine": machine_id(),
        "device": cfg.device,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": cfg.as_dict(),
        "config_sha256": _sha256_json(cfg.as_dict()),
        "source": asdict(source),
        "registry": provenance,
        "commercial_status": status,
        "stages": [asdict(r) for r in records],
        "exports": written,
        "seconds_total": round(time.perf_counter() - start, 3),
        "peak_rss_mib": round(peak_rss_mib(), 1),
    }
    _write_json(run_dir / RUN_FILE, run_card)
    return RunResult(run_dir, source, tuple(records), status)
