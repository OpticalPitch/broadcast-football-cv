"""H1, the held-out test: every labelled GSR clip through the unchanged pipeline.

The cohort of A1 to A5 is the 33 set-piece clips (``cohort.actions``); the ``heldout``
section of the config names the action classes of the other labelled clips. All of
them are calibrated live (``bfcv.calibration.calibrate``), since only the 33 have
cached homographies, and run one clip at a time: each clip's tables go to their own
directory first, so a run that stops can be started again and picks up where it was.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from bfcv.calibration import TVCalibRunConfig
from bfcv.pipeline import BALL_COLUMNS, BALL_TRACK_COLUMNS, ClipRun, PipelineRun

STANDARD = "standard"
HELDOUT = "heldout"
# Tables of a clip's part directory, the fields of ``ClipRun``.
PART_TABLES = ("detections", "ball", "pitch_control", "ball_track")
# Written last: a part directory without it is an unfinished clip.
DONE_FILE = "done.json"


@dataclass(frozen=True)
class Expectation:
    """What "holds" means for the held-out group, fixed before the run. Not a pass rule.

    Attributes:
        gt_matched_min: GT players matched, pooled, at least this.
        pos_err_median_max_m: median distance of the matched pairs, at most this.
        valid_rate_min: frames with a usable homography, at least this.
        calib_err_median_max_m: median calibration error, at most this.
        purity_median_min: median team purity over clips, at least this.
        gt_matched_max_gap: GT players matched may be this far below the standard
            group's on the same calibration path (0.03 is three points).
        pos_err_median_max_gap_m: the median position error may be this far above
            the standard group's.
    """

    gt_matched_min: float
    pos_err_median_max_m: float
    valid_rate_min: float
    calib_err_median_max_m: float
    purity_median_min: float
    gt_matched_max_gap: float
    pos_err_median_max_gap_m: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Expectation:
        return cls(**{k: float(v) for k, v in d.items()})


@dataclass(frozen=True)
class GuardConfig:
    """H1c: how a run with the loss guard is scored against the same run without it.

    A frame is judged with at least ``min_boxes`` GT boxes; its calibration error is
    the median over them through the unguarded homography.

    Attributes:
        baseline_detections: detections of the run without the guard.
        frames: per-frame table written by ``eval``.
        min_boxes: GT boxes a frame needs to be judged.
        wrong_m: a frame over this calibration error is wrong.
        failed_m: a frame over this one is failed.
        bad_rows_removed_min: pass rule, share of the pipeline player rows in failed
            frames that has to be gone, all clips.
        gt_matched_all_max_drop_heldout: pass rule, GT players matched over all GT
            rows may fall this far on the held-out group (0.015 is 1.5 points).
        gt_matched_all_max_drop_standard: the same on the standard group.
    """

    baseline_detections: Path
    frames: Path
    min_boxes: int
    wrong_m: float
    failed_m: float
    bad_rows_removed_min: float
    gt_matched_all_max_drop_heldout: float
    gt_matched_all_max_drop_standard: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> GuardConfig:
        rule = d["pass"]
        return cls(
            baseline_detections=Path(d["baseline_detections"]),
            frames=Path(d["frames"]),
            min_boxes=int(d["min_boxes"]),
            wrong_m=float(d["wrong_m"]),
            failed_m=float(d["failed_m"]),
            bad_rows_removed_min=float(rule["bad_rows_removed_min"]),
            gt_matched_all_max_drop_heldout=float(rule["gt_matched_all_max_drop_heldout"]),
            gt_matched_all_max_drop_standard=float(rule["gt_matched_all_max_drop_standard"]),
        )


@dataclass(frozen=True)
class TeamCheckConfig:
    """H1g: the lift next to the purity, and the pass rule of a team variant.

    A clip's lift is its purity minus the share of its larger GT side: what the
    clusters add over putting every player in one team.

    Attributes:
        lift_low: clips with a lift below this are counted.
        lift_low_max_clips: pass rule, most such clips over all clips with a purity.
        purity_median_min_heldout: pass rule, lowest purity median of the held-out group.
        purity_median_min_standard: the same for the standard group.
    """

    lift_low: float
    lift_low_max_clips: int
    purity_median_min_heldout: float
    purity_median_min_standard: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> TeamCheckConfig:
        rule = d["pass"]
        return cls(
            lift_low=float(d["lift_low"]),
            lift_low_max_clips=int(rule["lift_low_max_clips"]),
            purity_median_min_heldout=float(rule["purity_median_min_heldout"]),
            purity_median_min_standard=float(rule["purity_median_min_standard"]),
        )


@dataclass(frozen=True)
class ReferenceRun:
    """An earlier run on the standard clips, scored next to this one.

    Attributes:
        detections: its detections table.
        homographies: the homography cache it ran on.
    """

    detections: Path
    homographies: Path


@dataclass(frozen=True)
class HeldoutConfig:
    """The ``heldout`` and ``calibration`` sections of a held-out config.

    Paths are relative to the repo root.

    Attributes:
        actions: action classes of the held-out group; ``cohort.actions`` is the
            standard group.
        parts_dir: ``<parts_dir>/<clip_id>/`` holds one clip's tables.
        work_dir: staged frames and TVCalib's own output, per clip.
        cohort: table of the clips of the run, written by ``run``, read by ``eval``.
        gt_detections: GT players built from the labels on the first eval run.
        clips: per-clip numbers, written by ``eval``.
        gt_margin_m: GT rows up to this far outside the pitch are kept.
        reference_gt: the thesis GT table the built one has to reproduce.
        reference_run: the standard clips on cached homographies, None for none.
        match_gate_m: largest matched distance of a pipeline and a GT player.
        purity_min_matched: a clip's team purity counts only with at least this many
            matched players that have a GT side.
        purity_low: clips with a purity below this are counted.
        results_dir: directory of the per-run results tables.
        expect: what "holds" means for the held-out group.
        calibration: live TVCalib settings.
        guard: H1c scoring of the loss guard, None for a run without one.
        team: H1g lift numbers and pass rule of a team variant, None for none.
    """

    actions: tuple[str, ...]
    parts_dir: Path
    work_dir: Path
    cohort: Path
    gt_detections: Path
    clips: Path
    gt_margin_m: float
    reference_gt: Path
    reference_run: ReferenceRun | None
    match_gate_m: float
    purity_min_matched: int
    purity_low: float
    results_dir: Path
    expect: Expectation
    calibration: TVCalibRunConfig
    guard: GuardConfig | None
    team: TeamCheckConfig | None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], standard_actions: Sequence[str]) -> HeldoutConfig:
        h = d["heldout"]
        ref = h.get("reference_run")
        cfg = cls(
            actions=tuple(h["actions"]),
            parts_dir=Path(h["parts_dir"]),
            work_dir=Path(h["work_dir"]),
            cohort=Path(h["cohort"]),
            gt_detections=Path(h["gt_detections"]),
            clips=Path(h["clips"]),
            gt_margin_m=float(h["gt_margin_m"]),
            reference_gt=Path(h["reference_gt"]),
            reference_run=(
                None
                if ref is None
                else ReferenceRun(Path(ref["detections"]), Path(ref["homographies"]))
            ),
            match_gate_m=float(h["match_gate_m"]),
            purity_min_matched=int(h["purity_min_matched"]),
            purity_low=float(h["purity_low"]),
            results_dir=Path(h["results_dir"]),
            expect=Expectation.from_dict(h["expect"]),
            calibration=TVCalibRunConfig.from_dict(d["calibration"]),
            guard=GuardConfig.from_dict(h["guard"]) if h.get("guard") else None,
            team=TeamCheckConfig.from_dict(h["team"]) if h.get("team") else None,
        )
        both = sorted(set(cfg.actions) & set(standard_actions))
        if both:
            raise ValueError(f"heldout.actions repeats cohort.actions: {both}")
        if not cfg.actions:
            raise ValueError("heldout.actions is empty")
        return cfg

    def written(self) -> list[Path]:
        """Every path a run or an eval of this config writes."""
        guard = [] if self.guard is None else [self.guard.frames]
        return [
            self.parts_dir,
            self.work_dir,
            self.cohort,
            self.gt_detections,
            self.clips,
            *guard,
        ]


def write_part(part_dir: Path, run: ClipRun) -> None:
    """Write one clip's tables; an empty table gets no file. Replaces the directory."""
    shutil.rmtree(part_dir, ignore_errors=True)
    part_dir.mkdir(parents=True)
    for name in PART_TABLES:
        table: pd.DataFrame = getattr(run, name)
        if not table.empty:
            table.to_parquet(part_dir / f"{name}.parquet", engine="pyarrow", index=False)
    (part_dir / DONE_FILE).write_text(json.dumps({"skip_reason": run.skip_reason}))


def read_part(part_dir: Path) -> ClipRun | None:
    """A finished clip's tables, or None if the clip has not finished."""
    done = part_dir / DONE_FILE
    if not done.is_file():
        return None
    tables = {
        name: pd.read_parquet(path) if (path := part_dir / f"{name}.parquet").is_file() else None
        for name in PART_TABLES
    }
    return ClipRun(
        **{name: pd.DataFrame() if t is None else t for name, t in tables.items()},
        skip_reason=json.loads(done.read_text())["skip_reason"],
    )


def _stack(parts: Sequence[pd.DataFrame], columns: list[str] | None = None) -> pd.DataFrame:
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts, ignore_index=True)


def combine(runs: Sequence[tuple[str, ClipRun]]) -> PipelineRun:
    """The cohort tables from per-clip runs, as ``pipeline.run_pipeline`` builds them.

    Args:
        runs: ``(clip_id, run)`` in discovery order.
    """
    kept = [run for _, run in runs if run.skip_reason is None]
    pitch_control = _stack([r.pitch_control for r in kept])
    if not pitch_control.empty:
        pitch_control = pitch_control.sort_values(["split", "clip_id", "frame_idx"])
        pitch_control = pitch_control.reset_index(drop=True)
    return PipelineRun(
        detections=_stack([r.detections for r in kept]),
        ball=_stack([r.ball for r in kept], BALL_COLUMNS),
        pitch_control=pitch_control,
        skipped=[(c, r.skip_reason) for c, r in runs if r.skip_reason is not None],
        ball_track=_stack([r.ball_track for r in kept], BALL_TRACK_COLUMNS),
    )
