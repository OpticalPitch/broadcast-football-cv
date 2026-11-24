"""Live calibration arms and their scores (L1 calibration round, Project 1 plan).

A config with a top-level ``line_calib`` section calibrates frames ``1..max_frame`` of
every labelled clip of its action classes once per arm, one clip at a time and
resumable, and scores each arm as H1 and H1b did: a frame's calibration error is the
median over its ground-truth boxes of the distance between the box's bottom middle
projected by the arm's homography and its ground-truth pitch position, for frames with
at least ``frames.min_boxes`` boxes; a frame is wrong over ``wrong_m`` and failed over
``failed_m``. A frame without a usable homography counts as failed (its error is
infinite), so an arm cannot leave out the frames it gets wrong.

Arms:

- ``segmenter: tvcalib``: TVCalib's ``run_inference.py`` as every live run so far
  (``train_59.pt`` with the ``sn_segmentation`` extraction), the reference.
- ``segmenter: {checkpoint, sha256, ...}``: a DeepLabV3 checkpoint run by bfcv
  (``bfcv.lines.segmenter``), the own extraction (``bfcv.lines.extract``) and TVCalib's
  optimiser alone (``tools/tvcalib_optim.py``). With ``calibrate: false`` only the masks
  are written, for the per-class agreement of two segmenters.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv.calibration import TVCalibRunConfig, image_to_pitch
from bfcv.eval.heldout import calibration_error
from bfcv.lines.extract import ExtractConfig
from bfcv.lines.pitch import LINE_CLASSES

TVCALIB = "tvcalib"
ROOTS = ("repo", "tvcalib")
STANDARD, HELDOUT, ALL = "standard", "heldout", "all"
_H_COLUMNS = ["h00", "h01", "h02", "h10", "h11", "h12", "h20", "h21", "h22"]


@dataclass(frozen=True)
class SegmenterRef:
    """A local, pinned segmenter checkpoint.

    Attributes:
        path: the file, relative to ``root``.
        sha256: its checksum, checked before it is read.
        root: ``repo`` (this repository) or ``tvcalib`` (``TVCALIB_DIR``).
        trusted_pickle: unpickle in full; only TVCalib's ``train_59.pt`` needs it.
    """

    path: Path
    sha256: str
    root: str = "repo"
    trusted_pickle: bool = False

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SegmenterRef:
        ref = cls(
            path=Path(d["checkpoint"]),
            sha256=str(d["sha256"]),
            root=str(d.get("root", "repo")),
            trusted_pickle=bool(d.get("trusted_pickle", False)),
        )
        if ref.root not in ROOTS:
            raise ValueError(f"line_calib: segmenter root must be one of {ROOTS}, got {ref.root}")
        return ref


@dataclass(frozen=True)
class ArmConfig:
    """One way of calibrating; ``segmenter`` None is TVCalib's own run."""

    name: str
    segmenter: SegmenterRef | None
    calibrate: bool = True

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> ArmConfig:
        seg = d["segmenter"]
        if seg == TVCALIB:
            if not d.get("calibrate", True):
                raise ValueError(f"line_calib: arm {name} runs TVCalib, so it calibrates")
            return cls(name, None, True)
        return cls(name, SegmenterRef.from_dict(seg), bool(d.get("calibrate", True)))


@dataclass(frozen=True)
class FrameRule:
    min_boxes: int = 4
    wrong_m: float = 2.0
    failed_m: float = 5.0


@dataclass(frozen=True)
class PassRule:
    """``arm`` against ``reference``, pooled over every scored frame."""

    arm: str
    reference: str
    median_max_gap_m: float
    failed_max_gap: float


@dataclass(frozen=True)
class LineCalibConfig:
    name: str
    seed: int
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    standard_actions: tuple[str, ...]
    calibration: TVCalibRunConfig
    extraction: ExtractConfig
    segmenter_device: str
    segmenter_batch_size: int
    arms: tuple[ArmConfig, ...]
    out_dir: Path
    gt_margin_m: float
    frames: FrameRule
    pass_rule: PassRule | None
    agreement: tuple[str, str] | None
    results_dir: Path

    @classmethod
    def from_dict(cls, name: str, raw: Mapping[str, Any]) -> LineCalibConfig:
        d = raw["line_calib"]
        arms = tuple(ArmConfig.from_dict(k, v) for k, v in d["arms"].items())
        names = {a.name for a in arms}
        rule = None
        if d.get("pass_rule") is not None:
            r = d["pass_rule"]
            rule = PassRule(
                str(r["arm"]),
                str(r["reference"]),
                float(r["median_max_gap_m"]),
                float(r["failed_max_gap"]),
            )
            for arm in (rule.arm, rule.reference):
                if arm not in names:
                    raise ValueError(f"line_calib: pass_rule names an unknown arm {arm}")
        agreement = None
        if d.get("agreement") is not None:
            agreement = (str(d["agreement"][0]), str(d["agreement"][1]))
            for arm in agreement:
                match = [a for a in arms if a.name == arm]
                if not match or match[0].segmenter is None:
                    raise ValueError(f"line_calib: agreement needs two bfcv arms, not {arm}")
        cfg = cls(
            name=name,
            seed=int(raw["seed"]),
            splits=tuple(d["splits"]),
            actions=tuple(d["actions"]),
            standard_actions=tuple(d["standard_actions"]),
            calibration=TVCalibRunConfig.from_dict(d["calibration"]),
            extraction=ExtractConfig(**d.get("extraction", {})),
            segmenter_device=str(d.get("segmenter_device", "cpu")),
            segmenter_batch_size=int(d.get("segmenter_batch_size", 8)),
            arms=arms,
            out_dir=Path(d["out_dir"]),
            gt_margin_m=float(d["gt_margin_m"]),
            frames=FrameRule(**d.get("frames", {})),
            pass_rule=rule,
            agreement=agreement,
            results_dir=Path(d.get("results_dir", "outputs/eval")),
        )
        if len(names) != len(arms):
            raise ValueError("line_calib: arm names must be unique")
        return cfg

    def arm_dir(self, arm: str) -> Path:
        return self.out_dir / arm


def frame_errors(
    gt: pd.DataFrame,
    homographies: pd.DataFrame,
    clips: pd.DataFrame,
    rule: FrameRule,
) -> pd.DataFrame:
    """One row per scored frame of one arm.

    Args:
        gt: ``bfcv.eval.heldout.gt_players`` rows of the clips.
        homographies: the arm's cache rows (``CACHE_COLUMNS``).
        clips: ``split, clip_id, action_class`` per clip.
        rule: the frame rule.

    Returns:
        ``split, clip_id, action_class, frame_idx, n_boxes, err_m`` for every frame
        with at least ``rule.min_boxes`` boxes; ``err_m`` is inf without a usable
        homography.
    """
    by_clip: dict[str, dict[int, np.ndarray]] = {}
    for row in homographies.itertuples(index=False):
        H = image_to_pitch(np.array([getattr(row, c) for c in _H_COLUMNS]).reshape(3, 3))
        if H is not None:
            by_clip.setdefault(str(row.clip_id), {})[int(row.frame_idx)] = H
    boxed = gt[gt["foot_x_px"].notna()]
    err = boxed[["clip_id", "frame_idx"]].assign(err_m=calibration_error(boxed, by_clip))
    err["err_m"] = err["err_m"].fillna(np.inf)
    per_frame = (
        err.groupby(["clip_id", "frame_idx"])["err_m"]
        .agg(err_m="median", n_boxes="size")
        .reset_index()
    )
    per_frame = per_frame[per_frame["n_boxes"] >= rule.min_boxes]
    out = clips[["split", "clip_id", "action_class"]].merge(per_frame, on="clip_id")
    return out[["split", "clip_id", "action_class", "frame_idx", "n_boxes", "err_m"]]


def summarise(frames: pd.DataFrame, rule: FrameRule) -> dict[str, float]:
    """Pooled numbers of one group of frames."""
    err = frames["err_m"].to_numpy(np.float64)
    if len(err) == 0:
        return {"n_frames": 0.0}
    clip_median = frames.groupby("clip_id")["err_m"].median().to_numpy(np.float64)
    return {
        "n_frames": float(len(err)),
        "n_clips": float(len(clip_median)),
        "median_m": float(np.median(err)),
        "p90_m": float(np.quantile(err, 0.9, method="lower")),
        "wrong_share": float((err > rule.wrong_m).mean()),
        "failed_share": float((err > rule.failed_m).mean()),
        "clip_median_median_m": float(np.median(clip_median)),
        "clip_median_p90_m": float(np.quantile(clip_median, 0.9, method="lower")),
        "clips_median_over_wrong": float((clip_median > rule.wrong_m).sum()),
    }


def groups(frames: pd.DataFrame, standard_actions: Iterable[str]) -> dict[str, pd.DataFrame]:
    """All frames, the standard and the held-out group, and each action class."""
    standard = frames["action_class"].isin(set(standard_actions))
    out = {ALL: frames, STANDARD: frames[standard], HELDOUT: frames[~standard]}
    for action in sorted(frames["action_class"].unique()):
        out[action] = frames[frames["action_class"] == action]
    return out


@dataclass(frozen=True)
class RuleResult:
    median_gap_m: float
    failed_gap: float
    median_ok: bool
    failed_ok: bool

    @property
    def passed(self) -> bool:
        return self.median_ok and self.failed_ok


def apply_rule(
    arm: Mapping[str, float], reference: Mapping[str, float], rule: PassRule
) -> RuleResult:
    """The pass rule on the pooled numbers of two arms."""
    median_gap = arm["median_m"] - reference["median_m"]
    failed_gap = arm["failed_share"] - reference["failed_share"]
    return RuleResult(
        median_gap,
        failed_gap,
        median_gap <= rule.median_max_gap_m,
        failed_gap <= rule.failed_max_gap,
    )


def class_agreement(pairs: Iterable[tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """Per-class IoU of two segmenters' masks, pooled over every pixel of every pair;
    NaN for a class neither predicts."""
    inter = np.zeros(len(LINE_CLASSES) + 1)
    union = np.zeros(len(LINE_CLASSES) + 1)
    for a, b in pairs:
        for k in range(1, len(LINE_CLASSES) + 1):
            ia, ib = a == k, b == k
            inter[k] += np.logical_and(ia, ib).sum()
            union[k] += np.logical_or(ia, ib).sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = inter / union
    return {name: float(iou[k + 1]) for k, name in enumerate(LINE_CLASSES)}


def write_masks(path: Path, frame_idx: Sequence[int], masks: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, frame_idx=np.asarray(frame_idx, np.int64), masks=masks)


def read_masks(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as f:
        return f["frame_idx"], f["masks"]
