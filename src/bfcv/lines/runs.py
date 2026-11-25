"""``bfcv run`` and ``bfcv eval`` of a ``line_calib`` config (L1 calibration round).

Kept out of ``bfcv.cli`` so the run can be driven with fakes in tests: the segmenter
loader, TVCalib's live run and the optimiser call are passed in.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv.calibration import CACHE_COLUMNS, calibrate, calibrate_points, staged_name
from bfcv.determinism import set_deterministic
from bfcv.eval.heldout import GT_COLUMNS, gt_players
from bfcv.eval.results import Revision, results_table, write_results
from bfcv.interfaces import LineSegmenter
from bfcv.io import ClipInfo, load_frame, load_labels
from bfcv.lines.extract import extract_points
from bfcv.lines.round import (
    ALL,
    ArmConfig,
    LineCalibConfig,
    apply_rule,
    class_agreement,
    frame_errors,
    groups,
    read_masks,
    summarise,
    write_masks,
)

SegmenterLoader = Callable[[ArmConfig], LineSegmenter]


def _frames(clip: ClipInfo, max_frame: int) -> tuple[list[int], list[np.ndarray]]:
    idx, images = [], []
    for f in range(1, max_frame + 1):
        image = load_frame(clip.clip_path, f)
        if image is not None:
            idx.append(f)
            images.append(image)
    return idx, images


def run_arm_clip(
    cfg: LineCalibConfig,
    arm: ArmConfig,
    clip: ClipInfo,
    segmenter: LineSegmenter | None,
    tvcalib: Path,
    repo_root: Path,
    live: Callable[..., pd.DataFrame] = calibrate,
    optim: Callable[..., pd.DataFrame] = calibrate_points,
) -> pd.DataFrame:
    """Cache rows of one clip under one arm (empty for a masks-only arm)."""
    work = repo_root / cfg.arm_dir(arm.name) / "work" / clip.clip_id
    first = load_frame(clip.clip_path, 1)
    if first is None:
        raise RuntimeError("frame 1 is missing")
    size = (first.shape[1], first.shape[0])
    if arm.segmenter is None:
        return live(clip, size, tvcalib, work, cfg.calibration)
    assert segmenter is not None
    idx, images = _frames(clip, cfg.calibration.max_frame)
    masks = segmenter.segment(images)
    write_masks(repo_root / cfg.arm_dir(arm.name) / "masks" / f"{clip.clip_id}.npz", idx, masks)
    if not arm.calibrate:
        return pd.DataFrame(columns=CACHE_COLUMNS)
    points = {
        staged_name(clip, f): extract_points(m, cfg.extraction)
        for f, m in zip(idx, masks, strict=True)
    }
    return optim(points, size, tvcalib, work, cfg.calibration)


def run_line_calib(
    cfg: LineCalibConfig,
    clips: list[ClipInfo],
    load_segmenter: SegmenterLoader,
    tvcalib: Path,
    repo_root: Path,
    live: Callable[..., pd.DataFrame] = calibrate,
    optim: Callable[..., pd.DataFrame] = calibrate_points,
) -> int:
    """Every arm on every clip, one clip at a time; a written part is not run again."""
    cohort = pd.DataFrame(
        [(c.split, c.clip_id, c.action_class) for c in clips],
        columns=["split", "clip_id", "action_class"],
    )
    (repo_root / cfg.out_dir).mkdir(parents=True, exist_ok=True)
    cohort.to_parquet(repo_root / cfg.out_dir / "cohort.parquet", index=False)
    failed = []
    for arm in cfg.arms:
        parts_dir = repo_root / cfg.arm_dir(arm.name) / "parts"
        segmenter = None
        print(f"arm {arm.name}", flush=True)
        for i, clip in enumerate(clips):
            part = parts_dir / f"{clip.clip_id}.parquet"
            if part.is_file():
                continue
            if arm.segmenter is not None and segmenter is None:
                segmenter = load_segmenter(arm)
            set_deterministic(cfg.seed)
            try:
                rows = run_arm_clip(cfg, arm, clip, segmenter, tvcalib, repo_root, live, optim)
            except Exception as e:  # one clip must not end a run of hours
                print(f"  [{i + 1}] {clip.clip_id}: failed: {e!r}", file=sys.stderr)
                failed.append((arm.name, clip.clip_id))
                continue
            part.parent.mkdir(parents=True, exist_ok=True)
            rows[CACHE_COLUMNS].to_parquet(part, index=False)
            print(f"  [{i + 1}/{len(clips)}] {clip.clip_id}: {len(rows)} frames", flush=True)
        if arm.calibrate:
            parts = [pd.read_parquet(p) for p in sorted(parts_dir.glob("*.parquet"))]
            parts = [p for p in parts if not p.empty]
            table = (
                pd.concat(parts, ignore_index=True)
                if parts
                else pd.DataFrame(columns=CACHE_COLUMNS)
            )
            out = repo_root / cfg.arm_dir(arm.name) / "homographies.parquet"
            table.to_parquet(out, index=False)
            print(f"wrote: {out} ({len(table)} frames)")
    if failed:
        print(
            f"bfcv run: {len(failed)} clip runs failed; run again to retry: "
            + ", ".join(f"{a}/{c}" for a, c in failed),
            file=sys.stderr,
        )
        return 1
    return 0


def gt_table(
    cfg: LineCalibConfig, cohort: pd.DataFrame, gsr: Path, repo_root: Path
) -> pd.DataFrame:
    """GT players of frames ``1..max_frame`` of the cohort, built once into ``out_dir``."""
    path = repo_root / cfg.out_dir / "gt_players.parquet"
    if path.is_file():
        return pd.read_parquet(path)
    parts = [
        gt_players(
            load_labels(gsr / split / clip_id),
            ClipInfo(split, clip_id, gsr / split / clip_id, action, 0),
            cfg.calibration.max_frame,
            cfg.gt_margin_m,
        )
        for split, clip_id, action in cohort.itertuples(index=False, name=None)
    ]
    gt = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=GT_COLUMNS)
    gt.to_parquet(path, index=False)
    return gt


def _fmt(s: Mapping[str, float]) -> str:
    if not s.get("n_frames"):
        return "no frames"
    return (
        f"{int(s['n_frames'])} frames / {int(s['n_clips'])} clips, median {s['median_m']:.2f} m, "
        f"p90 {s['p90_m']:.2f} m, wrong {100 * s['wrong_share']:.1f}%, "
        f"failed {100 * s['failed_share']:.1f}%, clip median {s['clip_median_median_m']:.2f} m "
        f"(p90 {s['clip_median_p90_m']:.2f} m, {int(s['clips_median_over_wrong'])} over wrong)"
    )


def eval_line_calib(
    cfg: LineCalibConfig, gsr: Path, repo_root: Path, revision: Revision
) -> tuple[int, list[dict[str, Any]]]:
    """Score every calibrating arm; print the groups, the agreement and the pass rule."""
    cohort = pd.read_parquet(repo_root / cfg.out_dir / "cohort.parquet")
    gt = gt_table(cfg, cohort, gsr, repo_root)
    rows: list[dict[str, Any]] = []
    pooled: dict[str, dict[str, float]] = {}
    print(f"config {cfg.name}  commit {revision.commit[:12]}  clips {len(cohort)}")
    for arm in cfg.arms:
        if not arm.calibrate:
            continue
        path = repo_root / cfg.arm_dir(arm.name) / "homographies.parquet"
        if not path.is_file():
            print(f"bfcv eval: {path} missing; run first", file=sys.stderr)
            return 1, rows
        frames = frame_errors(gt, pd.read_parquet(path), cohort, cfg.frames)
        frames.to_parquet(repo_root / cfg.arm_dir(arm.name) / "frame_errors.parquet", index=False)
        print(f"== arm {arm.name}")
        for group, part in groups(frames, cfg.standard_actions).items():
            s = summarise(part, cfg.frames)
            if group == ALL:
                pooled[arm.name] = s
            print(f"  {group:<18} {_fmt(s)}")
            rows += [
                {"check": "line_calib", "variant": f"{arm.name}/{group}", "metric": k, "value": v}
                for k, v in s.items()
            ]
    if cfg.agreement is not None:
        a, b = cfg.agreement
        dir_a = repo_root / cfg.arm_dir(a) / "masks"
        dir_b = repo_root / cfg.arm_dir(b) / "masks"
        pairs = []
        for path in sorted(dir_a.glob("*.npz")):
            if (dir_b / path.name).is_file():
                fa, ma = read_masks(path)
                fb, mb = read_masks(dir_b / path.name)
                common = np.intersect1d(fa, fb)
                pairs += [(ma[np.searchsorted(fa, f)], mb[np.searchsorted(fb, f)]) for f in common]
        iou = class_agreement(pairs)
        print(f"== class agreement {a} against {b} (IoU, {len(pairs)} frames)")
        for name, v in iou.items():
            print(f"  {name:<26} {'none' if np.isnan(v) else f'{v:.2f}'}")
            rows.append(
                {"check": "line_agreement", "variant": f"{a}/{b}", "metric": name, "value": v}
            )
    if cfg.pass_rule is not None:
        rule = cfg.pass_rule
        result = apply_rule(pooled[rule.arm], pooled[rule.reference], rule)
        verdict = "met" if result.passed else "NOT met"
        print(
            f"pass rule: {rule.arm} against {rule.reference}: median "
            f"{result.median_gap_m:+.3f} m (<= {rule.median_max_gap_m:.3f}: "
            f"{'yes' if result.median_ok else 'no'}), failed "
            f"{100 * result.failed_gap:+.2f} points (<= {100 * rule.failed_max_gap:.2f}: "
            f"{'yes' if result.failed_ok else 'no'}) -> {verdict}"
        )
        rows += [
            {
                "check": "pass_rule",
                "variant": rule.arm,
                "metric": "median_gap_m",
                "value": result.median_gap_m,
            },
            {
                "check": "pass_rule",
                "variant": rule.arm,
                "metric": "failed_gap",
                "value": result.failed_gap,
            },
            {
                "check": "pass_rule",
                "variant": rule.arm,
                "metric": "passed",
                "value": float(result.passed),
            },
        ]
    df = results_table(rows, cfg.name, revision)
    out = write_results(df, repo_root / cfg.results_dir, cfg.name, revision)
    print(f"wrote: {out}")
    return 0, rows
