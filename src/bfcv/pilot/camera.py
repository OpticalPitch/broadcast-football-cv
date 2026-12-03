"""Video pixels to pitch metres for a review, and the checks on it (W4).

A club's camera is fitted to the marks the analyst clicked for the venue (roadmap B5);
a SoccerTrack v2 match uses the dataset's keypoints. The marks fit is checked by holding
each mark out once, fingerprinted so a report can tell its pre-labels were placed by
another calibration, and compared per set piece against the clicked frame for a camera
that moved since. Either calibration can be checked against the painted lines each half's
kick frames show (``bfcv.line_check``), which catches keypoints that fit one half's
panorama and not the other's.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from bfcv import line_check, soccertrack_calibration, soccertrack_positions
from bfcv.pilot import Log, PilotError, progress
from bfcv.soccertrack_calibration import DriftCheck
from bfcv.team_review import TeamReviewConfig

ToPitch = soccertrack_calibration.ToPitch


def review_arm(
    cfg: TeamReviewConfig,
    root: Path,
    workspace: Path,
    report: Path | None = None,
    log: Log = progress,
) -> ToPitch:
    """Video pixels to pitch metres for a ``team_review`` run: a club's camera from the
    marks the analyst clicked for the venue (roadmap B5), else the dataset's keypoints.
    ``root`` is ``VIDEO_LOCAL_DIR``; the clicks are read from the workspace.

    W4: with ``marks.check`` every mark is held out once; the errors go to ``report`` (a
    CSV) when given, and a fit over the check is refused.

    Raises:
        soccertrack_calibration.CalibrationRefused: over ``marks.check``.
    """
    match = root / cfg.match_dir
    if cfg.marks is not None:
        m = cfg.marks
        means = soccertrack_calibration.mark_means(pd.read_csv(workspace / m.clicks))
        start_cal = soccertrack_positions.load_released(
            root / m.start_intrinsics, root / m.start_homography
        )
        prior = "" if m.refit.prior is None else ", held toward the start camera"
        log(f"  calibration: {len(means)} clicked marks{prior}")
        if m.check is not None:
            rows = soccertrack_calibration.mark_check_rows(means, start_cal, m.refit, m.smoothing)
            if report is not None:
                report.parent.mkdir(parents=True, exist_ok=True)
                rows.to_csv(report, index=False)
            worst = rows.loc[rows["loo_m"].idxmax()]
            log(f"  calibration: marks held out {rows['loo_m'].median():.2f} m off in the "
                f"median, {worst['loo_m']:.2f} m at {worst['mark']}")  # fmt: skip
            soccertrack_calibration.check_marks(rows, m.check)
        return soccertrack_calibration.marks_fit(
            start_cal, means[["x_m", "y_m"]].to_numpy(float),
            means[["x_px", "y_px"]].to_numpy(float), m.refit, m.smoothing,
        )  # fmt: skip
    assert cfg.intrinsics and cfg.homography and cfg.keypoints
    return soccertrack_positions.calibration_arms(
        match / cfg.intrinsics, match / cfg.homography, match / cfg.keypoints, cfg.smoothing
    )["keypoints"]


def calibration_key(cfg: TeamReviewConfig, workspace: Path) -> str:
    """W4: a fingerprint of what the review's calibration is fitted from (the marks'
    settings and the clicks file's bytes, or the dataset files), so a report can tell
    that its pre-labels were placed by another calibration."""
    from bfcv.pilot_report import content_key

    if cfg.marks is not None:
        m = cfg.marks
        clicks = hashlib.sha256((workspace / m.clicks).read_bytes()).hexdigest()
        return content_key({"start": [m.start_intrinsics, m.start_homography],
                            "smoothing": m.smoothing, "refit": asdict(m.refit),
                            "clicks": clicks})  # fmt: skip
    return content_key({"intrinsics": cfg.intrinsics, "homography": cfg.homography,
                        "keypoints": cfg.keypoints, "smoothing": cfg.smoothing})  # fmt: skip


def check_placed_by(
    card: Mapping[str, Any], review: TeamReviewConfig, workspace: Path, log: Log = progress
) -> None:
    """W4: the review's run card against its calibration now. A card from before the
    fingerprint only gets a warning.

    Raises:
        PilotError: if the calibration changed since the pre-labels were placed.
    """
    placed_by = card.get("calibration")
    if placed_by is None:
        log(f"warning: {review.out_dir}/run.json does not say which calibration placed the "
            "pre-labels; if it changed since, run the review again")  # fmt: skip
    elif placed_by != calibration_key(review, workspace):
        raise PilotError(f"the calibration of {review.name} changed since its pre-labels were "
                         f"placed; run `bfcv run {review.name}` again")  # fmt: skip


def drift_reference(
    cfg: TeamReviewConfig, root: Path, workspace: Path
) -> tuple[np.ndarray, np.ndarray] | None:
    """W4: the frame the marks were clicked on and the marks' mean pixels, or None when
    the config checks no drift. The camera is fixed, so the reference frame is found by
    seeking (a frame or two off changes nothing).

    Raises:
        ValueError: if the clicks span several frames or the video lacks the frame.
    """
    if cfg.marks is None or cfg.marks.drift is None:
        return None
    clicks = pd.read_csv(workspace / cfg.marks.clicks)
    frames = clicks["frame"].unique()
    if len(frames) != 1:
        raise ValueError(f"{cfg.marks.clicks}: the drift check needs one clicked frame, "
                         f"got {sorted(frames)[:5]}")  # fmt: skip
    capture = cv2.VideoCapture(str(root / cfg.match_dir / cfg.marks.drift.reference_video))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frames[0]) - 1)
        ok, image = capture.read()
    finally:
        capture.release()
    if not ok:
        raise ValueError(f"no frame {frames[0]} in {cfg.marks.drift.reference_video}")
    means = soccertrack_calibration.mark_means(clicks)
    return image, means[["x_px", "y_px"]].to_numpy(float)


def frame_drift(
    reference: tuple[np.ndarray, np.ndarray], image: np.ndarray, arm: ToPitch, check: DriftCheck
) -> tuple[float, int]:
    """W4: how far (pitch metres, median) the marks of ``reference`` moved in ``image``,
    and how many were found; NaN when too few were."""
    ref_image, marks_px = reference
    shift, score = soccertrack_calibration.mark_shifts(
        ref_image, image, marks_px, check.patch_px, check.search_px
    )
    return soccertrack_calibration.drift_m(arm, marks_px, shift, score, check)


def drift_flags(
    half: str,
    pieces: Sequence[Any],
    drift: Mapping[tuple[str, int], tuple[float, int]],
    check: DriftCheck | None,
) -> list[str]:
    """W4: ``"<set piece> <drift> m"`` for each checked set piece whose camera moved more
    than ``check.max_m`` or whose drift is unknown (NaN)."""
    if check is None:
        return []
    return [f"{sp.set_piece} {drift[half, sp.frame][0]:.2f} m" for sp in pieces
            if (half, sp.frame) in drift
            and not drift[half, sp.frame][0] <= check.max_m]  # fmt: skip


# Painted lines ----------------------------------------------------------------------------

LINE_CHECK_FILE = "line_check.json"


def kick_frame_lines(
    images: Iterable[np.ndarray], arm: ToPitch, check: line_check.LineCheck
) -> dict[str, float]:
    """How far (metres) each painted line of a half's kick frames ``images`` sits from
    where ``arm`` puts it (``line_check.line_offsets``); empty without a frame."""
    samples = line_check.line_samples()
    lookup, rows = None, []
    for image in images:
        if lookup is None:  # one camera per half: the frames share their size
            lookup = line_check.video_lookup(arm, image.shape)
        rows.append(line_check.frame_offsets(image, lookup, samples))
    if not rows:
        return {}
    return line_check.line_offsets(np.array(rows), samples, check.min_stretches)


def line_card(
    cfg: TeamReviewConfig, workspace: Path, halves: Mapping[str, Mapping[str, float]]
) -> dict[str, Any]:
    """The contents of ``line_check.json``: per half each line's offset (None where not
    judged), the worst, and the lines over ``max_m``; with the calibration's
    fingerprint, so a report can tell the check was made on another calibration."""
    check = cfg.line_check or line_check.LineCheck()

    def finite(v: float) -> float | None:
        return round(float(v), 2) if np.isfinite(v) else None

    return {
        "calibration": calibration_key(cfg, workspace),
        "max_m": check.max_m,
        "min_stretches": check.min_stretches,
        "halves": {
            half: {
                "lines": {k: finite(v) for k, v in lines.items()},
                "worst_m": finite(line_check.worst_m(lines)),
                "flagged": line_check.line_flags(lines, check),
            }
            for half, lines in halves.items()
        },
    }


def log_lines(half: str, lines: Mapping[str, float], check: line_check.LineCheck, log: Log) -> None:
    """One line per half: the worst painted line, or the lines over ``check.max_m``."""
    if flagged := line_check.line_flags(lines, check):
        log(f"  {half}: the calibration misses the painted lines: {', '.join(flagged)} "
            f"(over {check.max_m:g} m); positions there are off by about as much")  # fmt: skip
    elif np.isfinite(worst := line_check.worst_m(lines)):
        log(f"  {half}: painted lines within {worst:.1f} m of the calibration")
    else:
        log(f"  {half}: too few painted lines found to check the calibration")


def check_saved_lines(
    cfg: TeamReviewConfig, root: Path, workspace: Path, log: Log = progress
) -> dict[str, Any]:
    """``bfcv lines``: the painted-line check over the kick frames a run saved
    (``frames/``), without the config's ``line_check`` with the default settings; written
    to ``line_check.json`` beside them.

    Raises:
        PilotError: if no kick frame was saved, or the calibration is refused.
    """
    check = cfg.line_check or line_check.LineCheck()
    frames = workspace / cfg.out_dir / "frames"
    try:
        arm = review_arm(cfg, root, workspace, log=log)
    except ValueError as e:
        raise PilotError(str(e)) from e
    halves = {}
    for half in cfg.halves:
        paths = sorted(frames.glob(f"{half.name}_*.jpg"))
        if paths:
            halves[half.name] = kick_frame_lines((cv2.imread(str(p)) for p in paths), arm, check)
            log_lines(half.name, halves[half.name], check, log)
    if not halves:
        raise PilotError(f"no kick frames in {cfg.out_dir}/frames; run {cfg.name} first")
    card = line_card(cfg, workspace, halves)
    (workspace / cfg.out_dir / LINE_CHECK_FILE).write_text(json.dumps(card, indent=2))
    return card


def saved_line_worst(
    cfg: TeamReviewConfig, workspace: Path, log: Log = progress
) -> dict[str, float]:
    """Per half the worst painted line of the review's ``line_check.json``; empty without
    one, or (with a warning) when it was made on another calibration."""
    path = workspace / cfg.out_dir / LINE_CHECK_FILE
    if not path.is_file():
        return {}
    card = json.loads(path.read_text())
    if card.get("calibration") != calibration_key(cfg, workspace):
        log(f"warning: {cfg.out_dir}/{LINE_CHECK_FILE} was made on another calibration; "
            f"run `bfcv lines {cfg.name}` again")  # fmt: skip
        return {}
    for half, h in card["halves"].items():
        if h["flagged"]:
            log(f"warning: {half}: the calibration misses the painted lines "
                f"({', '.join(h['flagged'])}); its positions are unreliable there")  # fmt: skip
    return {half: np.nan if h["worst_m"] is None else float(h["worst_m"])
            for half, h in card["halves"].items()}  # fmt: skip
