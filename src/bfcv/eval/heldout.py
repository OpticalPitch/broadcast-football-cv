"""H1 eval: detection, position error, calibration and team purity per clip group.

Scored on the frames of the pitch control window against GT players built from the
label files. Every number comes from three per-clip pieces: the Hungarian pairs of
pipeline and GT players (``bfcv.eval.matching``), the homographies the run used, and
the GT rows themselves.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from bfcv.calibration import (
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    TVCalibCache,
    on_pitch,
    project_points,
    valid_by_frame,
)
from bfcv.eval.matching import FRAME_KEYS, match_players
from bfcv.heldout import HELDOUT, STANDARD, Expectation, GuardConfig, TeamCheckConfig
from bfcv.io import ClipInfo, frame_image_ids
from bfcv.touch.gt_boxes import PLAYER_CATEGORIES

CLIP_KEYS = ["split", "clip_id"]
# The columns of the thesis ``detections_gt_full.parquet``.
REFERENCE_COLUMNS = [
    "split",
    "clip_id",
    "action_class",
    "frame_idx",
    "x_m",
    "y_m",
    "team",
    "role",
    "track_id",
]
# Plus the bottom middle of the image box in pixels, NaN without a box.
GT_COLUMNS = [*REFERENCE_COLUMNS, "foot_x_px", "foot_y_px"]
# Per-clip numbers whose median and worst tenth over clips are reported, and the
# quantile that is the worst tenth: low for rates, high for errors.
CLIP_STATS = {
    "gt_matched_all": 0.1,
    "pipe_matched": 0.1,
    "valid_rate": 0.1,
    "pos_err_median_m": 0.9,
    "calib_err_median_m": 0.9,
    "purity": 0.1,
}

_GT_DTYPES = {
    "frame_idx": "int64",
    "x_m": "float64",
    "y_m": "float64",
    "track_id": "int64",
    "foot_x_px": "float64",
    "foot_y_px": "float64",
}
# H1c: what a frame is by its calibration error without the guard.
GUARD_KINDS = ("failed", "wrong", "ok", "unjudged")

Row = dict[str, object]


def gt_players(
    labels: Mapping[str, Any], clip: ClipInfo, max_frame: int, margin_m: float
) -> pd.DataFrame:
    """GT players and goalkeepers of frames ``1..max_frame``, on or near the pitch.

    The position is the label's ``bbox_pitch`` bottom middle, moved from the centre
    spot to the corner origin: the rule of the thesis ``detections_gt_full.parquet``.

    Args:
        labels: the clip's ``Labels-GameState.json``.
        clip: the clip, for the key columns.
        max_frame: last frame kept.
        margin_m: rows up to this far outside the pitch are kept (the thesis table: 2 m).

    Returns:
        ``GT_COLUMNS`` in label order; ``track_id`` is -1 without one.
    """
    frame_of = {img: f for f, img in frame_image_ids(labels).items() if img is not None}
    rows = []
    for a in labels["annotations"]:
        frame = frame_of.get(a.get("image_id"))
        pitch = a.get("bbox_pitch")
        if a.get("category_id") not in PLAYER_CATEGORIES or not pitch or frame is None:
            continue
        if frame > max_frame:
            continue
        x_m = pitch["x_bottom_middle"] + PITCH_LENGTH_M / 2
        y_m = pitch["y_bottom_middle"] + PITCH_WIDTH_M / 2
        if not on_pitch(x_m, y_m, margin_m):
            continue
        box = a.get("bbox_image") or {}
        attributes = a.get("attributes") or {}
        track_id = a.get("track_id")
        rows.append(
            {
                "split": clip.split,
                "clip_id": clip.clip_id,
                "action_class": clip.action_class,
                "frame_idx": frame,
                "x_m": x_m,
                "y_m": y_m,
                "team": attributes.get("team"),
                "role": attributes.get("role"),
                "track_id": -1 if track_id is None else int(track_id),
                "foot_x_px": float(box["x_center"]) if box else float("nan"),
                "foot_y_px": float(box["y"] + box["h"]) if box else float("nan"),
            }
        )
    # Typed also when the clip has no row, so stacked clips keep their dtypes.
    return pd.DataFrame(rows, columns=GT_COLUMNS).astype(_GT_DTYPES)


def check_reference(gt: pd.DataFrame, reference: pd.DataFrame) -> int:
    """Check that the built GT reproduces the thesis table on the clips both have.

    Positions are compared exactly.

    Returns:
        The number of clips compared.

    Raises:
        ValueError: the tables differ on a shared clip.
    """
    shared = sorted(set(gt["clip_id"]) & set(reference["clip_id"]))
    order = ["split", "clip_id", "frame_idx", "track_id", "x_m", "y_m"]

    def canonical(table: pd.DataFrame) -> pd.DataFrame:
        table = table[table["clip_id"].isin(shared)][REFERENCE_COLUMNS]
        return table.sort_values(order).reset_index(drop=True)

    try:
        pd.testing.assert_frame_equal(
            canonical(gt), canonical(reference), check_exact=True, check_dtype=False
        )
    except AssertionError as e:
        raise ValueError(f"GT built from the labels differs from the reference table: {e}") from e
    return len(shared)


def team_purity(detections: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Per clip, how well the pipeline's team clusters follow the GT sides.

    Over the matched players with a GT side, each cluster counts for its majority
    side: purity is the rows on their cluster's majority side over all rows. Two
    clusters give at least 0.5.

    Args:
        detections: the table ``matches`` was built from.
        matches: ``match_players`` output.

    Returns:
        ``split, clip_id, purity, n_purity`` (rows counted) and ``lift`` (purity
        minus the share of the larger GT side: what the clusters add over one team
        for all), one row per clip with such a row.
    """
    m = matches[matches["gt_side"] >= 0]
    cluster = detections.reset_index(drop=True).loc[m["det_row"], "team_kmeans"].to_numpy()
    counts = m.assign(cluster=cluster).groupby([*CLIP_KEYS, "cluster", "gt_side"]).size()
    majority = counts.groupby(level=[0, 1, 2]).max().groupby(level=[0, 1]).sum()
    total = counts.groupby(level=[0, 1]).sum()
    larger_side = counts.groupby(level=[0, 1, 3]).sum().groupby(level=[0, 1]).max()
    purity = majority / total
    out = pd.DataFrame(
        {"purity": purity, "n_purity": total, "lift": purity - larger_side / total}
    ).reset_index()
    return out.astype({"purity": "float64", "n_purity": "int64", "lift": "float64"})


def calibration_frames(clip_ids: Iterable[str], calibrator: TVCalibCache, n_frames: int) -> dict:
    """``clip_id -> {frame_idx: H}`` (image pixels to pitch metres) for the usable
    homographies of frames ``1..n_frames``; a clip the calibrator lacks has none."""
    out = {}
    for clip_id in clip_ids:
        try:
            by_frame = valid_by_frame(calibrator.homographies(clip_id))
        except KeyError:
            by_frame = {}
        out[clip_id] = {f: H for f, H in by_frame.items() if 1 <= f <= n_frames}
    return out


def calibration_error(gt: pd.DataFrame, homographies: Mapping[str, Mapping[int, Any]]) -> pd.Series:
    """Distance in metres of every GT box's projected bottom middle to its GT position.

    The detector is left out: the image point is the label's.

    Returns:
        One value per row of ``gt`` (same index), NaN without a box or a homography.
    """
    err = pd.Series(np.nan, index=gt.index, dtype="float64")
    boxed = gt[gt["foot_x_px"].notna()]
    for (clip_id, frame_idx), g in boxed.groupby(["clip_id", "frame_idx"]):
        H = homographies.get(clip_id, {}).get(int(frame_idx))
        if H is None:
            continue
        projected = project_points(H, g[["foot_x_px", "foot_y_px"]].to_numpy(dtype=np.float64))
        err.loc[g.index] = np.linalg.norm(projected - g[["x_m", "y_m"]].to_numpy(), axis=1)
    return err


@dataclass(frozen=True)
class Scores:
    """The pieces every summary is built from.

    Attributes:
        clips: one row per clip: ``split, clip_id, action_class``, the counts
            ``n_gt`` (GT rows), ``n_gt_seen`` (GT rows in frames that have pipeline
            players), ``n_pipe`` (pipeline player rows), ``n_matched``,
            ``valid_frames`` of ``n_frames``, ``n_purity``, and the per-clip numbers
            of ``CLIP_STATS`` and ``lift`` (NaN where a clip has none).
        pair_m: ``split, clip_id, dist_m`` of every matched pair.
        calib_m: ``split, clip_id, err_m`` of every GT box under a homography.
    """

    clips: pd.DataFrame
    pair_m: pd.DataFrame
    calib_m: pd.DataFrame


def score(
    cohort: pd.DataFrame,
    detections: pd.DataFrame,
    gt: pd.DataFrame,
    calibrator: TVCalibCache,
    n_frames: int,
    gate_m: float,
    purity_min_matched: int,
) -> Scores:
    """Score a run on the clips of ``cohort``.

    Args:
        cohort: ``split, clip_id, action_class`` per clip.
        detections: the pipeline's detections table.
        gt: ``gt_players`` rows of the cohort.
        calibrator: the homographies the run used.
        n_frames: frames per clip that were to be calibrated (the pitch control window).
        gate_m: largest matched distance in metres.
        purity_min_matched: a clip's purity is NaN with fewer rows than this.
    """
    clip_ids = set(cohort["clip_id"])
    detections = detections[detections["clip_id"].isin(clip_ids)].reset_index(drop=True)
    gt = gt[gt["clip_id"].isin(clip_ids)].reset_index(drop=True)
    players = detections[~detections["is_referee"].astype(bool)]
    matches = match_players(detections, gt, gate_m)
    homographies = calibration_frames(cohort["clip_id"], calibrator, n_frames)
    calib = gt[CLIP_KEYS].assign(err_m=calibration_error(gt, homographies)).dropna()

    def per_clip(table: pd.DataFrame) -> pd.Series:
        return table.groupby(CLIP_KEYS).size()

    seen = gt.merge(players[FRAME_KEYS].drop_duplicates(), on=FRAME_KEYS, how="inner")
    clips = cohort[[*CLIP_KEYS, "action_class"]].set_index(CLIP_KEYS)
    for name, counts in [
        ("n_gt", per_clip(gt)),
        ("n_gt_seen", per_clip(seen)),
        ("n_pipe", per_clip(players)),
        ("n_matched", per_clip(matches)),
    ]:
        clips[name] = counts.reindex(clips.index).fillna(0).astype(np.int64)
    clips["valid_frames"] = [len(homographies[c]) for c in clips.index.get_level_values("clip_id")]
    clips["n_frames"] = n_frames
    purity = team_purity(detections, matches).set_index(CLIP_KEYS).reindex(clips.index)
    clips["n_purity"] = purity["n_purity"].fillna(0).astype(np.int64)
    with np.errstate(invalid="ignore", divide="ignore"):
        clips["gt_matched_all"] = clips["n_matched"] / clips["n_gt"].where(clips["n_gt"] > 0)
        clips["pipe_matched"] = clips["n_matched"] / clips["n_pipe"].where(clips["n_pipe"] > 0)
    clips["valid_rate"] = clips["valid_frames"] / n_frames
    clips["pos_err_median_m"] = matches.groupby(CLIP_KEYS)["dist_m"].median().reindex(clips.index)
    clips["calib_err_median_m"] = calib.groupby(CLIP_KEYS)["err_m"].median().reindex(clips.index)
    clips["purity"] = purity["purity"].where(clips["n_purity"] >= purity_min_matched)
    clips["lift"] = purity["lift"].where(clips["n_purity"] >= purity_min_matched)
    numeric = ["pos_err_median_m", "calib_err_median_m", "purity", "lift"]
    clips[numeric] = clips[numeric].astype("float64")
    return Scores(clips.reset_index(), matches[[*CLIP_KEYS, "dist_m"]], calib)


def _ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den else float("nan")


def _quantile(values: pd.Series, q: float) -> float:
    values = values.dropna().astype("float64")
    return float(values.quantile(q)) if len(values) else float("nan")


def summarise(scores: Scores, clip_ids: Iterable[str], purity_low: float) -> dict[str, float]:
    """The numbers of one group of clips: pooled over its rows, then over its clips.

    Args:
        scores: ``score`` output.
        clip_ids: the clips of the group.
        purity_low: clips with a purity below this are counted in ``purity_n_low``.
    """
    ids = set(clip_ids)
    c = scores.clips[scores.clips["clip_id"].isin(ids)]
    pair_m = scores.pair_m.loc[scores.pair_m["clip_id"].isin(ids), "dist_m"]
    calib_m = scores.calib_m.loc[scores.calib_m["clip_id"].isin(ids), "err_m"]
    with_gt = c[c["n_gt"] > 0]
    out = {
        "n_clips": len(c),
        "n_clips_with_gt": len(with_gt),
        "n_clips_without_rows": int((c["n_pipe"] == 0).sum()),
        "gt_matched": _ratio(c["n_matched"].sum(), c["n_gt_seen"].sum()),
        "gt_matched_all": _ratio(c["n_matched"].sum(), c["n_gt"].sum()),
        "pipe_matched": _ratio(c["n_matched"].sum(), c["n_pipe"].sum()),
        "pos_err_median_m": _quantile(pair_m, 0.5),
        "pos_err_p90_m": _quantile(pair_m, 0.9),
        "valid_rate": _ratio(c["valid_frames"].sum(), c["n_frames"].sum()),
        "n_clips_no_valid_frame": int((c["valid_frames"] == 0).sum()),
        "calib_err_median_m": _quantile(calib_m, 0.5),
        "calib_err_p90_m": _quantile(calib_m, 0.9),
        "purity_median": _quantile(c["purity"], 0.5),
        "purity_n_clips": int(c["purity"].notna().sum()),
        "purity_n_excluded": int(with_gt["purity"].isna().sum()),
        "purity_n_low": int((c["purity"] < purity_low).sum()),
    }
    for name, worst in CLIP_STATS.items():
        out[f"{name}_clip_median"] = _quantile(c[name], 0.5)
        out[f"{name}_clip_worst10"] = _quantile(c[name], worst)
    return {k: float(v) for k, v in out.items()}


def expectation(
    heldout: Mapping[str, float], standard: Mapping[str, float], expect: Expectation
) -> dict[str, bool]:
    """Which lines of the expectation the held-out group meets.

    Args:
        heldout, standard: ``summarise`` output of the two groups, same run.
        expect: the thresholds.
    """
    return {
        "gt_matched_min": heldout["gt_matched"] >= expect.gt_matched_min,
        "pos_err_median_max_m": heldout["pos_err_median_m"] <= expect.pos_err_median_max_m,
        "valid_rate_min": heldout["valid_rate"] >= expect.valid_rate_min,
        "calib_err_median_max_m": heldout["calib_err_median_m"] <= expect.calib_err_median_max_m,
        "purity_median_min": heldout["purity_median"] >= expect.purity_median_min,
        "gt_matched_max_gap": (
            standard["gt_matched"] - heldout["gt_matched"] <= expect.gt_matched_max_gap
        ),
        "pos_err_median_max_gap_m": (
            heldout["pos_err_median_m"] - standard["pos_err_median_m"]
            <= expect.pos_err_median_max_gap_m
        ),
    }


def group_of(action_class: str, standard_actions: Iterable[str]) -> str:
    """``standard`` for the cohort's action classes, else ``heldout``."""
    return STANDARD if action_class in set(standard_actions) else HELDOUT


def result_rows(
    scores: Scores,
    standard_actions: Iterable[str],
    purity_low: float,
    expect: Expectation,
) -> list[Row]:
    """Results rows of a run: the two groups, each action class and each split
    (variants ``standard``, ``heldout``, ``action:<class>``, ``split:<split>``), then
    the expectation as 1 (met) or 0."""
    clips = scores.clips
    group = clips["action_class"].map(lambda a: group_of(a, standard_actions))
    variants = {g: clips.loc[group == g, "clip_id"] for g in (STANDARD, HELDOUT)}
    for action, g in clips.groupby("action_class"):
        variants[f"action:{action}"] = g["clip_id"]
    for split, g in clips.groupby("split"):
        variants[f"split:{split}"] = g["clip_id"]
    summaries = {v: summarise(scores, ids, purity_low) for v, ids in variants.items()}
    rows: list[Row] = [
        {"check": "heldout", "variant": v, "metric": m, "value": value}
        for v, summary in summaries.items()
        for m, value in summary.items()
    ]
    met = expectation(summaries[HELDOUT], summaries[STANDARD], expect)
    rows += [
        {"check": "heldout_expectation", "variant": HELDOUT, "metric": m, "value": float(ok)}
        for m, ok in met.items()
    ]
    return rows


def guard_frames(
    cohort: pd.DataFrame,
    gt: pd.DataFrame,
    unguarded: Mapping[str, Mapping[int, Any]],
    kept: Mapping[str, Mapping[int, Any]],
    before: pd.DataFrame,
    after: pd.DataFrame,
    guard: GuardConfig,
) -> pd.DataFrame:
    """H1c: one row per frame that has a homography without the guard.

    Args:
        cohort: ``split, clip_id, action_class`` per clip.
        gt: ``gt_players`` rows of the cohort.
        unguarded, kept: ``calibration_frames`` without and with the guard.
        before, after: detections of the run without and with the guard.
        guard: the frame kinds' bounds.

    Returns:
        ``split, clip_id, action_class, frame_idx``, ``err_m`` (median calibration
        error over the frame's GT boxes through the unguarded homography, NaN for a
        frame with fewer than ``guard.min_boxes``), ``n_boxes``, ``kind`` (one of
        ``GUARD_KINDS``), ``dropped`` and the pipeline player rows of the frame in
        the two runs, ``rows_before`` and ``rows_after``.
    """
    keys = ["clip_id", "frame_idx"]
    err = gt[keys].assign(err_m=calibration_error(gt, unguarded)).dropna()
    per_frame = err.groupby(keys)["err_m"].agg(err_m="median", n_boxes="size")
    frames = pd.DataFrame(
        [
            (split, clip_id, action, frame_idx)
            for split, clip_id, action in cohort[[*CLIP_KEYS, "action_class"]].itertuples(
                index=False, name=None
            )
            for frame_idx in sorted(unguarded[clip_id])
        ],
        columns=[*CLIP_KEYS, "action_class", "frame_idx"],
    ).join(per_frame, on=keys)
    frames["n_boxes"] = frames["n_boxes"].fillna(0).astype(np.int64)
    judged = frames["n_boxes"] >= guard.min_boxes
    frames["err_m"] = frames["err_m"].where(judged).astype("float64")
    frames["kind"] = np.select(
        [~judged, frames["err_m"] > guard.failed_m, frames["err_m"] > guard.wrong_m],
        ["unjudged", "failed", "wrong"],
        "ok",
    )
    frames["dropped"] = [
        f not in kept[c] for c, f in zip(frames["clip_id"], frames["frame_idx"], strict=True)
    ]
    for name, detections in (("rows_before", before), ("rows_after", after)):
        players = detections[~detections["is_referee"].astype(bool)]
        counts = players.groupby(keys).size().rename(name)
        frames = frames.join(counts, on=keys)
        frames[name] = frames[name].fillna(0).astype(np.int64)
    return frames


def guard_rows(
    frames: pd.DataFrame,
    before: Scores,
    after: Scores,
    standard_actions: Iterable[str],
    purity_low: float,
    guard: GuardConfig,
) -> list[Row]:
    """H1c results rows: what the guard dropped, the bad rows it took out and what it
    cost, for all clips and per group (check ``guard``), then the pass rule as 1 (met)
    or 0 (check ``guard_pass``).

    Args:
        frames: ``guard_frames`` output.
        before, after: ``score`` of the run without and with the guard.
    """
    group = frames["action_class"].map(lambda a: group_of(a, standard_actions))
    numbers: dict[str, dict[str, float]] = {}
    for variant, f in [("all", frames), *((g, frames[group == g]) for g in (STANDARD, HELDOUT))]:
        dropped = f[f["dropped"]]
        failed = f[f["kind"] == "failed"]
        bad_before = int(failed["rows_before"].sum())
        bad_after = int(failed["rows_after"].sum())
        out = {"frames": len(f), "frames_dropped": len(dropped)}
        out |= {f"dropped_{kind}": int((dropped["kind"] == kind).sum()) for kind in GUARD_KINDS}
        out |= {
            "failed_frames": len(failed),
            "failed_kept": int((~failed["dropped"]).sum()),
            "bad_rows_before": bad_before,
            "bad_rows_after": bad_after,
            "bad_rows_removed": _ratio(bad_before - bad_after, bad_before),
        }
        if variant != "all":
            ids = f["clip_id"].unique()
            was = summarise(before, ids, purity_low)["gt_matched_all"]
            now = summarise(after, ids, purity_low)["gt_matched_all"]
            out |= {
                "gt_matched_all_before": was,
                "gt_matched_all_after": now,
                "gt_matched_all_drop": was - now,
            }
        numbers[variant] = {k: float(v) for k, v in out.items()}
    met = {
        "bad_rows_removed_min": numbers["all"]["bad_rows_removed"] >= guard.bad_rows_removed_min,
        "gt_matched_all_max_drop_heldout": (
            numbers[HELDOUT]["gt_matched_all_drop"] <= guard.gt_matched_all_max_drop_heldout
        ),
        "gt_matched_all_max_drop_standard": (
            numbers[STANDARD]["gt_matched_all_drop"] <= guard.gt_matched_all_max_drop_standard
        ),
    }
    rows: list[Row] = [
        {"check": "guard", "variant": v, "metric": m, "value": value}
        for v, values in numbers.items()
        for m, value in values.items()
    ]
    rows += [
        {"check": "guard_pass", "variant": "all", "metric": m, "value": float(ok)}
        for m, ok in met.items()
    ]
    return rows


def team_rows(scores: Scores, standard_actions: Iterable[str], team: TeamCheckConfig) -> list[Row]:
    """H1g results rows: the lift of the clips with a purity, for all clips and per
    group (check ``team``), then the pass rule as 1 (met) or 0 (check ``team_pass``)."""
    clips = scores.clips[scores.clips["purity"].notna()]
    group = clips["action_class"].map(lambda a: group_of(a, standard_actions))
    numbers: dict[str, dict[str, float]] = {}
    for variant, c in [("all", clips), *((g, clips[group == g]) for g in (STANDARD, HELDOUT))]:
        numbers[variant] = {
            "n_clips": float(len(c)),
            "lift_median": _quantile(c["lift"], 0.5),
            "lift_n_low": float((c["lift"] < team.lift_low).sum()),
            "purity_median": _quantile(c["purity"], 0.5),
        }
    met = {
        "lift_low_max_clips": numbers["all"]["lift_n_low"] <= team.lift_low_max_clips,
        "purity_median_min_heldout": (
            numbers[HELDOUT]["purity_median"] >= team.purity_median_min_heldout
        ),
        "purity_median_min_standard": (
            numbers[STANDARD]["purity_median"] >= team.purity_median_min_standard
        ),
    }
    rows: list[Row] = [
        {"check": "team", "variant": v, "metric": m, "value": value}
        for v, values in numbers.items()
        for m, value in values.items()
    ]
    rows += [
        {"check": "team_pass", "variant": "all", "metric": m, "value": float(ok)}
        for m, ok in met.items()
    ]
    return rows
