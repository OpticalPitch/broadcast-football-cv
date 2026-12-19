"""Possession benchmark, condition E, step ``image`` (E2): the image fallback, arm P3
(``docs/plans/ACTIVE.md``, section 5.18; ``docs/possession.md``, 5.2).

P2 is frozen: its grid points come from the config (``image.p2_points``), as E1 chose them,
so nothing here can move them. Arms, under the labels' team names:

- ``P2-lomo``: the stage in spatial mode at the point of the window's fold, as in E1.
- ``image-lomo``: image mode alone. The window is read as if no frame had a valid
  calibration, so every live frame is judged in box heights. The fallback's thresholds are
  chosen on this arm, on the other matches' windows, with E1's rule (``pick``); the times
  are P2's of the same fold.
- ``P3-lomo``: ``P2-lomo`` with the fallback on, at the thresholds of the same fold.
- ``P3-all``, in-sample: both at the choice on all matches, what step 2.6 would freeze.
- ``P1``: section 8's comparison.

Suffixes: ``~nb`` without frames near a reference boundary; ``~spatial``, ``~image`` and
``~none`` by the arm's own evidence mode; ``~calibrated`` on frames with a valid calibration.

The bar (:func:`bar`), fixed in the plan, compares conditional accuracy and wrong confident
attribution twice, and both comparisons must hold: ``P3-lomo`` on the frames it decides in
the image against ``P2-lomo`` on the frames it decides, and ``image-lomo`` against
``P2-lomo`` on the calibrated frames. If it fails, the fallback stays off and P2 stays the
result; P3's numbers are reported either way.

Results: ``<config>_image__<commit>.parquet``, and under ``<out_dir>/image`` the decisions,
the predictions, the wrong spans and the run card. E1's files are not touched.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv.engine import bench_possession_e as e
from bfcv.engine import possession_eval as pe
from bfcv.engine import possession_windows as pw
from bfcv.engine.possession_windows import POOLED
from bfcv.eval.results import Revision, machine_id, results_table, write_results

ARMS = ("P1", "P2-lomo", "image-lomo", "P3-lomo", "P3-all")
PAIRS = (("P3-lomo", "P1"), ("P3-lomo", "P2-lomo"), ("image-lomo", "P2-lomo"))
BAR_METRICS = ("conditional_accuracy", "wrong_confident")
# What each condition of the bar compares: image mode, spatial mode.
CONDITIONS = {
    "inside_p3": ("P3-lomo~image", "P2-lomo~spatial"),
    "on_calibrated_frames": ("image-lomo~calibrated", "P2-lomo~calibrated"),
}


@dataclass(frozen=True)
class _GridTask:
    cfg: e.BenchConfig
    workspace: Path
    window_id: str
    p2_points: tuple[int, ...]  # the distinct frozen points


@dataclass(frozen=True)
class _FinalTask:
    cfg: e.BenchConfig
    workspace: Path
    window_id: str
    p2_point: int
    image_point: int
    p2_all: int
    image_all: int


def _window(task: _GridTask | _FinalTask) -> pw.Window:
    (w,) = e.load_windows(task.cfg, task.workspace, only=task.window_id)
    return w


def _params(cfg: e.BenchConfig, p2_point: int, image_point: int):  # type: ignore[no-untyped-def]
    return cfg.params({**cfg.grid_points()[p2_point], "image": cfg.image_points()[image_point]})


def _grid_task(task: _GridTask) -> dict[int, dict[int, pe.Score]]:
    """Image mode alone at every image point, per frozen P2 point (its times)."""
    cfg = task.cfg
    w = pw.without_calibration(_window(task))
    team = cfg.mapping[w.window_id]
    return {
        k: {
            i: e._score(w, pw.to_label_teams(e.p2(w, _params(cfg, k, i)).state, team), cfg)
            for i in range(len(cfg.image_points()))
        }
        for k in task.p2_points
    }


def select(
    scores: Mapping[str, Mapping[int, Mapping[int, pe.Score]]], cfg: e.BenchConfig
) -> dict[str, int]:
    """The image point per held-out match, and for ``all``: ``pick`` on the pooled scores of
    the other matches' windows, with the times of that fold's P2 point."""

    def choose(per_point: Mapping[int, pe.Score]) -> int:
        return e.pick(per_point, cfg.max_wrong, cfg.tie)

    match_of = {w: pw.match_of(w) for w in scores}
    out = {}
    for k in sorted(set(cfg.p2_points.values())):
        folds, final = pe.leave_one_match_out(
            {w: s[k] for w, s in scores.items()}, match_of, choose
        )
        for m, i in {**folds, e.ALL: final}.items():
            if cfg.p2_points[m] == k:
                out[m] = i
    return out


def _final_task(task: _FinalTask) -> e.WindowResult:
    cfg, w = task.cfg, _window(task)
    team = cfg.mapping[w.window_id]

    def stage(window: pw.Window, params: Any) -> e.P2:
        r = e.p2(window, params)
        return e.P2(pw.to_label_teams(r.state, team), r.reason, r.mode)

    both = _params(cfg, task.p2_point, task.image_point)
    staged = {
        "P2-lomo": stage(w, cfg.params(cfg.grid_points()[task.p2_point])),
        "image-lomo": stage(pw.without_calibration(w), both),
        "P3-lomo": stage(w, both),
        "P3-all": stage(w, _params(cfg, task.p2_all, task.image_all)),
    }
    states = {
        "P1": pw.to_label_teams(e.p1(w, cfg), team),
        **{arm: r.state for arm, r in staged.items()},
    }
    far = ~pe.near_boundary(w.ref.state, w.t, w.dur, cfg.boundary_s)
    calibrated = w.ball["calib_valid"].to_numpy(bool)
    scores: dict[str, pe.Score] = {}
    for arm in ARMS:
        reason = staged[arm].reason if arm in staged else None
        scores[arm] = e._score(w, states[arm], cfg, reason=reason)
        scores[f"{arm}~nb"] = e._score(w, states[arm], cfg, keep=far)
    for arm, r in staged.items():
        for mode in ("spatial", "image", "none"):
            scores[f"{arm}~{mode}"] = e._score(w, r.state, cfg, keep=r.mode == mode)
        scores[f"{arm}~calibrated"] = e._score(w, r.state, cfg, keep=calibrated)
    predictions = pd.DataFrame(
        {"frame": w.frames["frame"], "t_s": w.t, "dur_s": w.dur, "ref": w.ref.state, **states}
    )
    for arm, r in staged.items():
        predictions[f"{arm}_reason"], predictions[f"{arm}_mode"] = r.reason, r.mode
    p3 = staged["P3-lomo"]
    wrong = pe.wrong_spans(w.ref.state, p3.state, w.dur, w.t, p3.reason)
    frame = w.frames["frame"].to_numpy(np.int64)
    first = wrong["first"].to_numpy(np.int64)
    wrong["mode"] = p3.mode[first]
    wrong["first"], wrong["last"] = frame[first], frame[wrong["last"].to_numpy(np.int64)]
    wrong.insert(0, "window_id", w.window_id)
    return e.WindowResult(
        window_id=w.window_id,
        match=w.match,
        scores=scores,
        same_frames={
            f"{a}|{b}": pe.same_frames_hits(w.ref.state, states[a], states[b], w.dur)
            for a, b in PAIRS
        },
        inputs=pw.input_seconds(w, cfg.input_gaps_s),
        keeper=e._keeper_spells(w, {a: states[a] for a in ("P2-lomo", "P3-lomo")}),
        wrong=wrong.rename(columns={"first": "first_frame", "last": "last_frame"}),
        predictions=predictions,
    )


def bar(
    metrics: Mapping[str, Mapping[str, float]], accuracy_below: float, wrong_above: float
) -> tuple[dict[str, dict[str, Any]], bool]:
    """The fallback's bar on the pooled matches, and whether it passes: in both conditions
    image mode's conditional accuracy is at most ``accuracy_below`` under spatial mode's and
    its wrong confident attribution at most ``wrong_above`` over it. No value, not met."""
    rows: dict[str, dict[str, Any]] = {}
    for name, (image, spatial) in CONDITIONS.items():
        a, b = metrics[image], metrics[spatial]
        row: dict[str, Any] = {"image_arm": image, "spatial_arm": spatial}
        for k in (*BAR_METRICS, "ref_ab_s", "known_team_coverage"):
            row[k] = {"image": float(a[k]), "spatial": float(b[k])}
        accuracy, wrong = (row[k] for k in BAR_METRICS)
        row["accuracy_met"] = bool(
            accuracy["image"] >= accuracy["spatial"] - accuracy_below - 1e-12
        )
        row["wrong_met"] = bool(wrong["image"] <= wrong["spatial"] + wrong_above + 1e-12)
        rows[name] = row
    return rows, all(r["accuracy_met"] and r["wrong_met"] for r in rows.values())


def _chosen(
    chosen: Mapping[str, int], scores: Mapping[str, Any], cfg: e.BenchConfig
) -> dict[str, dict[str, Any]]:
    """Per fold (and ``all``) the frozen P2 point, the image point, its values and how it
    scores, image mode alone, on the matches it was chosen on."""
    out = {}
    for m, i in chosen.items():
        k = cfg.p2_points[m]
        on = pe.metrics(pe.pool(s[k][i] for w, s in scores.items() if pw.match_of(w) != m))
        out[m] = {
            "p2_point": k,
            "image_point": i,
            **cfg.image_points()[i],
            "tuning": {
                "all_interval_accuracy": on["all_interval_accuracy"],
                "wrong_confident": on["wrong_confident"],
                "within_bound": bool(on["wrong_confident"] <= cfg.max_wrong + 1e-12),
            },
        }
    return out


def run_image(
    cfg: e.BenchConfig,
    site: e.Site,
    provenance: Mapping[str, Any],
    revision: Revision,
    log: Callable[[str], None],
) -> e.StepResult:
    """Step ``image``: the fallback's grid, its selection, the arms, the bar, the results."""
    start = time.perf_counter()
    windows = list(cfg.windows)
    log(f"image grid: {len(cfg.image_points())} points x {len(windows)} windows")
    frozen = tuple(sorted(set(cfg.p2_points.values())))
    tasks = [_GridTask(cfg, site.workspace, w, frozen) for w in windows]
    scores = dict(zip(windows, e._map(_grid_task, tasks, cfg.workers), strict=True))
    points = select(scores, cfg)
    log(f"folds: {points}")
    finals = [
        _FinalTask(
            cfg, site.workspace, w,
            cfg.p2_points[pw.match_of(w)], points[pw.match_of(w)],
            cfg.p2_points[e.ALL], points[e.ALL],
        )
        for w in windows
    ]  # fmt: skip
    results: Sequence[e.WindowResult] = e._map(_final_task, finals, cfg.workers)

    scopes = e.scopes_of(results, cfg)
    rows, metrics, same = e.scope_rows(scopes)
    without = f"{POOLED}_without_{cfg.without_match}"
    for scope in (POOLED, without):
        for arm, values in e.intervals(scopes[scope], cfg, ARMS, PAIRS).items():
            rows += e._rows(f"{arm}/{scope}", values)
    for k in frozen:
        for i, point in enumerate(cfg.image_points()):
            pooled = pe.metrics(pe.pool(scores[w][k][i] for w in windows))
            rows += e._rows(f"image{i:03d}@p2={k:03d}/{POOLED}", {**point, **pooled})
    chosen = _chosen(points, scores, cfg)
    for m, c in chosen.items():
        rows += e._rows(f"image_fold/{m}", {k: v for k, v in c.items() if k != "tuning"})

    on = {
        scope: bar(
            {arm: metrics[arm, scope] for pair in CONDITIONS.values() for arm in pair},
            cfg.bar_accuracy_below,
            cfg.bar_wrong_above,
        )
        for scope in (POOLED, without)
    }
    conditions, passed = on[POOLED]
    section_8, freeze = e.judge(
        metrics["P3-lomo", POOLED], same["P3-lomo|P1", POOLED]["margin"], cfg.targets
    )
    pooled_all = {arm: pe.pool(r.scores[arm] for r in results) for arm in ARMS}
    if not passed:
        following = "the fallback stays off; P2 stays the result"
    elif freeze:
        following = "the fallback is on; freeze the setting; step 2.6 can be proposed"
    else:
        following = "the fallback is on; one proposal for the largest cause of error; no new grid"
    decisions = {
        "folds": chosen,
        "bar": conditions,
        "bar_passed": passed,
        f"bar_without_{cfg.without_match}": on[without][0],  # beside it, decides nothing
        "section_8": section_8,
        "next": following,
        "keeper_spells": [s for r in results for s in r.keeper],
        "confusion_s": {
            arm: {f"{r}|{p}": v for (r, p), v in sorted(s.confusion.items())}
            for arm, s in pooled_all.items()
        },
        "reasons_s": {
            arm: {f"{k}|{rc}": v for (k, rc), v in sorted(pooled_all[arm].reasons.items())}
            for arm in ARMS
            if arm != "P1"
        },
    }
    out = site.workspace / cfg.out_dir / "image"
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for r in results:
        r.predictions.to_parquet(out / "predictions" / f"{r.window_id}.parquet", index=False)
    wrong = pd.concat([r.wrong for r in results]).sort_values("seconds", ascending=False)
    wrong.to_csv(out / "wrong_spans.csv", index=False)
    (out / "decisions.json").write_text(json.dumps(decisions, indent=2) + "\n")
    name = f"{cfg.name}_image"
    path = write_results(
        results_table(rows, name, revision), site.workspace / cfg.results_dir, name, revision
    )
    card = {
        "commit": revision.commit,
        "dirty": revision.dirty,
        "machine": machine_id(),
        "workers": cfg.workers,
        "wall_s": time.perf_counter() - start,
        "engine_config": cfg.engine_config,
        "runs": {w: str(d) for w, d in cfg.windows.items()},
        "labels_sha256": dict(cfg.labels_sha256),
        "team_mapping_sha256": cfg.mapping_sha256,
        "p2_points": dict(cfg.p2_points),
        "results": str(path),
        **provenance,
    }
    (out / "run.json").write_text(json.dumps(card, indent=2) + "\n")
    return e.StepResult(results=path, rows=tuple(rows), decisions=decisions)


def bar_lines(decisions: Mapping[str, Any]) -> list[str]:
    """The bar in words, one line per condition and metric."""
    out = []
    for name, row in decisions["bar"].items():
        for metric, met in zip(BAR_METRICS, ("accuracy_met", "wrong_met"), strict=True):
            v = row[metric]
            values = " against ".join("none" if math.isnan(x) else f"{x:.4f}" for x in v.values())
            out.append(f"bar, {name}, {metric}: {values}: {'met' if row[met] else 'MISSED'}")
    return [*out, f"bar: {'passed' if decisions['bar_passed'] else 'FAILED'}"]
