"""Possession condition E, step ``image`` (``docs/plans/ACTIVE.md``, section 5.18, E2): the
selection of the fallback's thresholds, its bar, and a whole run on constructed windows
whose second half has no calibration. No real window."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml
from test_engine_bench_possession_e import (
    EST1,
    MAPPING,
    SCENES,
    SRB,
    VEN,
    build_site,
    call,
    raw,
    stages_of,
    two_shots,
    window,
)
from test_engine_possession import Scene, dribble

from bfcv.engine import __main__ as engine_main
from bfcv.engine import bench_possession_e as e
from bfcv.engine import bench_possession_e2 as e2
from bfcv.engine import possession_eval as pe
from bfcv.engine import possession_windows as pw
from bfcv.engine.run import EngineError

# ---------------------------------------------------------------------------------------
# Image mode alone


def test_without_calibration_every_frame_is_judged_in_the_image() -> None:
    scene = Scene(2.0)
    dribble(scene, 1, "A")
    w = window(scene, (0.0, 2.0, "A"))
    cfg = e.BenchConfig.from_dict("x", raw())
    params = cfg.params({"image": cfg.image_points()[0]})
    assert set(e.p2(w, params).mode) == {"spatial"}
    bare = pw.without_calibration(w)
    alone = e.p2(bare, params)
    assert set(alone.mode) == {"image"} and set(alone.state) == {"A"}
    assert not bare.ball["projection_reliable"].any() and bare.ball["size_ratio"].isna().all()
    # The window itself is untouched, and the labels are the same.
    assert w.ball["calib_valid"].all() and w.tracks["pitch_x_m"].notna().all()
    assert bare.ref is w.ref


# ---------------------------------------------------------------------------------------
# Selection


def score(acc: float, wrong: float = 0.0) -> pe.Score:
    return pe.Score(ref_ab=1.0, both=acc + wrong, match=acc)


def test_the_held_out_match_has_no_say_and_times_come_from_its_own_p2_point() -> None:
    r = raw()
    r["windows"] = {w: r["windows"][w] for w in SCENES}
    r["without_match"] = "serbia2"
    r["team_mapping"]["engine_a"] = {}
    r["image"]["p2_points"] = {"estonia": 5, "serbia2": 0, "venezuela": 0, "all": 0}
    cfg = e.BenchConfig.from_dict("x", r)
    best = {  # per window and P2 point, the image point that window likes best
        0: {SRB: 2, VEN: 1, EST1: 3, "estonia_02505": 3},
        5: {SRB: 4, VEN: 4, EST1: 2, "estonia_02505": 2},
    }
    scores = {
        w: {k: {i: score(0.9 if best[k][w] == i else 0.1) for i in range(6)} for k in best}
        for w in SCENES
    }
    assert e2.select(scores, cfg) == {"estonia": 4, "serbia2": 3, "venezuela": 3, "all": 3}


# ---------------------------------------------------------------------------------------
# The bar


def arms(**change: tuple[float, float]) -> dict[str, dict[str, float]]:
    """(conditional accuracy, wrong confident attribution) per arm, image mode at the limit."""
    values = {
        "P2-lomo~spatial": (0.86, 0.13),
        "P3-lomo~image": (0.81, 0.16),
        "P2-lomo~calibrated": (0.85, 0.12),
        "image-lomo~calibrated": (0.80, 0.15),
        **{k.replace("_", "-", 1).replace("__", "~"): v for k, v in change.items()},
    }
    return {
        arm: {"conditional_accuracy": a, "wrong_confident": b, "ref_ab_s": 1.0,
              "known_team_coverage": 1.0}
        for arm, (a, b) in values.items()
    }  # fmt: skip


def test_the_bar_passes_at_its_limits() -> None:
    rows, passed = e2.bar(arms(), 0.05, 0.03)
    assert passed and set(rows) == {"inside_p3", "on_calibrated_frames"}


@pytest.mark.parametrize(
    ("change", "row", "field"),
    [
        ({"P3_lomo__image": (0.809, 0.16)}, "inside_p3", "accuracy_met"),
        ({"P3_lomo__image": (0.81, 0.161)}, "inside_p3", "wrong_met"),
        ({"image_lomo__calibrated": (0.799, 0.15)}, "on_calibrated_frames", "accuracy_met"),
        ({"image_lomo__calibrated": (0.80, 0.151)}, "on_calibrated_frames", "wrong_met"),
        ({"P3_lomo__image": (float("nan"), 0.0)}, "inside_p3", "accuracy_met"),
    ],
)
def test_every_one_of_the_four_limits_can_fail_the_bar(change: Any, row: str, field: str) -> None:
    rows, passed = e2.bar(arms(**change), 0.05, 0.03)
    assert not passed
    missed = [(n, f) for n, r in rows.items() for f in ("accuracy_met", "wrong_met") if not r[f]]
    assert missed == [(row, field)]


# ---------------------------------------------------------------------------------------
# A whole run: the second shot of every window has no calibration


def uncalibrated(first: str, second: str) -> Scene:
    scene = two_shots(first, second)
    scene.invalid_calibration((3.0, 6.0))
    return scene


STAGES = stages_of({w: uncalibrated(*("BA" if w == SRB else "AB")) for w in SCENES})


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, dict[str, Any]]:
    ws, videos, r = build_site(tmp_path_factory.mktemp("cond_e2"))
    # The ball is 5 px ahead of the foot: 0.08 box heights, beyond the second point's 0.05.
    r["image"]["grid"] = {"r_enter": [0.67, 0.05], "r_exit_margin": [0.02], "v_rel": [1.7]}
    call("runs", (ws, videos, r), stages=STAGES)
    return ws, videos, r


def run(site: Any, r: dict[str, Any] | None = None) -> tuple[pd.Series, dict[str, Any]]:
    res = call("image", site, r, stages=STAGES)
    t = pd.read_parquet(res.results).set_index(["variant", "metric"])["value"]
    return t, dict(res.decisions or {})


def test_the_image_step(site: Any) -> None:
    ws, _, r = site
    t, d = run(site)
    # 21 s of reference team time: 12 s calibrated (1 s of it wrong), 9 s not.
    assert t["P2-lomo/pooled", "all_interval_accuracy"] == pytest.approx(11 / 21, abs=0.003)
    assert t["P3-lomo/pooled", "all_interval_accuracy"] == pytest.approx(20 / 21, abs=0.003)
    assert t["P3-all/pooled", "all_interval_accuracy"] == pytest.approx(20 / 21, abs=0.003)
    assert t["image-lomo/pooled", "all_interval_accuracy"] == pytest.approx(20 / 21, abs=0.003)
    # Image mode is reported apart: its frames, and only those.
    assert t["P3-lomo~image/pooled", "ref_ab_s"] == pytest.approx(9.0, abs=0.05)
    assert t["P3-lomo~image/pooled", "conditional_accuracy"] == pytest.approx(1.0)
    assert t["P3-lomo~spatial/pooled", "ref_ab_s"] == pytest.approx(12.0, abs=0.05)
    assert t["image-lomo~image/pooled", "ref_ab_s"] == pytest.approx(21.0, abs=0.05)
    assert t["image-lomo~calibrated/pooled", "ref_ab_s"] == pytest.approx(12.0, abs=0.05)
    assert t["P2-lomo~calibrated/pooled", "wrong_confident"] == pytest.approx(1 / 12, abs=0.003)
    # Serbia's engine names are the labels' swapped.
    assert t[f"P3-lomo/{SRB}", "all_interval_accuracy"] == pytest.approx(1.0)
    assert t["P3-lomo|P2-lomo/pooled", "margin"] == pytest.approx(0.0)
    assert t["P3-lomo-P2-lomo/pooled", "all_interval_accuracy"] == pytest.approx(9 / 21, abs=0.003)
    for scope in ("pooled_without_serbia2", "estonia", "calib_valid 0.5-0.9"):
        assert (f"P3-lomo~image/{scope}", "conditional_accuracy") in t.index, scope
    assert t["image000@p2=000/pooled", "r_enter"] == pytest.approx(0.67)
    assert t["image001@p2=000/pooled", "known_team_coverage"] == 0.0
    assert t["image_fold/all", "image_point"] == 0

    assert d["bar_passed"] and set(d["bar"]) == {"inside_p3", "on_calibrated_frames"}
    assert "bar_without_serbia2" in d
    # Section 8 reads P3 here, not P2.
    assert d["section_8"]["all_interval_accuracy"]["value"] == pytest.approx(20 / 21, abs=0.003)
    assert "the fallback is on" in d["next"]
    assert d["folds"]["estonia"]["tuning"]["all_interval_accuracy"] == pytest.approx(1.0)
    assert {s["window_id"] for s in d["keeper_spells"]} == {EST1}
    out = ws / r["out_dir"] / "image"
    assert json.loads((out / "decisions.json").read_text())["bar_passed"]
    assert json.loads((out / "run.json").read_text())["p2_points"] == r["image"]["p2_points"]
    pred = pd.read_parquet(out / "predictions" / f"{SRB}.parquet")
    assert set(pred["P3-lomo_mode"]) == {"spatial", "image"}
    spans = pd.read_csv(out / "wrong_spans.csv")
    assert spans[["window_id", "mode"]].to_numpy().tolist() == [["estonia_02505", "spatial"]]
    # E1's files are E1's.
    assert not (ws / r["out_dir"] / "decisions.json").exists()


def test_a_fallback_that_decides_nothing_fails_its_bar(site: Any) -> None:
    r = {**site[2], "image": {**site[2]["image"]}}
    r["image"]["grid"] = {"r_enter": [0.05], "r_exit_margin": [0.02], "v_rel": [1.7]}
    _, d = run(site, r)
    assert not d["bar_passed"]
    assert d["next"] == "the fallback stays off; P2 stays the result"
    assert e2.bar_lines(d)[-1] == "bar: FAILED"


def test_each_match_is_read_at_its_own_points(site: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    folds = {"estonia": 1, "serbia2": 0, "venezuela": 0, "all": 0}
    monkeypatch.setattr(e2, "select", lambda *_: folds)
    t, _ = run(site)
    assert t["image-lomo/estonia", "known_team_coverage"] == 0.0
    assert t["image-lomo/serbia2", "known_team_coverage"] == pytest.approx(1.0)
    assert t["P3-all/estonia", "known_team_coverage"] == pytest.approx(1.0)
    monkeypatch.undo()
    # P2's point 1 (r_enter 0.3 m) never gives the ball, 0.5 m ahead, to anyone.
    r = {**site[2], "image": {**site[2]["image"]}}
    r["image"]["p2_points"] = {"estonia": 1, "serbia2": 0, "venezuela": 0, "all": 0}
    t, _ = run(site, r)
    assert t["P2-lomo/estonia", "known_team_coverage"] == 0.0
    assert t["P2-lomo/serbia2", "known_team_coverage"] == pytest.approx(0.5, abs=0.01)


def test_the_image_step_needs_the_confirmed_mapping(site: Any) -> None:
    r = {**site[2], "team_mapping": {"sha256": None, "engine_a": MAPPING}}
    with pytest.raises(EngineError, match="not confirmed"):
        call("image", site, r, stages=STAGES)


def test_the_command_line_prints_the_bar(
    site: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws, videos, r = site
    (ws / "configs" / "bench_cli.yaml").write_text(yaml.safe_dump({e.KIND: r}, sort_keys=False))
    monkeypatch.setenv("BFCV_WORKSPACE", str(ws))
    monkeypatch.setenv("VIDEO_LOCAL_DIR", str(videos))
    monkeypatch.setattr(engine_main, "available_stages", lambda: STAGES)
    assert engine_main.main(["bench", "bench_cli", "--step", "image"]) == 0
    out = capsys.readouterr().out
    assert "bar, inside_p3, conditional_accuracy: 1.0000 against" in out
    assert "bar: passed" in out and "next: the fallback is on" in out
