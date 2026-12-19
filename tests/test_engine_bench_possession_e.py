"""Possession condition E (``docs/plans/ACTIVE.md``, section 5.18): the config, the
selection rule, the arms, the metrics of section 5.18, and every step of a whole run on
constructed windows whose engine tables come from scenes. No real window."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from clip_fixture import write_registry, write_video
from test_engine_possession import Scene, dribble, moving

from bfcv import registry
from bfcv.engine import __main__ as engine_main
from bfcv.engine import annotations as ann
from bfcv.engine import bench_possession_e as e
from bfcv.engine import possession_eval as pe
from bfcv.engine import possession_windows as pw
from bfcv.engine.run import EngineError, Stage, StageContext
from bfcv.eval.results import Revision

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "bench_possession_broadcast.yaml"
REV = Revision("abc123", False)


def raw() -> dict[str, Any]:
    return yaml.safe_load(CONFIG.read_text())[e.KIND]


# ---------------------------------------------------------------------------------------
# Config


def test_the_config_holds_the_approved_plan() -> None:
    cfg = e.BenchConfig.from_dict("bench_possession_broadcast", raw())
    assert set(cfg.windows) == set(ann.DEV_WINDOWS)
    assert len({pw.match_of(w) for w in cfg.windows}) == 8
    points = cfg.grid_points()
    assert len(points) == 120
    assert cfg.params(points[0]) == cfg.params()
    assert all(p["r_contest"] == p["r_enter"] for p in points)
    # Condition G's frozen point is in the grid without special status.
    frozen = {"r_enter": 2.5, "r_exit": 4.1, "r_contest": 2.5, "v_rel": 8.0, "t_enter": 0.12}
    assert frozen in points
    assert (cfg.max_wrong, cfg.tie) == (0.10, 0.005)
    assert cfg.start["t_gap_max"] == 0.5 and cfg.start["t_loose_max"] == 2.0


def test_the_config_holds_the_approved_image_protocol() -> None:
    cfg = e.BenchConfig.from_dict("bench_possession_broadcast", raw())
    image = cfg.image_points()
    assert len(image) == 32
    first = {"r_enter": 0.67, "r_contest": 0.67, "r_exit": 1.1, "v_rel": 1.7, "window_s": 0.12}
    assert image[0] == pytest.approx(first)
    assert all(p["r_contest"] == p["r_enter"] for p in image)
    assert (cfg.bar_accuracy_below, cfg.bar_wrong_above) == (0.05, 0.03)
    # P2 is frozen at E1's choices (section 5.18, step 5).
    grid = cfg.grid_points()
    chosen = {"r_enter": 2.0, "r_contest": 2.0, "r_exit": 3.6, "v_rel": 12.0, "t_enter": 0.12}
    assert grid[cfg.p2_points["all"]] == chosen
    assert [m for m, i in cfg.p2_points.items() if i != 70] == ["estonia", "serbia2"]


def test_the_config_names_the_frozen_label_files() -> None:
    plan = (REPO / "docs" / "plans" / "ACTIVE.md").read_text()
    section = plan.split("### 5.17 ")[1].split("### 5.18 ")[0]
    frozen = section.split("**Frozen files**")[1].split("Earlier freezes")[0]
    for name, sha in raw()["labels"]["sha256"].items():
        assert f"| `{name}` | `{sha}` |" in frozen


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r.update(extra=1), "unknown"),
        (lambda r: r["grid"].update(t_enter=[0.12, 0.2]), "first point"),
        (lambda r: r["windows"].update(peru_00001="x"), "peru_00001"),
        (lambda r: r["labels"].update(folder="data/annotations/possession/final"), "final"),
        (lambda r: r["team_mapping"].update(engine_a={"belarus_01348": "C"}), "A or B"),
        (lambda r: r["sensitivity"].update(t_lose_max=[1.0]), "t_lose_max"),
        (lambda r: r.update(without_match="peru"), "peru"),
        (lambda r: r["image"]["p2_points"].pop("belarus"), "every match"),
        (lambda r: r["image"]["p2_points"].update(belarus=120), "every match"),
        (lambda r: r["image"]["grid"].update(r_enter=[0.0]), "possession.image"),
        (lambda r: r["image"]["bar"].update(wrong_above=-0.01), "at least 0"),
    ],
)
def test_the_config_refuses(change: Any, message: str) -> None:
    bad = raw()
    change(bad)
    with pytest.raises(EngineError, match=message):
        e.BenchConfig.from_dict("x", bad)


# ---------------------------------------------------------------------------------------
# Selection


def score(acc: float, wrong: float) -> pe.Score:
    return pe.Score(ref_ab=1.0, both=acc + wrong, match=acc)


def test_pick_takes_the_highest_accuracy_among_points_within_the_bound() -> None:
    points = {0: score(0.60, 0.05), 1: score(0.80, 0.11), 2: score(0.70, 0.10)}
    assert e.pick(points, max_wrong=0.10, tie=0.005) == 2


def test_pick_breaks_ties_on_wrong_attribution_then_grid_order() -> None:
    assert e.pick({0: score(0.700, 0.09), 1: score(0.696, 0.05)}, 0.10, 0.005) == 1
    assert e.pick({0: score(0.700, 0.09), 1: score(0.694, 0.05)}, 0.10, 0.005) == 0
    assert e.pick({0: score(0.70, 0.05), 1: score(0.70, 0.05)}, 0.10, 0.005) == 0


def test_pick_falls_back_to_the_lowest_wrong_attribution() -> None:
    assert e.pick({0: score(0.8, 0.2), 1: score(0.5, 0.15), 2: score(0.7, 0.3)}, 0.10, 0.005) == 1


# ---------------------------------------------------------------------------------------
# Arms


def window(scene: Scene, *labels: tuple[float, float, str], height_px: float = 1080.0):
    frames = scene.frames_table()
    states = pd.DataFrame([(*x, False) for x in labels],
                          columns=["start_s", "end_s", "state", "keeper"])  # fmt: skip
    views = pd.DataFrame({"start_s": [0.0], "end_s": [scene.seconds], "view": ["live"]})
    ref = pw.label_reference(views, states, frames["t_s"].to_numpy())
    return pw.Window("m_1", "m", frames, scene.shots_table(), scene.tracks_table(),
                     scene.ball_table(), ref, 25.0, (105.0, 68.0), height_px)  # fmt: skip


def test_p0_measures_in_metres_where_calibrated_and_in_box_heights_elsewhere() -> None:
    scene = Scene(1.0, shots=((0.0, 0.8, "main_wide"), (0.8, 1.0, "close")))
    scene.player(1, "A", (40.0, 30.0))
    scene.player(2, "B", (44.0, 30.0))
    scene.player(3, "referee", (41.5, 30.0))
    scene.ball((41.5, 30.0))
    scene.invalid_calibration((0.4, 0.8))
    scene.no_ball((0.2, 0.4))
    w = window(scene, (0.0, 1.0, "A"))
    # Player B is drawn twice as tall: 25 px is 0.21 of B's 120 px, 15 px 0.25 of A's 60 px.
    tall = w.tracks["track_id"] == 2
    w.tracks.loc[tall, "y1_px"] = w.tracks.loc[tall, "y2_px"] - 120
    out = e.p0(w).tolist()
    assert out == ["A"] * 5 + ["unknown"] * 5 + ["B"] * 10 + ["non_live"] * 5


def test_p1_counts_pixels_at_1080p_and_starts_again_at_every_shot() -> None:
    cfg = replace(e.BenchConfig.from_dict("x", raw()), p1_frames=10)
    scene = Scene(2.0, shots=((0.0, 1.0, "main_wide"), (1.0, 2.0, "main_wide")))
    scene.player(1, "A", (40.0, 30.0))
    scene.ball((44.0, 30.0))  # 40 px from the player
    hit = ["unknown"] * 9 + ["A"] * 16
    assert e.p1(window(scene, (0.0, 2.0, "A")), cfg).tolist() == hit * 2
    # The same picture at 720 p: 40 px are 60 px at 1080p, beyond the 45.
    assert set(e.p1(window(scene, (0.0, 2.0, "A"), height_px=720.0), cfg)) == {"unknown"}


# ---------------------------------------------------------------------------------------
# Metrics of section 5.18


def test_unknown_shares_are_of_live_time_and_leakage_of_non_live_time() -> None:
    ref = ["A"] * 4 + ["stopped"] * 4 + [pe.NON_LIVE] * 4
    pred = ["A", "unknown", "unknown", "contested", "stopped", "unknown", "unattributed",
            pe.NON_LIVE, "B", "contested", "unknown", pe.NON_LIVE]  # fmt: skip
    t = np.arange(12.0)
    m = e.extra_metrics(pe.score_run(ref, pred, np.ones(12), t))
    assert m["unknown_of_live"] == pytest.approx(3 / 8)
    assert m["contested_of_live"] == pytest.approx(1 / 8)
    assert m["unattributed_of_live"] == pytest.approx(1 / 8)
    assert m["engine_non_live_of_live"] == pytest.approx(1 / 8)
    assert m["ref_stopped_of_live"] == pytest.approx(4 / 8)
    assert (m["replay_leakage_s"], m["replay_leakage"]) == (2.0, 0.5)


def test_accuracy_by_team_exposes_naming_the_dominant_team() -> None:
    ref = ["A"] * 8 + ["B"] * 2
    s = pe.score_run(ref, ["A"] * 10, np.ones(10), np.arange(10.0))
    m = e.team_metrics(s)
    assert pe.metrics(s)["all_interval_accuracy"] == pytest.approx(0.8)
    assert (m["all_interval_A"], m["all_interval_B"]) == (1.0, 0.0)
    assert m["balanced_all_interval"] == m["balanced_conditional"] == pytest.approx(0.5)


def test_the_share_error_is_per_match_and_balance_averages_matches() -> None:
    one = np.ones(10)
    t = np.arange(10.0)
    per = [
        ("x", pe.score_run(["A"] * 10, ["A"] * 10, one, t)),
        ("x", pe.score_run(["B"] * 10, ["A"] * 5 + ["B"] * 5, one, t)),
        ("y", pe.score_run(["A"] * 5 + ["B"] * 5, ["A"] * 5 + ["B"] * 5, one, t)),
    ]
    m = e.scope_metrics(per)
    # Match x: 50% reference, 75% predicted; match y: exact.
    assert m["share_error_abs_mean_pts"] == pytest.approx(12.5)
    assert m["share_error_abs_max_pts"] == pytest.approx(25.0)
    # x: A 1.0, B 0.5; y: 1.0.
    assert m["balanced_all_interval"] == pytest.approx((0.75 + 1.0) / 2)
    assert m["all_interval_accuracy"] == pytest.approx(25 / 30)


def test_bands_split_windows_at_their_edges() -> None:
    assert [e.band(v, (0.5, 0.9)) for v in (0.0, 0.5, 0.899, 0.9, 1.0)] == [
        "0-0.5", "0.5-0.9", "0.5-0.9", "0.9-1", "0.9-1",
    ]  # fmt: skip


def test_the_verdict_needs_all_four_rows() -> None:
    cfg = e.BenchConfig.from_dict("x", raw())
    good = {"all_interval_accuracy": 0.61, "wrong_confident": 0.10, "conditional_accuracy": 0.85,
            "share_error_abs_mean_pts": 9.0, "unknown_of_live": 0.2,
            "replay_leakage": 0.01}  # fmt: skip
    rows, freeze = e.judge(good, p1_margin=0.12, targets=cfg.targets)
    assert freeze and rows["all_interval_accuracy"]["met"]
    assert not rows["share_error_abs_mean_pts"]["met"]  # reported, not one of the four
    assert not e.judge(good, p1_margin=0.09, targets=cfg.targets)[1]
    nothing = {**good, "conditional_accuracy": float("nan")}
    assert not e.judge(nothing, p1_margin=0.12, targets=cfg.targets)[1]


# ---------------------------------------------------------------------------------------
# A whole run: four windows of three matches


SECONDS = 6.0
EST1, EST2, SRB, VEN = "estonia_01728", "estonia_02505", "serbia2_01609", "venezuela_01542"


def two_shots(first: str, second: str) -> Scene:
    """Team ``first`` on the ball for 3 s, a cut, team ``second`` for 3 s."""
    scene = Scene(SECONDS, shots=((0.0, 3.0, "main_wide"), (3.0, 6.0, "main_wide")))
    dribble(scene, 1, first, (0.0, 3.0))
    scene.player(2, second, moving((40.0, 40.0), (3.0, 0.0), 3.0), (3.0, 6.0))
    scene.ball(moving((40.5, 40.0), (3.0, 0.0), 3.0), (3.0, 6.0))
    for k in range(4):  # away from the ball, so both clusters have players
        scene.player(10 + k, "A" if k % 2 else "B", (10.0, 10.0 + 10 * k))
    return scene


SCENES = {
    EST1: two_shots("A", "B"),
    EST2: two_shots("A", "B"),
    SRB: two_shots("B", "A"),  # the engine's names are the labels' swapped
    VEN: two_shots("A", "B"),
}
MAPPING = {EST1: "A", EST2: "A", SRB: "B", VEN: "A"}
VIEWS = {
    EST1: [(0, 3, "live", "none"), (3, 6, "live", "hard")],
    EST2: [(0, 3, "live", "none"), (3, 6, "live", "hard")],
    SRB: [(0, 3, "live", "none"), (3, 6, "live", "hard")],
    VEN: [(0, 3, "live", "none"), (3, 6, "replay", "hard")],  # the engine sees main camera
}
POSSESSION = {
    EST1: [(0, 3, "A", ""), (3, 6, "B", "keeper")],
    EST2: [(0, 2, "A", ""), (2, 3, "B", ""), (3, 6, "B", "")],  # 1 s the engine gets wrong
    SRB: [(0, 3, "A", ""), (3, 6, "B", "")],
    VEN: [(0, 3, "A", "")],
}


def stages_of(scenes: Mapping[str, Scene]) -> dict[str, Stage]:
    """Stand-in engine stages that write the scenes' tables."""
    by_video = {ann.DEV_WINDOWS[w]: s for w, s in scenes.items()}

    def stage(name: str, outputs: tuple[str, ...], needs: tuple[str, ...] = ()) -> Stage:
        def run(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
            scene = by_video[ctx.source.path]
            return {t: getattr(scene, f"{t}_table")().assign(run_id=ctx.run_id) for t in outputs}

        return Stage(name, "1", outputs, run, needs=needs)

    return {
        "ingest": stage("ingest", ("frames",)),
        "shots": stage("shots", ("shots",), ("ingest",)),
        "assemble": stage("assemble", ("tracks", "ball"), ("ingest", "shots")),
    }


STAGES = stages_of(SCENES)


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, dict[str, Any]]:
    return build_site(tmp_path_factory.mktemp("cond_e"))


def build_site(base: Path) -> tuple[Path, Path, dict[str, Any]]:
    """A workspace with labels, registry and engine config, the videos, and the config."""
    ws, videos = base / "ws", base / "videos"
    write_video(base / "clip.mp4")
    for w in SCENES:
        target = videos / ann.DEV_WINDOWS[w]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(base / "clip.mp4", target)
    write_registry(ws / registry.REGISTRY_DIR)
    (ws / "configs").mkdir()
    engine = {"video": "replaced.mp4", "fps": 25, "stages": {s: {} for s in STAGES}}
    (ws / "configs" / "engine_test.yaml").write_text(
        yaml.safe_dump({"engine_run": engine}, sort_keys=False)
    )
    labels = ws / ann.DEV_FOLDER
    labels.mkdir(parents=True)
    rows: dict[str, list[dict[str, Any]]] = {n: [] for n in ann.FILES}
    for w in SCENES:
        rows[ann.WINDOWS_FILE].append(
            {
                "window_id": w,
                "video": ann.DEV_WINDOWS[w],
                "team_a": "red",
                "team_b": "blue",
                "pass1_done": "2026-12-19",
                "pass2_done": "2026-12-19",
            }  # fmt: skip
        )
        for a, b, v, cut in VIEWS[w]:
            rows[ann.VIEWS_FILE].append(
                {"window_id": w, "start_s": a, "end_s": b, "view": v, "cut_at_start": cut}
            )
        for a, b, s, flags in POSSESSION[w]:
            rows[ann.POSSESSION_FILE].append(
                {"window_id": w, "start_s": a, "end_s": b, "state": s, "flags": flags}
            )
    for name, r in rows.items():
        pd.DataFrame(r, columns=list(ann.COLUMNS[name])).to_csv(labels / name, index=False)
    r = raw()
    r.update(
        engine_config="engine_test",
        workers=1,
        without_match="serbia2",
        windows={w: f"{r['out_dir']}/runs/{Path(ann.DEV_WINDOWS[w]).stem}" for w in SCENES},
    )
    r["labels"]["sha256"] = {
        n: hashlib.sha256((labels / n).read_bytes()).hexdigest() for n in ann.FILES
    }
    r["grid"] = {"r_enter": [1.2, 0.3], "r_exit_margin": [0.8], "v_rel": [3.0], "t_enter": [0.2]}
    r["team_mapping"] = {"sha256": pw.mapping_sha256(MAPPING), "engine_a": MAPPING}
    r["bootstrap"]["draws"] = 200
    r["sensitivity"] = {"t_loose_max": [1.0], "r_enter": [0.3]}
    r["image"]["p2_points"] = {"estonia": 0, "serbia2": 0, "venezuela": 0, "all": 0}
    return ws, videos, r


def call(
    step: str,
    site: tuple[Path, Path, dict[str, Any]],
    r: dict[str, Any] | None = None,
    stages: Mapping[str, Stage] = STAGES,
) -> e.StepResult:
    ws, videos, default = site
    cfg = e.BenchConfig.from_dict("bench_e", r or default)
    return e.run_step(step, cfg, ws, videos, lambda n: ws / "configs" / f"{n}.yaml", REV, stages,
                      log=lambda _: None)  # fmt: skip


def test_steps_refuse_to_go_on_before_the_engine_runs_exist(site: Any, tmp_path: Path) -> None:
    ws, videos, r = site
    other = {**r, "windows": {w: f"outputs/nowhere/{w}" for w in r["windows"]}}
    with pytest.raises(EngineError, match="estonia_01728.*ingest"):
        call("inputs", site, other)
    # Runs outside the benchmark's own folder are never written by it.
    with pytest.raises(EngineError, match="outputs/nowhere"):
        call("runs", site, other)
    assert not (ws / "outputs" / "nowhere").exists()


def test_the_whole_order_of_work(site: Any) -> None:
    ws, _, r = site
    out = ws / r["out_dir"]
    assert sorted(call("runs", site).ran) == sorted(SCENES)
    assert call("runs", site).ran == ()  # nothing left to compute

    table = call("inputs", site).table
    assert table.loc["pooled", "main_wide"] == pytest.approx(1.0)
    assert table.loc["pooled", "ref_ab_s"] == pytest.approx(21.0, abs=0.05)
    assert not (out / "predictions").exists()  # the inputs run no possession

    call("sheets", site)
    assert {p.stem for p in (out / "sheets").glob("*.png")} == set(SCENES)
    crops = pd.read_csv(out / "sheets" / "crops.csv")
    assert crops.groupby(["window_id", "engine_team"]).size().eq(12).all()
    assert not (out / "predictions").exists()

    res = call("score", site)
    t = pd.read_parquet(res.results).set_index(["variant", "metric"])["value"]
    # 21 s of reference team time, 1 s of it (Estonia 2) given to the wrong team.
    assert t["P2-start/pooled", "ref_ab_s"] == pytest.approx(21.0, abs=0.05)
    assert t["P2-start/pooled", "all_interval_accuracy"] == pytest.approx(20 / 21, abs=0.003)
    assert t["P2-start/pooled", "wrong_confident"] == pytest.approx(1 / 21, abs=0.003)
    assert t["P2-start/serbia2_01609", "all_interval_accuracy"] == pytest.approx(1.0)
    assert t["P0/serbia2_01609", "all_interval_accuracy"] == pytest.approx(1.0)
    assert t["P1/serbia2_01609", "conditional_accuracy"] == pytest.approx(1.0)
    # All of Venezuela's replay is attributed: 3 s.
    assert t["P2-start/pooled", "replay_leakage"] == pytest.approx(1.0)
    assert t["P2-start/estonia", "replay_leakage_s"] == 0.0
    # Every change lies across a cut, except the one the labels have inside an interval.
    assert t["P2-start/pooled", "transitions_ref"] == 1
    assert t["P2-start/pooled", "transitions_pred"] == 0
    # At r_enter 0.3 m nobody ever controls the ball, 0.5 m ahead of the foot.
    assert t["grid001/pooled", "known_team_coverage"] == 0.0
    assert t["fold/estonia", "grid_point"] == 0 and t["fold/all", "grid_point"] == 0
    for arm in ("P0", "P1", "P2-lomo", "P2-all", "P2-lomo~nb", "P2-lomo~spatial",
                "P2-lomo@t_loose_max=1"):  # fmt: skip
        for scope in ("pooled", "pooled_without_serbia2", "venezuela", SRB):
            assert (f"{arm}/{scope}", "all_interval_accuracy") in t.index, (arm, scope)
    assert ("P2-lomo/calib_valid 0.9-1", "ref_ab_s") in t.index
    assert t["P2-lomo|P1/pooled", "seconds"] > 0
    assert t["P2-start/pooled_without_serbia2", "ref_ab_s"] == pytest.approx(15.0, abs=0.05)
    # A sensitivity runs at its own value: at r_enter 0.3 m nothing is decided.
    assert t["P2-lomo/pooled", "known_team_coverage"] == pytest.approx(1.0)
    assert t["P2-lomo@r_enter=0.3/pooled", "known_team_coverage"] == 0.0
    # Every frame is decided in spatial mode here.
    assert t["P2-lomo~spatial/pooled", "ref_ab_s"] == pytest.approx(21.0, abs=0.05)
    assert t["P2-lomo~none/pooled", "ref_ab_s"] == 0.0
    assert (
        t["P2-lomo/pooled", "all_interval_accuracy_lo"]
        <= t["P2-lomo/pooled", "all_interval_accuracy"]
    )

    d = json.loads((out / "decisions.json").read_text())
    # Estonia's point is judged on the other matches, which the engine gets all right.
    assert d["folds"]["estonia"]["tuning"]["within_bound"]
    assert d["folds"]["estonia"]["tuning"]["all_interval_accuracy"] == pytest.approx(1.0)
    assert d["all"]["tuning"]["all_interval_accuracy"] == pytest.approx(20 / 21, abs=0.003)
    assert d["better_with_teams_swapped"] == []
    (spell,) = d["keeper_spells"]
    assert (spell["window_id"], spell["team"]) == (EST1, "B")
    assert spell["start_s"] == pytest.approx(3.0) and spell["seconds"] == pytest.approx(3.0)
    assert spell["P2-lomo_s"] == pytest.approx({"B": 3.0})
    assert set(d["section_8"]) >= {"all_interval_accuracy", "wrong_confident", "p1_margin"}
    spans = pd.read_csv(out / "wrong_spans.csv")
    assert spans[["window_id", "ref", "pred"]].to_numpy().tolist() == [[EST2, "B", "A"]]
    assert spans.loc[0, "seconds"] == pytest.approx(1.0)
    pred = pd.read_parquet(out / "predictions" / f"{SRB}.parquet")
    # The Serbia window is written under the labels' names.
    assert pred["P2-lomo"].iloc[0] == "A" and pred["P2-lomo"].iloc[-1] == "B"
    card = json.loads((out / "run.json").read_text())
    assert card["team_mapping_sha256"] == pw.mapping_sha256(MAPPING)
    assert card["labels_sha256"] == r["labels"]["sha256"]
    assert card["commercial_status"] == "research-only"


def test_a_window_better_with_swapped_names_is_reported_not_changed(site: Any) -> None:
    call("runs", site)
    wrong = {**MAPPING, SRB: "A"}
    r = {**site[2], "out_dir": site[2]["out_dir"],
         "team_mapping": {"sha256": pw.mapping_sha256(wrong), "engine_a": wrong}}  # fmt: skip
    res = call("score", site, r)
    assert res.decisions["better_with_teams_swapped"] == [SRB]
    t = pd.read_parquet(res.results).set_index(["variant", "metric"])["value"]
    assert t[f"P2-start/{SRB}", "all_interval_accuracy"] == 0.0


def test_each_match_is_scored_at_the_point_chosen_without_it(
    site: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    call("runs", site)
    folds = {"estonia": 1, "serbia2": 0, "venezuela": 0}
    monkeypatch.setattr(pe, "leave_one_match_out", lambda *_: (folds, 0))
    t = pd.read_parquet(call("score", site).results)
    coverage = t[t["metric"] == "known_team_coverage"].set_index("variant")["value"]
    # Point 1 (r_enter 0.3 m) decides nothing, point 0 decides everything.
    assert coverage["P2-lomo/estonia"] == 0.0 and coverage["P2-all/estonia"] == 1.0
    assert coverage["P2-lomo/serbia2"] == coverage["P2-lomo/venezuela"] == 1.0


def test_the_command_line_runs_one_step_at_a_time(
    site: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ws, videos, r = site
    (ws / "configs" / "bench_cli.yaml").write_text(yaml.safe_dump({e.KIND: r}, sort_keys=False))
    (ws / "configs" / "bench_runtime.yaml").write_text(
        (REPO / "configs" / "bench_runtime.yaml").read_text()
    )
    monkeypatch.setenv("BFCV_WORKSPACE", str(ws))
    monkeypatch.setenv("VIDEO_LOCAL_DIR", str(videos))
    monkeypatch.setattr(engine_main, "available_stages", lambda: STAGES)
    assert engine_main.main(["bench", "bench_cli", "--step", "runs"]) == 0
    assert engine_main.main(["bench", "bench_cli", "--step", "inputs"]) == 0
    assert "ball_metres_0.5" in capsys.readouterr().out
    assert engine_main.main(["bench", "bench_cli"]) == 2
    assert "--step" in capsys.readouterr().err
    assert engine_main.main(["bench", "bench_runtime", "--step", "runs"]) == 2
    assert "--step does not apply" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("mapping", "message"),
    [
        ({"sha256": None, "engine_a": {}}, "not confirmed"),
        ({"sha256": None, "engine_a": MAPPING}, "not confirmed"),
        ({"sha256": "0" * 64, "engine_a": MAPPING}, "differs"),
        ({"sha256": pw.mapping_sha256({EST1: "A"}), "engine_a": {EST1: "A"}}, EST2),
    ],
)
def test_no_score_without_the_confirmed_hashed_mapping(
    site: Any, mapping: dict[str, Any], message: str
) -> None:
    call("runs", site)
    with pytest.raises(EngineError, match=message):
        call("score", site, {**site[2], "team_mapping": mapping})


def test_changed_labels_are_refused(site: Any) -> None:
    call("runs", site)
    r = {**site[2], "labels": {**site[2]["labels"]}}
    r["labels"]["sha256"] = {**r["labels"]["sha256"], ann.VIEWS_FILE: "0" * 64}
    with pytest.raises(EngineError, match="views.csv.*5.17"):
        call("inputs", site, r)
