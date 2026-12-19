"""The teams stage (bfcv.engine.teams): parameters, the sampler, features, the fit and its
alignment per shot, the label rules (referee, too few crops, margin, outlier, keeper side
vote), A and B naming, the tracklet_teams contract and the stage in a run across cuts."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
from test_engine_detect import RFDETR_ARM, dets
from test_engine_ingest_shots import GREEN_PARAMS
from test_engine_run import VIDEO, write_registry
from test_engine_track import BYTETRACK

from bfcv import registry
from bfcv.engine import detect, schema, teams
from bfcv.engine.run import (
    EngineConfig,
    EngineError,
    available_stages,
    plan_stages,
    run_engine,
)
from bfcv.eval.results import Revision

REVISION = Revision(commit="0" * 40, dirty=False)
KMEANS = {
    "n_clusters": 2,
    "n_init": 10,
    "random_state": 42,
    "init": "k-means++",
    "max_iter": 300,
    "tol": 1.0e-4,
    "algorithm": "lloyd",
}
COLOUR = {
    "bins": 8,
    "grass_hue_lo": 35,
    "grass_hue_hi": 85,
    "grass_min_sat": 40,
    "grass_min_val": 40,
}
PARAMS: dict[str, Any] = {
    "feature": "colour",
    "kmeans": KMEANS,
    "colour": COLOUR,
    "fit_min_s": 0.2,
    "fit_shot_types": list(schema.SHOT_TYPES),
}


def params(**change: Any) -> teams.TeamParams:
    return teams.TeamParams.from_dict({**PARAMS, **change})


# Parameters ----------------------------------------------------------------------------


def test_parameters_parse_with_defaults() -> None:
    p = params()
    assert p.kinds == ("colour",) and p.scope == "run" and p.crops == 8
    assert p.crop == teams.CropBand(**teams.TORSO)
    assert teams.weights(PARAMS) == ()
    dino = {**PARAMS, "feature": "dinov2", "model": {"dir": "~/m", "sha256": "AB" * 32}}
    assert teams.weights(dino) == ("ab" * 32,)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"feature": "siglip"}, "feature must be"),
        ({"typo": 1}, "unknown keys"),
        ({"feature": "dinov2"}, "needs model"),
        ({"kmeans": {**KMEANS, "n_clusters": 3}}, "two teams"),
        ({"keeper": "side"}, "needs outlier_quantile"),
        ({"scope": "clip"}, "scope must be"),
        ({"margin_min": 1.0}, "margin_min"),
        ({"crops": 20}, "crops"),
        ({"fit_shot_types": ["wide"]}, "unknown shot types"),
        ({"split": {"evidence_s": 1.0, "typo": 1}}, "split"),
        ({"split": {"every_s": 0.4}}, "split"),
        ({"split": {"evidence_s": 1.0}, "scope": "shot"}, "split"),
        ({"split": {"evidence_s": 1.0}, "referee_kit": True}, "split"),
        (
            {"split": {"evidence_s": 1.0}, "keeper": "unknown", "outlier_quantile": 0.9},
            "split",
        ),
    ],
)
def test_bad_parameters_are_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(EngineError, match=message):
        teams.TeamParams.from_dict({**PARAMS, **change})


# Sampler -------------------------------------------------------------------------------


def rows_of(boxes: list[tuple[int, int, float, float, float]]) -> pd.DataFrame:
    """``(frame, track_id, x1, y1, height)``; boxes 20 px wide."""
    df = pd.DataFrame(boxes, columns=["frame", "track_id", "x1_px", "y1_px", "h"])
    df["x2_px"], df["y2_px"] = df["x1_px"] + 20, df["y1_px"] + df["h"]
    return df.drop(columns="h")


def test_candidates_are_evenly_spaced_and_flag_size_and_occlusion() -> None:
    long = [(f, 1, 0.0, 0.0, 60.0) for f in range(1, 41)]
    small = [(f, 2, 100.0, 0.0, 10.0) for f in range(1, 4)]
    # Track 3 stands over track 1's torso on frame 1 only.
    cover = [(1, 3, 0.0, 5.0, 60.0)]
    c = teams.candidates(rows_of(long + small + cover), params(candidates=5, crops=5))
    first = c[c["track_id"] == 1]
    assert first["frame"].tolist() == [1, 11, 21, 30, 40]
    assert c[c["track_id"] == 2]["usable"].tolist() == [False] * 3
    assert first["occluded"].tolist() == [True, False, False, False, False]
    assert c[c["track_id"] == 3]["occluded"].tolist() == [True]


def kit_image(kits: list[tuple[float, tuple[int, int, int]]], size: tuple[int, int] = (120, 200)):
    """A grass frame with 20 by 60 px people at ``x1`` (y1 20) in BGR kit colours."""
    image = np.zeros((*size, 3), dtype=np.uint8)
    image[:] = (0, 160, 0)
    for x1, colour in kits:
        image[20:80, int(x1) : int(x1) + 20] = colour
    return image


WHITE, BLUE, YELLOW = (250, 250, 250), (200, 30, 30), (30, 220, 230)


def test_features_follow_the_kit_and_tracklets_average_their_crops() -> None:
    rows = rows_of([(f, t, 30.0 * t, 20.0, 60.0) for f in range(1, 6) for t in (1, 2)])
    p = params(crops=3)
    cands = teams.candidates(rows, p)
    image = kit_image([(30.0, WHITE), (60.0, BLUE)])
    feats = teams.crop_features(
        cands, ((f, image) for f in range(1, 6)), ("colour", "hsv"), p, teams.Embedder(p)
    )
    ids, x, n = teams.tracklet_features(cands, feats, p)
    assert ids.tolist() == [1, 2] and n.tolist() == [3, 3]
    assert np.allclose(np.linalg.norm(x, axis=1), 1.0)
    assert np.linalg.norm(x[0] - x[1]) > 0.5
    # HSV: white has no saturation, blue a lot.
    assert feats["hsv"][cands["track_id"] == 1][:, 1].max() < 20
    assert feats["hsv"][cands["track_id"] == 2][:, 1].min() > 100


# Fit and labels ------------------------------------------------------------------------


def two_teams(n: int = 6, rng: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``2n`` features around (0, 0) and (10, 10), ids 0 .. 2n-1, team 0 first."""
    g = np.random.default_rng(rng)
    x = np.vstack([g.normal(0, 0.3, (n, 2)), g.normal(10, 0.3, (n, 2))])
    return np.arange(2 * n, dtype=np.int64), x


def fit(x: np.ndarray, ids: np.ndarray, role: list[str] | None = None, **change: Any):
    shots = change.pop("_shots", None)
    p = params(**change)
    role = role or ["player"] * len(ids)
    f = teams.fit_teams(
        ids,
        x,
        role,
        np.ones(len(ids), dtype=bool),
        np.zeros(len(ids), dtype=np.int64) if shots is None else shots,
        p,
    )
    return f, p


def test_two_kits_split_and_a_is_the_cluster_of_the_smallest_id() -> None:
    ids, x = two_teams()
    f, p = fit(x[::-1].copy(), ids)  # team 0's points now have the largest ids
    lab = teams.label(f, ["player"] * len(ids), np.full(len(ids), 8), p)
    assert set(lab["reason"]) == {"kit"}
    assert lab.loc[lab["track_id"] == 0, "team"].item() == "A"
    assert lab["team"].tolist() == ["A"] * 6 + ["B"] * 6
    assert lab["team_conf_raw"].between(0.9, 1.0).all()


def test_label_rules_in_order() -> None:
    ids, x = two_teams()
    x = np.vstack([x, [[5.0, 5.0]], [[0.0, 0.0]], [[0.1, 0.1]]])
    ids = np.arange(len(x), dtype=np.int64)
    role = ["player"] * 14 + ["referee"]
    n = np.full(len(ids), 8)
    n[13] = 1  # too few crops at n_min 2
    f, p = fit(x, ids, role, n_min=2, margin_min=0.2)
    lab = teams.label(f, role, n, p).set_index("track_id")
    assert lab.loc[12, ["team", "reason"]].tolist() == ["unknown", "low_margin"]
    assert lab.loc[13, ["team", "reason"]].tolist() == ["unknown", "few_crops"]
    assert lab.loc[14, ["team", "role", "reason"]].tolist() == [
        "referee",
        "referee",
        "referee_class",
    ]
    assert (lab.loc[:11, "reason"] == "kit").all()
    schema.validate("tracklet_teams", table_of(lab.reset_index()))


def test_a_tracklet_without_feature_is_few_crops() -> None:
    ids, x = two_teams()
    x = np.vstack([x, [[np.nan, np.nan]]])
    ids = np.arange(len(x), dtype=np.int64)
    n = np.r_[np.full(12, 8), 0]
    f, p = fit(x, ids)
    lab = teams.label(f, ["player"] * 13, n, p).set_index("track_id")
    assert lab.loc[12, "reason"] == "few_crops" and np.isnan(lab.loc[12, "team_conf_raw"])


def test_no_fit_without_two_fittable_tracklets() -> None:
    ids, x = two_teams(1)
    f, p = fit(x[:1], ids[:1])
    lab = teams.label(f, ["player"], np.array([8]), p)
    assert lab["reason"].tolist() == ["no_fit"] and lab["team"].tolist() == ["unknown"]


def test_referee_kit_takes_a_player_nearer_the_referees() -> None:
    ids, x = two_teams()
    x = np.vstack([x, [[20.0, -10.0]], [[20.2, -10.1]]])
    ids = np.arange(len(x), dtype=np.int64)
    role = ["player"] * 13 + ["referee"]
    f, p = fit(x, ids, role, referee_kit=True)
    lab = teams.label(f, role, np.full(14, 8), p).set_index("track_id")
    assert lab.loc[12, ["team", "role", "reason"]].tolist() == ["referee", "referee", "referee_kit"]
    assert (lab.loc[:11, "reason"] == "kit").all()


def test_an_outlier_is_unknown_or_takes_the_side_vote() -> None:
    ids, x = two_teams(10)
    x = np.vstack([x, [[30.0, 30.0]]])
    ids = np.arange(len(x), dtype=np.int64)
    role = ["player"] * 21
    f, p = fit(x, ids, role, outlier_quantile=0.95, keeper="unknown")
    lab = teams.label(f, role, np.full(21, 8), p).set_index("track_id")
    assert lab.loc[20, ["team", "role", "reason"]].tolist() == ["unknown", "unknown", "outlier"]
    _, p_side = fit(x, ids, role, outlier_quantile=0.95, keeper="side")
    asked: list[Any] = []

    def vote(kit: dict[int, str], targets: list[int]) -> dict[int, str | None]:
        asked.append((dict(kit), list(targets)))
        return {20: "B"}

    lab = teams.label(f, role, np.full(21, 8), p_side, vote).set_index("track_id")
    assert lab.loc[20, ["team", "role", "reason"]].tolist() == ["B", "goalkeeper", "keeper_side"]
    # The fit set's own farthest tracklets are over the quantile too, by construction.
    assert 20 in asked[0][1] and 20 not in asked[0][0]
    # keeper none keeps the nearest team.
    _, p_none = fit(x, ids, role, outlier_quantile=0.95, keeper="none")
    lab = teams.label(f, role, np.full(21, 8), p_none).set_index("track_id")
    assert lab.loc[20, "reason"] == "kit"


def test_side_vote_takes_the_nearer_team_median_and_needs_a_clear_majority() -> None:
    rows = []
    for frame in range(1, 11):
        rows += [(frame, t, 100.0 + t) for t in (1, 2, 3)]  # team A on the left
        rows += [(frame, t, 800.0 + t) for t in (4, 5, 6)]  # team B on the right
        rows.append((frame, 9, 50.0 if frame <= 8 else 900.0))  # the keeper
    df = pd.DataFrame(rows, columns=["frame", "track_id", "foot_x_px"])
    kit = {1: "A", 2: "A", 3: "A", 4: "B", 5: "B", 6: "B"}
    assert teams.side_vote(df, kit, [9], 3, 0.7) == {9: "A"}
    assert teams.side_vote(df, kit, [9], 3, 0.9) == {9: None}
    assert teams.side_vote(df, kit, [9], 4, 0.7) == {9: None}  # too few players per team


def test_per_shot_fit_is_aligned_to_the_run_clusters() -> None:
    # Shot 1's kits are shifted (other light): its own fit separates them, the run fit
    # does too, and the shot's clusters keep the run's names.
    ids, x0 = two_teams(8, rng=1)
    _, x1 = two_teams(8, rng=2)
    x1 = x1 + np.array([3.0, 0.0])
    x = np.vstack([x0, x1])
    ids = np.arange(len(x), dtype=np.int64)
    shots = np.r_[np.zeros(16, dtype=np.int64), np.ones(16, dtype=np.int64)]
    f_run, p_run = fit(x, ids, _shots=shots)
    f_shot, p_shot = fit(x, ids, scope="shot", _shots=shots)
    run = teams.label(f_run, ["player"] * 32, np.full(32, 8), p_run)["team"].tolist()
    shot = teams.label(f_shot, ["player"] * 32, np.full(32, 8), p_shot)["team"].tolist()
    expected = (["A"] * 8 + ["B"] * 8) * 2
    assert run == expected and shot == expected


# Contract ------------------------------------------------------------------------------


def table_of(lab: pd.DataFrame) -> pd.DataFrame:
    df = lab.copy()
    df.insert(0, "run_id", "r")
    df.insert(1, "shot_id", 0)
    df.insert(3, "first_frame", 1)
    df.insert(4, "last_frame", 5)
    return df[schema.TRACKLET_TEAMS.names]


def test_the_contract_ties_team_role_and_reason() -> None:
    ids, x = two_teams()
    f, p = fit(x, ids)
    good = table_of(teams.label(f, ["player"] * 12, np.full(12, 8), p))
    schema.validate("tracklet_teams", good)
    for change, message in (
        ({"team": "referee"}, "role referee"),
        ({"team": "unknown"}, "reason says why"),
        ({"reason": "low_margin"}, "reason says why"),
        ({"last_frame": 0}, "last_frame"),
    ):
        bad = good.copy()
        for k, v in change.items():
            bad.loc[0, k] = v
        with pytest.raises(schema.SchemaError, match=message):
            schema.validate("tracklet_teams", bad)
    dup = pd.concat([good, good.iloc[:1]], ignore_index=True)
    with pytest.raises(schema.SchemaError):
        schema.validate("tracklet_teams", dup)


def test_the_contract_allows_parts_of_a_cut_tracklet_that_do_not_overlap() -> None:
    ids, x = two_teams()
    f, p = fit(x, ids)
    whole = table_of(teams.label(f, ["player"] * 12, np.full(12, 8), p))
    part = whole.iloc[:1].assign(first_frame=4, last_frame=5)
    cut = pd.concat([whole, part], ignore_index=True)
    with pytest.raises(schema.SchemaError, match="overlap"):
        schema.validate("tracklet_teams", cut)
    cut.loc[0, "last_frame"] = 3
    schema.validate("tracklet_teams", cut)
    cut.loc[len(cut) - 1, "shot_id"] = 1
    with pytest.raises(schema.SchemaError, match="two shots"):
        schema.validate("tracklet_teams", cut)


# The stage in a run --------------------------------------------------------------------

# Three shots at 50 fps (green, red, green background: two cuts), five people standing
# still at fixed places: two white, two blue and a yellow referee; in the red shot the
# white and blue kits change places.
POSITIONS = (20.0, 50.0, 80.0, 110.0, 150.0)
SHOT_KITS = (
    (WHITE, WHITE, BLUE, BLUE, YELLOW),
    (BLUE, BLUE, WHITE, WHITE, YELLOW),
    (WHITE, WHITE, BLUE, BLUE, YELLOW),
)
SHOT_FRAMES = (40, 30, 50)
BACKGROUNDS = ((0, 200, 0), (0, 0, 200), (0, 200, 0))


def write_kit_video(path: Path, change: tuple[int, int, int] | None = None) -> None:
    """``change``: from frame ``change[2]`` of shot ``change[0]`` on, the person at place
    ``change[1]`` wears the other team's kit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (200, 120))
    for shot, (kits, n, bg) in enumerate(zip(SHOT_KITS, SHOT_FRAMES, BACKGROUNDS, strict=True)):
        image = np.zeros((120, 200, 3), dtype=np.uint8)
        image[:] = bg
        for x1, colour in zip(POSITIONS, kits, strict=True):
            image[20:80, int(x1) : int(x1) + 20] = colour
        for i in range(n):
            if change is not None and (shot, i) == (change[0], change[2]):
                x1 = int(POSITIONS[change[1]])
                image[20:80, x1 : x1 + 20] = BLUE if kits[change[1]] == WHITE else WHITE
            writer.write(image)
    writer.release()


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    workspace, videos = tmp_path / "ws", tmp_path / "videos"
    write_kit_video(videos / VIDEO)
    write_registry(workspace / registry.REGISTRY_DIR)
    boxes = [[x, 20.0, x + 20.0, 80.0] for x in POSITIONS]
    monkeypatch.setattr(
        detect,
        "build_detector",
        lambda arm, device: lambda image: dets(boxes, [0.9] * 5, [0, 0, 0, 0, 2]),
    )
    return {"workspace": workspace, "videos": videos}


def engine_run(ws: dict[str, Any], team_params: dict[str, Any]) -> Any:
    shots = copy.deepcopy(GREEN_PARAMS)
    shots["main_camera"]["green_share_min"] = 0.3
    stages = {
        "ingest": {},
        "shots": shots,
        "detect": {"arm": RFDETR_ARM},
        "track": BYTETRACK,
        "teams": team_params,
    }
    cfg = EngineConfig.from_dict("synthetic", {"video": VIDEO, "stages": stages})
    return run_engine(cfg, ws["workspace"], ws["videos"], available_stages(), REVISION)


def test_the_stage_is_registered_and_needs_tracking() -> None:
    assert available_stages()["teams"] is teams.TEAMS
    stages = {"ingest": {}, "shots": GREEN_PARAMS, "detect": {"arm": RFDETR_ARM}, "teams": PARAMS}
    cfg = EngineConfig.from_dict("x", {"video": VIDEO, "stages": stages})
    with pytest.raises(EngineError, match="needs"):
        plan_stages(cfg, available_stages())


@pytest.mark.parametrize("feature", ["colour", "hsv"])
def test_the_stage_keeps_a_and_b_across_cuts(ws: dict[str, Any], feature: str) -> None:
    result = engine_run(ws, {**PARAMS, "feature": feature})
    out = schema.read_table("tracklet_teams", result.run_dir / "teams")
    tracklets = schema.read_table("tracklets", result.run_dir / "track")
    shots = schema.read_table("shots", result.run_dir / "shots")
    assert len(shots) == 3
    assert sorted(out["track_id"]) == sorted(tracklets["track_id"].unique())
    place = tracklets.groupby("track_id")["x1_px"].first().round().astype(int)
    out = out.assign(place=out["track_id"].map(place))
    kit = {}
    for row in out.itertuples(index=False):
        k = SHOT_KITS[row.shot_id][POSITIONS.index(float(row.place))]
        kit.setdefault(k, set()).add(row.team)
    assert kit[YELLOW] == {"referee"}
    assert len(kit[WHITE]) == 1 and len(kit[BLUE]) == 1 and kit[WHITE] != kit[BLUE]
    assert kit[WHITE] | kit[BLUE] == {"A", "B"}
    # Cached on a second run.
    again = engine_run(ws, {**PARAMS, "feature": feature})
    assert [s.cache_hit for s in again.stages if s.name == "teams"] == [True]


def test_the_stage_cuts_a_track_that_changes_kit_only_with_split_set(
    ws: dict[str, Any],
) -> None:
    # In the third shot the person at the first place changes from white to blue half way.
    write_kit_video(ws["videos"] / VIDEO, change=(2, 0, 25))
    split = {"evidence_s": 0.2, "every_s": 0.05}
    off = engine_run(ws, PARAMS)
    whole = schema.read_table("tracklet_teams", off.run_dir / "teams")
    assert whole["track_id"].is_unique
    on = engine_run(ws, {**PARAMS, "split": split})
    out = schema.read_table("tracklet_teams", on.run_dir / "teams")
    tracklets = schema.read_table("tracklets", on.run_dir / "track")
    parts = out[out["track_id"].duplicated(keep=False)].sort_values("first_frame")
    assert len(parts) == 2 and set(parts["shot_id"]) == {2}
    own = tracklets[tracklets["track_id"] == parts["track_id"].iloc[0]]
    assert set(own["x1_px"].round()) == {POSITIONS[0]}
    assert set(parts["team"]) == {"A", "B"}
    first, second = parts.iloc[0], parts.iloc[1]
    assert first["first_frame"] == own["frame"].min()
    assert second["last_frame"] == own["frame"].max()
    start = own.loc[own["t_s"] >= (40 + 30 + 25) / 50 - 1e-6, "frame"].min()
    assert second["first_frame"] - first["last_frame"] == 1
    assert abs(second["first_frame"] - start) <= 2
    # Every other tracklet is exactly as without the cut.
    cols = [c for c in out.columns if c != "run_id"]
    other = out[~out["track_id"].isin(parts["track_id"])][cols].reset_index(drop=True)
    same = whole[~whole["track_id"].isin(parts["track_id"])][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(other, same)


# Cutting a tracklet where its kit changes ------------------------------------------------


def cuts(scores: list[float], evidence_s: float = 1.0, every_s: float = 0.4) -> list[int]:
    return teams.change_points(np.array(scores), teams.SplitParams(evidence_s, every_s))


def test_a_kit_that_changes_and_stays_is_cut_at_the_change() -> None:
    assert cuts([1.0] * 5 + [-1.0] * 4) == [5]
    assert cuts([-0.8] * 6 + [0.9] * 6) == [6]
    assert cuts([1.0] * 5 + [-1.0] * 10 + [1.0] * 5) == [5, 15]


def test_one_odd_crop_or_a_short_change_is_not_cut() -> None:
    assert cuts([]) == []
    assert cuts([1.0] * 10) == []
    assert cuts([1.0] * 5 + [-50.0] + [1.0] * 5) == []  # however far off it lies
    assert cuts([1.0] * 5 + [-50.0]) == []
    assert cuts([1.0] * 5 + [-1.0] * 2) == []  # 0.8 s of 1 s
    assert cuts([1.0] * 5 + [-1.0] * 4, evidence_s=2.0) == []  # 1.6 s of 2 s


def test_weak_evidence_needs_a_longer_stretch() -> None:
    assert cuts([1.0] * 5 + [-0.5] * 4) == []  # 0.8 s of clear evidence
    assert cuts([1.0] * 5 + [-0.5] * 6) == [5]  # 1.2 s


def test_crops_score_plus_one_at_team_a_and_minus_one_at_team_b() -> None:
    ids, x = two_teams()
    f, _ = fit(x, ids)
    a, b = x[:6].mean(axis=0), x[6:].mean(axis=0)
    s = teams.kit_scores(f, np.vstack([a, b, (a + b) / 2]))
    assert s == pytest.approx([1.0, -1.0, 0.0])


def test_parts_are_placed_in_the_same_fit_without_moving_the_others() -> None:
    ids, x = two_teams()
    f, p = fit(x, ids)
    before = teams.label(f, ["player"] * 12, np.full(12, 8), p)
    # Tracklet 3 (team A) is cut: its second part wears team B's kit.
    g = teams.place_parts(f, np.array([3, 100]), np.vstack([x[0], x[7]]))
    after = teams.label(g, ["player"] * 13, np.full(13, 8), p).set_index("track_id")
    assert after.loc[3, "team"] == "A" and after.loc[100, "team"] == "B"
    assert not after.loc[100, "fitted"]
    same = [t for t in ids if t != 3]
    pd.testing.assert_frame_equal(after.loc[same], before.set_index("track_id").loc[same])


def test_the_cut_lies_midway_between_the_two_crops_and_gives_new_ids() -> None:
    frames = np.array([0, 10, 20, 30, 40, 50])
    assert teams.cut_frames(frames, [3]) == [26]
    rows = pd.DataFrame({"track_id": [1, 1, 1, 2, 1, 1], "frame": [24, 25, 26, 26, 27, 60]})
    ids, parent = teams.cut_ids(rows["track_id"], rows["frame"], {1: [26, 60]}, 7)
    assert ids.tolist() == [1, 1, 7, 2, 7, 8]
    assert parent == {7: 1, 8: 1}


def test_sampling_every_few_tenths_of_a_second_skips_tracklets_too_short_to_cut() -> None:
    rows = rows_of([(f, 0, 10.0, 10.0, 60.0) for f in range(101)])
    short = rows_of([(f, 1, 100.0, 10.0, 60.0) for f in range(20)])
    both = pd.concat([rows, short], ignore_index=True)
    c = teams.split_candidates(both, params(), teams.SplitParams(1.0, 0.4), fps=25.0)
    assert set(c["track_id"]) == {0}
    assert c["frame"].tolist() == list(range(0, 101, 10))


@pytest.mark.parametrize("bad", [(0.0, 0.4), (1.0, 0.0), (0.3, 0.4)])
def test_bad_split_parameters_are_refused(bad: tuple[float, float]) -> None:
    with pytest.raises(EngineError, match="split"):
        teams.SplitParams(*bad)
