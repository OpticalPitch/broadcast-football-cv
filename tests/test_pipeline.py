"""End to end against the thesis ``run_optimized_clip`` and ``run_pc_soccana_tvcalib``,
with scripted detectors.

The same fake YOLO output goes through the verbatim thesis code and through the
port. Everything after the detector (tracking output handling, HSV, KMeans,
consensus, projection, row building, frame and homography skips) must agree
exactly.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from fake_yolo import FakeYolo
from thesis_ref.calibration import load_tvcalib_lookup
from thesis_ref.run_optimized_pipeline import run_optimized_clip
from thesis_ref.run_pc_soccana_tvcalib import pitch_control_table
from ultralytics.cfg import get_cfg

from bfcv.ball import ClickFallbackLocator, GatedBallLocator, ThesisBallLocator
from bfcv.calibration import TVCalibCache, project_points, valid_by_frame
from bfcv.detection import UltralyticsTracker
from bfcv.interfaces import BallPosition, BallTrack, Detections, Homographies, Tracks
from bfcv.io import BallClick, ClipInfo
from bfcv.pipeline import (
    BALL_COLUMNS,
    BALL_TRACK_COLUMNS,
    BallFallbackConfig,
    BallStage,
    PipelineConfig,
    Stages,
    load_config,
    run_clip,
)
from bfcv.team import HsvKMeansTeamAssigner

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs" / "thesis_baseline.yaml"
WIDTH, HEIGHT = 320, 240
H_COLUMNS = ["h00", "h01", "h02", "h10", "h11", "h12", "h20", "h21", "h22"]


def _world_to_image(rng: np.random.Generator) -> np.ndarray:
    """Inverse of a pixel -> centred-pitch map that roughly fills the pitch."""
    image_to_world = np.array(
        [
            [105 / WIDTH * rng.uniform(0.9, 1.1), rng.uniform(-0.01, 0.01), -52.5],
            [rng.uniform(-0.01, 0.01), 68 / HEIGHT * rng.uniform(0.9, 1.1), -34.0],
            [rng.uniform(-1e-4, 1e-4), rng.uniform(-1e-4, 1e-4), 1.0],
        ]
    )
    return np.linalg.inv(image_to_world)


def _make_clip(root: Path, n_frames: int, seed: int) -> tuple[ClipInfo, Path]:
    """A clip with gaps: no label entry, no JPEG, no homography, a NaN homography."""
    rng = np.random.default_rng(seed)
    clip_path = root / "valid" / f"SNGS-{seed:03d}"
    (clip_path / "img1").mkdir(parents=True)
    images = []
    for frame in range(1, n_frames + 1):
        if frame != 5:
            images.append({"file_name": f"{frame:06d}.jpg", "image_id": f"{seed}{frame:06d}"})
        if frame != 7:
            image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            for _ in range(12):  # colour blocks so KMeans has structure
                x, y = rng.integers(0, WIDTH), rng.integers(0, HEIGHT)
                image[y : y + 60, x : x + 40] = rng.integers(0, 256, 3)
            image += rng.integers(0, 20, size=image.shape, dtype=np.uint8)
            cv2.imwrite(str(clip_path / "img1" / f"{frame:06d}.jpg"), image)
    labels = {"info": {"action_class": "Corner"}, "images": images}
    (clip_path / "Labels-GameState.json").write_text(json.dumps(labels))

    rows = []
    for frame in range(1, n_frames + 1):
        if frame == 9:
            continue
        H = np.full((3, 3), np.nan) if frame == 11 else _world_to_image(rng)
        rows.append(
            {"split": "valid", "clip_id": clip_path.name, "frame_idx": frame}
            | dict(zip(H_COLUMNS, H.ravel(), strict=True))
        )
    cache_dir = root / f"cache-{seed}"
    cache_dir.mkdir()
    pd.DataFrame(rows).to_parquet(cache_dir / "homographies_tvcalib.parquet", index=False)

    clip = ClipInfo("valid", clip_path.name, clip_path, "Corner", 375)
    return clip, cache_dir


def _stages(cfg: PipelineConfig, cache_dir: Path, seed: int) -> tuple[Stages, FakeYolo, FakeYolo]:
    player_model = FakeYolo(seed, WIDTH, HEIGHT)
    ball_model = FakeYolo(seed + 1000, WIDTH, HEIGHT)
    ball = BallStage(
        detector=UltralyticsTracker(ball_model, cfg.ball_tracker),
        locator=ThesisBallLocator(cfg.ball),
        max_frame=cfg.fitting_window,
    )
    stages = Stages(
        calibrator=TVCalibCache(cache_dir / "homographies_tvcalib.parquet"),
        player=UltralyticsTracker(player_model, cfg.player_tracker),
        teams=HsvKMeansTeamAssigner(cfg.team),
        ball=dict.fromkeys(cfg.actions, ball),
    )
    return stages, player_model, ball_model


@pytest.mark.parametrize(("seed", "n_frames"), [(1, 45), (2, 60), (3, 12)])
def test_clip_rows_match_thesis(tmp_path: Path, seed: int, n_frames: int) -> None:
    cfg = load_config(CONFIG)
    clip, cache_dir = _make_clip(tmp_path, n_frames, seed)

    thesis_player = FakeYolo(seed, WIDTH, HEIGHT)
    thesis_ball = FakeYolo(seed + 1000, WIDTH, HEIGHT)
    clip_series = pd.Series(
        {
            "split": clip.split,
            "clip_id": clip.clip_id,
            "clip_path": str(clip.clip_path),
            "action_class": clip.action_class,
        }
    )
    expected_rows, expected_ball, reason = run_optimized_clip(
        clip_series, thesis_player, thesis_ball, load_tvcalib_lookup(cache_dir)
    )
    assert reason is None
    expected = pd.DataFrame(expected_rows)

    stages, player_model, ball_model = _stages(cfg, cache_dir, seed)
    run = run_clip(clip, stages, cfg)
    assert run.skip_reason is None

    assert len(expected) > 5
    assert set(expected["team_kmeans"]) >= {0, 1, -1}
    pd.testing.assert_frame_equal(run.detections, expected, check_exact=True)

    assert len(expected_ball) == 1
    assert expected_ball["n_raw_detections"].item() > 1
    pd.testing.assert_frame_equal(run.ball, expected_ball, check_exact=True)

    expected_pc = pitch_control_table(expected, expected_ball)
    assert len(expected_pc) > 0
    pd.testing.assert_frame_equal(run.pitch_control, expected_pc, check_exact=True)

    # Same detector calls, same arguments. The port also passes augment and
    # agnostic_nms to the ball model; those must be the ultralytics defaults.
    assert player_model.calls == thesis_player.calls
    defaults = get_cfg()
    assert len(ball_model.calls) == len(thesis_ball.calls)
    for ours, theirs in zip(ball_model.calls, thesis_ball.calls, strict=True):
        extra = {k: v for k, v in ours.items() if k not in theirs}
        assert {k: v for k, v in ours.items() if k in theirs} == theirs
        assert extra == {"augment": defaults.augment, "agnostic_nms": defaults.agnostic_nms}


def test_clip_without_homographies_is_skipped_like_thesis(tmp_path: Path) -> None:
    cfg = load_config(CONFIG)
    clip, _ = _make_clip(tmp_path, 20, seed=4)
    _other, cache_dir = _make_clip(tmp_path, 5, seed=5)  # cache without this clip
    clip_series = pd.Series(
        {"split": clip.split, "clip_id": clip.clip_id, "clip_path": str(clip.clip_path)}
    )
    _rows, _ball, expected_reason = run_optimized_clip(
        clip_series,
        FakeYolo(4, WIDTH, HEIGHT),
        FakeYolo(1004, WIDTH, HEIGHT),
        load_tvcalib_lookup(cache_dir),
    )
    stages, _, _ = _stages(cfg, cache_dir, 4)
    run = run_clip(clip, stages, cfg)
    assert run.detections.empty and run.ball.empty and run.pitch_control.empty
    assert run.skip_reason == expected_reason == "no valid PC frames (homog_fail=17)"


def test_config_is_thesis_baseline() -> None:
    cfg = load_config(CONFIG)
    assert cfg.name == "thesis_baseline"
    assert cfg.player_tracker.classes == (0, 2)
    assert (cfg.player_tracker.conf, cfg.player_tracker.imgsz) == (0.25, 1280)
    assert cfg.player_tracker.augment and cfg.player_tracker.agnostic_nms
    assert (cfg.ball_tracker.classes, cfg.ball_tracker.conf) == ((1,), 0.15)
    assert cfg.weights.revision == "305936007fe7d19ea528d73d08ccd7e70d088adf"
    km = cfg.team.kmeans
    assert (km.n_clusters, km.n_init, km.random_state) == (3, 10, 42)
    assert (cfg.ball.max_interp_gap, cfg.ball.rest_frame, cfg.ball.rest_window_end) == (5, 1, 5)
    pc = cfg.pitch_control
    assert (pc.track, pc.grid_nx, pc.grid_ny) == ("soccana_tvcalib", 60, 40)
    assert (pc.max_speed, pc.reaction_time, pc.sigma) == (5.0, 0.7, 0.45)


def test_team_method_picks_the_config() -> None:
    from bfcv.team import HsvKMeansConfig
    from bfcv.team_embedding import EmbeddingTeamConfig

    assert isinstance(load_config(CONFIG).team, HsvKMeansConfig)
    for name in ("pipeline_teams_siglip", "pipeline_teams_dinov2"):
        a1 = load_config(REPO_ROOT / "configs" / f"{name}.yaml")
        assert isinstance(a1.team, EmbeddingTeamConfig)
        assert a1.team.kmeans.n_clusters == 2


def test_unknown_team_method_raises() -> None:
    import yaml

    with open(CONFIG) as f:
        d = yaml.safe_load(f)
    d["team"]["method"] = "jersey_numbers"
    with pytest.raises(ValueError, match="team.method"):
        PipelineConfig.from_dict("x", d)


@pytest.mark.parametrize("name", ["pipeline_teams_siglip", "pipeline_teams_dinov2"])
def test_a1_config_differs_from_thesis_only_in_team_and_outputs(name: str) -> None:
    import yaml

    with open(CONFIG) as f:
        thesis = yaml.safe_load(f)
    with open(REPO_ROOT / "configs" / f"{name}.yaml") as f:
        a1 = yaml.safe_load(f)
    changed = {k for k in thesis.keys() | a1.keys() if thesis.get(k) != a1.get(k)}
    # num_threads (2026-11-21) is set in the thesis config, not in the A1 configs.
    assert changed - {"num_threads"} == {"team", "outputs"}


class _RecordingBallDetector:
    """Ball ``Tracker`` stub: one box per frame, records the frames it saw."""

    def __init__(self) -> None:
        self.frames: list[int] = []
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def update(self, image: np.ndarray, frame_idx: int) -> Tracks:
        self.frames.append(frame_idx)
        detections = Detections(
            frame_idx=np.array([frame_idx], dtype=np.int64),
            bbox_xyxy_px=np.array([[100.0, 100.0, 102.0, 102.0]]),
            score=np.array([0.5]),
            class_id=np.array([1], dtype=np.int64),
        )
        return Tracks(detections, np.array([-1], dtype=np.int64))


class _RecordingLocator:
    def __init__(self) -> None:
        self.frames: list[int] = []

    def locate(
        self, clip_id: str, detections: Detections, homographies: Homographies
    ) -> BallPosition | None:
        self.frames = detections.frame_idx.tolist()
        return BallPosition(clip_id, 50.0, 34.0, len(detections), 0, autonomous=True)


def test_action_class_picks_the_ball_stage(tmp_path: Path) -> None:
    cfg = load_config(CONFIG)
    clip, cache_dir = _make_clip(tmp_path, 45, seed=6)  # a Corner clip
    corner = BallStage(_RecordingBallDetector(), _RecordingLocator(), max_frame=12)
    free_kick = BallStage(_RecordingBallDetector(), _RecordingLocator(), max_frame=12)
    stages = Stages(
        calibrator=TVCalibCache(cache_dir / "homographies_tvcalib.parquet"),
        player=UltralyticsTracker(FakeYolo(6, WIDTH, HEIGHT), cfg.player_tracker),
        teams=HsvKMeansTeamAssigner(cfg.team),
        ball={"Corner": corner, "Direct free-kick": free_kick},
    )

    run = run_clip(clip, stages, cfg)

    assert run.skip_reason is None
    assert (run.ball["x_pitch"].item(), run.ball["y_pitch"].item()) == (50.0, 34.0)
    # Frames 1..max_frame with an image (5 has no label, 7 no JPEG) ...
    assert corner.detector.frames == [1, 2, 3, 4, 6, 8, 9, 10, 11, 12]
    assert corner.detector.resets == 1
    # ... and a valid homography (9 has none, 11 is NaN) reach the locator.
    assert corner.locator.frames == [1, 2, 3, 4, 6, 8, 10, 12]
    assert free_kick.detector.frames == [] and free_kick.detector.resets == 0


def _raw_config(name: str) -> dict:
    import yaml

    with open(REPO_ROOT / "configs" / f"{name}.yaml") as f:
        return yaml.safe_load(f)


def test_a2_config_differs_from_a1_only_in_ball_stage_and_outputs() -> None:
    a1, a2 = _raw_config("pipeline_teams_dinov2"), _raw_config("pipeline_corner_ball_tiles")
    changed = {k for k in a1.keys() | a2.keys() if a1.get(k) != a2.get(k)}
    assert changed == {"ball_tracker", "ball_detector", "outputs"}

    cfg = load_config(REPO_ROOT / "configs" / "pipeline_corner_ball_tiles.yaml")
    assert cfg.ball_tracker is None and cfg.ball_detector is not None
    bd = cfg.ball_detector
    assert (bd.predict.conf, bd.predict.imgsz, bd.max_frame, bd.pitch_margin_m) == (
        0.25,
        1280,
        31,
        2.0,
    )
    corner, free_kick = bd.by_action["Corner"], bd.by_action["Direct free-kick"]
    assert corner.tiles is not None and corner.tiles.tile_px == 640
    assert corner.corner_radius_m == 3.0
    assert free_kick.tiles is None and free_kick.corner_radius_m is None


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda d: d.pop("ball_detector"), "exactly one"),
        (
            lambda d: d.update(ball_tracker=_raw_config("thesis_baseline")["ball_tracker"]),
            "exactly one",
        ),
        (lambda d: d["ball_detector"]["by_action"].pop("Corner"), "Corner"),
    ],
)
def test_bad_ball_stage_config_raises(edit, match: str) -> None:
    d = _raw_config("pipeline_corner_ball_tiles")
    edit(d)
    with pytest.raises(ValueError, match=match):
        PipelineConfig.from_dict("x", d)


def test_player_pitch_margin_keeps_only_extra_off_pitch_players(tmp_path: Path) -> None:
    import dataclasses

    strict_cfg = load_config(CONFIG)
    assert strict_cfg.player_pitch_margin_m == 0.0
    wide_cfg = dataclasses.replace(strict_cfg, player_pitch_margin_m=20.0)
    clip, cache_dir = _make_clip(tmp_path, 30, seed=7)

    strict = run_clip(clip, _stages(strict_cfg, cache_dir, 7)[0], strict_cfg).detections
    wide = run_clip(clip, _stages(wide_cfg, cache_dir, 7)[0], wide_cfg).detections

    key = ["frame_idx", "x1_px", "y1_px", "x2_px", "y2_px", "is_referee"]
    merged = wide.merge(strict, on=key, how="left", indicator=True, suffixes=("", "_strict"))
    assert len(merged) == len(wide)
    assert (merged["_merge"] == "both").sum() == len(strict)  # strict rows are a subset
    extra = merged[merged["_merge"] == "left_only"]
    assert len(extra) > 0 and not extra["is_referee"].any()
    x, y = extra["x_m"], extra["y_m"]
    off = (x < 0) | (x > 105) | (y < 0) | (y > 68)
    inside = x.between(-20, 125) & y.between(-20, 88)
    assert off.all() and inside.all()
    pd.testing.assert_frame_equal(
        wide[wide["is_referee"]].reset_index(drop=True),
        strict[strict["is_referee"]].reset_index(drop=True),
    )


def _pipeline_config_paths() -> list[Path]:
    """Every set-piece pipeline config (``pipeline_*`` and ``thesis_baseline``). Left out:
    ``touch_*`` are touch configs without a pipeline, ``pipeline_video_*`` run on video files
    (``test_video.py``), ``heldout_*`` are ``pipeline_attack_fallback`` on every labelled clip
    (``test_heldout.py``), ``detector_*`` cut shots and frames, train a detector or score
    detectors (``test_cli_shots.py``, ``test_cli_dataset.py``, ``test_training.py``,
    ``test_detector_round.py``), ``pipeline_rfdetr_*`` are ``pipeline_team_colour`` with
    another detector backend (``test_pipeline_rfdetr.py``), ``lines_*`` train and score the
    line segmenter (``test_lines.py``), ``soccertrack_*`` and ``setpiece_*`` are SoccerTrack
    v2 runs and set-piece reports (``test_pilot_report.py``), ``explore_*`` are explorations
    on video files, outside the plan's numbers
    (``test_explore_configs_are_a2_team_colour_on_video``), ``engine_*`` are research engine
    runs (``test_engine_ingest_shots.py``), and ``bench_*`` engine benchmarks
    (``test_engine_detect.py``). ``configs/README.md`` explains the prefixes."""
    paths = sorted((REPO_ROOT / "configs").glob("*.yaml"))
    left_out = (
        "touch_",
        "pipeline_video_",
        "pipeline_rfdetr_",
        "heldout_",
        "detector_",
        "lines_",
        "soccertrack_",
        "setpiece_",
        "explore_",
        "engine_",
        "bench_",
    )
    return [p for p in paths if not p.stem.startswith(left_out)]


def test_explore_configs_are_pipeline_team_colour_on_video() -> None:
    """An exploration runs ``pipeline_team_colour`` unchanged on video files: only its own
    homography table, its outputs and its ``videos`` and ``calibration`` sections differ,
    and it has no ``eval`` section (the clips have no labels)."""
    base = yaml.safe_load((REPO_ROOT / "configs" / "pipeline_team_colour.yaml").read_text())
    paths = sorted((REPO_ROOT / "configs").glob("explore_*.yaml"))
    assert paths
    for path in paths:
        raw = yaml.safe_load(path.read_text())
        assert set(raw) == (set(base) - {"eval"}) | {"videos", "calibration"}, path.stem
        changed = {k for k in set(raw) & set(base) if raw[k] != base[k]}
        assert changed == {"paths", "outputs"}, path.stem
        assert raw["paths"]["homographies"].startswith(f"outputs/{path.stem}/"), path.stem
        assert all(str(v).startswith(f"outputs/{path.stem}/") for v in raw["outputs"].values())


VOTING_CONFIGS = (
    "pipeline_clip_attack",
    "pipeline_ball_track",
    "pipeline_ball_click_fallback",
    "pipeline_attack_fallback",
)


def test_every_config_sets_the_player_margin() -> None:
    for path in _pipeline_config_paths():
        margin = load_config(path).player_pitch_margin_m
        expected = {
            "pipeline_player_margin": 2.0,
            "pipeline_clip_attack": 3.0,
            "pipeline_ball_track": 3.0,
            "pipeline_ball_click_fallback": 3.0,
            "pipeline_attack_fallback": 3.0,
            "pipeline_fit_window31": 3.0,
            "pipeline_team_colour": 3.0,
        }.get(path.stem, 0.0)
        assert margin == expected, path.stem


def test_only_the_latest_a2_configs_vote_the_attacking_team() -> None:
    for path in _pipeline_config_paths():
        pc = load_config(path).pitch_control
        if path.stem in (
            "pipeline_clip_attack",
            "pipeline_ball_track",
            "pipeline_ball_click_fallback",
            "pipeline_attack_fallback",
            "pipeline_fit_window31",
            "pipeline_team_colour",
        ):
            assert (pc.attack_team, pc.attack_gate_m) == ("clip", 5.0)
        else:
            assert (pc.attack_team, pc.attack_gate_m) == ("frame", None), path.stem


def test_pipeline_player_margin_differs_from_corner_tiles_only_in_margin_and_outputs() -> None:
    base, margin = _raw_config("pipeline_corner_ball_tiles"), _raw_config("pipeline_player_margin")
    changed = {k for k in base.keys() | margin.keys() if base.get(k) != margin.get(k)}
    assert changed == {"player_pitch_margin_m", "outputs"}


def test_pipeline_clip_attack_differs_from_player_margin_only_in_margin_attack_and_outputs() -> (
    None
):
    base, clip = _raw_config("pipeline_player_margin"), _raw_config("pipeline_clip_attack")
    changed = {k for k in base.keys() | clip.keys() if base.get(k) != clip.get(k)}
    assert changed == {"player_pitch_margin_m", "pitch_control", "outputs"}
    pc_base, pc_clip = base["pitch_control"], clip["pitch_control"]
    pc_changed = {k for k in pc_base.keys() | pc_clip.keys() if pc_base.get(k) != pc_clip.get(k)}
    assert pc_changed == {"attack_team", "attack_gate_m"}
    assert clip["ball_detector"]["pitch_margin_m"] == 2.0  # the ball stage is unchanged


def test_pipeline_ball_track_differs_from_clip_attack_only_in_ball_track_and_outputs() -> None:
    base, track = _raw_config("pipeline_clip_attack"), _raw_config("pipeline_ball_track")
    changed = {k for k in base.keys() | track.keys() if base.get(k) != track.get(k)}
    assert changed == {"ball_track", "outputs"}
    assert track["outputs"]["ball_track"] == "outputs/pipeline_ball_track/ball_track.parquet"

    cfg = load_config(REPO_ROOT / "configs" / "pipeline_ball_track.yaml")
    assert cfg.ball_track is not None
    assert (cfg.ball_track.fps, cfg.ball_track.max_gap) == (25.0, cfg.ball.max_interp_gap)


def test_only_pipeline_ball_track_and_fallback_have_a_ball_track() -> None:
    for path in _pipeline_config_paths():
        has_track = load_config(path).ball_track is not None
        assert has_track == (
            path.stem
            in (
                "pipeline_ball_track",
                "pipeline_ball_click_fallback",
                "pipeline_attack_fallback",
                "pipeline_fit_window31",
                "pipeline_team_colour",
            )
        ), path.stem


def test_pipeline_ball_click_fallback_differs_from_ball_track_only_in_fallback_and_outputs() -> (
    None
):
    base, fallback = _raw_config("pipeline_ball_track"), _raw_config("pipeline_ball_click_fallback")
    changed = {k for k in base.keys() | fallback.keys() if base.get(k) != fallback.get(k)}
    assert changed == {"ball_fallback", "outputs"}
    cfg = load_config(REPO_ROOT / "configs" / "pipeline_ball_click_fallback.yaml")
    assert cfg.ball_fallback is not None
    assert cfg.ball_fallback.clicks == Path("data/clicks/ball_clicks.csv")


def test_pipeline_attack_fallback_differs_from_ball_fallback_only_in_the_attack_fallback() -> None:
    base, depth = (
        _raw_config("pipeline_ball_click_fallback"),
        _raw_config("pipeline_attack_fallback"),
    )
    changed = {k for k in base.keys() | depth.keys() if base.get(k) != depth.get(k)}
    assert changed == {"pitch_control", "outputs"}
    pc = dict(depth["pitch_control"])
    assert pc.pop("attack_fallback") == "farther_from_goal" and pc == base["pitch_control"]
    for path in _pipeline_config_paths():
        latest = path.stem in (
            "pipeline_attack_fallback",
            "pipeline_fit_window31",
            "pipeline_team_colour",
        )
        expected = "farther_from_goal" if latest else "frame"
        assert load_config(path).pitch_control.attack_fallback == expected, path.stem


def test_only_pipeline_ball_click_fallback_has_a_fallback() -> None:
    for path in _pipeline_config_paths():
        has_fallback = load_config(path).ball_fallback is not None
        assert has_fallback == (
            path.stem
            in (
                "pipeline_ball_click_fallback",
                "pipeline_attack_fallback",
                "pipeline_fit_window31",
                "pipeline_team_colour",
            )
        ), path.stem


def test_pipeline_fit_window31_differs_from_attack_fallback_only_in_the_fitting_window() -> None:
    base, fit = _raw_config("pipeline_attack_fallback"), _raw_config("pipeline_fit_window31")
    changed = {k for k in base.keys() | fit.keys() if base.get(k) != fit.get(k)}
    assert changed == {"windows", "outputs"}
    assert fit["windows"] == {**base["windows"], "fitting_window": 31}
    cfg = load_config(REPO_ROOT / "configs" / "pipeline_fit_window31.yaml")
    # The tracked frames are the pitch control window, the frames with a homography.
    assert cfg.fitting_window == 2 * cfg.frame_window + 1
    assert cfg.ball_detector is not None and cfg.ball_detector.max_frame == cfg.fitting_window
    for path in _pipeline_config_paths():
        if path.stem not in ("pipeline_fit_window31", "pipeline_team_colour"):
            assert load_config(path).fitting_window == 250, path.stem


def test_pipeline_team_colour_differs_from_fit31_only_in_the_colour_feature() -> None:
    base, colour = _raw_config("pipeline_fit_window31"), _raw_config("pipeline_team_colour")
    changed = {k for k in base.keys() | colour.keys() if base.get(k) != colour.get(k)}
    # num_threads (2026-11-21) is set in pipeline_team_colour for R2, not in pipeline_fit_window31.
    assert changed - {"num_threads"} == {"team", "outputs"}
    team = dict(colour["team"])
    assert team.pop("colour") == _raw_config("heldout_gsr_team_colour")["team"]["colour"]
    assert team == base["team"]
    for path in _pipeline_config_paths():
        has_colour = getattr(load_config(path).team, "colour", None) is not None
        assert has_colour == (path.stem == "pipeline_team_colour"), path.stem


def test_ball_fallback_without_ball_detector_raises() -> None:
    d = _raw_config("thesis_baseline")
    d["ball_fallback"] = {"clicks": "data/clicks/ball_clicks.csv"}
    with pytest.raises(ValueError, match="ball_fallback needs ball_detector"):
        PipelineConfig.from_dict("x", d)


class _NoBoxDetector(_RecordingBallDetector):
    """Ball ``Tracker`` stub that never finds a box."""

    def update(self, image: np.ndarray, frame_idx: int) -> Tracks:
        self.frames.append(frame_idx)
        detections = Detections(
            frame_idx=np.empty(0, dtype=np.int64),
            bbox_xyxy_px=np.empty((0, 4)),
            score=np.empty(0),
            class_id=np.empty(0, dtype=np.int64),
        )
        return Tracks(detections, np.empty(0, dtype=np.int64))


def test_clicked_clip_without_boxes_gets_a_fallback_ball(tmp_path: Path) -> None:
    import dataclasses

    base = load_config(CONFIG)
    cfg = dataclasses.replace(base, ball_fallback=BallFallbackConfig(Path("clicks.csv")))
    clip, cache_dir = _make_clip(tmp_path, 30, seed=6)
    H = TVCalibCache(cache_dir / "homographies_tvcalib.parquet").homographies(clip.clip_id)
    clicks = {clip.clip_id: BallClick(clip.split, clip.clip_id, 2, 160.0, 120.0)}
    locator = ClickFallbackLocator(GatedBallLocator(cfg.ball, 2.0, None), clicks)
    stage = BallStage(_NoBoxDetector(), locator, max_frame=12)
    stages = Stages(
        calibrator=TVCalibCache(cache_dir / "homographies_tvcalib.parquet"),
        player=UltralyticsTracker(FakeYolo(6, WIDTH, HEIGHT), cfg.player_tracker),
        teams=HsvKMeansTeamAssigner(cfg.team),
        ball={"Corner": stage, "Direct free-kick": stage},
    )

    run = run_clip(clip, stages, cfg)

    assert run.skip_reason is None
    assert run.ball["autonomous"].tolist() == [False]
    assert (run.ball["n_raw_detections"].item(), run.ball["n_interpolated"].item()) == (0, 0)
    expected = project_points(valid_by_frame(H)[2], np.array([[160.0, 120.0]]))[0]
    assert (run.ball["x_pitch"].item(), run.ball["y_pitch"].item()) == tuple(expected)
    assert not run.pitch_control.empty


def test_configs_without_fallback_keep_the_thesis_ball_schema(tmp_path: Path) -> None:
    cfg = load_config(CONFIG)
    clip, cache_dir = _make_clip(tmp_path, 45, seed=6)
    stage = BallStage(_RecordingBallDetector(), _RecordingLocator(), max_frame=12)
    stages = Stages(
        calibrator=TVCalibCache(cache_dir / "homographies_tvcalib.parquet"),
        player=UltralyticsTracker(FakeYolo(6, WIDTH, HEIGHT), cfg.player_tracker),
        teams=HsvKMeansTeamAssigner(cfg.team),
        ball={"Corner": stage, "Direct free-kick": stage},
    )
    run = run_clip(clip, stages, cfg)
    assert list(run.ball.columns) == BALL_COLUMNS


def test_ball_track_without_ball_detector_raises() -> None:
    d = _raw_config("thesis_baseline")
    d["ball_track"] = _raw_config("pipeline_ball_track")["ball_track"]
    with pytest.raises(ValueError, match="ball_track needs ball_detector"):
        PipelineConfig.from_dict("x", d)


class _RecordingTrackFilter:
    def __init__(self) -> None:
        self.frames: list[int] = []
        self.box_frames: list[int] = []

    def track(
        self,
        clip_id: str,
        detections: Detections,
        homographies: Homographies,
        frames: np.ndarray,
    ) -> BallTrack:
        self.frames = frames.tolist()
        self.box_frames = detections.frame_idx.tolist()
        n = len(frames)
        return BallTrack(
            clip_id=clip_id,
            frame_idx=frames,
            xy_m=np.full((n, 2), 50.0),
            v_mps=np.zeros((n, 2)),
            a_mps2=np.zeros((n, 2)),
            observed=np.ones(n, dtype=bool),
            lost=np.zeros(n, dtype=bool),
        )


def test_ball_track_gets_every_ball_frame_and_the_locator_boxes(tmp_path: Path) -> None:
    cfg = load_config(CONFIG)
    clip, cache_dir = _make_clip(tmp_path, 45, seed=6)  # a Corner clip
    tracker = _RecordingTrackFilter()
    locator = _RecordingLocator()
    stage = BallStage(_RecordingBallDetector(), locator, max_frame=12, track=tracker)
    stages = Stages(
        calibrator=TVCalibCache(cache_dir / "homographies_tvcalib.parquet"),
        player=UltralyticsTracker(FakeYolo(6, WIDTH, HEIGHT), cfg.player_tracker),
        teams=HsvKMeansTeamAssigner(cfg.team),
        ball={"Corner": stage, "Direct free-kick": stage},
    )

    run = run_clip(clip, stages, cfg)

    assert run.skip_reason is None
    # Every frame the ball detector ran on, homography or not (9 none, 11 NaN) ...
    assert tracker.frames == [1, 2, 3, 4, 6, 8, 9, 10, 11, 12]
    # ... and the same boxes as the locator.
    assert tracker.box_frames == locator.frames
    assert list(run.ball_track.columns) == BALL_TRACK_COLUMNS
    assert run.ball_track["frame_idx"].tolist() == tracker.frames
    assert (run.ball_track["clip_id"] == clip.clip_id).all()
    assert (run.ball_track["action_class"] == "Corner").all()


def test_no_track_stage_gives_an_empty_ball_track(tmp_path: Path) -> None:
    cfg = load_config(CONFIG)
    clip, cache_dir = _make_clip(tmp_path, 30, seed=7)
    run = run_clip(clip, _stages(cfg, cache_dir, 7)[0], cfg)
    assert run.skip_reason is None
    assert run.ball_track.empty
