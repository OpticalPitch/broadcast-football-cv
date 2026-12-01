"""Command line entry point: ``bfcv run | eval | render <config>`` and
``bfcv click | annotate <config> <clip_id>``."""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml

from bfcv import (
    soccertrack,
    soccertrack_calibration,
    soccertrack_dataset,
    soccertrack_demo,
    soccertrack_labels,
    soccertrack_marks,
    soccertrack_positions,
    soccertrack_seeds,
    tracklets,
)
from bfcv.calibration import (
    TVCalibCache,
    add_to_cache,
    cached_clip_ids,
    calibrate,
    tvcalib_root,
)
from bfcv.click import ClickSession, run_click_window
from bfcv.dataset import (
    BOX_COLUMNS,
    FRAME_COLUMNS,
    SPLITS,
    DatasetRunConfig,
    coco_dict,
    dataset_checksum,
    even_cut,
    frames_checksum,
    image_name,
    import_corrected,
    label_changes,
    prelabel_image,
    scan_candidates,
    write_images,
)
from bfcv.detection import (
    SoccanaWeights,
    UltralyticsDetector,
    UltralyticsTracker,
    YoloPredictConfig,
    load_yolo,
    pin_ultralytics_threads,
    resolve_weights,
)
from bfcv.detection_cache import (
    CachedDetector,
    ball_box_arrays,
    detect_frames,
    load_cache,
    save_cache,
)
from bfcv.detection_rfdetr import RFDetrConfig, RFDetrDetector, RFDetrWeights, load_rfdetr
from bfcv.detection_rfdetr import resolve_weights as resolve_rfdetr_weights
from bfcv.detection_rfdetr import weights_root as rfdetr_weights_root
from bfcv.determinism import set_deterministic, set_num_threads
from bfcv.eval import panorama_round, run_eval
from bfcv.eval.config import load_eval_config
from bfcv.eval.detector_round import (
    BALL,
    BALL_TILES,
    LINES,
    PERSON,
    POOLED,
    DetectorRoundConfig,
    RoundRefused,
    SystemConfig,
    choose_thresholds,
    load_truth,
    pass_rows_set1,
    pass_rows_set2,
    predict_frames,
    set1_rows,
)
from bfcv.eval.detector_round import check_dataset as check_round_dataset
from bfcv.eval.heldout import (
    GT_COLUMNS,
    calibration_frames,
    check_reference,
    gt_players,
    guard_frames,
    guard_rows,
    score,
    team_rows,
)
from bfcv.eval.heldout import result_rows as heldout_result_rows
from bfcv.eval.results import (
    RunInfo,
    git_revision,
    machine_id,
    read_run_card,
    results_table,
    write_results,
    write_run_card,
)
from bfcv.goalkeeper_rule import GoalkeeperRuleConfig
from bfcv.heldout import HELDOUT, STANDARD, HeldoutConfig, combine, read_part, write_part
from bfcv.interfaces import (
    Detections,
    Detector,
    FrameClassifier,
    FrameMotion,
    PoseEstimator,
    TeamAssigner,
    Tracker,
    Tracks,
)
from bfcv.io import (
    FRAMES_DIR,
    LABELS_FILE,
    ClipInfo,
    OutputPaths,
    discover_setpiece_clips,
    frame_image_ids,
    gsr_root,
    load_ball_clicks,
    load_frame,
    load_labels,
    save_ball_click,
)
from bfcv.io import ClipFrames as ClipImages
from bfcv.match import load_clip_table
from bfcv.pilot_report import PilotReportConfig
from bfcv.pipeline import (
    ClipRun,
    PipelineConfig,
    Stages,
    build_stages,
    load_config,
    run_clip,
    run_pipeline,
    team_assigner,
    write_run,
)
from bfcv.pitch_control import PitchControlConfig, PitchGrid
from bfcv.pseudo_labels import (
    REASONS,
    SECOND,
    SOCCANA,
    TEACHERS,
    PseudoLabelConfig,
    audit_frames,
    audit_scores,
    audit_verdict,
    band_counts,
    kept_per_match,
    pseudo_label,
    rule_labels,
    score_bins,
)
from bfcv.shots import (
    PlayerHeights,
    Shot,
    ShotsRunConfig,
    contact_sheet,
    load_or_detect,
    shot_thumbnails,
)
from bfcv.soccertrack import PanoramaDetectionConfig
from bfcv.soccertrack_calibration import PanoramaCalibrationConfig
from bfcv.soccertrack_dataset import SoccerTrackDatasetConfig
from bfcv.soccertrack_demo import PanoramaDemoConfig, StillConfig
from bfcv.soccertrack_labels import SoccerTrackLabelsConfig
from bfcv.soccertrack_marks import PanoramaMarksConfig
from bfcv.soccertrack_positions import PanoramaPositionsConfig
from bfcv.soccertrack_seeds import SeedDetectionConfig
from bfcv.team import HsvKMeansConfig, fit_global_kmeans
from bfcv.team_feature import TeamFeatureConfig
from bfcv.team_review import TeamReviewConfig
from bfcv.tiling import TileConfig, TiledDetector, tile_origins
from bfcv.touch import pass_reception, pressure
from bfcv.touch.annotate import TouchSession, run_annotate_window
from bfcv.touch.attribution import (
    ATTRIBUTION_FEATURE_GROUPS,
    ATTRIBUTION_FEATURES,
    CANDIDATE_COLUMNS,
    ClipAttribution,
    TouchCandidates,
    attribute,
    build_scene,
    candidate_features,
    candidate_rows,
    fit_ranker,
    held_out_attribution,
    pose_rule_pick,
    training_rows,
)
from bfcv.touch.ball_boxes import (
    cache_path,
    detect_ball_boxes,
    load_ball_boxes,
    save_ball_boxes,
    top_box_positions,
)
from bfcv.touch.ball_series import BallSeries, from_gt, from_track_rows
from bfcv.touch.ball_track import ChainBallTracker, track_rows
from bfcv.touch.ball_track_eval import TrackCounts, count_clip
from bfcv.touch.ball_track_eval import summary_lines as track_summary_lines
from bfcv.touch.camera_motion import (
    LkCameraMotion,
    join_motion,
    load_motion,
    motion_clip,
    motion_rows,
    stabilise,
)
from bfcv.touch.classifier import (
    ClipFrames,
    HistGbFrameClassifier,
    fit_final,
    held_out_scores,
    score_clip,
    score_rows,
    with_columns,
)
from bfcv.touch.config import (
    AttributionRunConfig,
    BallBoxCacheRunConfig,
    BallTrackRunConfig,
    CameraMotionRunConfig,
    ClassifierRunConfig,
    ContactRunConfig,
    Conv1dConfig,
    DepthRunConfig,
    DetectionCacheRunConfig,
    FirstContactRunConfig,
    MediaPipePoseConfig,
    ModelConfig,
    PassReceptionRunConfig,
    PlayerBoxesRunConfig,
    PoseModelConfig,
    PoseRunConfig,
    PoseTableConfig,
    PressureRunConfig,
    RestKickRunConfig,
    RFDetrKeypointConfig,
    TileBoxesRunConfig,
    TileRelinkRunConfig,
    WindowCalibRunConfig,
    WindowTeamsRunConfig,
    load_ball_track_run_config,
    load_touch_label_config,
)
from bfcv.touch.contact import (
    baseline_touches,
    contact_candidates,
    nearest_box_rows,
    select_touches,
    touch_table,
    trajectory_change,
)
from bfcv.touch.contact_eval import (
    ContactCounts,
    Detection,
    attribution_line,
    attribution_pass_line,
    classifier_pass_line,
    detections_by_clip,
    event_lines,
    f1_rows,
    f1_score,
    kick_recall,
    pass_rule_line,
    rest_kick_pass_line,
    result_rows,
)
from bfcv.touch.contact_eval import count_clip as count_contact_clip
from bfcv.touch.contact_eval import pool as pool_contact
from bfcv.touch.contact_eval import summary_lines as contact_summary_lines
from bfcv.touch.depth import ClipDepthRun, TransformersDepthEstimator, depth_clip
from bfcv.touch.depth import summary_lines as depth_summary_lines
from bfcv.touch.features import (
    feature_columns,
    feature_groups,
    frame_features,
    frame_targets,
    stack_window,
)
from bfcv.touch.first_contact import (
    OK,
    HomographyOf,
    carried_homography,
    compare,
    compare_lines,
    describe,
    describe_lines,
    first_contact,
    first_contact_row,
    first_contact_table,
    label_homography,
)
from bfcv.touch.first_contact import result_rows as first_contact_result_rows
from bfcv.touch.gt_boxes import GtBall, GtBox, gt_ball_by_frame, gt_boxes_by_frame
from bfcv.touch.labels import (
    TouchLabel,
    TouchWindow,
    load_touches,
    load_windows,
    save_clip_labels,
)
from bfcv.touch.player_boxes import (
    NO_PIPELINE_BOX,
    PAIR_COLUMNS,
    PLAYER_BOX_COLUMNS,
    boxes_by_frame,
    bridge_labels,
    identity,
    pair_clip,
    touches_covered,
    track_clip,
)
from bfcv.touch.pose import RtmlibPoseEstimator
from bfcv.touch.rest_kick import (
    kick_from_rest,
    kick_row,
    kick_table,
    kick_touch,
    merge_kick,
    seed_from_click,
    seed_from_pitch,
)
from bfcv.touch.run import (
    POSE_COLUMNS,
    ClipPoseRun,
    pose_clip,
    reduce_to_coco17,
    summary_lines,
)
from bfcv.touch.saved_model import load_model, save_model
from bfcv.touch.temporal import Conv1dFrameClassifier
from bfcv.touch.tile_boxes import add_tile_boxes, relink_ids
from bfcv.touch.window_calib import key_frames, player_errors, seed_frame, window_homography
from bfcv.touch.window_teams import (
    TEAM_COLUMNS,
    assign_window_teams,
    paired_sides,
    team_boxes_by_frame,
    team_purity,
    to_pipeline_ids,
    touch_teams,
)
from bfcv.tracking import ByteTrackTracker
from bfcv.tracklets import TrackletsConfig
from bfcv.training import RUN_CARD, TrainRefused, TrainRunConfig, fine_tune
from bfcv.video import (
    VideoRunConfig,
    extract_frame_range,
    extract_frames,
    plan_clips,
    probe,
    video_root,
)
from bfcv.video import clip_info as video_clip_info

REPO_ROOT = Path(__file__).resolve().parents[2]
# Thesis reference outputs: `run` never writes here.
GOLDEN_DIR = Path("data") / "golden"

# Columns of the per-shot table of a `shots:` run (A6). Frames are 1-based frames of the
# file; `box_height` is a share of the frame height.
SHOT_COLUMNS = [
    "file",
    "shot",
    "first_frame",
    "last_frame",
    "n_frames",
    "green_share",
    "box_height",
    "n_boxes",
    "main_camera",
]

COMMANDS = {
    "run": "Run the pipeline for an experiment config.",
    "eval": "Evaluate a run against ground truth and write a results table.",
    "render": "Redraw a run's report or pages from its saved document (B8).",
    "click": "Click the resting ball of one clip, the fallback when none is found.",
    "annotate": "Label the ball touches of one clip by hand (window, player, body part).",
    "teams": "Check the teams at every set piece of a team_review config (window, timed).",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bfcv", description="Broadcast pitch control pipeline.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in COMMANDS.items():
        sub = subparsers.add_parser(name, help=help_text, description=help_text)
        sub.add_argument("config", help="Config name, resolved to configs/<config>.yaml.")
        if name == "click":
            sub.add_argument("clip_id", help="Clip directory name, e.g. SNGS-067.")
            sub.add_argument(
                "--frame", type=int, default=None, help="First frame to show (default: rest frame)."
            )
        if name == "annotate":
            sub.add_argument("clip_id", help="Clip directory name, e.g. SNGS-067.")
            sub.add_argument(
                "--frame",
                type=int,
                default=None,
                help="First frame to show (default: start of the saved window, else frame 1).",
            )
    return parser


def _config_path(command: str, config: str) -> Path | None:
    path = REPO_ROOT / "configs" / f"{config}.yaml"
    if not path.is_file():
        print(f"bfcv {command}: config not found: {path}", file=sys.stderr)
        return None
    return path


def _print_clip(i: int, clip: ClipInfo, run: ClipRun) -> None:
    if run.skip_reason:
        status = f"skipped: {run.skip_reason}"
    else:
        status = f"{len(run.detections)} det rows, ball={'yes' if not run.ball.empty else 'no'}"
    print(f"  [{i + 1}] {clip.split}/{clip.clip_id}: {status}", flush=True)


def _line_segmenter(cfg: Any, arm: Any) -> Any:
    """The bfcv segmenter of a ``line_calib`` arm, from its pinned local checkpoint."""
    from bfcv.lines.segmenter import DeepLabLineSegmenter, load_checkpoint

    ref = arm.segmenter
    base = tvcalib_root(REPO_ROOT / ".env") if ref.root == "tvcalib" else REPO_ROOT
    model = load_checkpoint(base / ref.path, ref.sha256, ref.trusted_pickle)
    return DeepLabLineSegmenter(model, cfg.segmenter_device, cfg.segmenter_batch_size)


def _run_line_calib(name: str, raw: Mapping[str, Any]) -> int:
    """L1 calibration round: every arm live on the labelled clips, resumable."""
    from bfcv.lines.round import LineCalibConfig
    from bfcv.lines.runs import run_line_calib

    cfg = LineCalibConfig.from_dict(name, raw)
    try:
        root = gsr_root(REPO_ROOT / ".env")
        tvcalib = tvcalib_root(REPO_ROOT / ".env")
    except RuntimeError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    clips = discover_setpiece_clips(root, cfg.splits, cfg.actions)
    print(f"config {cfg.name}  clips {len(clips)}  arms {[a.name for a in cfg.arms]}", flush=True)
    try:
        return run_line_calib(cfg, clips, partial(_line_segmenter, cfg), tvcalib, REPO_ROOT)
    except (FileNotFoundError, ValueError) as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1


def _eval_line_calib(name: str, raw: Mapping[str, Any]) -> int:
    from bfcv.lines.round import LineCalibConfig
    from bfcv.lines.runs import eval_line_calib

    cfg = LineCalibConfig.from_dict(name, raw)
    try:
        root = gsr_root(REPO_ROOT / ".env")
    except RuntimeError as e:
        print(f"bfcv eval: {e}", file=sys.stderr)
        return 1
    status, _ = eval_line_calib(cfg, root, REPO_ROOT, git_revision(REPO_ROOT))
    return status


def _run_line_train(name: str, raw: Mapping[str, Any]) -> int:
    """L1 calibration round: train the line segmenter on rendered frames."""
    from bfcv.lines.train import TrainConfig, train

    cfg = TrainConfig.from_dict(name, raw)
    try:
        card = train(cfg, REPO_ROOT)
    except (FileNotFoundError, ValueError) as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    print(json.dumps(card, indent=2))
    return 0


def _run(config: str) -> int:
    path = _config_path("run", config)
    if path is None:
        return 1
    with open(path) as f:
        raw = yaml.safe_load(f)
    if "soccertrack_labels" in raw:
        return _run_soccertrack_labels(SoccerTrackLabelsConfig.from_dict(path.stem, raw))
    if "panorama_demo" in raw:
        return _run_panorama_demo(PanoramaDemoConfig.from_dict(path.stem, raw))
    if "tracklets" in raw:
        return _run_tracklets(TrackletsConfig.from_dict(path.stem, raw))
    if "pilot_report" in raw:
        return _run_pilot_report(PilotReportConfig.from_dict(path.stem, raw))
    if "goalkeeper_rule" in raw:
        print(
            f"bfcv run: {path.stem} is scored only: run the soccertrack_seeds config of its "
            f"detections first, then `bfcv eval {path.stem}`",
            file=sys.stderr,
        )
        return 1
    if "team_feature" in raw:
        return _run_team_feature(TeamFeatureConfig.from_dict(path.stem, raw))
    if "team_review" in raw:
        return _run_team_review(TeamReviewConfig.from_dict(path.stem, raw))
    if "soccertrack_seeds" in raw:
        return _run_soccertrack_seeds(SeedDetectionConfig.from_dict(path.stem, raw))
    if "soccertrack_dataset" in raw:
        return _run_soccertrack_dataset(SoccerTrackDatasetConfig.from_dict(path.stem, raw))
    if "panorama_detection" in raw:
        return _run_panorama_detection(PanoramaDetectionConfig.from_dict(path.stem, raw))
    if "panorama_positions" in raw:
        return _run_panorama_positions(PanoramaPositionsConfig.from_dict(path.stem, raw))
    if "panorama_calibration" in raw:
        return _run_panorama_calibration(PanoramaCalibrationConfig.from_dict(path.stem, raw))
    if "panorama_marks" in raw:
        print(
            f"bfcv run: {config} is clicked with `bfcv click {config} <match>` and compared "
            f"with `bfcv eval {config}`",
            file=sys.stderr,
        )
        return 1
    if "line_calib" in raw:
        return _run_line_calib(path.stem, raw)
    if "line_train" in raw:
        return _run_line_train(path.stem, raw)
    if "window_calib" in raw:
        return _run_window_calib(WindowCalibRunConfig.from_dict(path.stem, raw))
    if "window_teams" in raw:
        return _run_window_teams(WindowTeamsRunConfig.from_dict(path.stem, raw))
    if "tile_relink" in raw:
        return _run_tile_relink(TileRelinkRunConfig.from_dict(path.stem, raw))
    if "tile_boxes" in raw:
        return _run_tile_boxes(TileBoxesRunConfig.from_dict(path.stem, raw))
    if "player_boxes" in raw:
        return _run_player_boxes(PlayerBoxesRunConfig.from_dict(path.stem, raw))
    if "pressure" in raw:
        return _run_pressure(PressureRunConfig.from_dict(path.stem, raw))
    if "pass_reception" in raw:
        return _run_pass_reception(PassReceptionRunConfig.from_dict(path.stem, raw))
    if "first_contact" in raw:
        return _run_first_contact(FirstContactRunConfig.from_dict(path.stem, raw))
    if "depth" in raw:
        return _run_depth(DepthRunConfig.from_dict(path.stem, raw))
    if "attribution" in raw:
        return _run_attribution(AttributionRunConfig.from_dict(path.stem, raw))
    if "rest_kick" in raw:
        return _run_rest_kick(RestKickRunConfig.from_dict(path.stem, raw))
    if "classifier" in raw:
        return _run_classifier(ClassifierRunConfig.from_dict(path.stem, raw))
    if "contact" in raw:
        return _run_contact(ContactRunConfig.from_dict(path.stem, raw))
    if "camera_motion" in raw:
        return _run_camera_motion(CameraMotionRunConfig.from_dict(path.stem, raw))
    if "pose" in raw:
        return _run_pose(PoseRunConfig.from_dict(path.stem, raw))
    if "ball_box_cache" in raw:
        return _run_ball_box_cache(BallBoxCacheRunConfig.from_dict(path.stem, raw))
    if "detection_cache" in raw:
        return _run_detection_cache(DetectionCacheRunConfig.from_dict(path.stem, raw))
    if "ball_boxes" in raw:
        return _run_ball_track(BallTrackRunConfig.from_dict(path.stem, raw))
    if "detector_round" in raw:
        return _run_detector_round(path.stem, raw)
    if "panorama_round" in raw:
        return _run_panorama_round(panorama_round.PanoramaRoundConfig.from_dict(path.stem, raw))
    if "train" in raw:
        return _run_train(path, raw)
    if "dataset" in raw:
        return _run_dataset(path.stem, raw)
    if "shots" in raw:
        return _run_shots(path.stem, raw)
    if "videos" in raw:
        return _run_video(path.stem, raw)
    if "heldout" in raw:
        return _run_heldout(path.stem, raw)
    cfg = PipelineConfig.from_dict(path.stem, raw)
    outputs = OutputPaths.from_dict(raw["outputs"])
    golden = (REPO_ROOT / GOLDEN_DIR).resolve()
    protected = [p for p in outputs.all() if (REPO_ROOT / p).resolve().is_relative_to(golden)]
    if protected:
        print(
            f"bfcv run: outputs point into {GOLDEN_DIR}, which holds the thesis goldens "
            f"and is never overwritten: {', '.join(map(str, protected))}",
            file=sys.stderr,
        )
        return 1
    try:
        root = gsr_root(REPO_ROOT / ".env")
    except RuntimeError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1

    set_deterministic(cfg.seed)
    try:
        stages = build_stages(cfg, REPO_ROOT)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        if cfg.detector is None:
            raise
        # The RF-DETR backend loads only a local, pinned file; say what is missing.
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    clips = discover_setpiece_clips(root, cfg.splits, cfg.actions)
    print(f"config {cfg.name}  clips {len(clips)}", flush=True)
    if cfg.ball_fallback is not None:
        n_clicks = len(load_ball_clicks(REPO_ROOT / cfg.ball_fallback.clicks))
        print(f"ball clicks: {n_clicks} clips ({cfg.ball_fallback.clicks})", flush=True)
    run = run_pipeline(clips, stages, cfg, on_clip=_print_clip)
    for out in write_run(run, outputs, REPO_ROOT):
        print(f"wrote: {out}")
    card = write_run_card(
        REPO_ROOT / outputs.detections.parent, git_revision(REPO_ROOT), cfg.num_threads
    )
    print(f"wrote: {card}")
    track = "" if outputs.ball_track is None else f"ball track {len(run.ball_track)} rows, "
    print(
        f"detections {len(run.detections)} rows, ball {len(run.ball)} clips, "
        f"pitch control {len(run.pitch_control)} rows, {track}skipped {len(run.skipped)} clips"
    )
    return 0


def _player_heights(
    weights: Mapping[str, Any], detector: Mapping[str, Any], device: str
) -> PlayerHeights:
    """The player box heights of a frame, from the current detector without a tracker:
    the box signal of the main-camera flag (A6)."""
    model = UltralyticsDetector.from_weights(
        resolve_weights(SoccanaWeights(**weights)), YoloPredictConfig.from_dict(detector, device)
    )

    def heights(image: np.ndarray) -> np.ndarray:
        boxes = model.detect(image, 0).bbox_xyxy_px
        return boxes[:, 3] - boxes[:, 1]

    return heights


def _shot_rows(file: str, shots: Sequence[Shot]) -> list[dict[str, Any]]:
    return [
        {
            "file": file,
            "shot": i,
            "first_frame": s.first_frame,
            "last_frame": s.last_frame,
            "n_frames": s.n_frames,
            "green_share": s.green_share,
            "box_height": s.box_height,
            "n_boxes": s.n_boxes,
            "main_camera": s.main_camera,
        }
        for i, s in enumerate(shots, start=1)
    ]


def _prelabel_detectors(
    cfg: DatasetRunConfig, weights: Mapping[str, Any], device: str
) -> list[Detector]:
    """The detectors behind the pre-labels (A6): the current detector for players and
    referees, and for the ball, on tiles if the config says so. One loaded model."""
    model = load_yolo(resolve_weights(SoccanaWeights(**weights)))
    player = UltralyticsDetector(model, YoloPredictConfig.from_dict(cfg.prelabel["player"], device))
    ball_section = cfg.prelabel["ball"]
    ball: Detector = UltralyticsDetector(model, YoloPredictConfig.from_dict(ball_section, device))
    if ball_section.get("tiles") is not None:
        ball = TiledDetector(ball, TileConfig.from_dict(ball_section["tiles"]))
    return [player, ball]


def _dataset_protected(cfg: DatasetRunConfig) -> bool:
    """True, with a message, if the config would write under data/."""
    data = (REPO_ROOT / "data").resolve()
    protected = [p for p in cfg.written() if (REPO_ROOT / p).resolve().is_relative_to(data)]
    if protected:
        print(
            f"bfcv: a dataset run writes nothing under data/: {', '.join(map(str, protected))}",
            file=sys.stderr,
        )
    return bool(protected)


def _sample_dataset(
    cfg: DatasetRunConfig, root: Path, heights: PlayerHeights | None
) -> pd.DataFrame:
    """Sample the frames of every match and write their images; the frame list.

    Raises:
        ValueError: if a match has no file, a file cannot be read, or two frames would
            get the same image name.
    """
    out = REPO_ROOT / cfg.out_dir
    rows: list[dict[str, Any]] = []
    for match in cfg.matches:
        files = sorted(p for p in (root / match.folder).glob(cfg.glob) if p.is_file())
        if not files:
            raise ValueError(f"{match.folder}: no file matches {cfg.glob}")
        candidates: list[tuple[Path, int, int]] = []
        n_shots = n_main = 0
        for path in files:
            cache = REPO_ROOT / cfg.shots_cache / match.folder / f"{path.name}.json"
            shots = load_or_detect(path, cfg.shots, cache, heights)
            n_shots += len(shots)
            n_main += sum(s.main_camera for s in shots)
            candidates += [(path, n, f) for n, f in scan_candidates(path, shots, cfg.sampling)]
        cap = cfg.cap(match)
        picked = [candidates[i] for i in even_cut(len(candidates), cap, cfg.sampling.seed)]
        for path in files:
            mine = [(n, f) for p, n, f in picked if p == path]
            names = [image_name(match.folder, path.name, f) for _, f in mine]
            info = write_images(
                path,
                [f for _, f in mine],
                [out / match.split / name for name in names],
                cfg.jpeg_quality,
            )
            rows += [
                {
                    "split": match.split,
                    "match": match.folder,
                    "file": path.name,
                    "shot": n,
                    "frame_idx": f,
                    "image": name,
                    "width_px": w,
                    "height_px": h,
                    "sha256": sha,
                }
                for (n, f), name, (w, h, sha) in zip(mine, names, info, strict=True)
            ]
        short = cap - len(picked)
        print(
            f"  {match.folder}: {len(files)} files, {n_main} of {n_shots} shots main camera, "
            f"{len(candidates)} candidates, {len(picked)} frames"
            + (f", short by {short}" if short > 0 else ""),
            flush=True,
        )
    frames = pd.DataFrame(rows, columns=FRAME_COLUMNS)
    twice = frames["image"][frames["image"].duplicated()]
    if len(twice) > 0:
        raise ValueError(f"two frames share the image name {twice.iloc[0]}; rename a file")
    return frames


def _run_dataset(name: str, raw: Mapping[str, Any]) -> int:
    """A6: sample frames from the main-camera shots of every match, split by match, and
    pre-label them with the current detector, in COCO format for an annotation tool. A
    config with a ``pseudo_labels`` section then labels one split by teachers (PR 8)."""
    cfg = DatasetRunConfig.from_dict(name, raw)
    pseudo = _pseudo_config(cfg, raw)
    if _dataset_protected(cfg):
        return 1
    try:
        root = video_root(REPO_ROOT / ".env") / cfg.root
    except RuntimeError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    # Every directory that holds a listed match holds listed matches only.
    listed = {Path(m.folder).as_posix() for m in cfg.matches}
    on_disk = {
        (parent / p.name).as_posix()
        for parent in {Path(folder).parent for folder in listed}
        if (root / parent).is_dir()
        for p in (root / parent).iterdir()
        if p.is_dir()
    }
    if on_disk != listed:
        print(
            f"bfcv run: the folders under {root} and dataset.matches differ. "
            f"not listed in dataset.matches: {sorted(on_disk - listed)}; "
            f"listed but not found: {sorted(listed - on_disk)}",
            file=sys.stderr,
        )
        return 1

    out = REPO_ROOT / cfg.out_dir
    settings = json.loads(json.dumps(cfg.settings()))
    device = str(raw["device"])
    print(f"config {cfg.name}  matches {len(cfg.matches)}", flush=True)
    if (REPO_ROOT / cfg.frames).is_file():
        manifest = json.loads((REPO_ROOT / cfg.manifest).read_text())
        if manifest["settings"] != settings:
            print(
                f"bfcv run: the frame list in {cfg.out_dir} was sampled under other settings "
                "and is frozen. Give the changed config another out_dir.",
                file=sys.stderr,
            )
            return 1
        frames = pd.read_parquet(REPO_ROOT / cfg.frames)
        print(f"frame list kept: {len(frames)} frames ({cfg.frames})", flush=True)
    else:
        heights = (
            None
            if cfg.shots_detector is None
            else _player_heights(raw["weights"], cfg.shots_detector, device)
        )
        try:
            frames = _sample_dataset(cfg, root, heights)
        except (OSError, ValueError) as e:
            print(f"bfcv run: {e}", file=sys.stderr)
            return 1
        out.mkdir(parents=True, exist_ok=True)
        frames.to_parquet(REPO_ROOT / cfg.frames, engine="pyarrow", index=False)
        manifest = {
            "settings": settings,
            "frames_sha256": frames_checksum(frames),
            "n_frames": {s: int((frames["split"] == s).sum()) for s in SPLITS},
            "labels_sha256": {},
            "dataset_sha256": None,
        }
        (REPO_ROOT / cfg.manifest).write_text(json.dumps(manifest, indent=2))
        print(f"wrote: {REPO_ROOT / cfg.frames} ({len(frames)} frames)", flush=True)

    if (REPO_ROOT / cfg.prelabel_boxes).is_file():
        print(f"pre-labels kept ({cfg.prelabel_boxes})", flush=True)
    else:
        detectors = _prelabel_detectors(cfg, raw["weights"], device)
        rows = []
        for f in frames.itertuples(index=False):
            image = cv2.imread(str(out / f.split / f.image))
            if image is None:
                print(f"bfcv run: cannot read {out / f.split / f.image}", file=sys.stderr)
                return 1
            rows += [
                [f.split, f.image, *box]
                for box in prelabel_image(detectors, cfg.class_names, image)
            ]
        boxes = pd.DataFrame(rows, columns=[*BOX_COLUMNS, "score"])
        boxes.to_parquet(REPO_ROOT / cfg.prelabel_boxes, engine="pyarrow", index=False)
        for split in SPLITS:
            path = REPO_ROOT / cfg.prelabels(split)
            path.parent.mkdir(parents=True, exist_ok=True)
            # With the ignore label among the categories, so the annotation tool knows it.
            coco = coco_dict(frames[frames["split"] == split], boxes, cfg.label_names)
            path.write_text(json.dumps(coco, indent=1))
            print(f"wrote: {path} ({len(coco['annotations'])} boxes)", flush=True)
    by_hand = list(SPLITS)
    if pseudo is not None:
        if _pseudo_labels(cfg, pseudo, raw, frames, device) != 0:
            return 1
        by_hand.remove(pseudo.split)
    print(
        "next: correct "
        + ", ".join(by_hand)
        + " in the annotation tool and export each as COCO to "
        + ", ".join(str(cfg.corrected(s)) for s in by_hand)
        + f"; then `bfcv eval {cfg.name}`"
    )
    return 0


def _pseudo_config(cfg: DatasetRunConfig, raw: Mapping[str, Any]) -> PseudoLabelConfig | None:
    """The ``pseudo_labels`` section of a dataset config (A6, PR 8), None without one.

    Raises:
        ValueError: if the section is malformed or names a split that is corrected by
            hand with ignore regions.
    """
    section = raw["dataset"].get("pseudo_labels")
    if section is None:
        return None
    pseudo = PseudoLabelConfig.from_dict(section, cfg.classes)
    if pseudo.split in cfg.ignore_splits:
        raise ValueError(
            f"pseudo_labels.split: {pseudo.split} carries ignore regions and is corrected by hand"
        )
    return pseudo


def _teacher_detectors(
    teacher: str,
    cfg: DatasetRunConfig,
    pseudo: PseudoLabelConfig,
    weights: Mapping[str, Any],
    device: str,
) -> dict[str, Detector]:
    """The lines of one teacher of the pseudo-labels (A6, PR 8), every box from the score
    floor up. Soccana: ``person`` at the pre-label settings for players and ``ball`` as
    the pre-labels run it (on tiles if they do). The second opinion: ``person``."""
    floor = pseudo.score_floor
    if teacher == SOCCANA:
        model = load_yolo(resolve_weights(SoccanaWeights(**weights)))
        person_args = {**cfg.prelabel["player"], "conf": floor}
        person = UltralyticsDetector(model, YoloPredictConfig.from_dict(person_args, device))
        section = {**cfg.prelabel["ball"], "conf": floor}
        ball: Detector = UltralyticsDetector(model, YoloPredictConfig.from_dict(section, device))
        if section.get("tiles") is not None:
            ball = TiledDetector(ball, TileConfig.from_dict(section["tiles"]))
        return {PERSON: person, BALL: ball}
    second = pseudo.second_opinion
    found = RFDetrWeights(file=str(second["weights"]["file"]), sha256=second["weights"]["sha256"])
    path = resolve_rfdetr_weights(found, rfdetr_weights_root(REPO_ROOT / ".env"))
    model = load_rfdetr(path, device, second.get("resolution"))
    ids = tuple(pseudo.second_class_names)
    return {PERSON: RFDetrDetector(model, RFDetrConfig(ids, floor, {i: i for i in ids}, None))}


def _teacher_card(
    teacher: str,
    cfg: DatasetRunConfig,
    pseudo: PseudoLabelConfig,
    raw: Mapping[str, Any],
    frames: pd.DataFrame,
    device: str,
) -> dict[str, Any]:
    """What a teacher's cached boxes depend on: the frames, the floor, the detector and
    its settings. The values of the rule are not part of it."""
    if teacher == SOCCANA:
        settings: dict[str, Any] = {
            "weights": raw["weights"],
            "player": cfg.prelabel["player"],
            "ball": cfg.prelabel["ball"],
            "class_names": cfg.class_names,
        }
    else:
        settings = {k: v for k, v in pseudo.second_opinion.items() if k != "keep_from"}
    card = {
        "teacher": teacher,
        "frames_sha256": frames_checksum(frames),
        "score_floor": pseudo.score_floor,
        "device": device,
        "settings": settings,
    }
    return json.loads(json.dumps(card))


def _pseudo_labels(
    cfg: DatasetRunConfig,
    pseudo: PseudoLabelConfig,
    raw: Mapping[str, Any],
    frames: pd.DataFrame,
    device: str,
) -> int:
    """A6, PR 8: the teachers on the frames of the pseudo-labelled split (cached per
    teacher), the rule on every frame, the score distributions and the share kept per
    match. Once the values are frozen, the label file of the split and the list of the
    frames it leaves out."""
    out = REPO_ROOT / cfg.out_dir
    pdir = REPO_ROOT / cfg.pseudo_dir
    pdir.mkdir(parents=True, exist_ok=True)
    split_frames = frames[frames["split"] == pseudo.split].reset_index(drop=True)
    revision = git_revision(REPO_ROOT)
    boxes: dict[str, pd.DataFrame] = {}
    cards: dict[str, dict[str, Any]] = {}
    for teacher in TEACHERS:
        path, card_path = pdir / f"{teacher}.parquet", pdir / f"{teacher}.json"
        card = _teacher_card(teacher, cfg, pseudo, raw, split_frames, device)
        cards[teacher] = card
        if path.is_file():
            made = json.loads(card_path.read_text()) if card_path.is_file() else {}
            if {k: made.get(k) for k in card} != card:
                print(
                    f"bfcv run: the boxes of {teacher} in {cfg.pseudo_dir} were made on other "
                    f"frames or under other settings; remove {path.name} and {card_path.name} "
                    "there to run the teacher again",
                    file=sys.stderr,
                )
                return 1
            boxes[teacher] = pd.read_parquet(path)
            print(f"{teacher}: boxes kept ({cfg.pseudo_dir / path.name})", flush=True)
            continue
        print(f"{teacher}: {len(split_frames)} {pseudo.split} frames", flush=True)
        try:
            detectors = _teacher_detectors(teacher, cfg, pseudo, raw["weights"], device)
            names = cfg.class_names if teacher == SOCCANA else pseudo.second_class_names
            found = predict_frames(split_frames, out, detectors, names)
        except ImportError as e:
            print(
                f"bfcv run: {teacher}: {e}; the second opinion needs the rfdetr group "
                f"(`uv run --group rfdetr bfcv run {cfg.name}`)",
                file=sys.stderr,
            )
            return 1
        except (RoundRefused, RuntimeError, FileNotFoundError, ValueError) as e:
            print(f"bfcv run: {teacher}: {e}", file=sys.stderr)
            return 1
        found.to_parquet(path, engine="pyarrow", index=False)
        card_path.write_text(
            json.dumps(card | {"commit": revision.commit, "dirty": revision.dirty}, indent=2)
        )
        boxes[teacher] = found
        print(f"{teacher}: wrote {path} ({len(found)} boxes)", flush=True)

    labels, decisions = pseudo_label(split_frames, boxes[SOCCANA], boxes[SECOND], pseudo)
    decisions.to_parquet(pdir / "decisions.parquet", engine="pyarrow", index=False)
    sources = {f.image: Path(f.match).parts[0] for f in split_frames.itertuples(index=False)}
    edges = [round(i / 100, 2) for i in range(101)]
    scores = pd.concat(
        [score_bins(boxes[t], t, sources, edges) for t in TEACHERS], ignore_index=True
    )
    scores.to_parquet(pdir / "scores.parquet", engine="pyarrow", index=False)
    cuts = sorted(
        {
            pseudo.person.uncertain_from,
            pseudo.person.keep_from,
            pseudo.ball.uncertain_from,
            pseudo.ball.keep_from,
            pseudo.background_under,
            pseudo.promote_from,
        }
    )
    print("boxes per score band (teacher, line, class, source):")
    print(band_counts(scores, cuts).to_string())
    print(f"frames per match at the values of the config ({pseudo.split}):")
    print(kept_per_match(decisions).to_string())
    if _pseudo_audit(cfg, pseudo, split_frames, boxes) != 0:
        return 1

    target = REPO_ROOT / cfg.corrected(pseudo.split)
    if not pseudo.frozen:
        print(
            "pseudo-labels not written: the values are not frozen "
            "(dataset.pseudo_labels.frozen). Score distributions in "
            f"{cfg.pseudo_dir / 'scores.parquet'}, the decision per frame in "
            f"{cfg.pseudo_dir / 'decisions.parquet'}"
        )
        return 0
    written = {
        "rule": pseudo.settings(),
        "teachers": cards,
        "frames": int(len(split_frames)),
        "kept": int(decisions["kept"].sum()),
    }
    written = json.loads(json.dumps(written))
    written_path = pdir / "written.json"
    if target.is_file():
        if written_path.is_file() and json.loads(written_path.read_text()) == written:
            print(f"pseudo-labels kept ({cfg.corrected(pseudo.split)})", flush=True)
            return 0
        print(
            f"bfcv run: {cfg.corrected(pseudo.split)} exists and was not written by these "
            "teachers under these values; move it away to write the pseudo-labels",
            file=sys.stderr,
        )
        return 1
    kept = decisions[decisions["kept"]]
    dropped = decisions[~decisions["kept"]]
    target.parent.mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / cfg.dropped(pseudo.split)).write_text(
        json.dumps(
            {
                "split": pseudo.split,
                "images": dropped["image"].tolist(),
                "reasons": {
                    str(row["image"]): [r for r in REASONS if bool(row[r])]
                    for row in dropped.to_dict("records")
                },
            },
            indent=1,
        )
    )
    written_path.write_text(json.dumps(written, indent=2))
    in_layout = split_frames[split_frames["image"].isin(set(kept["image"]))]
    coco = coco_dict(in_layout, labels, cfg.label_names)
    target.write_text(json.dumps(coco, indent=1))
    print(
        f"wrote: {target} ({len(coco['images'])} frames, {len(coco['annotations'])} boxes); "
        f"{len(dropped)} frames left out, listed in {cfg.dropped(pseudo.split)}",
        flush=True,
    )
    return 0


def _pseudo_audit(
    cfg: DatasetRunConfig,
    pseudo: PseudoLabelConfig,
    split_frames: pd.DataFrame,
    boxes: Mapping[str, pd.DataFrame],
) -> int:
    """A6, PR 8: the audit of the pseudo-labels. Draws the audit sample once (frozen like
    the frame list) and writes its images and pre-labels for the annotation tool; once
    the corrected export is there and the pass rule is set, scores the rule's labels
    against it and prints the pass rule."""
    audit = pseudo.audit
    if audit is None:
        return 0
    adir = REPO_ROOT / cfg.audit_dir
    drawn = audit_frames(split_frames, audit)
    card = {
        "split": pseudo.split,
        "per_match": audit.per_match,
        "seed": audit.seed,
        "frames_sha256": frames_checksum(split_frames),
        "images": drawn["image"].tolist(),
    }
    card_path = adir / "frames.json"
    if card_path.is_file():
        if json.loads(card_path.read_text()) != card:
            print(
                f"bfcv run: the audit sample in {cfg.audit_dir} was drawn under other settings "
                "and is frozen; move the directory away to draw another",
                file=sys.stderr,
            )
            return 1
    else:
        (adir / "images").mkdir(parents=True, exist_ok=True)
        for f in drawn.itertuples(index=False):
            shutil.copy2(REPO_ROOT / cfg.out_dir / f.split / f.image, adir / "images" / f.image)
        pre = pd.read_parquet(REPO_ROOT / cfg.prelabel_boxes)
        coco = coco_dict(drawn, pre[BOX_COLUMNS], cfg.classes)
        (adir / "prelabels.json").write_text(json.dumps(coco, indent=1))
        card_path.write_text(json.dumps(card, indent=1))
        print(f"audit: wrote {len(drawn)} frames and their pre-labels to {adir}", flush=True)
    corrected = adir / "corrected.json"
    if not corrected.is_file():
        print(
            f"audit: {len(drawn)} frames to correct by hand: the images in "
            f"{cfg.audit_dir / 'images'}, the pre-labels in {cfg.audit_dir / 'prelabels.json'}; "
            f"export the corrected COCO to {cfg.audit_dir / 'corrected.json'} and run again",
            flush=True,
        )
        return 0
    if all(v is None for v in audit.pass_rule.values()):
        print(
            "audit not scored: the pass rule is not set (dataset.pseudo_labels.audit.pass_rule); "
            "it is fixed before the audit is read",
            flush=True,
        )
        return 0
    try:
        found, notes = import_corrected(
            json.loads(corrected.read_text()), drawn, cfg.classes, cfg.ignore_class
        )
        if (found["class"] == cfg.ignore_class).any():
            raise ValueError("the audit frames carry no ignore regions")
    except (KeyError, ValueError) as e:
        print(f"bfcv run: {cfg.audit_dir / 'corrected.json'}: {e}", file=sys.stderr)
        return 1
    for note in notes:
        print(f"audit: {note}")
    labels, decisions = rule_labels(drawn, boxes[SOCCANA], boxes[SECOND], pseudo)
    scores = audit_scores(found, labels, decisions, pseudo)
    scores.to_parquet(REPO_ROOT / cfg.pseudo_dir / "audit.parquet", engine="pyarrow", index=False)
    print("audit, the rule's labels against the hand labels:")
    print(scores.round(3).to_string(index=False))
    print("audit pass rule (kept audit frames, both sources):")
    for metric, value, least, met in audit_verdict(scores, audit):
        print(f"  {metric}: {value:.3f} (at least {least:g}) {'met' if met else 'NOT met'}")
    return 0


def _eval_dataset(name: str, raw: Mapping[str, Any]) -> int:
    """A6: check the corrected labels against the frozen frame list, write them in the
    layout a training run reads, and count what the correction changed."""
    cfg = DatasetRunConfig.from_dict(name, raw)
    pseudo = _pseudo_config(cfg, raw)
    if _dataset_protected(cfg):
        return 1
    out = REPO_ROOT / cfg.out_dir
    needed = [cfg.frames, cfg.manifest, cfg.prelabel_boxes]
    if not all((REPO_ROOT / p).is_file() for p in needed):
        print(
            f"bfcv eval: no dataset in {cfg.out_dir}; `bfcv run {cfg.name}` first", file=sys.stderr
        )
        return 1
    frames = pd.read_parquet(REPO_ROOT / cfg.frames)
    prelabels = pd.read_parquet(REPO_ROOT / cfg.prelabel_boxes)
    manifest = json.loads((REPO_ROOT / cfg.manifest).read_text())
    for f in frames.itertuples(index=False):
        path = out / f.split / f.image
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != f.sha256:
            print(f"bfcv eval: {path} is missing or differs from the frame list", file=sys.stderr)
            return 1
    if frames_checksum(frames) != manifest["frames_sha256"]:
        print(f"bfcv eval: {cfg.frames} differs from its manifest", file=sys.stderr)
        return 1

    rows_out: list[dict[str, Any]] = []
    labels: list[pd.DataFrame] = []
    labels_sha: dict[str, str] = {}
    ignore_sha: dict[str, str] = {}
    problems: list[str] = []
    waiting: list[str] = []
    failed = False
    for split in SPLITS:
        corrected = REPO_ROOT / cfg.corrected(split)
        if not corrected.is_file():
            waiting.append(split)
            print(f"{split}: not corrected yet ({cfg.corrected(split)} is missing)", flush=True)
            continue
        split_frames = frames[frames["split"] == split]
        # A pseudo-labelled split leaves out the frames its rule dropped (PR 8): they stay
        # in the frame list and out of the layout. Every other split is corrected in full.
        dropped: list[str] = []
        dropped_path = REPO_ROOT / cfg.dropped(split)
        try:
            if dropped_path.is_file():
                if pseudo is None or split != pseudo.split:
                    raise ValueError(
                        f"{cfg.dropped(split)}: only the pseudo-labelled split leaves out frames"
                    )
                dropped = list(json.loads(dropped_path.read_text())["images"])
                unknown = sorted(set(dropped) - set(split_frames["image"]))
                if unknown:
                    raise ValueError(
                        f"{cfg.dropped(split)}: {unknown[0]} is not in the frame list of {split}"
                    )
                split_frames = split_frames[~split_frames["image"].isin(set(dropped))]
            found, notes = import_corrected(
                json.loads(corrected.read_text()), split_frames, cfg.classes, cfg.ignore_class
            )
            is_region = found["class"] == cfg.ignore_class
            if is_region.any() and split not in cfg.ignore_splits:
                raise ValueError(
                    f"{split}: {int(is_region.sum())} {cfg.ignore_class} boxes, which only "
                    f"{', '.join(cfg.ignore_splits)} may carry"
                )
        except (KeyError, ValueError) as e:
            print(f"bfcv eval: {cfg.corrected(split)}: {e}", file=sys.stderr)
            failed = True
            continue
        # The ignore regions are no class: the training layout never holds them.
        boxes, regions = found[~is_region], found[is_region]
        text = json.dumps(coco_dict(split_frames, boxes, cfg.classes), indent=1)
        (REPO_ROOT / cfg.annotations(split)).write_text(text)
        labels_sha[split] = hashlib.sha256(text.encode()).hexdigest()
        labels.append(found)
        problems += notes
        before = prelabels[
            (prelabels["split"] == split) & prelabels["image"].isin(set(split_frames["image"]))
        ]
        numbers: dict[str, float] = {"frames": len(split_frames)}
        if dropped_path.is_file():
            numbers["frames_dropped"] = len(dropped)
        numbers |= {f"boxes_{c}": int((boxes["class"] == c).sum()) for c in cfg.classes}
        if cfg.ignore_class is not None and split in cfg.ignore_splits:
            text = json.dumps(coco_dict(split_frames, regions, [cfg.ignore_class]), indent=1)
            path = REPO_ROOT / cfg.ignore_regions(split)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            ignore_sha[split] = hashlib.sha256(text.encode()).hexdigest()
            numbers[f"boxes_{cfg.ignore_class}"] = len(regions)
            if len(regions) == 0:
                problems.append(f"{split}: no {cfg.ignore_class} region in the file")
        numbers["prelabel_boxes"] = len(before)
        numbers |= label_changes(before, boxes, match_iou=0.5, same_iou=0.9)
        rows_out += [
            {"check": "dataset", "variant": split, "metric": m, "value": float(v)}
            for m, v in numbers.items()
        ]

    complete = not waiting and not failed
    manifest["labels_sha256"] = labels_sha
    manifest["ignore_sha256"] = ignore_sha
    # A training run reads this: it refuses a dataset whose split is not frozen.
    manifest["split_frozen"] = cfg.split_frozen
    # Where the labels of a pseudo-labelled split came from: rule values and teachers.
    written_path = REPO_ROOT / cfg.pseudo_dir / "written.json"
    manifest["pseudo_labels"] = (
        json.loads(written_path.read_text())
        if pseudo is not None and written_path.is_file()
        else None
    )
    manifest["dataset_sha256"] = (
        dataset_checksum(manifest["frames_sha256"], labels_sha, ignore_sha) if complete else None
    )
    (REPO_ROOT / cfg.manifest).write_text(json.dumps(manifest, indent=2))
    if labels:
        pd.concat(labels, ignore_index=True).to_parquet(
            REPO_ROOT / cfg.labels, engine="pyarrow", index=False
        )
    revision = git_revision(REPO_ROOT)
    df = results_table(rows_out, cfg.name, revision)
    written = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}")
    if rows_out:
        wide = df.pivot(index="metric", columns="variant", values="value")
        print(wide.loc[list(dict.fromkeys(df["metric"]))].to_string())
    for line in problems[:20]:
        print(f"  note: {line}")
    if len(problems) > 20:
        print(f"  and {len(problems) - 20} more notes")
    print(f"wrote: {written}")
    if complete:
        frozen = "frozen" if cfg.split_frozen else "NOT frozen (dataset.split_frozen)"
        print(f"dataset checksum {manifest['dataset_sha256']}  split {frozen}")
    return 0 if complete else 1


def _round_detectors(
    system: SystemConfig, cfg: DetectorRoundConfig, device: str
) -> dict[str, Detector]:
    """The three lines of one system of a detector round (A6, R2): its person classes,
    the ball on the full frame, the ball on tiles. One loaded model, every box from the
    score floor up; the operating thresholds come after, in ``eval``. The round's
    ``num_threads``, when set, is applied before the model loads."""
    settings = system.settings
    people, balls = system.ids(PERSON, cfg.ball_class), system.ids(BALL, cfg.ball_class)
    person: Detector
    ball: Detector
    if system.backend == "ultralytics":
        if cfg.num_threads is not None:
            pin_ultralytics_threads(cfg.num_threads)
        yolo = load_yolo(resolve_weights(SoccanaWeights(**settings["weights"])))

        def predict(section: str, ids: tuple[int, ...]) -> Detector:
            args = {**settings[section], "classes": ids, "conf": cfg.score_floor}
            return UltralyticsDetector(yolo, YoloPredictConfig.from_dict(args, device))

        person, ball = predict("person", people), predict("ball", balls)
    else:
        weights = RFDetrWeights(
            file=str(settings["weights"]["file"]), sha256=settings["weights"]["sha256"]
        )
        path = resolve_rfdetr_weights(weights, rfdetr_weights_root(REPO_ROOT / ".env"))
        if cfg.num_threads is not None:
            set_num_threads(cfg.num_threads)
        model = load_rfdetr(path, device, settings.get("resolution"))
        same = {i: i for i in system.class_names}
        merge = settings.get("agnostic_nms_iou")
        person = RFDetrDetector(model, RFDetrConfig(people, cfg.score_floor, same, merge))
        ball = RFDetrDetector(model, RFDetrConfig(balls, cfg.score_floor, same, None))
    return {
        PERSON: person,
        BALL: ball,
        BALL_TILES: TiledDetector(ball, TileConfig.from_dict(cfg.tiles)),
    }


def _round_card(cfg: DetectorRoundConfig, system: SystemConfig, device: str) -> dict[str, Any]:
    """What fixes the boxes of a system: boxes made under another card are other boxes.
    The operating thresholds are not in it; they cut the boxes after they are made."""
    card = {
        "dataset_sha256": cfg.dataset_sha256,
        "splits": [cfg.val_split, cfg.test_split],
        "score_floor": cfg.score_floor,
        "tiles": dict(cfg.tiles),
        "device": device,
        "machine": machine_id(),
        "num_threads": cfg.num_threads,
        "system": {k: v for k, v in system.settings.items() if k != "thresholds"},
    }
    return json.loads(json.dumps(card))


def _round_setup(
    kind: str, name: str, raw: Mapping[str, Any]
) -> tuple[DetectorRoundConfig, dict[str, Any]] | None:
    """Config and dataset manifest of a detector round; None, with a message, if the
    round would write under data/ or the dataset is not the pinned, checked one."""
    cfg = DetectorRoundConfig.from_dict(name, raw)
    data = (REPO_ROOT / "data").resolve()
    protected = [p for p in cfg.written() if (REPO_ROOT / p).resolve().is_relative_to(data)]
    if protected:
        print(
            f"bfcv {kind}: a detector round writes nothing under data/: "
            f"{', '.join(map(str, protected))}",
            file=sys.stderr,
        )
        return None
    try:
        return cfg, check_round_dataset(cfg, REPO_ROOT)
    except RoundRefused as e:
        print(f"bfcv {kind}: {e}", file=sys.stderr)
        return None


def _run_detector_round(name: str, raw: Mapping[str, Any]) -> int:
    """A6, R2: the boxes of every system on the val and the test split of the dataset,
    from the score floor up. One table per system; a system that has its table is not
    run again."""
    setup = _round_setup("run", name, raw)
    if setup is None:
        return 1
    cfg, manifest = setup
    device = str(raw["device"])
    truth = load_truth(cfg, REPO_ROOT, manifest)
    revision = git_revision(REPO_ROOT)
    print(f"config {cfg.name}  frames {len(truth.frames)}  dataset {cfg.dataset_sha256}")
    for system in cfg.systems:
        out = REPO_ROOT / cfg.predictions(system.name)
        card = _round_card(cfg, system, device)
        if out.is_file():
            made = json.loads((REPO_ROOT / cfg.card(system.name)).read_text())
            if {k: made.get(k) for k in card} != card:
                print(
                    f"bfcv run: the boxes of {system.name} in {cfg.out_dir} were made on another "
                    "dataset or under other settings. Give the changed config another out_dir.",
                    file=sys.stderr,
                )
                return 1
            print(f"{system.name}: boxes kept ({cfg.predictions(system.name)})", flush=True)
            continue
        try:
            detectors = _round_detectors(system, cfg, device)
            boxes = predict_frames(
                truth.frames, REPO_ROOT / cfg.dataset, detectors, system.class_names
            )
        except (RoundRefused, RuntimeError, FileNotFoundError, ValueError, ImportError) as e:
            print(f"bfcv run: {system.name}: {e}", file=sys.stderr)
            return 1
        out.parent.mkdir(parents=True, exist_ok=True)
        boxes.to_parquet(out, engine="pyarrow", index=False)
        made = card | {"commit": revision.commit, "dirty": revision.dirty}
        (REPO_ROOT / cfg.card(system.name)).write_text(json.dumps(made, indent=2))
        print(f"{system.name}: wrote {out} ({len(boxes)} boxes)", flush=True)
    print(f"next: `bfcv eval {cfg.name}`")
    return 0


def _panorama_round_detectors(
    cfg: panorama_round.PanoramaRoundConfig, system: panorama_round.RoundSystem
) -> dict[str, Detector]:
    """R3: one loaded RF-DETR checkpoint, its person and its ball line, both on tiles,
    every box from the score floor up."""
    weights = RFDetrWeights(file=system.weights_file, sha256=system.weights_sha256)
    path = resolve_rfdetr_weights(weights, rfdetr_weights_root(REPO_ROOT / ".env"))
    model = load_rfdetr(path, cfg.device, system.resolution)
    same = {i: i for i in system.class_names}
    tiles = TileConfig.from_dict(cfg.tiles)
    people = system.ids(PERSON, cfg.ball_class)
    balls = system.ids(BALL, cfg.ball_class)
    person = RFDetrDetector(
        model, RFDetrConfig(people, cfg.score_floor, same, system.agnostic_nms_iou)
    )
    ball = RFDetrDetector(model, RFDetrConfig(balls, cfg.score_floor, same, None))
    return {PERSON: TiledDetector(person, tiles), BALL: TiledDetector(ball, tiles)}


def _run_panorama_round(cfg: panorama_round.PanoramaRoundConfig) -> int:
    """R3: the boxes of every system on the tiles of the whole val frames, from the score
    floor up. One table per system; a system that has its table is not run again."""
    try:
        truth = panorama_round.load_truth(cfg, REPO_ROOT)
    except RoundRefused as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    unpinned = [s.name for s in cfg.systems if s.weights_sha256 is None]
    if unpinned:
        print(
            f"bfcv run: the weights of {', '.join(unpinned)} are not pinned (sha256)",
            file=sys.stderr,
        )
        return 1
    revision = git_revision(REPO_ROOT)
    set_deterministic(0)
    print(f"config {cfg.name}  frames {len(truth.frames)}  dataset {cfg.dataset_sha256}")
    for system in cfg.systems:
        out = REPO_ROOT / cfg.predictions(system.name)
        card = panorama_round.system_card(cfg, system)
        if out.is_file():
            made = json.loads((REPO_ROOT / cfg.card(system.name)).read_text())
            if not panorama_round.same_card(made, card):
                print(
                    f"bfcv run: the boxes of {system.name} in {cfg.out_dir} were made under "
                    "other settings. Give the changed config another out_dir.",
                    file=sys.stderr,
                )
                return 1
            print(f"{system.name}: boxes kept ({cfg.predictions(system.name)})", flush=True)
            continue
        try:
            detectors = _panorama_round_detectors(cfg, system)
            boxes = predict_frames(
                truth.frames, REPO_ROOT / cfg.images, detectors, system.class_names
            )
        except (RoundRefused, RuntimeError, FileNotFoundError, ValueError, ImportError) as e:
            print(f"bfcv run: {system.name}: {e}", file=sys.stderr)
            return 1
        out.parent.mkdir(parents=True, exist_ok=True)
        boxes.to_parquet(out, index=False)
        made = card | {"commit": revision.commit, "dirty": revision.dirty}
        (REPO_ROOT / cfg.card(system.name)).write_text(json.dumps(made, indent=2))
        print(f"{system.name}: wrote {out} ({len(boxes)} boxes)", flush=True)
    print(f"next: `bfcv eval {cfg.name}`")
    return 0


def _eval_panorama_round(cfg: panorama_round.PanoramaRoundConfig) -> int:
    """R3: each system's operating thresholds on the val frames (or fixed, step 5b), its
    numbers on the scored frames, pooled and with ``by_match`` per match, the recall on the
    hand-drawn labels with ``hand_drawn``, and the pass rule on the pooled numbers."""
    try:
        truth = panorama_round.load_truth(cfg, REPO_ROOT)
    except RoundRefused as e:
        print(f"bfcv eval: {e}", file=sys.stderr)
        return 1
    seeds = pd.DataFrame(columns=[*BOX_COLUMNS])
    if cfg.hand_seeds:
        missing = [str(p) for p in cfg.hand_seeds if not (REPO_ROOT / p).is_file()]
        if missing:
            print(f"bfcv eval: seed tables missing: {missing}", file=sys.stderr)
            return 1
        seeds = pd.concat([pd.read_parquet(REPO_ROOT / p) for p in cfg.hand_seeds])
    matches = sorted(truth.frames["match"].astype(str).unique()) if cfg.by_match else []
    rows: list[dict[str, Any]] = []
    numbers: dict[str, dict[str, float]] = {}
    for system in cfg.systems:
        path = REPO_ROOT / cfg.predictions(system.name)
        if not path.is_file():
            print(f"bfcv eval: no boxes of {system.name}; `bfcv run {cfg.name}` first",
                  file=sys.stderr)  # fmt: skip
            return 1
        made = json.loads((REPO_ROOT / cfg.card(system.name)).read_text())
        if not panorama_round.same_card(made, panorama_round.system_card(cfg, system)):
            print(
                f"bfcv eval: the boxes of {system.name} were made under other settings than "
                "the config names",
                file=sys.stderr,
            )
            return 1
        pred = pd.read_parquet(path)
        chosen = panorama_round.thresholds_of(cfg, system, truth, pred)
        at = {line: v["threshold"] for line, v in chosen.items()}
        numbers[system.name] = panorama_round.metrics(cfg, system, truth, pred, at)
        numbers[system.name] |= {f"f1_{line}": v["f1"] for line, v in chosen.items()}
        if cfg.hand_seeds:
            numbers[system.name] |= panorama_round.hand_metrics(cfg, system, truth, pred, at, seeds)
        rows += [
            {"check": "r3", "variant": system.name, "metric": m, "value": v}
            for m, v in numbers[system.name].items()
        ]
        for match in matches:
            part, mine = panorama_round.of_match(truth, pred, match)
            own = panorama_round.metrics(cfg, system, part, mine, at)
            if cfg.hand_seeds:
                own |= panorama_round.hand_metrics(cfg, system, part, mine, at, seeds)
            numbers[f"{system.name}@{match}"] = own
            rows += [
                {"check": "r3_match", "variant": f"{system.name}@{match}", "metric": m, "value": v}
                for m, v in own.items()
            ]
    passed = panorama_round.pass_rows(cfg, numbers)
    rows += passed
    revision = git_revision(REPO_ROOT)
    df = results_table(rows, cfg.name, revision)
    written = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    table = pd.DataFrame(numbers)
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(table.round(3).to_string())
    print(f"pass rule, {cfg.judged} against {cfg.baseline}:")
    for r in passed:
        print(f"  {r['metric']:<28} {r['value']:.3f}")
    print(f"wrote: {written}")
    return 0


def _eval_detector_round(name: str, raw: Mapping[str, Any]) -> int:
    """A6, R2: fix the operating thresholds on the val split, score every system on the
    test split, pooled and per match, and print the pass rule."""
    setup = _round_setup("eval", name, raw)
    if setup is None:
        return 1
    cfg, manifest = setup
    device = str(raw["device"])
    # The test split is scored once, with every system: no numbers for a part of them.
    predictions: dict[str, pd.DataFrame] = {}
    commits: set[str] = set()
    for system in cfg.systems:
        path = REPO_ROOT / cfg.predictions(system.name)
        if not path.is_file():
            print(
                f"bfcv eval: no boxes of {system.name}; `bfcv run {cfg.name}` first. The test "
                "split is scored with every system at once.",
                file=sys.stderr,
            )
            return 1
        card = _round_card(cfg, system, device)
        made = json.loads((REPO_ROOT / cfg.card(system.name)).read_text())
        if {k: made.get(k) for k in card} != card:
            print(
                f"bfcv eval: the boxes of {system.name} were made on another dataset or under "
                "other settings than the config names",
                file=sys.stderr,
            )
            return 1
        predictions[system.name] = pd.read_parquet(path)
        commits.add(str(made.get("commit")))
    if len(commits) != 1:
        print(
            f"bfcv eval: the boxes of the systems were made from more than one commit "
            f"({', '.join(sorted(commits))}); a round runs every system from one commit",
            file=sys.stderr,
        )
        return 1
    run_info = RunInfo(machine=machine_id(), num_threads=cfg.num_threads)
    made_by = {"commit": commits.pop(), **asdict(run_info)}

    truth = load_truth(cfg, REPO_ROOT, manifest)
    val = truth.of(list(truth.frames["image"][truth.frames["split"] == cfg.val_split]))
    chosen = {s.name: choose_thresholds(cfg, s, val, predictions[s.name]) for s in cfg.systems}
    (REPO_ROOT / cfg.thresholds_file).write_text(json.dumps(chosen, indent=2))
    thresholds = {s: {line: v["threshold"] for line, v in c.items()} for s, c in chosen.items()}

    rows: list[dict[str, Any]] = [
        {"check": "thresholds", "variant": s, "metric": f"{line}_{k}", "value": v}
        for s, c in chosen.items()
        for line, numbers in c.items()
        for k, v in numbers.items()
    ]
    set1 = set1_rows(cfg, truth, predictions, thresholds)
    rule1 = pass_rows_set1(cfg, set1)
    try:
        rule2 = pass_rows_set2(cfg, REPO_ROOT, made_by)
    except RoundRefused as e:
        print(f"bfcv eval: {e}", file=sys.stderr)
        return 1
    rows += set1 + rule1 + (rule2 or [])
    if rule2 is not None:
        met = float(rule1[-1]["value"] and rule2[-1]["value"])
        rows.append({"check": "pass_rule", "variant": "round", "metric": "met", "value": met})

    revision = git_revision(REPO_ROOT)
    df = results_table(rows, cfg.name, revision, run_info)
    written = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}  dataset {cfg.dataset_sha256}")
    print(f"machine {run_info.machine}  num_threads {run_info.num_threads}")
    print(f"== operating thresholds, chosen on {cfg.val_split} unless fixed in the config")
    for s, c in chosen.items():
        parts = [
            f"{line} {c[line]['threshold']:.2f} (F1 {c[line]['f1_val']:.3f})" for line in LINES
        ]
        print(f"  {s}: {', '.join(parts)}{'  fixed' if c[PERSON]['fixed'] else ''}")
    table = pd.DataFrame(set1)
    table[["system", "scope"]] = table["variant"].str.split("/", n=1, expand=True)
    names = [s.name for s in cfg.systems]
    print(f"== set 1, {cfg.test_split} split, pooled")
    pooled = table[table["scope"] == POOLED].pivot(index="metric", columns="system", values="value")
    print(pooled.loc[list(dict.fromkeys(table["metric"])), names].to_string(na_rep="n/a"))
    print("== set 1, the judged lines per match")
    judged = table[table["metric"].isin(["player_recall", "ap50_person", f"{BALL}_recall"])]
    per_match = judged[judged["scope"] != POOLED].pivot(
        index=["scope", "metric"], columns="system", values="value"
    )
    print(per_match[names].to_string(na_rep="n/a"))
    print(f"== pass rule, {cfg.judged} against {cfg.baseline}")
    for label, rule in (("set 1", rule1), ("set 2", rule2)):
        if rule is None:
            print(f"  {label}: not run (set2.results names no table yet)")
            continue
        by_metric = {r["metric"]: r["value"] for r in rule}
        for metric in [m[: -len("_met")] for m in by_metric if m.endswith("_met")]:
            verdict = "met" if by_metric[f"{metric}_met"] else "NOT met"
            print(
                f"  {label}: {metric} worse by {by_metric[f'{metric}_worse_by']:.3f}, "
                f"bound {by_metric[f'{metric}_bound']:g}: {verdict}"
            )
        print(f"  {label}: {'met' if by_metric['met'] else 'NOT met'}")
    if rule2 is None:
        print("  round: open until set 2 has run")
    else:
        print(f"  round: {'met' if rows[-1]['value'] else 'NOT met'}")
    print(f"ball line on tiles ({BALL_TILES}) and every other number: reported, not judged")
    print(f"wrote: {written}")
    return 0


def _run_train(path: Path, raw: Mapping[str, Any]) -> int:
    """A6: fine-tune the RF-DETR detector on a checked, frozen dataset. Checkpoints go
    under weights/, with the config, the commit hash and the dataset checksum."""
    cfg = TrainRunConfig.from_dict(path.stem, raw)
    revision = git_revision(REPO_ROOT)
    if revision.dirty and not cfg.allow_dirty:
        print(
            "bfcv run: the working tree has uncommitted changes; commit them, so the run "
            "card names the code that trained, or set train.allow_dirty",
            file=sys.stderr,
        )
        return 1
    try:
        weights = resolve_rfdetr_weights(cfg.base_weights, rfdetr_weights_root(REPO_ROOT / ".env"))
        dirty = " (dirty)" if revision.dirty else ""
        print(
            f"config {cfg.name}  commit {revision.commit[:12]}{dirty}  device {cfg.device}  "
            f"start {cfg.base_weights.file}",
            flush=True,
        )
        out = fine_tune(cfg, REPO_ROOT, weights, revision, path.read_text(), load_rfdetr)
    except (TrainRefused, RuntimeError, FileNotFoundError, ValueError, ImportError) as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    card = json.loads((out / RUN_CARD).read_text())
    for name, sha in card["checkpoints"].items():
        print(f"wrote: {out / name}  sha256 {sha}")
    print(f"run card: {out / RUN_CARD}  dataset {card['dataset_sha256']}")
    return 0


def _run_shots(name: str, raw: Mapping[str, Any]) -> int:
    """A6: cut every file under a video directory into shots and write one row per shot,
    with the signals of the main-camera flag, and a contact sheet per file."""
    cfg = ShotsRunConfig.from_dict(name, raw)
    data = (REPO_ROOT / "data").resolve()
    protected = [p for p in cfg.written() if (REPO_ROOT / p).resolve().is_relative_to(data)]
    if protected:
        print(
            f"bfcv run: a shots run writes nothing under data/: {', '.join(map(str, protected))}",
            file=sys.stderr,
        )
        return 1
    try:
        root = video_root(REPO_ROOT / ".env") / cfg.root
    except RuntimeError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    files = sorted(p for p in root.glob(cfg.glob) if p.is_file())
    if not files:
        print(f"bfcv run: no video file matches {cfg.glob} under {root}", file=sys.stderr)
        return 1

    heights = (
        None
        if cfg.detector is None
        else _player_heights(raw["weights"], cfg.detector, str(raw["device"]))
    )
    print(f"config {cfg.name}  files {len(files)}", flush=True)
    rows: list[dict[str, Any]] = []
    failed: list[str] = []
    for path in files:
        rel = path.relative_to(root).as_posix()
        try:
            shots = load_or_detect(
                path, cfg.shots, REPO_ROOT / cfg.cache_dir / f"{rel}.json", heights
            )
            if cfg.sheets_dir is not None:
                labels = [f"{i} {'M' if s.main_camera else '-'}" for i, s in enumerate(shots, 1)]
                thumbs = shot_thumbnails(path, shots, cfg.thumb_width_px)
                sheet = REPO_ROOT / cfg.sheets_dir / f"{rel}.jpg"
                sheet.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(sheet), contact_sheet(thumbs, labels, cfg.sheet_columns)):
                    raise ValueError(f"cannot write {sheet}")
        except (OSError, ValueError) as e:
            print(f"bfcv run: {rel}: {e}", file=sys.stderr)
            failed.append(rel)
            continue
        rows.extend(_shot_rows(rel, shots))
        n_main = sum(s.main_camera for s in shots)
        print(f"  {rel}: {len(shots)} shots, {n_main} main camera", flush=True)

    table = pd.DataFrame(rows, columns=SHOT_COLUMNS)
    out = REPO_ROOT / cfg.table
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, engine="pyarrow", index=False)
    print(f"wrote: {out}")
    main = table[table["main_camera"].astype(bool)]
    print(
        f"shots {len(table)}, main camera {len(main)}, "
        f"frames in main-camera shots {int(main['n_frames'].sum())} "
        f"of {int(table['n_frames'].sum())}, failed files {len(failed)}"
    )
    return 1 if failed else 0


def _run_video(name: str, raw: Mapping[str, Any]) -> int:
    """A5: the pipeline on clips cut from plain video files, calibrated live. With
    ``videos.shots`` or an ``anchor_frame`` (A6) a file is cut by frames, not seconds."""
    cfg = PipelineConfig.from_dict(name, raw)
    video = VideoRunConfig.from_dict(raw, cfg.actions)
    outputs = OutputPaths.from_dict(raw["outputs"])
    data = (REPO_ROOT / "data").resolve()
    written = [*outputs.all(), cfg.homographies, video.frames_dir, video.work_dir]
    if video.shots is not None:
        written.append(video.shots.cache_dir)
    protected = [p for p in written if (REPO_ROOT / p).resolve().is_relative_to(data)]
    if protected:
        print(
            f"bfcv run: a video run writes nothing under data/: {', '.join(map(str, protected))}",
            file=sys.stderr,
        )
        return 1
    try:
        root = video_root(REPO_ROOT / ".env")
    except RuntimeError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1

    cache = REPO_ROOT / cfg.homographies
    calibrated = cached_clip_ids(cache)
    clips: list[ClipInfo] = []
    print(f"config {cfg.name}  videos {len(video.clips)}", flush=True)
    heights = (
        None
        if video.shots is None or video.shots.detector is None
        else _player_heights(raw["weights"], video.shots.detector, str(raw["device"]))
    )
    for entry in video.clips:
        # One clip in seconds, as before, or the clips its shots and anchor frame give.
        try:
            info = probe(root / entry.file)
            if video.shots is None and entry.anchor_frame is None:
                cuts = [(entry, None)]
            else:
                shots = None
                if video.shots is not None:
                    shots = load_or_detect(
                        root / entry.file,
                        video.shots.config,
                        REPO_ROOT / video.shots.cache_dir / f"{entry.clip_id}.json",
                        heights,
                    )
                    n_main = sum(s.main_camera for s in shots)
                    print(
                        f"  {entry.clip_id}: {len(shots)} shots, {n_main} main camera", flush=True
                    )
                planned, skipped = plan_clips(entry, shots)
                for line in skipped:
                    print(f"  {entry.clip_id}: skipped, {line}", flush=True)
                cuts = [(c.clip, c) for c in planned]
        except (OSError, ValueError) as e:
            print(f"bfcv run: {entry.clip_id}: {e}", file=sys.stderr)
            return 1
        for v, cut in cuts:
            clip_dir = REPO_ROOT / video.frames_dir / v.clip_id
            try:
                if cut is None:
                    n_frames = extract_frames(
                        root / v.file,
                        clip_dir,
                        v.start_s,
                        v.end_s,
                        video.jpeg_quality,
                        video.fps,
                    )
                else:
                    n_frames = extract_frame_range(
                        root / v.file,
                        clip_dir,
                        cut.first_frame,
                        cut.last_frame,
                        video.jpeg_quality,
                        video.fps,
                    )
            except (OSError, ValueError) as e:
                print(f"bfcv run: {v.clip_id}: {e}", file=sys.stderr)
                return 1
            clip = video_clip_info(v, clip_dir)
            clips.append(clip)
            fps = info.fps if video.fps is None else video.fps
            resampled = "" if video.fps is None else f" (file {info.fps:.2f} fps)"
            print(
                f"  {v.clip_id}: {n_frames} frames, {info.width_px}x{info.height_px}, "
                f"{fps:.2f} fps{resampled}, action {v.action_class}",
                flush=True,
            )
            if cfg.ball_track is not None and abs(fps - cfg.ball_track.fps) > 0.01:
                print(
                    f"  {v.clip_id}: note, the ball track is set for {cfg.ball_track.fps} fps",
                    flush=True,
                )
            if v.clip_id in calibrated:
                continue
            try:
                rows = calibrate(
                    clip,
                    (info.width_px, info.height_px),
                    tvcalib_root(REPO_ROOT / ".env"),
                    REPO_ROOT / video.work_dir / v.clip_id,
                    video.calibration,
                )
            except (RuntimeError, subprocess.CalledProcessError) as e:
                print(f"bfcv run: {v.clip_id}: calibration failed: {e}", file=sys.stderr)
                return 1
            add_to_cache(cache, rows, [v.clip_id])
            print(f"  {v.clip_id}: calibrated {len(rows)} frames -> {cfg.homographies}", flush=True)

    set_deterministic(cfg.seed)
    stages = build_stages(cfg, REPO_ROOT)
    run = run_pipeline(clips, stages, cfg, on_clip=_print_clip)
    for out in write_run(run, outputs, REPO_ROOT):
        print(f"wrote: {out}")
    card = write_run_card(
        REPO_ROOT / outputs.detections.parent, git_revision(REPO_ROOT), cfg.num_threads
    )
    print(f"wrote: {card}")
    track = "" if outputs.ball_track is None else f"ball track {len(run.ball_track)} rows, "
    print(
        f"detections {len(run.detections)} rows, ball {len(run.ball)} clips, "
        f"pitch control {len(run.pitch_control)} rows, {track}skipped {len(run.skipped)} clips"
    )
    return 0


def _heldout_configs(
    name: str, raw: Mapping[str, Any]
) -> tuple[PipelineConfig, HeldoutConfig, OutputPaths] | None:
    """The configs of a held-out run, or None (with a message) if it would write under
    ``data/``."""
    cfg = PipelineConfig.from_dict(name, raw)
    held = HeldoutConfig.from_dict(raw, cfg.actions)
    if held.guard is not None and cfg.max_loss_ndc is None:
        print("bfcv: heldout.guard needs calibration_guard.max_loss_ndc", file=sys.stderr)
        return None
    outputs = OutputPaths.from_dict(raw["outputs"])
    data = (REPO_ROOT / "data").resolve()
    written = [*outputs.all(), cfg.homographies, *held.written(), held.results_dir]
    protected = [p for p in written if (REPO_ROOT / p).resolve().is_relative_to(data)]
    if protected:
        print(
            f"bfcv: a held-out run writes nothing under data/: {', '.join(map(str, protected))}",
            file=sys.stderr,
        )
        return None
    return cfg, held, outputs


def _run_heldout(name: str, raw: Mapping[str, Any]) -> int:
    """H1: every labelled clip, calibrated live, one clip at a time and resumable."""
    configs = _heldout_configs(name, raw)
    if configs is None:
        return 1
    cfg, held, outputs = configs
    try:
        root = gsr_root(REPO_ROOT / ".env")
        tvcalib = tvcalib_root(REPO_ROOT / ".env")
    except RuntimeError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1

    clips = discover_setpiece_clips(root, cfg.splits, (*cfg.actions, *held.actions))
    n_standard = sum(c.action_class in cfg.actions for c in clips)
    print(
        f"config {cfg.name}  clips {len(clips)} "
        f"({STANDARD} {n_standard}, {HELDOUT} {len(clips) - n_standard})",
        flush=True,
    )
    cohort = pd.DataFrame(
        [(c.split, c.clip_id, c.action_class) for c in clips],
        columns=["split", "clip_id", "action_class"],
    )
    (REPO_ROOT / held.cohort).parent.mkdir(parents=True, exist_ok=True)
    cohort.to_parquet(REPO_ROOT / held.cohort, index=False)

    # One clip at a time, calibration then pipeline, so a run that stops has whole
    # clips and one that goes wrong shows it on the first clip.
    cache = REPO_ROOT / cfg.homographies
    calibrated = cached_clip_ids(cache)
    stages: Stages | None = None
    runs: list[tuple[str, ClipRun]] = []
    failed: list[str] = []
    for i, clip in enumerate(clips):
        part_dir = REPO_ROOT / held.parts_dir / clip.clip_id
        run = read_part(part_dir)
        if run is None:
            if clip.clip_id not in calibrated:
                image = load_frame(clip.clip_path, 1)
                try:
                    if image is None:
                        raise RuntimeError("frame 1 is missing")
                    rows = calibrate(
                        clip,
                        (image.shape[1], image.shape[0]),
                        tvcalib,
                        REPO_ROOT / held.work_dir / clip.clip_id,
                        held.calibration,
                    )
                    add_to_cache(cache, rows, [clip.clip_id])
                    calibrated.add(clip.clip_id)
                except (RuntimeError, subprocess.CalledProcessError) as e:
                    # The clip stays without homographies and the pipeline skips it.
                    print(f"  [{i + 1}] {clip.clip_id}: calibration failed: {e}", file=sys.stderr)
            if not cache.is_file():
                failed.append(clip.clip_id)
                continue
            try:
                if stages is None:
                    stages = build_stages(cfg, REPO_ROOT)
                stages = replace(stages, calibrator=TVCalibCache(cache, cfg.max_loss_ndc))
                # Seeded per clip, so a resumed run gives what an unbroken one gives.
                set_deterministic(cfg.seed)
                run = run_clip(clip, stages, cfg)
            except Exception as e:  # one clip must not end a run of hours
                print(f"  [{i + 1}] {clip.clip_id}: failed: {e!r}", file=sys.stderr)
                failed.append(clip.clip_id)
                continue
            write_part(part_dir, run)
        runs.append((clip.clip_id, run))
        _print_clip(i, clip, run)
    if failed:
        print(
            f"bfcv run: {len(failed)} clips failed, no tables written; run again to retry: "
            f"{', '.join(failed)}",
            file=sys.stderr,
        )
        return 1

    combined = combine(runs)
    for out in write_run(combined, outputs, REPO_ROOT):
        print(f"wrote: {out}")
    print(
        f"detections {len(combined.detections)} rows, ball {len(combined.ball)} clips, "
        f"pitch control {len(combined.pitch_control)} rows, "
        f"skipped {len(combined.skipped)} clips"
    )
    for clip_id, reason in combined.skipped:
        print(f"  skipped {clip_id}: {reason}")
    return 0


def _heldout_gt(held: HeldoutConfig, cohort: pd.DataFrame, max_frame: int) -> pd.DataFrame:
    """The GT players of the cohort, built from the labels on the first call. The table
    is written only once it reproduces the reference."""
    path = REPO_ROOT / held.gt_detections
    if path.is_file():
        return pd.read_parquet(path)
    reference = pd.read_parquet(REPO_ROOT / held.reference_gt)
    root = gsr_root(REPO_ROOT / ".env")
    parts = [
        gt_players(
            load_labels(root / split / clip_id),
            ClipInfo(split, clip_id, root / split / clip_id, action, 0),
            max_frame,
            held.gt_margin_m,
        )
        for split, clip_id, action in cohort.itertuples(index=False, name=None)
    ]
    gt = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=GT_COLUMNS)
    check_reference(gt, reference)
    path.parent.mkdir(parents=True, exist_ok=True)
    gt.to_parquet(path, index=False)
    return gt


def _eval_heldout(name: str, raw: Mapping[str, Any]) -> int:
    """H1: detection, position error, calibration and team purity per clip group."""
    configs = _heldout_configs(name, raw)
    if configs is None:
        return 1
    cfg, held, outputs = configs
    n_frames = 2 * cfg.frame_window + 1
    try:
        cohort = pd.read_parquet(REPO_ROOT / held.cohort)
        detections = pd.read_parquet(REPO_ROOT / outputs.detections)
        reference_gt = pd.read_parquet(REPO_ROOT / held.reference_gt)
        gt = _heldout_gt(held, cohort, n_frames)
        n_checked = check_reference(gt, reference_gt)
    except FileNotFoundError as e:
        print(f"bfcv eval: missing input: {e.filename or e}", file=sys.stderr)
        return 1
    except (RuntimeError, ValueError) as e:
        print(f"bfcv eval: {e}", file=sys.stderr)
        return 1
    print(f"GT from the labels equals {held.reference_gt} on {n_checked} clips")

    def scored(
        dets: pd.DataFrame,
        homographies: Path,
        clips: pd.DataFrame,
        max_loss_ndc: float | None = None,
    ) -> list:
        scores = score(
            clips,
            dets,
            gt,
            TVCalibCache(REPO_ROOT / homographies, max_loss_ndc),
            n_frames,
            held.match_gate_m,
            held.purity_min_matched,
        )
        return [scores, heldout_result_rows(scores, cfg.actions, held.purity_low, held.expect)]

    scores, rows = scored(detections, cfg.homographies, cohort, cfg.max_loss_ndc)
    if held.guard is not None:
        # H1c: the same run without the guard, on the same homography table.
        try:
            baseline = pd.read_parquet(REPO_ROOT / held.guard.baseline_detections)
        except FileNotFoundError as e:
            print(f"bfcv eval: missing input: {e.filename or e}", file=sys.stderr)
            return 1
        unguarded, _ = scored(baseline, cfg.homographies, cohort)
        cache = REPO_ROOT / cfg.homographies
        frames = guard_frames(
            cohort,
            gt,
            calibration_frames(cohort["clip_id"], TVCalibCache(cache), n_frames),
            calibration_frames(cohort["clip_id"], TVCalibCache(cache, cfg.max_loss_ndc), n_frames),
            baseline,
            detections,
            held.guard,
        )
        (REPO_ROOT / held.guard.frames).parent.mkdir(parents=True, exist_ok=True)
        frames.to_parquet(REPO_ROOT / held.guard.frames, index=False)
        rows += guard_rows(frames, unguarded, scores, cfg.actions, held.purity_low, held.guard)
    if held.team is not None:
        rows += team_rows(scores, cfg.actions, held.team)
    if held.reference_run is not None:
        ref = held.reference_run
        standard = cohort[cohort["action_class"].isin(cfg.actions)]
        _, ref_rows = scored(
            pd.read_parquet(REPO_ROOT / ref.detections), ref.homographies, standard
        )
        rows += [
            {**r, "variant": f"{STANDARD}_cached"}
            for r in ref_rows
            if r["check"] == "heldout" and r["variant"] == STANDARD
        ]

    (REPO_ROOT / held.clips).parent.mkdir(parents=True, exist_ok=True)
    scores.clips.to_parquet(REPO_ROOT / held.clips, index=False)
    revision = git_revision(REPO_ROOT)
    df = results_table(rows, cfg.name, revision)
    out = write_results(df, REPO_ROOT / held.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}")
    groups = df[df["variant"].isin([STANDARD, f"{STANDARD}_cached", HELDOUT])]
    wide = groups[groups["check"] == "heldout"].pivot(
        index="metric", columns="variant", values="value"
    )
    print(wide.loc[[m for m in dict.fromkeys(groups["metric"]) if m in wide.index]].to_string())
    for r in df[df["check"] == "heldout_expectation"].itertuples():
        print(f"expectation {r.metric}: {'met' if r.value else 'not met'}")
    if held.guard is not None:
        guard = df[df["check"] == "guard"].pivot(index="metric", columns="variant", values="value")
        metrics = list(dict.fromkeys(df.loc[df["check"] == "guard", "metric"]))
        print(guard.loc[metrics, ["all", STANDARD, HELDOUT]].to_string())
        for r in df[df["check"] == "guard_pass"].itertuples():
            print(f"guard pass rule {r.metric}: {'met' if r.value else 'not met'}")
        print(f"per frame: {held.guard.frames}")
    if held.team is not None:
        team = df[df["check"] == "team"].pivot(index="metric", columns="variant", values="value")
        metrics = list(dict.fromkeys(df.loc[df["check"] == "team", "metric"]))
        print(team.loc[metrics, ["all", STANDARD, HELDOUT]].to_string())
        for r in df[df["check"] == "team_pass"].itertuples():
            print(f"team pass rule {r.metric}: {'met' if r.value else 'not met'}")
    print(f"per clip: {held.clips}")
    print(f"results: {out}")
    return 0


def _pose_estimator(cfg: PoseRunConfig) -> PoseEstimator | None:
    """The pose model of ``pose.backend``; None (after saying why) if it cannot load."""
    try:
        if isinstance(cfg.model, MediaPipePoseConfig):
            from bfcv.touch.pose_mediapipe import MediaPipePoseEstimator

            return MediaPipePoseEstimator.from_config(cfg.model, REPO_ROOT)
        if isinstance(cfg.model, RFDetrKeypointConfig):
            from bfcv.touch.pose_rfdetr import RFDetrKeypointEstimator

            return RFDetrKeypointEstimator.from_config(cfg.model, REPO_ROOT / ".env")
    except (RuntimeError, FileNotFoundError, ValueError, ImportError) as e:
        # Local pinned weights and an optional group; say what is missing.
        print(f"bfcv run: {e}", file=sys.stderr)
        return None
    assert isinstance(cfg.model, PoseModelConfig)
    return RtmlibPoseEstimator.from_config(cfg.model)


def _run_pose_table(cfg: PoseRunConfig, table: PoseTableConfig) -> int:
    """L1 pose round 2, diagnostic arm: an existing pose table reduced to COCO 17."""
    source = REPO_ROOT / table.source
    if not source.is_file():
        print(f"bfcv run: no pose table: {table.source}", file=sys.stderr)
        return 1
    rows = reduce_to_coco17(pd.read_parquet(source), cfg.min_keypoint_score)
    out = REPO_ROOT / cfg.output
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out, index=False)
    usable = float(rows["keypoint_height_px"].notna().mean()) if len(rows) else 0.0
    print(f"config {cfg.name}  {table.source} reduced to {table.skeleton}: {len(rows)} poses")
    print(f"wrote: {cfg.output}")
    print(f"keypoint height {100 * usable:.1f}%")
    return 0


def _run_pose(cfg: PoseRunConfig) -> int:
    """B2, B3: pose the players nearest the ball inside the label windows."""
    out = REPO_ROOT / cfg.output
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv run: pose output must not be under data/: {cfg.output}", file=sys.stderr)
        return 1
    if isinstance(cfg.model, PoseTableConfig):
        return _run_pose_table(cfg, cfg.model)
    windows = load_windows(REPO_ROOT / cfg.windows)
    cohort = _cohort_clips(cfg, windows, "bfcv run")
    if cohort is None:
        return 1
    clips = cohort
    if not clips:
        print(f"bfcv run: no labelled clip in {cfg.windows}", file=sys.stderr)
        return 1
    track_rows_of: dict[str, pd.DataFrame] = {}
    if cfg.ball_track is not None:
        if not (REPO_ROOT / cfg.ball_track).is_file():
            print(f"bfcv run: no ball track table: {cfg.ball_track}", file=sys.stderr)
            return 1
        table = pd.read_parquet(REPO_ROOT / cfg.ball_track)
        track_rows_of = {str(clip_id): rows for clip_id, rows in table.groupby("clip_id")}
        missing = [c.clip_id for c in clips if c.clip_id not in track_rows_of]
        if missing:
            print(
                f"bfcv run: no ball track for {', '.join(missing)}: {cfg.ball_track}",
                file=sys.stderr,
            )
            return 1
    estimator = _pose_estimator(cfg)
    if estimator is None:
        return 1
    ball = "gt" if cfg.ball_track is None else "track"
    print(
        f"config {cfg.name}  clips {len(clips)}  nearest_k {cfg.nearest_k}  ball {ball}",
        flush=True,
    )
    runs: list[tuple[ClipInfo, ClipPoseRun]] = []
    for i, clip in enumerate(clips):
        labels = _clip_labels(cfg, clip)
        if cfg.ball_track is None or cfg.ball_max_bridge is None:
            ball_xy = {f: b.centre_px for f, b in gt_ball_by_frame(labels).items()}
        else:
            series = from_track_rows(clip.clip_id, track_rows_of[clip.clip_id], cfg.ball_max_bridge)
            ball_xy = {
                int(f): (float(x), float(y))
                for f, (x, y) in zip(series.frame_idx, series.xy_px, strict=True)
                if not np.isnan(x)
            }
        run = pose_clip(
            clip,
            windows[clip.clip_id],
            _player_boxes(cfg, clip, labels),
            ball_xy,
            lambda f, clip=clip: load_frame(clip.clip_path, f),
            estimator,
            cfg,
        )
        runs.append((clip, run))
        print(
            f"  [{i + 1}] {clip.split}/{clip.clip_id}: {run.n_frames} frames, "
            f"{len(run.rows)} poses",
            flush=True,
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([run.rows for _, run in runs], ignore_index=True).to_parquet(out, index=False)
    print(f"wrote: {cfg.output}")
    for line in summary_lines(runs, cfg):
        print(line)
    return 0


def _run_depth(cfg: DepthRunConfig) -> int:
    """B4: depth of the ball and of the boxes nearest it on the touch and label frames."""
    out = REPO_ROOT / cfg.output
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv run: depth output must not be under data/: {cfg.output}", file=sys.stderr)
        return 1
    clips = _contact_clips(cfg, "run")
    if clips is None:
        return 1
    for what, path in (("input touch table", cfg.input_touches), ("ball track", cfg.ball_track)):
        if path is not None and not (REPO_ROOT / path).is_file():
            print(f"bfcv run: no {what}: {path}", file=sys.stderr)
            return 1
    windows = load_windows(REPO_ROOT / cfg.windows)
    touch_labels = load_touches(REPO_ROOT / cfg.touches)
    stored = pd.read_parquet(REPO_ROOT / cfg.input_touches)
    track_rows_of: dict[str, pd.DataFrame] = {}
    if cfg.ball_track is not None:
        table = pd.read_parquet(REPO_ROOT / cfg.ball_track)
        track_rows_of = {str(clip_id): rows for clip_id, rows in table.groupby("clip_id")}
        missing = [c.clip_id for c in clips if c.clip_id not in track_rows_of]
        if missing:
            print(
                f"bfcv run: no ball track for {', '.join(missing)}: {cfg.ball_track}",
                file=sys.stderr,
            )
            return 1
    estimator = TransformersDepthEstimator.from_config(cfg.model)
    print(
        f"config {cfg.name}  clips {len(clips)}  ball {cfg.ball}  "
        f"candidates {cfg.depth.n_candidates}  model {cfg.model.model_id}",
        flush=True,
    )
    runs: list[tuple[ClipInfo, ClipDepthRun]] = []
    for i, clip in enumerate(clips):
        labels = load_labels(clip.clip_path)
        window = windows[clip.clip_id]
        if cfg.ball == "gt":
            span = np.arange(
                max(1, window.start_frame - cfg.pad_frames),
                window.end_frame + cfg.pad_frames + 1,
                dtype=np.int64,
            )
            series = from_gt(clip.clip_id, gt_ball_by_frame(labels), span, cfg.max_bridge)
        else:
            series = from_track_rows(clip.clip_id, track_rows_of[clip.clip_id], cfg.max_bridge)
        frames = set(stored.loc[stored["clip_id"] == clip.clip_id, "frame_idx"].astype(int))
        for label in touch_labels.get(clip.clip_id, []):
            frames.update(label.frame_idx + o for o in cfg.label_offsets)
        run = depth_clip(
            clip,
            frames,
            series,
            gt_boxes_by_frame(labels),
            lambda f, clip=clip: load_frame(clip.clip_path, f),
            estimator,
            cfg.depth,
        )
        runs.append((clip, run))
        print(
            f"  [{i + 1}] {clip.split}/{clip.clip_id}: {run.n_frames} frames, "
            f"{len(run.rows)} candidates",
            flush=True,
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([run.rows for _, run in runs], ignore_index=True).to_parquet(out, index=False)
    print(f"wrote: {cfg.output}")
    for line in depth_summary_lines(runs):
        print(line)
    return 0


@functools.lru_cache(maxsize=4)
def _box_table(path: Path) -> dict[str, pd.DataFrame]:
    """A pipeline box table by clip, read once."""
    return {str(c): rows for c, rows in pd.read_parquet(path).groupby("clip_id")}


def _player_boxes(cfg: Any, clip: ClipInfo, labels: Mapping[str, Any]) -> dict[int, list[GtBox]]:
    """A clip's player boxes for a touch config: the pipeline's with ``pipeline_boxes``
    set (NB), else the labels' ground-truth boxes."""
    source = getattr(cfg, "pipeline_boxes", None)
    if source is None:
        return gt_boxes_by_frame(labels)
    rows = _box_table(REPO_ROOT / source.table).get(clip.clip_id)
    return {} if rows is None else boxes_by_frame(rows)


def _touch_labels(cfg: Any, clips: Sequence[ClipInfo]) -> dict[str, list[TouchLabel]]:
    """The touch labels of a touch config. With ``pipeline_boxes`` set (NB) every
    labelled player is named by the pipeline track paired with its ground-truth box."""
    labels = load_touches(REPO_ROOT / cfg.touches)
    source = getattr(cfg, "pipeline_boxes", None)
    if source is None:
        return labels
    bridged: dict[str, list[TouchLabel]] = dict(labels)
    for clip in clips:
        if clip.clip_id not in labels:
            continue
        clip_labels = load_labels(clip.clip_path)
        bridged[clip.clip_id] = bridge_labels(
            labels[clip.clip_id],
            _player_boxes(cfg, clip, clip_labels),
            gt_boxes_by_frame(clip_labels),
            source.label_min_iou,
        )
    named = [t for c in clips for t in bridged.get(c.clip_id, []) if t.track_id is not None]
    n_without = sum(t.track_id == NO_PIPELINE_BOX for t in named)
    print(
        f"labels bridged to {source.table}: {len(named) - n_without} of {len(named)} "
        f"labelled players have a pipeline box (IoU {source.label_min_iou})",
        flush=True,
    )
    return bridged


def _player_box_clips(
    cfg: PlayerBoxesRunConfig | TileBoxesRunConfig | TileRelinkRunConfig | WindowTeamsRunConfig,
) -> tuple[list[ClipInfo], dict] | None:
    """The labelled clips of the cohort and their windows, or None (with a message)."""
    return _window_clips(cfg, [cfg.parts_dir, cfg.output, cfg.pairs, cfg.results_dir])


def _window_clips(cfg: Any, written: Sequence[Path]) -> tuple[list[ClipInfo], dict] | None:
    """The clips of ``cfg``'s cohort with a label window and their windows, or None (with
    a message), also when one of the ``written`` paths lies under data/."""
    data = (REPO_ROOT / "data").resolve()
    protected = [p for p in written if (REPO_ROOT / p).resolve().is_relative_to(data)]
    if protected:
        print(
            f"bfcv: a window run writes nothing under data/: {', '.join(map(str, protected))}",
            file=sys.stderr,
        )
        return None
    windows = load_windows(REPO_ROOT / cfg.windows)
    clips = _cohort_clips(cfg, windows)
    if clips is None:
        return None
    if not clips:
        print(f"bfcv: no labelled clip in {cfg.windows}", file=sys.stderr)
        return None
    return clips, windows


def _needs_labels(cfg: Any) -> str | None:
    """What of a config's inputs comes from the ground-truth labels, None if nothing
    does: a clip of a clip table (E1) has no label file."""
    if getattr(cfg, "ball", None) == "gt":
        return "the ground-truth ball (ball.source gt)"
    if hasattr(cfg, "trained_model") and (
        cfg.trained_model is None or cfg.trained_model.apply is None
    ):
        return "the touch labels to train on (no trained_model.apply)"
    if isinstance(cfg, PoseRunConfig) and (cfg.ball_track is None or cfg.ball_max_bridge is None):
        return "the ground-truth ball (no paths.ball_track)"
    if hasattr(cfg, "pipeline_boxes") and cfg.pipeline_boxes is None:
        return "the ground-truth player boxes (no pipeline_boxes)"
    if (
        hasattr(cfg, "window")
        and cfg.window is None
        and getattr(cfg, "homography", "") != "carried"
    ):
        return "the homographies fitted to the label boxes (no window section)"
    return None


def _cohort_clips(
    cfg: Any, windows: Mapping[str, TouchWindow], prefix: str = "bfcv"
) -> list[ClipInfo] | None:
    """The clips of a config that have a window: those of its clip table (E1) when the
    config names one, else the SoccerNet cohort; None (with a message) if neither can
    be read, or if the config runs on a clip table and reads the labels."""
    table = getattr(cfg, "clip_table", None)
    if table is not None:
        needs = _needs_labels(cfg)
        if needs is not None:
            print(f"{prefix}: a clip table has no labels, and {cfg.name} reads {needs}",
                  file=sys.stderr)  # fmt: skip
            return None
        try:
            clips = load_clip_table(REPO_ROOT / table.table, REPO_ROOT / table.frames_dir)
        except (FileNotFoundError, ValueError) as e:
            print(f"{prefix}: {e}", file=sys.stderr)
            return None
        return [c for c in clips if c.clip_id in windows and c.action_class in cfg.actions]
    try:
        root = gsr_root(REPO_ROOT / ".env")
    except RuntimeError as e:
        print(f"{prefix}: {e}", file=sys.stderr)
        return None
    return [
        c for c in discover_setpiece_clips(root, cfg.splits, cfg.actions) if c.clip_id in windows
    ]


def _clip_frames(cfg: Any, clip: ClipInfo) -> set[int]:
    """The frames a clip has: those of its label file, or for a clip of a clip table
    (E1), which has none, those whose image is on disk."""
    if getattr(cfg, "clip_table", None) is None:
        return set(frame_image_ids(load_labels(clip.clip_path)))
    return {int(p.stem) for p in (clip.clip_path / FRAMES_DIR).glob("*.jpg") if p.stem.isdigit()}


def _run_player_boxes(cfg: PlayerBoxesRunConfig) -> int:
    """NB: track the players over the padded label windows, one clip at a time."""
    found = _player_box_clips(cfg)
    if found is None:
        return 1
    clips, windows = found
    source = "detection cache" if cfg.cached is not None else "Ultralytics"
    print(f"config {cfg.name}  clips {len(clips)}  boxes from {source}", flush=True)
    tracker: Tracker | None = None
    tables: list[pd.DataFrame] = []
    for i, clip in enumerate(clips):
        part = REPO_ROOT / cfg.parts_dir / f"{clip.clip_id}.parquet"
        if part.is_file():
            rows = pd.read_parquet(part)
        else:
            if cfg.cached is not None:
                # One cache file per clip, so the tracker is built per clip.
                try:
                    arrays = load_cache(REPO_ROOT / cfg.cached.parts_dir / f"{clip.clip_id}.npz")
                except FileNotFoundError as e:
                    print(f"bfcv run: {e}", file=sys.stderr)
                    return 1
                tracker = ByteTrackTracker(
                    CachedDetector(arrays, cfg.cached.detector), cfg.cached.tracker
                )
            elif tracker is None:
                assert cfg.weights is not None and cfg.tracker is not None
                tracker = UltralyticsTracker.from_weights(resolve_weights(cfg.weights), cfg.tracker)
            window = windows[clip.clip_id]
            frames = range(
                max(1, window.start_frame - cfg.pad_frames), window.end_frame + cfg.pad_frames + 1
            )
            # Seeded per clip, so a resumed run gives what an unbroken one gives.
            set_deterministic(cfg.seed)
            rows = track_clip(
                clip,
                frames,
                lambda f, clip=clip: load_frame(clip.clip_path, f),
                tracker,
                cfg.player_class,
            )
            part.parent.mkdir(parents=True, exist_ok=True)
            rows.to_parquet(part, index=False)
        tables.append(rows)
        print(
            f"  [{i + 1}] {clip.split}/{clip.clip_id}: {rows['frame_idx'].nunique()} frames, "
            f"{len(rows)} boxes, {rows.loc[rows['track_id'] >= 0, 'track_id'].nunique()} tracks",
            flush=True,
        )
    table = pd.concat(tables, ignore_index=True)
    out = REPO_ROOT / cfg.output
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    print(f"wrote: {cfg.output}")
    return 0


def _run_tile_boxes(cfg: TileBoxesRunConfig) -> int:
    """NB step D2: add the boxes of a tile around the ball to the tracker's boxes."""
    found = _player_box_clips(cfg)
    if found is None:
        return 1
    clips, windows = found
    try:
        tracked_of = _box_table(REPO_ROOT / cfg.tracked)
    except FileNotFoundError:
        print(f"bfcv run: no player box table: {cfg.tracked}", file=sys.stderr)
        return 1
    track_rows_of: dict[str, pd.DataFrame] = {}
    if cfg.ball_track is not None:
        if not (REPO_ROOT / cfg.ball_track).is_file():
            print(f"bfcv run: no ball track table: {cfg.ball_track}", file=sys.stderr)
            return 1
        ball_table = pd.read_parquet(REPO_ROOT / cfg.ball_track)
        track_rows_of = {str(c): rows for c, rows in ball_table.groupby("clip_id")}
        missing = [c.clip_id for c in clips if c.clip_id not in track_rows_of]
        if missing:
            print(
                f"bfcv run: no ball track for {', '.join(missing)}: {cfg.ball_track}",
                file=sys.stderr,
            )
            return 1
    ball = "gt" if cfg.ball_track is None else "track"
    print(f"config {cfg.name}  clips {len(clips)}  ball {ball}", flush=True)
    detector: UltralyticsDetector | None = None
    tables: list[pd.DataFrame] = []
    for i, clip in enumerate(clips):
        part = REPO_ROOT / cfg.parts_dir / f"{clip.clip_id}.parquet"
        if part.is_file():
            rows = pd.read_parquet(part)
        else:
            if detector is None:
                detector = UltralyticsDetector.from_weights(
                    resolve_weights(cfg.weights), cfg.detector
                )
            if cfg.ball_track is None or cfg.ball_max_bridge is None:
                labels = load_labels(clip.clip_path)
                ball_xy = {f: b.centre_px for f, b in gt_ball_by_frame(labels).items()}
            else:
                series = from_track_rows(
                    clip.clip_id, track_rows_of[clip.clip_id], cfg.ball_max_bridge
                )
                ball_xy = {
                    int(f): (float(x), float(y))
                    for f, (x, y) in zip(series.frame_idx, series.xy_px, strict=True)
                    if not np.isnan(x)
                }
            window = windows[clip.clip_id]
            frames = range(
                max(1, window.start_frame - cfg.pad_frames), window.end_frame + cfg.pad_frames + 1
            )
            tracked = tracked_of.get(clip.clip_id)
            if tracked is None:
                tracked = pd.DataFrame(columns=PLAYER_BOX_COLUMNS)
            # Seeded per clip, so a resumed run gives what an unbroken one gives.
            set_deterministic(cfg.seed)
            rows = add_tile_boxes(
                clip,
                tracked,
                frames,
                ball_xy,
                lambda f, clip=clip: load_frame(clip.clip_path, f),
                detector,
                cfg.tile,
            )
            part.parent.mkdir(parents=True, exist_ok=True)
            rows.to_parquet(part, index=False)
        tables.append(rows)
        added = rows[rows["track_id"] >= cfg.tile.first_id]
        print(
            f"  [{i + 1}] {clip.split}/{clip.clip_id}: {len(rows)} boxes, {len(added)} added boxes "
            f"on {added['frame_idx'].nunique()} frames, {added['track_id'].nunique()} added ids",
            flush=True,
        )
    table = pd.concat(tables, ignore_index=True)
    out = REPO_ROOT / cfg.output
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    print(f"wrote: {cfg.output}")
    return 0


def _run_tile_relink(cfg: TileRelinkRunConfig) -> int:
    """NB step D3: name the added boxes of a tile box table by the tracker's tracks."""
    out = REPO_ROOT / cfg.output
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv: player boxes write nothing under data/: {cfg.output}", file=sys.stderr)
        return 1
    if not (REPO_ROOT / cfg.source).is_file():
        print(f"bfcv run: no tile box table: {cfg.source}", file=sys.stderr)
        return 1
    source = pd.read_parquet(REPO_ROOT / cfg.source)
    print(f"config {cfg.name}  clips {source['clip_id'].nunique()}", flush=True)
    tables: list[pd.DataFrame] = []
    lengths: list[pd.Series] = []
    n_added = n_tracked = 0
    for _, rows in source.groupby("clip_id", sort=False):
        linked = relink_ids(rows, cfg.relink)
        tables.append(linked)
        added = linked[(rows["track_id"] >= cfg.relink.first_id).to_numpy()]
        n_added += len(added)
        n_tracked += int((added["track_id"] < cfg.relink.first_id).sum())
        lengths.append(added.groupby("track_id").size())
    table = pd.concat(tables, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    frames = pd.concat(lengths)
    print(
        f"{n_added} added boxes, {n_tracked} with a tracker's id; {len(frames)} ids on added "
        f"boxes, frames per id: median {frames.median():.0f}, mean {frames.mean():.1f}, "
        f"90th percentile {frames.quantile(0.9):.0f}, one frame only "
        f"{(frames == 1).mean():.1%}"
    )
    print(f"wrote: {cfg.output}")
    return 0


def _eval_player_boxes(
    cfg: PlayerBoxesRunConfig | TileBoxesRunConfig | TileRelinkRunConfig,
) -> int:
    """NB: the pipeline player boxes against the ground-truth boxes of the windows."""
    found = _player_box_clips(cfg)
    if found is None:
        return 1
    clips, windows = found
    try:
        table = pd.read_parquet(REPO_ROOT / cfg.output)
    except FileNotFoundError as e:
        print(f"bfcv eval: missing input: {e.filename or e}", file=sys.stderr)
        return 1
    touches = load_touches(REPO_ROOT / cfg.touches)
    by_clip = dict(tuple(table.groupby("clip_id")))
    counts: list[dict[str, Any]] = []
    all_pairs: list[pd.DataFrame] = []
    for clip in clips:
        window = windows[clip.clip_id]
        gt = gt_boxes_by_frame(load_labels(clip.clip_path))
        rows = by_clip.get(clip.clip_id, table.iloc[:0])
        pipeline = boxes_by_frame(rows)
        frames = [f for f in range(window.start_frame, window.end_frame + 1) if f in gt]
        pairs = pair_clip(clip.clip_id, pipeline, gt, frames, cfg.min_iou)
        loose = pair_clip(clip.clip_id, pipeline, gt, frames, cfg.loose_iou)
        n_touches, covered = touches_covered(touches.get(clip.clip_id, []), pairs)
        in_window = rows[rows["frame_idx"].isin(frames)]
        counts.append(
            {
                "action_class": clip.action_class,
                "n_frames": len(frames),
                "n_gt_boxes": sum(len(gt[f]) for f in frames),
                "n_pipeline_boxes": int((in_window["track_id"] >= 0).sum()),
                "n_untracked": int((in_window["track_id"] < 0).sum()),
                "n_pairs": len(pairs),
                "n_touches": n_touches,
                "n_covered": covered,
                "n_covered_loose": touches_covered(touches.get(clip.clip_id, []), loose)[1],
            }
        )
        all_pairs.append(pairs.assign(action_class=clip.action_class))
    per_clip = pd.DataFrame(counts)
    pairs = pd.concat(all_pairs, ignore_index=True)
    (REPO_ROOT / cfg.pairs).parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(REPO_ROOT / cfg.pairs, index=False)

    def ratio(num: float, den: float) -> float:
        return float(num) / float(den) if den else float("nan")

    rows_out: list[dict[str, object]] = []
    for scope in [*sorted(per_clip["action_class"].unique()), "All"]:
        c = per_clip if scope == "All" else per_clip[per_clip["action_class"] == scope]
        players, tracks = identity(
            pairs if scope == "All" else pairs[pairs["action_class"] == scope]
        )
        numbers = {
            "n_clips": len(c),
            "n_frames": c["n_frames"].sum(),
            "n_gt_boxes": c["n_gt_boxes"].sum(),
            "n_pipeline_boxes": c["n_pipeline_boxes"].sum(),
            "n_untracked": c["n_untracked"].sum(),
            "gt_found": ratio(c["n_pairs"].sum(), c["n_gt_boxes"].sum()),
            "pipeline_right": ratio(c["n_pairs"].sum(), c["n_pipeline_boxes"].sum()),
            "n_touches": c["n_touches"].sum(),
            "touches_covered": ratio(c["n_covered"].sum(), c["n_touches"].sum()),
            "touches_covered_loose": ratio(c["n_covered_loose"].sum(), c["n_touches"].sum()),
            "player_share_median": players["share"].median(),
            "player_share_worst10": players["share"].quantile(0.1),
            "player_tracks_median": players["n_tracks"].median(),
            "player_tracks_p90": players["n_tracks"].quantile(0.9),
            "track_share_median": tracks["share"].median(),
            "track_share_worst10": tracks["share"].quantile(0.1),
        }
        rows_out += [
            {"check": "player_boxes", "variant": scope, "metric": m, "value": float(v)}
            for m, v in numbers.items()
        ]
    revision = git_revision(REPO_ROOT)
    df = results_table(rows_out, cfg.name, revision)
    out = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}")
    wide = df.pivot(index="metric", columns="variant", values="value")
    print(wide.loc[list(dict.fromkeys(df["metric"]))].to_string())
    print(f"pairs: {cfg.pairs}")
    print(f"results: {out}")
    return 0


def _run_window_teams(cfg: WindowTeamsRunConfig) -> int:
    """NC1: the team clusters of the pipeline's player boxes, fitted per label window."""
    found = _player_box_clips(cfg)
    if found is None:
        return 1
    clips, _ = found
    try:
        boxes_of = _box_table(REPO_ROOT / cfg.boxes)
        # The pairs with the ground-truth boxes; a clip table has none (E1).
        pairs_of = {} if cfg.clip_table is not None else _box_table(REPO_ROOT / cfg.pairs)
    except FileNotFoundError as e:
        print(f"bfcv run: missing input: {e.filename or e}", file=sys.stderr)
        return 1
    print(f"config {cfg.name}  clips {len(clips)}", flush=True)
    assigner: TeamAssigner | None = None
    no_boxes = pd.DataFrame(columns=PLAYER_BOX_COLUMNS)
    no_pairs = pd.DataFrame(columns=PAIR_COLUMNS)
    tables: list[pd.DataFrame] = []
    for i, clip in enumerate(clips):
        part = REPO_ROOT / cfg.parts_dir / f"{clip.clip_id}.parquet"
        if part.is_file():
            rows = pd.read_parquet(part)
        else:
            if assigner is None:
                assigner = team_assigner(cfg.team, local_files_only=False)
            rows = boxes_of.get(clip.clip_id, no_boxes).reset_index(drop=True)
            # Seeded per clip, so a resumed run gives what an unbroken one gives.
            set_deterministic(cfg.seed)
            team = assign_window_teams(rows, assigner, ClipImages(clip.clip_path))
            gt_id, side = paired_sides(
                rows,
                pairs_of.get(clip.clip_id, no_pairs),
                gt_boxes_by_frame(_clip_labels(cfg, clip)),
            )
            rows = rows.assign(
                team=team, gt_track_id=gt_id, gt_side=pd.array(side, dtype="string")
            )[TEAM_COLUMNS]
            part.parent.mkdir(parents=True, exist_ok=True)
            rows.to_parquet(part, index=False)
        tables.append(rows)
        purity = team_purity(rows)
        sizes = rows.loc[rows["team"] >= 0, "team"].value_counts().sort_index()
        print(
            f"  [{i + 1}] {clip.split}/{clip.clip_id}: {len(rows)} boxes, boxes per team "
            f"{sizes.to_dict()}, purity {purity['purity']:.3f}, lift {purity['lift']:.3f}",
            flush=True,
        )
    table = pd.concat(tables, ignore_index=True)
    out = REPO_ROOT / cfg.output
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    print(f"wrote: {cfg.output}")
    return 0


def _eval_window_teams(cfg: WindowTeamsRunConfig) -> int:
    """NC1: purity and lift of the window teams, and the team of the touching player."""
    found = _player_box_clips(cfg)
    if found is None:
        return 1
    clips, windows = found
    try:
        table_of = _box_table(REPO_ROOT / cfg.output)
    except FileNotFoundError as e:
        print(f"bfcv eval: missing input: {e.filename or e}", file=sys.stderr)
        return 1
    touches = load_touches(REPO_ROOT / cfg.touches)
    per_clip: list[dict[str, object]] = []
    per_touch: list[dict[str, object]] = []
    for clip in clips:
        rows = table_of.get(clip.clip_id)
        if rows is None:
            continue
        window = windows[clip.clip_id]
        inside = rows[rows["frame_idx"].between(window.start_frame, window.end_frame)]
        per_clip.append(
            {"clip_id": clip.clip_id, "action_class": clip.action_class, **team_purity(inside)}
        )
        per_touch += [
            {"action_class": clip.action_class, **t}
            for t in touch_teams(inside, touches.get(clip.clip_id, []))
        ]
    clip_table = pd.DataFrame(per_clip)
    touch_table = pd.DataFrame(per_touch)

    rows_out: list[dict[str, object]] = []
    for scope in [*sorted(clip_table["action_class"].unique()), "All"]:
        c = clip_table if scope == "All" else clip_table[clip_table["action_class"] == scope]
        t = touch_table if scope == "All" else touch_table[touch_table["action_class"] == scope]
        kick = t[t["kick"]]
        numbers = {
            "n_clips": len(c),
            "n_boxes": c["n"].sum(),
            "purity_median": c["purity"].median(),
            "purity_min": c["purity"].min(),
            "lift_median": c["lift"].median(),
            "lift_n_low": (c["lift"] < cfg.lift_low).sum(),
            "n_touches": len(t),
            "touch_n_scored": (t["status"] == "scored").sum(),
            "touch_n_no_box": (t["status"] == "no box").sum(),
            "touch_n_no_team": (t["status"] == "no team").sum(),
            "touch_team_right": t.loc[t["status"] == "scored", "right"].mean(),
            "kick_n_scored": (kick["status"] == "scored").sum(),
            "kick_team_right": kick.loc[kick["status"] == "scored", "right"].mean(),
        }
        rows_out += [
            {"check": "window_teams", "variant": scope, "metric": m, "value": float(v)}
            for m, v in numbers.items()
        ]
    revision = git_revision(REPO_ROOT)
    df = results_table(rows_out, cfg.name, revision)
    out = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}")
    wide = df.pivot(index="metric", columns="variant", values="value")
    print(wide.loc[list(dict.fromkeys(df["metric"]))].to_string())
    low = clip_table[clip_table["lift"] < cfg.lift_low].sort_values("lift")
    print(f"clips with a lift under {cfg.lift_low}: {len(low)}")
    for r in low.itertuples(index=False):
        print(f"  {r.clip_id}: purity {r.purity:.3f}, lift {r.lift:.3f}")
    print(f"results: {out}")
    return 0


def _run_window_calib(cfg: WindowCalibRunConfig) -> int:
    """NC2: TVCalib on the key frames of the padded label windows, one clip at a time."""
    written = [cfg.parts_dir, cfg.work_dir, cfg.output, cfg.errors, cfg.results_dir]
    found = _window_clips(cfg, written)
    if found is None:
        return 1
    clips, windows = found
    try:
        tvcalib = tvcalib_root(REPO_ROOT / ".env")
    except RuntimeError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    print(f"config {cfg.name}  clips {len(clips)}  a key frame every {cfg.every}", flush=True)
    tables: list[pd.DataFrame] = []
    failed: list[str] = []
    for i, clip in enumerate(clips):
        part = REPO_ROOT / cfg.parts_dir / f"{clip.clip_id}.parquet"
        if part.is_file():
            rows = pd.read_parquet(part)
        else:
            window = windows[clip.clip_id]
            keys = key_frames(
                max(1, window.start_frame - cfg.pad_frames),
                window.end_frame + cfg.pad_frames,
                cfg.every,
            )
            image = load_frame(clip.clip_path, keys[0])
            # Seeded per clip, so a resumed run gives what an unbroken one gives.
            set_deterministic(cfg.seed)
            try:
                if image is None:
                    raise RuntimeError(f"frame {keys[0]} is missing")
                rows = calibrate(
                    clip,
                    (image.shape[1], image.shape[0]),
                    tvcalib,
                    REPO_ROOT / cfg.work_dir / clip.clip_id,
                    cfg.calibration,
                    frames=keys,
                )
            except (RuntimeError, subprocess.CalledProcessError) as e:
                print(f"  [{i + 1}] {clip.clip_id}: calibration failed: {e}", file=sys.stderr)
                failed.append(clip.clip_id)
                continue
            part.parent.mkdir(parents=True, exist_ok=True)
            rows.to_parquet(part, index=False)
        tables.append(rows)
        print(
            f"  [{i + 1}] {clip.split}/{clip.clip_id}: {len(rows)} key frames "
            f"{int(rows['frame_idx'].min())} to {int(rows['frame_idx'].max())}",
            flush=True,
        )
    if failed:
        print(
            f"bfcv run: {len(failed)} clips failed, no table written; run again to retry: "
            f"{', '.join(failed)}",
            file=sys.stderr,
        )
        return 1
    table = pd.concat(tables, ignore_index=True)
    out = REPO_ROOT / cfg.output
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    print(f"wrote: {cfg.output}")
    return 0


def _eval_window_calib(cfg: WindowCalibRunConfig) -> int:
    """NC2: the key frame homographies, carried, against those of the label boxes."""
    written = [cfg.parts_dir, cfg.work_dir, cfg.output, cfg.errors, cfg.results_dir]
    found = _window_clips(cfg, written)
    if found is None:
        return 1
    clips, windows = found
    try:
        cache = TVCalibCache(REPO_ROOT / cfg.output)
        motion_of = load_motion(REPO_ROOT / cfg.camera_motion)
    except FileNotFoundError as e:
        print(f"bfcv eval: missing input: {e.filename or e}", file=sys.stderr)
        return 1
    errors: list[pd.DataFrame] = []
    frames_out: list[dict[str, object]] = []
    for clip in clips:
        window = windows[clip.clip_id]
        labels = load_labels(clip.clip_path)
        gt = gt_boxes_by_frame(labels)
        reference = label_homography(labels)
        homographies = cache.homographies(clip.clip_id)
        motion = motion_of[clip.clip_id]
        pipeline = window_homography(homographies, motion)
        for frame in range(window.start_frame, window.end_frame + 1):
            boxes = gt.get(frame)
            if not boxes:
                continue
            H_ref = reference(frame)
            if H_ref is None:
                continue
            H = pipeline(frame)
            frames_out.append({"action_class": clip.action_class, "has_homography": H is not None})
            if H is None:
                continue
            seed = seed_frame(homographies, frame)
            errors.append(
                pd.DataFrame(
                    {
                        "clip_id": clip.clip_id,
                        "action_class": clip.action_class,
                        "frame_idx": frame,
                        "key_frame": seed,
                        "frames_carried": frame - int(seed),
                        "error_m": player_errors(boxes, H, H_ref),
                    }
                )
            )
    table = pd.concat(errors, ignore_index=True)
    (REPO_ROOT / cfg.errors).parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(REPO_ROOT / cfg.errors, index=False)
    frames = pd.DataFrame(frames_out)

    def shares(e: pd.Series, prefix: str) -> dict[str, float]:
        return {
            f"{prefix}n_boxes": len(e),
            f"{prefix}median_m": e.median(),
            f"{prefix}p90_m": e.quantile(0.9),
            f"{prefix}over_2m": (e > 2.0).mean(),
            f"{prefix}over_far": (e > cfg.far_m).mean(),
        }

    rows_out: list[dict[str, object]] = []
    for scope in [*sorted(table["action_class"].unique()), "All"]:
        t = table if scope == "All" else table[table["action_class"] == scope]
        f = frames if scope == "All" else frames[frames["action_class"] == scope]
        per_clip = t.groupby("clip_id")["error_m"].median()
        numbers: dict[str, float] = {
            "n_clips": per_clip.size,
            "n_frames": len(f),
            "n_frames_without_homography": int((~f["has_homography"]).sum()),
            **shares(t["error_m"], ""),
            **shares(t.loc[t["frames_carried"] == 0, "error_m"], "key_"),
            **shares(t.loc[t["frames_carried"].between(1, 12), "error_m"], "carried_1_12_"),
            **shares(t.loc[t["frames_carried"].between(13, 24), "error_m"], "carried_13_24_"),
            "clip_median_median_m": per_clip.median(),
            "clip_median_max_m": per_clip.max(),
            "clip_median_n_over_2m": int((per_clip > 2.0).sum()),
        }
        rows_out += [
            {"check": "window_calib", "variant": scope, "metric": m, "value": float(v)}
            for m, v in numbers.items()
        ]
    revision = git_revision(REPO_ROOT)
    df = results_table(rows_out, cfg.name, revision)
    out = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}")
    wide = df.pivot(index="metric", columns="variant", values="value")
    print(wide.loc[list(dict.fromkeys(df["metric"]))].to_string())
    per_clip = table.groupby("clip_id")["error_m"].median().sort_values(ascending=False)
    print("clips with the largest median error:")
    for clip_id, err in per_clip.head(5).items():
        print(f"  {clip_id}: {err:.2f} m")
    print(f"errors: {cfg.errors}")
    print(f"results: {out}")
    return 0


def _run_camera_motion(cfg: CameraMotionRunConfig) -> int:
    """B3: camera motion between consecutive frames over the padded label windows."""
    out = REPO_ROOT / cfg.output
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(
            f"bfcv run: camera motion output must not be under data/: {cfg.output}", file=sys.stderr
        )
        return 1
    windows = load_windows(REPO_ROOT / cfg.windows)
    cohort = _cohort_clips(cfg, windows, "bfcv run")
    if cohort is None:
        return 1
    clips = cohort
    if not clips:
        print(f"bfcv run: no labelled clip in {cfg.windows}", file=sys.stderr)
        return 1
    estimator = LkCameraMotion(cfg.motion)
    print(f"config {cfg.name}  clips {len(clips)}", flush=True)
    tables: list[pd.DataFrame] = []
    for i, clip in enumerate(clips):
        try:
            _, frames = load_ball_boxes(
                REPO_ROOT / cfg.boxes_dir, clip.clip_id, cfg.variant, cfg.class_id
            )
        except FileNotFoundError as e:
            print(f"bfcv run: {e}", file=sys.stderr)
            return 1
        if cfg.lead_in_first_frame is not None:
            # The lead-in: up to and including the first detector frame.
            frames = np.arange(cfg.lead_in_first_frame, int(frames[0]) + 1, dtype=np.int64)
        motion, n_inliers = motion_clip(
            clip.clip_id, frames, lambda f, clip=clip: load_frame(clip.clip_path, f), estimator
        )
        tables.append(motion_rows(clip, motion, n_inliers))
        print(
            f"  [{i + 1}] {clip.split}/{clip.clip_id}: {len(motion)} frames, "
            f"{int(motion.valid.sum())} with motion",
            flush=True,
        )
    table = pd.concat(tables, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    print(f"wrote: {cfg.output}")
    for scope in [*sorted(table["action_class"].unique()), "All"]:
        rows = table if scope == "All" else table[table["action_class"] == scope]
        pairs = len(rows) - rows["clip_id"].nunique()  # the first frame of a clip has no pair
        valid = rows[rows["valid"]]
        median = float(valid["n_inliers"].median()) if len(valid) else float("nan")
        print(
            f"{scope}: {len(rows)} frames, {len(valid)} of {pairs} frame pairs with motion, "
            f"median inliers {median:.0f}"
        )
    return 0


def _ball_cache_detectors(cfg: BallBoxCacheRunConfig, pipeline: PipelineConfig) -> dict:
    """The ball detector of each cache variant: the pipeline's Soccana ``predict`` with the
    cache's score floor, on tiles where the variant names an action that has them. The
    variants are checked before any weights are loaded."""
    ball = pipeline.ball_detector
    if ball is None or ball.predict is None:
        raise ValueError(f"{cfg.pipeline_config} has no Ultralytics ball_detector")
    tiles = {}
    for variant, action in cfg.variants.items():
        if action is None:
            tiles[variant] = None
        elif action in ball.by_action and ball.by_action[action].tiles is not None:
            tiles[variant] = ball.by_action[action].tiles
        else:
            raise ValueError(f"variant {variant}: {action!r} has no tiles in {cfg.pipeline_config}")
    raw = UltralyticsDetector(
        load_yolo(resolve_weights(pipeline.weights, local_files_only=True)),
        replace(ball.predict, conf=cfg.conf_floor),
    )
    return {v: raw if t is None else TiledDetector(raw, t) for v, t in tiles.items()}


def _run_ball_box_cache(cfg: BallBoxCacheRunConfig) -> int:
    """B3 pre-work: raw ball boxes over the padded label windows, one file per clip and
    variant. A file that exists is kept, so the run resumes."""
    out_dir = REPO_ROOT / cfg.out_dir
    if out_dir.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv run: ball box cache must not be under data/: {cfg.out_dir}", file=sys.stderr)
        return 1
    windows = load_windows(REPO_ROOT / cfg.windows)
    cohort = _cohort_clips(cfg, windows)
    if cohort is None:
        return 1
    clips = sorted(cohort, key=lambda c: c.clip_id)
    if not clips:
        print(f"bfcv run: no labelled clip in {cfg.windows}", file=sys.stderr)
        return 1
    pipeline = load_config(REPO_ROOT / cfg.pipeline_config)
    set_deterministic(pipeline.seed)
    try:
        detectors = _ball_cache_detectors(cfg, pipeline)
    except ValueError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    print(
        f"config {cfg.name}  clips {len(clips)}  variants {', '.join(cfg.variants)}  "
        f"score from {cfg.conf_floor}",
        flush=True,
    )
    for variant, detector in detectors.items():
        for clip in clips:
            out = cache_path(out_dir, clip.clip_id, variant)
            if out.is_file():
                print(f"  {variant} {clip.clip_id}: cached", flush=True)
                continue
            window = windows[clip.clip_id]
            known = _clip_frames(cfg, clip)
            frames = [
                f
                for f in range(
                    window.start_frame - cfg.pad_frames, window.end_frame + cfg.pad_frames + 1
                )
                if f in known
            ]
            arrays = detect_ball_boxes(detector, frames, partial(load_frame, clip.clip_path))
            save_ball_boxes(out, arrays)
            print(
                f"  {variant} {clip.clip_id} ({clip.action_class}): {len(arrays['run_frames'])} "
                f"frames, {len(arrays['det_frame'])} boxes, "
                f"{arrays['detect_s'].sum():.0f} s detect",
                flush=True,
            )
    print(f"wrote: {cfg.out_dir}")
    return 0


def _run_detection_cache(cfg: DetectionCacheRunConfig) -> int:
    """ND step A: one RF-DETR pass over the padded label windows, every box of every class
    from the score floor, one file per clip; then the ball class in the B3 cache format.
    A part that exists is kept, so the run resumes."""
    found = _window_clips(cfg, [cfg.out_dir, cfg.ball_dir])
    if found is None:
        return 1
    clips, windows = found
    if cfg.clips is not None:
        missing = sorted(set(cfg.clips) - {c.clip_id for c in clips})
        if missing:
            print(f"bfcv run: no labelled clip {', '.join(missing)}", file=sys.stderr)
            return 1
        clips = [c for c in clips if c.clip_id in cfg.clips]
    clips = sorted(clips, key=lambda c: c.clip_id)
    pipeline = load_config(REPO_ROOT / cfg.pipeline_config)
    backend = pipeline.detector
    if backend is None:
        print(f"bfcv run: {cfg.pipeline_config} has no detector section", file=sys.stderr)
        return 1
    device = cfg.device or backend.device
    class_map = dict(backend.player.class_map)
    classes = tuple(sorted(set(class_map.values())))
    revision = git_revision(REPO_ROOT)
    print(
        f"config {cfg.name}  clips {len(clips)}  weights {backend.weights.file}  "
        f"device {device}  score from {cfg.conf_floor}",
        flush=True,
    )
    detector: RFDetrDetector | None = None
    cards: list[dict[str, Any]] = []
    for i, clip in enumerate(clips):
        part = REPO_ROOT / cfg.parts_dir / f"{clip.clip_id}.npz"
        meta = part.with_suffix(".json")
        if part.is_file() and meta.is_file():
            arrays = load_cache(part)
            card = json.loads(meta.read_text())
        else:
            if detector is None:
                try:
                    path = resolve_rfdetr_weights(
                        backend.weights, rfdetr_weights_root(REPO_ROOT / ".env")
                    )
                except (RuntimeError, FileNotFoundError, ValueError) as e:
                    print(f"bfcv run: {e}", file=sys.stderr)
                    return 1
                if pipeline.num_threads is not None:
                    set_num_threads(pipeline.num_threads)
                detector = RFDetrDetector(
                    load_rfdetr(path, device, backend.resolution),
                    RFDetrConfig(classes, cfg.conf_floor, class_map, None),
                )
            window = windows[clip.clip_id]
            frames = range(
                max(1, window.start_frame - cfg.pad_frames), window.end_frame + cfg.pad_frames + 1
            )
            set_deterministic(cfg.seed)  # per clip, so a resumed run gives the same
            arrays = detect_frames(detector, frames, partial(load_frame, clip.clip_path))
            save_cache(part, arrays)
            card = {
                "clip_id": clip.clip_id,
                "commit": revision.commit,
                "dirty": revision.dirty,
                "machine": machine_id(),
                "device": device,
                "num_threads": pipeline.num_threads,
                "frames": len(arrays["run_frames"]),
                "boxes": len(arrays["det_frame"]),
                "load_s": float(arrays["load_s"].sum()),
                "detect_s": float(arrays["detect_s"].sum()),
            }
            meta.write_text(json.dumps(card, indent=2))
        save_ball_boxes(
            cache_path(REPO_ROOT / cfg.ball_dir, clip.clip_id, cfg.ball_variant),
            ball_box_arrays(arrays, cfg.ball_class, cfg.ball_floor),
        )
        cards.append(card)
        per_frame = card["detect_s"] / max(card["frames"], 1)
        print(
            f"  [{i + 1}/{len(clips)}] {clip.split}/{clip.clip_id}: {card['frames']} frames, "
            f"{card['boxes']} boxes, {per_frame:.2f} s per frame ({card['device']})",
            flush=True,
        )
    n_frames = sum(c["frames"] for c in cards)
    detect_s = sum(c["detect_s"] for c in cards)
    summary = {
        "config": cfg.name,
        "pipeline_config": str(cfg.pipeline_config),
        "weights": backend.weights.file,
        "weights_sha256": backend.weights.sha256,
        "resolution": backend.resolution,
        "class_map": {str(k): v for k, v in class_map.items()},
        "conf_floor": cfg.conf_floor,
        "pad_frames": cfg.pad_frames,
        "clips": len(cards),
        "frames": n_frames,
        "boxes": sum(c["boxes"] for c in cards),
        "detect_s": detect_s,
        "detect_s_per_frame": detect_s / max(n_frames, 1),
        "load_s": sum(c["load_s"] for c in cards),
        # More than one value means the parts come from runs that differ.
        "devices": sorted({c["device"] for c in cards}),
        "num_threads": sorted({c["num_threads"] for c in cards}, key=str),
        "machines": sorted({c["machine"] for c in cards}),
        "commits": sorted({c["commit"] + ("-dirty" if c["dirty"] else "") for c in cards}),
        "ball_boxes": {
            "dir": str(cfg.ball_dir),
            "variant": cfg.ball_variant,
            "class_id": cfg.ball_class,
            "conf_floor": cfg.ball_floor,
        },
    }
    (REPO_ROOT / cfg.out_dir / "card.json").write_text(json.dumps(summary, indent=2))
    print(
        f"{n_frames} frames, {detect_s / max(n_frames, 1):.2f} s per frame; "
        f"wrote: {cfg.out_dir}, {cfg.ball_dir}"
    )
    return 0


def _run_ball_track(cfg: BallTrackRunConfig) -> int:
    """B3: track the ball over the label windows and score it against the ground truth."""
    out = REPO_ROOT / cfg.output
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv run: ball track output must not be under data/: {cfg.output}", file=sys.stderr)
        return 1
    windows = load_windows(REPO_ROOT / cfg.windows)
    touches = load_touches(REPO_ROOT / cfg.touches)
    cohort = _cohort_clips(cfg, windows, "bfcv run")
    if cohort is None:
        return 1
    clips = cohort
    if not clips:
        print(f"bfcv run: no labelled clip in {cfg.windows}", file=sys.stderr)
        return 1
    print(f"config {cfg.name}  clips {len(clips)}  boxes {cfg.variant}", flush=True)
    tracker = ChainBallTracker(cfg.track)
    motions: dict[str, FrameMotion] = {}
    if cfg.camera_motion is not None:
        if not (REPO_ROOT / cfg.camera_motion).is_file():
            print(f"bfcv run: no camera motion table: {cfg.camera_motion}", file=sys.stderr)
            return 1
        motions = load_motion(REPO_ROOT / cfg.camera_motion)
    n_static = n_stabilised = n_tracklets = 0
    baseline: list[tuple[ClipInfo, TrackCounts]] = []
    tracked: list[tuple[ClipInfo, TrackCounts]] = []
    tables: list[pd.DataFrame] = []
    for clip in clips:
        try:
            detections, frames = load_ball_boxes(
                REPO_ROOT / cfg.boxes_dir, clip.clip_id, cfg.variant, cfg.class_id
            )
        except FileNotFoundError as e:
            print(f"bfcv run: {e}", file=sys.stderr)
            return 1
        window = windows[clip.clip_id]
        gt = gt_ball_by_frame(_clip_labels(cfg, clip))
        touch_frames = [t.frame_idx for t in touches.get(clip.clip_id, ())]

        def count(
            xy_px: np.ndarray,
            observed: np.ndarray,
            window: TouchWindow = window,
            frames: np.ndarray = frames,
            gt: dict[int, GtBall] = gt,
            touch_frames: list[int] = touch_frames,
        ) -> TrackCounts:
            return count_clip(
                (window.start_frame, window.end_frame),
                frames,
                xy_px,
                observed,
                gt,
                touch_frames,
                cfg.lost_run,
                cfg.touch_radii,
            )

        top_xy = top_box_positions(detections, frames, cfg.baseline_min_score)
        baseline.append((clip, count(top_xy, ~np.isnan(top_xy[:, 0]))))
        motion = motions.get(clip.clip_id)
        track = tracker.track(clip.clip_id, detections, frames, motion)
        if motion is not None:
            for t in tracker.tracklets(detections, frames):
                n_tracklets += 1
                n_static += tracker.is_static(t, motion)
                n_stabilised += stabilise(np.array(t.xy_px), np.array(t.frames), motion) is not None
        tracked.append((clip, count(track.xy_px, track.observed)))
        tables.append(track_rows(clip, track))
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_parquet(out, index=False)
    print(f"wrote: {cfg.output}")
    if cfg.clip_table is not None:
        print("clips without labels: the track is not scored", flush=True)
        return 0
    print(f"== raw boxes: best box per frame, score >= {cfg.baseline_min_score}")
    for line in track_summary_lines(baseline, cfg.touch_radii, cfg.pass_rule):
        print(line)
    print("== ball track")
    if cfg.camera_motion is not None:
        print(
            f"static test on stabilised positions: {n_stabilised} of {n_tracklets} tracklets "
            f"stabilised, {n_static} static"
        )
    for line in track_summary_lines(tracked, cfg.touch_radii, cfg.pass_rule):
        print(line)
    return 0


def _contact_clips(
    cfg: ContactRunConfig
    | ClassifierRunConfig
    | RestKickRunConfig
    | AttributionRunConfig
    | DepthRunConfig
    | FirstContactRunConfig
    | PassReceptionRunConfig
    | PressureRunConfig,
    command: str,
) -> list[ClipInfo] | None:
    """The labelled clips of a touch config, None (after a message) if there is none."""
    windows = load_windows(REPO_ROOT / cfg.windows)
    clips = _cohort_clips(cfg, windows, f"bfcv {command}")
    if clips is None:
        return None
    if not clips:
        print(f"bfcv {command}: no labelled clip in {cfg.windows}", file=sys.stderr)
        return None
    return clips


def _touch_tables(
    cfg: ContactRunConfig | ClassifierRunConfig | AttributionRunConfig,
) -> tuple[dict[str, FrameMotion], dict[str, pd.DataFrame], dict[str, pd.DataFrame]] | None:
    """Camera motion, ball track rows and pose rows by ``clip_id``, as far as the config
    names them; None (after a message) if a named table is missing."""
    motions: dict[str, FrameMotion] = {}
    if cfg.camera_motion is not None:
        if not (REPO_ROOT / cfg.camera_motion).is_file():
            print(f"bfcv run: no camera motion table: {cfg.camera_motion}", file=sys.stderr)
            return None
        motions = load_motion(REPO_ROOT / cfg.camera_motion)
    track_rows_of: dict[str, pd.DataFrame] = {}
    if cfg.ball_track is not None:
        if not (REPO_ROOT / cfg.ball_track).is_file():
            print(f"bfcv run: no ball track table: {cfg.ball_track}", file=sys.stderr)
            return None
        table = pd.read_parquet(REPO_ROOT / cfg.ball_track)
        track_rows_of = {str(clip_id): rows for clip_id, rows in table.groupby("clip_id")}
    pose_rows_of: dict[str, pd.DataFrame] = {}
    if cfg.pose is not None:
        if not (REPO_ROOT / cfg.pose).is_file():
            print(f"bfcv run: no pose table: {cfg.pose}", file=sys.stderr)
            return None
        pose = pd.read_parquet(REPO_ROOT / cfg.pose)
        pose_rows_of = {str(clip_id): rows for clip_id, rows in pose.groupby("clip_id")}
    return motions, track_rows_of, pose_rows_of


def _ball_series(
    cfg: ContactRunConfig | ClassifierRunConfig | AttributionRunConfig,
    clip: ClipInfo,
    window: TouchWindow,
    labels: dict,
    track_rows_of: dict[str, pd.DataFrame],
) -> BallSeries | None:
    """The ball positions of a clip from the config's source, None (after a message) if
    the ball track has no row for it."""
    if cfg.ball == "gt":
        frames = np.arange(
            max(1, window.start_frame - cfg.pad_frames),
            window.end_frame + cfg.pad_frames + 1,
            dtype=np.int64,
        )
        return from_gt(clip.clip_id, gt_ball_by_frame(labels), frames, cfg.contact.max_bridge)
    if clip.clip_id in track_rows_of:
        return from_track_rows(clip.clip_id, track_rows_of[clip.clip_id], cfg.contact.max_bridge)
    print(f"bfcv run: no ball track for {clip.clip_id}: {cfg.ball_track}", file=sys.stderr)
    return None


def _run_contact(cfg: ContactRunConfig) -> int:
    """B3: detect touches over the label windows from the ball's trajectory change."""
    out = REPO_ROOT / cfg.output
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv run: touch output must not be under data/: {cfg.output}", file=sys.stderr)
        return 1
    clips = _contact_clips(cfg, "run")
    if clips is None:
        return 1
    windows = load_windows(REPO_ROOT / cfg.windows)
    loaded = _touch_tables(cfg)
    if loaded is None:
        return 1
    motions, track_rows_of, pose_rows_of = loaded
    floor = cfg.contact
    if cfg.pose is not None:
        # Candidates are kept from the lowest sweep value, so the eval can sweep.
        floor = replace(
            cfg.contact, min_change=min([cfg.contact.min_change, *cfg.sweep_min_change])
        )
    print(f"config {cfg.name}  clips {len(clips)}  ball {cfg.ball}  rule {cfg.rule}", flush=True)
    tables: list[pd.DataFrame] = []
    candidate_tables: list[pd.DataFrame] = []
    for i, clip in enumerate(clips):
        window = windows[clip.clip_id]
        labels = load_labels(clip.clip_path)
        series = _ball_series(cfg, clip, window, labels, track_rows_of)
        if series is None:
            return 1
        change = trajectory_change(series, motions.get(clip.clip_id), cfg.contact)
        boxes = _player_boxes(cfg, clip, labels)
        note = ""
        if cfg.proximity is None:
            touches = baseline_touches(clip, series, change, boxes, cfg.contact)
        else:
            clip_pose = pose_rows_of.get(clip.clip_id, pd.DataFrame(columns=POSE_COLUMNS))
            candidates = contact_candidates(
                clip, series, change, clip_pose, boxes, floor, cfg.proximity
            )
            candidate_tables.append(candidates)
            touches = select_touches(candidates, cfg.contact.min_change, cfg.proximity.max_dist)
            at_bound = candidates[candidates["change_diam_per_frame"] >= cfg.contact.min_change]
            note = (
                f" of {len(at_bound)} candidates "
                f"({int(at_bound['dist_norm'].isna().sum())} without a usable pose)"
            )
        tables.append(touches)
        print(
            f"  [{i + 1}] {clip.split}/{clip.clip_id}: {len(series)} frames, "
            f"{int(series.observed.sum())} with a measured ball, "
            f"{int((~np.isnan(change)).sum())} with a trajectory change, "
            f"{len(touches)} touches{note}",
            flush=True,
        )
    table = pd.concat(tables, ignore_index=True) if tables else touch_table([])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    print(f"wrote: {cfg.output}")
    if cfg.candidates is not None:
        (REPO_ROOT / cfg.candidates).parent.mkdir(parents=True, exist_ok=True)
        pd.concat(candidate_tables, ignore_index=True).to_parquet(
            REPO_ROOT / cfg.candidates, index=False
        )
        print(f"wrote: {cfg.candidates}")
    for scope in [*sorted({c.action_class for c in clips}), "All"]:
        n_clips = sum(scope in (c.action_class, "All") for c in clips)
        n = len(table) if scope == "All" else int((table["action_class"] == scope).sum())
        print(f"{scope}: {n_clips} clips, {n} touches")
    return 0


def _eval_touch_table(
    cfg: ContactRunConfig | ClassifierRunConfig | RestKickRunConfig | AttributionRunConfig,
    header: str,
    with_f1: bool,
) -> tuple[list[ClipInfo], list[tuple[ClipInfo, ContactCounts]], bool, Path] | None:
    """Score the stored touches of a touch config against the hand labels.

    Writes the results table and prints the tables per clip, action and event type.

    Returns:
        ``(clips, counts per clip, labels scored against themselves are perfect, path
        of the results table)``, None (after a message) without touches or clips.
    """
    if not (REPO_ROOT / cfg.output).is_file():
        print(f"bfcv eval: missing input: {cfg.output}", file=sys.stderr)
        return None
    clips = _contact_clips(cfg, "eval")
    if clips is None:
        return None
    windows = load_windows(REPO_ROOT / cfg.windows)
    labels = _touch_labels(cfg, clips)
    detected = detections_by_clip(pd.read_parquet(REPO_ROOT / cfg.output))
    runs: list[tuple[ClipInfo, ContactCounts]] = []
    check: list[tuple[ClipInfo, ContactCounts]] = []
    for clip in clips:
        window, clip_labels = windows[clip.clip_id], labels.get(clip.clip_id, [])
        found = detected.get(clip.clip_id, [])
        runs.append((clip, count_contact_clip(window, clip_labels, found, cfg.touch_radii)))
        as_found = [Detection(t.frame_idx, t.track_id) for t in clip_labels]
        check.append((clip, count_contact_clip(window, clip_labels, as_found, cfg.touch_radii)))
    # The labels scored against themselves must be perfect, or the scorer is wrong. A
    # recall per body part or event type is undefined where the cohort has no such label.
    overall = {f"{m}_{r}" for m in ("precision", "recall") for r in cfg.touch_radii}
    perfect = all(
        row["value"] == 1.0 or (row["metric"] not in overall and np.isnan(float(row["value"])))
        for row in result_rows(check, cfg.touch_radii)
        if row["variant"] == "All" and str(row["metric"]).startswith(("precision", "recall_"))
    )
    revision = git_revision(REPO_ROOT)
    rows = result_rows(runs, cfg.touch_radii)
    if with_f1:
        rows += f1_rows(runs, cfg.touch_radii)
    df = results_table(rows, cfg.name, revision)
    out = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}  ball {cfg.ball}  {header}")
    for line in contact_summary_lines(runs, cfg.touch_radii):
        print(line)
    print("== by event type (kick: first label of the clip, first_contact: second label)")
    for line in event_lines(runs, cfg.touch_radii):
        print(line)
    return clips, runs, perfect, out


def _eval_contact(cfg: ContactRunConfig) -> int:
    """B3: score the stored touches of a contact run against the hand labels."""
    scored = _eval_touch_table(cfg, f"rule {cfg.rule}", with_f1=False)
    if scored is None:
        return 1
    clips, runs, perfect, out = scored
    windows = load_windows(REPO_ROOT / cfg.windows)
    labels = _touch_labels(cfg, clips)
    if cfg.pass_radius is not None:
        for action, bounds in cfg.pass_rule.items():
            pooled = pool_contact([c for clip, c in runs if clip.action_class == action])
            print(pass_rule_line(action, pooled, cfg.pass_radius, bounds))
    if cfg.candidates is not None and cfg.sweep_min_change and cfg.sweep_max_dist:
        if not (REPO_ROOT / cfg.candidates).is_file():
            print(f"bfcv eval: missing input: {cfg.candidates}", file=sys.stderr)
            return 1
        candidates = pd.read_parquet(REPO_ROOT / cfg.candidates)
        radius = max(cfg.touch_radii)
        print(
            f"== sweep, diagnostic only (the rule's thresholds are fixed): "
            f"precision / recall / attribution at +-{radius}, all clips"
        )
        for min_change in cfg.sweep_min_change:
            cells = []
            for max_dist in cfg.sweep_max_dist:
                found = detections_by_clip(select_touches(candidates, min_change, max_dist))
                c = pool_contact(
                    [
                        count_contact_clip(
                            windows[clip.clip_id],
                            labels.get(clip.clip_id, []),
                            found.get(clip.clip_id, []),
                            (radius,),
                        )
                        for clip in clips
                    ]
                )
                n, dets = c.n_matched[radius], c.n_detections[radius]
                scored, right = c.n_attr_scored[radius], c.n_attr_right[radius]
                cells.append(
                    f"max_dist {max_dist:.2f}: "
                    f"{100 * n / dets if dets else float('nan'):5.1f}% / "
                    f"{100 * n / c.n_labels if c.n_labels else float('nan'):5.1f}% / "
                    f"{100 * right / scored if scored else float('nan'):5.1f}%"
                )
            print(f"min_change {min_change:.2f}   " + "   ".join(cells))
    print(f"self-check, labels scored against themselves: {'ok' if perfect else 'FAILED'}")
    print(f"results: {out}")
    return 0 if perfect else 1


def _prf_line(name: str, counts: list[ContactCounts], radii: tuple[int, ...]) -> str:
    """Precision, recall and F1 over all clips per radius, one line."""
    c = pool_contact(counts)
    cells = []
    for r in radii:
        matched, dets = c.n_matched.get(r, 0), c.n_detections.get(r, 0)
        cells.append(
            f"+-{r}: {dets} detections, "
            f"precision {100 * matched / dets if dets else float('nan'):.1f}%, "
            f"recall {100 * matched / c.n_labels if c.n_labels else float('nan'):.1f}%, "
            f"F1 {100 * f1_score(matched, dets, c.n_labels):.1f}"
        )
    return f"{name}: " + "; ".join(cells)


def _clip_labels(cfg: Any, clip: ClipInfo) -> dict[str, Any]:
    """A clip's ground-truth labels; empty for a clip of a clip table (E1), and for a
    clip without a label file when the config applies a trained model, whose inputs
    need none."""
    if getattr(cfg, "clip_table", None) is not None:
        return _no_labels()
    trained = getattr(cfg, "trained_model", None)
    applies = trained is not None and trained.apply is not None
    if applies and not (clip.clip_path / LABELS_FILE).is_file():
        return _no_labels()
    return load_labels(clip.clip_path)


def _no_labels() -> dict[str, Any]:
    """A label file with nothing in it: every reader of the labels finds no frame."""
    return {"info": {}, "images": [], "annotations": []}


def _model_card(cfg: Any, kind: str, training_clips: Sequence[str], **fields: Any) -> dict:
    """What a saved model was fitted on (``bfcv.touch.saved_model``)."""
    import sklearn

    revision = git_revision(REPO_ROOT)
    return {
        "kind": kind,
        "config": cfg.name,
        "commit": revision.commit,
        "dirty": revision.dirty,
        "sklearn": sklearn.__version__,
        "training_clips": sorted(training_clips),
        **fields,
    }


def _check_card(card: Mapping[str, Any], expected: Mapping[str, Any], where: Path) -> str | None:
    """A message if the card was fitted with other settings than the config applies."""
    for key, value in expected.items():
        if card.get(key) != value:
            return f"{where}: the model was fitted with {key} {card.get(key)!r}, not {value!r}"
    return None


def _run_classifier(cfg: ClassifierRunConfig) -> int:
    """B5: score every window frame with a model that never saw its clip, and take the
    peaks of the score as touches."""
    trained = cfg.trained_model
    applies = trained is not None and trained.apply is not None
    saving = trained is not None and trained.save is not None
    targets = [cfg.output, cfg.frame_scores] + ([trained.save] if saving else [])
    for target in targets:
        if (REPO_ROOT / target).resolve().is_relative_to((REPO_ROOT / "data").resolve()):
            print(f"bfcv run: touch output must not be under data/: {target}", file=sys.stderr)
            return 1
    clips = _contact_clips(cfg, "run")
    if clips is None:
        return 1
    tables = _touch_tables(cfg)
    if tables is None:
        return 1
    motions, track_rows_of, pose_rows_of = tables
    windows = load_windows(REPO_ROOT / cfg.windows)
    touch_labels = _touch_labels(cfg, clips)
    groups = feature_groups(cfg.features)
    columns = feature_columns(cfg.features)
    change_column = f"change_w{cfg.features.half_windows[0]}"
    print(
        f"config {cfg.name}  clips {len(clips)}  ball {cfg.ball}  "
        f"features {len(columns)}  held out by {cfg.classifier.fold_by}"
        + (
            f"  model conv1d over {2 * cfg.classifier.window_radius + 1} frames"
            if isinstance(cfg.classifier.model, Conv1dConfig)
            else ""
        ),
        flush=True,
    )

    frames_of: list[ClipFrames] = []
    series_of: dict[str, BallSeries] = {}
    change_of: dict[str, np.ndarray] = {}
    boxes_of: dict[str, dict] = {}
    unit_of: dict[str, dict[str, str]] = {"clip": {}, "match": {}}
    for clip in clips:
        window = windows[clip.clip_id]
        labels = _clip_labels(cfg, clip)
        series = _ball_series(cfg, clip, window, labels, track_rows_of)
        if series is None:
            return 1
        boxes = _player_boxes(cfg, clip, labels)
        table = frame_features(
            window,
            series,
            motions.get(clip.clip_id),
            pose_rows_of.get(clip.clip_id, pd.DataFrame(columns=POSE_COLUMNS)),
            boxes,
            cfg.contact,
            cfg.proximity,
            cfg.features,
        )
        frame_idx = table["frame_idx"].to_numpy(dtype=np.int64)
        clip_labels = touch_labels.get(clip.clip_id, [])
        game_id = labels.get("info", {}).get("game_id")
        unit_of["clip"][clip.clip_id] = clip.clip_id
        unit_of["match"][clip.clip_id] = f"{clip.split}/{game_id}"
        if (
            game_id is None
            and not applies
            and "match"
            in {
                cfg.classifier.fold_by,
                *(d.fold_by for d in cfg.classifier.diagnostics),
            }
        ):
            print(f"bfcv run: no game_id in the labels of {clip.clip_id}", file=sys.stderr)
            return 1
        frames_of.append(
            ClipFrames(
                clip_id=clip.clip_id,
                group=unit_of[cfg.classifier.fold_by][clip.clip_id],
                window=window,
                labels=clip_labels,
                frame_idx=frame_idx,
                x=table[columns].to_numpy(dtype=np.float64),
                y=frame_targets(
                    frame_idx, [t.frame_idx for t in clip_labels], cfg.classifier.label_radius
                ),
            )
        )
        # The trajectory change at the series' frames, for the touch rows.
        change = np.full(len(series), np.nan)
        change[np.searchsorted(series.frame_idx, frame_idx)] = table[change_column].to_numpy()
        series_of[clip.clip_id], change_of[clip.clip_id] = series, change
        boxes_of[clip.clip_id] = boxes
    n_frames = sum(len(c.frame_idx) for c in frames_of)
    n_positive = sum(int(c.y.sum()) for c in frames_of)
    n_matches = len(set(unit_of["match"].values()))
    print(
        f"{n_frames} window frames, {n_positive} positives "
        f"(within {cfg.classifier.label_radius} frames of a label), "
        f"{sum(len(c.labels) for c in frames_of)} labels, {n_matches} matches",
        flush=True,
    )

    radius = cfg.classifier.window_radius

    def kept(feature_group_names: tuple[str, ...]) -> list[int]:
        return [
            i
            for i, name in enumerate(columns)
            if any(name in groups[g] for g in feature_group_names)
        ]

    def subset_of(feature_group_names: tuple[str, ...], fold_by: str) -> list[ClipFrames]:
        keep = kept(feature_group_names)
        subset = [
            with_columns(c, keep, unit_of[fold_by].get(c.clip_id, c.clip_id)) for c in frames_of
        ]
        if radius > 0:
            subset = [replace(c, x=stack_window(c.x, radius)) for c in subset]
        return subset

    def model_maker(model: ModelConfig | None = None) -> Callable[[], FrameClassifier]:
        settings = cfg.classifier.model if model is None else model

        def make_model() -> FrameClassifier:
            if isinstance(settings, Conv1dConfig):
                return Conv1dFrameClassifier(settings, 2 * radius + 1)
            return HistGbFrameClassifier(settings)

        return make_model

    def run_pass(
        feature_group_names: tuple[str, ...], fold_by: str, model: ModelConfig | None = None
    ) -> list:
        return held_out_scores(
            subset_of(feature_group_names, fold_by), model_maker(model), cfg.classifier
        )

    main_columns = [columns[i] for i in kept(cfg.classifier.feature_groups)]
    card_fields = {
        "feature_groups": list(cfg.classifier.feature_groups),
        "feature_columns": main_columns,
        "features": json.loads(json.dumps(asdict(cfg.features))),
        "window_radius": radius,
        "nms_radius": cfg.classifier.nms_radius,
        "label_radius": cfg.classifier.label_radius,
    }

    def pass_counts(scores: list) -> list[ContactCounts]:
        return [
            count_contact_clip(
                c.window,
                c.labels,
                [Detection(int(f), None) for f in c.frame_idx[s.peaks]],
                cfg.touch_radii,
            )
            for c, s in zip(frames_of, scores, strict=True)
        ]

    if applies:
        assert trained is not None and trained.apply is not None
        try:
            model, card = load_model(REPO_ROOT / trained.apply, "touch_classifier")
        except (FileNotFoundError, ValueError) as e:
            print(f"bfcv run: {e}", file=sys.stderr)
            return 1
        problem = _check_card(card, card_fields, trained.apply)
        if problem is not None:
            print(f"bfcv run: {problem}", file=sys.stderr)
            return 1
        threshold = float(card["threshold"])
        print(
            f"applying {trained.apply} (fitted by {card['config']} on "
            f"{len(card['training_clips'])} clips, commit {str(card['commit'])[:12]}), "
            f"threshold {threshold:.2f}",
            flush=True,
        )
        subset = subset_of(cfg.classifier.feature_groups, cfg.classifier.fold_by)
        scores = [score_clip(model, threshold, c, cfg.classifier.nms_radius) for c in subset]
    else:
        scores = run_pass(cfg.classifier.feature_groups, cfg.classifier.fold_by)
    touch_tables: list[pd.DataFrame] = []
    score_tables: list[pd.DataFrame] = []
    for i, (clip, frames, clip_scores) in enumerate(zip(clips, frames_of, scores, strict=True)):
        series = series_of[clip.clip_id]
        at = np.searchsorted(series.frame_idx, frames.frame_idx[clip_scores.peaks]).tolist()
        touch_tables.append(
            touch_table(
                nearest_box_rows(clip, series, at, change_of[clip.clip_id], boxes_of[clip.clip_id])
            )
        )
        score_tables.append(score_rows(clip.split, clip.action_class, frames, clip_scores))
        print(
            f"  [{i + 1}] {clip.split}/{clip.clip_id}: {len(frames.frame_idx)} frames, "
            f"{len(frames.labels)} labels, threshold {clip_scores.threshold:.2f}, "
            f"{len(clip_scores.peaks)} touches",
            flush=True,
        )
    for target, table in (
        (cfg.output, pd.concat(touch_tables, ignore_index=True)),
        (cfg.frame_scores, pd.concat(score_tables, ignore_index=True)),
    ):
        (REPO_ROOT / target).parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(REPO_ROOT / target, index=False)
        print(f"wrote: {target}")
    if applies:
        return 0
    name = f"{'+'.join(cfg.classifier.feature_groups)}, held out by {cfg.classifier.fold_by}"
    print(_prf_line(name, pass_counts(scores), cfg.touch_radii), flush=True)
    if saving:
        assert trained is not None and trained.save is not None
        model, threshold = fit_final(
            subset_of(cfg.classifier.feature_groups, cfg.classifier.fold_by),
            model_maker(),
            cfg.classifier,
        )
        card = _model_card(
            cfg,
            "touch_classifier",
            [c.clip_id for c in frames_of],
            **card_fields,
            fold_by=cfg.classifier.fold_by,
            threshold=threshold,
            model=asdict(cfg.classifier.model),
        )
        save_model(REPO_ROOT / trained.save, model, card)
        print(
            f"saved: {trained.save}, fitted on all {len(frames_of)} clips, "
            f"threshold {threshold:.2f}",
            flush=True,
        )
    if cfg.classifier.diagnostics:
        print("== diagnostics, not stored and not part of the pass rule")
    for diagnostic in cfg.classifier.diagnostics:
        counts = pass_counts(
            run_pass(diagnostic.feature_groups, diagnostic.fold_by, diagnostic.model)
        )
        name = (
            f"{diagnostic.name} ({'+'.join(diagnostic.feature_groups)}, "
            f"held out by {diagnostic.fold_by})"
        )
        print(_prf_line(name, counts, cfg.touch_radii), flush=True)
    return 0


def _eval_classifier(cfg: ClassifierRunConfig) -> int:
    """B5: score the stored out-of-fold touches of a classifier run against the hand labels."""
    scored = _eval_touch_table(cfg, f"classifier, held out by {cfg.classifier.fold_by}", True)
    if scored is None:
        return 1
    _, runs, perfect, out = scored
    print(_prf_line("All", [c for _, c in runs], cfg.touch_radii))
    if cfg.pass_rule is not None:
        print(classifier_pass_line(pool_contact([c for _, c in runs]), cfg.pass_rule))
    print(f"self-check, labels scored against themselves: {'ok' if perfect else 'FAILED'}")
    print(f"results: {out}")
    return 0 if perfect else 1


def _run_rest_kick(cfg: RestKickRunConfig) -> int:
    """B5: put the set-piece kick, taken from the end of the ball's rest, into the
    classifier touches."""
    for target in (cfg.output, cfg.kicks):
        if (REPO_ROOT / target).resolve().is_relative_to((REPO_ROOT / "data").resolve()):
            print(f"bfcv run: touch output must not be under data/: {target}", file=sys.stderr)
            return 1
    clips = _contact_clips(cfg, "run")
    if clips is None:
        return 1
    if not (REPO_ROOT / cfg.ball_track_config).is_file():
        print(f"bfcv run: no ball track config: {cfg.ball_track_config}", file=sys.stderr)
        return 1
    track_cfg = load_ball_track_run_config(REPO_ROOT / cfg.ball_track_config)
    inputs = {
        "window camera motion table": track_cfg.camera_motion,
        "lead-in camera motion table": cfg.lead_in_motion,
        "ball position table": cfg.ball_positions,
        "homography cache": cfg.homographies,
        "classifier touch table": cfg.classifier_touches,
    }
    for what, path in inputs.items():
        if path is None or not (REPO_ROOT / path).is_file():
            print(f"bfcv run: no {what}: {path}", file=sys.stderr)
            return 1
    window_motion = load_motion(REPO_ROOT / track_cfg.camera_motion)
    lead_motion = load_motion(REPO_ROOT / cfg.lead_in_motion)
    positions = pd.read_parquet(REPO_ROOT / cfg.ball_positions).set_index("clip_id")
    calib = TVCalibCache(REPO_ROOT / cfg.homographies)
    clicks = load_ball_clicks(REPO_ROOT / cfg.clicks)
    classifier = pd.read_parquet(REPO_ROOT / cfg.classifier_touches)
    tracker = ChainBallTracker(track_cfg.track)
    print(f"config {cfg.name}  clips {len(clips)}  ball {cfg.ball}", flush=True)
    touch_tables: list[pd.DataFrame] = []
    kick_rows: list[dict[str, object]] = []
    for i, clip in enumerate(clips):
        try:
            detections, frames = load_ball_boxes(
                REPO_ROOT / track_cfg.boxes_dir, clip.clip_id, track_cfg.variant, track_cfg.class_id
            )
        except FileNotFoundError as e:
            print(f"bfcv run: {e}", file=sys.stderr)
            return 1
        if clip.clip_id not in window_motion or clip.clip_id not in lead_motion:
            print(f"bfcv run: no camera motion for {clip.clip_id}", file=sys.stderr)
            return 1
        try:
            motion = join_motion(lead_motion[clip.clip_id], window_motion[clip.clip_id])
        except ValueError as e:
            print(f"bfcv run: {e}", file=sys.stderr)
            return 1
        seed = None
        if clip.clip_id in clicks:
            seed = seed_from_click(clicks[clip.clip_id])
        elif clip.clip_id in positions.index and clip.clip_id in calib.clip_ids:
            row = positions.loc[clip.clip_id]
            seed = seed_from_pitch(
                (float(row["x_pitch"]), float(row["y_pitch"])),
                calib.homographies(clip.clip_id),
                cfg.rest_kick.seed_frames,
            )
        kick = kick_from_rest(tracker.tracklets(detections, frames), seed, motion, cfg.rest_kick)
        touch = kick_touch(clip, kick, _player_boxes(cfg, clip, _clip_labels(cfg, clip)))
        own = classifier[classifier["clip_id"] == clip.clip_id]
        merged = merge_kick(own, touch, cfg.rest_kick.replace_radius)
        touch_tables.append(merged)
        kick_rows.append(kick_row(clip, kick, touch))
        dist = "" if np.isnan(kick.seed_dist_diam) else f", nearest {kick.seed_dist_diam:.1f} diam"
        print(
            f"  [{i + 1}] {clip.split}/{clip.clip_id}: {kick.status}, "
            f"seed {'none' if seed is None else seed.source}, "
            f"{kick.n_candidates} candidates{dist}, "
            f"{len(own)} classifier touches, {len(merged)} after the merge",
            flush=True,
        )
    kicks = kick_table(kick_rows)
    for target, table in (
        (cfg.output, pd.concat(touch_tables, ignore_index=True)),
        (cfg.kicks, kicks),
    ):
        (REPO_ROOT / target).parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(REPO_ROOT / target, index=False)
        print(f"wrote: {target}")
    for scope in [*sorted({c.action_class for c in clips}), "All"]:
        part = kicks if scope == "All" else kicks[kicks["action_class"] == scope]
        counts = ", ".join(f"{k} {v}" for k, v in sorted(part["status"].value_counts().items()))
        print(f"{scope}: {len(part)} clips, {counts}")
    return 0


def _eval_rest_kick(cfg: RestKickRunConfig) -> int:
    """B5: score the merged touches of a kick-from-the-rest run, beside the classifier alone."""
    for path in (cfg.classifier_touches, cfg.kicks):
        if not (REPO_ROOT / path).is_file():
            print(f"bfcv eval: missing input: {path}", file=sys.stderr)
            return 1
    scored = _eval_touch_table(cfg, "classifier touches with the kick from the rest", True)
    if scored is None:
        return 1
    clips, runs, perfect, out = scored
    windows = load_windows(REPO_ROOT / cfg.windows)
    labels = _touch_labels(cfg, clips)

    def count(table: pd.DataFrame) -> list[tuple[ClipInfo, ContactCounts]]:
        found = detections_by_clip(table)
        return [
            (
                clip,
                count_contact_clip(
                    windows[clip.clip_id],
                    labels.get(clip.clip_id, []),
                    found.get(clip.clip_id, []),
                    cfg.touch_radii,
                ),
            )
            for clip in clips
        ]

    baseline = count(pd.read_parquet(REPO_ROOT / cfg.classifier_touches))
    # Diagnostic: a set piece has no touch before its kick.
    merged = pd.read_parquet(REPO_ROOT / cfg.output)
    kicks = pd.read_parquet(REPO_ROOT / cfg.kicks).dropna(subset=["kick_frame"])
    kick_of = dict(zip(kicks["clip_id"], kicks["kick_frame"].astype(int), strict=True))
    first = merged["clip_id"].map(kick_of)
    from_kick = count(merged[first.isna() | (merged["frame_idx"] >= first)])
    radius = max(cfg.touch_radii) if cfg.pass_rule is None else cfg.pass_rule.radius
    print(f"== against the classifier alone; kicks found within +-{radius}")
    names = ("classifier alone", "with the kick from the rest", "also no touch before the kick")
    for name, counts in zip(names, (baseline, runs, from_kick), strict=True):
        cells = []
        for action in sorted({clip.action_class for clip in clips}):
            pooled = pool_contact([c for clip, c in counts if clip.action_class == action])
            found, n = kick_recall(pooled, radius)
            cells.append(f"{action} {found}/{n}")
        print(f"{name}: kicks " + ", ".join(cells))
        print(_prf_line(f"{name}, all touches", [c for _, c in counts], cfg.touch_radii))
    print("(the last pair of lines is a diagnostic, not part of the rule or the stored touches)")
    if cfg.pass_rule is not None:
        print(rest_kick_pass_line(runs, baseline, cfg.pass_rule))
    print(f"self-check, labels scored against themselves: {'ok' if perfect else 'FAILED'}")
    print(f"results: {out}")
    return 0 if perfect else 1


def _run_attribution(cfg: AttributionRunConfig) -> int:
    """B5: give every stored touch to one of the boxes nearest the ball, chosen by a
    model that saw no label of the touch's clip or match."""
    trained = cfg.trained_model
    applies = trained is not None and trained.apply is not None
    saving = trained is not None and trained.save is not None
    for target in [cfg.output, cfg.candidates] + ([trained.save] if saving else []):
        if (REPO_ROOT / target).resolve().is_relative_to((REPO_ROOT / "data").resolve()):
            print(f"bfcv run: touch output must not be under data/: {target}", file=sys.stderr)
            return 1
    clips = _contact_clips(cfg, "run")
    if clips is None:
        return 1
    for what, path in (("input touch table", cfg.input_touches), ("kick table", cfg.kicks)):
        if path is not None and not (REPO_ROOT / path).is_file():
            print(f"bfcv run: no {what}: {path}", file=sys.stderr)
            return 1
    tables = _touch_tables(cfg)
    if tables is None:
        return 1
    motions, track_rows_of, pose_rows_of = tables
    windows = load_windows(REPO_ROOT / cfg.windows)
    touch_labels = _touch_labels(cfg, clips)
    stored = pd.read_parquet(REPO_ROOT / cfg.input_touches)
    kick_of: dict[str, int] = {}
    if cfg.kicks is not None:
        kicks = pd.read_parquet(REPO_ROOT / cfg.kicks).dropna(subset=["kick_frame"])
        kick_of = dict(zip(kicks["clip_id"], kicks["kick_frame"].astype(int), strict=True))
    att = cfg.attribution
    print(
        f"config {cfg.name}  clips {len(clips)}  ball {cfg.ball}  "
        f"candidates {att.n_candidates}  held out by {att.fold_by}",
        flush=True,
    )

    data: list[ClipAttribution] = []
    own_of: dict[str, pd.DataFrame] = {}
    n_kept_kicks = n_no_candidates = 0
    for clip in clips:
        window = windows[clip.clip_id]
        labels = _clip_labels(cfg, clip)
        series = _ball_series(cfg, clip, window, labels, track_rows_of)
        if series is None:
            return 1
        scene = build_scene(
            series,
            motions.get(clip.clip_id),
            pose_rows_of.get(clip.clip_id, pd.DataFrame(columns=POSE_COLUMNS)),
            _player_boxes(cfg, clip, labels),
            cfg.contact,
            cfg.proximity,
        )
        game_id = labels.get("info", {}).get("game_id")
        if att.fold_by == "match" and game_id is None and not applies:
            print(f"bfcv run: no game_id in the labels of {clip.clip_id}", file=sys.stderr)
            return 1
        own = stored[stored["clip_id"] == clip.clip_id].reset_index(drop=True)
        own_of[clip.clip_id] = own
        touches: list[TouchCandidates] = []
        for index, frame in enumerate(own["frame_idx"].astype(int).tolist()):
            if kick_of.get(clip.clip_id) == frame:
                n_kept_kicks += 1  # the kick from the rest keeps its player
                continue
            found = candidate_features(scene, frame, att)
            if found is None:
                n_no_candidates += 1
                continue
            touches.append(TouchCandidates(index, frame, found[0], found[1]))
        train_x, train_y = training_rows(scene, touch_labels.get(clip.clip_id, []), att)
        group = clip.clip_id if att.fold_by == "clip" else f"{clip.split}/{game_id}"
        data.append(ClipAttribution(clip.clip_id, group, train_x, train_y, touches))
    n_touches = sum(len(c.touches) for c in data)
    print(
        f"{len(stored)} touches, {n_touches} with candidates, {n_kept_kicks} kicks from the "
        f"rest kept, {n_no_candidates} without a ball position or a box kept; "
        f"{sum(len(c.train_y) for c in data)} training rows, "
        f"{sum(int(c.train_y.sum()) for c in data)} of the labelled player, "
        f"{len({c.group for c in data})} held-out groups",
        flush=True,
    )

    def make_model() -> HistGbFrameClassifier:
        return HistGbFrameClassifier(att.model)

    def counts(pick: dict[str, dict[int, int]]) -> ContactCounts:
        """Score the touches with the given player per clip and touch row."""
        per_clip = []
        for clip in clips:
            own = own_of[clip.clip_id]
            ids = [None if pd.isna(t) else int(t) for t in own["track_id"]]
            for index, track_id in pick.get(clip.clip_id, {}).items():
                ids[index] = track_id
            found = [Detection(int(f), t) for f, t in zip(own["frame_idx"], ids, strict=True)]
            per_clip.append(
                count_contact_clip(
                    windows[clip.clip_id],
                    touch_labels.get(clip.clip_id, []),
                    found,
                    cfg.touch_radii,
                )
            )
        return pool_contact(per_clip)

    # The groups the stored ranker sees; None keeps every column, as before L1.
    seen = (
        None
        if cfg.attribution.feature_groups == tuple(ATTRIBUTION_FEATURE_GROUPS)
        else [
            i
            for i, name in enumerate(ATTRIBUTION_FEATURES)
            if any(name in ATTRIBUTION_FEATURE_GROUPS[g] for g in cfg.attribution.feature_groups)
        ]
    )
    seen_columns = (
        list(ATTRIBUTION_FEATURES) if seen is None else [ATTRIBUTION_FEATURES[i] for i in seen]
    )
    settings = {k: v for k, v in asdict(att).items() if k != "fold_by"}
    card_fields = {
        "feature_columns": seen_columns,
        "attribution": json.loads(json.dumps(settings)),
    }
    if applies:
        assert trained is not None and trained.apply is not None
        try:
            model, card = load_model(REPO_ROOT / trained.apply, "attribution_ranker")
        except (FileNotFoundError, ValueError) as e:
            print(f"bfcv run: {e}", file=sys.stderr)
            return 1
        problem = _check_card(card, card_fields, trained.apply)
        if problem is not None:
            print(f"bfcv run: {problem}", file=sys.stderr)
            return 1
        print(
            f"applying {trained.apply} (fitted by {card['config']} on "
            f"{len(card['training_clips'])} clips, commit {str(card['commit'])[:12]})",
            flush=True,
        )
        cols = list(range(len(ATTRIBUTION_FEATURES))) if seen is None else seen
        results = {c.clip_id: attribute(model, c.touches, cols) for c in data}
    else:
        results = held_out_attribution(data, make_model, seen)
    touch_tables: list[pd.DataFrame] = []
    candidate_tables: list[pd.DataFrame] = []
    for clip, clip_data in zip(clips, data, strict=True):
        own = own_of[clip.clip_id].copy()
        for touch, result in zip(clip_data.touches, results[clip.clip_id], strict=True):
            own.loc[touch.index, "track_id"] = result.track_id
            candidate_tables.append(
                candidate_rows(clip.split, clip.clip_id, clip.action_class, touch, result)
            )
        touch_tables.append(own)
    candidates = (
        pd.concat(candidate_tables, ignore_index=True)
        if candidate_tables
        else pd.DataFrame(columns=CANDIDATE_COLUMNS)
    )
    for target, table in (
        (cfg.output, pd.concat(touch_tables, ignore_index=True)),
        (cfg.candidates, candidates),
    ):
        (REPO_ROOT / target).parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(REPO_ROOT / target, index=False)
        print(f"wrote: {target}")
    if applies:
        return 0

    radius = max(cfg.touch_radii) if cfg.pass_rule is None else cfg.pass_rule.radius
    ranker = {c: {r.index: r.track_id for r in rows} for c, rows in results.items()}
    no_pose = [
        i
        for i, name in enumerate(ATTRIBUTION_FEATURES)
        if name not in ATTRIBUTION_FEATURE_GROUPS["pose"]
    ]
    without_pose = {
        c: {r.index: r.track_id for r in rows}
        for c, rows in held_out_attribution(data, make_model, no_pose).items()
    }
    pose_rule = {c.clip_id: {t.index: pose_rule_pick(t) for t in c.touches} for c in data}
    changed = 0
    for c in data:
        before = own_of[c.clip_id]["track_id"].tolist()
        changed += sum(
            pd.isna(before[r.index]) or int(before[r.index]) != r.track_id
            for r in results[c.clip_id]
        )
    print(f"player changed for {changed} of {n_touches} touches")
    print(attribution_line("input touches (nearest box)", counts({}), radius))
    print(attribution_line("ranker", counts(ranker), radius))
    print("== diagnostics, not stored and not part of the pass rule")
    if cfg.pose is not None:  # without poses the plain pose rule is the nearest box
        print(attribution_line("plain pose rule", counts(pose_rule), radius))
    print(attribution_line("ranker without the pose features", counts(without_pose), radius))
    if saving:
        assert trained is not None and trained.save is not None
        card = _model_card(
            cfg,
            "attribution_ranker",
            [c.clip_id for c in data if len(c.train_y)],
            **card_fields,
            n_training_rows=sum(len(c.train_y) for c in data),
        )
        save_model(REPO_ROOT / trained.save, fit_ranker(data, make_model, seen), card)
        print(f"saved: {trained.save}, fitted on all {len(data)} clips", flush=True)
    return 0


def _eval_attribution(cfg: AttributionRunConfig) -> int:
    """B5: score the touches of an attribution run beside the touches it started from."""
    if not (REPO_ROOT / cfg.input_touches).is_file():
        print(f"bfcv eval: missing input: {cfg.input_touches}", file=sys.stderr)
        return 1
    scored = _eval_touch_table(cfg, f"attribution, held out by {cfg.attribution.fold_by}", True)
    if scored is None:
        return 1
    clips, runs, perfect, out = scored
    windows = load_windows(REPO_ROOT / cfg.windows)
    labels = _touch_labels(cfg, clips)
    found = detections_by_clip(pd.read_parquet(REPO_ROOT / cfg.input_touches))
    baseline = pool_contact(
        [
            count_contact_clip(
                windows[clip.clip_id],
                labels.get(clip.clip_id, []),
                found.get(clip.clip_id, []),
                cfg.touch_radii,
            )
            for clip in clips
        ]
    )
    pooled = pool_contact([c for _, c in runs])
    radius = max(cfg.touch_radii) if cfg.pass_rule is None else cfg.pass_rule.radius
    print("== against the input touches")
    print(attribution_line("input touches (nearest box)", baseline, radius))
    print(attribution_line("learned attribution", pooled, radius))
    same = all(
        pooled.n_matched.get(r) == baseline.n_matched.get(r)
        and pooled.n_detections.get(r) == baseline.n_detections.get(r)
        for r in cfg.touch_radii
    )
    print(f"detections and matches as the input touches: {'yes' if same else 'NO'}")
    if cfg.pass_rule is not None:
        print(attribution_pass_line(pooled, baseline, cfg.pass_rule))
    print(f"self-check, labels scored against themselves: {'ok' if perfect else 'FAILED'}")
    print(f"results: {out}")
    return 0 if perfect and same else 1


def _app_boxes(cfg: Any, clip: ClipInfo, labels: Mapping[str, Any]) -> dict[int, list[GtBox]]:
    """An application's player boxes with teams: the pipeline's with ``pipeline_boxes``
    set (NC3), else the labels' ground-truth boxes."""
    source = getattr(cfg, "pipeline_boxes", None)
    if source is None:
        return gt_boxes_by_frame(labels)
    rows = _box_table(REPO_ROOT / source.table).get(clip.clip_id)
    return {} if rows is None else team_boxes_by_frame(rows, source.team_column)


def _labels_as_pipeline(
    cfg: Any, clips: Sequence[ClipInfo], reference: pd.DataFrame, columns: Mapping[str, str]
) -> pd.DataFrame:
    """A reference table from the labels, with its players named by the pipeline boxes
    when the application runs on them (NC3); unchanged otherwise."""
    source = getattr(cfg, "pipeline_boxes", None)
    if source is None or reference.empty:
        return reference
    table_of = _box_table(REPO_ROOT / source.table)
    parts = []
    for clip in clips:
        own = reference[reference["clip_id"] == clip.clip_id]
        rows = table_of.get(clip.clip_id)
        if rows is None:
            rows = pd.DataFrame(columns=TEAM_COLUMNS).astype({"frame_idx": "int64"})
        parts.append(to_pipeline_ids(own, rows, columns))
    return pd.concat(parts, ignore_index=True).astype(reference.dtypes.to_dict())


@functools.lru_cache(maxsize=2)
def _key_frames(path: Path) -> TVCalibCache:
    """The key frame homographies of an NC2 run, read once."""
    return TVCalibCache(path)


@functools.lru_cache(maxsize=2)
def _motion_table(path: Path) -> dict[str, FrameMotion]:
    """A camera motion table by clip, read once."""
    return load_motion(path)


def _app_homography(cfg: Any, labels: Mapping[str, Any], clip: ClipInfo) -> HomographyOf:
    """An application's homography: NC2's key frames carried by the camera motion with
    ``window`` set (NC3), else the one fitted to the label boxes."""
    window = getattr(cfg, "window", None)
    if window is None:
        return label_homography(labels)
    return window_homography(
        _key_frames(REPO_ROOT / window.homographies).homographies(clip.clip_id),
        _motion_table(REPO_ROOT / window.camera_motion)[clip.clip_id],
    )


def _run_first_contact(cfg: FirstContactRunConfig) -> int:
    """Application: the first contact of every clip, from a touch table."""
    out = REPO_ROOT / cfg.output
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv run: output must not be under data/: {cfg.output}", file=sys.stderr)
        return 1
    clips = _contact_clips(cfg, "run")
    if clips is None:
        return 1
    inputs = {"input touch table": cfg.input_touches}
    if cfg.pipeline_boxes is not None:
        inputs |= {"box table with teams": cfg.pipeline_boxes.table}
    if cfg.window is not None:
        inputs |= {
            "key frame homographies": cfg.window.homographies,
            "window camera motion table": cfg.window.camera_motion,
        }
    if cfg.homography == "carried":
        inputs |= {
            "homography cache": cfg.homographies,
            "lead-in camera motion table": cfg.lead_in_motion,
            "window camera motion table": cfg.camera_motion,
        }
    for what, path in inputs.items():
        if path is None or not (REPO_ROOT / path).is_file():
            print(f"bfcv run: no {what}: {path}", file=sys.stderr)
            return 1
    touches = pd.read_parquet(REPO_ROOT / cfg.input_touches)
    calib: TVCalibCache | None = None
    lead_motion: dict[str, FrameMotion] = {}
    window_motion: dict[str, FrameMotion] = {}
    if cfg.homography == "carried":
        calib = TVCalibCache(REPO_ROOT / cfg.homographies)
        lead_motion = load_motion(REPO_ROOT / cfg.lead_in_motion)
        window_motion = load_motion(REPO_ROOT / cfg.camera_motion)
    grid = PitchGrid.build(cfg.pitch_control.grid_nx, cfg.pitch_control.grid_ny)
    print(f"config {cfg.name}  clips {len(clips)}  homography {cfg.homography}", flush=True)
    rows: list[dict[str, object]] = []
    for i, clip in enumerate(clips):
        labels = _clip_labels(cfg, clip)
        homography_of: HomographyOf
        if calib is None:
            homography_of = _app_homography(cfg, labels, clip)
        else:
            if clip.clip_id not in window_motion or clip.clip_id not in lead_motion:
                print(f"bfcv run: no camera motion for {clip.clip_id}", file=sys.stderr)
                return 1
            if clip.clip_id not in calib.clip_ids:
                print(f"bfcv run: no cached homography for {clip.clip_id}", file=sys.stderr)
                return 1
            try:
                motion = join_motion(lead_motion[clip.clip_id], window_motion[clip.clip_id])
            except ValueError as e:
                print(f"bfcv run: {e}", file=sys.stderr)
                return 1
            homography_of = carried_homography(
                calib.homographies(clip.clip_id), motion, cfg.max_seed_frame
            )
        own = touches[touches["clip_id"] == clip.clip_id]
        found = first_contact(
            [
                (int(f), None if pd.isna(t) else int(t))
                for f, t in zip(own["frame_idx"], own["track_id"], strict=True)
            ],
            _app_boxes(cfg, clip, labels),
            homography_of,
            grid,
            cfg.pitch_control,
        )
        rows.append(first_contact_row(clip, found, cfg.homography))
        detail = ""
        if found.status == OK:
            detail = (
                f", kick {found.kick_frame}, contact {found.contact_frame}, player "
                f"{found.track_id}, {found.side}, PC kick {found.pc_kick:.2f}, "
                f"contact {found.pc_contact:.2f}"
            )
        print(f"  [{i + 1}] {clip.split}/{clip.clip_id}: {found.status}{detail}", flush=True)
    table = first_contact_table(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    print(f"wrote: {cfg.output}")
    for scope in [*sorted({c.action_class for c in clips}), "All"]:
        part = table if scope == "All" else table[table["action_class"] == scope]
        counts = ", ".join(f"{k} {v}" for k, v in sorted(part["status"].value_counts().items()))
        print(f"{scope}: {len(part)} clips, {counts}")
    return 0


def _eval_first_contact(cfg: FirstContactRunConfig) -> int:
    """Application: score the stored first contacts against those of the hand labels."""
    if not (REPO_ROOT / cfg.output).is_file():
        print(f"bfcv eval: missing input: {cfg.output}", file=sys.stderr)
        return 1
    clips = _contact_clips(cfg, "eval")
    if clips is None:
        return 1
    found = pd.read_parquet(REPO_ROOT / cfg.output)
    missing = sorted({c.clip_id for c in clips} - set(found["clip_id"]))
    if missing:
        print(f"bfcv eval: no row for {', '.join(missing)}: {cfg.output}", file=sys.stderr)
        return 1
    touch_labels = load_touches(REPO_ROOT / cfg.touches)
    grid = PitchGrid.build(cfg.pitch_control.grid_nx, cfg.pitch_control.grid_ny)
    rows = []
    for clip in clips:
        labels = load_labels(clip.clip_path)
        reference = first_contact(
            [(t.frame_idx, t.track_id) for t in touch_labels.get(clip.clip_id, [])],
            gt_boxes_by_frame(labels),
            label_homography(labels),
            grid,
            cfg.pitch_control,
        )
        rows.append(first_contact_row(clip, reference, "labels"))
    reference_table = first_contact_table(rows)
    found = found[found["clip_id"].isin(reference_table["clip_id"])]
    named = _labels_as_pipeline(cfg, clips, reference_table, {"track_id": "contact_frame"})
    compared = compare(found, named, cfg.radius, cfg.far_m)
    check = compare(reference_table, reference_table, cfg.radius, cfg.far_m)["All"]
    perfect = (
        check["n_found"] == check["n_reference"]
        and check["n_side_right"] == check["n_found"]
        and check["n_spot_error_far"] == 0
        and not check["spot_error_median_m"] > 0
        and not check["pc_contact_abs_diff_median"] > 0
    )
    revision = git_revision(REPO_ROOT)
    df = results_table(first_contact_result_rows(describe(found), compared), cfg.name, revision)
    out = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(
        f"config {cfg.name}  commit {revision.commit[:12]}{dirty}  "
        f"homography {cfg.homography}  first contact against the hand labels"
    )
    print("== what the tables say")
    for line in describe_lines("labels", describe(reference_table)):
        print(line)
    for line in describe_lines("found", describe(found)):
        print(line)
    print("== found against the labels, counts")
    for line in compare_lines(compared, cfg.radius, cfg.far_m):
        print(line)
    reasons = reference_table.loc[reference_table["status"] != OK, "status"].value_counts()
    if len(reasons):
        print(
            "labels without a first contact: " + ", ".join(f"{k} {v}" for k, v in reasons.items())
        )
    print(f"self-check, labels scored against themselves: {'ok' if perfect else 'FAILED'}")
    print(f"results: {out}")
    return 0 if perfect else 1


def _clip_passes(
    pitch_control: PitchControlConfig,
    clip: ClipInfo,
    touches: list[tuple[int, int | None]],
    grid: PitchGrid,
    cfg: Any = None,
) -> tuple[
    list[pass_reception.TouchPair],
    list[dict[str, object]],
    dict[int, list[GtBox]],
    HomographyOf,
]:
    """The touch pairs of one clip and the rows of its passes, with the clip's player
    boxes and homographies: those of ``cfg`` (NC3), the labels' without it."""
    labels = _clip_labels(cfg, clip)
    boxes = _app_boxes(cfg, clip, labels)
    homography_of = _app_homography(cfg, labels, clip)
    pairs = pass_reception.touch_pairs(touches, boxes)
    rows = pass_reception.pass_rows(clip, pairs, boxes, homography_of, grid, pitch_control)
    return pairs, rows, boxes, homography_of


def _run_pass_reception(cfg: PassReceptionRunConfig) -> int:
    """Application: the passes of every clip, from a touch table."""
    out = REPO_ROOT / cfg.output
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv run: output must not be under data/: {cfg.output}", file=sys.stderr)
        return 1
    clips = _contact_clips(cfg, "run")
    if clips is None:
        return 1
    if not (REPO_ROOT / cfg.input_touches).is_file():
        print(f"bfcv run: no input touch table: {cfg.input_touches}", file=sys.stderr)
        return 1
    touches = pd.read_parquet(REPO_ROOT / cfg.input_touches)
    grid = PitchGrid.build(cfg.pitch_control.grid_nx, cfg.pitch_control.grid_ny)
    homography = "labels" if cfg.window is None else "window"
    print(f"config {cfg.name}  clips {len(clips)}  homography {homography}", flush=True)
    rows: list[dict[str, object]] = []
    kinds: dict[str, dict[str, int]] = {}
    for i, clip in enumerate(clips):
        own = touches[touches["clip_id"] == clip.clip_id]
        pairs, clip_rows, _, _ = _clip_passes(
            cfg.pitch_control,
            clip,
            [
                (int(f), None if pd.isna(t) else int(t))
                for f, t in zip(own["frame_idx"], own["track_id"], strict=True)
            ],
            grid,
            cfg,
        )
        rows += clip_rows
        counted = {k: sum(p.kind == k for p in pairs) for k in pass_reception.KINDS}
        for scope in (clip.action_class, "All"):
            total = kinds.setdefault(scope, dict.fromkeys(pass_reception.KINDS, 0))
            for k, n in counted.items():
                total[k] += n
        listed = ", ".join(f"{k} {n}" for k, n in counted.items())
        print(f"  [{i + 1}] {clip.split}/{clip.clip_id}: {len(own)} touches, {listed}", flush=True)
    table = pass_reception.pass_table(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    print(f"wrote: {cfg.output}")
    for scope in [*sorted({c.action_class for c in clips}), "All"]:
        listed = ", ".join(f"{k} {n}" for k, n in kinds[scope].items())
        without = int((table.loc[_in_scope(table, scope), "status"] != pass_reception.OK).sum())
        print(f"{scope}: pairs {listed}; passes without a homography {without}")
    return 0


def _in_scope(table: pd.DataFrame, scope: str) -> pd.Series:
    """Rows of an action class, every row for ``All``."""
    return table["action_class"].eq(scope) | (scope == "All")


def _eval_pass_reception(cfg: PassReceptionRunConfig) -> int:
    """Application: score the stored passes against those of the hand labels."""
    if not (REPO_ROOT / cfg.output).is_file():
        print(f"bfcv eval: missing input: {cfg.output}", file=sys.stderr)
        return 1
    clips = _contact_clips(cfg, "eval")
    if clips is None:
        return 1
    found = pd.read_parquet(REPO_ROOT / cfg.output)
    touch_labels = load_touches(REPO_ROOT / cfg.touches)
    grid = PitchGrid.build(cfg.pitch_control.grid_nx, cfg.pitch_control.grid_ny)
    rows: list[dict[str, object]] = []
    for clip in clips:
        labelled = [(t.frame_idx, t.track_id) for t in touch_labels.get(clip.clip_id, [])]
        rows += _clip_passes(cfg.pitch_control, clip, labelled, grid)[1]
    reference = pass_reception.pass_table(rows)
    named = _labels_as_pipeline(
        cfg, clips, reference, {"passer_id": "pass_frame", "receiver_id": "reception_frame"}
    )
    compared = pass_reception.compare(found, named, clips, cfg.radius, cfg.far_m)
    check = pass_reception.compare(reference, reference, clips, cfg.radius, cfg.far_m)["All"]
    perfect = (
        check["n_right"] == check["n_reference"] == check["n_found"]
        and not check["spot_error_median_m"] > 0
        and not check["pc_reception_abs_diff_median"] > 0
    )
    revision = git_revision(REPO_ROOT)
    described = pass_reception.describe(found, clips)
    df = results_table(pass_reception.result_rows(described, compared), cfg.name, revision)
    out = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(
        f"config {cfg.name}  commit {revision.commit[:12]}{dirty}  "
        f"pass reception against the hand labels"
    )
    print("== what the tables say")
    for line in pass_reception.describe_lines("labels", pass_reception.describe(reference, clips)):
        print(line)
    for line in pass_reception.describe_lines("found", described):
        print(line)
    print("== found against the labels")
    for line in pass_reception.compare_lines(compared, cfg.radius, cfg.far_m):
        print(line)
    if cfg.pass_rule is not None:
        print(pass_reception.pass_rule_line(compared["All"], cfg.pass_rule, cfg.radius)[0])
    print(f"self-check, labels scored against themselves: {'ok' if perfect else 'FAILED'}")
    print(f"results: {out}")
    return 0 if perfect else 1


def _run_pressure(cfg: PressureRunConfig) -> int:
    """Application: the pressure on the receiver of every pass of a pass table."""
    out = REPO_ROOT / cfg.output
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv run: output must not be under data/: {cfg.output}", file=sys.stderr)
        return 1
    clips = _contact_clips(cfg, "run")
    if clips is None:
        return 1
    if not (REPO_ROOT / cfg.passes).is_file():
        print(f"bfcv run: no pass table: {cfg.passes}", file=sys.stderr)
        return 1
    passes = pd.read_parquet(REPO_ROOT / cfg.passes)
    print(
        f"config {cfg.name}  clips {len(clips)}  passes {len(passes)}  "
        f"lookback {cfg.pressure.lookback_frames} frames",
        flush=True,
    )
    rows: list[dict[str, object]] = []
    for i, clip in enumerate(clips):
        labels = _clip_labels(cfg, clip)
        clip_rows = pressure.pressure_rows(
            passes[passes["clip_id"] == clip.clip_id],
            _app_boxes(cfg, clip, labels),
            _app_homography(cfg, labels, clip),
            cfg.pressure,
        )
        rows += clip_rows
        n_ok = sum(r["status"] == pressure.OK for r in clip_rows)
        print(
            f"  [{i + 1}] {clip.split}/{clip.clip_id}: {len(clip_rows)} passes, "
            f"{n_ok} with a nearest opponent",
            flush=True,
        )
    table = pressure.pressure_table(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    print(f"wrote: {cfg.output}")
    for line in pressure.describe_lines(
        "found", pressure.describe(table, clips, cfg.near_m), cfg.near_m
    ):
        print(line)
    return 0


def _eval_pressure(cfg: PressureRunConfig) -> int:
    """Application: score the stored pressure against the one of the labelled passes."""
    if not (REPO_ROOT / cfg.output).is_file():
        print(f"bfcv eval: missing input: {cfg.output}", file=sys.stderr)
        return 1
    clips = _contact_clips(cfg, "eval")
    if clips is None:
        return 1
    found = pd.read_parquet(REPO_ROOT / cfg.output)
    touch_labels = load_touches(REPO_ROOT / cfg.touches)
    # The reference passes need no Pitch Control; the grid only has to exist.
    pitch_control = PitchControlConfig(cfg.name, 2, 2, max_speed=1.0, reaction_time=0.0, sigma=1.0)
    grid = PitchGrid.build(pitch_control.grid_nx, pitch_control.grid_ny)
    rows: list[dict[str, object]] = []
    for clip in clips:
        labelled = [(t.frame_idx, t.track_id) for t in touch_labels.get(clip.clip_id, [])]
        _, pass_rows, boxes, homography_of = _clip_passes(pitch_control, clip, labelled, grid)
        rows += pressure.pressure_rows(
            pass_reception.pass_table(pass_rows), boxes, homography_of, cfg.pressure
        )
    reference = pressure.pressure_table(rows)
    named = _labels_as_pipeline(
        cfg,
        clips,
        reference,
        {
            "passer_id": "pass_frame",
            "receiver_id": "reception_frame",
            "opponent_id": "reception_frame",
        },
    )
    compared = pressure.compare(found, named, clips, cfg.radius, cfg.far_m)
    check = pressure.compare(reference, reference, clips, cfg.radius, cfg.far_m)["All"]
    perfect = (
        check["n_right"] == len(reference)
        and check["n_same_opponent"] == check["n_compared"]
        and check["n_dist_far"] == 0
        and not check["opp_dist_abs_diff_median_m"] > 0
        and not check["closing_abs_diff_median_mps"] > 0
    )
    revision = git_revision(REPO_ROOT)
    described = pressure.describe(found, clips, cfg.near_m)
    df = results_table(pressure.result_rows(described, compared), cfg.name, revision)
    out = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(
        f"config {cfg.name}  commit {revision.commit[:12]}{dirty}  "
        f"pressure at receipt against the hand labels"
    )
    print("== what the tables say")
    for line in pressure.describe_lines(
        "labels", pressure.describe(reference, clips, cfg.near_m), cfg.near_m
    ):
        print(line)
    for line in pressure.describe_lines("found", described, cfg.near_m):
        print(line)
    print(f"== found against the labels, passes within +-{cfg.radius} with both players right")
    for line in pressure.compare_lines(compared, cfg.far_m):
        print(line)
    print(f"self-check, labels scored against themselves: {'ok' if perfect else 'FAILED'}")
    print(f"results: {out}")
    return 0 if perfect else 1


def _panorama_detectors(
    pipeline_config: Path, device: str, tiles: TileConfig, goalkeeper_model_class: int | None = None
) -> tuple[RFDetrDetector, TiledDetector] | None:
    """The player detector of a pipeline config, on the whole frame and on tiles; with
    ``goalkeeper_model_class``, that model class keeps a class of its own
    (``soccertrack_positions.GOALKEEPER_CLASS``) in place of the one ``class_map`` gives."""
    pipeline = load_config(REPO_ROOT / pipeline_config)
    backend = pipeline.detector
    if backend is None:
        print(f"bfcv run: {pipeline_config} has no detector section", file=sys.stderr)
        return None
    try:
        weights = resolve_rfdetr_weights(backend.weights, rfdetr_weights_root(REPO_ROOT / ".env"))
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return None
    if pipeline.num_threads is not None:
        set_num_threads(pipeline.num_threads)
    set_deterministic(pipeline.seed)
    player = backend.player
    if goalkeeper_model_class is not None:
        keeper = soccertrack_positions.GOALKEEPER_CLASS
        player = replace(
            player,
            class_map={**player.class_map, goalkeeper_model_class: keeper},
            classes=(*player.classes, keeper),
        )
    detector = RFDetrDetector(load_rfdetr(weights, device, backend.resolution), player)
    merge_as = None
    if goalkeeper_model_class is not None:
        # Tiles merge a goalkeeper box with player boxes, as when both were players.
        merge_as = {
            soccertrack_positions.GOALKEEPER_CLASS: backend.player.class_map[goalkeeper_model_class]
        }
    return detector, TiledDetector(detector, tiles, merge_as)


def _refine_offset(
    cfg: PanoramaDetectionConfig,
    mot: pd.DataFrame,
    video: Path,
    offset: int,
    tiled: TiledDetector,
) -> int | None:
    """Step 1b: the GSR offset corrected by the rounded slope of the tiles' horizontal
    gap to the MOT boxes on their speed; written into the alignment file."""
    refine = cfg.refine
    assert refine is not None
    images = soccertrack.read_frames(video, [m + 1 + offset for m in refine.frames])
    pred = soccertrack.run_arms(
        {m: images[m + 1 + offset] for m in refine.frames}, {"tiles": tiled.detect}
    )
    pred.to_parquet(REPO_ROOT / cfg.refine_predictions, index=False)
    players = pred[pred["class_id"] == cfg.player_class]
    pairs = soccertrack.timing_pairs(mot, players, refine.max_px, refine.span)
    slope = soccertrack.timing_slope(pairs, "gap_px", "speed_px")
    path = REPO_ROOT / cfg.alignment
    alignment = json.loads(path.read_text())
    if len(pairs) < refine.min_pairs or not np.isfinite(slope):
        print(
            f"bfcv run: {len(pairs)} pairs on the calibration frames, slope {slope}: "
            f"under {refine.min_pairs} pairs or no slope",
            file=sys.stderr,
        )
        return None
    refined = offset - round(slope)
    alignment |= {
        "gsr_offset": offset,
        "slope_frames": slope,
        "pairs": len(pairs),
        "offset": refined,
    }
    path.write_text(json.dumps(alignment, indent=2))
    print(
        f"step 1b: {len(pairs)} pairs, slope {slope:.2f} frames: MOT frame m is video "
        f"frame m + 1 + {refined}",
        flush=True,
    )
    return refined


def _run_panorama_detection(cfg: PanoramaDetectionConfig) -> int:
    """A5, SoccerTrack v2 step 1: align the MOT boxes to a half, then run the player
    detector on the scored frames, on the full frame and on tiles."""
    out = REPO_ROOT / cfg.out_dir
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv run: output must not be under data/: {cfg.out_dir}", file=sys.stderr)
        return 1
    try:
        match = video_root(REPO_ROOT / ".env") / cfg.match_dir
    except RuntimeError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    mot = soccertrack.load_mot(match / cfg.mot)
    last = int(mot["mot_frame"].max()) + 1 + cfg.align_offsets[1]
    print(f"config {cfg.name}  match {cfg.match_dir}  MOT boxes {len(mot)}", flush=True)
    feet_of = {}
    for half in cfg.halves:
        feet_of[half.name] = soccertrack.gsr_feet(match / half.gsr, last)
        print(f"  GSR {half.name}: {len(feet_of[half.name])} foot points to frame {last}",
              flush=True)  # fmt: skip
    found = soccertrack.align(mot, feet_of, cfg.align_offsets, cfg.align_every)
    out.mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / cfg.alignment).write_text(
        json.dumps(
            {
                "half": found.half,
                "offset": found.offset,
                "median_px": found.median_px,
                "tried": found.tried,
            },
            indent=2,
        )  # fmt: skip
    )
    print(
        f"alignment: MOT frame m is video frame m + 1 + {found.offset} of the "
        f"{found.half} half, median foot distance {found.median_px:.1f} px",
        flush=True,
    )
    if found.median_px > cfg.align_max_px:
        print(
            f"bfcv run: no half and offset bring the MOT boxes within {cfg.align_max_px} px",
            file=sys.stderr,
        )
        return 1
    video = match / next(h.video for h in cfg.halves if h.name == found.half)
    detectors = _panorama_detectors(cfg.pipeline_config, cfg.device, cfg.tiles)
    if detectors is None:
        return 1
    detector, tiled = detectors
    offset = found.offset
    if cfg.refine is not None:
        refined = _refine_offset(cfg, mot, video, offset, tiled)
        if refined is None:
            return 1
        offset = refined
    images = soccertrack.read_frames(video, [m + 1 + offset for m in cfg.frames])
    by_mot = {m: images[m + 1 + offset] for m in cfg.frames}
    start = time.perf_counter()
    table = soccertrack.run_arms(by_mot, {"full": detector.detect, "tiles": tiled.detect})
    seconds = time.perf_counter() - start
    table.to_parquet(REPO_ROOT / cfg.predictions, index=False)
    print(
        f"{len(by_mot)} frames, {len(table)} boxes in {seconds:.0f} s on {cfg.device}; "
        f"wrote: {cfg.predictions}",
        flush=True,
    )
    return 0


def _eval_panorama_detection(cfg: PanoramaDetectionConfig) -> int:
    """A5, SoccerTrack v2 step 1: score the player boxes of both arms on the MOT boxes."""
    for path in (cfg.predictions, cfg.alignment):
        if not (REPO_ROOT / path).is_file():
            print(f"bfcv eval: missing input: {path}", file=sys.stderr)
            return 1
    try:
        match = video_root(REPO_ROOT / ".env") / cfg.match_dir
    except RuntimeError as e:
        print(f"bfcv eval: {e}", file=sys.stderr)
        return 1
    mot = soccertrack.load_mot(match / cfg.mot)
    gt = mot[mot["mot_frame"].isin(cfg.frames)].rename(columns={"mot_frame": "image"})[
        soccertrack.BOX_COLUMNS
    ]
    pred = pd.read_parquet(REPO_ROOT / cfg.predictions)
    rows = soccertrack.score_rows(gt, pred, cfg.ious, cfg.player_class)
    revision = git_revision(REPO_ROOT)
    df = results_table(rows, cfg.name, revision)
    written = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}")
    print(f"{gt['image'].nunique()} frames, {len(gt)} MOT boxes")
    wide = df.pivot(index="metric", columns="variant", values="value")
    print(wide.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"results: {written}")
    return 0


def _positions_arms(cfg: PanoramaPositionsConfig, match: Path, with_fit: bool = True) -> dict:
    """The calibration arms of step 2 from the released files of the match, and step 2b's
    arm from the run's fit pairs when the config has one and ``with_fit``."""
    arms = soccertrack_positions.calibration_arms(
        match / cfg.intrinsics, match / cfg.homography, match / cfg.keypoints, cfg.smoothing
    )
    if cfg.gsr_fit is not None and with_fit:
        pairs = pd.read_parquet(REPO_ROOT / cfg.fit_pairs)
        smoothing = json.loads((REPO_ROOT / cfg.fit_card).read_text())["smoothing"]
        arms["gsr_fit"] = soccertrack_positions.spline_corrected(
            arms["released"],
            pairs[["x_px", "y_px"]].to_numpy(float),
            pairs[["gt_x_m", "gt_y_m"]].to_numpy(float),
            float(smoothing),
        ).to_pitch
    return arms


def _fit_gsr_arm(
    cfg: PanoramaPositionsConfig, match: Path, labels: dict, released: Callable
) -> pd.DataFrame:
    """Step 2b: tie the MOT tracks to GSR tracks, choose the spline's smoothing by
    cross-validation and write the fit pairs and their card."""
    fit = cfg.gsr_fit
    assert fit is not None
    mot = soccertrack.load_mot(match / fit.mot)
    mot_frames = sorted(int(m) for m in mot["mot_frame"].unique() if m % fit.every == 0)
    frames = {m + 1 + fit.offset for m in mot_frames}
    gsr = soccertrack_positions.gsr_positions(labels, fit.half, frames, cfg.roles)
    pairs, ties = soccertrack_positions.fit_pairs(mot, gsr, mot_frames, fit.offset, released)
    smoothing, table = soccertrack_positions.choose_smoothing(
        pairs, released, fit.smoothings, fit.folds
    )
    pairs.to_parquet(REPO_ROOT / cfg.fit_pairs, index=False)
    overall = table[table["fold"] == -1].set_index("smoothing")["median_m"]
    (REPO_ROOT / cfg.fit_card).write_text(
        json.dumps(
            {
                "smoothing": smoothing,
                "mot_frames": len(mot_frames),
                "pairs": len(pairs),
                "ties": {str(k): v for k, v in ties.items()},
                "cv": table.to_dict(orient="records"),
            },
            indent=2,
        )
    )
    print(
        f"  gsr_fit: {len(mot_frames)} MOT frames, {len(ties)} tracks tied, {len(pairs)} pairs; "
        f"held-out median by smoothing {overall.round(3).to_dict()}: chose {smoothing:g}",
        flush=True,
    )
    return pairs


def _arm_feet(
    cfg: PanoramaPositionsConfig, arms: dict, feet: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Per arm, the player boxes with their feet on the pitch; with step 3e's rule, each
    goal's goalkeeper picked and given its side's cluster."""
    players = feet[feet["class_id"] == cfg.player_class]
    out = {}
    for arm, to_pitch in arms.items():
        on = soccertrack_positions.feet_on_pitch(players, to_pitch)
        if cfg.teams is not None and cfg.teams.keeper_area is not None:
            on = soccertrack_positions.goalkeepers_by_position(
                on, cfg.teams.keeper_area, cfg.margin_m
            )
        if cfg.teams is not None and cfg.teams.picks_keepers:
            on = on.assign(keeper=on["goalkeeper"].to_numpy(bool))  # picked in the run
        out[arm] = on
    return out


def _position_pairs_of(
    cfg: PanoramaPositionsConfig,
    arm_feet: dict[str, pd.DataFrame],
    feet: pd.DataFrame,
    gsr: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Per arm, its feet on the pitch (``_arm_feet``) matched to the GSR positions of the
    scored frames (those of ``feet``)."""
    scored = gsr.merge(feet[["half", "frame"]].drop_duplicates(), on=["half", "frame"])
    return {
        arm: soccertrack_positions.position_pairs(on, scored, cfg.max_match_m, cfg.margin_m)
        for arm, on in arm_feet.items()
    }


def _run_panorama_positions(cfg: PanoramaPositionsConfig) -> int:
    """A5, SoccerTrack v2 step 2: the tiled player detector on every ``every``-th frame of
    both halves, its feet taken to the pitch by both calibration arms, and the GSR timing
    checked on the matched pairs. With ``teams.stage: gsr`` the run writes the positions
    without a team stage (the eval takes GSR's sides), and only into an empty out_dir: a
    gsr config may score another run's tables (``st2_teams_gsr`` on step 3d's)."""
    by_gsr = cfg.teams is not None and cfg.teams.stage == "gsr"
    if by_gsr and (REPO_ROOT / cfg.feet).is_file():
        print(
            f"bfcv run: {cfg.name}: teams.stage gsr: {cfg.out_dir} holds tables already, "
            f"scored only; run `bfcv eval {cfg.name}`",
            file=sys.stderr,
        )
        return 1
    out = REPO_ROOT / cfg.out_dir
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv run: output must not be under data/: {cfg.out_dir}", file=sys.stderr)
        return 1
    try:
        match = video_root(REPO_ROOT / ".env") / cfg.match_dir
    except RuntimeError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    print(f"config {cfg.name}  match {cfg.match_dir}", flush=True)
    arms = _positions_arms(cfg, match, with_fit=False)
    for arm, errors in soccertrack_positions.keypoint_errors(arms, match / cfg.keypoints).items():
        print(f"  keypoints, {arm}: median {np.median(errors):.2f} m, max {errors.max():.2f} m")
    out.mkdir(parents=True, exist_ok=True)
    gsr_parts, frames_of, last_of = [], {}, {}
    for half in cfg.halves:
        labels = json.loads((match / half.gsr).read_text())
        last_of[half.name] = soccertrack_positions.gsr_frame_count(labels)
        frames = cfg.frames_of(half.name, last_of[half.name])
        wanted = {f + s for f in frames for s in (-cfg.span, 0, cfg.span)}
        gsr_parts.append(soccertrack_positions.gsr_positions(labels, half.name, wanted, cfg.roles))
        frames_of[half.name] = frames
        if cfg.gsr_fit is not None and half.name == cfg.gsr_fit.half:
            _fit_gsr_arm(cfg, match, labels, arms["released"])
        del labels
        print(f"  GSR {half.name}: {len(frames)} frames, {frames[0]} to {frames[-1]}", flush=True)
    gsr = pd.concat(gsr_parts, ignore_index=True)
    gsr.to_parquet(REPO_ROOT / cfg.gsr, index=False)
    keepers = None if cfg.teams is None else cfg.teams.goalkeeper_model_class
    detectors = _panorama_detectors(cfg.pipeline_config, cfg.device, cfg.tiles, keepers)
    if detectors is None:
        return 1
    _, tiled = detectors
    assigner = None
    if cfg.teams is not None and not by_gsr:
        assigner = _panorama_team_stage(cfg.teams, cfg.pipeline_config)
    parts = []
    teams_card: dict[str, Any] = {}
    kit = cfg.teams is not None and cfg.teams.picks_keepers
    start = time.perf_counter()
    for half in cfg.halves:
        if cfg.teams is not None and cfg.teams.by_track is not None:
            parts += _panorama_track_teams(
                cfg,
                match / half.video,
                half.name,
                frames_of[half.name],
                last_of[half.name],
                tiled,
                arms["keypoints"] if kit else None,
                teams_card if kit else None,
            )
            print(f"  teams by track {half.name}: {len(frames_of[half.name])} windows", flush=True)
            continue
        images = soccertrack.read_frames(match / half.video, frames_of[half.name])
        found = {frame: tiled.detect(images[frame], frame) for frame in frames_of[half.name]}
        teams = {frame: None for frame in found}
        if assigner is not None:
            teams = _panorama_teams(assigner, found, images, cfg.player_class)
            print(f"  teams {half.name}: {sum(len(v) for v in found.values())} boxes", flush=True)
        del images
        for frame, boxes in found.items():
            parts.append(
                soccertrack_positions.foot_rows(
                    half.name, frame, boxes.bbox_xyxy_px, boxes.score, boxes.class_id, teams[frame]
                )
            )
    seconds = time.perf_counter() - start
    feet = pd.concat(parts, ignore_index=True)
    feet.to_parquet(REPO_ROOT / cfg.feet, index=False)
    if kit:  # step 7: what the goalkeeper rule chose, per half (the keypoints arm's pitch)
        (REPO_ROOT / cfg.teams_card).write_text(json.dumps(teams_card, indent=2))
    n_frames = sum(len(f) for f in frames_of.values())
    print(f"{n_frames} frames, {len(feet)} boxes in {seconds:.0f} s on {cfg.device}", flush=True)
    timing_feet = _arm_feet(cfg, {cfg.timing_arm: arms[cfg.timing_arm]}, feet)
    pairs = _position_pairs_of(cfg, timing_feet, feet, gsr)
    keys = [(h, f) for h, frames in frames_of.items() for f in frames]
    velocity = soccertrack_positions.gsr_velocity(gsr, keys, cfg.span)
    gaps = soccertrack_positions.timing_gaps(pairs[cfg.timing_arm], velocity, cfg.min_speed_m)
    slope = soccertrack.timing_slope(gaps, "gap_m", "speed_m")
    ok = bool(np.isfinite(slope) and abs(slope) <= cfg.max_slope_frames)
    (REPO_ROOT / cfg.timing).write_text(
        json.dumps(
            {"arm": cfg.timing_arm, "pairs": len(gaps), "slope_frames": slope, "ok": ok}, indent=2
        )
    )
    print(
        f"timing ({cfg.timing_arm} arm, {len(gaps)} moving pairs): the video shows the "
        f"players {slope:.2f} frames after their GSR position",
        flush=True,
    )
    if not ok:
        print(
            f"bfcv run: the GSR timing is off by more than {cfg.max_slope_frames} frames",
            file=sys.stderr,
        )
        return 1
    print(f"wrote: {cfg.feet}, {cfg.gsr}, {cfg.timing}")
    return 0


def _panorama_team_stage(stage: soccertrack_positions.TeamStage, pipeline_config: Path) -> Any:
    """The team assigner of a ``teams`` section."""
    if stage.stage == "pipeline":
        return team_assigner(load_config(REPO_ROOT / pipeline_config).team, local_files_only=True)
    assert stage.team_config is not None
    team = load_config(REPO_ROOT / stage.team_config).team
    if stage.stage == "hsv":
        return team_assigner(team, local_files_only=True)
    return stage.build(team)


def _panorama_track_teams(
    cfg: PanoramaPositionsConfig,
    video: Path,
    half: str,
    frames: list[int],
    last_frame: int,
    tiled: TiledDetector,
    to_pitch: Callable[[np.ndarray], np.ndarray] | None = None,
    card: dict[str, Any] | None = None,
) -> list[pd.DataFrame]:
    """Step 3c: the tiled boxes of each scored frame with the team of their track, tracked
    over a window around the frame and clustered once per half on the tracks' mean torso
    HSV. Frames are decoded once, in order; one window is held at a time. Step 7
    (``goalkeepers.by_kit``): each goal's goalkeeper picked per window by kit and
    position on the pitch (``to_pitch``), the clusters fitted again without them, and
    the defending cluster of each goal by vote; what it chose goes into ``card``. Step 8
    (``goalkeepers.by_feature``): the same with the goalkeeper picked by the learned team
    feature of each track (``team_feature.window_keepers``), the teams staying HSV's."""
    assert cfg.teams is not None and cfg.teams.by_track is not None
    assert cfg.teams.team_config is not None
    by = cfg.teams.by_track
    backend = load_config(REPO_ROOT / cfg.pipeline_config).detector
    assert backend is not None
    tracker = ByteTrackTracker(tiled, replace(backend.tracker, frame_rate=by.frame_rate))
    team = load_config(REPO_ROOT / cfg.teams.team_config).team
    if not isinstance(team, HsvKMeansConfig):
        raise ValueError(f"{cfg.teams.team_config}: teams by track need an hsv_kmeans section")
    kmeans = team.kmeans
    if cfg.teams.n_clusters is not None:
        kmeans = replace(kmeans, n_clusters=cfg.teams.n_clusters)
    windows = {f: by.frames(f, last_frame) for f in frames}
    owner = {w: f for f, ws in windows.items() for w in ws}
    if len(owner) != sum(len(ws) for ws in windows.values()):
        raise ValueError("teams.by_track: the windows of two scored frames overlap")
    samples: dict[int, list[np.ndarray]] = {}
    kit = cfg.teams.keeper_kit
    feature = cfg.teams.keeper_feature
    picks = cfg.teams.picks_keepers
    feet: dict[int, list[tuple[int, float, float]]] | None = {} if picks else None
    learned: dict[int, np.ndarray] = {}
    if feature is not None:
        from bfcv import team_feature as tf

        tf_cfg, net = _keeper_feature_model(feature, cfg.device)
    window_uids: dict[int, range] = {}
    scored: dict[int, tuple[Tracks, np.ndarray]] = {}
    buffer: dict[int, Any] = {}
    next_uid = 0
    width = 0.0
    for frame, image in soccertrack.iter_frames(video, owner):
        buffer[frame] = image
        width = float(image.shape[1])
        f = owner[frame]
        if frame != windows[f][-1]:
            continue
        tracker.reset()
        tracked = [(w, tracker.update(buffer[w], w)) for w in windows[f]]
        first = next_uid
        frame_uids: dict[int, np.ndarray] | None = {} if feature is not None else None
        own, rows, uids, next_uid = soccertrack_positions.window_samples(
            tracked, buffer, team.crop, cfg.player_class, f, next_uid, feet, frame_uids
        )
        if feature is not None and frame_uids is not None:
            crops, owners = [], []
            for w, t in tracked:
                boxes = t.detections.bbox_xyxy_px
                for k in np.flatnonzero(t.detections.class_id == cfg.player_class):
                    crops.append(tf.context_crop(buffer[w], boxes[k], tf_cfg.crop_hw,
                                                 tf_cfg.context))  # fmt: skip
                    owners.append(int(frame_uids[w][k]))
            if crops:
                for u, z in zip(owners, tf.embed(net, np.stack(crops), tf_cfg), strict=True):
                    learned[u] = learned.get(u, 0.0) + z.astype(np.float64)
        window_uids[f] = range(first, next_uid)
        samples |= own
        scored[f] = (rows, uids)
        buffer.clear()
    centroids, label_map = fit_global_kmeans(samples, kmeans)
    picked: dict[int, dict[int, int]] = {}
    defender: dict[int, int] = {}
    if picks:
        assert to_pitch is not None and feet is not None
        on_pitch = []
        mean_x: dict[int, float] = {}
        for uid, points in feet.items():
            arr = np.asarray(points, dtype=np.float64)
            xy = to_pitch(arr[:, 1:3])
            mean_x[uid] = float(np.nanmean(xy[:, 0]))
            on_pitch.append(pd.DataFrame({"uid": uid, "frame": arr[:, 0].astype(np.int64),
                                          "x_m": xy[:, 0]}))  # fmt: skip
        in_window = {f: {u: mean_x[u] for u in window_uids[f] if u in mean_x} for f in frames}
        if kit is not None:
            means = soccertrack_positions.track_means(samples)
            picked, threshold = soccertrack_positions.kit_keepers(
                means, centroids, label_map, in_window, kit
            )
            refit = kit.refit
        else:
            assert feature is not None
            table = pd.DataFrame(
                [(f, u, x) for f, xs in in_window.items() for u, x in xs.items() if u in learned],
                columns=["window", "uid", "x_m"],
            )
            vectors = np.array([learned[int(u)] for u in table["uid"]]).reshape(len(table), -1)
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                picked = tf.window_keepers(table, vectors, kmeans, feature.tau, feature.thirds_m)
            threshold, refit = feature.tau, feature.refit
        keeper_uids = {u for goals in picked.values() for u in goals.values()}
        if refit and keeper_uids:
            centroids, label_map = fit_global_kmeans(
                {u: v for u, v in samples.items() if u not in keeper_uids}, kmeans
            )
        outfield = (
            pd.concat(on_pitch, ignore_index=True)
            if on_pitch
            else pd.DataFrame(columns=["uid", "frame", "x_m"])
        )
        outfield = outfield[~outfield["uid"].isin(keeper_uids)]
        outfield = outfield.assign(team=[label_map.get(int(u), -1) for u in outfield["uid"]])
        vote = soccertrack_positions.defending_clusters(outfield)
        defender = vote["defender"]
        if card is not None:
            card[half] = {
                ("colour_threshold" if kit is not None else "tau"): threshold,
                "windows_with_keeper": {
                    str(g): sum(g in v for v in picked.values()) for g in (0, 1)
                },
                "windows": len(frames),
                "defender": {str(g): c for g, c in defender.items()},
                "vote_share": {str(g): v for g, v in vote["share"].items()},
                "votes_consistent": vote["consistent"],
            }
    keeper = soccertrack_positions.GOALKEEPER_CLASS
    labels_of, field_x, field_team, keeper_x = {}, [], [], []
    for f in frames:
        rows, uids = scored[f]
        players = rows.detections.class_id == cfg.player_class
        labels_of[f] = np.array(
            [label_map.get(int(u), -1) if p else -1 for u, p in zip(uids, players, strict=True)],
            dtype=np.int64,
        )
        foot_x = rows.detections.bbox_xyxy_px[:, [0, 2]].mean(axis=1)
        field_x.append(foot_x[players])
        field_team.append(labels_of[f][players])
        keeper_x.append(foot_x[rows.detections.class_id == keeper])
    kit_keeper: dict[int, np.ndarray] = {}
    for f in frames:
        uids = scored[f][1]
        is_kit = np.zeros(len(uids), dtype=bool)
        for goal, uid in picked.get(f, {}).items():
            hit = uids == uid
            is_kit |= hit
            labels_of[f][hit] = defender.get(goal, -1)
        kit_keeper[f] = is_kit
    if cfg.teams.goalkeeper_model_class is not None:
        keeper_team = soccertrack_positions.goalkeeper_clusters(
            np.concatenate(field_x), np.concatenate(field_team), np.concatenate(keeper_x), width
        )
        at = 0
        for f in frames:
            is_keeper = scored[f][0].detections.class_id == keeper
            labels_of[f][is_keeper] = keeper_team[at : at + int(is_keeper.sum())]
            at += int(is_keeper.sum())
    parts = []
    for f in frames:
        d = scored[f][0].detections
        is_keeper = (d.class_id == keeper) | kit_keeper[f]
        class_id = np.where(d.class_id == keeper, cfg.player_class, d.class_id)
        parts.append(
            soccertrack_positions.foot_rows(
                half, f, d.bbox_xyxy_px, d.score, class_id, labels_of[f], is_keeper
            )
        )
    return parts


def _keeper_feature_model(feature: Any, device: str) -> tuple[TeamFeatureConfig, Any]:
    """Step 8 (c): the final model of ``feature.config``, checked against the sha256 and
    the τ pinned in the positions config and against its own card."""
    from bfcv import team_feature as tf

    path = REPO_ROOT / feature.config
    tf_cfg = TeamFeatureConfig.from_dict(path.stem, yaml.safe_load(path.read_text()))
    weights, card_path = REPO_ROOT / tf_cfg.weights, REPO_ROOT / tf_cfg.card
    if not weights.is_file() or not card_path.is_file():
        raise ValueError(f"{tf_cfg.weights} or its card is missing; run {tf_cfg.name} first")
    card = json.loads(card_path.read_text())
    if tf.sha256_file(weights) != feature.sha256 or card["sha256"] != feature.sha256:
        raise ValueError(f"{tf_cfg.weights} is not the model pinned by sha256")
    if card.get("tau") is None or abs(float(card["tau"]) - feature.tau) > 1e-9:
        raise ValueError(f"tau {feature.tau} is not the one in {tf_cfg.card}: {card.get('tau')}")
    return tf_cfg, tf.load_model(weights, tf_cfg, device)


def _panorama_teams(
    assigner: TeamAssigner, found: dict[int, Detections], images: dict[int, Any], player_class: int
) -> dict[int, np.ndarray]:
    """Step 3: one team fit over every player box of a half's frames, each box its own
    track; per frame, (n,) cluster per box, -1 for boxes of other classes."""
    frame_idx = np.concatenate([np.full(len(d), f) for f, d in found.items()]).astype(np.int64)
    boxes = np.concatenate([d.bbox_xyxy_px for d in found.values()]).reshape(-1, 4)
    score = np.concatenate([d.score for d in found.values()])
    class_id = np.concatenate([d.class_id for d in found.values()]).astype(np.int64)
    players = class_id == player_class
    tracks = Tracks(
        Detections(frame_idx[players], boxes[players], score[players], class_id[players]),
        np.arange(int(players.sum()), dtype=np.int64),
    )
    team = np.full(len(class_id), -1, dtype=np.int64)
    team[players] = assigner.assign(tracks, images).team
    out, at = {}, 0
    for f, d in found.items():
        out[f] = team[at : at + len(d)]
        at += len(d)
    return out


def _eval_panorama_positions(cfg: PanoramaPositionsConfig) -> int:
    """A5, SoccerTrack v2 step 2: score both calibration arms against the GSR positions."""
    for path in (cfg.feet, cfg.gsr, cfg.timing):
        if not (REPO_ROOT / path).is_file():
            print(f"bfcv eval: missing input: {path}", file=sys.stderr)
            return 1
    if not json.loads((REPO_ROOT / cfg.timing).read_text())["ok"]:
        print(f"bfcv eval: the GSR timing check failed: {cfg.timing}", file=sys.stderr)
        return 1
    try:
        match = video_root(REPO_ROOT / ".env") / cfg.match_dir
    except RuntimeError as e:
        print(f"bfcv eval: {e}", file=sys.stderr)
        return 1
    if cfg.gsr_fit is not None and not (REPO_ROOT / cfg.fit_card).is_file():
        print(f"bfcv eval: missing input: {cfg.fit_card}", file=sys.stderr)
        return 1
    feet = pd.read_parquet(REPO_ROOT / cfg.feet)
    gsr = pd.read_parquet(REPO_ROOT / cfg.gsr)
    arms = _positions_arms(cfg, match)
    arm_feet = _arm_feet(cfg, arms, feet)
    pairs = _position_pairs_of(cfg, arm_feet, feet, gsr)
    rows = soccertrack_positions.position_score_rows(pairs, cfg.within_m, cfg.thirds_m)
    by_gsr = cfg.teams is not None and cfg.teams.stage == "gsr"
    if by_gsr:  # matching is by position only, so the pairs stay the same but for team
        arm_feet = {a: soccertrack_positions.gsr_teams(f, pairs[a]) for a, f in arm_feet.items()}
        pairs = _position_pairs_of(cfg, arm_feet, feet, gsr)
    if cfg.teams is not None:
        pc = load_config(REPO_ROOT / cfg.pipeline_config).pitch_control
        grid = PitchGrid.build(pc.grid_nx, pc.grid_ny)
        scored = gsr.merge(feet[["half", "frame"]].drop_duplicates(), on=["half", "frame"])
        purity, control = {}, {}
        for arm in arms:
            names = soccertrack_positions.name_teams(pairs[arm], cfg.teams.naming)
            purity[arm] = soccertrack_positions.team_purity(pairs[arm], names)
            control[arm] = soccertrack_positions.pitch_control_rows(
                arm_feet[arm],
                scored,
                names,
                grid,
                pc,
                cfg.margin_m,
            )
        team_rows = soccertrack_positions.team_score_rows(purity, control)
        rows += [r for r in team_rows if not (by_gsr and r["metric"] == "purity")]
        roles = scored[["half", "frame", "track_id", "role"]]
        for arm in arms:
            names = soccertrack_positions.name_teams(pairs[arm], cfg.teams.naming)
            with_role = pairs[arm].merge(roles, on=["half", "frame", "track_id"], how="left")
            for role in () if by_gsr else ("player", "goalkeeper"):
                value = soccertrack_positions.team_purity(
                    with_role[with_role["role"] == role], names
                )
                rows.append(
                    {"check": "teams", "variant": arm, "metric": f"purity_{role}", "value": value}
                )
            if cfg.teams.keeper_area is not None or cfg.teams.picks_keepers:
                rows += soccertrack_positions.keeper_score_rows(
                    arm, arm_feet[arm], pairs[arm], roles
                )
        if cfg.teams.picks_keepers:
            # Steps 7 and 8: the defender vote against GSR, and Pitch Control from the same boxes
            # with GSR's teams (what right teams give), next to the stage's.
            if not (REPO_ROOT / cfg.teams_card).is_file():
                print(f"bfcv eval: missing input: {cfg.teams_card}", file=sys.stderr)
                return 1
            card = json.loads((REPO_ROOT / cfg.teams_card).read_text())
            sides = {
                (str(h), i): s for h in card for i, s in enumerate(soccertrack_positions.SIDES)
            }
            for arm in arms:
                names = soccertrack_positions.name_teams(pairs[arm], cfg.teams.naming)
                for half, v in soccertrack_positions.defender_right(card, scored, names).items():
                    rows.append({"check": "teams", "variant": arm,
                                 "metric": f"defender_right_{half}", "value": v})  # fmt: skip
                by_gsr_teams = soccertrack_positions.gsr_teams(arm_feet[arm], pairs[arm])
                reference = soccertrack_positions.pitch_control_rows(
                    by_gsr_teams, scored, sides, grid, pc, cfg.margin_m
                )
                ref = f"{arm}_gsr_teams"
                rows += [
                    r
                    for r in soccertrack_positions.team_score_rows(
                        {ref: float("nan")}, {ref: reference}
                    )
                    if r["check"] == "pitch_control"
                ]
            if cfg.pass_rule is not None:
                rows += soccertrack_positions.kit_pass_rows(rows, cfg.pass_rule)
    revision = git_revision(REPO_ROOT)
    df = results_table(rows, cfg.name, revision)
    written = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}")
    print(f"{feet[['half', 'frame']].drop_duplicates().shape[0]} frames")
    # check and metric: step 7's pass rule rows reuse the teams metric names
    wide = df.pivot(index=["check", "metric"], columns="variant", values="value")
    print(wide.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"results: {written}")
    return 0


def _run_panorama_calibration(cfg: PanoramaCalibrationConfig) -> int:
    """A5, SoccerTrack v2 step 4: per match, the keypoint arms fitted on its 65 keypoints,
    and every arm's MOT feet next to the GSR positions of their tied tracks."""
    out = REPO_ROOT / cfg.out_dir
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv run: output must not be under data/: {cfg.out_dir}", file=sys.stderr)
        return 1
    try:
        root = video_root(REPO_ROOT / ".env")
    except RuntimeError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    print(f"config {cfg.name}  {len(cfg.matches)} match(es)", flush=True)
    positions, keypoints, cards, clicked = [], [], {}, []
    releases = [
        soccertrack_positions.load_released(
            root / m.match_dir / m.intrinsics, root / m.match_dir / m.homography
        )
        for m in cfg.matches
    ]
    for index, m in enumerate(cfg.matches):
        match = root / m.match_dir
        released = releases[index]
        pitch, px = soccertrack_positions.load_keypoints(match / m.keypoints)
        start = time.perf_counter()
        arms, loo, card = soccertrack_calibration.refit_arms(
            released, pitch, px, cfg.refit, cfg.keypoint_smoothing, cfg.tps_smoothings
        )
        print(
            f"  {m.name}: refit in {time.perf_counter() - start:.0f} s, reprojection "
            f"{card['reprojection_px_median']:.1f} px median (released "
            f"{card['released_reprojection_px_median']:.1f}); refit_tps smoothing "
            f"{card['tps_smoothing']:g}",
            flush=True,
        )
        mot = soccertrack.load_mot(match / m.mot)
        mot_frames = sorted(int(f) for f in mot["mot_frame"].unique() if f % cfg.every == 0)
        labels = json.loads((match / m.gsr).read_text())
        gsr = soccertrack_positions.gsr_positions(
            labels, m.half, {f + 1 + m.offset for f in mot_frames}, cfg.roles
        )
        del labels
        pairs, ties = soccertrack_positions.fit_pairs(
            mot, gsr, mot_frames, m.offset, arms["released"]
        )
        card |= {"mot_frames": len(mot_frames), "pairs": len(pairs), "tracks_tied": len(ties)}
        scored = dict(arms)
        fitted = dict(arms)
        if m.gsr_fit:
            smoothing, table = soccertrack_positions.choose_smoothing(
                pairs, arms["released"], cfg.gsr_smoothings, cfg.gsr_folds
            )
            fitted["gsr_fit"] = soccertrack_positions.spline_corrected(
                arms["released"],
                pairs[["x_px", "y_px"]].to_numpy(float),
                pairs[["gt_x_m", "gt_y_m"]].to_numpy(float),
                smoothing,
            ).to_pitch
            overall = table[table["fold"] == -1].set_index("smoothing")["median_m"]
            card |= {"gsr_fit_smoothing": smoothing, "gsr_fit_cv_median_m": overall.to_dict()}
        own = None
        if m.clicks is not None:
            own = _match_clicks(m.clicks, m.name)
            if own is None:
                print(f"bfcv run: no clicks of {m.name} in {m.clicks}", file=sys.stderr)
                return 1
        if cfg.marks is not None:
            # Roadmap B1: the product's calibration, from every mark in hand.
            start = releases[index - 1] if cfg.marks.start == "other" else released
            mp, mq = pitch, px
            if own is not None:
                means = soccertrack_calibration.mark_means(own)
                mp = np.vstack([pitch, means[["x_m", "y_m"]].to_numpy(float)])
                mq = np.vstack([px, means[["x_px", "y_px"]].to_numpy(float)])
            scored["marks"] = soccertrack_calibration.marks_fit(
                start, mp, mq, cfg.refit, cfg.marks.smoothing
            )
            card["marks_start"] = (
                cfg.matches[index - 1].name if cfg.marks.start == "other" else m.name
            )
        positions.append(soccertrack_calibration.position_rows(m.name, scored, pairs))
        keypoints.append(soccertrack_calibration.keypoint_rows(m.name, fitted, loo, pitch, px))
        if own is not None:
            held = soccertrack_calibration.held_out_arms(
                released, pitch, px, cfg.refit, cfg.keypoint_smoothing, card["tps_smoothing"]
            )
            clicked.append(soccertrack_calibration.click_rows(m.name, own, pitch, fitted, held))
            if cfg.marks is not None:
                clicked.append(
                    soccertrack_calibration.marks_click_rows(
                        m.name, own, pitch, px, start, cfg.refit, cfg.marks.smoothing
                    )
                )
            card["clicks"] = len(own)
        cards[m.name] = card
        print(
            f"  {m.name}: {len(mot_frames)} MOT frames, {len(ties)} tracks tied, {len(pairs)} feet",
            flush=True,
        )
    pd.concat(positions, ignore_index=True).to_parquet(REPO_ROOT / cfg.positions, index=False)
    pd.concat(keypoints, ignore_index=True).to_parquet(REPO_ROOT / cfg.keypoints, index=False)
    (REPO_ROOT / cfg.card).write_text(json.dumps(cards, indent=2))
    if clicked:
        pd.concat(clicked, ignore_index=True).to_parquet(REPO_ROOT / cfg.clicks, index=False)
    print(
        f"wrote: {cfg.positions}, {cfg.keypoints}, {cfg.card}"
        + (f", {cfg.clicks}" if clicked else "")
    )
    return 0


def _match_clicks(path: Path, match: str) -> pd.DataFrame | None:
    """The owner's clicked marks of a match (``soccertrack_marks.CLICK_COLUMNS``), or None
    if the file has none."""
    full = REPO_ROOT / path
    if not full.is_file():
        return None
    clicks = pd.read_csv(full)
    own = clicks[clicks["match"].astype(str) == match].reset_index(drop=True)
    return own if len(own) else None


def _eval_panorama_calibration(cfg: PanoramaCalibrationConfig) -> int:
    """A5, SoccerTrack v2 step 4: positions and keypoints scored per match and arm, and
    the bound line."""
    for path in (cfg.positions, cfg.keypoints):
        if not (REPO_ROOT / path).is_file():
            print(f"bfcv eval: missing input: {path}", file=sys.stderr)
            return 1
    positions = pd.read_parquet(REPO_ROOT / cfg.positions)
    keypoints = pd.read_parquet(REPO_ROOT / cfg.keypoints)
    rows = soccertrack_calibration.position_score_rows(positions, cfg.within_m, cfg.thirds_m)
    rows += soccertrack_calibration.keypoint_score_rows(keypoints)
    clicks = None
    if cfg.click_bound is not None:
        if not (REPO_ROOT / cfg.clicks).is_file():
            print(f"bfcv eval: missing input: {cfg.clicks}", file=sys.stderr)
            return 1
        clicks = pd.read_parquet(REPO_ROOT / cfg.clicks)
        rows += soccertrack_calibration.click_score_rows(clicks)
        by_arm = cfg.click_bound.medians(clicks)
        rows += [
            {"check": "click_bound", "variant": arm, "metric": "median_m_median", "value": v}
            for arm, v in by_arm.items()
        ]
    bound = cfg.bound
    worst = bound.worst_thirds(positions, cfg.thirds_m)
    rows += [
        {"check": "bound", "variant": arm, "metric": "worst_third_share_median", "value": v}
        for arm, v in worst.items()
    ]
    revision = git_revision(REPO_ROOT)
    df = results_table(rows, cfg.name, revision)
    written = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}")
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        for check in ("positions", "keypoints", "clicks"):
            part = df[df["check"] == check]
            if part.empty:
                continue
            wide = part.pivot(index="metric", columns="variant", values="value")
            print(wide.to_string(float_format=lambda v: f"{v:.3f}"))
    n = positions["match"].nunique()
    met = bool((worst >= bound.share).any())
    print(
        f"bound ({bound.share:.0%} within {bound.within_m:g} m in every third, median over "
        f"{n} match(es)): "
        + ", ".join(f"{a} {v:.3f}" for a, v in worst.items())
        + f" -> {'met' if met else 'not met'}"
        + ("" if n > 1 else " (one match: informative only)")
        + (" [reported; the step's bound is against the clicks]" if clicks is not None else "")
    )
    if clicks is not None:
        cb = cfg.click_bound
        assert cb is not None
        held = clicks[clicks["arm"].isin(cb.arms)]
        print(
            f"click bound (median of the held-out clicked marks at most {cb.max_median_m:g} m, "
            f"median over {n} match(es)): "
            + ", ".join(f"{a} {v:.2f} m" for a, v in by_arm.items())
            + f" -> {'met' if bool((by_arm <= cb.max_median_m).any()) else 'not met'}"
            + ("" if n > 1 else " (one match: informative only)")
            + f"; {int(held['held_out'].sum())} of {len(held)} arm-mark rows held out"
        )
    print(f"results: {written}")
    return 0


def _marks_match(
    cfg: PanoramaMarksConfig,
) -> tuple[PanoramaCalibrationConfig, soccertrack_calibration.CalibrationMatch]:
    """The step 4 config of a marks config and its entry for the marks' match."""
    with open(REPO_ROOT / cfg.calibration_config) as f:
        calib = PanoramaCalibrationConfig.from_dict(cfg.calibration_config.stem, yaml.safe_load(f))
    entry = [m for m in calib.matches if m.name == cfg.match]
    if not entry:
        raise ValueError(f"{cfg.calibration_config} has no match {cfg.match}")
    return calib, entry[0]


def _click_marks(cfg: PanoramaMarksConfig, match_name: str) -> int:
    """The arbiter of step 4: pitch marks clicked by hand on a frame of the match."""
    if match_name != cfg.match:
        print(f"bfcv click: {cfg.name} clicks match {cfg.match}, not {match_name}", file=sys.stderr)
        return 1
    try:
        _, entry = _marks_match(cfg)
        video = video_root(REPO_ROOT / ".env") / entry.match_dir / cfg.video
    except (RuntimeError, ValueError) as e:
        print(f"bfcv click: {e}", file=sys.stderr)
        return 1
    clicks_path = REPO_ROOT / cfg.clicks
    session = soccertrack_marks.MarkSession(
        cfg.match, cfg.marks, cfg.frames, soccertrack_marks.load_clicks(clicks_path, cfg.match)
    )
    print(f"{cfg.match}: {len(session.clicks)} of {len(cfg.marks)} marks clicked so far")
    written = soccertrack_marks.run_marks_window(
        session, lambda f: soccertrack_marks.seek_frame(video, f), cfg.display
    )
    if not written:
        print(f"{cfg.match}: not written")
        return 0
    soccertrack_marks.save_clicks(clicks_path, cfg.match, session.rows())
    print(f"{cfg.match}: {len(session.clicks)} of {len(cfg.marks)} marks -> {clicks_path}")
    return 0


def _eval_panorama_marks(cfg: PanoramaMarksConfig) -> int:
    """The arbiter of step 4: the clicked marks against the keypoints, and where each
    calibration arm puts them on the pitch."""
    clicks = pd.read_csv(REPO_ROOT / cfg.clicks) if (REPO_ROOT / cfg.clicks).is_file() else None
    if clicks is None or not (clicks["match"].astype(str) == cfg.match).any():
        print(f"bfcv eval: no clicks of {cfg.match} in {cfg.clicks}", file=sys.stderr)
        return 1
    clicks = clicks[clicks["match"].astype(str) == cfg.match]
    try:
        calib, entry = _marks_match(cfg)
        match = video_root(REPO_ROOT / ".env") / entry.match_dir
    except (RuntimeError, ValueError) as e:
        print(f"bfcv eval: {e}", file=sys.stderr)
        return 1
    for path in (calib.positions, calib.card):
        if not (REPO_ROOT / path).is_file():
            print(f"bfcv eval: missing input of step 4: {path}", file=sys.stderr)
            return 1
    released = soccertrack_positions.load_released(
        match / entry.intrinsics, match / entry.homography
    )
    pitch, px = soccertrack_positions.load_keypoints(match / entry.keypoints)
    arms, _, _ = soccertrack_calibration.refit_arms(
        released, pitch, px, calib.refit, calib.keypoint_smoothing, calib.tps_smoothings
    )
    arms = {a: arms[a] for a in ("released", "keypoints", "refit_tps")}
    card = json.loads((REPO_ROOT / calib.card).read_text())[cfg.match]
    if "gsr_fit_smoothing" in card:
        feet = pd.read_parquet(REPO_ROOT / calib.positions)
        feet = feet[(feet["match"] == cfg.match) & (feet["arm"] == "released")]
        arms["gsr_fit"] = soccertrack_positions.spline_corrected(
            released.to_pitch,
            feet[["x_px", "y_px"]].to_numpy(float),
            feet[["gt_x_m", "gt_y_m"]].to_numpy(float),
            float(card["gsr_fit_smoothing"]),
        ).to_pitch
    compared = soccertrack_marks.compare_rows(clicks, pitch, px, arms)
    rows = soccertrack_marks.compare_score_rows(compared)
    revision = git_revision(REPO_ROOT)
    df = results_table(rows, cfg.name, revision)
    written = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}")
    print(f"{len(clicks)} of {len(cfg.marks)} marks clicked")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        # The penalty spots have no keypoint: -1 px in the table.
        shown = compared.assign(keypoint_px=compared["keypoint_px"].round(1).fillna(-1.0))
        per_mark = shown.pivot_table(
            index=["group", "mark", "keypoint_px"], columns="arm", values="error_m"
        )
        print(per_mark.to_string(float_format=lambda v: f"{v:.2f}"))
        wide = df.pivot(index="metric", columns="variant", values="value")
        print(wide.to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"results: {written}")
    return 0


def _run_soccertrack_labels(cfg: SoccerTrackLabelsConfig) -> int:
    """Labelling plan on SoccerTrack v2, phase 1: on every ``every``-th MOT frame of each
    match, the MOT boxes with the role and side of their tied GSR track, as pre-labels in
    the A6 dataset layout. Nothing is written if a match's ties fail their checks."""
    out = REPO_ROOT / cfg.out_dir
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv run: output must not be under data/: {cfg.out_dir}", file=sys.stderr)
        return 1
    try:
        root = video_root(REPO_ROOT / ".env")
    except RuntimeError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    settings = json.loads(json.dumps(cfg.settings()))
    kept: pd.DataFrame | None = None
    if (REPO_ROOT / cfg.frames).is_file():
        manifest = json.loads((REPO_ROOT / cfg.manifest).read_text())
        if manifest["settings"] != settings:
            print(
                f"bfcv run: the frame list in {cfg.out_dir} was made under other settings "
                "and is frozen. Give the changed config another out_dir.",
                file=sys.stderr,
            )
            return 1
        kept = pd.read_parquet(REPO_ROOT / cfg.frames)
    print(f"config {cfg.name}  {len(cfg.matches)} matches", flush=True)

    parts: list[pd.DataFrame] = []
    checks: dict[str, dict[str, float]] = {}
    sizes: dict[str, tuple[int, int]] = {}
    calibrations: dict[str, soccertrack_positions.FisheyeCalibration] = {}
    gsr_of: dict[str, pd.DataFrame] = {}
    failed = False
    for m in cfg.matches:
        folder = root / m.match_dir
        mot = soccertrack.load_mot(folder / m.mot)
        frames = soccertrack_labels.mot_frames(mot, cfg.every)
        labels = json.loads((folder / m.gsr).read_text())
        gsr = soccertrack_positions.gsr_positions(
            labels, m.half, [f + 1 + m.offset for f in frames], list(cfg.roles)
        )
        del labels
        released = soccertrack_positions.load_released(folder / m.intrinsics, folder / m.homography)
        info = probe(folder / m.video)
        sizes[m.name] = (info.width_px, info.height_px)
        calibrations[m.name], gsr_of[m.name] = released, gsr
        found = soccertrack_labels.match_labels(
            mot,
            gsr,
            frames,
            m.offset,
            released.to_pitch,
            cfg.roles,
            sizes[m.name],
            cfg.min_boxes,
            cfg.min_steps,
        )
        c = found.checks
        print(
            f"  {m.name} ({m.split}, {m.half} half, d = {m.offset}): {int(c['frames'])} frames, "
            f"{int(c['boxes'])} boxes, {int(c['tied'])} of {int(c['mot_tracks'])} tracks tied, "
            f"{int(c['motion_agree'])} agree by motion, tie median {c['tie_median_m']:.2f} m",
            flush=True,
        )
        for problem in found.problems:
            print(f"bfcv run: {m.name}: {problem}", file=sys.stderr)
        failed = failed or bool(found.problems)
        checks[m.name] = c
        parts.append(
            found.boxes.assign(
                split=m.split,
                match=m.name,
                image=[image_name(m.name, m.video, int(f)) for f in found.boxes["frame_idx"]],
            )
        )
    if failed:
        print("bfcv run: no labels written", file=sys.stderr)
        return 1
    derived = pd.concat(parts, ignore_index=True)[soccertrack_labels.DERIVED_COLUMNS]
    seeds = _ball_seeds(cfg, root, derived, calibrations, gsr_of, sizes, checks)
    dataset_seeds = seeds
    referees = pd.DataFrame(columns=BOX_COLUMNS)
    if cfg.detector_seeds is not None:
        found = _detector_seeds(cfg, derived, seeds, calibrations, checks)
        if found is None:
            return 1
        referees, seeds = found
    # Pilots with their own detector seeds (the test tasks): referee and ball seeds from
    # their own table, the ball moved from the dataset's seed, not from the config's.
    own_seeds: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for pilot in cfg.pilots:
        if pilot.detector_seeds is not None:
            mine = _pilot_seeds(pilot, derived, dataset_seeds, calibrations)
            if mine is None:
                return 1
            own_seeds[pilot.name] = mine

    rows = []
    for m in cfg.matches:
        own = derived[derived["match"] == m.name]
        frame_idx = sorted(int(f) for f in own["frame_idx"].unique())
        names = [image_name(m.name, m.video, f) for f in frame_idx]
        targets = [out / m.split / n for n in names]
        if kept is None:
            info_rows = write_images(
                root / m.match_dir / m.video, frame_idx, targets, cfg.jpeg_quality
            )
        else:
            mine = kept[kept["match"] == m.name].set_index("image")
            info_rows = []
            for n, t in zip(names, targets, strict=True):
                if n not in mine.index or not t.is_file():
                    print(
                        f"bfcv run: {t} is not in the frozen frame list or missing", file=sys.stderr
                    )
                    return 1
                info_rows.append(
                    (
                        int(mine.at[n, "width_px"]),
                        int(mine.at[n, "height_px"]),
                        str(mine.at[n, "sha256"]),
                    )
                )
        rows += [
            {
                "split": m.split,
                "match": m.name,
                "file": m.video,
                "shot": 0,  # a fixed camera: no shots
                "frame_idx": f,
                "image": n,
                "width_px": w,
                "height_px": h,
                "sha256": sha,
            }
            for f, n, (w, h, sha) in zip(frame_idx, names, info_rows, strict=True)
        ]
        print(
            f"  {m.name}: {len(names)} frames {'kept' if kept is not None else 'written'}",
            flush=True,
        )
    frames_table = pd.DataFrame(rows, columns=FRAME_COLUMNS)
    if kept is not None and frames_checksum(frames_table) != frames_checksum(kept):
        print(f"bfcv run: the frames differ from the frozen list in {cfg.frames}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    frames_table.to_parquet(REPO_ROOT / cfg.frames, engine="pyarrow", index=False)
    manifest = {
        "settings": settings,
        "frames_sha256": frames_checksum(frames_table),
        "n_frames": {s: int((frames_table["split"] == s).sum()) for s in SPLITS},
        "labels_sha256": {},
        "dataset_sha256": None,
        "split_frozen": False,
    }
    (REPO_ROOT / cfg.manifest).write_text(json.dumps(manifest, indent=2))

    # Boxes in frame list order, file order inside a frame: the order coco_dict writes.
    order = {n: i for i, n in enumerate(frames_table["image"])}
    derived = derived.assign(_o=derived["image"].map(order)).sort_values("_o", kind="stable")
    derived = derived.drop(columns="_o").reset_index(drop=True)
    derived.to_parquet(REPO_ROOT / cfg.derived, engine="pyarrow", index=False)
    prelabels = _ordered_prelabels(derived, referees, seeds, order)
    prelabels.to_parquet(REPO_ROOT / cfg.prelabel_boxes, engine="pyarrow", index=False)
    if cfg.ball is not None:
        seeds.to_parquet(REPO_ROOT / cfg.ball_seeds, engine="pyarrow", index=False)
    for split in SPLITS:
        own = prelabels[prelabels["split"] == split]
        coco = coco_dict(frames_table[frames_table["split"] == split], own, cfg.label_names)
        path = REPO_ROOT / cfg.prelabels(split)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(coco, indent=1))
        print(f"wrote: {path} ({len(coco['images'])} frames, {len(coco['annotations'])} boxes)")
    (REPO_ROOT / cfg.checks).write_text(json.dumps(checks, indent=2))
    print(f"wrote: {REPO_ROOT / cfg.derived}")
    for pilot in cfg.pilots:
        boxes = prelabels
        if pilot.name in own_seeds:
            refs, balls = own_seeds[pilot.name]
            boxes = _ordered_prelabels(derived[derived["match"] == pilot.match], refs, balls, order)
        _write_pilot(cfg, pilot, frames_table, boxes)
    print(f"next: `bfcv eval {cfg.name}` writes the checks as a results table")
    return 0


def _ball_seeds(
    cfg: SoccerTrackLabelsConfig,
    root: Path,
    derived: pd.DataFrame,
    calibrations: Mapping[str, soccertrack_positions.FisheyeCalibration],
    gsr_of: Mapping[str, pd.DataFrame],
    sizes: Mapping[str, tuple[int, int]],
    checks: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Phase 2's ball seeds of every match (``SEED_COLUMNS``), empty without a ``ball``
    section. Adds to ``checks`` how far the same mapping puts the tied GSR players from
    their MOT feet, which is about how far a seed of a ball on the ground can be off."""
    columns = soccertrack_labels.SEED_COLUMNS
    if cfg.ball is None:
        return pd.DataFrame(columns=columns)
    parts = []
    for m in cfg.matches:
        cal = calibrations[m.name]
        own = derived[derived["match"] == m.name]
        ball = soccertrack_labels.load_ball(
            root / m.match_dir / cfg.ball.file.format(match=m.name, half=m.half)
        )
        found = soccertrack_labels.ball_seed_boxes(
            ball,
            own,
            partial(soccertrack_calibration.to_video, cal),
            cfg.ball,
            sizes[m.name],
        )
        names = {int(f): i for f, i in zip(own["frame_idx"], own["image"], strict=True)}
        parts.append(
            found.assign(
                split=m.split,
                match=m.name,
                image=found["frame_idx"].map(names),
                **{"class": "ball"},
            )[columns]
        )
        gsr = gsr_of[m.name].rename(columns={"frame": "frame_idx", "track_id": "gsr_track"})
        players = own.merge(
            gsr[["frame_idx", "gsr_track", "x_m", "y_m"]], on=["frame_idx", "gsr_track"]
        )
        px = soccertrack_calibration.to_video(cal, players[["x_m", "y_m"]].to_numpy(float))
        off = np.hypot(
            px[:, 0] - (players["x1_px"] + players["x2_px"]).to_numpy(float) / 2,
            px[:, 1] - players["y2_px"].to_numpy(float),
        )
        checks[m.name] |= {
            "ball_seeds": float(len(found)),
            "ball_seed_frames_share": float(len(found) / max(own["frame_idx"].nunique(), 1)),
            "seed_px_on_players_median": float(np.median(off)),
            "seed_px_on_players_p90": float(np.percentile(off, 90)),
        }
        print(
            f"  {m.name}: {len(found)} ball seeds; the same mapping puts GSR players "
            f"{np.median(off):.1f} px (median) from their MOT feet",
            flush=True,
        )
    return pd.concat(parts, ignore_index=True)


def _run_soccertrack_dataset(cfg: SoccerTrackDatasetConfig) -> int:
    """Round R3's dataset: the corrected pilot exports of a ``soccertrack_labels`` config,
    referees cleaned, cut into the detector's tiles in the layout a ``train:`` run reads,
    the valid frames also whole with their ignore regions, one checksum over all."""
    labels_path = REPO_ROOT / cfg.labels_config
    labels = SoccerTrackLabelsConfig.from_dict(
        labels_path.stem, yaml.safe_load(labels_path.read_text())
    )
    pilots = {p.name: p for p in labels.pilots}
    unknown = sorted(set(cfg.train + cfg.valid + cfg.test) - set(pilots))
    if unknown:
        print(f"bfcv run: {cfg.labels_config} has no pilot {unknown[0]}", file=sys.stderr)
        return 1
    every_seed = pd.read_parquet(REPO_ROOT / labels.prelabel_boxes)
    out = REPO_ROOT / cfg.out_dir
    frames_of: dict[str, pd.DataFrame] = {}
    boxes_of: dict[str, pd.DataFrame] = {}
    regions_of: dict[str, pd.DataFrame] = {}
    cleaning: dict[str, dict[str, int]] = {}
    for split, names in cfg.splits:
        frames_parts, box_parts, region_parts = [], [], []
        for name in names:
            folder = REPO_ROOT / labels.pilot_dir(pilots[name])
            # The pilot's own seeds where written (the test tasks have T2's), else the config's.
            own_seeds = folder / "prelabels.parquet"
            seeds = pd.read_parquet(own_seeds) if own_seeds.is_file() else every_seed
            seeds = seeds[seeds["class"] == "referee"]
            corrected = folder / "corrected.json"
            if not corrected.is_file():
                print(f"bfcv run: {corrected} is missing; export the task first", file=sys.stderr)
                return 1
            chosen = pd.read_parquet(folder / "frames.parquet")
            if set(chosen["split"]) != {split}:
                print(f"bfcv run: pilot {name} is not of the {split} split", file=sys.stderr)
                return 1
            try:
                found, notes = import_corrected(
                    json.loads(corrected.read_text()), chosen, labels.classes, labels.ignore_class
                )
            except (KeyError, ValueError) as e:
                print(f"bfcv run: {corrected}: {e}", file=sys.stderr)
                return 1
            for note in notes:
                print(f"  note ({name}): {note}")
            is_region = found["class"] == labels.ignore_class
            if split == "train" and is_region.any():
                print(f"bfcv run: pilot {name} is train and has ignore regions", file=sys.stderr)
                return 1
            kept, counts = soccertrack_dataset.clean_referees(
                found[~is_region],
                seeds[seeds["image"].isin(set(chosen["image"]))],
                cfg.referee_merge_iou,
                cfg.referee_inside_share,
                cfg.seed_tol_px,
            )
            cleaning[name] = counts
            print(
                f"  {name}: {len(chosen)} frames, {len(kept)} boxes, "
                f"{int(is_region.sum())} ignore regions; dropped {counts}",
                flush=True,
            )
            frames_parts.append(chosen)
            box_parts.append(kept)
            region_parts.append(found[is_region])
        frames_of[split] = pd.concat(frames_parts, ignore_index=True)
        boxes_of[split] = pd.concat(box_parts, ignore_index=True)
        regions_of[split] = pd.concat(region_parts, ignore_index=True)

    for sub in ("train", soccertrack_dataset.SCORED_SPLIT, "frames", "ignore"):
        if (out / sub).exists():
            shutil.rmtree(out / sub)
    tile_rows: list[dict[str, Any]] = []
    labels_sha: dict[str, str] = {}
    # A test set is scored on whole frames only: no tiles.
    tiled_splits = {} if cfg.test else frames_of
    for split, frames in tiled_splits.items():
        (out / split).mkdir(parents=True)
        by_image = {n: g for n, g in boxes_of[split].groupby("image", sort=False)}
        tiled: list[pd.DataFrame] = []
        rows: list[dict[str, Any]] = []
        for f in frames.itertuples(index=False):
            source = REPO_ROOT / labels.out_dir / f.split / f.image
            data = source.read_bytes()
            if hashlib.sha256(data).hexdigest() != f.sha256:
                print(f"bfcv run: {source} differs from its frame list", file=sys.stderr)
                return 1
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            own = by_image.get(f.image, pd.DataFrame(columns=BOX_COLUMNS))
            origins = soccertrack_dataset.distinct_origins(
                tile_origins(f.width_px, f.height_px, cfg.tile_px, cfg.overlap),
                cfg.tile_px,
                cfg.min_new,
            )
            for x0, y0 in origins:
                x0, y0 = int(x0), int(y0)
                name = soccertrack_dataset.tile_name(f.image, x0, y0)
                crop = image[y0 : y0 + cfg.tile_px, x0 : x0 + cfg.tile_px]
                ok, encoded = cv2.imencode(
                    ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality]
                )
                if not ok:
                    print(f"bfcv run: could not encode {name}", file=sys.stderr)
                    return 1
                (out / split / name).write_bytes(encoded.tobytes())
                rows.append(
                    {**f._asdict(), "image": name, "width_px": crop.shape[1],
                     "height_px": crop.shape[0],
                     "sha256": hashlib.sha256(encoded.tobytes()).hexdigest(),
                     "source": f.image, "tile_x": x0, "tile_y": y0}
                )  # fmt: skip
                part = soccertrack_dataset.tile_boxes(own, x0, y0, cfg.tile_px, cfg.min_visible)
                tiled.append(part.assign(image=name))
        tiles = pd.DataFrame(rows)
        tile_rows += rows
        coco = coco_dict(tiles, pd.concat(tiled, ignore_index=True), labels.classes)
        text = json.dumps(coco)
        (out / split / "_annotations.coco.json").write_text(text)
        labels_sha[split] = hashlib.sha256(text.encode()).hexdigest()
        print(f"  {split}: {len(tiles)} tiles, {len(coco['annotations'])} boxes", flush=True)

    scored = cfg.scored_split
    (REPO_ROOT / cfg.scored_frames).parent.mkdir(parents=True)
    (REPO_ROOT / cfg.ignore).parent.mkdir(parents=True)
    frames_of[scored].to_parquet(REPO_ROOT / cfg.scored_frames, index=False)
    whole = json.dumps(coco_dict(frames_of[scored], boxes_of[scored], labels.classes))
    regions = json.dumps(
        coco_dict(frames_of[scored], regions_of[scored], (str(labels.ignore_class),))
    )
    (REPO_ROOT / cfg.scored_labels).write_text(whole)
    (REPO_ROOT / cfg.ignore).write_text(regions)
    labels_sha[f"frames_{scored}"] = hashlib.sha256(whole.encode()).hexdigest()
    labels_sha["source_frames"] = frames_checksum(pd.concat(frames_of.values()))
    ignore_sha = {scored: hashlib.sha256(regions.encode()).hexdigest()}
    if cfg.test:
        frames_sha = frames_checksum(frames_of[scored])
    else:
        tiles_all = pd.DataFrame(tile_rows)
        tiles_all.to_parquet(REPO_ROOT / cfg.tiles, index=False)
        frames_sha = frames_checksum(tiles_all)
    checksum = dataset_checksum(frames_sha, labels_sha, ignore_sha)
    manifest = {
        "config": cfg.name,
        "labels_config": cfg.labels_config.as_posix(),
        "train": list(cfg.train),
        "valid": list(cfg.valid),
        **({"test": list(cfg.test)} if cfg.test else {}),
        "classes": list(labels.classes),
        "cleaning": cleaning,
        "frames_sha256": frames_sha,
        "labels_sha256": labels_sha,
        "ignore_sha256": ignore_sha,
        "dataset_sha256": checksum,
        "split_frozen": cfg.split_frozen,
    }
    (REPO_ROOT / cfg.manifest).write_text(json.dumps(manifest, indent=2))
    frozen = "" if cfg.split_frozen else " (split not frozen: no training run accepts it)"
    print(f"dataset {cfg.out_dir}  sha256 {checksum}{frozen}")
    return 0


def _seed_detectors(
    cfg: SeedDetectionConfig, weights: Path
) -> tuple[list[tuple[TiledDetector, dict[int, str]]], str]:
    """The tiled detectors of a seed run, each with its class id to name map, and a
    description. COCO: one detector for ``person`` and ``sports ball``. Fine-tuned
    (``class_names``): R3's two lines from one checkpoint, the person classes merged across
    at ``agnostic_nms_iou``, and the ball."""
    model = load_rfdetr(weights, cfg.device, cfg.resolution)
    if cfg.class_names is None:
        ids = {cid: i for i, cid in enumerate(soccertrack_seeds.COCO_CLASSES)}
        names = {i: soccertrack_seeds.COCO_CLASSES[cid] for cid, i in ids.items()}
        detector = RFDetrDetector(model, RFDetrConfig(tuple(names), cfg.score_floor, ids, None))
        return [(TiledDetector(detector, cfg.tiles), names)], "COCO person and ball"
    same = {i: i for i in cfg.class_names}
    people = tuple(i for i, n in cfg.class_names.items() if n != "ball")
    balls = tuple(i for i, n in cfg.class_names.items() if n == "ball")
    person = RFDetrDetector(
        model, RFDetrConfig(people, cfg.score_floor, same, cfg.agnostic_nms_iou)
    )
    ball = RFDetrDetector(model, RFDetrConfig(balls, cfg.score_floor, same, None))
    names = dict(cfg.class_names)
    return [
        (TiledDetector(person, cfg.tiles), names),
        (TiledDetector(ball, cfg.tiles), names),
    ], f"classes {sorted(set(names.values()))}, person merge {cfg.agnostic_nms_iou}"


def _run_soccertrack_seeds(cfg: SeedDetectionConfig) -> int:
    """Phase 2 detector seeds: an RF-DETR checkpoint on tiles of every labelled frame of a
    ``soccertrack_labels`` config (or of its ``matches``); its boxes from the score floor,
    one part per match (the run resumes), then one table."""
    out = REPO_ROOT / cfg.out_dir
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv run: output must not be under data/: {cfg.out_dir}", file=sys.stderr)
        return 1
    labels_path = REPO_ROOT / cfg.labels_config
    labels = SoccerTrackLabelsConfig.from_dict(
        labels_path.stem, yaml.safe_load(labels_path.read_text())
    )
    frames_path = REPO_ROOT / labels.frames
    if not frames_path.is_file():
        print(f"bfcv run: no frame list in {labels.out_dir}; run {labels.name} first",
              file=sys.stderr)  # fmt: skip
        return 1
    frames = pd.read_parquet(frames_path)
    if cfg.matches is not None:
        unknown = sorted(set(cfg.matches) - set(frames["match"].astype(str)))
        if unknown:
            print(f"bfcv run: matches {unknown} have no frames in {labels.name}", file=sys.stderr)
            return 1
        frames = frames[frames["match"].astype(str).isin(cfg.matches)]
    try:
        weights = resolve_rfdetr_weights(
            RFDetrWeights(file=cfg.weights, sha256=cfg.sha256),
            rfdetr_weights_root(REPO_ROOT / ".env"),
        )
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    set_deterministic(0)
    detectors, described = _seed_detectors(cfg, weights)
    print(f"config {cfg.name}  {len(frames)} frames of {labels.name}; {described}", flush=True)
    parts = []
    for match, own in frames.groupby("match", sort=False):
        part = REPO_ROOT / cfg.part(str(match))
        if part.is_file():
            done = pd.read_parquet(part)
            # Every frame has players, so a finished part names every frame of the match.
            if set(done["image"]) >= set(own["image"]):
                parts.append(done)
                print(f"  {match}: kept from {cfg.part(str(match))}", flush=True)
                continue
        start = time.perf_counter()
        rows = []
        for f in own.itertuples(index=False):
            image = cv2.imread(str(REPO_ROOT / labels.out_dir / f.split / f.image))
            if image is None:
                print(f"bfcv run: cannot read {f.image}", file=sys.stderr)
                return 1
            for tiled, names in detectors:
                dets = tiled.detect(image, int(f.frame_idx))
                rows.append(
                    soccertrack_seeds.detection_rows(
                        f.split, str(match), f.image, int(f.frame_idx), dets.bbox_xyxy_px,
                        dets.score, dets.class_id, names,
                    )
                )  # fmt: skip
        done = pd.concat(rows, ignore_index=True)
        part.parent.mkdir(parents=True, exist_ok=True)
        done.to_parquet(part, engine="pyarrow", index=False)
        parts.append(done)
        seconds = time.perf_counter() - start
        counts = done["class"].value_counts().to_dict()
        print(f"  {match}: {len(own)} frames in {seconds:.0f} s, {counts}", flush=True)
    table = pd.concat(parts, ignore_index=True)[soccertrack_seeds.DETECTION_COLUMNS]
    table.to_parquet(REPO_ROOT / cfg.detections, engine="pyarrow", index=False)
    print(f"wrote: {cfg.detections} ({len(table)} boxes)")
    return 0


def _detector_seeds(
    cfg: SoccerTrackLabelsConfig,
    derived: pd.DataFrame,
    seeds: pd.DataFrame,
    calibrations: Mapping[str, soccertrack_positions.FisheyeCalibration],
    checks: dict[str, dict[str, float]],
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Phase 2's detector seeds: referee boxes from the persons of a ``soccertrack_seeds``
    run that no MOT box covers on or beside the pitch, and the ball seeds moved onto a
    detected ball near them. Adds per match the referee seeds per frame and the share of
    ball seeds moved to ``checks``. None if the detections are missing or incomplete."""
    rule = cfg.detector_seeds
    assert rule is not None
    path = REPO_ROOT / rule.detections
    if not path.is_file():
        print(f"bfcv run: {rule.detections} is missing; run its soccertrack_seeds config "
              "first (group rfdetr)", file=sys.stderr)  # fmt: skip
        return None
    found = pd.read_parquet(path)
    missing = sorted(set(derived["image"]) - set(found["image"]))
    if missing:
        print(f"bfcv run: {len(missing)} frames have no detections in {rule.detections}, "
              f"first {missing[0]}", file=sys.stderr)  # fmt: skip
        return None
    referees, moved_parts = [], []
    for m in cfg.matches:
        own = found[found["match"] == m.name]
        mot = derived[derived["match"] == m.name]
        refs = soccertrack_seeds.referee_seeds(
            own[own["class"] == rule.referee_class], mot, calibrations[m.name].to_pitch, rule
        )
        referees.append(refs)
        ball_seeds = seeds[seeds["match"] == m.name]
        moved, n = soccertrack_seeds.moved_ball_seeds(ball_seeds, own[own["class"] == "ball"], rule)
        moved_parts.append(moved)
        frames = max(mot["image"].nunique(), 1)
        checks[m.name] |= {
            "referee_seeds": float(len(refs)),
            "referee_seeds_per_frame": float(len(refs) / frames),
            "ball_seeds_moved_share": float(n / max(len(ball_seeds), 1)),
        }
        print(
            f"  {m.name}: {len(refs) / frames:.2f} referee seeds per frame, "
            f"{n} of {len(ball_seeds)} ball seeds moved onto a detected ball",
            flush=True,
        )
    return pd.concat(referees, ignore_index=True), pd.concat(moved_parts, ignore_index=True)


def _ordered_prelabels(
    derived: pd.DataFrame, referees: pd.DataFrame, seeds: pd.DataFrame, order: Mapping[str, int]
) -> pd.DataFrame:
    """Pre-labels in frame list order: the persons of each frame, its referee seeds, then
    its ball seed (``BOX_COLUMNS`` and a score of 1)."""
    boxes = pd.concat(
        [derived[BOX_COLUMNS], referees[BOX_COLUMNS], seeds[BOX_COLUMNS]], ignore_index=True
    )
    boxes = boxes.assign(_o=boxes["image"].map(order)).sort_values("_o", kind="stable")
    return boxes.drop(columns="_o").reset_index(drop=True).assign(score=1.0)


def _pilot_seeds(
    pilot: soccertrack_labels.Pilot,
    derived: pd.DataFrame,
    dataset_seeds: pd.DataFrame,
    calibrations: Mapping[str, soccertrack_positions.FisheyeCalibration],
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """A pilot's own detector seeds on its match: referee seeds from the boxes of its
    rule's ``referee_class`` and the dataset's ball seeds moved onto its detected balls.
    None if its table is missing or lacks a frame of the match."""
    rule = pilot.detector_seeds
    assert rule is not None
    path = REPO_ROOT / rule.detections
    if not path.is_file():
        print(f"bfcv run: {pilot.name}: {rule.detections} is missing; run its "
              "soccertrack_seeds config first (group rfdetr)", file=sys.stderr)  # fmt: skip
        return None
    found = pd.read_parquet(path)
    found = found[found["match"].astype(str) == pilot.match]
    mot = derived[derived["match"] == pilot.match]
    missing = sorted(set(mot["image"]) - set(found["image"]))
    if missing:
        print(f"bfcv run: {pilot.name}: {len(missing)} frames of {pilot.match} have no "
              f"detections in {rule.detections}, first {missing[0]}", file=sys.stderr)  # fmt: skip
        return None
    refs = soccertrack_seeds.referee_seeds(
        found[found["class"] == rule.referee_class],
        mot,
        calibrations[pilot.match].to_pitch,
        rule,
    )
    balls = dataset_seeds[dataset_seeds["match"] == pilot.match]
    moved, n = soccertrack_seeds.moved_ball_seeds(balls, found[found["class"] == "ball"], rule)
    frames = max(mot["image"].nunique(), 1)
    print(
        f"  {pilot.name}: own seeds from {rule.detections}: {len(refs) / frames:.2f} referee "
        f"seeds per frame, {n} of {len(balls)} ball seeds moved onto a detected ball",
        flush=True,
    )
    return refs, moved


def _team_feature_rows(cfg: TeamFeatureConfig) -> tuple[pd.DataFrame, dict[str, Path]] | str:
    """Step 8's boxes: the MOT boxes with GSR's roles and sides of the train and report
    matches, plus the pilots' referees cleaned as for R3's dataset, and each frame's image.
    Returns an error message instead when an input is missing or wrong."""
    from bfcv import team_feature as tf

    labels_path = REPO_ROOT / cfg.labels_config
    labels = SoccerTrackLabelsConfig.from_dict(
        labels_path.stem, yaml.safe_load(labels_path.read_text())
    )
    data_path = REPO_ROOT / cfg.dataset_config
    dataset = SoccerTrackDatasetConfig.from_dict(
        data_path.stem, yaml.safe_load(data_path.read_text())
    )
    for path in (labels.derived, labels.frames, labels.prelabel_boxes):
        if not (REPO_ROOT / path).is_file():
            return f"missing input: {path}"
    derived = pd.read_parquet(REPO_ROOT / labels.derived)
    frames = pd.read_parquet(REPO_ROOT / labels.frames)
    split_of = {m.name: m.split for m in labels.matches}
    for m in cfg.train_matches:
        if split_of.get(m) != "train":
            return f"train match {m} is not of the train split of {labels.name}"
    for m in cfg.report_matches:
        if split_of.get(m) != "valid":
            return f"report match {m} is not of the valid split of {labels.name}"
    pilots = {p.name: p for p in labels.pilots}
    every_seed = pd.read_parquet(REPO_ROOT / labels.prelabel_boxes)
    refs = []
    for name in cfg.referee_pilots:
        if name not in pilots:
            return f"{cfg.labels_config} has no pilot {name}"
        folder = REPO_ROOT / labels.pilot_dir(pilots[name])
        chosen = pd.read_parquet(folder / "frames.parquet")
        if set(chosen["split"]) != {"train"}:
            return f"pilot {name} is not of the train split"
        own_seeds = folder / "prelabels.parquet"
        seeds = pd.read_parquet(own_seeds) if own_seeds.is_file() else every_seed
        seeds = seeds[(seeds["class"] == "referee") & seeds["image"].isin(set(chosen["image"]))]
        found, _ = import_corrected(
            json.loads((folder / "corrected.json").read_text()),
            chosen,
            labels.classes,
            labels.ignore_class,
        )
        kept, _ = soccertrack_dataset.clean_referees(
            found[found["class"] != labels.ignore_class],
            seeds,
            dataset.referee_merge_iou,
            dataset.referee_inside_share,
            dataset.seed_tol_px,
        )
        refs.append(kept[kept["class"] == "referee"][["image", *tf.COORDS]])
    rows = tf.label_rows(
        derived, pd.concat(refs, ignore_index=True), cfg.train_matches + cfg.report_matches
    )
    rows.insert(0, "row", np.arange(len(rows)))
    images = {
        str(r.image): REPO_ROOT / labels.out_dir / str(r.split) / str(r.image)
        for r in frames.itertuples()
    }
    return rows, images


def _run_team_feature(cfg: TeamFeatureConfig) -> int:
    """Step 8: the crops once, one model per held-out train match and one on all of them,
    the held-out and report matches' features; resumes over finished models."""
    import torch

    from bfcv import team_feature as tf

    if cfg.train.device == "mps" and not torch.backends.mps.is_available():
        print("bfcv run: device mps is not available", file=sys.stderr)
        return 1
    out = REPO_ROOT / cfg.out_dir
    settings = cfg.settings()
    manifest = REPO_ROOT / cfg.manifest
    old = json.loads(manifest.read_text()) if manifest.is_file() else None
    if old is not None and old["settings"] != settings:
        print(f"bfcv run: {cfg.out_dir} holds another run's crops; use another out_dir",
              file=sys.stderr)  # fmt: skip
        return 1
    if old is None:
        got = _team_feature_rows(cfg)
        if isinstance(got, str):
            print(f"bfcv run: {got}", file=sys.stderr)
            return 1
        rows, images = got
        team_path = REPO_ROOT / cfg.stage_a.team_config
        band = HsvKMeansConfig.from_dict(yaml.safe_load(team_path.read_text())["team"]).crop
        start = time.monotonic()
        crops, hsv = tf.cut_crops(images, rows, cfg, band)
        rows[["hsv_h", "hsv_s", "hsv_v"]] = hsv
        out.mkdir(parents=True, exist_ok=True)
        np.save(REPO_ROOT / cfg.crops, crops)
        rows.to_parquet(REPO_ROOT / cfg.crop_table, index=False)
        checksum = hashlib.sha256(
            (tf.sha256_file(REPO_ROOT / cfg.crops) + tf.sha256_file(REPO_ROOT / cfg.crop_table))
            .encode()
        ).hexdigest()  # fmt: skip
        counts = rows.groupby(["match", "group"]).size()
        manifest.write_text(json.dumps({
            "settings": settings,
            "crop_checksum": checksum,
            "counts": {f"{m}/{g}": int(n) for (m, g), n in counts.items()},
        }, indent=2))  # fmt: skip
        print(f"crops: {len(rows)} boxes of {rows['image'].nunique()} frames in "
              f"{time.monotonic() - start:.0f} s; checksum {checksum[:12]}")  # fmt: skip
        old = json.loads(manifest.read_text())
    checksum = old["crop_checksum"]
    crops = np.load(REPO_ROOT / cfg.crops)
    rows = pd.read_parquet(REPO_ROOT / cfg.crop_table)
    rows["match"] = rows["match"].astype(str)
    revision = git_revision(REPO_ROOT)

    def fit(train: Sequence[str], label: str) -> tf.TeamFeatureNet:
        part = rows[rows["match"].isin(set(train))]
        print(f"  {label}: {len(part)} boxes of {part['image'].nunique()} frames", flush=True)
        start = time.monotonic()
        net = tf.train_model(crops[part.index.to_numpy()], part, cfg)
        print(f"  {label}: trained in {time.monotonic() - start:.0f} s", flush=True)
        return net

    def write_features(net: tf.TeamFeatureNet, match: str) -> None:
        pos = rows.index[rows["match"] == match].to_numpy()
        path = REPO_ROOT / cfg.features(match)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, tf.embed(net, crops[pos], cfg))

    for m in cfg.train_matches:
        if (REPO_ROOT / cfg.features(m)).is_file():
            print(f"  fold {m}: done before, kept")
            continue
        net = fit([t for t in cfg.train_matches if t != m], f"fold {m}")
        weights = REPO_ROOT / cfg.fold_weights(m)
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), weights)
        write_features(net, m)
    card_path = REPO_ROOT / cfg.card
    if card_path.is_file() and all(
        (REPO_ROOT / cfg.features(m)).is_file() for m in cfg.report_matches
    ):
        print(f"  final: done before, kept ({cfg.weights})")
        return 0
    net = fit(cfg.train_matches, "final")
    weights = REPO_ROOT / cfg.weights
    weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), weights)
    card_path.write_text(json.dumps({
        "config": cfg.name,
        "commit": revision.commit,
        "dirty": revision.dirty,
        "crop_checksum": checksum,
        "sha256": tf.sha256_file(weights),
        "trained_on": list(cfg.train_matches),
        "settings": settings,
        "tau": None,
    }, indent=2))  # fmt: skip
    for m in cfg.report_matches:
        write_features(net, m)
    print(f"wrote: {cfg.weights} and {cfg.card}")
    return 0


def _eval_team_feature(cfg: TeamFeatureConfig) -> int:
    """Step 8, stage A: the feature alone on MOT boxes, per held-out train match against
    step 3d's torso HSV mean, the goalkeeper threshold from the folds, the gate, and the
    report matches with the final model. Writes the threshold into the model's card."""
    # NumPy on Apple's Accelerate warns in matmul on finite input (the features are
    # checked below); those floating point warnings are silenced for this eval only.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return _stage_a(cfg)


def _stage_a(cfg: TeamFeatureConfig) -> int:
    from bfcv import team_feature as tf

    manifest = REPO_ROOT / cfg.manifest
    card_path = REPO_ROOT / cfg.card
    needed = [cfg.manifest, cfg.crop_table, cfg.card]
    needed += [cfg.features(m) for m in cfg.train_matches + cfg.report_matches]
    missing = [p for p in needed if not (REPO_ROOT / p).is_file()]
    if missing:
        print(f"bfcv eval: missing input: {missing[0]}; run the config first", file=sys.stderr)
        return 1
    card = json.loads(card_path.read_text())
    crops_sum = json.loads(manifest.read_text())["crop_checksum"]
    if card["crop_checksum"] != crops_sum or card["settings"] != cfg.settings():
        print("bfcv eval: the model card does not match the crops or the config", file=sys.stderr)
        return 1
    if tf.sha256_file(REPO_ROOT / cfg.weights) != card["sha256"]:
        print(f"bfcv eval: {cfg.weights} does not match its card", file=sys.stderr)
        return 1
    rows = pd.read_parquet(REPO_ROOT / cfg.crop_table)
    rows["match"] = rows["match"].astype(str)
    labels_path = REPO_ROOT / cfg.labels_config
    labels = SoccerTrackLabelsConfig.from_dict(
        labels_path.stem, yaml.safe_load(labels_path.read_text())
    )
    try:
        root = video_root(REPO_ROOT / ".env")
    except RuntimeError as e:
        print(f"bfcv eval: {e}", file=sys.stderr)
        return 1
    team_path = REPO_ROOT / cfg.stage_a.team_config
    kmeans = HsvKMeansConfig.from_dict(yaml.safe_load(team_path.read_text())["team"]).kmeans
    sa = cfg.stage_a
    by_name = {m.name: m for m in labels.matches}
    tracks: dict[str, tuple[tf.Tracks, tf.Tracks]] = {}
    for m in cfg.train_matches + cfg.report_matches:
        lm = by_name[m]
        folder = root / lm.match_dir
        arm = soccertrack_positions.calibration_arms(
            folder / lm.intrinsics,
            folder / lm.homography,
            folder / sa.keypoints.format(match=m),
            sa.smoothing,
        )["keypoints"]
        own = rows[rows["match"] == m].reset_index(drop=True)
        feet = np.c_[(own["x1_px"] + own["x2_px"]) / 2, own["y2_px"]].astype(float)
        own["x_m"] = arm(feet)[:, 0]
        learned = np.load(REPO_ROOT / cfg.features(m))
        if learned.shape[0] != len(own) or not np.isfinite(learned).all():
            print(f"bfcv eval: {cfg.features(m)} does not fit the crop table", file=sys.stderr)
            return 1
        hsv = own[["hsv_h", "hsv_s", "hsv_v"]].to_numpy(float)
        tracks[m] = (
            tf.window_tracks(own, learned, sa.window_frames, unit=True),
            tf.window_tracks(own, hsv, sa.window_frames, unit=False),
        )
    taus = sa.taus
    curves = [tf.f1_curve(tracks[m][0], kmeans, taus, sa.thirds_m) for m in cfg.train_matches]
    tau = tf.choose_tau(curves, taus)
    out: list[dict[str, Any]] = [
        {"check": "tau", "variant": "folds", "metric": "tau", "value": tau},
        {"check": "tau", "variant": "folds", "metric": "mean_f1",
         "value": float(np.mean(np.vstack(curves), axis=0).max())},
    ]  # fmt: skip
    for m in cfg.train_matches + cfg.report_matches:
        out += tf.stage_a_rows(m, *tracks[m], kmeans, tau, sa.thirds_m)
    out += tf.gate_rows(out, cfg.train_matches)
    revision = git_revision(REPO_ROOT)
    df = results_table(out, cfg.name, revision)
    written = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    card["tau"] = tau
    card["tau_from"] = f"bfcv eval {cfg.name} at {revision.commit[:12]}"
    card_path.write_text(json.dumps(card, indent=2))
    wide = df[df["check"] == "stage_a"].pivot(index="metric", columns="variant", values="value")
    with pd.option_context("display.width", 200):
        print(wide[list(cfg.train_matches + cfg.report_matches)].to_string(
            float_format=lambda v: f"{v:.3f}"))  # fmt: skip
    gate = df[df["check"] == "gate"].set_index("metric")["value"]
    print(f"tau {tau:.2f} (mean goalkeeper F1 over the folds "
          f"{float(np.mean(np.vstack(curves), axis=0).max()):.3f})")  # fmt: skip
    verdict = "met" if gate["met"] else "NOT met"
    print(
        f"gate: field purity {gate['learned_field_purity']:.3f} vs HSV "
        f"{gate['hsv_field_purity']:.3f}; goalkeeper AUC "
        f"{gate['learned_goalkeeper_auc']:.3f} vs HSV {gate['hsv_goalkeeper_auc']:.3f}: {verdict}"
    )
    print(f"wrote: {written}; tau written to {cfg.card}")
    return 0


def _review_arm(cfg: TeamReviewConfig, root: Path) -> Any:
    """Video pixels to pitch metres for a ``team_review`` run: a club's camera from the
    marks the analyst clicked for the venue (roadmap B5), else the dataset's keypoints."""
    match = root / cfg.match_dir
    if cfg.marks is not None:
        clicks = pd.read_csv(REPO_ROOT / cfg.marks.clicks)
        means = soccertrack_calibration.mark_means(clicks)
        start_cal = soccertrack_positions.load_released(
            root / cfg.marks.start_intrinsics, root / cfg.marks.start_homography
        )
        print(f"  calibration: {len(means)} clicked marks", flush=True)
        return soccertrack_calibration.marks_fit(
            start_cal, means[["x_m", "y_m"]].to_numpy(float),
            means[["x_px", "y_px"]].to_numpy(float), cfg.marks.refit, cfg.marks.smoothing,
        )  # fmt: skip
    assert cfg.intrinsics and cfg.homography and cfg.keypoints
    return soccertrack_positions.calibration_arms(
        match / cfg.intrinsics, match / cfg.homography, match / cfg.keypoints, cfg.smoothing
    )["keypoints"]


def _run_team_review(cfg: TeamReviewConfig) -> int:
    """Step 9: pre-labels and frames for every set piece of the match."""
    from bfcv import soccertrack_demo
    from bfcv import team_feature as tf
    from bfcv import team_review as tr

    try:
        root = video_root(REPO_ROOT / ".env")
        match = root / cfg.match_dir
    except RuntimeError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    out = REPO_ROOT / cfg.out_dir
    if (REPO_ROOT / cfg.prelabels).is_file():
        print(f"bfcv run: {cfg.prelabels} exists; the pre-labels are written once", file=sys.stderr)
        return 1
    arm = _review_arm(cfg, root)
    bas = json.loads((match / cfg.events).read_text()) if cfg.events else None
    eight = json.loads((match / cfg.corners_file).read_text()) if cfg.corners_file else None
    tf_cfg, net = _keeper_feature_model(cfg.keepers, cfg.device)
    team = load_config(REPO_ROOT / cfg.team_config).team
    if not isinstance(team, HsvKMeansConfig):
        print(f"bfcv run: {cfg.team_config} needs an hsv_kmeans team section", file=sys.stderr)
        return 1
    kmeans = replace(team.kmeans, n_clusters=2)
    detectors = _panorama_detectors(cfg.pipeline_config, cfg.device, cfg.tiles, None)
    if detectors is None:
        return 1
    _, tiled = detectors
    backend = load_config(REPO_ROOT / cfg.pipeline_config).detector
    assert backend is not None
    tracker = ByteTrackTracker(tiled, replace(backend.tracker, frame_rate=cfg.by_track.frame_rate))
    (out / "frames").mkdir(parents=True, exist_ok=True)
    parts, listed = [], []
    sides: dict[str, str] = {}  # step 9b: the team the vote puts in the left goal
    side_source: dict[str, dict[str, Any]] = {}  # per half: which vote set it
    start = time.perf_counter()
    attacks: dict[tuple[str, str], str] = {}
    for half in cfg.halves:
        if half.gsr is not None:
            labels = json.loads((match / half.gsr).read_text())
            last = soccertrack_positions.gsr_frame_count(labels)
            del labels
        else:
            last = probe(match / half.video).n_frames
        if cfg.kicks is not None:
            fps = probe(match / half.video).fps
            kicked = tr.read_kicks(REPO_ROOT / cfg.kicks, half.name, fps, cfg.kinds)
            pieces = [sp for sp, _ in kicked]
            attacks |= {(half.name, sp.set_piece): a for sp, a in kicked}
        else:
            ball = None
            if isinstance(cfg.corners(half), soccertrack_demo.BallCorners):
                assert half.ball is not None
                ball = soccertrack_labels.load_ball(match / half.ball)
            pieces = soccertrack_demo.set_pieces(bas, eight, half.name, cfg.kinds,
                                                 cfg.corners(half), 25.0, ball)  # fmt: skip
        if not pieces:
            continue
        windows = {sp.frame: cfg.by_track.frames(sp.frame, last) for sp in pieces}
        needed = sorted({w for ws in windows.values() for w in ws})
        pending = sorted(windows)
        buffer: dict[int, Any] = {}
        samples: dict[int, list[np.ndarray]] = {}
        event_rows: dict[int, tuple[Tracks, np.ndarray]] = {}
        next_uid = 0
        for frame, image in soccertrack.iter_frames(match / half.video, needed):
            buffer[frame] = image
            while pending and windows[pending[0]][-1] <= frame:
                f = pending.pop(0)
                tracker.reset()
                tracked = [(w, tracker.update(buffer[w], w)) for w in windows[f]]
                own, rows, uids, next_uid = soccertrack_positions.window_samples(
                    tracked, buffer, team.crop, cfg.player_class, f, next_uid
                )
                samples |= own
                event_rows[f] = (rows, uids)
                cv2.imwrite(str(REPO_ROOT / cfg.frame_image(half.name, f)), buffer[f],
                            [cv2.IMWRITE_JPEG_QUALITY, 95])  # fmt: skip
                keep_from = windows[pending[0]][0] if pending else frame + 1
                for w in [w for w in buffer if w < keep_from]:
                    del buffer[w]
        _, label_map = fit_global_kmeans(samples, kmeans)
        # Per box on the event frames: the learned feature, its team centres over the
        # half's event frames, the goalkeeper per frame and goal.
        table, crops = [], []
        for sp in pieces:
            rows, uids = event_rows[sp.frame]
            d = rows.detections
            image = cv2.imread(str(REPO_ROOT / cfg.frame_image(half.name, sp.frame)))
            feet = np.c_[(d.bbox_xyxy_px[:, 0] + d.bbox_xyxy_px[:, 2]) / 2, d.bbox_xyxy_px[:, 3]]
            xy = arm(feet) if len(feet) else np.zeros((0, 2))
            for k in range(len(d)):
                if int(d.class_id[k]) not in (cfg.player_class, cfg.referee_class):
                    continue
                table.append({
                    "half": half.name, "set_piece": sp.set_piece, "kind": sp.kind,
                    "frame": sp.frame, "box": k, "x1_px": d.bbox_xyxy_px[k, 0],
                    "y1_px": d.bbox_xyxy_px[k, 1], "x2_px": d.bbox_xyxy_px[k, 2],
                    "y2_px": d.bbox_xyxy_px[k, 3], "score": float(d.score[k]),
                    "class_id": int(d.class_id[k]), "x_m": float(xy[k, 0]),
                    "y_m": float(xy[k, 1]), "team": label_map.get(int(uids[k]), -1),
                })  # fmt: skip
                if int(d.class_id[k]) == cfg.player_class:
                    crops.append(tf.context_crop(image, d.bbox_xyxy_px[k], tf_cfg.crop_hw,
                                                 tf_cfg.context))  # fmt: skip
        t = pd.DataFrame(table)
        players = (t["class_id"] == cfg.player_class).to_numpy()
        off = ~soccertrack_positions.on_pitch(t["x_m"].to_numpy(), t["y_m"].to_numpy(),
                                              cfg.pitch_margin_m)  # fmt: skip
        score = np.full(len(t), -np.inf)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            z = tf.embed(net, np.stack(crops), tf_cfg).astype(np.float64)
            on = ~off[players]
            centres, _ = tf.team_fit(z[on], kmeans, cosine=True)
            score[np.flatnonzero(players)] = tf.outlier_scores(z, centres, cosine=True)
        score[off] = -np.inf  # a box off the pitch is no goalkeeper candidate
        goal = tr.box_keepers(t["frame"].to_numpy(), t["x_m"].to_numpy(), score,
                              cfg.keepers.tau, cfg.keepers.thirds_m)  # fmt: skip
        goal[~players] = -1
        outfield = t[players & ~off & (goal < 0)][["frame", "kind", "x_m", "y_m", "team"]]
        defender, side_source[half.name] = tr.half_defender(outfield, cfg.side_from_takers_m)
        t["label"] = tr.prelabel(t["team"].to_numpy(), goal, defender, t["class_id"].to_numpy(),
                                 off, cfg.player_class, cfg.referee_class,
                                 role_only=cfg.label_set == "role")  # fmt: skip
        sides[half.name] = "A" if defender.get(0, 0) == 0 else "B"
        parts.append(t[tr.PRELABEL_COLUMNS])
        listed += [
            {"half": half.name, **asdict(sp)}
            | ({"attacks": attacks[half.name, sp.set_piece]} if cfg.kicks else {})
            for sp in pieces
        ]
        print(f"  {half.name}: {len(pieces)} set pieces, {len(t)} boxes, "
              f"labels {t['label'].value_counts().to_dict()}", flush=True)  # fmt: skip
    if not parts:
        print("bfcv run: no set piece in the match", file=sys.stderr)
        return 1
    pd.concat(parts, ignore_index=True).to_parquet(REPO_ROOT / cfg.prelabels, index=False)
    if cfg.label_set == "role":
        (REPO_ROOT / cfg.sides).write_text(json.dumps(sides, indent=1))
    revision = git_revision(REPO_ROOT)
    (out / "run.json").write_text(json.dumps({
        "config": cfg.name, "commit": revision.commit, "dirty": revision.dirty,
        "set_pieces": listed, "sides": side_source,
        "seconds": round(time.perf_counter() - start, 1),
    }, indent=2))  # fmt: skip
    print(f"wrote: {cfg.prelabels} and frames/ ({len(listed)} set pieces); "
          f"check them with `bfcv teams {cfg.name}`")  # fmt: skip
    return 0


def _teams(config: str) -> int:
    """Step 9: the owner checks the teams at every set piece, timed."""
    from bfcv import team_review as tr

    path = _config_path("teams", config)
    if path is None:
        return 1
    raw = yaml.safe_load(path.read_text())
    if "team_review" not in raw:
        print(f"bfcv teams: {config} is not a team_review config", file=sys.stderr)
        return 1
    cfg = TeamReviewConfig.from_dict(path.stem, raw)
    if not (REPO_ROOT / cfg.prelabels).is_file():
        print(f"bfcv teams: run `bfcv run {config}` first", file=sys.stderr)
        return 1
    clicks = REPO_ROOT / cfg.clicks
    left = None
    if cfg.label_set == "role":
        left = json.loads((REPO_ROOT / cfg.sides).read_text())
    prelabels = pd.read_parquet(REPO_ROOT / cfg.prelabels)
    session = tr.ReviewSession.start(prelabels, tr.load_session_file(clicks), cfg.labels, left)
    at = cfg.display.corner_focus
    focus = {} if at is None else tr.corner_focus(prelabels, *at)
    done = sum(s.confirmed for s in session.states.values())
    print(f"{cfg.match}: {done} of {len(session.frames)} set-piece frames confirmed so far")
    finished = tr.run_review_window(
        session,
        lambda half, frame: cv2.imread(str(REPO_ROOT / cfg.frame_image(half, frame))),
        cfg.display,
        lambda s: tr.save_session_file(clicks, s),
        cfg.match,
        focus,
    )
    done = sum(s.confirmed for s in session.states.values())
    print(f"{cfg.match}: {done} of {len(session.frames)} confirmed -> {cfg.clicks}"
          + ("" if finished else " (quit; run again to go on)"))  # fmt: skip
    return 0


def _eval_team_review(cfg: TeamReviewConfig) -> int:
    """Step 9: the pre-labels and the checked labels against GSR, the time, the rule."""
    from bfcv import team_review as tr

    for p in (cfg.prelabels, cfg.clicks):
        if not (REPO_ROOT / p).is_file():
            print(f"bfcv eval: missing input: {p}", file=sys.stderr)
            return 1
    saved = json.loads((REPO_ROOT / cfg.clicks).read_text())
    if not all(v["confirmed"] for v in saved["frames"].values()):
        print("bfcv eval: not every set-piece frame is confirmed yet", file=sys.stderr)
        return 1
    try:
        match = video_root(REPO_ROOT / ".env") / cfg.match_dir
    except RuntimeError as e:
        print(f"bfcv eval: {e}", file=sys.stderr)
        return 1
    pre = pd.read_parquet(REPO_ROOT / cfg.prelabels)
    gsr_parts = []
    for half in cfg.halves:
        frames = pre.loc[pre["half"] == half.name, "frame"].unique()
        if len(frames):
            labels = json.loads((match / half.gsr).read_text())
            gsr_parts.append(soccertrack_positions.gsr_positions(
                labels, half.name, frames, ("player", "goalkeeper")))  # fmt: skip
            del labels
    gsr = pd.concat(gsr_parts, ignore_index=True)
    pc = load_config(REPO_ROOT / cfg.pipeline_config).pitch_control
    grid = PitchGrid.build(pc.grid_nx, pc.grid_ny)
    margin = cfg.pitch_margin_m
    roles = gsr[["half", "frame", "track_id", "role"]]
    rows: list[dict[str, Any]] = []
    checked = tr.checked_labels(saved)
    left_pre = left_checked = None
    if cfg.label_set == "role":
        left_pre = json.loads((REPO_ROOT / cfg.sides).read_text())
        left_checked = {**left_pre, **saved.get("left", {})}
    variants = {
        "prelabels": tr.labelled_feet(pre, {}, left_pre),
        "checked": tr.labelled_feet(pre, checked, left_checked),
    }
    for variant, feet in variants.items():
        pairs = soccertrack_positions.position_pairs(feet, gsr, cfg.max_match_m, margin)
        names = soccertrack_positions.name_teams(pairs, "swap")
        with_role = pairs.merge(roles, on=["half", "frame", "track_id"], how="left")
        rows.append({"check": "teams", "variant": variant, "metric": "purity",
                     "value": soccertrack_positions.team_purity(pairs, names)})  # fmt: skip
        for role in ("player", "goalkeeper"):
            rows.append({"check": "teams", "variant": variant, "metric": f"purity_{role}",
                         "value": soccertrack_positions.team_purity(
                             with_role[with_role["role"] == role], names)})  # fmt: skip
        control = soccertrack_positions.pitch_control_rows(feet, gsr, names, grid, pc, margin)
        rows += [r for r in soccertrack_positions.team_score_rows({variant: np.nan},
                                                                   {variant: control})
                 if r["check"] == "pitch_control"]  # fmt: skip
        if variant == "checked":
            by_gsr = soccertrack_positions.gsr_teams(feet, pairs)
            sides = {(str(h), i): s for h in gsr["half"].unique()
                     for i, s in enumerate(soccertrack_positions.SIDES)}  # fmt: skip
            ref = soccertrack_positions.pitch_control_rows(by_gsr, gsr, sides, grid, pc, margin)
            rows += [r for r in soccertrack_positions.team_score_rows({"gsr_teams": np.nan},
                                                                       {"gsr_teams": ref})
                     if r["check"] == "pitch_control"]  # fmt: skip
            missed = int((pairs["kind"] == "missed").sum())
            rows += [
                {"check": "boxes", "variant": "checked", "metric": "gsr_players",
                 "value": float(len(gsr))},
                {"check": "boxes", "variant": "checked", "metric": "gsr_players_no_box_3m",
                 "value": float(missed)},
            ]  # fmt: skip
    rows += tr.time_rows(saved)
    if cfg.match_by == "image":
        # Step 9b: labels against GSR's image boxes, foot to foot; the pitch rows above
        # are reported beside them.
        image_gsr = []
        for half in cfg.halves:
            frames = pre.loc[pre["half"] == half.name, "frame"].unique()
            if len(frames):
                labels = json.loads((match / half.gsr).read_text())
                image_gsr.append(tr.gsr_image_feet(labels, half.name, list(frames)))
                del labels
        image_gsr_all = pd.concat(image_gsr, ignore_index=True)
        for variant, (given, left) in {
            "prelabels": ({}, left_pre), "checked": (checked, left_checked),
        }.items():  # fmt: skip
            boxes = tr.with_labels(pre, given, left)
            pairs = tr.image_pairs(boxes, image_gsr_all, cfg.image_max_px)
            if cfg.image_align == "frame_median":
                raw_rows = tr.image_score_rows(pairs, variant)
                rows += [r | {"check": "image_raw"} for r in raw_rows]
                aligned = tr.align_gsr(boxes, image_gsr_all)
                pairs = tr.image_pairs(boxes, aligned, cfg.image_max_px)
            rows += tr.image_score_rows(pairs, variant)
        rows += tr.image_pass_rows(rows, cfg.pass_rule)
    else:
        rows += tr.pass_rows(rows, cfg.pass_rule)
    revision = git_revision(REPO_ROOT)
    df = results_table(rows, cfg.name, revision)
    written = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}")
    wide = df.pivot(index=["check", "metric"], columns="variant", values="value")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(wide.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"results: {written}")
    return 0


def _eval_goalkeeper_rule(cfg: GoalkeeperRuleConfig) -> int:
    """Step 6b: per match, the goalkeeper boxes of a seed run with and without the rule,
    against the MOT boxes with GSR's goalkeeper role, and the bound on the judged matches."""
    from bfcv import goalkeeper_rule

    labels_path = REPO_ROOT / cfg.labels_config
    labels = SoccerTrackLabelsConfig.from_dict(
        labels_path.stem, yaml.safe_load(labels_path.read_text())
    )
    for path in (labels.derived, cfg.detections):
        if not (REPO_ROOT / path).is_file():
            print(f"bfcv eval: missing input: {path}", file=sys.stderr)
            return 1
    derived = pd.read_parquet(REPO_ROOT / labels.derived)
    found = pd.read_parquet(REPO_ROOT / cfg.detections)
    missing = sorted(set(derived["image"]) - set(found["image"]))
    if missing:
        print(f"bfcv eval: {len(missing)} labelled frames have no detections in "
              f"{cfg.detections}, first {missing[0]}", file=sys.stderr)  # fmt: skip
        return 1
    try:
        root = video_root(REPO_ROOT / ".env")
    except RuntimeError as e:
        print(f"bfcv eval: {e}", file=sys.stderr)
        return 1
    unknown = sorted(set(cfg.judged) - {m.name for m in labels.matches})
    if unknown:
        print(f"bfcv eval: judged matches {unknown} are not in {labels.name}", file=sys.stderr)
        return 1
    rows: list[dict[str, Any]] = []
    for m in labels.matches:
        folder = root / m.match_dir
        arms = soccertrack_positions.calibration_arms(
            folder / m.intrinsics,
            folder / m.homography,
            folder / cfg.keypoints.format(match=m.name),
            cfg.smoothing,
        )
        truth = derived[derived["match"] == m.name]
        own = found[found["match"].astype(str) == m.name]
        picked = goalkeeper_rule.keepers(own, arms["keypoints"], cfg)
        rows += goalkeeper_rule.match_rows(m.name, truth, picked, cfg)
    rows += goalkeeper_rule.bound_rows(rows, cfg)
    revision = git_revision(REPO_ROOT)
    df = results_table(rows, cfg.name, revision)
    written = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    wide = df[df["check"] == "goalkeeper"].pivot(index="metric", columns="variant", values="value")
    with pd.option_context("display.width", 200):
        print(wide.to_string(float_format=lambda v: f"{v:.3f}"))
    bound = df[df["check"] == "bound"].set_index("variant")["value"]
    print(
        f"bound (recall >= {cfg.recall_min}, precision >= {cfg.precision_min} with the rule): "
        + ", ".join(f"{k} {'met' if v else 'not met'}" for k, v in bound.items())
    )
    print(f"wrote: {written}")
    return 0


def _write_pilot(
    cfg: SoccerTrackLabelsConfig,
    pilot: soccertrack_labels.Pilot,
    frames: pd.DataFrame,
    prelabels: pd.DataFrame,
) -> None:
    """A phase 2 pilot: its frames copied to ``<name>/images/`` for the upload, and their
    pre-labels as one COCO file and as a table (what ``eval`` counts the corrections
    against)."""
    chosen = soccertrack_labels.pilot_frames(frames, pilot)
    folder = REPO_ROOT / cfg.pilot_dir(pilot)
    images = folder / "images"
    images.mkdir(parents=True, exist_ok=True)
    for f in chosen.itertuples(index=False):
        shutil.copyfile(REPO_ROOT / cfg.out_dir / f.split / f.image, images / f.image)
    own = prelabels[prelabels["image"].isin(set(chosen["image"]))]
    coco = coco_dict(chosen, own, cfg.label_names)
    (folder / "prelabels.json").write_text(json.dumps(coco, indent=1))
    own.to_parquet(folder / "prelabels.parquet", engine="pyarrow", index=False)
    chosen.to_parquet(folder / "frames.parquet", engine="pyarrow", index=False)
    print(
        f"wrote: {folder} ({len(chosen)} frames of {pilot.match}, "
        f"{len(coco['annotations'])} boxes); export the corrected pilot to "
        f"{cfg.pilot_dir(pilot) / 'corrected.json'}"
    )


def _run_panorama_demo(cfg: PanoramaDemoConfig) -> int:
    """D1 (Project 1 plan): for every set piece of one SoccerTrack v2 half, the top view
    with the taking side's Pitch Control on GSR's positions and teams (``topview/``, to
    send), the same under the panorama cut to the attacked half (``live/``, to show live
    only), a table of the set pieces and a page over the top views."""
    sd = soccertrack_demo
    out = REPO_ROOT / cfg.out_dir
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv run: output must not be under data/: {cfg.out_dir}", file=sys.stderr)
        return 1
    try:
        match = video_root(REPO_ROOT / ".env") / cfg.match_dir
    except RuntimeError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    video = match / cfg.video
    info = probe(video)
    fps = info.fps
    print(f"config {cfg.name}  match {cfg.match}, {cfg.half} half", flush=True)
    bas = json.loads((match / cfg.events).read_text())
    eight = None if cfg.corners is None else json.loads((match / cfg.corners.file).read_text())
    try:
        if "corner" in cfg.kinds:
            assert cfg.corners is not None and eight is not None
            n = sd.check_corner_clock(bas, eight, cfg.half, cfg.corners, fps)
            print(f"  corner clock: {n} of {n} 8-class free kicks meet a 12-class one", flush=True)
        pieces = sd.set_pieces(bas, eight, cfg.half, cfg.kinds, cfg.corners, fps)
    except ValueError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    if not pieces:
        print(f"bfcv run: no set piece of {cfg.kinds} in the {cfg.half} half", file=sys.stderr)
        return 1
    if cfg.still is not None and cfg.still.set_piece not in {sp.set_piece for sp in pieces}:
        print(f"bfcv run: still: no set piece {cfg.still.set_piece!r} in this run", file=sys.stderr)
        return 1
    last = {
        sp.set_piece: min(sp.frame + int(round(cfg.window_s * fps)), info.n_frames) for sp in pieces
    }
    span = cfg.velocity_span
    needed = {f for sp in pieces for f in range(sp.frame - span, last[sp.set_piece] + span + 1)}
    print(f"  {len(pieces)} set pieces; reading GSR {cfg.gsr}", flush=True)
    objects = sd.gsr_objects(json.loads((match / cfg.gsr).read_text()), needed)
    objects = sd.with_velocity(objects, span, fps)
    try:
        defended = sd.defended_goals(objects)
    except ValueError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    by_frame = {int(f): g for f, g in objects.groupby("frame")}
    ball = soccertrack_labels.load_ball(match / cfg.ball).set_index("frame_idx")
    cal = soccertrack_positions.load_released(match / cfg.intrinsics, match / cfg.homography)
    grid = PitchGrid.build(cfg.pitch_control.grid_nx, cfg.pitch_control.grid_ny)
    goal = {sp.set_piece: sd.attacked_goal(sp.team, defended) for sp in pieces}
    crops = {
        sp.set_piece: sd.panorama_crop(cal, goal[sp.set_piece], (info.width_px, info.height_px))
        for sp in pieces
    }
    ball_x = {
        sp.set_piece: float(ball.loc[sp.frame, "ball_x_m"]) if sp.frame in ball.index else np.nan
        for sp in pieces
    }
    third = {k: sd.in_attacking_third(ball_x[k], goal[k]) for k in goal}
    ball_xy_m = ball[["ball_x_m", "ball_y_m"]]
    kick_xy = {
        sp.set_piece: tuple(ball_xy_m.loc[sp.frame]) if sp.frame in ball.index else None
        for sp in pieces
    }
    shapes = {
        sp.set_piece: sd.kick_shape(
            by_frame.get(sp.frame, objects.iloc[:0]), sp.team, goal[sp.set_piece],
            cfg.marked_within_m,
        )
        for sp in pieces
    }  # fmt: skip
    for sp in pieces:
        where = "in the attacking third" if third[sp.set_piece] else "not in the attacking third"
        print(
            f"  {sp.set_piece}: frame {sp.frame} ({sd.game_time(sp.frame, fps)}), {sp.team} "
            f"attacks the {goal[sp.set_piece]} goal, ball {where}; {sp.source}",
            flush=True,
        )

    empty = objects.iloc[:0]
    writers: dict[str, cv2.VideoWriter] = {}
    shares: dict[str, list[float]] = {sp.set_piece: [] for sp in pieces}
    control_rows = []
    near = {sp.set_piece for sp in pieces if third[sp.set_piece]}
    clip_crops = {
        sp.set_piece: _demo_clip_crop(
            by_frame.get(sp.frame, empty), goal[sp.set_piece],
            (info.width_px, info.height_px), crops[sp.set_piece],
        )
        for sp in pieces
        if sp.set_piece in near
    }  # fmt: skip
    frames = sorted({f for sp in pieces for f in range(sp.frame, last[sp.set_piece] + 1)})
    for frame, image in soccertrack.iter_frames(video, frames):
        here = by_frame.get(frame, empty)
        for sp in pieces:
            key = sp.set_piece
            if not sp.frame <= frame <= last[key]:
                continue
            surface = sd.frame_surface(here, sp.team, grid, cfg.pitch_control)
            share = sd.box_share(surface, grid, goal[key])
            shares[key].append(share)
            control_rows.append((key, frame, share))
            if key not in near:
                continue
            # B8: the plain match video around the attacked third, at its own resolution
            crop = clip_crops[key]
            pano = sd.draw_panorama(image, empty, None, crop, crop[2] - crop[0])
            if key not in writers:
                path = out / "clips" / f"{key}.mp4"
                writers[key] = sd.open_writer(path, fps, (pano.shape[1], pano.shape[0]))
            writers[key].write(pano)
            if frame == last[key]:
                writers.pop(key).release()
                print(f"  {key}: {frame - sp.frame + 1} frames written", flush=True)
    for w in writers.values():
        w.release()

    rows = []
    for sp in pieces:
        rows.append(
            {
                "set_piece": sp.set_piece,
                "kind": sp.kind,
                "frame": sp.frame,
                "end_frame": last[sp.set_piece],
                "game_time": sd.game_time(sp.frame, fps),
                "team": sp.team,
                "source": sp.source,
                "attacked_goal": goal[sp.set_piece],
                "ball_x_kick_m": ball_x[sp.set_piece],
                "attacking_third": third[sp.set_piece],
                **sd.summary(shares[sp.set_piece]),
                **asdict(shapes[sp.set_piece]),
            }
        )
    table = pd.DataFrame(rows, columns=sd.SET_PIECE_COLUMNS)
    table.to_csv(out / "set_pieces.csv", index=False)
    pd.DataFrame(control_rows, columns=["set_piece", "frame", "box_share"]).to_parquet(
        out / "control.parquet", engine="pyarrow", index=False
    )
    if cfg.still is not None:
        _write_still(cfg, cfg.still, pieces, by_frame, kick_xy, goal, shapes, fps, out)
    doc = _demo_doc(cfg, pieces, by_frame, ball_xy_m, goal, third, shapes, shares, last, fps)
    _write_demo_page(doc, out)
    revision = git_revision(REPO_ROOT)
    sd.write_json(
        out / "run.json",
        {"config": cfg.name, "commit": revision.commit, "dirty": revision.dirty,
         "defended_goals": defended, "fps": fps},
    )  # fmt: skip
    print(f"wrote: {out / 'index.html'} (the clip and the top view per set piece)")
    return 0


def _demo_clip_crop(
    kick: pd.DataFrame,
    goal: str,
    size: tuple[int, int],
    half_crop: tuple[int, int, int, int],
    depth_m: float = 30.0,
    margin_px: int = 60,
) -> tuple[int, int, int, int]:
    """B8: the clip's part of the video, ``(x1, y1, x2, y2)`` with even sides: 16:9
    around the image boxes of the players within ``depth_m`` of the attacked goal line at
    the kick (``pilot_report.clip_box``); ``half_crop`` when nobody stands there."""
    from bfcv import pilot_report as pr

    x = kick["x_m"].to_numpy(float)
    near = x <= depth_m if goal == "left" else x >= soccertrack_demo.PITCH_M[0] - depth_m
    if near.sum() == 0:
        return half_crop
    boxes = kick.loc[near, ["x1_px", "y1_px", "x2_px", "y2_px"]].to_numpy(float)
    x1, y1, x2, y2 = pr.clip_box(boxes, size, margin_px)
    return x1, y1, x2 - (x2 - x1) % 2, y2 - (y2 - y1) % 2


def _demo_side_objects(frame_objects: pd.DataFrame, taking_side: str) -> pd.DataFrame:
    """GSR objects of one frame as ``pilot_report.analyse_kick`` reads them (``side``
    ATTACK for the taking side), with their ``track_id``."""
    from bfcv import pilot_report as pr

    side = np.where(frame_objects["side"].to_numpy() == taking_side, pr.ATTACK, pr.DEFENCE)
    return pd.DataFrame(
        {
            "track_id": frame_objects["track_id"].to_numpy(),
            "role": frame_objects["role"].to_numpy(),
            "side": side,
            "x_m": frame_objects["x_m"].to_numpy(float),
            "y_m": frame_objects["y_m"].to_numpy(float),
        }
    )


def _demo_doc(
    cfg: PanoramaDemoConfig,
    pieces: Sequence[soccertrack_demo.SetPiece],
    by_frame: Mapping[int, pd.DataFrame],
    ball_xy_m: pd.DataFrame,
    goal: Mapping[str, str],
    third: Mapping[str, bool],
    shapes: Mapping[str, soccertrack_demo.KickShape],
    shares: Mapping[str, Sequence[float]],
    last: Mapping[str, int],
    fps: float,
) -> Any:
    """B8: the demo page's document. Team A is GSR's left side of the half, team B its
    right side; each set piece near the box gets its tracks (one marker per GSR track),
    their positions every ``anim_every`` frames, the bands every ``bands_every``."""
    from bfcv import pilot_report as pr
    from bfcv.render import demo as rd
    from bfcv.render.topview import BoxScene, Marker, scene_from_analysis

    sd = soccertrack_demo
    team_of = {"left": "A", "right": "B"}
    empty = next(iter(by_frame.values())).iloc[:0] if by_frame else pd.DataFrame()
    near, deep = [], []
    for sp in pieces:
        key, g = sp.set_piece, goal[sp.set_piece]
        when = f"{cfg.half} half {sd.game_time(sp.frame, fps)}"
        taking = team_of.get(sp.team, "A")
        if not third[key]:
            deep.append((when, sd.KIND_NAMES[sp.kind], taking))
            continue
        window = range(sp.frame, last[key] + 1)
        anim = list(window[:: cfg.anim_every])
        ids, positions = rd.track_positions(by_frame, anim, g)
        info = {}
        for f in window:
            for t, role, side in by_frame.get(f, empty)[["track_id", "role", "side"]].itertuples(
                index=False
            ):
                info.setdefault(int(t), (str(role), str(side)))

        def analyse(f: int, g: str = g, team: str = sp.team) -> tuple[Any, pd.DataFrame]:
            o = _demo_side_objects(by_frame.get(f, empty), team)
            a = pr.analyse_kick(o.drop(columns="track_id"), g, cfg.pitch_control,
                                cfg.band_grid_m, cfg.band_levels, cfg.marked_within_m)  # fmt: skip
            return a, o

        kick, kick_objects = analyse(sp.frame)
        index = {t: i for i, t in enumerate(ids)}
        kick_ids = kick_objects["track_id"].astype(int).tolist()
        marks = tuple(
            (index[kick_ids[a]], index[kick_ids[b]])
            for a, b in kick.marks
            if kick_ids[a] in index and kick_ids[b] in index
        )
        first_seen = [next((row[i] for row in positions if row[i] is not None), (0.0, 0.0))
                      for i in range(len(ids))]  # fmt: skip
        markers = tuple(
            Marker(
                float(first_seen[i][0]),
                float(first_seen[i][1]),
                team_of.get(info[t][1], "A"),
                info[t][1] == sp.team,
                info[t][0] == "goalkeeper",
            )  # fmt: skip
            for i, t in enumerate(ids)
        )
        if positions:
            markers = tuple(
                Marker(p[0], p[1], m.team, m.attacking, m.keeper) if p is not None else m
                for m, p in zip(markers, positions[0], strict=True)
            )
        balls = []
        for f in anim:
            xy = ball_xy_m.loc[f].to_numpy(float) if f in ball_xy_m.index else None
            ok = xy is not None and np.isfinite(xy).all()
            balls.append(tuple(float(v) for v in sd.to_still(xy, g)[0]) if ok else None)
        band_frames = tuple(
            scene_from_analysis(analyse(f)[0], taking).bands for f in window[:: cfg.bands_every]
        )
        scene = BoxScene(
            markers, scene_from_analysis(kick, taking).bands, marks, balls[0] if balls else None
        )
        near.append(
            rd.DemoSetPiece(
                key=key,
                heading=f"{sd.KIND_NAMES[sp.kind]}, {when}",
                taking=taking,
                clip=f"clips/{key}.mp4",
                fps=fps / cfg.anim_every,
                scene=scene,
                positions=positions,
                ball=tuple(balls),
                bands_fps=fps / cfg.bands_every,
                band_frames=band_frames,
                curve_t_s=tuple((f - sp.frame) / fps for f in window),
                curve=tuple(float(v) for v in shares[key]),
                stats=rd.stats_lines(shapes[key], float(shares[key][0]), cfg.marked_within_m),
            )
        )
    n_near = len(near)
    return rd.DemoDoc(
        title=f"Set pieces, {cfg.half} half",
        eyebrow=f"SoccerTrack v2, match {cfg.match}",
        intro=(
            "Each set piece near the box: the match video and the top view of the box, in "
            f"step, for {cfg.window_s:g} s from the kick, with the share of the box the "
            "attacking side reaches first."
        ),
        note=(
            f"{sd.FRAMING} {sd.MODEL_NOTE} Team A is the side that defends the left goal in "
            "this half, team B the other. Counts are outfield players in the penalty box and "
            "six-yard box at the kick; the defensive line is the second-to-last defender's "
            f"distance from the goal line; an attacker is marked with an outfield defender "
            f"within {cfg.marked_within_m:g} m. Box control is {sd.NOT_VALIDATED}: not checked "
            "against outcomes, and no set piece is rated good or bad."
        ),
        attribution=cfg.attribution,
        team_names={"A": "Team A", "B": "Team B"},
        key_figures=(
            (str(len(pieces)), "Set pieces"),
            (str(n_near), "Near the box"),
            (str(sum(sp.kind == "corner" for sp in pieces)), "Corners"),
            (str(sum(sp.kind == "free_kick" for sp in pieces)), "Free kicks"),
        ),
        near=tuple(near),
        deep=tuple(deep),
    )


def _write_demo_page(doc: Any, out: Path) -> None:
    """B8: ``demo_doc.json`` and ``index.html`` (dark)."""
    from bfcv.render.demo import demo_html, doc_to_json
    from bfcv.render.theme import DARK

    soccertrack_demo.write_json(out / "demo_doc.json", doc_to_json(doc))
    (out / "index.html").write_text(demo_html(doc, DARK))


def _write_still(
    cfg: PanoramaDemoConfig,
    still: StillConfig,
    pieces: Sequence[soccertrack_demo.SetPiece],
    by_frame: Mapping[int, pd.DataFrame],
    kick_xy: Mapping[str, tuple[float, float] | None],
    goal: Mapping[str, str],
    shapes: Mapping[str, soccertrack_demo.KickShape],
    fps: float,
    out: Path,
) -> None:
    """D1's website still (P1 plan, D1, owner 2026-11-29): ``still/<set_piece>.json``,
    the frontend draws it."""
    sd = soccertrack_demo
    sp = next((p for p in pieces if p.set_piece == still.set_piece), None)
    if sp is None:
        raise ValueError(f"panorama_demo.still: no set piece {still.set_piece!r} in this run")
    here = by_frame.get(sp.frame)
    if here is None:
        raise ValueError(f"panorama_demo.still: no GSR objects on frame {sp.frame}")
    scene = sd.still_scene(
        still, sp, here, kick_xy[sp.set_piece], goal[sp.set_piece], shapes[sp.set_piece],
        cfg.pitch_control, cfg.match, cfg.half, sd.game_time(sp.frame, fps),
    )  # fmt: skip
    revision = git_revision(REPO_ROOT)
    scene["source"] = {"config": cfg.name, "commit": revision.commit, "dirty": revision.dirty}
    scene["attribution"] = cfg.attribution
    (out / "still").mkdir(parents=True, exist_ok=True)
    sd.write_json(out / "still" / f"{sp.set_piece}.json", scene)
    print(f"  still: {out / 'still' / f'{sp.set_piece}.json'}", flush=True)


class _Replay:
    """``Detector`` over boxes found before: the rows of one frame from a cache."""

    def __init__(self, rows: Mapping[int, pd.DataFrame]) -> None:
        self._rows = rows

    def detect(self, image: np.ndarray, frame_idx: int) -> Detections:
        g = self._rows.get(frame_idx)
        n = 0 if g is None else len(g)
        return Detections(
            frame_idx=np.full(n, frame_idx, dtype=np.int64),
            bbox_xyxy_px=np.zeros((0, 4))
            if g is None
            else g[["x1_px", "y1_px", "x2_px", "y2_px"]].to_numpy(float),
            score=np.zeros(0) if g is None else g["score"].to_numpy(float),
            class_id=np.zeros(0, dtype=np.int64) if g is None else g["class_id"].to_numpy(),
        )


def _tracklet_windows(cfg: TrackletsConfig, match: Path) -> tuple[dict[str, dict], float]:
    """Per window (``<half>_<set piece>``): half, kick frame, taking side and the frames
    run; and the video's frame rate."""
    fps = probe(match / cfg.halves[0][1]).fps
    bas = json.loads((match / cfg.events).read_text())
    windows: dict[str, dict] = {}
    for half, video, _ in cfg.halves:
        last = probe(match / video).n_frames
        for sp in soccertrack_demo.set_pieces(bas, None, half, ("free_kick",), None, fps):
            lo = max(1, sp.frame - int(round(cfg.before_s * fps)))
            hi = min(last, sp.frame + int(round(cfg.after_s * fps)))
            windows[f"{half}_{sp.set_piece}"] = {
                "half": half, "kick": sp.frame, "team": sp.team,
                "frames": list(range(lo, hi + 1, cfg.every)),
            }  # fmt: skip
    return windows, fps


def _run_tracklets(cfg: TrackletsConfig) -> int:
    """Roadmap B2: the set-piece windows of a match run through T2 on tiles (cached,
    resumable per half), ByteTrack per window, feet to the pitch by the keypoints arm."""
    out = REPO_ROOT / cfg.out_dir
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv run: output must not be under data/: {cfg.out_dir}", file=sys.stderr)
        return 1
    try:
        match = video_root(REPO_ROOT / ".env") / cfg.match_dir
    except RuntimeError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    windows, fps = _tracklet_windows(cfg, match)
    (REPO_ROOT / cfg.windows).write_text(json.dumps({"fps": fps, "windows": windows}, indent=1))
    print(f"config {cfg.name}  {len(windows)} free-kick windows", flush=True)
    path = REPO_ROOT / cfg.detections
    done = pd.read_parquet(path) if path.is_file() else None
    halves_done = set() if done is None else set(done["half"])
    todo = [h for h in cfg.halves if h[0] not in halves_done]
    if todo:
        detectors = _panorama_detectors(cfg.pipeline_config, cfg.device, cfg.tiles)
        if detectors is None:
            return 1
        _, tiled = detectors
        parts = [] if done is None else [done]
        for half, video, _ in todo:
            frames = sorted({f for w in windows.values() if w["half"] == half for f in w["frames"]})
            start = time.perf_counter()
            rows = []
            for frame, image in soccertrack.iter_frames(match / video, frames):
                found = tiled.detect(image, frame)
                keep = found.class_id == cfg.player_class
                for box, score in zip(found.bbox_xyxy_px[keep], found.score[keep], strict=True):
                    rows.append((half, frame, float(score), cfg.player_class, *map(float, box)))
            part = pd.DataFrame(
                rows,
                columns=["half", "frame", "score", "class_id", "x1_px", "y1_px", "x2_px", "y2_px"],
            )
            parts.append(part)
            pd.concat(parts, ignore_index=True).to_parquet(path, index=False)
            print(
                f"  {half}: {len(frames)} frames, {len(part)} boxes in "
                f"{time.perf_counter() - start:.0f} s",
                flush=True,
            )
        done = pd.concat(parts, ignore_index=True)
    assert done is not None
    c = cfg.calibration
    to_pitch = soccertrack_positions.calibration_arms(
        match / c["intrinsics"], match / c["homography"], match / c["keypoints"],
        float(c["smoothing"]),
    )["keypoints"]  # fmt: skip
    tracks = []
    for name, w in windows.items():
        boxes = done[(done["half"] == w["half"]) & done["frame"].isin(w["frames"])]
        replay = _Replay({int(f): g for f, g in boxes.groupby("frame")})
        tracker = ByteTrackTracker(replay, cfg.bytetrack)  # type: ignore[arg-type]
        blank = np.zeros((1, 1, 3), dtype=np.uint8)
        for frame in w["frames"]:
            t = tracker.update(blank, frame)
            if not len(t.detections):
                continue
            b = t.detections.bbox_xyxy_px
            feet = np.column_stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]])
            xy = to_pitch(feet)
            tracks.append(
                pd.DataFrame(
                    {
                        "window": name, "frame": frame, "track_id": t.track_id,
                        "score": t.detections.score, "x1_px": b[:, 0], "y1_px": b[:, 1],
                        "x2_px": b[:, 2], "y2_px": b[:, 3], "x_m": xy[:, 0], "y_m": xy[:, 1],
                    }
                )
            )  # fmt: skip
    table = pd.concat(tracks, ignore_index=True)[tracklets.TRACK_COLUMNS]
    table.to_parquet(out / "tracks.parquet", index=False)
    print(
        f"wrote: {cfg.out_dir / 'tracks.parquet'} ({table['track_id'].ge(0).sum()} tracked boxes)"
    )
    return 0


def _eval_tracklets(cfg: TrackletsConfig) -> int:
    """Roadmap B2: ByteTrack's tracks, the linked ones and the linked ones with gaps
    filled, against GSR's players per window: coverage and own ids per player (S4), over
    the pitch and in the penalty boxes."""
    tracks_path = REPO_ROOT / cfg.out_dir / "tracks.parquet"
    if not tracks_path.is_file():
        print(
            f"bfcv eval: no tracks in {cfg.out_dir}; `bfcv run {cfg.name}` first", file=sys.stderr
        )
        return 1
    try:
        match = video_root(REPO_ROOT / ".env") / cfg.match_dir
    except RuntimeError as e:
        print(f"bfcv eval: {e}", file=sys.stderr)
        return 1
    meta = json.loads((REPO_ROOT / cfg.windows).read_text())
    fps, windows = float(meta["fps"]), meta["windows"]
    tracks = pd.read_parquet(tracks_path)
    gsr_parts = []
    for half, _, gsr_file in cfg.halves:
        names = [n for n, w in windows.items() if w["half"] == half]
        frames = {f for n in names for f in windows[n]["frames"]}
        objects = soccertrack_demo.gsr_objects(json.loads((match / gsr_file).read_text()), frames)
        for n in names:
            o = objects[objects["frame"].isin(windows[n]["frames"])]
            gsr_parts.append(o.assign(window=n))
    gsr = pd.concat(gsr_parts, ignore_index=True)
    gsr = gsr[gsr["x_m"].between(0, 105) & gsr["y_m"].between(0, 68)]
    box = ((gsr["x_m"] <= 16.5) | (gsr["x_m"] >= 88.5)) & gsr["y_m"].between(13.84, 54.16)
    gsr = gsr.assign(in_box=box.to_numpy())
    frames = {n: w["frames"] for n, w in windows.items()}
    rows = []
    for variant, own in tracklets.variants(tracks, frames, fps, cfg.association).items():
        matches = tracklets.frame_matches(own, gsr, cfg.max_match_m)
        for area, m in (("pitch", matches), ("box", matches[matches["in_box"]])):
            summ = tracklets.summary(tracklets.score_rows(m))
            for metric, value in summ.items():
                rows.append({"check": "tracklets", "variant": f"{variant}/{area}",
                             "metric": metric, "value": value})  # fmt: skip
    revision = git_revision(REPO_ROOT)
    df = results_table(rows, cfg.name, revision)
    written = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    table = df.pivot_table(index="variant", columns="metric", values="value")
    print(f"config {cfg.name}  {len(windows)} windows, GSR players within {cfg.max_match_m:g} m")
    print(table.round(3).to_string())
    print(f"results: {written}")
    return 0


def _pilot_after_kick(
    cfg: PilotReportConfig,
    review: TeamReviewConfig,
    videos: Mapping[str, Path],
    fps: float,
    near_rows: Sequence[Mapping[str, Any]],
    checked: Mapping[tuple[str, str], tuple[pd.DataFrame, str, str]],
    cache: Path,
) -> dict[tuple[str, str], Any]:
    """Roadmap B5, second step: each set piece near the box from its kick to
    ``after_kick.seconds`` later, T2 on tiles (cached per set piece), ByteTrack, roadmap
    B2's linking, feet to the pitch by the review's calibration, and the team checked at
    the kick carried along each track."""
    from bfcv import pilot_report as pr

    ak = cfg.after_kick
    assert ak is not None
    cache.mkdir(parents=True, exist_ok=True)
    span = int(round(ak.seconds * fps))
    planned = {
        (r["half"], r["set_piece"]): list(range(r["frame"], r["frame"] + span + 1, ak.every))
        for r in near_rows
    }
    detections: dict[tuple[str, str], pd.DataFrame] = {}
    for key in planned:
        path = cache / f"{key[0]}_{key[1]}.parquet"
        if path.is_file():
            detections[key] = pd.read_parquet(path)
    todo = [k for k in planned if k not in detections]
    if todo:
        detectors = _panorama_detectors(review.pipeline_config, review.device, review.tiles, None)
        if detectors is None:
            raise RuntimeError("no detector for the seconds after the kick")
        _, tiled = detectors
        for half, video in videos.items():
            mine = {k: set(planned[k]) for k in todo if k[0] == half}
            if not mine:
                continue
            got: dict[tuple[str, str], list] = {k: [] for k in mine}
            start = time.perf_counter()
            for frame, image in soccertrack.iter_frames(video, sorted(set().union(*mine.values()))):
                found = tiled.detect(image, frame)
                keep = found.class_id == review.player_class
                boxes = found.bbox_xyxy_px[keep]
                scores = found.score[keep]
                for k, fs in mine.items():
                    if frame in fs:
                        got[k] += [(frame, float(sc), review.player_class, *map(float, b))
                                   for b, sc in zip(boxes, scores, strict=True)]  # fmt: skip
            for k, rows in got.items():
                df = pd.DataFrame(
                    rows, columns=["frame", "score", "class_id", "x1_px", "y1_px", "x2_px", "y2_px"]
                )
                df.to_parquet(cache / f"{k[0]}_{k[1]}.parquet", index=False)
                detections[k] = df
            print(f"  after the kick, {half}: {len(mine)} set pieces in "
                  f"{time.perf_counter() - start:.0f} s", flush=True)  # fmt: skip
    root = video_root(REPO_ROOT / ".env")
    arm = _review_arm(review, root)
    blank = np.zeros((1, 1, 3), dtype=np.uint8)
    out: dict[tuple[str, str], Any] = {}
    for r in near_rows:
        key = (r["half"], r["set_piece"])
        det = detections[key]
        tracker = ByteTrackTracker(
            _Replay({int(f): g for f, g in det.groupby("frame")}),  # type: ignore[arg-type]
            ak.bytetrack,
        )
        parts = []
        for frame in planned[key]:
            t = tracker.update(blank, frame)
            if not len(t.detections):
                continue
            b = t.detections.bbox_xyxy_px
            xy = arm(np.column_stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]]))
            parts.append(pd.DataFrame({
                "window": "w", "frame": frame, "track_id": t.track_id,
                "x1_px": b[:, 0], "y1_px": b[:, 1], "x2_px": b[:, 2], "y2_px": b[:, 3],
                "x_m": xy[:, 0], "y_m": xy[:, 1],
            }))  # fmt: skip
        tracks = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        players, taking, goal = checked[key]
        if tracks.empty:
            out[key] = pr.after_kick(
                pr.window_objects(pd.DataFrame(columns=["frame", "player", "x_m", "y_m"]), {},
                                  taking),
                goal, r["frame"], fps, cfg.pitch_control, ak, cfg.display_grid_m, cfg.levels,
                cfg.marked_within_m, 0.0,
            )  # fmt: skip
            continue
        linked = tracklets.associate(tracks, fps, ak.association)
        tracks = tracks[tracks["track_id"].isin(list(linked))]
        tracks = tracks.assign(player=tracks["track_id"].map(linked))
        teams = pr.carry_teams(tracks[tracks["frame"] == r["frame"]], players, ak.min_iou)
        share = len(teams) / max(len(players), 1)
        objects = pr.window_objects(tracks, teams, taking)
        a = pr.after_kick(objects, goal, r["frame"], fps, cfg.pitch_control, ak,
                          cfg.display_grid_m, cfg.levels, cfg.marked_within_m, share)  # fmt: skip
        a.curve.to_csv(cache / f"{key[0]}_{key[1]}_curve.csv", index=False)
        out[key] = a
    return out


def _pilot_report_doc(
    title: str,
    subtitle: str,
    note: str,
    table: pd.DataFrame,
    analyses: Mapping[tuple[str, str], Any],
    after: Mapping[tuple[str, str], Any],
    frames: Mapping[tuple[str, str], np.ndarray],
    boxes: Mapping[tuple[str, str], np.ndarray],
    out: Path,
    margin_px: int,
) -> Any:
    """B8: the report document; each kick frame (RGB) is cut to its checked boxes
    (``pilot_report.clip_box``) and saved as ``stills/<half>_<set_piece>.jpg`` under
    ``out``."""
    from bfcv import pilot_report as pr
    from bfcv.render.report import build_report_doc

    stills = {}
    for key, image in frames.items():
        if key not in boxes or not len(boxes[key]):
            continue
        h, w = image.shape[:2]
        x1, y1, x2, y2 = pr.clip_box(boxes[key], (w, h), margin_px)
        # the video's own pixels, never scaled up: the page scales it, sharp on any screen
        crop = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_RGB2BGR)
        rel = f"stills/{key[0]}_{key[1]}.jpg"
        (out / "stills").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, 94])
        stills[key] = rel
    return build_report_doc(title, subtitle, note, table, analyses, after, stills)


def _attacked_end_boxes(players: pd.DataFrame, goal: str, depth_m: float = 30.0) -> np.ndarray:
    """B8: the image boxes (pixels) of the checked players whose feet lie within
    ``depth_m`` of the attacked goal line, for the still; all of them when fewer than two
    do."""
    team = players[players["team"] >= 0]
    x = team["x_m"].to_numpy(float)
    near = x <= depth_m if goal == "left" else x >= soccertrack_demo.PITCH_M[0] - depth_m
    chosen = team[near] if near.sum() >= 2 else team
    return chosen[["x1_px", "y1_px", "x2_px", "y2_px"]].to_numpy(float)


def _write_report_html(doc: Any, out: Path) -> int:
    """B8: ``report_doc.json``, ``report.html`` (dark) and ``report_print.html`` (light);
    returns the number of pages."""
    from bfcv.render.report import doc_to_json, report_html
    from bfcv.render.theme import DARK, LIGHT

    soccertrack_demo.write_json(out / "report_doc.json", doc_to_json(doc))
    dark = report_html(doc, DARK, base=out)
    (out / "report.html").write_text(dark)
    (out / "report_print.html").write_text(report_html(doc, LIGHT, base=out))
    return dark.count('<section class="page')


def _print_report_pdf(out: Path, chrome: Path | None) -> str:
    """B8: ``report_print.html`` printed to ``report.pdf``; the line that says so."""
    from bfcv.render.pdf import print_pdf

    if print_pdf(out / "report_print.html", out / "report.pdf", chrome):
        return "report.pdf"
    return "no report.pdf (PDF skipped: no Chrome found or it failed; set CHROME_BIN)"


def _render_report_files(out: Path, chrome: Path | None) -> int:
    """B8, ``bfcv render``: the report redrawn from ``report_doc.json`` without the
    pipeline."""
    from bfcv.render.report import doc_from_json

    path = out / "report_doc.json"
    if not path.is_file():
        print(f"bfcv render: no {path}; `bfcv run` the config first", file=sys.stderr)
        return 1
    pages = _write_report_html(doc_from_json(json.loads(path.read_text())), out)
    print(
        f"wrote: report.html, report_print.html ({pages} pages), {_print_report_pdf(out, chrome)}"
    )
    return 0


def _render_demo_files(out: Path) -> int:
    """B8, ``bfcv render``: the demo page redrawn from ``demo_doc.json``."""
    from bfcv.render.demo import doc_from_json

    path = out / "demo_doc.json"
    if not path.is_file():
        print(f"bfcv render: no {path}; `bfcv run` the config first", file=sys.stderr)
        return 1
    _write_demo_page(doc_from_json(json.loads(path.read_text())), out)
    print(f"wrote: {out / 'index.html'}")
    return 0


def _render(config: str) -> int:
    """B8: redraw a run's pages from its saved document (``pilot_report`` and
    ``panorama_demo`` configs)."""
    from bfcv.render.pdf import chrome_binary

    path = _config_path("render", config)
    if path is None:
        return 1
    raw = yaml.safe_load(path.read_text())
    if "pilot_report" in raw:
        cfg = PilotReportConfig.from_dict(path.stem, raw)
        return _render_report_files(REPO_ROOT / cfg.out_dir, chrome_binary())
    if "panorama_demo" in raw:
        return _render_demo_files(REPO_ROOT / PanoramaDemoConfig.from_dict(path.stem, raw).out_dir)
    print(f"bfcv render: {config} is not a pilot_report or panorama_demo config", file=sys.stderr)
    return 1


def _run_pilot_report(cfg: PilotReportConfig) -> int:
    """Roadmap B5: the pilot report of one match from the analyst's checked teams: per set
    piece the box shape, box control and a top view at the kick, a clip, and a PDF."""
    from bfcv import pilot_report as pr
    from bfcv import team_review as tr

    out = REPO_ROOT / cfg.out_dir
    if out.resolve().is_relative_to((REPO_ROOT / "data").resolve()):
        print(f"bfcv run: output must not be under data/: {cfg.out_dir}", file=sys.stderr)
        return 1
    review = TeamReviewConfig.from_dict(
        cfg.review_config.stem, yaml.safe_load((REPO_ROOT / cfg.review_config).read_text())
    )
    run_card = REPO_ROOT / review.out_dir / "run.json"
    if not (REPO_ROOT / review.prelabels).is_file() or not run_card.is_file():
        print(
            f"bfcv run: no pre-labels in {review.out_dir}; run {review.name} first", file=sys.stderr
        )
        return 1
    saved = tr.load_session_file(REPO_ROOT / review.clicks)
    if saved is None:
        print(f"bfcv run: no checked labels in {review.clicks}; `bfcv teams {review.name}`",
              file=sys.stderr)  # fmt: skip
        return 1
    left = dict(json.loads((REPO_ROOT / review.sides).read_text())) | dict(saved.get("left", {}))
    prelabels = pd.read_parquet(REPO_ROOT / review.prelabels)
    labelled = tr.with_labels(prelabels, tr.checked_labels(saved), left)
    pieces = json.loads(run_card.read_text())["set_pieces"]
    if cfg.attacks == "events":
        attacks = {(p["half"], p["set_piece"]): pr.attacks_from_event(p["team"]) for p in pieces}
    elif cfg.attacks == "review":
        attacks = {(p["half"], p["set_piece"]): p["attacks"] for p in pieces if "attacks" in p}
    else:
        csv = pd.read_csv(REPO_ROOT / cfg.attacks)
        attacks = {(str(r.half), str(r.set_piece)): str(r.attacks) for r in csv.itertuples()}
    confirmed = {k for k, v in saved["frames"].items() if v.get("confirmed")}
    try:
        match = video_root(REPO_ROOT / ".env") / review.match_dir
    except RuntimeError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    videos = {h.name: match / h.video for h in review.halves}
    fps = probe(next(iter(videos.values()))).fps
    rows, analyses, frames = [], {}, {}
    checked: dict[tuple[str, str], tuple[pd.DataFrame, str, str]] = {}
    skipped = []
    for p in pieces:
        key = (p["half"], p["set_piece"])
        if f"{p['half']}/{p['frame']}" not in confirmed or key not in attacks:
            skipped.append(f"{p['half']} {p['set_piece']}")
            continue
        here = labelled[(labelled["half"] == p["half"]) & (labelled["set_piece"] == p["set_piece"])]
        taking = pr.taking_team(attacks[key], left[p["half"]])
        players = pr.drop_duplicates(here, cfg.duplicate_overlap, cfg.duplicate_max_field)
        checked[key] = (players, taking, attacks[key])
        objects = pr.kick_objects(players, taking)
        a = pr.analyse_kick(objects, attacks[key], cfg.pitch_control, cfg.display_grid_m,
                            cfg.levels, cfg.marked_within_m)  # fmt: skip
        analyses[key] = a
        rows.append(
            {
                "half": p["half"], "set_piece": p["set_piece"], "kind": p["kind"],
                "frame": p["frame"], "game_time": soccertrack_demo.game_time(p["frame"], fps),
                "attacks": attacks[key], "taking": taking, **asdict(a.shape),
                "box_control": a.box_control, "players": int((objects["role"] == "player").sum()),
                "keepers": int((objects["role"] == "goalkeeper").sum()),
                "dropped_duplicates": int((here["team"] >= 0).sum() - len(players)),
                "near_box": bool(a.shape.attackers_box + a.shape.defenders_box > 0),
                "team_over_11": bool(players["team"].value_counts().max() > 11),
            }
        )  # fmt: skip
        if cfg.show_frames:
            image = cv2.imread(str(REPO_ROOT / review.frame_image(p["half"], p["frame"])))
            if image is not None:
                frames[key] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if not rows:
        print("bfcv run: no confirmed set piece with a direction of attack", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    after: dict[tuple[str, str], Any] = {}
    if cfg.after_kick is not None:
        near_rows = [r for r in rows if r["near_box"] and r["kind"] in cfg.after_kick.kinds]
        try:
            after = _pilot_after_kick(cfg, review, videos, fps, near_rows, checked,
                                      out / "after_kick")  # fmt: skip
        except RuntimeError as e:
            print(f"bfcv run: {e}", file=sys.stderr)
            return 1
    for r in rows:
        ak = after.get((r["half"], r["set_piece"]))
        if ak is None or ak.curve.empty:
            r |= {"control_peak": np.nan, "control_peak_s": np.nan, "tracked_share": np.nan}
            continue
        peak = ak.curve.loc[ak.curve["box_control"].idxmax()]
        r |= {"control_peak": float(peak["box_control"]), "control_peak_s": float(peak["t_s"]),
              "tracked_share": ak.tracked_share}  # fmt: skip
    table = pd.DataFrame(rows)[pr.SET_PIECE_COLUMNS]
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "set_pieces.csv", index=False)
    clips = 0
    if cfg.clips is not None:
        c = cfg.clips
        for half, video in videos.items():
            todo = table[table["half"] == half]
            if todo.empty:
                continue
            spans, boxes = {}, {}
            for r in todo.itertuples():
                lo = max(1, r.frame - int(round(c.before_s * fps)))
                spans[r.set_piece] = range(lo, r.frame + int(round(c.after_s * fps)) + 1)
                here = labelled[(labelled["half"] == half) & (labelled["set_piece"] == r.set_piece)]
                boxes[r.set_piece] = here[here["team"] >= 0][
                    ["x1_px", "y1_px", "x2_px", "y2_px"]
                ].to_numpy(float)
            writers: dict[str, Any] = {}
            crops: dict[str, tuple[int, int, int, int]] = {}
            wanted = sorted({f for span in spans.values() for f in span})
            for frame, image in soccertrack.iter_frames(video, wanted):
                for sp, span in spans.items():
                    if frame not in span:
                        continue
                    if sp not in crops:
                        h, w = image.shape[:2]
                        crops[sp] = pr.clip_box(boxes[sp], (w, h), c.margin_px)
                    x1, y1, x2, y2 = crops[sp]
                    height = int(round(c.width_px * (y2 - y1) / (x2 - x1) / 2)) * 2
                    view = cv2.resize(image[y1:y2, x1:x2], (c.width_px, height))
                    if sp not in writers:
                        path = out / "clips" / f"{half}_{sp}.mp4"
                        writers[sp] = soccertrack_demo.open_writer(path, fps, (c.width_px, height))
                    writers[sp].write(view)
                    if frame == span[-1]:
                        writers.pop(sp).release()
                        clips += 1
            for writer in writers.values():
                writer.release()
                clips += 1
    halves = ", ".join(videos)
    subtitle = f"Match {review.match} ({halves}): {len(table)} set pieces with checked teams" + (
        f"; {len(skipped)} left out (not checked or no direction)" if skipped else ""
    )
    near_keys = {(r.half, r.set_piece) for r in table.itertuples() if r.near_box}
    kick_boxes = {
        k: _attacked_end_boxes(players, goal)
        for k, (players, _, goal) in checked.items()
        if k in near_keys
    }
    doc = _pilot_report_doc(
        cfg.title, subtitle, cfg.source_note, table, analyses, after,
        {k: f for k, f in frames.items() if k in near_keys} if cfg.show_frames else {},
        kick_boxes, out,
        cfg.clips.margin_px if cfg.clips is not None else 40,
    )  # fmt: skip
    pages = _write_report_html(doc, out)
    from bfcv.render.pdf import chrome_binary

    pdf_line = _print_report_pdf(out, chrome_binary())
    revision = git_revision(REPO_ROOT)
    soccertrack_demo.write_json(
        out / "run.json",
        {"config": cfg.name, "commit": revision.commit, "dirty": revision.dirty,
         "review_config": str(cfg.review_config), "set_pieces": len(table), "skipped": skipped,
         "clips": clips, "pages": pages},
    )  # fmt: skip
    print(f"config {cfg.name}  {len(table)} set pieces, {clips} clips, {pages} pages")
    if skipped:
        print(f"  left out: {', '.join(skipped)}")
    print(f"wrote: {cfg.out_dir}/report.html, report_print.html, set_pieces.csv; {pdf_line}")
    return 0


def _eval_soccertrack_labels(cfg: SoccerTrackLabelsConfig) -> int:
    """Labelling plan on SoccerTrack v2, phase 1: the frames checked against the frozen
    list, and the checks of every match as a results table."""
    needed = [cfg.frames, cfg.manifest, cfg.derived, cfg.checks]
    if not all((REPO_ROOT / p).is_file() for p in needed):
        print(
            f"bfcv eval: no label set in {cfg.out_dir}; `bfcv run {cfg.name}` first",
            file=sys.stderr,
        )
        return 1
    frames = pd.read_parquet(REPO_ROOT / cfg.frames)
    manifest = json.loads((REPO_ROOT / cfg.manifest).read_text())
    if frames_checksum(frames) != manifest["frames_sha256"]:
        print(f"bfcv eval: {cfg.frames} differs from its manifest", file=sys.stderr)
        return 1
    out = REPO_ROOT / cfg.out_dir
    for f in frames.itertuples(index=False):
        path = out / f.split / f.image
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != f.sha256:
            print(f"bfcv eval: {path} is missing or differs from the frame list", file=sys.stderr)
            return 1
    checks = json.loads((REPO_ROOT / cfg.checks).read_text())
    derived = pd.read_parquet(REPO_ROOT / cfg.derived)
    rows = [
        {"check": "labels", "variant": match, "metric": k, "value": float(v)}
        for match, numbers in checks.items()
        for k, v in numbers.items()
    ]
    for split in SPLITS:
        own = derived[derived["split"] == split]
        numbers = {"frames": float((frames["split"] == split).sum()), "boxes": float(len(own))}
        numbers |= {f"boxes_{c}": float((own["class"] == c).sum()) for c in cfg.classes}
        rows += [
            {"check": "labels", "variant": split, "metric": k, "value": v}
            for k, v in numbers.items()
        ]
    for pilot in cfg.pilots:
        folder = REPO_ROOT / cfg.pilot_dir(pilot)
        corrected = folder / "corrected.json"
        if not corrected.is_file():
            continue
        chosen = pd.read_parquet(folder / "frames.parquet")
        coco = json.loads(corrected.read_text())
        try:
            found, notes = import_corrected(coco, chosen, cfg.classes, cfg.ignore_class)
        except (KeyError, ValueError) as e:
            print(f"bfcv eval: {corrected}: {e}", file=sys.stderr)
            return 1
        for note in notes:
            print(f"  note ({pilot.name}): {note}")
        # The pilot's own pre-labels where written (its seeds may be its own), else the
        # config's, as before pilots wrote their own.
        own = folder / "prelabels.parquet"
        before = pd.read_parquet(own if own.is_file() else REPO_ROOT / cfg.prelabel_boxes)
        before = before[before["image"].isin(set(chosen["image"]))]
        numbers = {"frames": float(len(chosen))}
        numbers |= {f"boxes_{c}": float((found["class"] == c).sum()) for c in cfg.label_names}
        for c, counts in soccertrack_labels.class_changes(before, found, cfg.classes).items():
            numbers |= {f"{c}_{k}": float(v) for k, v in counts.items()}
        numbers |= soccertrack_labels.track_counts(coco, cfg.classes)
        rows += [
            {"check": "pilot", "variant": pilot.name, "metric": k, "value": v}
            for k, v in numbers.items()
        ]
    revision = git_revision(REPO_ROOT)
    df = results_table(rows, cfg.name, revision)
    written = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}")
    wide = df.pivot(index="metric", columns="variant", values="value")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(
            wide.loc[list(dict.fromkeys(df["metric"]))].to_string(float_format=lambda v: f"{v:.2f}")
        )
    print(f"wrote: {written}")
    return 0


def _eval(config: str) -> int:
    path = _config_path("eval", config)
    if path is None:
        return 1
    with open(path) as f:
        raw = yaml.safe_load(f)
    if "ball_box_cache" in raw or "detection_cache" in raw:
        print(f"bfcv eval: {config} writes a box cache and has nothing to score", file=sys.stderr)
        return 1
    if "soccertrack_labels" in raw:
        return _eval_soccertrack_labels(SoccerTrackLabelsConfig.from_dict(path.stem, raw))
    if "goalkeeper_rule" in raw:
        return _eval_goalkeeper_rule(GoalkeeperRuleConfig.from_dict(path.stem, raw))
    if "team_feature" in raw:
        return _eval_team_feature(TeamFeatureConfig.from_dict(path.stem, raw))
    if "team_review" in raw:
        return _eval_team_review(TeamReviewConfig.from_dict(path.stem, raw))
    if "soccertrack_seeds" in raw:
        print(
            f"bfcv eval: {config} writes detections; `bfcv eval` of its labels config "
            "scores the seeds on the labelled pilot frames",
            file=sys.stderr,
        )
        return 1
    if "panorama_demo" in raw:
        print(
            f"bfcv eval: {config} is a demo (Project 1 plan, D1); nothing to score", file=sys.stderr
        )
        return 1
    if "tracklets" in raw:
        return _eval_tracklets(TrackletsConfig.from_dict(path.stem, raw))
    if "pilot_report" in raw:
        print(f"bfcv eval: {config} is a report (roadmap B5); nothing to score", file=sys.stderr)
        return 1
    if "soccertrack_dataset" in raw:
        print(
            f"bfcv eval: {config} builds a dataset, checked as it is written; round R3 "
            "scores the detectors on its valid frames",
            file=sys.stderr,
        )
        return 1
    if "panorama_detection" in raw:
        return _eval_panorama_detection(PanoramaDetectionConfig.from_dict(path.stem, raw))
    if "panorama_positions" in raw:
        return _eval_panorama_positions(PanoramaPositionsConfig.from_dict(path.stem, raw))
    if "panorama_calibration" in raw:
        return _eval_panorama_calibration(PanoramaCalibrationConfig.from_dict(path.stem, raw))
    if "panorama_marks" in raw:
        return _eval_panorama_marks(PanoramaMarksConfig.from_dict(path.stem, raw))
    if "line_calib" in raw:
        return _eval_line_calib(path.stem, raw)
    if "line_train" in raw:
        print(f"bfcv eval: {config} trains; its numbers are in its run card", file=sys.stderr)
        return 1
    if "window_calib" in raw:
        return _eval_window_calib(WindowCalibRunConfig.from_dict(path.stem, raw))
    if "window_teams" in raw:
        return _eval_window_teams(WindowTeamsRunConfig.from_dict(path.stem, raw))
    if "tile_relink" in raw:
        return _eval_player_boxes(TileRelinkRunConfig.from_dict(path.stem, raw))
    if "tile_boxes" in raw:
        return _eval_player_boxes(TileBoxesRunConfig.from_dict(path.stem, raw))
    if "player_boxes" in raw:
        return _eval_player_boxes(PlayerBoxesRunConfig.from_dict(path.stem, raw))
    if "pressure" in raw:
        return _eval_pressure(PressureRunConfig.from_dict(path.stem, raw))
    if "pass_reception" in raw:
        return _eval_pass_reception(PassReceptionRunConfig.from_dict(path.stem, raw))
    if "first_contact" in raw:
        return _eval_first_contact(FirstContactRunConfig.from_dict(path.stem, raw))
    if "attribution" in raw:
        return _eval_attribution(AttributionRunConfig.from_dict(path.stem, raw))
    if "rest_kick" in raw:
        return _eval_rest_kick(RestKickRunConfig.from_dict(path.stem, raw))
    if "classifier" in raw:
        return _eval_classifier(ClassifierRunConfig.from_dict(path.stem, raw))
    if "contact" in raw:
        return _eval_contact(ContactRunConfig.from_dict(path.stem, raw))
    if "heldout" in raw:
        return _eval_heldout(path.stem, raw)
    if "detector_round" in raw:
        return _eval_detector_round(path.stem, raw)
    if "panorama_round" in raw:
        return _eval_panorama_round(panorama_round.PanoramaRoundConfig.from_dict(path.stem, raw))
    if "dataset" in raw:
        return _eval_dataset(path.stem, raw)
    cfg = load_eval_config(path)
    try:
        rows = run_eval(cfg, REPO_ROOT)
    except FileNotFoundError as e:
        print(f"bfcv eval: missing input: {e.filename or e}", file=sys.stderr)
        return 1
    revision = git_revision(REPO_ROOT)
    # Machine and thread count of the run that wrote the scored tables, if it left a card.
    run_info = read_run_card(REPO_ROOT / cfg.detections.parent)
    df = results_table(rows, cfg.name, revision, run_info)
    out = write_results(df, REPO_ROOT / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}")
    if run_info is not None:
        print(f"made on {run_info.machine}  num_threads {run_info.num_threads}")
    print(df[["check", "variant", "metric", "value"]].to_string(index=False))
    print(f"results: {out}")
    return 0


def _click(config: str, clip_id: str, frame: int | None) -> int:
    path = _config_path("click", config)
    if path is None:
        return 1
    with open(path) as f:
        raw = yaml.safe_load(f)
    if "panorama_marks" in raw:
        return _click_marks(PanoramaMarksConfig.from_dict(path.stem, raw), clip_id)
    cfg = PipelineConfig.from_dict(path.stem, raw)
    if cfg.ball_fallback is None:
        print(f"bfcv click: config {config} has no ball_fallback section", file=sys.stderr)
        return 1
    try:
        root = gsr_root(REPO_ROOT / ".env")
    except RuntimeError as e:
        print(f"bfcv click: {e}", file=sys.stderr)
        return 1
    clips = [
        c for c in discover_setpiece_clips(root, cfg.splits, cfg.actions) if c.clip_id == clip_id
    ]
    if not clips:
        print(f"bfcv click: {clip_id} is not a clip of the {config} cohort", file=sys.stderr)
        return 1
    clip = clips[0]
    try:
        homographies = TVCalibCache(REPO_ROOT / cfg.homographies).homographies(clip_id)
    except KeyError:
        print(f"bfcv click: {clip_id} has no cached homographies", file=sys.stderr)
        return 1

    clicks_path = REPO_ROOT / cfg.ball_fallback.clicks
    previous = load_ball_clicks(clicks_path).get(clip_id)
    start = cfg.ball.rest_frame if frame is None else frame
    try:
        session = ClickSession.start(clip, homographies, start, previous)
    except ValueError as e:
        print(f"bfcv click: {e}", file=sys.stderr)
        return 1
    click = run_click_window(session, lambda f: load_frame(clip.clip_path, f))
    if click is None:
        print(f"{clip_id}: not saved")
        return 0
    save_ball_click(clicks_path, click)
    x_m, y_m = session.pitch_xy() or (float("nan"), float("nan"))
    print(
        f"{clip_id}: saved frame {click.frame_idx} at ({click.x_px:.0f}, {click.y_px:.0f}) px, "
        f"pitch ({x_m:.1f}, {y_m:.1f}) m -> {clicks_path}"
    )
    return 0


def _annotate(config: str, clip_id: str, frame: int | None) -> int:
    path = _config_path("annotate", config)
    if path is None:
        return 1
    cfg = load_touch_label_config(path)
    try:
        root = gsr_root(REPO_ROOT / ".env")
    except RuntimeError as e:
        print(f"bfcv annotate: {e}", file=sys.stderr)
        return 1
    cohort = discover_setpiece_clips(root, cfg.splits, cfg.actions)
    clips = [c for c in cohort if c.clip_id == clip_id]
    if not clips:
        print(f"bfcv annotate: {clip_id} is not a clip of the {config} cohort", file=sys.stderr)
        return 1
    clip = clips[0]
    labels = load_labels(clip.clip_path)

    windows_path, touches_path = REPO_ROOT / cfg.windows, REPO_ROOT / cfg.touches
    window = load_windows(windows_path).get(clip_id)
    if frame is None:
        frame = 1 if window is None else window.start_frame
    try:
        session = TouchSession.start(
            clip,
            sorted(frame_image_ids(labels)),
            gt_boxes_by_frame(labels),
            frame,
            window,
            load_touches(touches_path).get(clip_id, ()),
        )
    except ValueError as e:
        print(f"bfcv annotate: {e}", file=sys.stderr)
        return 1
    result = run_annotate_window(session, lambda f: load_frame(clip.clip_path, f), cfg)
    if result is None:
        print(f"{clip_id}: not saved")
        return 0
    window, touches = result
    save_clip_labels(windows_path, touches_path, window, touches, cfg.body_parts)
    labelled = set(load_windows(windows_path)) & {c.clip_id for c in cohort}
    print(
        f"{clip_id}: saved {len(touches)} touches in frames {window.start_frame} to "
        f"{window.end_frame} -> {touches_path}"
    )
    print(f"labelled {len(labelled)} of {len(cohort)} clips")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return _run(args.config)
    if args.command == "eval":
        return _eval(args.config)
    if args.command == "click":
        return _click(args.config, args.clip_id, args.frame)
    if args.command == "annotate":
        return _annotate(args.config, args.clip_id, args.frame)
    if args.command == "teams":
        return _teams(args.config)
    if args.command == "render":
        return _render(args.config)
    print(f"bfcv {args.command}: not implemented yet (config={args.config})", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
