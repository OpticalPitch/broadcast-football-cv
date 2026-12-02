"""The product runs: a club's match from the analyst's kick times to the pilot report.

``bfcv run`` of a ``team_review`` config (pre-labels per set piece), ``bfcv teams`` (the
analyst's check), ``bfcv eval`` of a ``team_review`` config (SoccerTrack v2 only: needs
GSR), ``bfcv run`` of a ``pilot_report`` config, and ``bfcv render``. Moved out of
``bfcv.cli`` on 2026-12-02 (audit C1). Every path in a config is relative to the
``workspace`` passed in (``bfcv.workspace``), never to the source tree.

This module is product code: it imports no research module (``bfcv.detection``,
``bfcv.touch``, ``bfcv.lines``, ``bfcv.pipeline``, ``bfcv.calibration``), which
``tests/test_import_firewall.py`` checks.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml

from bfcv import (
    soccertrack,
    soccertrack_calibration,
    soccertrack_demo,
    soccertrack_labels,
    soccertrack_positions,
    tracklets,
)
from bfcv.detection_rfdetr import weights_root as rfdetr_weights_root
from bfcv.eval.results import results_table, write_results
from bfcv.interfaces import Detections, Tracks
from bfcv.pilot_report import PilotReportConfig
from bfcv.pitch_control import EmptyTeamError, PitchGrid
from bfcv.player_detector import build_player_detectors
from bfcv.team import fit_global_kmeans
from bfcv.team_feature import TeamFeatureConfig
from bfcv.team_review import TeamReviewConfig
from bfcv.tiling import TiledDetector
from bfcv.tracking import ByteTrackTracker
from bfcv.video import probe, video_root
from bfcv.workspace import code_revision


def tiled_detector(cfg: TeamReviewConfig, workspace: Path) -> TiledDetector:
    """The review's player detector on tiles, its weights from ``RFDETR_WEIGHTS_DIR``.

    Raises:
        RuntimeError: if ``RFDETR_WEIGHTS_DIR`` is unset or missing.
        FileNotFoundError, ValueError: if the pinned weights are missing or differ.
    """
    weights = rfdetr_weights_root(workspace / ".env")
    _, tiled = build_player_detectors(cfg.detector, cfg.device, cfg.tiles, weights)
    return tiled


def review_arm(
    cfg: TeamReviewConfig, root: Path, workspace: Path, report: Path | None = None
) -> Any:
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
        print(f"  calibration: {len(means)} clicked marks{prior}", flush=True)
        if m.check is not None:
            rows = soccertrack_calibration.mark_check_rows(means, start_cal, m.refit, m.smoothing)
            if report is not None:
                report.parent.mkdir(parents=True, exist_ok=True)
                rows.to_csv(report, index=False)
            worst = rows.loc[rows["loo_m"].idxmax()]
            print(f"  calibration: marks held out {rows['loo_m'].median():.2f} m off in the "
                  f"median, {worst['loo_m']:.2f} m at {worst['mark']}", flush=True)  # fmt: skip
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


def drift_reference(cfg: TeamReviewConfig, root: Path, workspace: Path) -> Any:
    """W4: the frame the marks were clicked on and the marks' mean pixels, or None when
    the config checks no drift. The camera is fixed, so the reference frame is found by
    seeking (a frame or two off changes nothing)."""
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


def keeper_feature_model(
    feature: Any, device: str, workspace: Path
) -> tuple[TeamFeatureConfig, Any]:
    """Step 8 (c): the final model of ``feature.config``, checked against the sha256 and
    the τ pinned in the positions config and against its own card."""
    from bfcv import team_feature as tf

    path = workspace / feature.config
    tf_cfg = TeamFeatureConfig.from_dict(path.stem, yaml.safe_load(path.read_text()))
    weights, card_path = workspace / tf_cfg.weights, workspace / tf_cfg.card
    if not weights.is_file() or not card_path.is_file():
        raise ValueError(f"{tf_cfg.weights} or its card is missing; run {tf_cfg.name} first")
    card = json.loads(card_path.read_text())
    if tf.sha256_file(weights) != feature.sha256 or card["sha256"] != feature.sha256:
        raise ValueError(f"{tf_cfg.weights} is not the model pinned by sha256")
    if card.get("tau") is None or abs(float(card["tau"]) - feature.tau) > 1e-9:
        raise ValueError(f"tau {feature.tau} is not the one in {tf_cfg.card}: {card.get('tau')}")
    return tf_cfg, tf.load_model(weights, tf_cfg, device)


def run_team_review(cfg: TeamReviewConfig, workspace: Path) -> int:
    """Step 9: pre-labels and frames for every set piece of the match."""
    from bfcv import soccertrack_demo
    from bfcv import team_feature as tf
    from bfcv import team_review as tr

    try:
        root = video_root(workspace / ".env")
        match = root / cfg.match_dir
    except RuntimeError as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    out = workspace / cfg.out_dir
    if (workspace / cfg.prelabels).is_file():
        print(f"bfcv run: {cfg.prelabels} exists; the pre-labels are written once", file=sys.stderr)
        return 1
    try:
        arm = review_arm(cfg, root, workspace, out / "calibration_marks.csv")
        reference = drift_reference(cfg, root, workspace)
    except ValueError as e:  # CalibrationRefused, or no reference frame
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    drift: dict[tuple[str, int], tuple[float, int]] = {}
    bas = json.loads((match / cfg.events).read_text()) if cfg.events else None
    eight = json.loads((match / cfg.corners_file).read_text()) if cfg.corners_file else None
    tf_cfg, net = keeper_feature_model(cfg.keepers, cfg.device, workspace)
    team, kmeans = cfg.team, cfg.team.kmeans  # k = 2, checked by TeamReviewConfig
    try:
        tiled = tiled_detector(cfg, workspace)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        print(f"bfcv run: {e}", file=sys.stderr)
        return 1
    tracker = ByteTrackTracker(
        tiled, replace(cfg.detector.tracker, frame_rate=cfg.by_track.frame_rate)
    )
    (out / "frames").mkdir(parents=True, exist_ok=True)
    parts, listed = [], []
    sides: dict[str, str] = {}  # step 9b: the team the vote puts in the left goal
    side_source: dict[str, dict[str, Any]] = {}  # per half: which vote set it
    start = time.perf_counter()
    attacks: dict[tuple[str, str], str] = {}
    typed: dict[tuple[str, str], Any] = {}  # W1: the kicks as typed, next to the locked frames
    refined = None
    if cfg.kick_frames is not None:
        refined = tr.load_session_file(workspace / cfg.kick_frames)
        if refined is None:
            print(f"bfcv run: no locked kick frames in {cfg.kick_frames}; lock them with "
                  f"`bfcv teams {cfg.name}` first", file=sys.stderr)  # fmt: skip
            return 1
    for half in cfg.halves:
        if half.gsr is not None:
            labels = json.loads((match / half.gsr).read_text())
            last = soccertrack_positions.gsr_frame_count(labels)
            del labels
        else:
            last = probe(match / half.video).n_frames
        if cfg.kicks is not None:
            fps = probe(match / half.video).fps
            try:
                kicked = tr.read_kicks(workspace / cfg.kicks, half.name, fps, cfg.kinds, refined)
            except ValueError as e:
                print(f"bfcv run: {e}", file=sys.stderr)
                return 1
            pieces = [sp for sp, _ in kicked]
            attacks |= {(half.name, sp.set_piece): a for sp, a in kicked}
            as_typed = tr.typed_kicks(workspace / cfg.kicks, half.name, fps, cfg.kinds)
            typed |= {(half.name, k.set_piece): k for k in as_typed}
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
                cv2.imwrite(str(workspace / cfg.frame_image(half.name, f)), buffer[f],
                            [cv2.IMWRITE_JPEG_QUALITY, 95])  # fmt: skip
                if reference is not None:
                    assert cfg.marks is not None and cfg.marks.drift is not None
                    d = cfg.marks.drift
                    shift, score = soccertrack_calibration.mark_shifts(
                        reference[0], buffer[f], reference[1], d.patch_px, d.search_px)  # fmt: skip
                    drift[half.name, f] = soccertrack_calibration.drift_m(
                        arm, reference[1], shift, score, d)  # fmt: skip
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
            image = cv2.imread(str(workspace / cfg.frame_image(half.name, sp.frame)))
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
            | (
                {
                    "typed_time": typed[half.name, sp.set_piece].time,
                    "typed_frame": typed[half.name, sp.set_piece].frame,
                }
                if cfg.kicks
                else {}
            )
            | (
                {
                    "drift_m": drift[half.name, sp.frame][0],
                    "drift_marks": drift[half.name, sp.frame][1],
                }
                if (half.name, sp.frame) in drift
                else {}
            )
            for sp in pieces
        ]
        flagged = [f"{sp.set_piece} {drift[half.name, sp.frame][0]:.2f} m" for sp in pieces
                   if (half.name, sp.frame) in drift and cfg.marks and cfg.marks.drift
                   and not drift[half.name, sp.frame][0] <= cfg.marks.drift.max_m]  # fmt: skip
        if flagged:
            print(f"  {half.name}: camera moved or drift unknown at {', '.join(flagged)}; "
                  "check the calibration", flush=True)  # fmt: skip
        print(f"  {half.name}: {len(pieces)} set pieces, {len(t)} boxes, "
              f"labels {t['label'].value_counts().to_dict()}", flush=True)  # fmt: skip
    if not parts:
        print("bfcv run: no set piece in the match", file=sys.stderr)
        return 1
    pd.concat(parts, ignore_index=True).to_parquet(workspace / cfg.prelabels, index=False)
    if cfg.label_set == "role":
        (workspace / cfg.sides).write_text(json.dumps(sides, indent=1))
    revision = code_revision()
    (out / "run.json").write_text(json.dumps({
        "config": cfg.name, "commit": revision.commit, "dirty": revision.dirty,
        "set_pieces": listed, "sides": side_source,
        "calibration": calibration_key(cfg, workspace),
        "seconds": round(time.perf_counter() - start, 1),
    }, indent=2))  # fmt: skip
    print(f"wrote: {cfg.prelabels} and frames/ ({len(listed)} set pieces); "
          f"check them with `bfcv teams {cfg.name}`")  # fmt: skip
    return 0


def lock_kicks(cfg: TeamReviewConfig, workspace: Path) -> int:
    """W1: the analyst steps from each typed kick time to the kick's own frame and locks
    it (``bfcv teams`` before ``bfcv run``, when the config has ``kick_frames``)."""
    from bfcv import team_review as tr

    assert cfg.kicks is not None and cfg.kick_frames is not None
    try:
        match = video_root(workspace / ".env") / cfg.match_dir
    except RuntimeError as e:
        print(f"bfcv teams: {e}", file=sys.stderr)
        return 1
    videos = {h.name: match / h.video for h in cfg.halves}
    infos = {name: probe(v) for name, v in videos.items()}
    rates = {i.fps for i in infos.values()}
    if len(rates) != 1:
        print(f"bfcv teams: the halves differ in frame rate {sorted(rates)}", file=sys.stderr)
        return 1
    fps = rates.pop()
    kicks = [k for name in videos
             for k in tr.typed_kicks(workspace / cfg.kicks, name, fps, cfg.kinds)]  # fmt: skip
    path = workspace / cfg.kick_frames
    try:
        session = tr.KickSession.start(
            kicks, fps, {n: i.n_frames for n, i in infos.items()}, tr.load_session_file(path)
        )
    except ValueError as e:
        print(f"bfcv teams: {e}", file=sys.stderr)
        return 1
    print(f"{cfg.match}: {len(session.locked)} of {len(kicks)} kick frames locked so far")
    reader = tr.KickFrames(videos)
    try:
        finished = tr.run_kick_window(
            session, reader.image, cfg.display, lambda s: tr.save_session_file(path, s), cfg.match
        )
    finally:
        reader.close()
    print(f"{cfg.match}: {len(session.locked)} of {len(kicks)} locked -> {cfg.kick_frames}"
          + ("" if finished else " (quit; run again to go on)"))  # fmt: skip
    if session.done:
        print(f"next: `bfcv run {cfg.name}` writes the pre-labels at the locked frames")
    return 0


def check_teams(cfg: TeamReviewConfig, workspace: Path) -> int:
    """Step 9: the owner checks the teams at every set piece, timed (``bfcv teams``).
    With ``kick_frames`` and no pre-labels yet, the kick frames are locked first (W1)."""
    from bfcv import team_review as tr

    if cfg.kick_frames is not None and not (workspace / cfg.prelabels).is_file():
        return lock_kicks(cfg, workspace)
    if not (workspace / cfg.prelabels).is_file():
        print(f"bfcv teams: run `bfcv run {cfg.name}` first", file=sys.stderr)
        return 1
    clicks = workspace / cfg.clicks
    left = None
    if cfg.label_set == "role":
        left = json.loads((workspace / cfg.sides).read_text())
    prelabels = pd.read_parquet(workspace / cfg.prelabels)
    session = tr.ReviewSession.start(prelabels, tr.load_session_file(clicks), cfg.labels, left)
    at = cfg.display.corner_focus
    focus = {} if at is None else tr.corner_focus(prelabels, *at)
    done = sum(s.confirmed for s in session.states.values())
    print(f"{cfg.match}: {done} of {len(session.frames)} set-piece frames confirmed so far")
    finished = tr.run_review_window(
        session,
        lambda half, frame: cv2.imread(str(workspace / cfg.frame_image(half, frame))),
        cfg.display,
        lambda s: tr.save_session_file(clicks, s),
        cfg.match,
        focus,
    )
    done = sum(s.confirmed for s in session.states.values())
    print(f"{cfg.match}: {done} of {len(session.frames)} confirmed -> {cfg.clicks}"
          + ("" if finished else " (quit; run again to go on)"))  # fmt: skip
    return 0


def eval_team_review(cfg: TeamReviewConfig, workspace: Path) -> int:
    """Step 9: the pre-labels and the checked labels against GSR, the time, the rule."""
    from bfcv import team_review as tr

    for p in (cfg.prelabels, cfg.clicks):
        if not (workspace / p).is_file():
            print(f"bfcv eval: missing input: {p}", file=sys.stderr)
            return 1
    saved = json.loads((workspace / cfg.clicks).read_text())
    if not all(v["confirmed"] for v in saved["frames"].values()):
        print("bfcv eval: not every set-piece frame is confirmed yet", file=sys.stderr)
        return 1
    try:
        match = video_root(workspace / ".env") / cfg.match_dir
    except RuntimeError as e:
        print(f"bfcv eval: {e}", file=sys.stderr)
        return 1
    pre = pd.read_parquet(workspace / cfg.prelabels)
    gsr_parts = []
    for half in cfg.halves:
        frames = pre.loc[pre["half"] == half.name, "frame"].unique()
        if len(frames):
            labels = json.loads((match / half.gsr).read_text())
            gsr_parts.append(soccertrack_positions.gsr_positions(
                labels, half.name, frames, ("player", "goalkeeper")))  # fmt: skip
            del labels
    gsr = pd.concat(gsr_parts, ignore_index=True)
    pc = cfg.pitch_control
    if pc is None:
        print(f"bfcv eval: {cfg.name} has no score.pitch_control section", file=sys.stderr)
        return 1
    grid = PitchGrid.build(pc.grid_nx, pc.grid_ny)
    margin = cfg.pitch_margin_m
    roles = gsr[["half", "frame", "track_id", "role"]]
    rows: list[dict[str, Any]] = []
    checked = tr.checked_labels(saved)
    left_pre = left_checked = None
    if cfg.label_set == "role":
        left_pre = json.loads((workspace / cfg.sides).read_text())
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
    revision = code_revision()
    df = results_table(rows, cfg.name, revision)
    written = write_results(df, workspace / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}")
    wide = df.pivot(index=["check", "metric"], columns="variant", values="value")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(wide.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"results: {written}")
    return 0


class Replay:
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


def pilot_after_kick(
    cfg: PilotReportConfig,
    review: TeamReviewConfig,
    videos: Mapping[str, Path],
    fps: float,
    near_rows: Sequence[Mapping[str, Any]],
    checked: Mapping[tuple[str, str], tuple[pd.DataFrame, str, str]],
    cache: Path,
    workspace: Path,
) -> dict[tuple[str, str], Any]:
    """Roadmap B5, second step: each set piece near the box from its kick to
    ``after_kick.seconds`` later, T2 on tiles (cached per set piece), ByteTrack, roadmap
    B2's linking, feet to the pitch by the review's calibration, and the team checked at
    the kick carried along each track.

    W5: with ``association.appearance_weight`` over 0 every box also gets the review's
    learned kit feature (step 8's model), cached with it, and the linking weighs the
    kits; tracklets whose teams at the kick differ are never linked. The cache file is
    named by a hash of what makes its boxes (tiles, detector, frames, kit model), so a
    change to any of them is never served from an old file."""
    from bfcv import pilot_report as pr
    from bfcv import team_feature as tf

    ak = cfg.after_kick
    assert ak is not None
    cache.mkdir(parents=True, exist_ok=True)
    span = int(round(ak.seconds * fps))
    planned = {
        (r["half"], r["set_piece"]): list(range(r["frame"], r["frame"] + span + 1, ak.every))
        for r in near_rows
    }
    kits = ak.association.appearance_weight > 0
    paths = {}
    for key, frames in planned.items():
        made_by = {
            "version": "after_kick_v2",  # W2: seam merge and balanced tiles
            "video": videos[key[0]].name, "frames": frames, "tiles": asdict(review.tiles),
            "detector": asdict(review.detector), "player_class": review.player_class,
            "kits": review.keepers.sha256 if kits else None,
        }  # fmt: skip
        paths[key] = cache / f"{key[0]}_{key[1]}_{pr.content_key(made_by)}.parquet"
    detections: dict[tuple[str, str], pd.DataFrame] = {}
    for key, path in paths.items():
        if path.is_file():
            detections[key] = pd.read_parquet(path)
    todo = [k for k in planned if k not in detections]
    if todo:
        tf_cfg, net = None, None
        try:
            tiled = tiled_detector(review, workspace)
            if kits:
                tf_cfg, net = keeper_feature_model(review.keepers, review.device, workspace)
        except (FileNotFoundError, ValueError) as e:
            raise RuntimeError(f"no detector for the seconds after the kick: {e}") from e
        feature_cols = [] if tf_cfg is None else [f"f{i}" for i in range(tf_cfg.dim)]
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
                z = np.zeros((len(boxes), 0))
                if tf_cfg is not None and len(boxes):
                    crops = np.stack([tf.context_crop(image, b, tf_cfg.crop_hw, tf_cfg.context)
                                      for b in boxes])  # fmt: skip
                    z = tf.embed(net, crops, tf_cfg).astype(np.float64)
                for k, fs in mine.items():
                    if frame in fs:
                        got[k] += [(frame, float(sc), review.player_class, *map(float, b),
                                    *map(float, zz))
                                   for b, sc, zz in zip(boxes, scores, z, strict=True)]  # fmt: skip
            for k, rows in got.items():
                df = pd.DataFrame(
                    rows,
                    columns=["frame", "score", "class_id", "x1_px", "y1_px", "x2_px", "y2_px",
                             *feature_cols],
                )  # fmt: skip
                df.to_parquet(paths[k], index=False)
                detections[k] = df
            print(f"  after the kick, {half}: {len(mine)} set pieces in "
                  f"{time.perf_counter() - start:.0f} s", flush=True)  # fmt: skip
    root = video_root(workspace / ".env")
    arm = review_arm(review, root, workspace)
    blank = np.zeros((1, 1, 3), dtype=np.uint8)
    out: dict[tuple[str, str], Any] = {}
    for r in near_rows:
        key = (r["half"], r["set_piece"])
        det = detections[key]
        tracker = ByteTrackTracker(
            Replay({int(f): g for f, g in det.groupby("frame")}),  # type: ignore[arg-type]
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
        features = None
        if kits:
            cols = [c for c in det.columns if c.startswith("f") and c[1:].isdigit()]
            z = pr.box_features(tracks, det, cols)
            tracks = tracks.assign(**{c: z[:, i] for i, c in enumerate(cols)})
            features = tracklets.tracklet_features(tracks, cols)
        kick_teams = pr.track_teams(tracks[tracks["frame"] == r["frame"]], players, ak.min_iou)
        linked = tracklets.associate(tracks, fps, ak.association, kick_teams, features)
        tracks = tracks[tracks["track_id"].isin(list(linked))]
        tracks = tracks.assign(player=tracks["track_id"].map(linked))
        teams = pr.carry_teams(tracks[tracks["frame"] == r["frame"]], players, ak.min_iou)
        share = len(teams) / max(len(players), 1)
        objects = pr.window_objects(tracks, teams, taking)
        if ak.velocity is not None:
            objects = pr.with_velocities(objects, fps, ak.velocity)
        kick_xy = pr.kick_spot(pr.kick_objects(players, taking), goal, r["kind"])
        a = pr.after_kick(objects, goal, r["frame"], fps, cfg.pitch_control, ak,
                          cfg.display_grid_m, cfg.levels, cfg.marked_within_m, share,
                          kick_xy)  # fmt: skip
        a.curve.to_csv(cache / f"{key[0]}_{key[1]}_curve.csv", index=False)
        out[key] = a
    return out


def pilot_report_doc(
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


def attacked_end_boxes(players: pd.DataFrame, goal: str, depth_m: float = 30.0) -> np.ndarray:
    """B8: the image boxes (pixels) of the checked players whose feet lie within
    ``depth_m`` of the attacked goal line, for the still; all of them when fewer than two
    do."""
    team = players[players["team"] >= 0]
    x = team["x_m"].to_numpy(float)
    near = x <= depth_m if goal == "left" else x >= soccertrack_demo.PITCH_M[0] - depth_m
    chosen = team[near] if near.sum() >= 2 else team
    return chosen[["x1_px", "y1_px", "x2_px", "y2_px"]].to_numpy(float)


def write_report_html(doc: Any, out: Path) -> int:
    """B8: ``report_doc.json``, ``report.html`` (dark) and ``report_print.html`` (light);
    returns the number of pages."""
    from bfcv.render.report import doc_to_json, report_html
    from bfcv.render.theme import DARK, LIGHT

    soccertrack_demo.write_json(out / "report_doc.json", doc_to_json(doc))
    dark = report_html(doc, DARK, base=out)
    (out / "report.html").write_text(dark, encoding="utf-8")
    (out / "report_print.html").write_text(report_html(doc, LIGHT, base=out), encoding="utf-8")
    return dark.count('<section class="page')


def print_report_pdf(out: Path, chrome: Path | None) -> str:
    """B8: ``report_print.html`` printed to ``report.pdf``; the line that says so."""
    from bfcv.render.pdf import print_pdf

    if print_pdf(out / "report_print.html", out / "report.pdf", chrome):
        return "report.pdf"
    return "no report.pdf (PDF skipped: no Chrome found or it failed; set CHROME_BIN)"


def render_report_files(out: Path, chrome: Path | None) -> int:
    """B8, ``bfcv render``: the report redrawn from ``report_doc.json`` without the
    pipeline."""
    from bfcv.render.report import doc_from_json

    path = out / "report_doc.json"
    if not path.is_file():
        print(f"bfcv render: no {path}; `bfcv run` the config first", file=sys.stderr)
        return 1
    pages = write_report_html(doc_from_json(json.loads(path.read_text())), out)
    print(f"wrote: report.html, report_print.html ({pages} pages), {print_report_pdf(out, chrome)}")
    return 0


def render_demo_files(out: Path) -> int:
    """B8, ``bfcv render``: the demo page redrawn from ``demo_doc.json``."""
    from bfcv.render.demo import doc_from_json

    path = out / "demo_doc.json"
    if not path.is_file():
        print(f"bfcv render: no {path}; `bfcv run` the config first", file=sys.stderr)
        return 1
    write_demo_page(doc_from_json(json.loads(path.read_text())), out)
    print(f"wrote: {out / 'index.html'}")
    return 0


def write_demo_page(doc: Any, out: Path) -> None:
    """B8: ``demo_doc.json`` and ``index.html`` (dark)."""
    from bfcv.render.demo import demo_html, doc_to_json
    from bfcv.render.theme import DARK

    soccertrack_demo.write_json(out / "demo_doc.json", doc_to_json(doc))
    (out / "index.html").write_text(demo_html(doc, DARK), encoding="utf-8")


def run_pilot_report(cfg: PilotReportConfig, workspace: Path) -> int:
    """Roadmap B5: the pilot report of one match from the analyst's checked teams: per set
    piece the box shape, box control and a top view at the kick, a clip, and a PDF."""
    from bfcv import pilot_report as pr
    from bfcv import team_review as tr

    out = workspace / cfg.out_dir
    if out.resolve().is_relative_to((workspace / "data").resolve()):
        print(f"bfcv run: output must not be under data/: {cfg.out_dir}", file=sys.stderr)
        return 1
    review = TeamReviewConfig.from_dict(
        cfg.review_config.stem, yaml.safe_load((workspace / cfg.review_config).read_text())
    )
    run_card = workspace / review.out_dir / "run.json"
    if not (workspace / review.prelabels).is_file() or not run_card.is_file():
        print(
            f"bfcv run: no pre-labels in {review.out_dir}; run {review.name} first", file=sys.stderr
        )
        return 1
    saved = tr.load_session_file(workspace / review.clicks)
    if saved is None:
        print(f"bfcv run: no checked labels in {review.clicks}; `bfcv teams {review.name}`",
              file=sys.stderr)  # fmt: skip
        return 1
    left = dict(json.loads((workspace / review.sides).read_text())) | dict(saved.get("left", {}))
    prelabels = pd.read_parquet(workspace / review.prelabels)
    labelled = tr.with_labels(prelabels, tr.checked_labels(saved), left)
    card = json.loads(run_card.read_text())
    pieces = card["set_pieces"]
    placed_by, now = card.get("calibration"), calibration_key(review, workspace)
    if placed_by is None:
        print(f"bfcv run: {review.out_dir}/run.json does not say which calibration placed "
              "the pre-labels; if it changed since, run the review again",
              file=sys.stderr)  # fmt: skip
    elif placed_by != now:
        print(f"bfcv run: the calibration of {review.name} changed since its pre-labels were "
              f"placed; run `bfcv run {review.name}` again", file=sys.stderr)  # fmt: skip
        return 1
    if cfg.attacks == "events":
        attacks = {(p["half"], p["set_piece"]): pr.attacks_from_event(p["team"]) for p in pieces}
    elif cfg.attacks == "review":
        attacks = {(p["half"], p["set_piece"]): p["attacks"] for p in pieces if "attacks" in p}
    else:
        csv = pd.read_csv(workspace / cfg.attacks)
        attacks = {(str(r.half), str(r.set_piece)): str(r.attacks) for r in csv.itertuples()}
    confirmed = {k for k, v in saved["frames"].items() if v.get("confirmed")}
    try:
        match = video_root(workspace / ".env") / review.match_dir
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
        try:
            a = pr.analyse_kick(objects, attacks[key], cfg.pitch_control, cfg.display_grid_m,
                                cfg.levels, cfg.marked_within_m,
                                pr.kick_spot(objects, attacks[key], p["kind"]))  # fmt: skip
        except EmptyTeamError:
            skipped.append(f"{p['half']} {p['set_piece']} (a side without a checked player)")
            continue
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
                "calibration_drift_m": float(p.get("drift_m", np.nan)),
            }
        )  # fmt: skip
        if cfg.show_frames:
            image = cv2.imread(str(workspace / review.frame_image(p["half"], p["frame"])))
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
            after = pilot_after_kick(cfg, review, videos, fps, near_rows, checked,
                                      out / "after_kick", workspace)  # fmt: skip
        except (RuntimeError, soccertrack_calibration.CalibrationRefused) as e:
            print(f"bfcv run: {e}", file=sys.stderr)
            return 1
    for r in rows:
        ak = after.get((r["half"], r["set_piece"]))
        if ak is None or ak.curve["box_control"].isna().all():
            r |= {"control_peak": np.nan, "control_peak_s": np.nan, "tracked_share": np.nan}
            continue
        peak = ak.curve.loc[ak.curve["box_control"].idxmax()]
        r |= {"control_peak": float(peak["box_control"]), "control_peak_s": float(peak["t_s"]),
              "tracked_share": ak.tracked_share}  # fmt: skip
    full = pd.DataFrame(rows)[[*pr.SET_PIECE_COLUMNS, *pr.CSV_EXTRA_COLUMNS]]
    table = full[pr.SET_PIECE_COLUMNS]
    out.mkdir(parents=True, exist_ok=True)
    full.to_csv(out / "set_pieces.csv", index=False)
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
        k: attacked_end_boxes(players, goal)
        for k, (players, _, goal) in checked.items()
        if k in near_keys
    }
    doc = pilot_report_doc(
        cfg.title, subtitle, cfg.source_note, table, analyses, after,
        {k: f for k, f in frames.items() if k in near_keys} if cfg.show_frames else {},
        kick_boxes, out,
        cfg.clips.margin_px if cfg.clips is not None else 40,
    )  # fmt: skip
    pages = write_report_html(doc, out)
    from bfcv.render.pdf import chrome_binary

    pdf_line = print_report_pdf(out, chrome_binary())
    revision = code_revision()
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
