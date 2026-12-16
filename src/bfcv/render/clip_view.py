"""The clip viewer: one engine run folder in, an annotated MP4, an HTML page and their
provenance out (``docs/plans/ACTIVE.md``, step 2.5, section 5.14).

The viewer reads the run's contract tables (``bfcv.engine.schema``) and its analyst
exports; it runs no model and changes no value. ``load_run`` checks what it reads: the
video must still have the fingerprint the run recorded and a registry row that allows
analysis, and an export must still have the SHA-256 ``run.json`` recorded (else it is
stale). ``overlays`` gives one ``FrameOverlay`` per processed frame; ``render_mp4`` burns
them into an H.264 MP4 with one video frame per processed frame, in frame order, so the
MP4's k-th frame (from 0) is processed frame ``first + k``. ``write_view`` writes the MP4,
the page (``bfcv.render.clip_page``) and ``view.json`` into ``<run>/view/``.

On the picture: each ``tracks`` row as a foot ellipse in its team colour with its track
id (an id, never a player), dashed when interpolated; the controller marked above the
box; the ball as a ring when observed, dashed when bridged, a cross when the possession
stage rejected it, nothing when missing. Above the picture a strip gives time, frame,
shot, view state, team possession and reason, ball, calibration and evidence.

Core dependencies only (OpenCV, NumPy, pandas), like the engine's core.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from bfcv import registry
from bfcv.engine import exports, schema
from bfcv.engine.run import RUN_FILE, SOURCE_FILE, STAGE_CARD
from bfcv.eval.results import Revision
from bfcv.render.theme import Theme
from bfcv.video import video_fingerprint

# Bump when the outputs' content or layout changes.
VIEW_VERSION = "1"
VIEW_DIR = "view"
CLIP_FILE = "clip.mp4"
PAGE_FILE = "index.html"
CARD_FILE = "view.json"
REQUIRED = ("frames", "shots")
OPTIONAL = ("tracks", "ball", "calibration", "possession")
DEFAULT_WIDTH_PX = 1280
# Text and marks on the picture: ``#rrggbb`` theme colours as OpenCV BGR.
REJECTED_HEX = "#D55E00"  # Okabe-Ito vermillion
REFEREE_HEX = "#9a9a9a"
UNKNOWN_HEX = "#f2f2f2"


class ViewError(ValueError):
    """A run folder, range or video the viewer cannot show."""


# ---------------------------------------------------------------------------------------
# Loading


@dataclass(frozen=True)
class RunView:
    """What the viewer reads from one run folder.

    Attributes:
        run_dir: the run folder.
        run_id: the run's id.
        video: the source video, resolved under ``VIDEO_LOCAL_DIR``.
        source: ``source.json``.
        fps: the processed frame rate.
        frames, shots: the required tables.
        tracks, ball, possession: the tables, or None where the run did not write them.
        calibration_valid: the ``calibration`` table's ``valid`` by frame, or None.
        spans, stats, quality: the three exports, or None.
        commercial_status: the run's, from ``run.json``.
        redistribution: the footage registry row's redistribution permission.
        read: every table and export file read (relative to the run folder) and its
            SHA-256.
    """

    run_dir: Path
    run_id: str
    video: Path
    source: Mapping[str, Any]
    fps: float
    frames: pd.DataFrame
    shots: pd.DataFrame
    tracks: pd.DataFrame | None
    ball: pd.DataFrame | None
    calibration_valid: pd.Series | None
    possession: pd.DataFrame | None
    spans: pd.DataFrame | None
    stats: Mapping[str, Any] | None
    quality: Mapping[str, Any] | None
    commercial_status: str
    redistribution: str
    read: Mapping[str, str]


def sha256_file(path: Path) -> str:
    return registry.file_sha256(path)


def _json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError as err:
        raise ViewError(f"{path.parent}: no {path.name}; not an engine run folder") from err


def table_dirs(run_dir: Path, card: Mapping[str, Any]) -> dict[str, Path]:
    """Each table the run's stages wrote, by name, mapped to its stage folder (from the
    stage cards)."""
    out: dict[str, Path] = {}
    for rec in card.get("stages", []):
        stage_dir = run_dir / str(rec["name"])
        stage_card = stage_dir / STAGE_CARD
        if not stage_card.is_file():
            raise ViewError(f"{stage_dir}: no {STAGE_CARD}; the run is incomplete")
        for table in json.loads(stage_card.read_text()).get("tables", []):
            out[str(table)] = stage_dir
    return out


def load_run(run_dir: Path, video_root: Path, registry_dir: Path) -> RunView:
    """The run in ``run_dir``, checked.

    Raises:
        ViewError: if the folder is not a run, a required table is missing, the video is
            missing or changed, or an export is stale.
        registry.RegistryError: if the video has no registry row or may not be analysed.
        schema.SchemaError: if a table breaks its contract.
    """
    card = _json(run_dir / RUN_FILE)
    source = _json(run_dir / SOURCE_FILE)
    dirs = table_dirs(run_dir, card)
    read: dict[str, str] = {}

    def table(name: str) -> pd.DataFrame | None:
        if name not in dirs:
            return None
        path = schema.table_path(dirs[name], name)
        if not path.is_file():
            raise ViewError(f"{path} is missing; rerun the engine")
        read[path.relative_to(run_dir).as_posix()] = sha256_file(path)
        return schema.read_table(name, dirs[name])

    required = {}
    for name in REQUIRED:
        df = table(name)
        if df is None:
            raise ViewError(f"{run_dir.name}: no {name} table; the viewer needs {REQUIRED}")
        required[name] = df
    tracks, ball, calibration, poss = (table(n) for n in OPTIONAL)

    video = video_root / str(source["path"])
    if not video.is_file():
        raise ViewError(f"video not found: {video}")
    if video_fingerprint(video) != source["fingerprint"]:
        raise ViewError(f"{video}: its fingerprint differs from the run's; the video changed")
    row = registry.footage_for(video, video_root, registry.load_registry(registry_dir))
    registry.require_analysis(row)

    spans = stats = quality = None
    recorded = (card.get("exports") or {}).get("files", {})
    for name, sha in recorded.items():
        path = run_dir / name
        if not path.is_file():
            raise ViewError(f"{path} is missing; rerun the engine")
        if sha256_file(path) != sha:
            raise ViewError(f"{path}: SHA-256 differs from run.json; the export is stale")
        read[name] = sha
    if exports.SPANS_FILE in recorded:
        spans = exports.read_spans(run_dir / exports.SPANS_FILE)
    if exports.STATS_FILE in recorded:
        stats = json.loads((run_dir / exports.STATS_FILE).read_text())
    if exports.QUALITY_FILE in recorded:
        quality = json.loads((run_dir / exports.QUALITY_FILE).read_text())

    calib = None
    if calibration is not None:
        calib = calibration.set_index("frame")["valid"].astype(bool)
    return RunView(
        run_dir=run_dir,
        run_id=str(card["run_id"]),
        video=video,
        source=source,
        fps=float(source["processed_fps"]),
        frames=required["frames"].sort_values("frame").reset_index(drop=True),
        shots=required["shots"].sort_values("first_frame").reset_index(drop=True),
        tracks=tracks,
        ball=ball,
        calibration_valid=calib,
        possession=poss,
        spans=spans,
        stats=stats,
        quality=quality,
        commercial_status=str(card.get("commercial_status", "unknown")),
        redistribution=row.redistribution,
        read=dict(sorted(read.items())),
    )


def frame_range(view: RunView, start_s: float | None, end_s: float | None) -> tuple[int, int]:
    """The first and last processed frame with ``start_s <= t_s < end_s`` (None: the
    run's start or end; an end past the run is the run's end).

    Raises:
        ViewError: if no frame is in the range.
    """
    t = view.frames["t_s"].to_numpy(float)
    f = view.frames["frame"].to_numpy(np.int64)
    lo = -math.inf if start_s is None else start_s
    hi = math.inf if end_s is None else end_s
    inside = (t >= lo) & (t < hi)
    if not inside.any():
        span = f"{t[0]:.2f} to {t[-1]:.2f} s" if len(t) else "no frame"
        raise ViewError(f"no frame from {start_s} to {end_s} s: the run spans {span}")
    return int(f[inside][0]), int(f[inside][-1])


# ---------------------------------------------------------------------------------------
# Overlays


@dataclass(frozen=True)
class Person:
    """One ``tracks`` row: image foot point and box size, pitch metres or None."""

    track_id: int
    team: str
    role: str
    foot_x: float
    foot_y: float
    box_w: float
    box_h: float
    interpolated: bool
    pitch_x: float | None
    pitch_y: float | None


@dataclass(frozen=True)
class FrameOverlay:
    """Everything drawn for one processed frame. Possession fields are None when the run
    has no ``possession`` table; ball fields when it has no ``ball`` table or the ball is
    missing; ``calib_valid`` when neither ``calibration`` nor ``ball`` says."""

    frame: int
    source_frame: int
    t_s: float
    shot_id: int
    shot_type: str
    view_state: str | None
    team_possession: str | None
    reason: str | None
    ball_obs: str | None
    ball_state: str | None
    ball_x: float | None
    ball_y: float | None
    ball_d: float | None
    ball_pitch: tuple[float, float] | None
    calib_valid: bool | None
    evidence: str | None
    controller: int | None
    people: tuple[Person, ...]


def _opt(v: Any) -> float | None:
    return None if v is None or pd.isna(v) else float(v)


def _people(tracks: pd.DataFrame | None, first: int, last: int) -> dict[int, tuple[Person, ...]]:
    if tracks is None:
        return {}
    t = tracks[(tracks["frame"] >= first) & (tracks["frame"] <= last)]
    out: dict[int, list[Person]] = {}
    for r in t.itertuples(index=False):
        out.setdefault(int(r.frame), []).append(
            Person(
                track_id=int(r.track_id),
                team=str(r.team),
                role=str(r.role),
                foot_x=float(r.foot_x_px),
                foot_y=float(r.foot_y_px),
                box_w=float(r.x2_px - r.x1_px),
                box_h=float(r.y2_px - r.y1_px),
                interpolated=r.pos_source == "interpolated",
                pitch_x=_opt(r.pitch_x_m),
                pitch_y=_opt(r.pitch_y_m),
            )
        )
    return {f: tuple(sorted(p, key=lambda q: q.track_id)) for f, p in out.items()}


def overlays(view: RunView, first: int, last: int) -> list[FrameOverlay]:
    """One overlay per processed frame from ``first`` to ``last``, in frame order."""
    fr = view.frames[(view.frames["frame"] >= first) & (view.frames["frame"] <= last)]
    fnum = fr["frame"].to_numpy(np.int64)
    s = view.shots
    pos = np.searchsorted(s["first_frame"].to_numpy(np.int64), fnum, side="right") - 1
    if (pos < 0).any() or (fnum > s["last_frame"].to_numpy(np.int64)[pos]).any():
        raise ViewError("a frame is in no shot")
    shot_id = s["shot_id"].to_numpy(np.int64)[pos]
    shot_type = s["shot_type"].to_numpy(str)[pos]
    poss = view.possession.set_index("frame") if view.possession is not None else None
    ball = view.ball.set_index("frame") if view.ball is not None else None
    people = _people(view.tracks, first, last)
    out = []
    for i, r in enumerate(fr.itertuples(index=False)):
        f = int(r.frame)
        p = poss.loc[f] if poss is not None else None
        b = ball.loc[f] if ball is not None else None
        calib: bool | None = None
        if view.calibration_valid is not None:
            calib = bool(view.calibration_valid.loc[f])
        elif b is not None:
            calib = bool(b["calib_valid"])
        state = None if b is None else str(b["ball_state"])
        seen = state is not None and state != "missing"
        reliable = b is not None and bool(b["projection_reliable"])
        ctrl = (
            None
            if p is None or pd.isna(p["controller_track_id"])
            else int(p["controller_track_id"])
        )
        out.append(
            FrameOverlay(
                frame=f,
                source_frame=int(r.source_frame),
                t_s=float(r.t_s),
                shot_id=int(shot_id[i]),
                shot_type=str(shot_type[i]),
                view_state=None if p is None else str(p["view_state"]),
                team_possession=None if p is None else str(p["team_possession"]),
                reason=None if p is None else str(p["reason"]),
                ball_obs=None if p is None else str(p["ball_obs"]),
                ball_state=state,
                ball_x=float(b["x_px"]) if seen else None,
                ball_y=float(b["y_px"]) if seen else None,
                ball_d=float(b["diameter_px"]) if seen else None,
                ball_pitch=(float(b["pitch_x_m"]), float(b["pitch_y_m"])) if reliable else None,
                calib_valid=calib,
                evidence=None if p is None else str(p["evidence_mode"]),
                controller=ctrl,
                people=people.get(f, ()),
            )
        )
    return out


# ---------------------------------------------------------------------------------------
# Drawing


def bgr(hex_colour: str) -> tuple[int, int, int]:
    h = hex_colour.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def team_bgr(team: str, theme: Theme) -> tuple[int, int, int]:
    if team in theme.team:
        return bgr(theme.team[team])
    return bgr(REFEREE_HEX if team == "referee" else UNKNOWN_HEX)


def strip_height(width_px: int) -> int:
    """The strip's height above a picture ``width_px`` wide: even, at least 24 px."""
    h = max(24, round(width_px * 0.03))
    return h + h % 2


def picture_size(width_px: int, src_w: int, src_h: int) -> tuple[int, int]:
    """The scaled picture's width and height, both even."""
    w = width_px - width_px % 2
    h = round(src_h * w / src_w)
    return w, h + h % 2


def ball_radius(diameter_px: float | None, scale: float) -> int:
    """The ball ring's radius on the scaled picture: a little outside the ball."""
    d = 0.0 if diameter_px is None else diameter_px
    return max(5, round(d * scale / 2) + 3)


def _dashed_ellipse(
    img: np.ndarray, c: tuple[int, int], axes: tuple[int, int], colour, thick: int
) -> None:
    pts = cv2.ellipse2Poly(c, axes, 0, 0, 360, 10)
    for k in range(0, len(pts) - 1, 2):
        cv2.line(img, tuple(pts[k]), tuple(pts[k + 1]), colour, thick, cv2.LINE_AA)


def _label(ov: FrameOverlay) -> tuple[str, str, str]:
    left = f"{ov.t_s:8.2f} s   frame {ov.frame}   shot {ov.shot_id} {ov.shot_type}"
    if ov.team_possession is None:
        mid = "possession: not run"
    elif ov.view_state != "live":
        mid = f"{ov.view_state}: no possession"
    else:
        team = {"A": "Team A", "B": "Team B"}.get(ov.team_possession, ov.team_possession)
        mid = team if ov.reason == ov.team_possession else f"{team}   {ov.reason}"
    ball = ov.ball_obs or ov.ball_state or "n/a"
    calib = "n/a" if ov.calib_valid is None else ("ok" if ov.calib_valid else "invalid")
    right = f"ball {ball}   calib {calib}   evidence {ov.evidence or 'n/a'}"
    return left, mid, right


def draw_frame(image: np.ndarray, ov: FrameOverlay, width_px: int, theme: Theme) -> np.ndarray:
    """``image`` (the frame's source pixels) scaled to ``width_px`` under the strip, with
    the overlay drawn on it."""
    src_h, src_w = image.shape[:2]
    w, h = picture_size(width_px, src_w, src_h)
    s = w / src_w
    pic = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    thick = max(1, round(w / 640))
    for p in ov.people:
        c = (round(p.foot_x * s), round(p.foot_y * s))
        axes = (max(4, round(p.box_w * s * 0.55)), max(2, round(p.box_w * s * 0.18)))
        colour = team_bgr(p.team, theme)
        line = 1 if p.box_h * s < 40 else 2  # thin on small people (wide or far views)
        if p.interpolated:
            _dashed_ellipse(pic, c, axes, colour, line)
        else:
            cv2.ellipse(pic, c, axes, 0, 0, 360, colour, line, cv2.LINE_AA)
        font = min(0.5, max(0.3, p.box_h * s / 90))
        label = (c[0] - axes[0], c[1] + axes[1] + round(24 * font))
        cv2.putText(pic, f"#{p.track_id}", label, cv2.FONT_HERSHEY_SIMPLEX, font, colour, 1,
                    cv2.LINE_AA)  # fmt: skip
        if ov.controller == p.track_id:
            top = round((p.foot_y - p.box_h) * s) - 4
            a = max(5, round(6 * w / 1280))
            tri = np.array([[c[0] - a, top - 2 * a], [c[0] + a, top - 2 * a], [c[0], top]])
            cv2.fillPoly(pic, [tri.astype(np.int32)], colour, cv2.LINE_AA)
    if ov.ball_x is not None and ov.ball_y is not None:
        c = (round(ov.ball_x * s), round(ov.ball_y * s))
        r = ball_radius(ov.ball_d, s)
        white = (242, 242, 242)
        if ov.ball_obs == "rejected":
            red = bgr(REJECTED_HEX)
            cv2.line(pic, (c[0] - r, c[1] - r), (c[0] + r, c[1] + r), red, thick + 1, cv2.LINE_AA)
            cv2.line(pic, (c[0] - r, c[1] + r), (c[0] + r, c[1] - r), red, thick + 1, cv2.LINE_AA)
        elif ov.ball_state == "bridged":
            _dashed_ellipse(pic, c, (r, r), white, thick + 1)
        else:
            cv2.circle(pic, c, r, (0, 0, 0), thick + 3, cv2.LINE_AA)
            cv2.circle(pic, c, r, white, thick + 1, cv2.LINE_AA)
    sh = strip_height(width_px)
    strip = np.empty((sh, w, 3), np.uint8)
    strip[:] = bgr(theme.background)
    text = bgr(theme.text)
    left, mid, right = _label(ov)
    chip = None
    if ov.team_possession in ("A", "B") and ov.view_state == "live":
        chip = team_bgr(ov.team_possession, theme)
    font, margin, gap, box = cv2.FONT_HERSHEY_SIMPLEX, round(sh * 0.4), round(sh * 0.9), sh // 2
    f = sh / 64
    widths = [cv2.getTextSize(x, font, f, 1)[0][0] for x in (left, mid, right)]
    room = w - 2 * margin - 2 * gap - box - gap // 3
    if sum(widths) > room:  # shrink the text to fit the strip
        f *= room / sum(widths)
        widths = [cv2.getTextSize(x, font, f, 1)[0][0] for x in (left, mid, right)]
    base = round(sh / 2 + cv2.getTextSize("0", font, f, 1)[0][1] / 2)
    x = margin
    cv2.putText(strip, left, (x, base), font, f, text, 1, cv2.LINE_AA)
    x += widths[0] + gap
    if chip is not None:
        cv2.rectangle(strip, (x, (sh - box) // 2), (x + box, (sh + box) // 2), chip, -1)
    x += box + gap // 3
    cv2.putText(strip, mid, (x, base), font, f, text, 1, cv2.LINE_AA)
    cv2.putText(strip, right, (w - margin - widths[2], base), font, f, text, 1, cv2.LINE_AA)
    return np.vstack([strip, pic])


# ---------------------------------------------------------------------------------------
# The MP4


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """An MP4 writer: H.264 where OpenCV has it (plays in a browser), else MPEG-4."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for code in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*code), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise ViewError(f"cannot open a video writer for {path}")


def _images(video: Path, source_frames: Sequence[int]) -> Iterator[np.ndarray]:
    """The decoded frames ``source_frames`` (0-based, never going back; a frame may
    repeat when the processed rate is above the native one)."""
    from bfcv.engine.detect import read_frames

    if list(source_frames) != sorted(source_frames):
        raise ViewError("source frames must not go back in time")
    unique = sorted(set(source_frames))
    decoded = zip(unique, read_frames(video, unique, "seek"), strict=True)
    current, image = None, None
    for sf in source_frames:
        while current != sf:
            current, image = next(decoded)
        yield image  # type: ignore[misc]


def render_mp4(
    view: RunView, ovs: Sequence[FrameOverlay], out: Path, width_px: int, theme: Theme | None = None
) -> int:
    """Write ``ovs`` as an MP4 at the run's processed frame rate, one video frame per
    overlay, written to a partial file first. Returns the number of frames written."""
    from bfcv.render.theme import DARK

    theme = theme or DARK
    w, h = picture_size(width_px, int(view.source["width_px"]), int(view.source["height_px"]))
    size = (w, h + strip_height(width_px))
    partial = out.with_name(f".{out.name}.partial.mp4")
    writer = open_writer(partial, view.fps, size)
    n = 0
    try:
        for ov, image in zip(ovs, _images(view.video, [o.source_frame for o in ovs]), strict=True):
            frame = draw_frame(image, ov, width_px, theme)
            if (frame.shape[1], frame.shape[0]) != size:
                raise ViewError(f"frame {ov.frame}: picture size differs from source.json")
            writer.write(frame)
            n += 1
    finally:
        writer.release()
    os.replace(partial, out)
    return n


# ---------------------------------------------------------------------------------------
# Outputs


def write_view(
    view: RunView,
    first: int,
    last: int,
    out_dir: Path,
    width_px: int,
    revision: Revision,
    theme: Theme | None = None,
) -> Path:
    """The MP4, the page and ``view.json`` for frames ``first`` to ``last`` in
    ``out_dir``; returns the card's path."""
    from bfcv.render import clip_page
    from bfcv.render.theme import DARK

    theme = theme or DARK
    ovs = overlays(view, first, last)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = render_mp4(view, ovs, out_dir / CLIP_FILE, width_px, theme)
    page = out_dir / PAGE_FILE
    partial = out_dir / f".{PAGE_FILE}.partial"
    partial.write_text(clip_page.page_html(view, ovs, CLIP_FILE, theme))
    os.replace(partial, page)
    end = ovs[-1].t_s + _last_duration(view, ovs[-1].frame)
    card = {
        "view_version": VIEW_VERSION,
        "schema_version": schema.SCHEMA_VERSION,
        "run_id": view.run_id,
        "range": {
            "first_frame": first,
            "last_frame": last,
            "n_frames": n,
            "start_t_s": ovs[0].t_s,
            "end_t_s": end,
        },
        "width_px": width_px,
        "commit": revision.commit,
        "dirty": revision.dirty,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "video": {"path": view.source["path"], "fingerprint": view.source["fingerprint"]},
        "read": dict(view.read),
        "outputs": {CLIP_FILE: sha256_file(out_dir / CLIP_FILE), PAGE_FILE: sha256_file(page)},
        "commercial_status": view.commercial_status,
        "redistribution": view.redistribution,
    }
    path = out_dir / CARD_FILE
    path.write_text(json.dumps(card, indent=2) + "\n")
    return path


def _last_duration(view: RunView, frame: int) -> float:
    """The frame's duration: up to the next frame's time, or one processed frame period
    after the run's last frame (``bfcv.engine.possession.frame_durations``)."""
    t = view.frames.set_index("frame")["t_s"]
    nxt = t.index.searchsorted(frame, side="right")
    return float(t.iloc[nxt] - t.loc[frame]) if nxt < len(t) else 1.0 / view.fps
