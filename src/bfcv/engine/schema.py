"""Data contracts v1: the tables engine stages exchange (``docs/plans/ACTIVE.md``).

A stage writes and reads only these tables, through ``write_table`` and ``read_table``,
which validate every column. A breaking change bumps ``SCHEMA_VERSION``; a file written
under another version is refused, never silently reinterpreted.

Conventions:

- ``frame`` is the 1-based index of the processed (resampled) frame; ``source_frame`` the
  0-based index among the frames the decoder gives (after the container's edit list, so
  it can differ from the container's own frame count); ``t_s`` the source video time in
  seconds, the decoded presentation time. ``frames`` (written by ingest) maps one to the
  others; a frame's ``shot_id`` is the shot whose ``first_frame..last_frame`` holds it.
- Image coordinates are pixels of the source frame. Pitch coordinates are metres with
  the origin at a corner: ``x`` along the touchline (0 to 105), ``y`` across (0 to 68).
  Raw coordinates are stored; an "attacking left to right" view is derived, never stored.
- Unknown is a value. A frame without a valid calibration has null pitch coordinates; a
  missing ball has null image coordinates; a track id is never a player identity.
- Identity is built in two steps. ``tracklets`` (the tracking stage) holds what a tracker
  followed inside one shot: every row is one detection (``det_id``), a ``track_id``
  never spans two shots and is never reused within a run. ``tracks`` (the assembly
  stage, step 1.7a, with calibration and teams) links tracklets into tracks and fills
  short gaps; an observed row keeps the ``tracklet_id`` and ``det_id`` it came from, an
  interpolated row has neither.
- Columns ending in ``_raw`` are uncalibrated model scores, not probabilities.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_VERSION = 1
SUFFIX = ".parquet"
_META_TABLE = b"bfcv.table"
_META_VERSION = b"bfcv.schema_version"

KINDS = ("int", "float", "str", "bool")
_ARROW = {"int": pa.int64(), "float": pa.float64(), "str": pa.string(), "bool": pa.bool_()}


class SchemaError(ValueError):
    """A table does not match its contract."""


@dataclass(frozen=True)
class Column:
    """One column of a contract table.

    Attributes:
        name: column name.
        kind: ``int``, ``float``, ``str`` or ``bool``.
        nullable: whether a value may be missing.
        choices: the allowed values of a ``str`` column; None for any string.
        min_value: the smallest allowed value of a number column; None for no bound.
    """

    name: str
    kind: str
    nullable: bool = False
    choices: tuple[str, ...] | None = None
    min_value: float | None = None


@dataclass(frozen=True)
class Table:
    """A contract table: its columns, the columns that identify a row, and the column
    pairs that are both null or both set."""

    name: str
    columns: tuple[Column, ...]
    key: tuple[str, ...]
    pairs: tuple[tuple[str, str], ...] = ()

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.columns]

    def arrow_schema(self) -> pa.Schema:
        fields = [pa.field(c.name, _ARROW[c.kind], nullable=c.nullable) for c in self.columns]
        meta = {_META_TABLE: self.name.encode(), _META_VERSION: str(SCHEMA_VERSION).encode()}
        return pa.schema(fields, metadata=meta)


SHOT_TYPES = ("main_wide", "close", "other", "unknown")
DETECTION_CLASSES = ("player", "goalkeeper", "referee", "ball", "other")
ROLES = ("player", "goalkeeper", "referee", "unknown")
TEAMS = ("A", "B", "referee", "unknown")
POS_SOURCES = ("observed", "interpolated")
BALL_STATES = ("observed", "bridged", "missing")
CALIBRATION_SOURCES = ("keyframe", "propagated", "none")
# Why a frame has its calibration or none (``calibration``, step 1.7).
CALIBRATION_REASONS = (
    "ok",
    "not_main_camera",
    "no_key_frame",
    "motion_break",
    "carry_limit",
    "motion_suspect",
)
# What became of a key frame's own TVCalib fit.
KEY_STATUSES = ("accepted", "failed", "loss_guard", "consistency_guard")
# Possession (``docs/possession.md``, step 2.1): three dimensions kept apart. A: what the
# video shows; B: what the match and the ball do; C: who has the ball.
VIEW_STATES = ("live", "replay", "other_view", "unknown")
PLAY_STATES = ("in_play", "stopped", "unknown")
BALL_OBS = ("observed", "missing", "rejected")
BALL_HEIGHTS = ("ground", "in_flight", "unknown")
BALL_CONTROL = ("player", "contested", "loose", "unknown")
TEAM_POSSESSION = ("A", "B", "contested", "unattributed", "unknown", "none")
EVIDENCE_MODES = ("spatial", "image", "none")
DIST_UNITS = ("m", "px_norm", "none")
POSSESSION_REASONS = (
    "non_live_view",
    "after_cut",
    "control_established",
    "control_held",
    "teammate_control",
    "opponent_control",
    "controller_track_changed",
    "pass_or_flight",
    "loose_within_limit",
    "loose_expired",
    "flight_expired",
    "contested",
    "ball_missing_hold",
    "ball_missing_expired",
    "ball_rejected",
    "controller_team_unknown",
    "calibration_invalid",
    "stoppage_out_of_line",
    "stoppage_restart",
    "no_candidate",
)
# How a possession span ends (``possession_spans``, step 2.4): the reason code of the next
# frame of its shot, or the end of its shot (a cut) or of the run.
SPAN_END_REASONS = (*POSSESSION_REASONS, "shot_end", "run_end")
# Why a tracklet has its team (``tracklet_teams``): by kit, as a referee (detector class or
# referee kit), as a keeper by the side vote; or why it has none.
TEAM_REASONS = (
    "kit",
    "referee_class",
    "referee_kit",
    "keeper_side",
    "few_crops",
    "low_margin",
    "outlier",
    "no_fit",
)
TEAM_UNKNOWN_REASONS = ("few_crops", "low_margin", "outlier", "no_fit")
# Why a ``tracks`` row has its team: its tracklet's reason, or ``linked`` when an unknown
# tracklet took the one team of the tracklets it was linked with (step 1.7a).
TRACK_TEAM_REASONS = (*TEAM_REASONS, "linked")
# The image-to-pitch homography, row-major.
H_COLUMNS = tuple(f"h{r}{c}" for r in range(3) for c in range(3))
# The camera motion: the homography from the previous processed frame's pixels to this
# frame's, row-major.
M_COLUMNS = tuple(f"m{r}{c}" for r in range(3) for c in range(3))


def _frame_columns() -> tuple[Column, ...]:
    return (
        Column("run_id", "str"),
        Column("frame", "int", min_value=1),
        Column("source_frame", "int", min_value=0),
        Column("t_s", "float", min_value=0.0),
        Column("shot_id", "int", min_value=0),
    )


def _box_columns() -> tuple[Column, ...]:
    return tuple(Column(n, "float") for n in ("x1_px", "y1_px", "x2_px", "y2_px"))


def _pitch_columns() -> tuple[Column, ...]:
    return (
        Column("pitch_x_m", "float", nullable=True),
        Column("pitch_y_m", "float", nullable=True),
    )


# The time base, written by ingest before shots exist: the one table without shot_id.
FRAMES = Table(
    "frames",
    (
        Column("run_id", "str"),
        Column("frame", "int", min_value=1),
        Column("source_frame", "int", min_value=0),
        Column("t_s", "float", min_value=0.0),
    ),
    key=("frame",),
)

SHOTS = Table(
    "shots",
    (
        Column("run_id", "str"),
        Column("shot_id", "int", min_value=0),
        Column("first_frame", "int", min_value=1),
        Column("last_frame", "int", min_value=1),
        Column("first_source_frame", "int", min_value=0),
        Column("last_source_frame", "int", min_value=0),
        Column("shot_type", "str", choices=SHOT_TYPES),
        Column("live_candidate", "bool"),
        # The main-camera signals (``bfcv.shots``), medians over the sampled frames:
        # share of pitch-coloured pixels, median player box height as a share of the
        # frame height, and player boxes per frame. Null when not measured.
        Column("green_share", "float", min_value=0.0),
        Column("box_height_share", "float", nullable=True, min_value=0.0),
        Column("n_boxes", "float", nullable=True, min_value=0.0),
    ),
    key=("shot_id",),
)

DETECTIONS = Table(
    "detections",
    (
        *_frame_columns(),
        Column("det_id", "int", min_value=0),
        Column("cls", "str", choices=DETECTION_CLASSES),
        *_box_columns(),
        Column("score_raw", "float"),
        Column("detector_sha", "str"),
    ),
    key=("frame", "det_id"),
)

TRACKLETS = Table(
    "tracklets",
    (
        *_frame_columns(),
        # Unique within a run; one shot only.
        Column("track_id", "int", min_value=0),
        # The ``detections`` row (same frame) this box is.
        Column("det_id", "int", min_value=0),
        # One role per tracklet: the score-weighted vote of its boxes' classes.
        Column("role", "str", choices=ROLES),
        *_box_columns(),
        Column("foot_x_px", "float"),
        Column("foot_y_px", "float"),
        Column("score_raw", "float"),
        # Given to the tracklet after the tracker ran: a box from the frames before the
        # tracker confirmed the track (``bfcv.engine.track``). Still an observed box.
        Column("backfilled", "bool"),
    ),
    key=("frame", "track_id"),
)

# Written by the teams stage (step 1.6, section 5.5): one row per tracklet, like ``shots``
# a table of entities with frame ranges; with the stage's ``split`` (section 5.18) one row per
# part of a tracklet cut where its kit changes, the parts' frames disjoint. ``role`` is the
# stage's (a keeper found by the keeper rule); ``tracklets.role`` keeps the detector's vote.
# A and B hold within a run.
TRACKLET_TEAMS = Table(
    "tracklet_teams",
    (
        Column("run_id", "str"),
        Column("shot_id", "int", min_value=0),
        Column("track_id", "int", min_value=0),
        Column("first_frame", "int", min_value=1),
        Column("last_frame", "int", min_value=1),
        Column("team", "str", choices=TEAMS),
        Column("role", "str", choices=ROLES),
        # The margin between the two team prototypes, in [0, 1]; null without a feature.
        Column("team_conf_raw", "float", nullable=True, min_value=0.0),
        Column("reason", "str", choices=TEAM_REASONS),
        Column("n_crops", "int", min_value=0),
        Column("fitted", "bool"),
    ),
    key=("track_id", "first_frame"),
)

TRACKS = Table(
    "tracks",
    (
        *_frame_columns(),
        Column("track_id", "int", min_value=0),
        # Links shot-local tracks across cuts when there is evidence; never an identity.
        Column("match_track_id", "int", nullable=True, min_value=0),
        # Where an observed row came from; null on an interpolated row.
        Column("tracklet_id", "int", nullable=True, min_value=0),
        Column("det_id", "int", nullable=True, min_value=0),
        Column("role", "str", choices=ROLES),
        *_box_columns(),
        Column("foot_x_px", "float"),
        Column("foot_y_px", "float"),
        *_pitch_columns(),
        Column("pos_source", "str", choices=POS_SOURCES),
        Column("team", "str", choices=TEAMS),
        Column("team_conf_raw", "float", nullable=True),
        Column("team_reason", "str", choices=TRACK_TEAM_REASONS),
        Column("calib_valid", "bool"),
        # Pitch velocity, a least-squares line over the track's positions (step 1.7a);
        # null without enough positions in the window or over the speed limit.
        Column("vx_mps", "float", nullable=True),
        Column("vy_mps", "float", nullable=True),
        Column("speed_mps", "float", nullable=True, min_value=0.0),
    ),
    key=("frame", "track_id"),
    pairs=(
        ("pitch_x_m", "pitch_y_m"),
        ("tracklet_id", "det_id"),
        ("vx_mps", "vy_mps"),
        ("vx_mps", "speed_mps"),
    ),
)

# Written by the motion stage (step 1.5): how the picture moved since the previous
# processed frame of the same shot. A shot's first frame has no motion (invalid), so
# nothing is carried across a cut.
CAMERA_MOTION = Table(
    "camera_motion",
    (
        *_frame_columns(),
        *(Column(n, "float", nullable=True) for n in M_COLUMNS),
        Column("valid", "bool"),
        Column("n_inliers", "int", min_value=0),
    ),
    key=("frame",),
)

# Written by the ball stage (step 1.5): the ball in the image, one row per processed
# frame. ``det_id`` and ``score_raw`` name the box an observed row measured; a bridged
# row is a straight line between two observed ones of the same shot. Pitch metres come
# with the assembly stage's ``ball`` table (step 1.7).
BALL_IMAGE = Table(
    "ball_image",
    (
        *_frame_columns(),
        Column("x_px", "float", nullable=True),
        Column("y_px", "float", nullable=True),
        Column("diameter_px", "float", nullable=True, min_value=0.0),
        Column("ball_state", "str", choices=BALL_STATES),
        Column("det_id", "int", nullable=True, min_value=0),
        Column("score_raw", "float", nullable=True),
    ),
    key=("frame",),
    pairs=(("x_px", "y_px"), ("det_id", "score_raw")),
)

# Written by the assembly stage (step 1.7a) from ``ball_image`` and ``calibration``.
# The pitch position is the image box's ground contact point projected onto the ground:
# wrong for a ball in the air. ``size_ratio`` is the observed diameter over the diameter
# a ball would have on the ground at that point, a signal of height (over 1 when raised).
BALL = Table(
    "ball",
    (
        *_frame_columns(),
        Column("x_px", "float", nullable=True),
        Column("y_px", "float", nullable=True),
        Column("diameter_px", "float", nullable=True, min_value=0.0),
        Column("ball_state", "str", choices=BALL_STATES),
        Column("det_id", "int", nullable=True, min_value=0),
        Column("score_raw", "float", nullable=True),
        Column("calib_valid", "bool"),
        *_pitch_columns(),
        Column("ground_assumed", "bool"),
        Column("vx_mps", "float", nullable=True),
        Column("vy_mps", "float", nullable=True),
        Column("speed_mps", "float", nullable=True, min_value=0.0),
        Column("size_ratio", "float", nullable=True, min_value=0.0),
        Column("projection_reliable", "bool"),
    ),
    key=("frame",),
    pairs=(
        ("x_px", "y_px"),
        ("pitch_x_m", "pitch_y_m"),
        ("vx_mps", "vy_mps"),
        ("vx_mps", "speed_mps"),
    ),
)

# Written by the calibration stage (step 1.7): image pixels to pitch metres (corner
# origin) per processed frame. TVCalib fits key frames; every other frame, and a rejected
# key frame, takes an accepted key frame's fit carried by the camera motion, never across
# a cut. ``key_frame`` and ``carry_s`` name the fit a homography comes from and how far it
# was carried; ``jump_m`` is the step a static pitch point makes from the previous frame
# beyond what the camera motion explains.
CALIBRATION = Table(
    "calibration",
    (
        *_frame_columns(),
        *(Column(n, "float", nullable=True) for n in H_COLUMNS),
        Column("source", "str", choices=CALIBRATION_SOURCES),
        Column("valid", "bool"),
        Column("reason", "str", choices=CALIBRATION_REASONS),
        Column("key_frame", "int", nullable=True, min_value=1),
        Column("carry_s", "float", nullable=True, min_value=0.0),
        Column("key_status", "str", nullable=True, choices=KEY_STATUSES),
        Column("loss", "float", nullable=True),
        Column("jump_m", "float", nullable=True, min_value=0.0),
    ),
    key=("frame",),
    pairs=(("key_frame", "carry_s"),),
)

# Written by the possession stage (step 2.2, ``docs/possession.md`` section 8): one row per
# processed frame. ``dur_s`` is the frame's share of source time, so durations of any
# column's values sum to the source duration. Distances are to the controller, or else to
# the nearest candidate (``dist``), and to the nearest opponent (``second_dist``), in
# ``dist_unit``; never metres for a ball in the air. ``conf_raw`` is a raw rule score,
# never a probability.
POSSESSION = Table(
    "possession",
    (
        *_frame_columns(),
        Column("dur_s", "float", min_value=0.0),
        Column("view_state", "str", choices=VIEW_STATES),
        Column("play_state", "str", choices=PLAY_STATES),
        Column("ball_obs", "str", choices=BALL_OBS),
        Column("ball_height", "str", choices=BALL_HEIGHTS),
        Column("ball_control", "str", choices=BALL_CONTROL),
        Column("controller_track_id", "int", nullable=True, min_value=0),
        Column("team_possession", "str", choices=TEAM_POSSESSION),
        Column("evidence_mode", "str", choices=EVIDENCE_MODES),
        Column("reason", "str", choices=POSSESSION_REASONS),
        Column("dist", "float", nullable=True, min_value=0.0),
        Column("dist_unit", "str", choices=DIST_UNITS),
        Column("second_dist", "float", nullable=True, min_value=0.0),
        Column("rel_speed", "float", nullable=True, min_value=0.0),
        Column("conf_raw", "float", nullable=True),
    ),
    key=("frame",),
)

# Analyst export (step 2.4, ``docs/possession.md`` section 8), written as CSV beside
# ``run.json``: one row per maximal run of frames of one shot with one team possession
# value, so the spans partition the run and their ``dur_s`` sum to the source duration.
# ``end_t_s`` is exclusive (the next frame's ``t_s``, or one frame period after the last).
# The shares are of the span's time: decided in spatial or image mode, ball observed.
POSSESSION_SPANS = Table(
    "possession_spans",
    (
        Column("run_id", "str"),
        Column("span_id", "int", min_value=0),
        Column("shot_id", "int", min_value=0),
        Column("view_state", "str", choices=VIEW_STATES),
        Column("team_possession", "str", choices=TEAM_POSSESSION),
        Column("first_frame", "int", min_value=1),
        Column("last_frame", "int", min_value=1),
        Column("n_frames", "int", min_value=1),
        Column("start_t_s", "float", min_value=0.0),
        Column("end_t_s", "float", min_value=0.0),
        Column("dur_s", "float", min_value=0.0),
        Column("start_reason", "str", choices=POSSESSION_REASONS),
        Column("end_reason", "str", choices=SPAN_END_REASONS),
        Column("spatial_share", "float", min_value=0.0),
        Column("image_share", "float", min_value=0.0),
        Column("ball_observed_share", "float", min_value=0.0),
        Column("n_controllers", "int", min_value=0),
    ),
    key=("span_id",),
)

TABLES: dict[str, Table] = {
    t.name: t
    for t in (
        FRAMES,
        SHOTS,
        DETECTIONS,
        TRACKLETS,
        TRACKLET_TEAMS,
        TRACKS,
        CAMERA_MOTION,
        BALL_IMAGE,
        BALL,
        CALIBRATION,
        POSSESSION,
        POSSESSION_SPANS,
    )
}


def table_spec(name: str) -> Table:
    """The contract of table ``name``.

    Raises:
        SchemaError: if there is no such table.
    """
    if name not in TABLES:
        raise SchemaError(f"unknown table {name!r}; known: {sorted(TABLES)}")
    return TABLES[name]


def _check_kind(table: str, col: Column, series: pd.Series) -> None:
    dtype = series.dtype
    if series.isna().all():
        # No values to type (an empty table, or a column that is unknown throughout):
        # pandas holds it as object; the Arrow cast on write gives it its kind.
        return
    if col.kind == "int":
        ok = pd.api.types.is_integer_dtype(dtype)
    elif col.kind == "float":
        ok = pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
    elif col.kind == "bool":
        ok = pd.api.types.is_bool_dtype(dtype)
    else:
        ok = all(isinstance(v, str) for v in series.dropna())
    if not ok:
        raise SchemaError(f"{table}.{col.name}: expected {col.kind}, got {dtype}")


def validate(name: str, df: pd.DataFrame) -> None:
    """Check ``df`` against the contract of table ``name``: exactly its columns, their
    kinds, nulls, allowed values and lower bounds, a unique row key, paired columns that
    are null together, and the rules that keep unknown a value.

    Raises:
        SchemaError: on the first violation found.
    """
    spec = table_spec(name)
    missing = [c for c in spec.names if c not in df.columns]
    unknown = [c for c in df.columns if c not in spec.names]
    if missing or unknown:
        raise SchemaError(f"{name}: missing columns {missing}, unknown columns {unknown}")
    for col in spec.columns:
        series = df[col.name]
        _check_kind(name, col, series)
        nulls = series.isna()
        if not col.nullable and nulls.any():
            raise SchemaError(f"{name}.{col.name}: {int(nulls.sum())} null values")
        values = series[~nulls]
        if col.choices is not None:
            bad = sorted(set(values) - set(col.choices))
            if bad:
                raise SchemaError(f"{name}.{col.name}: {bad} not in {list(col.choices)}")
        if col.min_value is not None and len(values) and (values < col.min_value).any():
            raise SchemaError(f"{name}.{col.name}: values below {col.min_value}")
    if df.duplicated(list(spec.key)).any():
        raise SchemaError(f"{name}: duplicate rows for key {list(spec.key)}")
    for a, b in spec.pairs:
        if (df[a].isna() != df[b].isna()).any():
            raise SchemaError(f"{name}: {a} and {b} must be null together")
    _check_rules(name, df)


def _check_rules(name: str, df: pd.DataFrame) -> None:
    """Cross-column rules: never a pitch position without a valid calibration, never an
    image position for a missing ball, never player control without a controller."""
    if name == "shots":
        if (df["last_frame"] < df["first_frame"]).any():
            raise SchemaError("shots: last_frame before first_frame")
        if (df["last_source_frame"] < df["first_source_frame"]).any():
            raise SchemaError("shots: last_source_frame before first_source_frame")
    if name == "tracklets":
        if df.duplicated(["frame", "det_id"]).any():
            raise SchemaError("tracklets: a detection in two tracklets")
        if (df.groupby("track_id")["shot_id"].nunique() > 1).any():
            raise SchemaError("tracklets: a track_id in two shots")
        if (df.groupby("track_id")["role"].nunique() > 1).any():
            raise SchemaError("tracklets: a track_id with two roles")
    if name == "tracklet_teams":
        if (df["last_frame"] < df["first_frame"]).any():
            raise SchemaError("tracklet_teams: last_frame before first_frame")
        parts = df.sort_values(["track_id", "first_frame"])
        same = parts["track_id"].to_numpy()[1:] == parts["track_id"].to_numpy()[:-1]
        if (
            same & (parts["first_frame"].to_numpy()[1:] <= parts["last_frame"].to_numpy()[:-1])
        ).any():
            raise SchemaError("tracklet_teams: parts of a track_id overlap")
        if (same & (parts["shot_id"].to_numpy()[1:] != parts["shot_id"].to_numpy()[:-1])).any():
            raise SchemaError("tracklet_teams: a track_id in two shots")
        if ((df["team"] == "referee") != (df["role"] == "referee")).any():
            raise SchemaError("tracklet_teams: team referee exactly when role referee")
        unknown_reason = df["reason"].isin(TEAM_UNKNOWN_REASONS)
        if ((df["team"] == "unknown") != unknown_reason).any():
            raise SchemaError("tracklet_teams: team unknown exactly when the reason says why")
        if (df["team_conf_raw"] > 1.0).any():
            raise SchemaError("tracklet_teams: team_conf_raw over 1")
    if name == "tracks":
        if (df["pitch_x_m"].notna() & ~df["calib_valid"]).any():
            raise SchemaError("tracks: pitch position on a frame without a valid calibration")
        observed = df["pos_source"] == "observed"
        if (observed == df["tracklet_id"].isna()).any():
            raise SchemaError("tracks: tracklet_id must be set exactly on observed rows")
        if (~observed & df["pitch_x_m"].isna()).any():
            raise SchemaError("tracks: an interpolated row without a pitch position")
        if (df["vx_mps"].notna() & df["pitch_x_m"].isna()).any():
            raise SchemaError("tracks: a velocity without a pitch position")
        if ((df["team"] == "referee") != (df["role"] == "referee")).any():
            raise SchemaError("tracks: team referee exactly when role referee")
        if ((df["team"] == "unknown") != df["team_reason"].isin(TEAM_UNKNOWN_REASONS)).any():
            raise SchemaError("tracks: team unknown exactly when the reason says why")
    if name == "camera_motion":
        m = df[list(M_COLUMNS)]
        if (m.isna().any(axis=1) & m.notna().any(axis=1)).any():
            raise SchemaError("camera_motion: homography partly null")
        if (df["valid"] & m.isna().any(axis=1)).any():
            raise SchemaError("camera_motion: valid frame without a homography")
        if len(df):
            first = df.loc[df.groupby("shot_id")["frame"].idxmin()]
            if first["valid"].any():
                raise SchemaError("camera_motion: motion into a shot's first frame")
    if name == "ball_image":
        missing = df["ball_state"] == "missing"
        if (missing != df["x_px"].isna()).any():
            raise SchemaError(
                "ball_image: image position must be null exactly when the ball is missing"
            )
        if ((df["ball_state"] == "observed") == df["det_id"].isna()).any():
            raise SchemaError("ball_image: det_id must be set exactly on observed rows")
    if name == "ball":
        missing = df["ball_state"] == "missing"
        if (missing != df["x_px"].isna()).any():
            raise SchemaError("ball: image position must be null exactly when the ball is missing")
        if (df["pitch_x_m"].notna() & missing).any():
            raise SchemaError("ball: pitch position for a missing ball")
        if (missing != df["diameter_px"].isna()).any():
            raise SchemaError("ball: diameter_px must be null exactly when the ball is missing")
        if ((df["ball_state"] == "observed") == df["det_id"].isna()).any():
            raise SchemaError("ball: det_id must be set exactly on observed rows")
        if (df["pitch_x_m"].notna() & ~df["calib_valid"]).any():
            raise SchemaError("ball: pitch position on a frame without a valid calibration")
        if (df["vx_mps"].notna() & df["pitch_x_m"].isna()).any():
            raise SchemaError("ball: a velocity without a pitch position")
        if (df["size_ratio"].notna() & df["pitch_x_m"].isna()).any():
            raise SchemaError("ball: a size ratio without a pitch position")
        if (df["projection_reliable"] & df["pitch_x_m"].isna()).any():
            raise SchemaError("ball: projection_reliable without a pitch position")
    if name == "calibration":
        h = df[list(H_COLUMNS)]
        partial = h.isna().any(axis=1) & h.notna().any(axis=1)
        if partial.any():
            raise SchemaError("calibration: homography partly null")
        if (df["valid"] & h.isna().any(axis=1)).any():
            raise SchemaError("calibration: valid frame without a homography")
        if ((df["source"] == "none") == df["valid"]).any():
            raise SchemaError("calibration: source 'none' exactly when not valid")
        if (df["valid"] != h.notna().all(axis=1)).any():
            raise SchemaError("calibration: homography set exactly when valid")
        if (df["valid"] != (df["reason"] == "ok")).any():
            raise SchemaError("calibration: reason 'ok' exactly when valid")
        if (df["valid"] != df["key_frame"].notna()).any():
            raise SchemaError("calibration: key_frame set exactly when valid")
        own = df["valid"] & (df["key_frame"] == df["frame"]) & (df["carry_s"] == 0)
        if ((df["source"] == "keyframe") != own).any():
            raise SchemaError("calibration: source 'keyframe' exactly on an accepted key frame")
        if df["loss"].notna().gt(df["key_status"].notna()).any():
            raise SchemaError("calibration: a TVCalib loss on a row that is not a key frame")
        if ((df["source"] == "keyframe") & (df["key_status"] != "accepted")).any():
            raise SchemaError("calibration: a keyframe row whose key frame was not accepted")
        if len(df) and df["valid"].any():
            shot_of = dict(zip(df["frame"], df["shot_id"], strict=True))
            v = df[df["valid"]]
            pairs = zip(v["key_frame"], v["shot_id"], strict=True)
            if any(shot_of.get(int(k)) != s for k, s in pairs):
                raise SchemaError("calibration: a key_frame outside the row's shot")
    if name == "possession":
        _check_possession(df)
    if name == "possession_spans":
        _check_spans(df)


def _check_possession(df: pd.DataFrame) -> None:
    """The possession table's dimensions stay consistent (``docs/possession.md``)."""
    player = df["ball_control"] == "player"
    if (player == df["controller_track_id"].isna()).any():
        raise SchemaError("possession: controller_track_id set exactly on player control")
    no_unit = df["dist_unit"] == "none"
    if (df["dist"].isna() != no_unit).any():
        raise SchemaError("possession: dist_unit must be 'none' exactly when dist is null")
    for col in ("second_dist", "rel_speed"):
        if (no_unit & df[col].notna()).any():
            raise SchemaError(f"possession: {col} without a distance unit")
    if (df["dur_s"] <= 0).any():
        raise SchemaError("possession: dur_s must be over 0")
    live = df["view_state"] == "live"
    non_live = df[~live]
    if (
        (non_live["team_possession"] != "none").any()
        or (non_live["play_state"] != "unknown").any()
        or (non_live["ball_height"] != "unknown").any()
        or (non_live["ball_control"] != "unknown").any()
        or (non_live["reason"] != "non_live_view").any()
        or (non_live["ball_obs"] == "rejected").any()
    ):
        raise SchemaError("possession: a non-live frame with a possession, play or ball state")
    if (live & (df["reason"] == "non_live_view")).any():
        raise SchemaError("possession: reason non_live_view on a live frame")
    stopped = df["play_state"] == "stopped"
    if (live & ((df["team_possession"] == "none") != stopped)).any():
        raise SchemaError("possession: team none on a live frame exactly when play is stopped")
    undecided = df["team_possession"].isin(["unknown", "none"])
    if (undecided != (df["evidence_mode"] == "none")).any():
        raise SchemaError("possession: evidence_mode none exactly when no team value is decided")
    if ((df["ball_height"] != "unknown") & (df["ball_obs"] != "observed")).any():
        raise SchemaError("possession: ball_height known for a ball not observed")
    contested = df["team_possession"] == "contested"
    if (contested != (df["ball_control"] == "contested")).any():
        raise SchemaError("possession: team contested exactly on contested ball control")


def _check_spans(df: pd.DataFrame) -> None:
    """Spans partition the run: numbered in frame order, each starting on the frame after
    the previous one ends, never two adjacent spans of one shot with one value."""
    s = df.sort_values("span_id")
    if (s["span_id"].to_numpy() != range(len(s))).any():
        raise SchemaError("possession_spans: span_id must run 0, 1, 2, ...")
    if (s["last_frame"] < s["first_frame"]).any():
        raise SchemaError("possession_spans: last_frame before first_frame")
    if (s["n_frames"] != s["last_frame"] - s["first_frame"] + 1).any():
        raise SchemaError("possession_spans: n_frames is not last_frame - first_frame + 1")
    if (s["dur_s"] <= 0).any() or (s["end_t_s"] <= s["start_t_s"]).any():
        raise SchemaError("possession_spans: a span lasts no time")
    shares = s[["spatial_share", "image_share", "ball_observed_share"]]
    if (shares > 1 + 1e-9).any().any() or (s["spatial_share"] + s["image_share"] > 1 + 1e-9).any():
        raise SchemaError("possession_spans: a share over 1")
    nxt = s.iloc[1:]
    prev = s.iloc[:-1]
    if (nxt["first_frame"].to_numpy() != prev["last_frame"].to_numpy() + 1).any():
        raise SchemaError("possession_spans: spans must follow each other frame by frame")
    same = (nxt["shot_id"].to_numpy() == prev["shot_id"].to_numpy()) & (
        nxt["team_possession"].to_numpy() == prev["team_possession"].to_numpy()
    )
    if same.any():
        raise SchemaError("possession_spans: two adjacent spans of one shot with one value")


def to_arrow(name: str, df: pd.DataFrame) -> pa.Table:
    """``df`` validated and cast to the contract's Arrow schema, columns in contract order."""
    validate(name, df)
    spec = table_spec(name)
    return pa.Table.from_pandas(
        df[spec.names], schema=spec.arrow_schema(), preserve_index=False, safe=True
    )


def from_arrow(name: str, table: pa.Table) -> pd.DataFrame:
    """A contract table as pandas: nullable integer columns as ``Int64``, then validated.

    Raises:
        SchemaError: if the table was written for another table or schema version.
    """
    meta = table.schema.metadata or {}
    got_name = meta.get(_META_TABLE, b"").decode()
    got_version = meta.get(_META_VERSION, b"").decode()
    if got_name != name:
        raise SchemaError(f"expected table {name!r}, the file holds {got_name or 'no table'!r}")
    if got_version != str(SCHEMA_VERSION):
        raise SchemaError(
            f"{name}: written with schema_version {got_version or 'none'}; "
            f"this code reads {SCHEMA_VERSION}"
        )
    df = table.to_pandas()
    for col in table_spec(name).columns:
        if col.kind == "int" and col.nullable:
            df[col.name] = df[col.name].astype("Int64")
    validate(name, df)
    return df


def table_path(directory: Path, name: str) -> Path:
    return directory / f"{name}{SUFFIX}"


def write_table(df: pd.DataFrame, name: str, directory: Path) -> Path:
    """Validate ``df`` and write it as ``<directory>/<name>.parquet``.

    Raises:
        SchemaError: if ``df`` does not match the contract; nothing is written then.
    """
    table = to_arrow(name, df)
    directory.mkdir(parents=True, exist_ok=True)
    path = table_path(directory, name)
    pq.write_table(table, path)
    return path


def read_table(name: str, directory: Path) -> pd.DataFrame:
    """Read and validate ``<directory>/<name>.parquet``.

    Raises:
        FileNotFoundError: if the file does not exist.
        SchemaError: if it does not match the contract or its version.
    """
    path = table_path(directory, name)
    if not path.is_file():
        raise FileNotFoundError(f"no {name} table at {path}")
    return from_arrow(name, pq.read_table(path))


def empty_table(name: str) -> pd.DataFrame:
    """A table with no rows and the contract's columns and dtypes."""
    return from_arrow(name, table_spec(name).arrow_schema().empty_table())


def check_tables(names: Sequence[str]) -> None:
    """Raises ``SchemaError`` if a name is not a contract table."""
    for name in names:
        table_spec(name)
