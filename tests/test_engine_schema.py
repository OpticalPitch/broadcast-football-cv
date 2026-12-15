"""Data contracts v1 (bfcv.engine.schema): validation, round trip, version check."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bfcv.engine import schema
from bfcv.engine.schema import SchemaError


def frame_cols(n: int) -> dict[str, object]:
    return {
        "run_id": ["r"] * n,
        "frame": list(range(1, n + 1)),
        "source_frame": list(range(n)),
        "t_s": [i / 25 for i in range(n)],
        "shot_id": [0] * n,
    }


def frames() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_id": ["r"] * 3,
            "frame": [1, 2, 3],
            "source_frame": [0, 2, 5],
            "t_s": [0.0, 2 / 60, 5 / 60],
        }
    )


def shots() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_id": ["r", "r"],
            "shot_id": [0, 1],
            "first_frame": [1, 51],
            "last_frame": [50, 90],
            "first_source_frame": [0, 120],
            "last_source_frame": [119, 215],
            "shot_type": ["main_wide", "close"],
            "live_candidate": [True, False],
            "green_share": [0.6, 0.1],
            "box_height_share": [0.08, None],
            "n_boxes": [14.0, None],
        }
    )


def detections() -> pd.DataFrame:
    return pd.DataFrame(
        {
            **frame_cols(2),
            "det_id": [0, 0],
            "cls": ["player", "ball"],
            "x1_px": [10.0, 50.0],
            "y1_px": [20.0, 60.0],
            "x2_px": [30.0, 55.0],
            "y2_px": [80.0, 65.0],
            "score_raw": [0.8, 0.4],
            "detector_sha": ["abc", "abc"],
        }
    )


def tracks() -> pd.DataFrame:
    return pd.DataFrame(
        {
            **frame_cols(2),
            "track_id": [3, 3],
            "match_track_id": pd.array([None, 7], dtype="Int64"),
            "tracklet_id": pd.array([3, None], dtype="Int64"),
            "det_id": pd.array([0, None], dtype="Int64"),
            "role": ["player", "player"],
            "x1_px": [10.0, 11.0],
            "y1_px": [20.0, 20.0],
            "x2_px": [30.0, 31.0],
            "y2_px": [80.0, 80.0],
            "foot_x_px": [20.0, 21.0],
            "foot_y_px": [80.0, 80.0],
            "pitch_x_m": [None, 40.0],
            "pitch_y_m": [None, 30.0],
            "pos_source": ["observed", "interpolated"],
            "team": ["A", "unknown"],
            "team_conf_raw": [0.7, None],
            "team_reason": ["kit", "low_margin"],
            "calib_valid": [False, True],
            "vx_mps": [None, 1.0],
            "vy_mps": [None, 0.0],
            "speed_mps": [None, 1.0],
        }
    )


def tracklets() -> pd.DataFrame:
    return pd.DataFrame(
        {
            **frame_cols(2),
            "track_id": [3, 3],
            "det_id": [0, 1],
            "role": ["player", "player"],
            "x1_px": [10.0, 11.0],
            "y1_px": [20.0, 20.0],
            "x2_px": [30.0, 31.0],
            "y2_px": [80.0, 80.0],
            "foot_x_px": [20.0, 21.0],
            "foot_y_px": [80.0, 80.0],
            "score_raw": [0.4, 0.9],
            "backfilled": [True, False],
        }
    )


def ball() -> pd.DataFrame:
    return pd.DataFrame(
        {
            **frame_cols(3),
            "x_px": [100.0, None, 104.0],
            "y_px": [50.0, None, 52.0],
            "diameter_px": [10.0, None, 10.0],
            "ball_state": ["observed", "missing", "bridged"],
            "det_id": pd.array([4, None, None], dtype="Int64"),
            "score_raw": [0.6, None, None],
            "calib_valid": [True, True, False],
            "pitch_x_m": [52.0, None, None],
            "pitch_y_m": [34.0, None, None],
            "ground_assumed": [True, True, True],
            "vx_mps": [3.0, None, None],
            "vy_mps": [0.0, None, None],
            "speed_mps": [3.0, None, None],
            "size_ratio": [1.1, None, None],
            "projection_reliable": [True, False, False],
        }
    )


def camera_motion() -> pd.DataFrame:
    m = np.eye(3).ravel()
    cols = {name: [None, float(m[i]), None] for i, name in enumerate(schema.M_COLUMNS)}
    return pd.DataFrame(
        {**frame_cols(3), **cols, "valid": [False, True, False], "n_inliers": [0, 640, 0]}
    )


def ball_image() -> pd.DataFrame:
    return pd.DataFrame(
        {
            **frame_cols(3),
            "x_px": [100.0, None, 104.0],
            "y_px": [50.0, None, 52.0],
            "diameter_px": [14.0, None, 14.0],
            "ball_state": ["observed", "missing", "bridged"],
            "det_id": pd.array([2, None, None], dtype="Int64"),
            "score_raw": [0.6, None, None],
        }
    )


def calibration() -> pd.DataFrame:
    h = np.eye(3).ravel()
    cols = {name: [float(h[i]), None] for i, name in enumerate(schema.H_COLUMNS)}
    return pd.DataFrame(
        {
            **frame_cols(2),
            **cols,
            "source": ["keyframe", "none"],
            "valid": [True, False],
            "reason": ["ok", "carry_limit"],
            "key_frame": pd.array([1, None], dtype="Int64"),
            "carry_s": [0.0, np.nan],
            "key_status": ["accepted", None],
            "loss": [0.01, None],
            "jump_m": [np.nan, np.nan],
        }
    )


def possession() -> pd.DataFrame:
    """Four frames: A in control, then a pass in flight, a stoppage, a close-up."""
    return pd.DataFrame(
        {
            **frame_cols(4),
            "dur_s": [0.04] * 4,
            "view_state": ["live", "live", "live", "other_view"],
            "play_state": ["in_play", "in_play", "stopped", "unknown"],
            "ball_obs": ["observed", "observed", "observed", "missing"],
            "ball_height": ["ground", "in_flight", "ground", "unknown"],
            "ball_control": ["player", "loose", "unknown", "unknown"],
            "controller_track_id": pd.array([3, None, None, None], dtype="Int64"),
            "team_possession": ["A", "A", "none", "none"],
            "evidence_mode": ["spatial", "spatial", "none", "none"],
            "reason": [
                "control_held",
                "pass_or_flight",
                "stoppage_out_of_line",
                "non_live_view",
            ],
            "dist": [0.8, None, None, None],
            "dist_unit": ["m", "none", "none", "none"],
            "second_dist": [3.5, None, None, None],
            "rel_speed": [1.0, None, None, None],
            "conf_raw": [np.nan] * 4,
        }
    )


def possession_spans() -> pd.DataFrame:
    """The spans of ``possession()``: A for two frames, a stoppage, then a cut to a
    close-up."""
    return pd.DataFrame(
        {
            "run_id": ["r"] * 3,
            "span_id": [0, 1, 2],
            "shot_id": [0, 0, 1],
            "view_state": ["live", "live", "other_view"],
            "team_possession": ["A", "none", "none"],
            "first_frame": [1, 3, 4],
            "last_frame": [2, 3, 4],
            "n_frames": [2, 1, 1],
            "start_t_s": [0.0, 0.08, 0.12],
            "end_t_s": [0.08, 0.12, 0.16],
            "dur_s": [0.08, 0.04, 0.04],
            "start_reason": ["control_held", "stoppage_out_of_line", "non_live_view"],
            "end_reason": ["stoppage_out_of_line", "shot_end", "run_end"],
            "spatial_share": [1.0, 0.0, 0.0],
            "image_share": [0.0, 0.0, 0.0],
            "ball_observed_share": [1.0, 1.0, 0.0],
            "n_controllers": [1, 0, 0],
        }
    )


def tracklet_teams() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_id": ["r"] * 4,
            "shot_id": [0, 0, 0, 1],
            "track_id": [0, 1, 2, 3],
            "first_frame": [1, 1, 5, 40],
            "last_frame": [30, 20, 9, 60],
            "team": ["A", "referee", "unknown", "B"],
            "role": ["player", "referee", "player", "goalkeeper"],
            "team_conf_raw": [0.7, None, None, 0.1],
            "reason": ["kit", "referee_class", "few_crops", "keeper_side"],
            "n_crops": [8, 8, 0, 6],
            "fitted": [True, False, False, False],
        }
    )


BUILDERS = {
    "frames": frames,
    "shots": shots,
    "detections": detections,
    "tracklets": tracklets,
    "tracklet_teams": tracklet_teams,
    "tracks": tracks,
    "camera_motion": camera_motion,
    "ball_image": ball_image,
    "ball": ball,
    "calibration": calibration,
    "possession": possession,
    "possession_spans": possession_spans,
}


def test_every_contract_table_has_a_valid_example() -> None:
    assert set(BUILDERS) == set(schema.TABLES)


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_round_trip_keeps_values_and_nulls(name: str, tmp_path: Path) -> None:
    df = BUILDERS[name]()
    schema.write_table(df, name, tmp_path)
    back = schema.read_table(name, tmp_path)
    assert list(back.columns) == schema.table_spec(name).names
    pd.testing.assert_frame_equal(
        back.reset_index(drop=True),
        df[schema.table_spec(name).names].reset_index(drop=True),
        check_dtype=False,
    )


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_parquet_carries_table_and_schema_version(name: str, tmp_path: Path) -> None:
    path = schema.write_table(BUILDERS[name](), name, tmp_path)
    meta = pq.read_schema(path).metadata
    assert meta[b"bfcv.table"] == name.encode()
    assert meta[b"bfcv.schema_version"] == str(schema.SCHEMA_VERSION).encode()


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_empty_table_is_valid(name: str) -> None:
    df = schema.empty_table(name)
    assert len(df) == 0
    schema.validate(name, df)


def test_column_unknown_throughout_is_written_as_its_kind(tmp_path: Path) -> None:
    df = tracks().assign(team_conf_raw=[None, None], match_track_id=[None, None])
    assert df["team_conf_raw"].dtype == object
    schema.write_table(df, "tracks", tmp_path)
    back = schema.read_table("tracks", tmp_path)
    assert back["team_conf_raw"].dtype == np.float64
    assert back["team_conf_raw"].isna().all()
    assert str(back["match_track_id"].dtype) == "Int64"


def test_unknown_table_is_refused() -> None:
    with pytest.raises(SchemaError, match="unknown table"):
        schema.validate("events", pd.DataFrame())


def test_missing_and_unknown_columns_are_refused() -> None:
    df = detections().drop(columns=["score_raw"]).assign(extra=1)
    with pytest.raises(SchemaError, match=r"missing columns \['score_raw'\].*\['extra'\]"):
        schema.validate("detections", df)


def test_wrong_kind_is_refused() -> None:
    df = detections().assign(det_id=[0.5, 1.5])
    with pytest.raises(SchemaError, match="det_id: expected int"):
        schema.validate("detections", df)


def test_numbers_in_a_text_column_are_refused() -> None:
    df = detections().assign(detector_sha=pd.Series(["abc", 1], dtype=object))
    with pytest.raises(SchemaError, match="detector_sha: expected str"):
        schema.validate("detections", df)


def test_null_in_a_required_column_is_refused() -> None:
    df = detections().assign(x1_px=[None, 1.0])
    with pytest.raises(SchemaError, match="x1_px: 1 null"):
        schema.validate("detections", df)


def test_value_outside_choices_is_refused() -> None:
    df = detections().assign(cls=["player", "linesman"])
    with pytest.raises(SchemaError, match="linesman"):
        schema.validate("detections", df)


def test_frame_is_one_based() -> None:
    df = detections().assign(frame=[0, 1])
    with pytest.raises(SchemaError, match="frame: values below 1"):
        schema.validate("detections", df)


def test_duplicate_key_is_refused() -> None:
    df = detections().assign(frame=[1, 1])
    with pytest.raises(SchemaError, match="duplicate rows"):
        schema.validate("detections", df)


def test_pitch_position_without_valid_calibration_is_refused() -> None:
    df = tracks().assign(calib_valid=[False, False])
    with pytest.raises(SchemaError, match="without a valid calibration"):
        schema.validate("tracks", df)


def test_half_a_pitch_position_is_refused() -> None:
    df = tracks().assign(pitch_y_m=[None, None])
    with pytest.raises(SchemaError, match="null together"):
        schema.validate("tracks", df)


def test_missing_ball_has_no_image_position() -> None:
    df = ball().assign(ball_state=["observed", "observed", "missing"])
    with pytest.raises(SchemaError, match="missing"):
        schema.validate("ball", df)


def test_calibration_none_is_never_valid() -> None:
    df = calibration().assign(source=["none", "none"])
    with pytest.raises(SchemaError, match="'none' exactly when not valid"):
        schema.validate("calibration", df)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"reason": ["carry_limit", "carry_limit"]}, "reason 'ok' exactly when valid"),
        (
            {"key_frame": pd.array([None, None], dtype="Int64"), "carry_s": [np.nan, np.nan]},
            "key_frame set exactly when valid",
        ),
        ({"carry_s": [0.4, np.nan]}, "'keyframe' exactly on an accepted key frame"),
        ({"key_status": ["loss_guard", None]}, "not accepted"),
        ({"key_status": [None, None]}, "loss on a row that is not a key frame"),
        ({"key_frame": pd.array([1, 1], dtype="Int64")}, "key_frame and carry_s"),
        ({"reason": ["ok", "cut"]}, "not in"),
    ],
)
def test_calibration_rules(change: dict, message: str) -> None:
    with pytest.raises(SchemaError, match=message):
        schema.validate("calibration", calibration().assign(**change))


def test_calibration_key_frame_stays_in_its_shot() -> None:
    df = calibration().assign(
        shot_id=[0, 1],
        source=["propagated", "none"],
        key_frame=pd.array([2, None], "Int64"),
        carry_s=[0.04, np.nan],
        key_status=[None, None],
        loss=[np.nan, np.nan],
    )
    with pytest.raises(SchemaError, match="outside the row's shot"):
        schema.validate("calibration", df)


def test_partial_homography_is_refused() -> None:
    df = calibration()
    df.loc[0, "h22"] = None
    with pytest.raises(SchemaError, match="partly null"):
        schema.validate("calibration", df)


def test_player_control_needs_a_controller() -> None:
    df = possession().assign(controller_track_id=pd.array([None] * 4, dtype="Int64"))
    with pytest.raises(SchemaError, match="controller_track_id"):
        schema.validate("possession", df)


def test_a_controller_needs_player_control() -> None:
    df = possession().assign(controller_track_id=pd.array([3, 3, None, None], dtype="Int64"))
    with pytest.raises(SchemaError, match="controller_track_id"):
        schema.validate("possession", df)


def test_dist_unit_follows_dist() -> None:
    df = possession().assign(dist_unit=["none"] * 4)
    with pytest.raises(SchemaError, match="dist_unit"):
        schema.validate("possession", df)


def test_no_margin_or_speed_without_a_distance_unit() -> None:
    df = possession()
    df.loc[1, "second_dist"] = 2.0
    with pytest.raises(SchemaError, match="second_dist"):
        schema.validate("possession", df)


def test_a_frame_lasts_some_time() -> None:
    df = possession().assign(dur_s=[0.04, 0.0, 0.04, 0.04])
    with pytest.raises(SchemaError, match="dur_s"):
        schema.validate("possession", df)


def test_a_non_live_frame_carries_no_possession() -> None:
    df = possession()
    df.loc[3, ["team_possession", "evidence_mode", "reason"]] = ["A", "spatial", "control_held"]
    with pytest.raises(SchemaError, match="non-live"):
        schema.validate("possession", df)


def test_a_non_live_frame_judges_no_ball() -> None:
    df = possession()
    df.loc[3, "ball_obs"] = "rejected"
    with pytest.raises(SchemaError, match="non-live"):
        schema.validate("possession", df)


def test_team_none_on_a_live_frame_exactly_when_stopped() -> None:
    df = possession()
    df.loc[0, ["team_possession", "evidence_mode"]] = ["none", "none"]
    with pytest.raises(SchemaError, match="stopped"):
        schema.validate("possession", df)


def test_evidence_mode_none_exactly_without_a_decision() -> None:
    df = possession()
    df.loc[1, "evidence_mode"] = "none"
    with pytest.raises(SchemaError, match="evidence_mode"):
        schema.validate("possession", df)


def test_ball_height_needs_an_observed_ball() -> None:
    df = possession()
    df.loc[1, "ball_obs"] = "missing"
    with pytest.raises(SchemaError, match="ball_height"):
        schema.validate("possession", df)


def test_contested_team_exactly_on_contested_ball_control() -> None:
    df = possession()
    df.loc[1, "ball_control"] = "contested"
    with pytest.raises(SchemaError, match="contested"):
        schema.validate("possession", df)


def test_shot_ends_after_it_starts() -> None:
    df = shots().assign(last_frame=[1, 50])
    with pytest.raises(SchemaError, match="last_frame before first_frame"):
        schema.validate("shots", df)


def test_shot_source_range_ends_after_it_starts() -> None:
    df = shots().assign(last_source_frame=[0, 100])
    with pytest.raises(SchemaError, match="last_source_frame before first_source_frame"):
        schema.validate("shots", df)


def test_nothing_is_written_for_an_invalid_table(tmp_path: Path) -> None:
    with pytest.raises(SchemaError):
        schema.write_table(detections().assign(cls=["x", "y"]), "detections", tmp_path)
    assert not schema.table_path(tmp_path, "detections").exists()


def test_other_schema_version_is_refused(tmp_path: Path) -> None:
    table = schema.to_arrow("ball", ball())
    meta = dict(table.schema.metadata)
    meta[b"bfcv.schema_version"] = b"0"
    pq.write_table(table.replace_schema_metadata(meta), schema.table_path(tmp_path, "ball"))
    with pytest.raises(SchemaError, match="schema_version 0"):
        schema.read_table("ball", tmp_path)


def test_file_of_another_table_is_refused(tmp_path: Path) -> None:
    schema.write_table(ball(), "ball", tmp_path)
    schema.table_path(tmp_path, "ball").rename(schema.table_path(tmp_path, "possession"))
    with pytest.raises(SchemaError, match="holds 'ball'"):
        schema.read_table("possession", tmp_path)


def test_plain_parquet_without_metadata_is_refused(tmp_path: Path) -> None:
    pq.write_table(pa.Table.from_pandas(ball()), schema.table_path(tmp_path, "ball"))
    with pytest.raises(SchemaError, match="no table"):
        schema.read_table("ball", tmp_path)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        schema.read_table("ball", tmp_path)


def test_tracklet_id_never_spans_two_shots() -> None:
    df = tracklets().assign(shot_id=[0, 1])
    with pytest.raises(SchemaError, match="two shots"):
        schema.validate("tracklets", df)


def test_detection_in_one_tracklet_only() -> None:
    df = tracklets().assign(frame=[1, 1], track_id=[3, 4], det_id=[0, 0])
    with pytest.raises(SchemaError, match="two tracklets"):
        schema.validate("tracklets", df)


def test_tracklet_has_one_role() -> None:
    df = tracklets().assign(role=["player", "referee"])
    with pytest.raises(SchemaError, match="two roles"):
        schema.validate("tracklets", df)


def test_observed_track_row_keeps_its_tracklet() -> None:
    df = tracks().assign(pos_source=["observed", "observed"])
    with pytest.raises(SchemaError, match="tracklet_id"):
        schema.validate("tracks", df)
    df = tracks().assign(det_id=pd.array([None, None], dtype="Int64"))
    with pytest.raises(SchemaError, match="null together"):
        schema.validate("tracks", df)


def test_no_camera_motion_into_a_shot_first_frame() -> None:
    df = camera_motion()
    for name in schema.M_COLUMNS:
        df[name] = df[name].astype(float)
    df.loc[0, list(schema.M_COLUMNS)] = np.eye(3).ravel()
    df.loc[0, "valid"] = True
    with pytest.raises(SchemaError, match="first frame"):
        schema.validate("camera_motion", df)
    # A new shot starts at frame 3: its first frame may not carry motion either.
    df = camera_motion().assign(shot_id=[0, 0, 1])
    schema.validate("camera_motion", df)
    df.loc[2, list(schema.M_COLUMNS)] = np.eye(3).ravel()
    df.loc[2, "valid"] = True
    with pytest.raises(SchemaError, match="first frame"):
        schema.validate("camera_motion", df)


def test_valid_camera_motion_needs_a_homography() -> None:
    df = camera_motion()
    df.loc[1, "m00"] = None
    with pytest.raises(SchemaError, match="partly null"):
        schema.validate("camera_motion", df)
    df = camera_motion().assign(valid=[False, False, True])
    with pytest.raises(SchemaError, match="without a homography"):
        schema.validate("camera_motion", df)


def test_ball_image_rules() -> None:
    df = ball_image().assign(ball_state=["observed", "bridged", "bridged"])
    with pytest.raises(SchemaError, match="missing"):
        schema.validate("ball_image", df)
    df = ball_image().assign(ball_state=["bridged", "missing", "bridged"])
    with pytest.raises(SchemaError, match="det_id"):
        schema.validate("ball_image", df)
    df = ball_image().assign(score_raw=[None, None, None])
    with pytest.raises(SchemaError, match="null together"):
        schema.validate("ball_image", df)


def test_track_rows_follow_the_assembly_rules() -> None:
    schema.validate("tracks", tracks())
    with pytest.raises(SchemaError, match="velocity without a pitch position"):
        schema.validate("tracks", tracks().assign(vx_mps=[1.0, 1.0], vy_mps=[0.0, 0.0],
                                                  speed_mps=[1.0, 1.0]))  # fmt: skip
    with pytest.raises(SchemaError, match="null together"):
        schema.validate("tracks", tracks().assign(speed_mps=[None, None]))
    with pytest.raises(SchemaError, match="team unknown exactly"):
        schema.validate("tracks", tracks().assign(team_reason=["kit", "linked"]))
    with pytest.raises(SchemaError, match="team referee exactly"):
        schema.validate("tracks", tracks().assign(team=["referee", "unknown"]))
    df = tracks().assign(pitch_x_m=[None, None], pitch_y_m=[None, None])
    df = df.assign(vx_mps=[None, None], vy_mps=[None, None], speed_mps=[None, None])
    with pytest.raises(SchemaError, match="interpolated row without a pitch position"):
        schema.validate("tracks", df)


def test_ball_rows_follow_the_assembly_rules() -> None:
    schema.validate("ball", ball())
    with pytest.raises(SchemaError, match="det_id must be set exactly"):
        schema.validate("ball", ball().assign(det_id=pd.array([None, None, None], dtype="Int64")))
    with pytest.raises(SchemaError, match="without a valid calibration"):
        schema.validate("ball", ball().assign(calib_valid=[False, True, False]))
    with pytest.raises(SchemaError, match="projection_reliable without"):
        schema.validate("ball", ball().assign(projection_reliable=[True, False, True]))
    with pytest.raises(SchemaError, match="diameter_px must be null"):
        schema.validate("ball", ball().assign(diameter_px=[10.0, 3.0, 10.0]))
    with pytest.raises(SchemaError, match="size ratio without"):
        schema.validate("ball", ball().assign(size_ratio=[1.0, None, 1.0]))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"span_id": [0, 2, 3]}, "span_id must run"),
        ({"last_frame": [2, 3, 3], "first_frame": [1, 3, 4]}, "last_frame before"),
        ({"n_frames": [2, 1, 2]}, "n_frames"),
        ({"end_t_s": [0.0, 0.12, 0.16]}, "lasts no time"),
        ({"spatial_share": [0.7, 0.0, 0.0], "image_share": [0.5, 0.0, 0.0]}, "share over 1"),
        ({"first_frame": [1, 4, 5], "last_frame": [2, 4, 5]}, "frame by frame"),
        ({"team_possession": ["A", "A", "none"]}, "adjacent spans"),
    ],
)
def test_possession_spans_rules(change: dict, message: str) -> None:
    df = possession_spans()
    for col, values in change.items():
        df[col] = values
    with pytest.raises(SchemaError, match=message):
        schema.validate("possession_spans", df)
