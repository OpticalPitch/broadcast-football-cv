"""Roadmap B2: tracklets linked offline across occlusions, gaps filled, scored on GSR."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv.tracklets import (
    Association,
    TrackletsConfig,
    associate,
    fill_gaps,
    frame_matches,
    score_rows,
    summary,
    tracklet_features,
    variants,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FPS = 25.0
CFG = Association(max_gap_s=2.0, max_speed_mps=7.0, radius_m=1.5, min_frames=3)


def _rows(window: str, track: int, frames: range, start: tuple[float, float], v=(0.1, 0.0)):
    """A track moving ``v`` metres per frame from ``start``."""
    f = np.asarray(frames)
    return pd.DataFrame(
        {
            "window": window,
            "frame": f,
            "track_id": track,
            "x_m": start[0] + v[0] * (f - f[0]),
            "y_m": start[1] + v[1] * (f - f[0]),
        }
    )


def _player_lost_and_found() -> pd.DataFrame:
    """Player A runs along x, is lost for 10 frames and comes back as track 2; player B
    stands 20 m away the whole time (track 3); a 2-frame blip is noise (track 4)."""
    return pd.concat(
        [
            _rows("w", 1, range(1, 21), (10.0, 30.0)),
            _rows("w", 2, range(31, 51), (13.0, 30.0)),
            _rows("w", 3, range(1, 51), (30.0, 30.0), (0.0, 0.0)),
            _rows("w", 4, range(5, 7), (50.0, 50.0), (0.0, 0.0)),
            pd.DataFrame(
                {"window": ["w"], "frame": [3], "track_id": [-1], "x_m": [0.0], "y_m": [0.0]}
            ),  # fmt: skip
        ],
        ignore_index=True,
    )


def test_a_lost_player_is_linked_to_the_track_it_comes_back_as() -> None:
    linked = associate(_player_lost_and_found(), FPS, CFG)
    assert linked[1] == linked[2] == 1  # one player
    assert linked[3] == 3 and 4 not in linked and -1 not in linked


def test_tracks_out_of_reach_or_too_far_apart_in_time_stay_apart() -> None:
    far = pd.concat([_rows("w", 1, range(1, 21), (10.0, 30.0)),
                     _rows("w", 2, range(31, 51), (40.0, 30.0))])  # fmt: skip
    assert associate(far, FPS, CFG) == {1: 1, 2: 2}  # 28 m in 0.44 s: no one runs that
    late = pd.concat([_rows("w", 1, range(1, 21), (10.0, 30.0)),
                      _rows("w", 2, range(80, 100), (12.0, 30.0))])  # fmt: skip
    assert associate(late, FPS, CFG) == {1: 1, 2: 2}  # 2.4 s gap: over max_gap_s
    overlap = pd.concat([_rows("w", 1, range(1, 21), (10.0, 30.0)),
                         _rows("w", 2, range(15, 40), (12.0, 30.0))])  # fmt: skip
    assert associate(overlap, FPS, CFG) == {1: 1, 2: 2}  # both on at once: two players


def test_the_closest_candidate_wins_and_each_track_links_once() -> None:
    # Track 1 ends at x = 11.9; tracks 2 and 3 start after it, 2 nearer.
    rows = pd.concat([_rows("w", 1, range(1, 20), (10.0, 30.0)),
                      _rows("w", 2, range(25, 40), (12.5, 30.0)),
                      _rows("w", 3, range(26, 40), (14.0, 31.0))])  # fmt: skip
    linked = associate(rows, FPS, CFG)
    assert linked[2] == linked[1] and linked[3] == 3


def test_gaps_are_filled_on_the_line_between_the_ends() -> None:
    rows = _player_lost_and_found()
    linked = associate(rows, FPS, CFG)
    a = rows[rows["track_id"].isin(list(linked))]
    a = a.assign(player=a["track_id"].map(linked))
    filled = fill_gaps(a, list(range(1, 51)))
    added = filled[filled["interpolated"]]
    assert sorted(added["frame"]) == list(range(21, 31))
    assert (added["player"] == 1).all()
    row = added[added["frame"] == 25].iloc[0]
    # Between x = 11.9 at frame 20 and x = 13.0 at frame 31.
    assert row["x_m"] == pytest.approx(11.9 + (13.0 - 11.9) * 5 / 11)


def test_scores_count_coverage_and_the_ids_that_carry_a_player() -> None:
    rows = _player_lost_and_found()
    frames = {"w": list(range(1, 51))}
    gsr = pd.concat(
        [
            pd.DataFrame(
                {
                    "window": "w",
                    "frame": np.arange(1, 51),
                    "track_id": 100,
                    "x_m": 10.0 + 0.1 * np.arange(50),
                    "y_m": 30.0,
                }
            ),
            pd.DataFrame(
                {
                    "window": "w",
                    "frame": np.arange(1, 51),
                    "track_id": 200,
                    "x_m": 30.0,
                    "y_m": 30.0,
                }
            ),
        ],  # fmt: skip
        ignore_index=True,
    )
    got = {}
    for v, own in variants(rows, frames, FPS, CFG).items():
        got[v] = summary(score_rows(frame_matches(own, gsr, 2.0)))
    # ByteTrack: A carried by two ids and missing 10 frames.
    assert got["bytetrack"]["ids_per_player"] == pytest.approx(1.5)
    assert got["bytetrack"]["coverage"] == pytest.approx(90 / 100)
    assert got["associated"]["ids_per_player"] == pytest.approx(1.0)
    assert got["filled"]["coverage"] == pytest.approx(1.0)
    assert got["filled"]["switches_per_player"] == 0.0


def test_the_shipped_config_reads_and_refuses_what_it_cannot_run() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_tracklets_118578.yaml").read_text())
    cfg = TrackletsConfig.from_dict("soccertrack_tracklets_118578", raw)
    assert cfg.every == 2 and cfg.bytetrack.frame_rate == 12.5
    assert cfg.detections == Path("outputs/soccertrack_tracklets_118578/detections.parquet")
    for section, key, value, message in (
        ("tracklets", "every", 0, "every"),
        ("score", "max_match_m", 0, "max_match_m"),
    ):
        bad = yaml.safe_load(
            (REPO_ROOT / "configs" / "soccertrack_tracklets_118578.yaml").read_text()
        )
        bad[section][key] = value
        with pytest.raises(ValueError, match=message):
            TrackletsConfig.from_dict("x", bad)
    bad = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_tracklets_118578.yaml").read_text())
    bad["tracklets"]["association"]["min_frames"] = 0
    with pytest.raises(ValueError, match="min_frames"):
        TrackletsConfig.from_dict("x", bad)


# W5: one assignment, teams kept apart, kits weighed ------------------------------------

STILL = (0.0, 0.0)


def _ends_and_starts(ends: dict[int, float], starts: dict[int, float]) -> pd.DataFrame:
    """Standing tracklets on y = 30: ``ends`` over frames 1 to 20, ``starts`` over 31 to
    50 (a 0.44 s gap, reach 7 * 0.44 + 1.5 = 4.58 m), keyed by id, valued by x."""
    return pd.concat(
        [_rows("w", t, range(1, 21), (x, 30.0), STILL) for t, x in ends.items()]
        + [_rows("w", t, range(31, 51), (x, 30.0), STILL) for t, x in starts.items()],
        ignore_index=True,
    )


def test_links_are_one_assignment_not_the_closest_pair_first() -> None:
    """Greedy took 1-3 (0.5 m) first and left 2 without its only candidate; the
    assignment links 1-4 (3 m) and 2-3 (3.5 m): two players carried, not one."""
    rows = _ends_and_starts({1: 10.0, 2: 14.0}, {3: 10.5, 4: 7.0})  # 2-4: 7 m, out of reach
    linked = associate(rows, FPS, CFG)
    assert linked == {1: 1, 4: 1, 2: 2, 3: 2}


def test_a_tracklet_never_links_to_one_of_the_other_team() -> None:
    rows = _ends_and_starts({1: 10.0}, {2: 10.5, 3: 12.0})
    assert associate(rows, FPS, CFG)[2] == 1  # nearest
    linked = associate(rows, FPS, CFG, teams={1: 0, 2: 1})
    assert linked[3] == 1 and linked[2] == 2  # 2 is the other team: 3 of unknown team
    linked = associate(rows, FPS, CFG, teams={1: 0, 2: 1, 3: 1})
    assert linked == {1: 1, 2: 2, 3: 3}  # no one of team 0 to link


def test_the_kit_weighs_in_next_to_the_distance() -> None:
    rows = _ends_and_starts({1: 10.0}, {2: 10.5, 3: 12.0})
    red, blue = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    kits = {1: red, 2: blue, 3: red}
    assert associate(rows, FPS, CFG, features=kits)[2] == 1  # weight 0: kits left out
    weighed = Association(2.0, 7.0, 1.5, 3, appearance_weight=1.0)
    linked = associate(rows, FPS, weighed, features=kits)
    assert linked[3] == 1 and linked[2] == 2  # 0.44 + 0 beats 0.11 + 0.5
    with pytest.raises(ValueError, match="features"):
        associate(rows, FPS, weighed)


def test_a_chain_joining_two_teams_is_cut_at_its_dearest_link() -> None:
    """1 (team 0) -> 2 (unknown) -> 3 (team 1): each link is allowed, the chain is not."""
    rows = pd.concat(
        [
            _rows("w", 1, range(1, 11), (10.0, 30.0), STILL),
            _rows("w", 2, range(16, 26), (10.5, 30.0), STILL),  # 0.5 m after 1
            _rows("w", 3, range(31, 41), (13.0, 30.0), STILL),  # 2.5 m after 2
        ],
        ignore_index=True,
    )
    assert set(associate(rows, FPS, CFG).values()) == {1}  # without teams, one player
    linked = associate(rows, FPS, CFG, teams={1: 0, 3: 1})
    assert linked == {1: 1, 2: 1, 3: 3}


def test_tracklet_features_are_unit_means_without_missing_rows() -> None:
    rows = pd.DataFrame(
        {
            "track_id": [1, 1, 1, 2, -1],
            "f0": [1.0, 3.0, np.nan, np.nan, 1.0],
            "f1": [0.0, 0.0, 5.0, np.nan, 1.0],
        }
    )
    got = tracklet_features(rows, ["f0", "f1"])
    assert list(got) == [1]  # 2 has no feature, -1 is no tracklet
    np.testing.assert_allclose(got[1], [1.0, 0.0])


def test_association_reads_the_kit_weight_and_refuses_unknown_keys() -> None:
    base = {"max_gap_s": 2.0, "max_speed_mps": 7.0, "radius_m": 1.5, "min_frames": 3}
    assert Association.from_dict(base).appearance_weight == 0.0
    assert Association.from_dict(base | {"appearance_weight": 0.5}).appearance_weight == 0.5
    with pytest.raises(ValueError, match="unknown keys"):
        Association.from_dict(base | {"appearance": 0.5})
    with pytest.raises(ValueError, match="appearance_weight"):
        Association.from_dict(base | {"appearance_weight": -1})
