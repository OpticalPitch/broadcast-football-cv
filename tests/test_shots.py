"""A6: shot segmentation on synthetic clips with known cuts."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from bfcv.shots import (
    CutConfig,
    MainCameraConfig,
    Shot,
    ShotConfig,
    contact_sheet,
    detect_shots,
    find_cuts,
    green_share,
    is_main_camera,
    load_or_detect,
    sample_frames,
    shot_ranges,
    shot_thumbnails,
)

WIDTH, HEIGHT, FPS = 160, 96, 25.0
CUT = CutConfig(
    width_px=80, bins=(16, 4, 4), threshold=0.3, ratio=3.0, window=12, min_shot_frames=8
)
GREEN_LO, GREEN_HI = (35, 40, 40), (85, 255, 255)
NO_RULE = MainCameraConfig(
    sample_frames=3,
    green_lo=GREEN_LO,
    green_hi=GREEN_HI,
    green_share_min=None,
    box_height_lo=None,
    box_height_hi=None,
    min_boxes=None,
)
CFG = ShotConfig(cut=CUT, main_camera=NO_RULE)

# BGR colours of the synthetic scenes.
GRASS, STAND, KIT = (40, 160, 40), (150, 60, 30), (30, 30, 200)


def _scene(colour: tuple[int, int, int], offset: int = 0) -> np.ndarray:
    """A flat scene with a white block that moves with ``offset``, so frames differ a little."""
    image = np.full((HEIGHT, WIDTH, 3), colour, dtype=np.uint8)
    x = 10 + offset % (WIDTH - 30)
    image[20:40, x : x + 12] = 255
    return image


def _write(path: Path, scenes: list[tuple[tuple[int, int, int], int]], fps: float = FPS) -> None:
    """One shot per ``(colour, n_frames)``, hard cuts in between."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (WIDTH, HEIGHT))
    assert writer.isOpened()
    for colour, n in scenes:
        for i in range(n):
            writer.write(_scene(colour, i))
    writer.release()


def test_a_cut_starts_a_shot_at_the_frame_after_the_jump() -> None:
    # scores[i] compares frames i + 1 and i + 2 (1-based): the jump at index 9 puts
    # the cut between frames 10 and 11.
    scores = np.array([0.01] * 9 + [0.9] + [0.01] * 9)
    assert find_cuts(scores, CUT) == [11]
    assert shot_ranges(20, [11]) == [(1, 10), (11, 20)]
    assert shot_ranges(20, []) == [(1, 20)]
    assert shot_ranges(1, []) == [(1, 1)]


def test_a_steady_high_score_is_a_pan_not_a_cut() -> None:
    # Every score is over the threshold, none stands out from the frames before it.
    assert find_cuts(np.full(30, 0.4), CUT) == []
    # A jump out of the pan is still found when it stands out by the ratio.
    scores = np.array([0.1] * 15 + [0.95] + [0.1] * 15)
    assert find_cuts(scores, CUT) == [17]


def test_the_first_pair_is_compared_with_the_pairs_after_it() -> None:
    assert find_cuts(np.array([0.9, 0.01, 0.01]), CUT) == [2]
    assert find_cuts(np.array([0.9]), CUT) == [2]
    assert find_cuts(np.array([]), CUT) == []


def test_sample_frames_are_spread_inside_the_shot() -> None:
    assert sample_frames(1, 30, 3) == [6, 16, 26]
    assert sample_frames(11, 12, 5) == [11, 12]  # never more than the shot has
    assert sample_frames(7, 7, 3) == [7]


def test_green_share_counts_the_pitch_colour() -> None:
    half = _scene(GRASS)
    half[:, : WIDTH // 2] = STAND
    assert green_share(_scene(STAND), GREEN_LO, GREEN_HI) == 0.0
    assert green_share(half, GREEN_LO, GREEN_HI) == pytest.approx(0.5, abs=0.05)
    assert green_share(_scene(GRASS), GREEN_LO, GREEN_HI) > 0.9


def _rule(**changes: float | int | None) -> MainCameraConfig:
    return MainCameraConfig(**{**NO_RULE.__dict__, **changes})


def test_main_camera_needs_every_criterion_that_is_set() -> None:
    wide = {"n_frames": 50, "green_share": 0.7, "box_height": 0.08, "n_boxes": 14.0}
    closeup = {"n_frames": 50, "green_share": 0.6, "box_height": 0.45, "n_boxes": 2.0}
    heights = _rule(box_height_lo=0.03, box_height_hi=0.14, min_boxes=6)
    assert is_main_camera(**wide, cut=CUT, rule=heights)
    assert not is_main_camera(**closeup, cut=CUT, rule=heights)
    # Green share alone lets the close-up on grass through: the weakness of that signal.
    assert is_main_camera(**closeup, cut=CUT, rule=_rule(green_share_min=0.5))
    assert not is_main_camera(**wide, cut=CUT, rule=_rule(green_share_min=0.8))
    # No criterion set: every shot that is long enough counts.
    assert is_main_camera(**closeup, cut=CUT, rule=NO_RULE)


def test_a_short_shot_is_never_main_camera() -> None:
    flash = {"n_frames": CUT.min_shot_frames - 1, "green_share": 0.9, "box_height": 0.08}
    assert not is_main_camera(**flash, n_boxes=14.0, cut=CUT, rule=NO_RULE)


def test_a_shot_without_boxes_fails_a_box_criterion() -> None:
    empty = {"n_frames": 50, "green_share": 0.9, "box_height": float("nan"), "n_boxes": 0.0}
    assert not is_main_camera(**empty, cut=CUT, rule=_rule(box_height_lo=0.03))


def test_known_cuts_are_found_at_their_frames(tmp_path: Path) -> None:
    video = tmp_path / "a.avi"
    _write(video, [(GRASS, 20), (STAND, 15), (KIT, 10)])
    shots = detect_shots(video, CFG)
    assert [(s.first_frame, s.last_frame) for s in shots] == [(1, 20), (21, 35), (36, 45)]
    assert shots[0].green_share > 0.8 and shots[1].green_share < 0.1
    assert all(np.isnan(s.box_height) and np.isnan(s.n_boxes) for s in shots)
    assert all(s.main_camera for s in shots)


def test_a_moving_camera_gives_one_shot(tmp_path: Path) -> None:
    # The same scene sliding sideways by 4 px per frame: every frame differs, none jumps.
    wide = np.zeros((HEIGHT, WIDTH * 3, 3), dtype=np.uint8)
    wide[:] = GRASS
    for x in range(0, WIDTH * 3, 40):
        wide[30:60, x : x + 12] = KIT
    video = tmp_path / "pan.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    for i in range(40):
        writer.write(np.ascontiguousarray(wide[:, 4 * i : 4 * i + WIDTH]))
    writer.release()
    assert [(s.first_frame, s.last_frame) for s in detect_shots(video, CFG)] == [(1, 40)]


def test_a_flash_is_its_own_short_shot_and_not_main_camera(tmp_path: Path) -> None:
    video = tmp_path / "flash.avi"
    _write(video, [(GRASS, 20), (STAND, 5), (GRASS, 20)])
    shots = detect_shots(video, CFG)
    assert [(s.first_frame, s.last_frame) for s in shots] == [(1, 20), (21, 25), (26, 45)]
    assert [s.main_camera for s in shots] == [True, False, True]


def test_box_heights_come_from_the_callback_as_a_share_of_the_frame(tmp_path: Path) -> None:
    video = tmp_path / "a.avi"
    _write(video, [(GRASS, 20), (STAND, 20)])

    def heights(image: np.ndarray) -> np.ndarray:
        # Small players on grass, two large ones on the other scene.
        on_grass = green_share(image, GREEN_LO, GREEN_HI) > 0.5
        return np.full(12, 9.6) if on_grass else np.array([48.0, 38.4])

    rule = _rule(box_height_lo=0.03, box_height_hi=0.14, min_boxes=6)
    shots = detect_shots(video, ShotConfig(cut=CUT, main_camera=rule), heights)
    assert [s.box_height for s in shots] == pytest.approx([0.1, 0.45])
    assert [s.n_boxes for s in shots] == [12.0, 2.0]
    assert [s.main_camera for s in shots] == [True, False]


def test_a_box_criterion_without_a_detector_is_an_error(tmp_path: Path) -> None:
    video = tmp_path / "a.avi"
    _write(video, [(GRASS, 20)])
    with pytest.raises(ValueError, match="needs player boxes"):
        detect_shots(video, ShotConfig(cut=CUT, main_camera=_rule(min_boxes=6)))
    with pytest.raises(ValueError, match="cannot open video"):
        detect_shots(tmp_path / "missing.avi", CFG)


def test_the_cache_keeps_the_signals_and_follows_new_thresholds(tmp_path: Path) -> None:
    video = tmp_path / "a.avi"
    _write(video, [(GRASS, 20), (STAND, 20)])
    cache = tmp_path / "cache" / "a.json"
    calls = []

    def heights(image: np.ndarray) -> np.ndarray:
        calls.append(1)
        return np.full(10, 9.6)

    first = load_or_detect(video, CFG, cache, heights)
    n_calls = len(calls)
    assert n_calls == 2 * NO_RULE.sample_frames and all(s.main_camera for s in first)
    # Same file and cut settings: read back, nothing is decoded or detected again.
    assert load_or_detect(video, CFG, cache, heights) == first
    assert len(calls) == n_calls
    # New thresholds reuse the stored signals and only move the flag.
    strict = ShotConfig(cut=CUT, main_camera=_rule(green_share_min=0.5))
    again = load_or_detect(video, strict, cache, heights)
    assert len(calls) == n_calls
    assert [s.main_camera for s in again] == [True, False]
    # Other cut settings are another scan.
    other = ShotConfig(cut=CutConfig(**{**CUT.__dict__, "threshold": 0.5}), main_camera=NO_RULE)
    load_or_detect(video, other, cache, heights)
    assert len(calls) == 2 * n_calls


def test_a_cache_without_boxes_is_not_used_when_boxes_are_asked(tmp_path: Path) -> None:
    video = tmp_path / "a.avi"
    _write(video, [(GRASS, 20)])
    cache = tmp_path / "a.json"
    assert np.isnan(load_or_detect(video, CFG, cache)[0].box_height)
    shots = load_or_detect(video, CFG, cache, lambda image: np.full(10, 9.6))
    assert shots[0].box_height == pytest.approx(0.1)


def test_thumbnails_and_the_contact_sheet(tmp_path: Path) -> None:
    video = tmp_path / "a.avi"
    _write(video, [(GRASS, 20), (STAND, 20), (KIT, 20)])
    shots = detect_shots(video, CFG)
    thumbs = shot_thumbnails(video, shots, width_px=40)
    assert [t.shape for t in thumbs] == [(24, 40, 3)] * 3
    # The middle frame of each shot: mostly its scene colour.
    assert green_share(thumbs[0], GREEN_LO, GREEN_HI) > 0.8
    assert green_share(thumbs[1], GREEN_LO, GREEN_HI) < 0.1
    sheet = contact_sheet(thumbs, ["1 M", "2 -", "3 M"], columns=2)
    assert sheet.shape[1] == 2 * 40 and sheet.shape[0] > 2 * 24  # two rows plus label strips
    assert contact_sheet([], [], columns=2).size == 0


def test_shot_config_reads_its_sections() -> None:
    raw = {
        "cut": {
            "width_px": 160,
            "bins": [16, 4, 4],
            "threshold": 0.3,
            "ratio": 3.0,
            "window": 12,
            "min_shot_frames": 12,
        },
        "main_camera": {
            "sample_frames": 5,
            "green_lo": [35, 40, 40],
            "green_hi": [85, 255, 255],
            "green_share_min": None,
            "box_height_lo": 0.03,
            "box_height_hi": 0.14,
            "min_boxes": 6,
        },
    }
    cfg = ShotConfig.from_dict(raw)
    assert cfg.cut.bins == (16, 4, 4) and cfg.cut.min_shot_frames == 12
    assert cfg.main_camera.green_share_min is None and cfg.main_camera.min_boxes == 6
    assert cfg.main_camera.needs_boxes
    assert not NO_RULE.needs_boxes
    bad = {**raw, "cut": {**raw["cut"], "min_shot_frames": 0}}
    with pytest.raises(ValueError, match="min_shot_frames"):
        ShotConfig.from_dict(bad)
    bad = {**raw, "main_camera": {**raw["main_camera"], "box_height_lo": 0.2}}
    with pytest.raises(ValueError, match="box_height_lo"):
        ShotConfig.from_dict(bad)


def test_a_shot_knows_its_length() -> None:
    shot = Shot(11, 30, green_share=0.5, box_height=0.1, n_boxes=10.0, main_camera=True)
    assert shot.n_frames == 20
