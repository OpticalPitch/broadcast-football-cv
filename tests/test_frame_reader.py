"""Perf branch: ``seek_frames`` gives ``soccertrack.iter_frames``'s frames bit for bit.

The clips are synthetic, each frame showing its own 1-based number as a row of black and
white blocks, so a frame's identity is read from its pixels, not from the reader's count.
The x264 clips (long GOP, B-frames; variable frame rate) need an ``ffmpeg`` binary on the
PATH as a test tool only; without one those tests skip.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest

from bfcv import frame_reader as fr
from bfcv import soccertrack

W, H, BITS, BLOCK = 192, 96, 12, 16


def picture(n: int) -> np.ndarray:
    """Frame ``n``: its number in binary as blocks along the top, a gradient below that
    differs from frame to frame (so a wrong frame never decodes to the same pixels)."""
    image = np.zeros((H, W, 3), np.uint8)
    for b in range(BITS):
        if n >> b & 1:
            image[:BLOCK, b * BLOCK : (b + 1) * BLOCK] = 255
    ramp = (np.arange(W)[None, :] + 3 * n + np.arange(H - BLOCK - 8)[:, None]) % 256
    image[BLOCK + 8 :, :, 1] = ramp.astype(np.uint8)
    return image


def number(image: np.ndarray) -> int:
    means = [image[2 : BLOCK - 2, b * BLOCK + 2 : (b + 1) * BLOCK - 2].mean() for b in range(BITS)]
    return sum(1 << b for b, m in enumerate(means) if m > 127)


def opencv_clip(path: Path, n: int, fourcc: str = "mp4v") -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), 25.0, (W, H))
    for k in range(1, n + 1):
        writer.write(picture(k))
    writer.release()
    return path


def ffmpeg_clip(path: Path, n: int, args: list[str]) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("no ffmpeg on the PATH to make the clip")
    raw = b"".join(picture(k).tobytes() for k in range(1, n + 1))
    done = subprocess.run(
        [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{W}x{H}", "-r", "25", "-i", "-", *args, str(path)],
        input=raw, capture_output=True,
    )  # fmt: skip
    if done.returncode != 0:
        pytest.skip(f"ffmpeg cannot make the clip: {done.stderr.decode()[-200:]}")
    return path


def read_all(reader: Iterator[tuple[int, np.ndarray]]) -> tuple[list, Exception | None]:
    got = []
    try:
        for item in reader:
            got.append(item)
    except ValueError as e:
        return got, e
    return got, None


def assert_same_as_reference(path: Path, frames: Iterable[int], **kw) -> list[int]:
    frames = list(frames)
    ref, ref_err = read_all(soccertrack.iter_frames(path, frames))
    got, err = read_all(fr.seek_frames(path, frames, **kw))
    assert [f for f, _ in got] == [f for f, _ in ref]
    for (f, a), (_, b) in zip(got, ref, strict=True):
        assert a.dtype == np.uint8 and a.shape == (H, W, 3)
        assert np.array_equal(a, b), f"frame {f}: pixels differ from the sequential read"
        assert number(a) == f, f"frame {f} shows {number(a)}"
    assert (err is None) == (ref_err is None) and str(err) == str(ref_err)
    return [f for f, _ in got]


class CountingCapture:
    """A ``cv2.VideoCapture`` that counts seeks and decoded frames. It wraps one, as
    OpenCV's classes are not safe to subclass (a freed subclass instance corrupted the
    heap and crashed a later test)."""

    real = cv2.VideoCapture
    seeks = 0
    decoded = 0

    def __init__(self, *a: object) -> None:
        self._c = CountingCapture.real(*a)

    def set(self, prop: int, value: float) -> bool:
        if prop == cv2.CAP_PROP_POS_FRAMES:
            CountingCapture.seeks += 1
        return self._c.set(prop, value)

    def read(self) -> tuple[bool, np.ndarray]:
        CountingCapture.decoded += 1
        return self._c.read()

    def grab(self) -> bool:
        CountingCapture.decoded += 1
        return self._c.grab()

    def __getattr__(self, name: str) -> object:
        return getattr(self._c, name)


REQUESTS = [
    [1],
    [1, 2, 3],
    [600],  # the last frame
    [599, 600],
    [1, 600],
    [5, 3, 3, 4, 9],  # unsorted, repeated
    list(range(480, 500, 2)),  # a late window, every other frame
    [*range(100, 151, 5), *range(140, 200, 2), *range(420, 431)],  # overlapping windows
    [*range(30, 41), *range(41, 60)],  # adjacent windows
    [13, 14, 61, 62, 63, 64, 65, 300, 551],  # seek, grab, seek
    [],
]


@pytest.fixture(scope="module")
def mp4v(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return opencv_clip(tmp_path_factory.mktemp("clips") / "mp4v.mp4", 600)


@pytest.mark.parametrize("frames", REQUESTS)
def test_seek_reads_what_the_sequential_read_reads(mp4v: Path, frames: list[int]) -> None:
    assert assert_same_as_reference(mp4v, frames) == sorted(set(frames))


def test_the_index_of_an_opencv_mp4(mp4v: Path) -> None:
    timing = fr.mp4_timing(mp4v)
    assert timing.n_frames == 600 and timing.fps == pytest.approx(25.0)
    assert not timing.b_frames and 1 <= timing.max_gop < 600


def test_sparse_late_frames_seek_and_decode_few(
    mp4v: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    CountingCapture.seeks = CountingCapture.decoded = 0
    monkeypatch.setattr(fr.cv2, "VideoCapture", CountingCapture)
    gop = fr.mp4_timing(mp4v).max_gop
    fallbacks: list[str] = []
    got = [f for f, _ in fr.seek_frames(mp4v, [520, 522, 524, 590], fallbacks.append)]
    assert got == [520, 522, 524, 590] and not fallbacks
    assert CountingCapture.seeks == 2
    # the reader's own reads and grabs; OpenCV's seek decodes up to a GOP more inside
    assert CountingCapture.decoded <= 4 + 4 + 2 * gop


def test_missing_frames_raise_as_the_reference_does(mp4v: Path) -> None:
    assert assert_same_as_reference(mp4v, [590, 600, 601, 700]) == [590, 600]
    assert assert_same_as_reference(mp4v, [0, 3]) == [3]  # frame 0 is never in a video


def test_a_long_gop_clip_with_b_frames(tmp_path: Path) -> None:
    x264 = ["-c:v", "libx264", "-g", "250", "-bf", "3", "-pix_fmt", "yuv420p"]
    clip = ffmpeg_clip(tmp_path / "bframes.mp4", 600, x264)
    timing = fr.mp4_timing(clip)
    assert timing.b_frames and timing.max_gop == 250 and timing.n_frames == 600
    for frames in REQUESTS:
        assert_same_as_reference(clip, frames, on_fallback=pytest.fail)


def test_a_late_starting_track_keeps_its_frame_numbers(tmp_path: Path) -> None:
    # an empty edit delays the whole track, as in the club footage's first half
    clip = ffmpeg_clip(tmp_path / "late.mp4", 300, ["-c:v", "libx264", "-g", "50", "-bf", "0",
                                                    "-pix_fmt", "yuv420p", "-output_ts_offset",
                                                    "1"])  # fmt: skip
    fr.mp4_timing(clip)
    for frames in ([1], [250, 251, 300], [7, 160, 299]):
        assert_same_as_reference(clip, frames, on_fallback=pytest.fail)


def test_variable_frame_rate_falls_back_to_the_sequential_read(tmp_path: Path) -> None:
    clip = ffmpeg_clip(tmp_path / "vfr.mp4", 300, [
        "-vf", "setpts='if(lt(N,100),N,100+2*(N-100))/(25*TB)'", "-fps_mode", "vfr",
        "-c:v", "libx264", "-g", "50", "-pix_fmt", "yuv420p"])  # fmt: skip
    with pytest.raises(fr.NotIndexable, match="variable frame rate"):
        fr.mp4_timing(clip)
    fallbacks: list[str] = []
    assert_same_as_reference(clip, [3, 150, 260, 300], on_fallback=fallbacks.append)
    assert len(fallbacks) == 1 and "variable frame rate" in fallbacks[0]


def test_another_container_falls_back(tmp_path: Path) -> None:
    clip = opencv_clip(tmp_path / "mjpg.avi", 120, "MJPG")
    fallbacks: list[str] = []
    assert_same_as_reference(clip, [2, 60, 119], on_fallback=fallbacks.append)
    assert len(fallbacks) == 1 and "moov" in fallbacks[0]


def test_frame_reader_names_the_two_readers(mp4v: Path) -> None:
    seq = fr.frame_reader("sequential")
    assert [f for f, _ in seq(mp4v, [4, 2], print)] == [2, 4]
    assert fr.frame_reader("seek") is fr.seek_frames
    with pytest.raises(ValueError, match="video_reader"):
        fr.frame_reader("pyav")
