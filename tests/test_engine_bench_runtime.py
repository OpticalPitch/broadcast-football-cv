"""The runtime benchmark (step 1.8, Part C): config, the per-window engine config, the
run summary, coverage and the sums, on constructed inputs (no video)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from bfcv.engine import bench_runtime as br
from bfcv.engine.run import EngineError

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def raw() -> dict[str, Any]:
    return yaml.safe_load((CONFIGS / "bench_runtime.yaml").read_text())[br.KIND]


def test_the_config_names_ten_windows_of_eight_matches() -> None:
    cfg = br.BenchConfig.from_dict("bench_runtime", raw())
    assert len(cfg.windows) == 10
    assert len({br.match_of(w) for w in cfg.windows}) == 8
    assert cfg.targets == {"video_s": 600, "cold_s": 10800, "warm_s": 600, "peak_rss_mib": 16384}
    assert set(cfg.replacements) == {br.match_of(w) for w in cfg.windows}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"surprise": 1}, "unknown keys"),
        ({"windows": ["streams/a/x.mp4", "streams/a/x.mp4"]}, "distinct"),
        ({"windows": ["streams/a/x.mp4", "streams/b/x.mp4"]}, "file name"),
        ({"targets": {"cold_s": 1}}, "targets"),
    ],
)
def test_a_bad_config_is_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(EngineError, match=message):
        br.BenchConfig.from_dict("x", {**raw(), **change})


def test_a_window_changes_only_the_video_and_the_output_folder() -> None:
    base = yaml.safe_load((CONFIGS / "engine_venezuela_01542.yaml").read_text())[br.RUN_KIND]
    out = br.window_config(base, "streams/m/m__1.mp4", "outputs/bench_runtime/runs")[br.RUN_KIND]
    assert {k for k in out if out[k] != base.get(k)} == {"video", "output_dir"}
    assert out["stages"] == base["stages"]


def test_the_run_summary_sums_stage_seconds() -> None:
    run = {
        "stages": [
            {"name": "detect", "seconds": 400.0, "cache_hit": False},
            {"name": "track", "seconds": 1.5, "cache_hit": True},
        ],
        "peak_rss_mib": 2048.0,
    }
    s = br.run_summary(run)
    assert s["s_detect"] == 400.0 and s["s_stages"] == 401.5
    assert s["cache_hits"] == 1 and s["peak_rss_mib"] == 2048.0


def test_coverage_counts_main_camera_frames_and_valid_calibration(tmp_path: Path) -> None:
    for d in ("ingest", "shots", "calibrate"):
        (tmp_path / d).mkdir()
    pd.DataFrame({"frame": range(10)}).to_parquet(tmp_path / "ingest" / "frames.parquet")
    pd.DataFrame(
        {"first_frame": [0, 6], "last_frame": [5, 9], "shot_type": ["main_wide", "close"]}
    ).to_parquet(tmp_path / "shots" / "shots.parquet")
    valid = [True, True, True, False, False, False, True, False, False, False]
    pd.DataFrame({"frame": range(10), "valid": valid}).to_parquet(
        tmp_path / "calibrate" / "calibration.parquet"
    )
    c = br.coverage(tmp_path)
    assert c["main_share"] == pytest.approx(0.6)
    assert c["calib_valid_share"] == pytest.approx(0.4)
    assert c["calib_valid_of_main"] == pytest.approx(0.5)


def test_totals_sum_seconds_and_keep_the_largest_peak() -> None:
    def row(phase: str, detect: float, wall: float, rss: float) -> dict[str, Any]:
        return {"phase": phase, "s_detect": detect, "wall_s": wall, "peak_rss_mib": rss,
                "video_s": 60.0}  # fmt: skip

    per = [row("cold", 400.0, 450.0, 3000.0), row("cold", 380.0, 430.0, 3500.0),
           row("warm", 0.0, 9.0, 900.0)]  # fmt: skip
    t = br.totals(per, "cold")
    assert t["s_detect"] == 780.0 and t["wall_s"] == 880.0
    assert t["peak_rss_mib_max"] == 3500.0 and t["windows"] == 2 and t["video_s"] == 120.0
