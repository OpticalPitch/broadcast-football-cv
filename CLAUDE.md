# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Broadcast pitch control and ball-touch detection from SoccerNet GSR clips (package `bfcv`).
Continuation of the MSc thesis repo `soccernet-setpiece-vision` (frozen at tag `v1.0-thesis`, read-only reference; its local path is in `CLAUDE.local.md`).

## Plans
- `docs/plans/project1-pitch-control-plan.md` (pitch control, A1 to A5, L1 licensing) and `docs/plans/project2-touch-detection-plan.md` (touches, B1 to B6, applications) are the source of truth for scope, order, decisions and every measured number. Read the relevant section before starting a task.
- Do not add features, metrics or folders that are not in the plan. Ask first.
- A measuring round is disclosed: definitions, bounds and pass rules go into the plan doc and the config before the run, and nothing is changed after a run without a written decision. Results, including "not met", are written back into the plan doc.

## Commands
- Install: `uv sync`
- Tests: `uv run pytest -q -m "not slow"` (what to run after a change); one test: `uv run pytest -q tests/test_video.py::test_probe_reads_size_rate_and_length`
- CI runs `uv run pytest -m "not golden"` plus `ruff check` and `ruff format --check`.
- Golden regression (needs `data/golden/`, skipped otherwise): `uv run pytest -q -m "golden and not slow"`. The slow one runs the real pipeline per clip, minutes each: `uv run pytest -q tests/test_pipeline_golden.py -k "SNGS-066 or SNGS-067"`. Run both after touching `pipeline.run_clip` or any ported stage.
- Lint/format: `uv run ruff check . --fix && uv run ruff format .` (line length 100)
- Pipeline: `uv run bfcv run <config>` / `uv run bfcv eval <config>`; `<config>` is the stem of `configs/<config>.yaml`. `bfcv click <config> <clip_id>` and `bfcv annotate <config> <clip_id>` open OpenCV windows for the analyst. `bfcv render` is not implemented.
- Demo: `uv run --group demo streamlit run src/bfcv/demo/app.py` (Streamlit is its own dependency group; bound to localhost by `.streamlit/config.toml`).
- `.env` holds `SOCCERNET_LOCAL_DIR` (raw GSR data, on an external disk that must be mounted), and for A5 `VIDEO_LOCAL_DIR` and `TVCALIB_DIR`. Variables set in the environment win over `.env`.

## Architecture
- Package code lives only in `src/bfcv/`. Notebooks and the demo read outputs, they never contain pipeline logic.
- One YAML per experiment in `configs/`. No hardcoded paths or thresholds in code. `cli._run` and `cli._eval` pick the kind of run from a top-level key of the YAML (`pressure`, `pass_reception`, `first_contact`, `attribution`, `rest_kick`, `classifier`, `contact`, `camera_motion`, `pose`, `ball_boxes`, `videos`, `heldout`, `player_boxes`, `tile_boxes`, `tile_relink`, `window_teams`, `window_calib`); a config with none of them is a pitch control pipeline config (`PipelineConfig`). Each kind has its own config dataclass with `from_dict` (`bfcv/pipeline.py`, `bfcv/touch/config.py`).
- Pitch control pipeline (`bfcv/pipeline.py`, Project 1): `run_clip` does detection and tracking, team assignment, projection to the pitch, the resting ball, then the Shaw model. Every stage sits behind a protocol in `bfcv/interfaces.py` (`Detector`, `Tracker`, `TeamAssigner`, `BallTracker`, `Calibrator`) with dataclass outputs; concrete implementations (Ultralytics YOLO and others) are adapters behind these and never imported elsewhere.
- Touch detection (`bfcv/touch/`, Project 2) is a chain of separate configs, each reading the tables the previous one wrote under `outputs/<config>/`: ball track and camera motion, pose, per-frame features, touch classifier (matches held out), kick from the rest, attribution, then the applications (first contact, pass reception, pressure at receipt). It uses the GSR ground-truth player boxes and teams throughout and runs in two variants, ground-truth ball and pipeline ball. Config names carry the variant and the round (`b5_touch_gt_stacked`, `app_pressure_track_stacked`).
- Homographies are cached (`data/golden/homographies_tvcalib.parquet`, frames 1 to 31 per clip). Never rerun TVCalib for the cohort. Inside the touch label windows there is no cache: positions come from homographies fitted to the label boxes (`label_homography`) or from the cached one carried by camera motion. The live TVCalib run (`calibration.calibrate`) is only for video files without a cache.
- Held-out test (H1, `bfcv/heldout.py`, `bfcv/eval/heldout.py`): a config with a `heldout:` section runs every labelled GSR clip, the 33 of `cohort.actions` and the classes of `heldout.actions`, on live TVCalib, one clip at a time into `outputs/<config>/parts/` (resumable). Its eval builds GT players from the labels and scores detection, position, calibration and team purity per group.
- Video files (A5, `bfcv/video.py`): a config with a `videos:` section cuts each file into the same `img1/000001.jpg` layout a GSR clip has, calibrates it live and runs the unchanged pipeline. A clip without a label file takes its frames from the JPEGs; `action_class: none` runs no ball stage and gives no pitch control.
- Frames are 1-based indices, never seconds. Pitch coordinates are metres with the origin at a pitch corner, 105 by 68.

## Eval
- `bfcv eval` writes one results table per run to `outputs/eval/<config>__<commit>[-dirty].parquet`, with config name and commit hash.
- Pipeline configs: only the six checks in the plan (the five from Eval plus the A4 ranking test). Thesis-grade stats (ICC, Bland-Altman, bootstrap) are not part of per-run eval.
- Touch and application configs are scored against the hand labels in `data/labels/` at ±2 and ±5 frames; a pass rule, where there is one, is in the config.

## Thesis parity
- The pipeline was ported from the thesis one cut point at a time and is bit-reproducible on CPU with fixed seeds, so the regression tests (`@pytest.mark.golden`) use exact equality against `data/golden/` (checksums in `tests/golden/MANIFEST.sha256`). Any tolerance must be explicit in the test and never loosened silently. Core dependencies are pinned in `pyproject.toml` for this reason; do not bump them.
- `configs/thesis_baseline.yaml` must keep reproducing the goldens. Thesis behaviour that looks wrong (e.g. the `pc_in_box` sign inversion) is not "fixed" in place; changes come as new configs and are measured through eval.
- If a regression test fails, report the diff.
- `data/reference/` holds the ground truth for eval; `setpieces.parquet` there is the thesis StatsBomb Euro 2024 context table, not the SoccerNet cohort. The cohort is the 33 clips of the homography cache (SNGS-125 has no ground truth in frames 1 to 31).

## Code style
- Python 3.11+, type hints, dataclasses for stage outputs, NumPy arrays with documented shapes and units (pixels vs metres, frame index vs seconds).
- English only in code, comments, docstrings and commit messages.
- Fixed seeds. No network calls in tests, and no real model inference outside `slow` tests: tests build synthetic clips and fake detectors (`tests/fake_yolo.py`, helpers in `tests/test_pipeline.py`).

## Data and licensing
- `data/`, `weights/` and `outputs/` are gitignored. Reading them and running the pipeline is fine; never commit anything from them, and never write under `data/` from a run (`data/golden/` is never overwritten).
- SoccerNet data and weights trained on it: non-commercial only. Images that show SoccerNet frames are for research use, not for public material.
- The repo is private with commercial intent; open licence questions are listed under L1 in the Project 1 plan. Ultralytics is AGPL-3.0: keep it swappable behind `Detector`. Pose/depth models must be Apache 2.0 or similar (rtmlib/RTMPose, Depth Anything V2 Small).
- Other footage: local files only, nothing is downloaded by the code.

## Workflow
- Start non-trivial tasks in plan mode and wait for approval.
- Small commits, conventional commit messages, feature branches, PRs into `main`. Never push to `main`.
- After each task: run tests and ruff, then tick the matching checkbox in the plan file and write the result there.
