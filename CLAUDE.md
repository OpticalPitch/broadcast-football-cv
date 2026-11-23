# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Broadcast pitch control and ball-touch detection from SoccerNet GSR clips (package `bfcv`).
Continuation of the MSc thesis repo `soccernet-setpiece-vision` (frozen at tag `v1.0-thesis`, read-only reference; its local path is in `CLAUDE.local.md`, which is gitignored and must be created on each machine).

The repo has two roles. The research core (thesis parity, goldens, measured rounds) is strict. The product path (anything that could run on customer footage) additionally follows the licence rules below. Commercial intent: the repo is private.

## Plans
- `docs/plans/project1-pitch-control-plan.md` (pitch control, A1 to A5, L1 licensing) and `docs/plans/project2-touch-detection-plan.md` (touches, B1 to B6, applications) are the source of truth for scope, order, decisions and every measured number. Read the relevant section before starting a task.
- Anything that enters a measuring round (features, metrics, configs, new folders under `src/`) must be in the plan. Add it to the plan first, or ask.
- Supporting changes need no plan entry: helpers, tests, fixtures, and refactors that leave behaviour and goldens identical.
- Exploration goes into `notebooks/`. Notebooks read outputs and never contain pipeline logic.
- A measuring round is disclosed: definitions, bounds and pass rules go into the plan doc and the config before the run, and nothing is changed after a run without a written decision. Results, including "not met", are written back into the plan doc. Bounds and pass-rule values are the owner's decision: propose them, do not invent them.
- `docs/licensing.md` is the licence inventory (audit of 2026-11-03). L1 in the Project 1 plan holds the options per blocker. `docs/plans/l1-detector-tracker-task.md` is the L1 detector and tracker task, taken up by A6; its checkboxes are ticked in A6, not there.

## Commands
- Install: `uv sync`
- Tests: `uv run pytest -q -m "not slow"` (what to run after a change); one test: `uv run pytest -q tests/test_video.py::test_probe_reads_size_rate_and_length`
- CI runs `uv sync --locked`, then `uv run pytest -m "not golden"` plus `ruff check` and `ruff format --check`.
- Golden regression (needs `data/golden/`, skipped otherwise): `uv run pytest -q -m "golden and not slow"`. The slow one runs the real pipeline per clip, minutes each: `uv run pytest -q tests/test_pipeline_golden.py -k "SNGS-066 or SNGS-067"`. Run both after touching `pipeline.run_clip` or any ported stage.
- Lint/format: `uv run ruff check . --fix && uv run ruff format .` (line length 100)
- Pipeline: `uv run bfcv run <config>` / `uv run bfcv eval <config>`; `<config>` is the stem of `configs/<config>.yaml`. `bfcv click <config> <clip_id>` and `bfcv annotate <config> <clip_id>` open OpenCV windows for the analyst. `bfcv render` is not implemented.
- Demo: `uv run --group demo streamlit run src/bfcv/demo/app.py` (Streamlit is its own dependency group; bound to localhost by `.streamlit/config.toml`).
- A6 runbook (dataset, pseudo-labels, audit, CVAT setup and start, training, R2): `docs/a6-detector-dataset.md`. CVAT runs from its own checkout outside the repo (`~/Dev/cvat` here), never from this one.
- RF-DETR backend (L1 option (b)): `uv sync --group rfdetr`, then `uv run --group rfdetr bfcv run l1_rfdetr_medium`. The group is optional; the core environment, CI and the goldens do not have it.
- `.env` holds `SOCCERNET_LOCAL_DIR` (raw GSR data, on an external disk that must be mounted), for A5 `VIDEO_LOCAL_DIR` and `TVCALIB_DIR`, and for the RF-DETR backend `RFDETR_WEIGHTS_DIR` (checkpoints downloaded by hand, pinned by sha256 in the config; the code downloads none). Variables set in the environment win over `.env`.

## Architecture
- Package code lives only in `src/bfcv/`. Notebooks and the demo read outputs, they never contain pipeline logic.
- One YAML per experiment in `configs/`. No hardcoded paths or thresholds in code. `cli._run` and `cli._eval` pick the kind of run from a top-level key of the YAML (`pressure`, `pass_reception`, `first_contact`, `depth`, `attribution`, `rest_kick`, `classifier`, `contact`, `camera_motion`, `pose`, `ball_box_cache`, `ball_boxes`, `detector_round`, `train`, `dataset`, `shots`, `videos`, `heldout`, `player_boxes`, `tile_boxes`, `tile_relink`, `window_teams`, `window_calib`); a config with none of them is a pitch control pipeline config (`PipelineConfig`). The first matching key wins, in the order of the `if` chain, so a new kind goes into both chains at the right place. `_eval` has no branch for `depth`, `camera_motion`, `pose`, `ball_boxes`, `train`, `shots` and `videos`; those fall through to `load_eval_config`. `_eval` refuses `ball_box_cache` (nothing to score). Each kind has its own config dataclass with `from_dict` (`bfcv/pipeline.py`, `bfcv/touch/config.py`).
- Pitch control pipeline (`bfcv/pipeline.py`, Project 1): `run_clip` does detection and tracking, team assignment, projection to the pitch, the resting ball, then the Shaw model. Every stage sits behind a protocol in `bfcv/interfaces.py` (`Detector`, `Tracker`, `TeamAssigner`, `BallTracker`, `Calibrator`) with dataclass outputs; concrete implementations (Ultralytics YOLO and others) are adapters behind these and never imported elsewhere. A pipeline config with a `detector:` section (`backend: rfdetr`) gets `RFDetrDetector` (`bfcv/detection_rfdetr.py`) and the standalone `ByteTrackTracker` (`bfcv/tracking.py`) in place of the Ultralytics adapters; without the section a config takes the Ultralytics path, as every config before L1 does.
- Touch detection (`bfcv/touch/`, Project 2) is a chain of separate configs, each reading the tables the previous one wrote under `outputs/<config>/`: ball track and camera motion, pose, per-frame features, touch classifier (matches held out), kick from the rest, attribution, then the applications (first contact, pass reception, pressure at receipt). It uses the GSR ground-truth player boxes and teams throughout and runs in two variants, ground-truth ball and pipeline ball. Config names carry the variant and the round (`b5_touch_gt_stacked`, `app_pressure_track_stacked`).
- Homographies are cached (`data/golden/homographies_tvcalib.parquet`, frames 1 to 31 per clip). Never rerun TVCalib for the cohort. Inside the touch label windows there is no cache: positions come from homographies fitted to the label boxes (`label_homography`) or from the cached one carried by camera motion. The live TVCalib run (`calibration.calibrate`) is only for video files without a cache.
- Held-out test (H1, `bfcv/heldout.py`, `bfcv/eval/heldout.py`): a config with a `heldout:` section runs every labelled GSR clip, the 33 of `cohort.actions` and the classes of `heldout.actions`, on live TVCalib, one clip at a time into `outputs/<config>/parts/` (resumable). Its eval builds GT players from the labels and scores detection, position, calibration and team purity per group.
- Video files (A5, `bfcv/video.py`): a config with a `videos:` section cuts each file into the same `img1/000001.jpg` layout a GSR clip has, calibrates it live and runs the unchanged pipeline. A clip without a label file takes its frames from the JPEGs; `action_class: none` runs no ball stage and gives no pitch control.
- Shots (A6, `bfcv/shots.py`, own code on OpenCV and NumPy): cuts on frame differences, shots as 1-based frame ranges of the file, a main-camera flag per shot. A config with a top-level `shots:` section writes one row per shot for every file under a video directory. In a `videos:` config, `videos.shots` gives one clip per main-camera shot and `anchor_frame` makes the dead-ball frame of the file frame 1 of the clip; without those keys an entry is one shot from `start_s`, as before.
- Detector dataset (A6, `bfcv/dataset.py`): a config with a `dataset:` section samples frames from the main-camera shots of every match folder (`wyscout/<match>` and `streams/<match>` under `VIDEO_LOCAL_DIR`), a fixed time apart at the frame rate of each file, splits by match as named in the config, and pre-labels them in COCO format; `bfcv eval` on it checks the corrected COCO exports against the frozen frame list and writes `outputs/<config>/<split>/_annotations.coco.json`. The frame list is never resampled: changed settings need another `out_dir`. `dataset.ignore` names a label for coarse regions over the bench and the crowd in the evaluation splits; they are no class, stay out of the training layout and go to `ignore/<split>.json`. `dataset.pseudo_labels` (PR 8, `bfcv/pseudo_labels.py`) labels the train split by teachers instead of by hand: `bfcv run` caches their boxes under `pseudo/`, reports, and writes `corrected/train.json` with a list of dropped frames only once `frozen` is set; it needs `--group rfdetr` for the second opinion. Its `audit` draws a frozen sample of train frames under `audit/` for hand correction and scores the rule against it only once `audit.pass_rule` is set.
- Detector round (A6, R2, `bfcv/eval/detector_round.py`): a config with a `detector_round:` section runs several detectors (Ultralytics or RF-DETR, built in `cli._round_detectors`) over the val and test split of a detector dataset pinned by its checksum, boxes from a score floor up. Its eval fixes the operating thresholds on the val split, scores the test split once with every system (metrics in `bfcv/eval/detection.py`), and prints the pass rule; set 2 of the round is read from the results tables of the pipeline configs named in the config.
- Detector training (A6, `bfcv/training.py`, group `rfdetr`): a config with a `train:` section fine-tunes RF-DETR on such a dataset. It refuses to start unless every split is checked, `dataset.split_frozen` is set, and the dataset checksum and the start weights are pinned in the config. Checkpoints go under `weights/` with a copy of the config and a run card (commit, dataset checksum). No real training in tests outside the one `slow` dry run.
- Frames are 1-based indices, never seconds. Pitch coordinates are metres with the origin at a pitch corner, 105 by 68.

## Eval
- `bfcv eval` writes one results table per run to `outputs/eval/<config>__<commit>[-dirty].parquet`, with config name and commit hash.
- Pipeline configs: only the six checks in the plan (the five from Eval plus the A4 ranking test). Thesis-grade stats (ICC, Bland-Altman, bootstrap) are not part of per-run eval.
- Touch and application configs are scored against the hand labels in `data/labels/` at ±2 and ±5 frames; a pass rule, where there is one, is in the config.
- Numbers measured on SoccerNet frames describe the research pipeline, not a product. Say so wherever they are reported.

## Thesis parity
- The pipeline was ported from the thesis one cut point at a time. On CPU with fixed seeds it is bit-reproducible on one machine at one thread count (`num_threads` in the config), not across machines (owner decision of 2026-11-21, Project 1 plan, Step 0). The fast golden tests on stored tables use exact equality against `data/golden/` (checksums in `tests/golden/MANIFEST.sha256`). The slow pipeline golden (`tests/test_pipeline_golden.py`) is exact on every discrete column and compares float columns within the absolute tolerances stated in that test. Any tolerance must be explicit in the test and never loosened silently.
- `configs/thesis_baseline.yaml` must keep reproducing the goldens. Thesis behaviour that looks wrong (e.g. the `pc_in_box` sign inversion) is not "fixed" in place; changes come as new configs and are measured through eval.
- If a regression test fails, report the diff (`tests/golden_diff.py` finds the first diverging row of two detection tables).
- `data/reference/` holds the ground truth for eval; `setpieces.parquet` there is the thesis StatsBomb Euro 2024 context table, not the SoccerNet cohort. The cohort is the 33 clips of the homography cache (SNGS-125 has no ground truth in frames 1 to 31).

## Dependencies
- Core dependencies are pinned in `pyproject.toml` for golden reproducibility. Do not bump them.
- A new dependency goes into its own optional group, never into the core set, so goldens stay untouched. It needs a licence check first (see Licence rules).

## Code style
- Python 3.11+, type hints, dataclasses for stage outputs, NumPy arrays with documented shapes and units (pixels vs metres, frame index vs seconds).
- English only in code, comments, docstrings and commit messages.
- Fixed seeds. No network calls in tests, and no real model inference outside `slow` tests: tests build synthetic clips and fake detectors (`tests/fake_yolo.py`, helpers in `tests/test_pipeline.py`).

## Data and licensing
- `data/`, `weights/` and `outputs/` are gitignored. Reading them and running the pipeline is fine; never commit anything from them, and never write under `data/` from a run (`data/golden/` is never overwritten). `data/cache/b3_ball_boxes/` is the frozen B3 ball box cache the ball track reads (66 `.npz`, recovered 2026-11-23); `bfcv run b3_ball_box_cache` rebuilds it into `outputs/` only (about 7 h on CPU), and replacing the frozen copy is an owner decision.
- SoccerNet video is under an NDA for non-commercial research; the leagues hold the copyright. Weights trained on SoccerNet, and anything derived from the video, are research only.
- Ultralytics is AGPL-3.0: keep it swappable behind `Detector` and `Tracker`. Pose and depth models must be Apache 2.0 or similar (rtmlib/RTMPose weights are UNVERIFIED, see the audit).
- Other footage: local files only, nothing is downloaded by the code.

### Licence rules for the product path
- Before adding a dependency or model weights, check the licence against a primary source and add a row to `docs/licensing.md` in the same PR: licence, training data, verdict for closed SaaS and for in-house services. If it cannot be confirmed, the verdict is UNVERIFIED, never "fine".
- Copyleft code (AGPL, GPL), weights without a licence, and anything trained on SoccerNet or on data of unknown terms live only behind a protocol adapter in an optional dependency group. Product-path code outside the adapter never imports them.
- SoccerNet-derived material (frames, renderings, demo images, golden outputs, tables derived from the video) never goes into the README, a landing page, a deck, sales material or a customer demo. Short annotated clips with academic framing, as the SoccerNet team allowed, are the only exception.
- Models for the product are trained only on owned or licensed footage. Collecting footage follows the decision recorded in L1; do not start before it.
- Customer footage is processed only under a written agreement; training on it needs separate, explicit rights.

## Workflow
- Tasks with a checkbox in a plan file: implement directly on a feature branch, small commits, conventional commit messages, PR into `main`. Never push to `main`.
- Plan mode first, and wait for approval, for: tasks without a plan entry; changes to `pipeline.run_clip` or any ported stage; anything touching goldens or pinned dependencies; and every measuring round (definitions and pass rule are written and approved before the run).
- After each task: run tests and ruff, then tick the matching checkbox in the plan file and write the result there.
- If a request conflicts with a rule in this file, say so and ask. Do not silently work around it.
