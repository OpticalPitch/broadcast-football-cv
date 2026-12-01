# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

The product repo of OpticalPitch (package `bfcv`): set-piece reports for clubs that film with a fixed or panoramic camera that sees the whole pitch. Per corner and free kick: top view, box control and box shape, teams checked by an analyst. Built and measured on SoccerTrack v2. The repo is private; commercial intent.

It grew out of the MSc thesis repo `soccernet-setpiece-vision` (tag `v1.0-thesis`, read-only; local path in `CLAUDE.local.md`, gitignored, create it on each machine) and a SoccerNet broadcast research line, frozen on 2026-12-01 (see "Research line" below).

## Docs
- `docs/plans/product-roadmap.md` is the one plan: the product, the owner decisions, the scorecard and the backlog in order. Read it before starting a task.
- `docs/STATUS.md`: one-page status and docs index. `docs/licensing.md`: licence inventory, one row per model, dependency and dataset. `docs/runbooks/`: how-to pages. `docs/archive/`: closed docs; `docs/archive/plans/` holds the earlier plans (Project 1, Project 2, E1, SoccerTrack v2 steps 0 to 9b, the labelling plan) as the record behind every number before 2026-12-01. A config or comment citing "Project 1 plan, A5, step N" means `docs/archive/plans/soccertrack-v2-plan.md`.
- Notebooks go in `notebooks/`; they read outputs and never contain pipeline logic.

## Measuring: the scorecard
- Every change to the product chain is judged on the scorecard in the roadmap (S1 to S8, SoccerTrack v2: train to fit, val 118578 to choose, test 128057 and 132831 read once per release, never to choose). A change is taken when one metric improves on val and none gets worse beyond the stated noise. No owner approval per change.
- The owner sets the scorecard targets and decides licence questions, anything public, and anything about customer footage. Everything else: choose the most effective path, act, and write the change and its numbers into the roadmap log.
- Results tables: `bfcv eval` writes `outputs/eval/<config>__<commit>[-dirty].parquet`. Numbers on SoccerTrack v2 describe university matches from one camera type; numbers on SoccerNet frames describe the frozen research pipeline. Say which wherever a number is reported.

## Commands
- Install: `uv sync`. Tests after a change: `uv run pytest -q -m "not slow"`; one test: `uv run pytest -q tests/test_video.py::test_probe_reads_size_rate_and_length`.
- CI: `uv sync --locked`, `uv run pytest -m "not golden"`, `ruff check`, `ruff format --check`.
- Lint/format: `uv run ruff check . --fix && uv run ruff format .` (line length 100).
- Pipeline: `uv run bfcv run <config>` / `uv run bfcv eval <config>`; `<config>` is the stem of `configs/<config>.yaml`. `bfcv teams <config>` opens the analyst's team check (OpenCV window); `bfcv render <config>` redraws a `pilot_report` or `panorama_demo` run's pages from its saved document without the pipeline; `bfcv click` and `bfcv annotate` are research tools.
- RF-DETR (detector, training, keypoint pose): `uv sync --group rfdetr`. `uv sync` with a group drops the others from `.venv`: add `--inexact`, or name every group you need.
- Demo (research, SoccerNet frames, localhost only): `uv run --group demo streamlit run src/bfcv/demo/app.py`.
- CVAT: `docs/runbooks/cvat.md` (runs from `~/Dev/cvat`, never from this repo); SoccerTrack v2 labelling: `docs/runbooks/soccertrack-labelling.md`.
- Long runs (hours): start detached with `nohup` and `caffeinate`; background tasks of an editor session die with it.
- `.env`: `VIDEO_LOCAL_DIR` (footage; SoccerTrack v2 under `soccertrack_v2/<match>/`), `RFDETR_WEIGHTS_DIR` (checkpoints downloaded by hand, pinned by sha256 in the config; the code downloads none), `CHROME_BIN` (Chrome or Chromium that prints the report PDF; default the macOS Chrome; without one the PDF is skipped), and for the research line `SOCCERNET_LOCAL_DIR` (external disk) and `TVCALIB_DIR`. Environment variables win over `.env`.

## Architecture
- Package code lives only in `src/bfcv/`. One YAML per run in `configs/`; no hardcoded paths or thresholds in code. Frames are 1-based indices, never seconds; pitch coordinates are metres, origin at a pitch corner, 105 by 68.
- `cli._run` and `cli._eval` pick the run kind from a top-level key of the YAML; the first matching key wins in the order of the `if` chain, so a new kind goes into both chains at the right place. Each kind has a config dataclass with `from_dict`. A config with none of the keys is a research pitch control pipeline config (`PipelineConfig`).
- Stages sit behind protocols in `bfcv/interfaces.py` (`Detector`, `Tracker`, `TeamAssigner`, `BallTracker`, `Calibrator`, `PoseEstimator`) with dataclass outputs; concrete backends are adapters and are imported nowhere else.

### Product path (fixed camera, SoccerTrack v2)
SoccerTrack v2: ten CC BY 4.0 matches, one fixed fisheye panorama each, under `$VIDEO_LOCAL_DIR/soccertrack_v2/<match>/`; GSR positions and teams, MOT boxes and ball events per match. Run kinds:
- `soccertrack_labels`, `soccertrack_seeds`, `soccertrack_dataset` (`bfcv/soccertrack_labels.py`, `soccertrack_seeds.py`, `soccertrack_dataset.py`): pre-labels from the dataset (MOT boxes with GSR's roles and sides, ball seeds, referee seeds from COCO RF-DETR) for CVAT, and the corrected pilots as 1080 px tiles in the layout `train:` reads, with a manifest checksum.
- `train` (`bfcv/training.py`, group `rfdetr`): fine-tunes RF-DETR on such a dataset; refuses unless the dataset checksum and start weights are pinned; checkpoints under `weights/` with a run card. T2 (`st2_train_rfdetr_medium`) is the product detector.
- `panorama_round` (`bfcv/eval/panorama_round.py`): RF-DETR checkpoints, each pinned by sha256, on the tiles of a dataset's whole valid frames, scored like R2 plus goalkeeper recall and referee AP50.
- `panorama_detection`, `panorama_positions` (`bfcv/soccertrack.py`, `soccertrack_positions.py`): the detector on a match (full frame and tiles) aligned to the MOT boxes; feet to the pitch by the released calibration, the keypoint-corrected one or one fitted on GSR; `teams:` adds the team stage and scores purity and Pitch Control against GSR; `teams.goalkeepers.by_feature` picks goalkeepers with the learned feature.
- `panorama_calibration` (`bfcv/soccertrack_calibration.py`): refits the fisheye camera and homography on keypoints or the owner's clicked marks (`st2_marks_<match>` configs, clicks in `data/clicks/`), scored on MOT feet against GSR and on held-out marks.
- `team_feature` (`bfcv/team_feature.py`): own kit CNN (no pretrained weights), one model per held-out train match and one on all, cards with sha256 under `weights/teams/`.
- `team_review` (`bfcv/team_review.py`): pre-labels for every set piece of a match; `bfcv teams <config>` is the analyst's check (labels A, B, GK, referee, other; side per half with `l`), timed, into `data/clicks/`; `bfcv eval` scores pre-labels and checked labels against GSR.
- `pilot_report` (`bfcv/pilot_report.py`): the report of one match from a `team_review` run's checked labels: box shape and box control at the kick, the seconds after it for free kicks, clips; `report_doc.json`, `report.html` (dark, screen), `report.pdf` (light, printed by headless Chrome from `report_print.html`), the kick stills in `stills/` (owner 2026-12-01: the real video may go to clubs; not on the website or in public posts).
- `panorama_demo` (`bfcv/soccertrack_demo.py`): D1, Pitch Control and box shape from GSR on the set pieces of one half; one `index.html` (dark): per set piece near the box the clip (`clips/`, 16:9 around the attacked third) and the animated top view in sync, from `demo_doc.json`; with `still:` the website still `still/<set_piece>.json` (the frontend repo draws it). `bfcv eval` refuses it.
- `bfcv/render/` (B8): the OpticalPitch brand for every page (`theme.py`: ink, paper, green for box control only, team A amber and team B sky blue; Saira and Manrope bundled, SIL OFL), the attacked box as SVG (`topview.py`), charts, the report (`report.py`), the demo page (`demo.py`), the PDF (`pdf.py`). Pages are self-contained: no URL, fonts as base64. Design: `docs/specs/2026-12-01-report-and-demo-design.md`.
- `goalkeeper_rule` (scored only, on a `soccertrack_seeds` run's boxes). The intrinsics archive holds pickled `rvecs`/`tvecs`: only `K`, `D`, `Knew` are read, with `allow_pickle=False`.
- Shared with the research line and used by the product: `bfcv/detection_rfdetr.py` (`RFDetrDetector`), `bfcv/tracking.py` (standalone ByteTrack from `trackers`), `bfcv/pitch_control.py`, `bfcv/video.py` (`videos:` cuts files into the `img1/000001.jpg` layout; `videos.fps` resamples), `bfcv/shots.py` (cuts, main-camera shots), `bfcv/match.py` (kick times CSV into anchored windows).

### Research line (frozen 2026-12-01)
Tag `research-freeze-2026-12-01` reproduces every research number and the goldens. The code stays and runs; new work there needs an owner request. Its plans are in `docs/archive/plans/`.
- Pitch control on SoccerNet GSR broadcast clips (`bfcv/pipeline.py`, `run_clip`: detection and tracking, teams, projection, resting ball, Shaw model), the A2 to A6, H1 and L1 rounds, the line segmenter (`bfcv/lines/`), the held-out test (`heldout:`), the detector dataset and round (`dataset:`, `detector_round:`), the detection cache (`detection_cache:`).
- Touch detection (`bfcv/touch/`, Project 2): ball track, camera motion, pose, features, classifier, kick, attribution, applications; NB, NC, ND without ground truth; E1 (`bfcv/match.py`, `e1_*` configs) on one broadcast match.
- Homographies of the SoccerNet cohort are cached in `data/golden/homographies_tvcalib.parquet`; never rerun TVCalib for the cohort. `data/cache/b3_ball_boxes/` is the frozen ball box cache.
- Golden tests (`-m golden`, need `data/golden/`, skipped otherwise, not in CI) still run locally against `configs/thesis_baseline.yaml`. If a product change makes them drift, check out the tag for the research numbers; do not bend the product to keep them.

## Code style
- Python 3.11+, type hints, dataclasses for stage outputs, NumPy arrays with documented shapes and units (pixels or metres, frame index or seconds). English in code, comments, docstrings and commit messages.
- Fixed seeds. No network calls in tests and no real model inference outside `slow` tests: tests build synthetic clips and fake detectors (`tests/fake_yolo.py`, helpers in `tests/test_pipeline.py`).

## Dependencies
- Prefer heavy ML dependencies in an optional group (`rfdetr`, `mediapipe`, `demo`, and new ones such as a `sam2` group) so the core stays light. Core pins may be bumped when the product needs it; the research numbers live at the tag.
- Before adding a dependency or model weights, check its licence against a primary source and add a row to `docs/licensing.md` in the same PR: licence, training data, verdict for closed SaaS and in-house use. If it cannot be confirmed, write UNVERIFIED.

## Data and licensing
- `data/`, `weights/` and `outputs/` are gitignored. Never commit anything from them, never write under `data/` from a run (clicks of the analyst tools go to `data/clicks/` by design).
- Product path: nothing trained on SoccerNet, nothing under AGPL (Ultralytics), no weights without a licence. Those live only behind an adapter in an optional group or in the research line.
- Footage for the product's models: SoccerTrack v2 (CC BY 4.0, attribution). Wyscout clips and the free streams under `VIDEO_LOCAL_DIR` are research only (Hudl's and YouTube's terms). Any other source needs a dated owner decision in the roadmap first.
- Accepted residual risks (owner, 2026-12-01): COCO pretraining under Apache-licensed weights (RF-DETR, T2), and the unstated consent scope of the SoccerTrack v2 players. Free pilots may use them; legal review before the first paid contract; panorama video showing players stays out of public material.
- SoccerNet video and anything derived from it (frames, renderings, golden outputs, demo images) never go into the README, the website, a post, a deck or a customer demo.
- Customer footage is processed only under a written agreement; training on it needs separate, explicit rights.

## Workflow
- Feature branch, small commits, conventional commit messages, PR into `main`. Never push to `main`.
- After a task: tests and ruff, tick the backlog item in the roadmap and write its numbers into the log.
- If a request conflicts with a rule in this file, say so and ask; do not work around it silently.
