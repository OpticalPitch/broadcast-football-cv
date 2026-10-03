# CLAUDE.md

Broadcast pitch control and ball-touch detection from SoccerNet GSR clips.
Continuation of the MSc thesis repo `soccernet-setpiece-vision` (frozen at tag `v1.0-thesis`, read-only reference).

## Plans
- `docs/plans/project1-pitch-control-plan.md` is the source of truth for scope and order. Read it before starting a task.
- `docs/plans/project2-touch-detection-plan.md` does not start before Project 1 milestone M2.
- Do not add features, metrics or folders that are not in the plan. Ask first.

## Commands
- Install: `uv sync`
- Tests: `uv run pytest -q`
- Lint/format: `uv run ruff check . --fix && uv run ruff format .`
- Pipeline: `uv run <pkg> run <config>` / `uv run <pkg> eval <config>` / `uv run <pkg> render <config>`

## Architecture
- Package code lives only in `src/<pkg>/`. Notebooks read outputs, they never contain pipeline logic.
- Every stage sits behind an interface: `Detector`, `Tracker`, `TeamAssigner`, `BallTracker`, `Calibrator`. Concrete implementations (Ultralytics YOLO, etc.) are adapters behind these, never imported elsewhere.
- One YAML per experiment in `configs/`. No hardcoded paths or thresholds in code.
- Homographies are cached; never rerun TVCalib unless the task explicitly asks for it.

## Porting rules (Step 0)
- Port `scripts/_pipeline_core.py` and `scripts/run_optimized_pipeline.py` from the thesis repo one cut point at a time. One cut point per PR.
- Golden outputs live in `data/golden/` (gitignored, video-derived, never commit). Checksums are in `tests/golden/MANIFEST.sha256`. Cut points:
  1. Calibration: `homographies_tvcalib.parquet` (loaded from cache, not recomputed)
  2. Detection + tracking + team + projection: `detections_soccana_tvcalib.parquet` (`track_id`, `team_kmeans`, `x_m`, `y_m`, ...)
  3. Ball: `ball_positions.parquet` (one resting position per clip, not a per-frame track)
  4. Pitch Control: `pitch_control_soccana_tvcalib.parquet`
- Ground truth for eval lives in `data/reference/` (gitignored): `detections_gt_full.parquet` (32 clips, SNGS-125 has no GT in frames 1 to 31), `gt_ball_positions.parquet`, `pitch_control_gt_full.parquet`, and `gt_homographies_labels.parquet` (per-frame GT homographies, built from the labels by the first `bfcv eval`). `setpieces.parquet` is the thesis StatsBomb Euro 2024 context table (706 rows), not the SoccerNet cohort. The 33-clip cohort comes from `data/golden/homographies_tvcalib.parquet`. `data/golden/clip_level_validation.parquet` is the thesis eval baseline that `eval` must reproduce before any fix.
- Raw SoccerNet GSR video stays outside the repo; its path comes from `SOCCERNET_LOCAL_DIR` in `.env`.
- Thesis runs are bit-reproducible on CPU with fixed seeds, so the regression tests use exact equality on CPU. Any tolerance must be explicit in the test and never loosened silently.
- Regression tests are marked `@pytest.mark.golden` and skip when `data/golden/` is missing (CI has no goldens).
- If a regression test fails, report the diff. Do not "fix" the thesis behaviour during the port, even when it looks wrong (e.g. `pc_in_box` sign inversion). Bugs are fixed later in A1 to A3, measured through eval.

## Eval
- `eval` writes one results table per run with config name and commit hash.
- Only the six checks in the plan (the five from Eval plus the A4 ranking test). Thesis-grade stats (ICC, Bland-Altman, bootstrap) are not part of per-run eval.

## Code style
- Python 3.11+, type hints, dataclasses for stage outputs, NumPy arrays with documented shapes and units (pixels vs metres, frame index vs seconds).
- English only in code, comments, docstrings and commit messages.
- Fixed seeds. No network calls in tests.

## Data and licensing
- Never read, open or commit anything under `data/`, `weights/` or `outputs/`. They are gitignored.
- SoccerNet data and weights trained on it: non-commercial only.
- Ultralytics is AGPL-3.0: keep it swappable behind `Detector`.
- Pose/depth models must be Apache 2.0 or similar (rtmlib/RTMPose, Depth Anything V2 Small).

## Workflow
- Start non-trivial tasks in plan mode and wait for approval.
- Small commits, conventional commit messages, feature branches, PRs into `main`.
- After each task: run tests and ruff, then tick the matching checkbox in the plan file.
