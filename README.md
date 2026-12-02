# bfcv

Football set-piece analysis from match video: tactical top views, space control and clips
per set piece. The previous README is archived at `docs/archive/README.md`.

## Two entry points

| Command | What it runs | Install |
|---|---|---|
| `bfcv` | The product: `run` / `eval` of `team_review` and `pilot_report` configs, `teams` (the analyst's check), `render` | `uv sync --group rfdetr` (`--group embedding`: embedding team assignment, experimental, on no product run yet) |
| `bfcv-research` | Everything else: the SoccerNet thesis pipeline, detector rounds, touch, lines, SoccerTrack development runs | `uv sync --group research --group rfdetr` |

The product's dependencies are permissive only (MIT, BSD, Apache 2.0). The `research`
group holds Ultralytics (AGPL-3.0) and the other research-only packages; no product module
imports them, and `tests/test_import_firewall.py` checks it. `uv sync --group train` adds
the RF-DETR training extra for fine-tuning.

## Code layout (product)

- `bfcv.cli`: arguments and config parsing only.
- `bfcv.pilot_runs`: the commands; they print, turn `PilotError` into exit code 1, and
  drive the analyst's windows.
- `bfcv.pilot`: the pipeline as library functions that return data (`prelabels`,
  `evaluation`, `after_kick`, `report`, `camera`, `models`), unit-tested without video.
- `bfcv.pilot_report`, `bfcv.pitch_control`, `bfcv.team_review`, `bfcv.render`: the
  analysis and drawing they call.

## Status of the space-control and calibration models

- Implemented, on in every product config: the integrated space-control model
  (`pitch_control.model: integrated`, after Spearman 2018) with player velocities after the
  kick and a corner's ball flight from its flag. A side with no player is an error, never
  an even 0.5. The thesis model (`logistic`) stays the default for research configs.
- Implemented, on for the club review (`pilot_review_118578_club`): the prior-held marks
  refit, the held-out mark check that refuses a fit, and the per-set-piece drift check.
- Experimental: the chosen thresholds (prior sigmas, `check`, `drift.max_m`, velocity
  `min_speed_mps`) come from one match (val 118578) and are not tuned. `bfcv eval` cannot
  score the club calibration (no GSR for that footage); the integrated model is scored
  only for agreement with GSR positions under the same model, not against an outcome.

## Workspace

Nothing is resolved relative to the source tree:

- `BFCV_WORKSPACE`: the root that relative config paths (`data/...`, `outputs/...`) and
  `.env` are resolved against; the current directory when unset.
- `BFCV_CONFIG_DIR`: where `bfcv run <name>` finds `<name>.yaml`; `<workspace>/configs` when
  unset. A path to a `.yaml` file also works: `bfcv run path/to/config.yaml`.
- `VIDEO_LOCAL_DIR`, `RFDETR_WEIGHTS_DIR`: match videos and pinned weights (`.env`).

## Checks

```bash
uv run pytest -q -m "not slow"
uv run ruff check . --fix && uv run ruff format .
```
