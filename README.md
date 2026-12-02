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
