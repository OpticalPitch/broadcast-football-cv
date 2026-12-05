# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Product Context
Commercial B2B football set-piece analysis tool (`bfcv`). Generates tactical top-view reports, space-control metrics, and video clips from match footage.
- **Current work:** `docs/plans/ACTIVE.md`. Read it first.
- **Audit reference (historical, commit `d1ce5cd`):** `audits/opticalpitch-bfcv-audit-2026-12-02.md`. Read only the sections a task needs. Current HEAD and `ACTIVE.md` take precedence.
- **Legacy docs:** Anything under `docs/archive/` is historical/frozen. Never treat archived plans as active requirements.

## Non-Negotiable Commercial & IP Rules
1. **Zero Copyleft in Product:** Never add AGPL/GPL dependencies (specifically `ultralytics`) to core `[project] dependencies` or import them in any product execution path (`bfcv` CLI, `pilot_*`, `team_*`, `soccertrack_*`, `render/*`).
2. **Permissive Models Only:** Only use Apache 2.0, MIT, or BSD code and model architectures.
   - RF-DETR: **N, S, M, L only** (Apache 2.0). Never use Atto, Femto, Pico, XL, or 2XL (Platform Model License).
   - Vision backbones: DINOv2 / SigLIP (Apache 2.0). Do not use DINOv3 or ImageNet-pretrained backbones with NC terms.
3. **Clean Training Data:** Never use SoccerNet data, SoccerNet-derived frames, or weights trained on them in product configs or pipelines. Only use CC BY 4.0 datasets (e.g., SoccerTrack v2), synthetic renders (`lines/render.py`), or rights-cleared club footage.
4. **Offline Weights:** Code must never download weights or checkpoints at runtime. All weights are resolved locally and verified via SHA-256.

## Architecture & Code Standards
- **Strict Separation:** Product modules must never import research modules (`bfcv.detection`, `bfcv.touch`, `bfcv.lines`, `bfcv.pipeline`, `bfcv.calibration`). Research entry points stay isolated in `python -m bfcv.research_cli`, which runs from the source tree only; the wheel ships product modules only (`source-exclude` in `pyproject.toml`, checked by `tests/test_wheel.py`).
- **Testable Library First:** Keep `cli.py` thin. All orchestration, tracking, calibration, and metric logic belongs in pure, unit-testable library modules—never inside CLI command handlers.
- **No Source-Tree Coupling:** Never resolve data, weights, or outputs relative to `REPO_ROOT`. Resolve all paths via explicit YAML config or environment variables.
- **Content-Addressed Caching:** Any cached intermediate artifact (detections, tracks, embeddings) must be keyed by a hash of inputs, config parameters, and model SHA-256.
- **Config Hygiene:** Product configs must be self-contained. Never reference research configs (`thesis_baseline.yaml`, `st2_pipeline_t2.yaml`) from product runs. Unknown config keys/run-kinds must fail loudly.
- **Physical Units:** All spatial thresholds, tracking motion models, and possession/proximity rules must operate in **pitch metres and seconds**, never raw image pixels or frame counts.

## Commands
```bash
uv run pytest -q -m "not slow"
uv run ruff check . --fix && uv run ruff format .
```
