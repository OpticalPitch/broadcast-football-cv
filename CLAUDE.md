# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Mission
OpticalPitch (package `bfcv`) is a research-first football computer vision and match intelligence engine: one video in, football data out. It turns broadcast, tactical and fixed-camera footage into tracking data, match state, events and statistics without external tracking or event data. Set-piece analysis is one application on top of the engine, not its core. Commercialisation is deferred (owner decision 2026-12-11).
- **Current work:** `docs/plans/ACTIVE.md`, the one active roadmap. Read it first.
- **Evidence at the scope change:** `audits/opticalpitch-research-first-audit-2026-12-11.md`. The older audit (`audits/opticalpitch-bfcv-audit-2026-12-02.md`, commit `d1ce5cd`) is historical. Read only the sections a task needs. Current HEAD and `ACTIVE.md` take precedence.
- **Decisions:** `docs/decisions.md` (one entry per architectural decision, with its reason).
- **Legacy docs:** anything under `docs/archive/` is historical (index: `docs/archive/README.md`). Never treat archived plans as active requirements.
- **One plan:** a step's proposal and plan are a section of `ACTIVE.md`. Do not commit separate plan or spec files (for instance a skill's `docs/superpowers/`); keep such drafts outside the repo.
- **Baseline:** tag `v0.1.0-setpiece-baseline` preserves the set-piece product as it was.

## Licences, data and weights (research-first)
1. **Research may use** Ultralytics, SoccerNet, TVCalib, research checkpoints and other models, subject to their licences, the SoccerNet NDA and the registry below. Research status does not by itself authorise a dependency, dataset, model, video or distribution method.
2. **Registry gate:** every video and weight file a run uses must have a row in the local footage or weights registry (`bfcv.registry`), with its analysis, training and redistribution permission. Unknown permission blocks training. Never use footage silently.
3. **Restricted packages stay in adapters:** Ultralytics (AGPL), rtmlib, onnxruntime, mediapipe and the TVCalib subprocess are imported lazily, only inside adapter modules. Core engine modules, shared algorithms and the set-piece app must import with core dependencies only (`tests/test_import_firewall.py`).
4. **Offline weights:** code never downloads weights or checkpoints at runtime. All weights are resolved locally and verified by SHA-256.
5. **Never claim commercial clearance** for a model, checkpoint, dependency, dataset or result without supporting evidence. Runs on research-only inputs record `commercial_status: research-only`.
6. **Commercial-candidate profile:** where a permissive alternative is equal on evidence, prefer it (RF-DETR N, S, M or L; DINOv2 or SigLIP; CC BY data). Do not keep a second implementation only for future commercial use.
7. **Never commit** raw footage, frames, SoccerNet-derived content, restricted datasets, checkpoints, credentials or `.env`. `data/`, `weights/` and `outputs/` stay out of git. Never fetch footage from streaming platforms.

## Architecture and code standards
- **Layers:** video and computer vision (`bfcv.engine`), match state and events (`bfcv.possession`, later `events`), analytics, visualisation (`bfcv.render`). A layer reads the tables of the layer below and never reruns its models.
- **Data contracts:** stages exchange the versioned tables of `bfcv.engine.schema`. Do not add a competing representation of the same information. A breaking change bumps `schema_version`.
- **Shot first:** a camera cut resets tracking, ball and calibration state. Never bridge a cut or a long ball gap without explicit evidence.
- **Unknown is a value:** never force invalid frames into pitch coordinates, never allocate unknown time to a team, never treat a track id as a player identity, never treat an airborne ball's projection as its position.
- **Testable library first:** keep command lines thin. Orchestration, tracking, calibration and metric logic live in unit-testable library modules.
- **Frozen set-piece app:** `cli`, `pilot_runs`, `pilot/`, `pilot_report`, `team_review`, `soccertrack_*`, `render/report`, `render/briefing` get fixes only, no features. Modules it shares with the engine change only with its tests and goldens green.
- **Research line:** thesis and SoccerNet runs stay in `python -m bfcv.research_cli`. Do not grow `research_cli.py`; new run kinds get their own thin entry point.
- **No source-tree coupling:** never resolve data, weights or outputs relative to `REPO_ROOT`. Use explicit config or environment variables (`bfcv.workspace`).
- **Content-addressed caching:** cached artefacts are keyed by input fingerprints, config, model SHA-256 and code version.
- **Config hygiene:** configs are self-contained; unknown keys and run kinds fail loudly. Name new configs by the prefixes of `configs/README.md` (old names: `docs/config-names.csv`).
- **Physical units:** spatial thresholds and motion models use pitch metres and seconds. An image-space fallback must be scale-normalised, flagged and carry lower confidence.
- **Evidence:** do not select a default model or threshold without the benchmark in `ACTIVE.md`. Tune on development data only; a held-out set is used once per decision. Do not start an expensive training run without a written proposal and owner approval.

## Commands
```bash
uv run pytest -q -m "not slow"
uv run ruff check . --fix && uv run ruff format .
```
