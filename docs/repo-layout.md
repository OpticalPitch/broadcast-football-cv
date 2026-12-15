# Repository layout

What each top-level folder holds. Folders marked *local* are gitignored: each workspace
(`BFCV_WORKSPACE`, by default the current directory) has its own, and they are never
committed.

| Folder | Holds | In git |
|---|---|---|
| `src/bfcv/` | The code, see below | Yes |
| `configs/` | One YAML file per run; the file name is the run's name. Prefixes are explained in `configs/README.md` | Yes |
| `tests/` | Unit and config tests (`uv run pytest -q -m "not slow"`), small fixtures and fakes | Yes |
| `tools/` | Scripts around the code: wheel build, licence check, clean-install smoke, benchmarks, `rename_outputs.py` | Yes |
| `docs/` | The plan, decisions (`decisions.md`), licensing (`licensing.md`, the operating model; `licensing-register.md`, the detailed tables the registry cites), the possession definitions (`possession.md`) and their annotation instructions (`possession-annotation.md`), this page, the config rename map | Yes |
| `docs/plans/ACTIVE.md` | The one current plan; read it first. Step plans are sections of it, not files of their own | Yes |
| `docs/archive/` | Earlier plans and runbooks, frozen; indexed in its `README.md`; they use the old config names | Yes |
| `audits/` | Dated audits of the repository, frozen | Yes |
| `notebooks/` | Explorations; never the only record of a result | Yes |
| `data/` | Local: registry, labels, clicks of the team checks, caches, golden files | No |
| `weights/` | Local: model weights and training runs, pinned by SHA-256 in the registry | No |
| `outputs/` | Local: what runs write, one folder per config name, results tables in `outputs/eval/` | No |

## Inside `src/bfcv/`

| Module or package | What it is | Status |
|---|---|---|
| `engine/` | Research engine: video in, contract tables out (ingest, shots, detect), with a stage cache and the detection benchmark | Implemented, in progress |
| `registry.py` | Footage and weights registry with permissions and SHA-256 pins | Implemented |
| `cli.py`, `pilot_runs.py`, `pilot/`, `pilot_report.py`, `team_review.py`, `render/` | Set-piece application (`bfcv` command) | Frozen |
| `research_cli.py` | Earlier research runs (`python -m bfcv.research_cli`); source tree only, not in the wheel | Research |
| `pipeline.py`, `detection.py`, `calibration.py`, `lines/`, `touch/` | Research modules; the set-piece application never imports them | Research |
| `soccertrack_*.py` | SoccerTrack v2 code: calibration, marks, labels, positions, demo page; the set-piece application runs on it | Frozen |
| `eval/` | Scoring: detection, rounds, held-out, results tables | Implemented |
| `frame_reader.py`, `video.py`, `shots.py`, `detection_rfdetr.py`, `tracking.py`, `team.py`, `team_embedding.py`, `velocity.py` | Shared building blocks | Implemented |
| `demo/` | Streamlit viewer for the touch work, `localhost` only | Research |

`tests/import_graph.py` and `tests/test_import_firewall.py` hold the import rules: the
application never imports research modules, and restricted packages such as Ultralytics
load only inside adapter modules.

## Names in `outputs/`

A run writes to `outputs/<config name>/`. The configs were renamed on 2026-12-11
(`docs/config-names.csv`); a workspace made before that moves its folders with:

```bash
uv run python tools/rename_outputs.py --workspace <workspace>          # dry run
uv run python tools/rename_outputs.py --workspace <workspace> --apply
```

Results tables in `outputs/eval/` keep their old names: they record past runs, and some
configs cite them. Weights folders and the clicks files in `data/clicks/` keep their names
as well; the configs point at them by path.
