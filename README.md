# bfcv

Football set-piece analysis from match video: tactical top views, space control and clips
per set piece. The previous README is archived at `docs/archive/README.md`.

## Two command lines

| Command | What it runs | Install |
|---|---|---|
| `bfcv` | The product: `run` / `eval` of `team_review` and `pilot_report` configs, `run` of a `corner_briefing` config, `teams` (the analyst's check), `lines` (a review's calibration against the painted lines), `render` | `uv sync --group rfdetr` (`--group embedding`: embedding team assignment, experimental, on no product run yet) |
| `python -m bfcv.research_cli` | Everything else: the SoccerNet thesis pipeline, detector rounds, touch, lines, SoccerTrack development runs. From the source tree only: the wheel ships the product (`tests/test_wheel.py`) | `uv sync --group research --group rfdetr` |

The product's dependencies are permissive only (MIT, BSD, Apache 2.0). The `research`
group holds Ultralytics (AGPL-3.0) and the other research-only packages; no product module
imports them, and `tests/test_import_firewall.py` checks it. `uv sync --group train` adds
the RF-DETR training extra for fine-tuning.

## Code layout (product)

- `bfcv.cli`: arguments and config parsing only.
- `bfcv.pilot_runs`: the commands; they print, turn `PilotError` into exit code 1, and
  drive the analyst's windows.
- `bfcv.pilot`: the pipeline as library functions that return data (`prelabels`,
  `evaluation`, `after_kick`, `report`, `briefing`, `camera`, `models`), unit-tested
  without video.
- `bfcv.pilot_report`, `bfcv.pitch_control`, `bfcv.team_review`, `bfcv.render`: the
  analysis and drawing they call.

## Status of the space-control and calibration models

- Implemented, on in every product config: the integrated space-control model
  (`pitch_control.model: integrated`, after Spearman 2018) with player velocities after the
  kick and a corner's ball flight from its flag. A side with no player is an error, never
  an even 0.5. The thesis model (`logistic`) stays the default for research configs.
- Implemented, on for the club review (`pilot_review_118578_club`): the prior-held marks
  refit, the held-out mark check that refuses a fit, and the per-set-piece drift check.
- Implemented, on in every product review config: the painted-line check
  (`calibration.line_check`, `bfcv.line_check`). Per half it measures how far, in pitch
  metres, the visible touchlines, goal lines, halfway line and box lines sit from where the
  calibration puts them, over the half's kick frames. `bfcv run` writes `line_check.json`
  and logs a half over `max_m`; `bfcv lines <review>` checks a finished run's saved kick
  frames (exit code 1 when a half is flagged); the report adds `calibration_line_m` to
  `set_pieces.csv`. It flags and never refuses. On the saved kick frames (2026-12-03) the
  worst line per half was 0.5 to 1.8 m on 118577, 118578, 128057, 132877 and the club
  marks, and 8.7 m (1st) and 8.8 m (2nd) on 132831, whose released keypoints sit off its
  far touchline. `max_m: 3.0` is set between those two groups by eye, on six matches of
  one dataset plus the club marks; it is not tuned. Known limits: a faint far touchline on sunlit, textured grass can be
  mistaken for grass texture (118577's 1.8 m is partly that); a parallel marking within
  the search window, nearer than the real line, would hide an error.
- Experimental: the chosen thresholds (prior sigmas, `check`, `drift.max_m`, velocity
  `min_speed_mps`) come from one match (val 118578) and are not tuned. `bfcv eval` cannot
  score the club calibration (no GSR for that footage); the integrated model is scored
  only for agreement with GSR positions under the same model, not against an outcome.

## Runtime settings

The `runtime` block of a `team_review` config changes how fast a run goes, never what it
produces. The report reads it from the review config it names.

- Implemented, the default: `video_reader: seek`. The pre-labels, the after-kick boxes and
  the clips seek to the frames they need. Before seeking, the reader checks the MP4 index:
  constant frame rate, one media edit, and the same frame count and rate that OpenCV
  reports. After every seek it checks the decoder's position. Any doubt sends the rest of
  the call to the sequential reader. On club match 118578 (M5 Pro, MPS), a cold run of
  the pre-labels plus the report fell from a median of 1,873 s to 1,389 s, with identical
  outputs. RF-DETR now takes most of what is left.
- Rollback: `runtime: {video_reader: sequential}` decodes every frame from the start, as
  before.
- Experimental, off: `tile_batch` (default 1) sends a frame's tiles through RF-DETR as one
  batch. On MPS it is bit-identical and no faster. A value other than 1 is part of the
  after-kick cache key.
- The after-kick cache (`after_kick_v3`) is now keyed by the video's content fingerprint
  (name, size, hash of its first and last MiB), not by its name alone. Caches written
  before this change are rebuilt once on the next report.
- `tools/bench_pilot.py` and `tools/bench_alternate.sh` time cold runs and check parity
  between two runs. They are benchmark tools, not part of the product.

## Opponent corner briefing

Implemented: `bfcv run <briefing>.yaml` writes `briefing.html` (A4 landscape pages, light,
printable) and `corners.csv` under the config's `out_dir`. The briefing covers one
opponent's attacking corners over one to three matches. It reads only completed pilot
reports (`bfcv run` of each match's `pilot_report` config). It reads no video and runs no
model. Clips are linked relative to the briefing's folder, so keep `outputs/` together.

The analyst supplies a small config. Keep it under `data/` with the other analyst inputs,
out of git:

```yaml
corner_briefing:
  opponent: Rovers FC                 # required: the opponent's name
  title: "Rovers FC: attacking corners"  # optional
  out_dir: outputs/briefing_rovers    # required; never under data/
  matches:                            # required: 1 to 3 matches, each match once
    - report: pilot_rovers_away       # required: the match's pilot_report config
      opponent: {1st: B, 2nd: A}      # required: Rovers' label in the check, per half
      label: "v Rovers, 12 Oct"       # optional: how the match reads
      corners_complete: false         # optional: true once the corner list is checked complete
      note: "2 corners off camera"    # optional: one coverage line
      corners:                        # optional, by <half>/<set_piece> as the report names it
        1st/03_corner:
          side: left                  # confirmed side; wins over the side from positions
          tags: [near-post screen]    # setup tags confirmed on the clip
          clip: true                  # show this clip (at most 5 in all)
          shows: "screen on the keeper"  # what the clip illustrates
          exclude: "camera cut"       # why the setup is not usable
```

Per match only `report` and `opponent` are required. The A/B labels come from each match's
team check. They are not stable between matches, and they can swap between halves of
one match (118578 labels the team defending the left goal `A` in both halves).

- Coverage: every corner in the review's run card counts (the analyst's kick list or the
  dataset's events), including those the report left out. The count reads "recorded
  corners" until every match is marked `corners_complete`. A match with no corner by either
  team is flagged, since its kick list may hold free kicks only.
- Side: left or right as the attacking team sees it. It comes from the analyst, else from
  the positions at the kick (an attacking outfield player within 3 m of a flag of the
  attacked goal line), else it is `unknown` and gets its own column.
- Usable setup: in the report, no team counted with more than 11 players, and not
  excluded. Every finding's denominator is the usable corners from that side. A tag seen
  in one match reads "repeated in one match"; "across matches" needs two different
  matches. A config that names the same match, report or review twice is refused.
- Experimental: box control in the briefing is the model's estimate and is labelled as
  such. Starting-shape counts depend on detection and calibration near the goal (about
  1 m).

## Workspace

Nothing is resolved relative to the source tree:

- `BFCV_WORKSPACE`: the root that relative config paths (`data/...`, `outputs/...`) and
  `.env` are resolved against; the current directory when unset.
- `BFCV_CONFIG_DIR`: where `bfcv run <name>` finds `<name>.yaml`; `<workspace>/configs` when
  unset. A path to a `.yaml` file also works: `bfcv run path/to/config.yaml`.
- `VIDEO_LOCAL_DIR`, `RFDETR_WEIGHTS_DIR`: match videos and pinned weights (`.env`).

## Installing from the wheel (self-operation)

Dependency groups are not part of a wheel's metadata, so the detector (`rfdetr` group) is
installed from the lock, then the wheel, neither resolving anything:

```bash
uv run python tools/build_wheel.py --out-dir dist   # the wheel, with its commit
uv export --frozen --no-dev --group rfdetr --no-emit-project --format requirements.txt -o req.txt
uv venv /path/to/venv --python 3.11
uv pip install --python /path/to/venv/bin/python --no-deps --require-hashes -r req.txt
uv pip install --python /path/to/venv/bin/python --no-deps dist/bfcv-*.whl
```

A workspace needs `configs/`, `.env` (absolute `VIDEO_LOCAL_DIR` and `RFDETR_WEIGHTS_DIR`),
`weights/teams/` (the reviews' goalkeeper feature model, a workspace path in its config,
pinned by sha256) and the analyst's checks under `data/clicks/`.

`uv run python tools/smoke_install.py` does all of this in a temp directory with real
weights and footage (local only): it runs `st2_review_118578_corners` (RF-DETR), `bfcv
lines` and `pilot_118578_corners` in an empty workspace and compares the pre-labels and the
report's `set_pieces.csv` with the checkout's outputs. Implemented; last passed 2026-12-05
(identical outputs, review 361 s on M5 Pro/MPS).

`tools/build_wheel.py` adds `bfcv/build_info.json` (commit, dirty) to the wheel, so a run
from the installed wheel records the commit it was built from in `run.json`, as a checkout
does. It refuses a dirty checkout unless `--allow-dirty`. A plain `uv build` wheel has no
build info and records `bfcv <version>`.

## Checks

```bash
uv run pytest -q -m "not slow"
uv run ruff check . --fix && uv run ruff format .
```
