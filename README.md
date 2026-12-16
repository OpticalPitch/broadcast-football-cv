# OpticalPitch (`bfcv`)

Football computer vision and match intelligence, research first: one video in, football
data out. The goal is to turn match video (broadcast, tactical camera or a fixed camera)
into tracking data, match state, events and statistics that analysts can check, without
external tracking or event data. Set-piece analysis, the project's first application, now
sits on top of that engine.

The active roadmap is `docs/plans/ACTIVE.md`. The evidence behind it is
`audits/opticalpitch-research-first-audit-2026-12-11.md`. Decisions are in
`docs/decisions.md`. The set-piece product as it stood before the scope change is tagged
`v0.1.0-setpiece-baseline`.

## Status

| | What |
|---|---|
| **Implemented and measured (Phase 1, closed 2026-12-15)** | Broadcast engine (`python -m bfcv.engine`): ingest, shots, detection, player tracking, camera motion, ball, teams, calibration and assembly into versioned tables, with pitch metres where the calibration is valid. Configuration frozen at `f6a8455`; measured on SoccerNet GSR test (49 clips, three games, read once) and for runtime on ten 60 s stream windows (below) |
| **Implemented and measured (v0.1, frozen)** | Set-piece application on SoccerTrack v2 with the analyst's check (below) |
| **Experimental** | Ball height (an interim box-size flag); ball speed; goalkeeper teams (no rule; about half right on GSR test); tracking identity beyond one tracklet; the research line's touch detection, first contact, passes and pressure |
| **In progress (v0.2, Phase 2)** | Possession definitions (`docs/possession.md`, approved) and the possession stage (`bfcv.engine.possession`, spatial mode, experimental): measured on SoccerTrack v2 ground-truth inputs only (condition G, development matches; `docs/plans/ACTIVE.md` 5.12), not yet on broadcast. Experimental and implemented: exports and a quality report (`bfcv.engine.exports`), and a run viewer (`python -m bfcv.engine view`: annotated video, synchronised top view, timeline). Implemented: a validator of the owner's possession labels (`python -m bfcv.engine annotations`). Then broadcast evaluation on annotated windows |
| **Planned** | Full matches (v0.3), football events (v0.4), tactical analytics (v0.5), model optimisation on authorised footage (v0.6) |

Phase 1 is accepted at the level of its pooled component and runtime targets. That is not
a claim that the engine works on any football footage. The only possession numbers so far
are development numbers on SoccerTrack v2's own annotations (optimistic: its ball is
interpolated between the events the reference comes from); none is a broadcast result. None of the research results is a claim of commercial clearance.

## Data, licences and validation (research)

- **Data sources.** SoccerNet Game State Reconstruction clips (under the SoccerNet NDA,
  non-commercial research) for broadcast component benchmarks. SoccerTrack v2 (Scott et
  al., CC BY 4.0) for fixed-camera work and as a possession reference from its
  human-annotated events. Footage samples from public streams and event clips are used for
  research only, with their permissions recorded as unverified. No footage is downloaded
  by the code.
- **Models.** RF-DETR (Apache 2.0) checkpoints, Soccana YOLO (Ultralytics, AGPL-3.0, an
  optional research group), TVCalib (MIT optimiser; its SoccerNet-trained segmenter has no
  licence). Weights are local and pinned by SHA-256; nothing is downloaded at run time.
  Every run records which footage and weights it used and their permissions.
- **Validation.** Components are scored against independent annotations: SoccerNet GSR for
  detection, tracking, teams, ball and calibration; SoccerTrack v2 events and owner
  annotations for possession. Thresholds are set on development data; held-out matches are
  used once per decision.
- **Leakage risks.** Soccana was trained on SoccerNet, so GSR is its home ground. The
  RF-DETR A6 checkpoint learnt from Soccana's labels and saw frames of every stream match
  held locally. SoccerTrack v2 match 118578 set the set-piece thresholds. These are
  reported with every affected number.

## Broadcast engine (Phase 1, research)

One broadcast video (or a window of one) goes in; contract tables come out: `frames`,
`shots`, `detections`, `tracklets`, `camera_motion`, `ball_image`, `tracklet_teams`,
`calibration`, `tracks` and `ball` (Parquet), with `source.json` and `run.json`
(provenance, registry rows, weight hashes, stage timing, peak memory). Each stage is
cached by its inputs, configuration and weight hashes, so a later layer reruns in seconds.
Contracts: `docs/plans/ACTIVE.md`, section 4, and `bfcv.engine.schema`.

```bash
uv sync --all-groups
uv run python -m bfcv.engine run engine_venezuela_01542   # a 60 s stream window
uv run python -m bfcv.engine view outputs/engine/engine_venezuela_01542   # annotated MP4 and page
```

`view` (Phase 2, experimental) renders a run folder into `<run>/view/`: an MP4 with the
tracks, ball and possession call drawn on every processed frame, an HTML page with a top
view, timeline and quality strip in step with it, and `view.json` (inputs and outputs by
SHA-256). It reads tables only.

The video must have a row in the footage registry (`data/registry/footage.csv`, local) and
every weight file a row in the weights registry; unregistered inputs are refused. Most 30
fps stream windows have a variable frame rate and are refused by ingest.

**Frozen configuration** (`configs/engine_*.yaml`, frozen at `f6a8455`; selection in
ACTIVE.md, section 5.8): RF-DETR M fine-tuned on A6 (S2) for people and ball, OC-SORT
tracking reset at every cut (K0b), the ball chain without gap filling (B1a), camera motion
with people masked (C1) for calibration only, DINOv2-small and colour teams fitted per run
(T3), TVCalib key frames every 1 s blended through the motion (P2) with loss and
consistency guards, carried at most 2 s, no motion check (M0), no track linking (L0) and
no gap filling of players.

**Measured** (GSR test, 49 clips of three games, read once at `9cbbb64`; every target set
before the reading; pooled over the games):

| Line | Test | Target |
|---|---|---|
| Player recall; person precision (IoU 0.5) | 0.920; 0.940 | at least 0.90; 0.90 |
| Ball within one diameter; wrong-object share (without 11 clips the ball chain was designed on) | 0.729; 0.099 | at least 0.65; at most 0.15 |
| Cross-team identity transfers per person-minute | 2.46 | at most 2.5 |
| Team purity median; shots under 0.8 | 0.932; 0 | at least 0.92; at most 10% |
| Calibration error median; p90 | 0.59 m; 1.47 m | at most 1.0 m; 2.5 m |
| Calibration valid coverage; over 5 m among valid frames | 99.0%; 1.5% | at least 85%; at most 2% |
| IDF1 | 0.640 | reported only |

Runtime on an M5 Pro (MPS), ten 60 s windows summed: 1 h 28 min cold (detection 75%),
9 s warm, peak memory 2.1 GB.

**Limits that the pooled numbers hide** (ACTIVE.md, section 5.8 follow-up and 5.9):

- One of three test games (game 8) would miss three targets alone: accepted but wrong
  calibrations on midfield views that show only a centre-circle arc and the far
  touchline, and identity transfers in crowded goalmouths at set pieces.
- Supported camera: an elevated main broadcast camera near the halfway line, with pitch
  lines visible. A low camera close to the touchline is not supported: on both Belarus
  windows 5% and 16% of main-camera frames are calibrated. Windows with many close
  midfield views (NPL Victoria, Estonia) are calibrated on 72 to 74%. Frames without a
  valid calibration keep image positions and have no pitch metres; nothing is forced
  onto the pitch.
- Replays and transition wipes can be counted as main camera by the shots stage.
- GSR is SoccerNet broadcast footage, the home ground of the label source behind S2; the
  stream windows are research-only and their permissions unverified.

## Set-piece application (v0.1 baseline, frozen)

For every corner and free kick, `bfcv` finds the players, places them on the pitch, and
writes a report: a top view at the kick, the box numbers (attackers against defenders,
marking, the defensive line), the space each side reaches first after the kick, and the
video clip. A briefing then sums up one opponent's corners over up to three matches. It is
kept working and regression-tested, without new features.

| | What |
|---|---|
| **Implemented** | Team review with the analyst's timed check, pilot report (HTML, PDF, CSV, clips), opponent corner briefing, painted-line calibration check, evaluation against SoccerTrack v2 ground truth, demo page with clip and animated top view, installable wheel with a clean-install smoke test |
| **Experimental** | Box control numbers (a model estimate, not validated against outcomes); thresholds chosen on one match; automatic kick-frame detection (implemented, on in no config); embedding team assignment (`--group embedding`, on in no product run) |
| **Not pursued under the new roadmap** | Analyst validation of the briefing; report generation on Linux (clip encoding open, see below) |

### Quick start

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/). On macOS, Google Chrome is used
for the PDFs and the print check (both are skipped without it).

```bash
uv sync --group rfdetr        # the product with the RF-DETR detector
```

Create `.env` in the workspace with two absolute paths:

```bash
VIDEO_LOCAL_DIR=/path/to/videos          # match videos, e.g. soccertrack_v2/118578/...
RFDETR_WEIGHTS_DIR=/path/to/weights      # pinned detector weights, checked by SHA-256
```

Weights are never downloaded at run time. A config names each weight file with its SHA-256
and the run fails if the file is missing or different.

### Analysing a match

One match goes through four steps. The example uses the corners of SoccerTrack v2 match
118578; each config's header comment lists its own commands.

```bash
# 1. Pre-labels: detect players at every kick and guess their teams (RF-DETR, minutes)
uv run --group rfdetr bfcv run setpiece_team_check_118578_corners

# 2. The analyst's check: a window per set piece to confirm or correct the teams, timed.
#    Shift+click on a player's feet adds a player the detector missed.
uv run bfcv teams setpiece_team_check_118578_corners
uv run bfcv teams setpiece_team_check_118578_corners --recheck corner   # reopen confirmed frames

# 3. Optional check of the calibration against the painted lines (flags, never refuses)
uv run bfcv lines setpiece_team_check_118578_corners

# 4. The report, from the checked teams
uv run --group rfdetr bfcv run setpiece_report_118578_corners
```

If a review config sets `kick_frames`, the first `bfcv teams` call locks the kick frames
before step 1.

Then, for an opponent across matches:

```bash
uv run bfcv run data/briefings/<opponent>.yaml   # reads finished reports only, no video
```

#### Commands

| Command | Takes | Does |
|---|---|---|
| `bfcv run` | `team_review`, `pilot_report`, `corner_briefing` | Pre-labels, the report, or the briefing |
| `bfcv teams` | `team_review` | Locks kick frames, then opens the analyst's check |
| `bfcv lines` | `team_review` | Measures the calibration against the painted lines, per half |
| `bfcv eval` | `team_review` | Scores a review against SoccerTrack v2 ground truth |
| `bfcv render` | `pilot_report`, `panorama_demo` | Redraws a report or demo page from its saved document, without video or models |

A config is a name (`configs/<name>.yaml`, or `$BFCV_CONFIG_DIR/<name>.yaml`) or a path
to a `.yaml` file. A config of a kind the command does not take is an error.

### What you get

| Output | Where | Contents |
|---|---|---|
| Report | `outputs/<report>/report.html` | Dark screen page: per set piece the kick frame, top view, box numbers, box control curve, clip |
| Print report | `report.pdf`, `report_print.html` | The same, light, A4 |
| Table | `set_pieces.csv` | One row per set piece: time, team, box counts, box control, `calibration_line_m` |
| Clips | `clips/*.mp4` | H.264 video around each kick |
| Provenance | `run.json` | Config, commit (and whether the tree was dirty), sides per half, print check |
| Briefing | `outputs/<briefing>/briefing.html`, `corners.csv` | A4 landscape pages on one opponent's corners |

Pages link clips by relative path: copy or send the whole output folder. Open a page
directly from disk in a browser (`open outputs/<name>/report.html`). Previews that do not
run JavaScript, such as Finder's Quick Look or an editor's HTML preview, show still frames
only.

### The demo page (SoccerTrack v2)

`outputs/soccertrack_demo/index.html` shows the set pieces near the box of match 132877, 1st half:
per set piece the real clip and the animated top view with box control, in sync.

- Click the clip, the top view or **Play** to play and pause. The slider scrubs.
- **0.25x / 0.5x / 1x** set the speed of clip and top view together. 1x is real time
  (25 fps).
- Positions and teams are the dataset's annotations (GSR), not our detection. It is a
  demonstration, not a measurement, and `bfcv eval` refuses it.
- The real video may go to clubs with this page. It must not go on the website or in
  public posts (owner, 2026-12-01; players' consent scope unverified).

```bash
uv run bfcv render soccertrack_demo                       # redraw the page from demo_doc.json
uv run python -m bfcv.research_cli run soccertrack_demo   # full rebuild from the video (research CLI)
```

### Data, licences and validation (set-piece application)

**Data sources.** SoccerTrack v2 (Scott et al., CC BY 4.0) for development and
evaluation: panorama video, ground-truth positions (GSR) and event files. Rights-cleared
club footage for the club pilot (`setpiece_team_check_118578_club`). No SoccerNet data, frames or
SoccerNet-trained weights in any product config.

**Models.** RF-DETR N/S/M/L (Apache 2.0) for detection. Product dependencies are MIT, BSD
or Apache 2.0 only; CI checks this (job `licences`, `tools/licences.py`,
`docs/licensing.md`). Ultralytics (AGPL-3.0) is in the `research` group and no product
module imports it (`tests/test_import_firewall.py`).

**Validation.** `bfcv eval` scores a review against GSR: team purity, box counts per
corner (with and without players the analyst added) and box control. Validation match: 118578. Reports and briefings label box control
as a model estimate. It is compared with GSR positions under the same model, never against
an outcome (goal, shot, first contact).

**Leakage risks.**
- The thresholds (prior sigmas, drift and line-check limits, velocity cut-off) were set on
  118578, the same match the scorecard reads. Numbers on 118578 are therefore optimistic.
- 128057 is the held-out test match. Use it once, for a final measurement; do not tune on
  it.
- `max_m: 3.0` for the line check was set by eye between the good matches (at most
  1.8 m) and 132831 (8.7 m), on six matches of one dataset plus the club marks. It is not
  tuned.
- GSR positions sit on a 1.05 by 0.68 m grid, and GSR counts players behind the goal line
  in the box while the report does not. Box counts within about 1 m of a line differ for
  that reason alone.

### Workspace and paths

Nothing is resolved relative to the source tree.

| Variable | Meaning | Default |
|---|---|---|
| `BFCV_WORKSPACE` | Root for relative config paths (`data/...`, `outputs/...`) and `.env` | Current directory |
| `BFCV_CONFIG_DIR` | Where `bfcv run <name>` finds `<name>.yaml` | `<workspace>/configs` |
| `VIDEO_LOCAL_DIR` | Match videos (in `.env`) | none |
| `RFDETR_WEIGHTS_DIR` | Pinned detector weights (in `.env`) | none |

A workspace also needs `weights/teams/` (the goalkeeper feature model a review config
names, pinned by SHA-256) and the analyst's checks under `data/clicks/`. Analyst inputs
(`data/`) and outputs (`outputs/`) stay out of git.

### Installing from the wheel

For running `bfcv` outside the checkout. Dependency groups are not part of a wheel's
metadata, so the detector is installed from the lock first, then the wheel, neither
resolving anything:

```bash
uv run python tools/build_wheel.py --out-dir dist   # the wheel, with its commit
uv export --frozen --no-dev --group rfdetr --no-emit-project --format requirements.txt -o req.txt
uv venv /path/to/venv --python 3.11
uv pip install --python /path/to/venv/bin/python --no-deps --require-hashes -r req.txt
uv pip install --python /path/to/venv/bin/python --no-deps dist/bfcv-*.whl
```

`tools/build_wheel.py` writes the commit into the wheel, so `run.json` records it as a
checkout does. It refuses a dirty checkout unless `--allow-dirty`. A plain `uv build`
wheel records only `bfcv <version>`.

`uv run python tools/smoke_install.py` does all of the above in a temporary directory with
real weights and footage (local only), runs a review, `bfcv lines` and a report in an
empty workspace, and compares the outputs with the checkout's. Last passed 2026-12-05,
outputs identical (review 361 s on M5 Pro/MPS).

### Model and runtime details

**Space control.** Implemented and on in every product config: the integrated model
(`pitch_control.model: integrated`, after Spearman 2018) with player velocities after the
kick and, for a corner, the ball's flight from its flag. A side with no player is an
error, never an even 0.5. Research configs keep the thesis model (`logistic`).

**Calibration checks.**
- Implemented, on for the club review only: the refit from the analyst's marks, a
  held-out mark check that refuses a bad fit, and a drift check per set piece.
- Implemented, on in every product review: the painted-line check
  (`calibration.line_check`). It measures in pitch metres how far the visible lines sit
  from where the calibration puts them, per half, writes `line_check.json`, and flags a
  half over `max_m`. On 2026-12-03 the worst line per half was 0.5 to 1.8 m on 118577,
  118578, 128057, 132877 and the club marks, and 8.7 / 8.8 m on 132831 (its keypoints are off the far
  touchline, so its far-side positions are unreliable).
- Known limits: a faint far touchline on sunlit grass can be mistaken for texture; a
  parallel marking nearer than the real line would hide an error.

**Video reading.** The default `runtime: {video_reader: seek}` jumps to the frames it
needs after checking the MP4 index (constant frame rate, one edit, frame count and rate
as OpenCV reports them) and verifies the decoder's position after every seek. Any doubt
falls back to sequential decoding. On club match 118578 (M5 Pro, MPS) a cold run fell
from a median of 1,873 s to 1,389 s with identical outputs. `video_reader: sequential`
is the rollback. `tile_batch` (default 1) is experimental and gave no speed-up on MPS.

**Caching.** The after-kick cache is keyed by the video's content fingerprint (name,
size, hashes of its first and last MiB), the frames, tiles, detector config with its
SHA-256, and the kit model.

**Known open issue.** Clips are written as H.264 (`avc1`) where OpenCV has the encoder.
The Linux OpenCV wheel does not, so on a Linux server clips would fall back to `mp4v`,
which most browsers do not play. Checked on macOS only.

### Opponent corner briefing: config

The briefing reads only finished pilot reports. Keep its config under `data/briefings/`,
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

- **Team labels.** A and B come from each match's team check. They are not stable
  between matches and can swap between halves of one match, hence `opponent` per half.
- **Coverage.** Every corner in the review counts, including those the report left out.
  The count reads "recorded corners" until every match is `corners_complete`. A match
  with no corner by either team is flagged.
- **Side.** Left or right as the attacking team sees it: from the analyst, else from the
  positions at the kick (an attacker within 3 m of a flag), else `unknown`.
- **Usable setup.** No team counted with more than 11 players, and not excluded. Every
  finding's denominator is the usable corners from that side. "Across matches" needs two
  corners from the side in each of two matches.
- **Experimental.** Box control is the model's estimate and is labelled so. Starting-shape
  counts depend on detection and calibration near the goal (about 1 m).

## Research command line

`python -m bfcv.research_cli` runs the earlier research runs: the SoccerNet thesis
pipeline, detector rounds, touch and line models, SoccerTrack development runs and the full
`soccertrack_demo` build. It runs from the source tree only; the wheel ships the set-piece
application alone (`tests/test_wheel.py`). New run kinds get their own thin entry point
instead of growing this module; the engine's is `python -m bfcv.engine`.

```bash
uv sync --group research --group rfdetr
uv run python -m bfcv.research_cli run <config>
```

The Streamlit viewer (`uv run --group demo streamlit run src/bfcv/demo/app.py`) is
research too. It shows SoccerNet frames and is served to `localhost` only.

`uv sync --group train` adds the RF-DETR training extra for fine-tuning.

## Code layout

`docs/repo-layout.md` explains every top-level folder; `configs/README.md` explains the
config names (renamed on 2026-12-11, old names in `docs/config-names.csv`).

- `bfcv.engine` (Phase 1, frozen baseline): continuous video in, versioned contract
  tables out, and the benchmarks that chose its configuration (`bench_*`).
  Its `possession` stage (Phase 2, experimental) reads those tables; `bfcv.render` draws them.
- Shared building blocks: `frame_reader`, `video`, `shots`, `detection_rfdetr`, `tiling`,
  `tracking`, `tracklets`, `team`, `team_embedding`, `calibration`, `velocity`,
  `touch.ball_track`, `touch.camera_motion`.

The set-piece application:

- `bfcv.cli`: argument and config parsing only.
- `bfcv.pilot_runs`: the commands. They print, turn `PilotError` into exit code 1 and
  drive the analyst's windows.
- `bfcv.pilot`: the pipeline as library functions that return data (`prelabels`,
  `evaluation`, `after_kick`, `report`, `briefing`, `camera`, `models`), unit-tested
  without video.
- `bfcv.pilot_report`, `bfcv.pitch_control`, `bfcv.team_review`, `bfcv.render`: the
  analysis and drawing they call.

The set-piece application never imports research modules (`bfcv.detection`,
`bfcv.touch`, `bfcv.lines`, `bfcv.pipeline`, `bfcv.calibration`), and restricted packages
such as Ultralytics are imported only inside adapter modules;
`tests/test_import_firewall.py` checks both (`docs/decisions.md`, D2).

## Development

```bash
uv run pytest -q -m "not slow"
uv run ruff check . --fix && uv run ruff format .
```
