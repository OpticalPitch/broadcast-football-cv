# OpticalPitch: active roadmap

Last updated: 2026-12-11. Approved by the owner on 2026-12-11. Baseline: tag
`v0.1.0-setpiece-baseline` (`6225afc`). Working branch: `refactor/match-intelligence`.

This is the one active plan. Evidence behind it: `audits/opticalpitch-research-first-audit-2026-12-11.md`.
The previous plan (commercial set pieces) is archived verbatim at
`docs/archive/plans/setpiece-active-2026-12-05.md` and is history, not a requirement.

## 1. Direction

OpticalPitch is a research-first football computer vision and match intelligence engine:
one video in, football data out. It turns broadcast, tactical and fixed-camera footage
into tracking data, match state, events and statistics without external tracking or event
data. Set-piece analysis stays as one application on top of the engine. Commercialisation,
deployment and packaging are deferred.

First milestone, v0.2: an automated broadcast possession pipeline on a previously unseen
5 to 10 min broadcast segment, offline on Apple Silicon.

## 2. Owner decisions (2026-12-11, with the plan)

1. CLAUDE.md rules on copyleft, permissive models and SoccerNet are scoped to a
   commercial-candidate profile. Research is gated by the footage and weights registry.
   Offline, SHA-256 pinned weights stay mandatory.
2. Repository visibility: recommendation is private for the research phase. Owner
   decision 2026-12-11: the repository stays public for now; it has not been shared.
   Revisit before sharing it.
3. Branch flow: one PR per step into `refactor/match-intelligence`, merged into `main` at
   each phase gate; tag `v0.2.0` at the milestone.
4. Research-only weights and data (S2, Soccana, the TVCalib segmenter, SoccerNet GSR, the
   stream windows) may be used in the v0.2 pipeline, each recorded as research-only.
   Nothing built on them is claimed as commercially cleared.
5. Development on the existing stream windows. The final evaluation segment is 5 to 10 min
   from a match not under `streams/`, ideally Football NSW. **Owner actions, open:** ask
   Football NSW, NPL Victoria and Toplyga for written R&D permission; place the segment
   locally. No footage is fetched by Claude or by repo code.
6. The owner annotates shot cuts and team-possession intervals on about 18 min of
   development windows and on the final segment (about 1.5 h), under `docs/possession.md`.
7. Possession denominator and states as in section 6.
8. Acceptance targets in section 8 are provisional; final numbers are fixed after the
   Phase 1 baseline and before the final run.
9. Code and configs read `data/references/` (the owner's rename stands).

## 3. Architecture (minimum)

No new top-level package. New code:

```
src/bfcv/
  engine/          continuous video in, contract tables out (computer vision layer)
    schema.py      table contracts v1
    run.py         stage runner: content-addressed stage cache, resume, run.json, timing, peak RSS
    __main__.py    python -m bfcv.engine run <config>
    ingest.py, shots.py, detect.py, track.py, ball.py, teams.py, calibrate.py, quality.py
  possession.py    possession state engine (reads tables only)
  render/clip_view.py   annotated video and HTML viewer
  registry.py      footage and weights registry, permission gate
```

Rules:

- Shot first: a camera cut resets tracking, ball and calibration state. Nothing is bridged
  across a cut.
- Stages exchange only contract tables. Possession, analytics and rendering never run a
  model, so changing their parameters re-runs in seconds.
- Frames stream from the video; no JPEG frame dumps.
- Restricted packages (Ultralytics, rtmlib, the TVCalib subprocess) are imported lazily,
  only in adapter functions. Core engine modules import with core dependencies only.
- No new third-party dependency is expected for v0.2 (the goldens pin the environment).
- `pipeline.py` stays the thesis regression oracle; `pilot/` stays the set-piece app.
  Consolidating orchestrators waits until the engine is validated.

Reuse map: `frame_reader`, `video`, `shots`, `detection_rfdetr`, `tiling`, `tracking`,
`tracklets`, `touch.ball_track`, `touch.camera_motion`, `touch.window_calib`,
`calibration`, `team`, `team_embedding`, `velocity`, `eval.detection`, `eval.matching`,
`eval.results`, `determinism`, `workspace`, `render.theme`, `render.demo`. The set-piece
app (`cli`, `pilot_runs`, `pilot`, `pilot_report`, `team_review`, `soccertrack_*`,
`render.report`, `render.briefing`) is frozen: kept green, no new features. Modules it
shares with the engine (`team`, `tracking`, `tracklets`, `tiling`) change only with its
tests and goldens green.

## 4. Data contracts v1

Every table carries `schema_version`, `run_id`, `frame` (1-based processed frame),
`source_frame`, `t_s` (source video time) and `shot_id`. Parquet for frame-level data,
CSV and JSON for analyst exports.

| File | Content |
|---|---|
| `run.json` | commit and dirty flag, config and hash, registry rows, weight hashes, device, per-stage seconds and cache hits, peak RSS, `commercial_status` |
| `source.json` | video path relative to `VIDEO_LOCAL_DIR`, fingerprint, native and processed fps, resolution, the container's frame count and duration (not the decoded ones), camera type, team kits, attack direction per half with its source, pitch size assumed |
| `frames.parquet` | the time base, written by ingest: processed `frame`, decoded `source_frame`, presentation time `t_s`; the one table without `shot_id` |
| `shots.parquet` | shot range in processed and decoded frames, shot type, live candidate, the main-camera signals (green share, box height share, boxes per frame) |
| `detections.parquet` | class, box in pixels, raw score, detector hash |
| `tracks.parquet` | shot-local `track_id`, nullable `match_track_id` (never a player identity), box, foot point, nullable pitch metres, observed or interpolated, team, raw team score, calibration valid |
| `ball.parquet` | pixels, observed, bridged or missing, nullable pitch metres on the ground-plane assumption, speed, projection reliable |
| `calibration.parquet` | image-to-pitch homography, key frame or propagated, valid, reason, loss, jump |
| `possession.parquet` | ball control state, controller, team possession state, evidence (distance and its unit), raw confidence |
| `possession_spans.csv`, `match_stats.json`, `quality_report.json` | analyst exports |

Pitch coordinates: metres, corner origin, x along the touchline 0 to 105, y across 0 to 68
(`interfaces.py`). TVCalib's centre origin is converted inside its adapter. Raw coordinates
are stored; an attacking-direction view is derived in analytics. Frames without a valid
calibration keep image rows with null metres. A breaking change bumps `schema_version`.

## 5. Benchmark (before choosing defaults)

One commit, one device (MPS), fixed seeds. Thresholds are chosen on development or valid
data only; a test split is used once per decision. Results go to
`outputs/eval/bench_*__<commit>.parquet`.

| Component | Arms | Data | Metrics |
|---|---|---|---|
| Detection | S0 Soccana, S1 COCO, S2 A6-1120, T2 SoccerTrack (cross-domain); ball also on tiles around the ball | GSR valid, then test | precision and recall by class and size, AP50, ball recall by size, s per frame, peak RSS |
| Tracking | ByteTrack, linking by motion, linking with team and kit cost | GSR valid | IDF1, identity switches per player-minute, fragmentation, coverage |
| Ball | top box, chain track, chain track with camera motion | GSR valid; SoccerTrack ball for metres | hit within one diameter, wrong-object share, observed and bridged shares |
| Teams | HSV per segment, DINOv2 band with UMAP, grass-masked colour histogram | GSR valid; stream spot labels | purity, keeper accuracy, label flips per track, cross-shot consistency |
| Calibration | TVCalib key frames every 25 frames carried by camera motion, with loss and jump guard; TVCalib every frame on a subset | GSR valid | position error median and p90, valid share, share over 5 m among valid frames |
| Shots | current `shots` thresholds | annotated stream windows | cut precision and recall at ±2 frames, main-camera accuracy, replay seconds counted as live |
| Possession | engine, the reference reel's rule (45 px for 40 frames), nearest player without hysteresis | SoccerTrack events; annotated stream windows | section 8 |

Selection rule, fixed before running: the best development arm per component, unless it
costs more than twice the runtime for less than 2 points of gain. On a tie, the arm with
permissive weights.

Leakage: Soccana trained on SoccerNet (GSR is its home ground); S2's labels came from
Soccana and S2 saw frames of every stream match; SoccerTrack 118578 already set thresholds
(optimistic); SoccerTrack 128057 is the held-out test match, used once.

## 6. Possession definitions (to be written in full in `docs/possession.md`, step 2.1)

Thresholds are in metres and seconds and are set on development data only.

- **Player control:** ball on the ground within `r_enter` (start 1.2 m) of a player's foot
  point, relative speed at most `v_rel` (start 3 m/s), for at least `t_enter` (start
  0.2 s); held until the distance exceeds `r_exit` (start 2.0 m).
- **Team A or B possession:** from control established by a player of that team, through
  passes, flight and loose phases, until control by the other team, out of play, a loose
  ball longer than `t_loose_max` (start 2 s, then unattributed), or unknown.
- **Contested:** opponents both within `r_enter`, no control established. Never allocated.
- **In flight:** ball faster than `v_flight` or flagged airborne; its projection is
  marked unreliable.
- **Out of play:** ball beyond the lines on a valid calibration, or a non-live shot.
  Without calibration the state is unknown, not out.
- **Unknown:** no live main-camera shot, no ball estimate for longer than `max_gap` (start
  0.5 s), after a cut until re-established, or no distance available.
- **Image fallback:** distance in units of the nearer player's box height times 1.8 m,
  flagged, with lower confidence.

Statistics: team A share = A / (A + B) over observed live play, always reported with
contested, unattributed, dead and unknown seconds, coverage (A + B over segment length)
and ball observed, bridged and missing shares. No full-match extrapolation in v0.2.

## 7. Steps and status

Effort: S under a day, M one to three days, L about a week.

### Phase 0: scope reset

| Step | Change | Status |
|---|---|---|
| 0.1 | Repoint `data/reference/` to `data/references/` (2 tests, manifest, 19 configs) | Done 2026-12-11: 55 fast golden tests pass, hashes unchanged |
| 0.2 | Governance: CLAUDE.md, README, this roadmap, licensing operating model, pyproject description, `docs/decisions.md` | Done 2026-12-11 |
| 0.3 | Firewall by dependency: core engine modules import no optional package; restricted packages only in listed adapters; wheel exclude glob for the engine | Done 2026-12-11: `tests/import_graph.py` lists the adapters and `ENGINE_CORE`; wheel excludes `src/bfcv/engine` and `registry.py` |
| 0.4 | `registry.py`: footage and weights registry with a permission gate | Done 2026-12-11: 18 unit tests. Deviation: the training-data check in `training.py` is deferred to the first training proposal (no training in Phases 1 and 2) |

### Phase 1: unified broadcast clip processing

Objective: a stream window or a 10 min segment goes in, contract tables come out, and every
component is scored on GSR.

| Step | Change | Reuses | Validation | Status |
|---|---|---|---|---|
| 1.1 | `engine/schema.py`, `engine/run.py`, `engine/__main__.py` | `video.video_fingerprint`, `eval.results`, `workspace` | synthetic video: resume, cache hit and miss, schema rejection | Done 2026-12-11: 82 tests (contracts, cache, resume, registry gate, entry point); smoke run on one stream window writes `source.json` and `run.json` |
| 1.2 | Ingest and shots stages | `video.resample_indices`, `shots.detect_shots` | one NPL Victoria window; cut precision and recall once labels exist | Done 2026-12-11: 27 new tests (engine 109); NPL Victoria window `03469` (real footage): 3,600 decoded frames (header 3,804), 1,500 processed, one main-camera shot, confirmed on a contact sheet, highest cut score 0.145 against the 0.3 threshold; cold 13 s, warm 0.3 s, 845 MiB peak. Cut precision and recall not measured: this window has no cut. Deviations accepted by the owner 2026-12-11: contract v1 amended without a version bump (new `frames`; `shots` signals replace `score_raw`); `source.json` frame count and duration renamed `container_*`. Registry rows gain `root` (`VIDEO_LOCAL_DIR` or `SOCCERNET_LOCAL_DIR`) so SoccerNet GSR can be registered; only `VIDEO_LOCAL_DIR` rows cover engine videos |
| 1.3 | Detection stage (arms S1, S2, S0) | `detection_rfdetr`, `tiling`, `detection` | GSR valid | Planned (M) |
| 1.4 | Tracking stage (reset per shot, linking) | `tracking`, `tracklets` | IDF1 and switches on GSR valid | Planned (M) |
| 1.5 | Ball stage with masked camera motion | `touch.ball_track`, `touch.camera_motion`, `touch.ball_track_eval` | GSR ball | Planned (M) |
| 1.6 | Teams stage, anchored across shots | `team`, `team_embedding` | purity, cross-shot consistency | Planned (M) |
| 1.7 | Calibration stage: key frames, propagation, guard, reset at cuts | `calibration`, `touch.window_calib`, `touch.camera_motion` | GSR calibration | Planned (M) |
| 1.8 | Benchmark report, arm selection, runtime and memory | all | written here | Planned (S) |

### Phase 2: possession engine and visualisation (v0.2)

| Step | Change | Validation | Status |
|---|---|---|---|
| 2.1 | `docs/possession.md` | owner review | Planned (S) |
| 2.2 | `possession.py` | synthetic scenarios: pass, dribble, duel, clearance, cut, ball gap, airborne | Planned (M) |
| 2.3 | Possession evaluation: SoccerTrack events (ground-truth inputs, then pipeline), annotated windows, three arms | development only, parameters frozen before val and test | Planned (M) |
| 2.4 | Exports and quality report | schema tests; durations sum to the segment | Planned (S) |
| 2.5 | `render/clip_view.py`: annotated MP4 and HTML viewer with synced top view, timeline and quality strip | visual check; rendered frame equals table frame | Planned (M) |
| 2.6 | One run on the unseen segment; report; tag `v0.2.0` (owner) | section 8 | Planned (S) |

### Later milestones (not started)

- v0.3 full matches: long video, cuts and replays, match clock, half-time, team
  consistency, checkpointing, memory.
- v0.4 events: touches, passes, receptions, turnovers, recoveries (reusing `touch/`).
- v0.5 analytics: passing networks, pressing, pitch control, team shape, set pieces moved
  onto the engine's tables.
- v0.6 model optimisation and generalisation: authorised footage, failure mining,
  fine-tuning where a measured weakness justifies it.

## 8. Acceptance criteria (provisional)

| Metric | Data | Proposed v0.2 target | Basis |
|---|---|---|---|
| Player recall and precision at IoU 0.5 | GSR test | at least 0.95 and 0.90 | 95.7% on held-out GSR; S2 0.962 |
| Ball hit within one diameter on frames with a visible ball; wrong-object share | GSR test | at least 0.65; at most 0.20 | 70 to 73% at set pieces; open play is harder |
| IDF1, identity switches | GSR test | set after step 1.8 | no prior measurement |
| Team purity median; segments under 0.8 | GSR test, final segment | at least 0.92; at most 10% | 0.93 and 0.924 |
| Calibration position error median and p90; valid coverage; over 5 m among valid frames | GSR test | at most 1.0 m and 2.5 m; at least 85% of live main-camera frames; at most 2% | 0.83 m and 2.07 m |
| Possession state accuracy, time-weighted where both sides are known | SoccerTrack 128057, final segment | at least 0.80, and 10 points above the reel's rule | none |
| Team possession share, absolute error | final segment, SoccerTrack 128057 | at most 5 points | |
| Transition timing error, median | same | at most 1.0 s | |
| Unknown share of live main-camera time | final segment | at most 25%, always reported | |
| Runtime for 10 min, cold and warm; peak memory | M5 Pro, MPS | at most 3 h and 10 min; at most 16 GB | 0.25 s per forward pass |

Every phase keeps the set-piece goldens, the firewall and the wheel test green. Expected
values are never edited to make a test pass. An intentional change records its reason and
its independent check here.

## 9. Risks (by impact on reliability, then progress)

1. Open-play ball tracking bounds possession accuracy.
2. No independent broadcast possession ground truth without owner annotation.
3. Footage permissions for streams and Wyscout are unverified.
4. TVCalib: converged wrong fits, zoom drift, about 40 min per 10 min of video.
5. Replays and close-ups counted as live play (measure before building a detector).
6. Team consistency across shots; S2 has no keeper class.
7. Detection runtime, about 1 h per 10 min on MPS.
8. Regressions in the frozen set-piece app through shared modules.
9. Public repository combined with AGPL and NDA tooling.
10. Scope creep before v0.2 is validated.

## 10. Deferred in this cycle

SaaS, authentication, cloud, real time, packaging and distribution; full matches and clock
OCR (v0.3); events (v0.4); tactical dashboards (v0.5); any training run before Phase 1
shows a measured weakness and the owner approves a written proposal; a replay detector
unless leakage is material; BoT-SORT and re-identification unless identity blocks
possession; new calibration models; jersey OCR and player identity; orchestrator
consolidation; an annotation platform; further footage fetching; set-piece features.

## 11. Step report format

Each step reports: what changed, files, what was reused, tests run, measured numbers,
remaining limitations, deviations from this plan and the recommended next step. Results
that used real footage are marked apart from fixture results.
