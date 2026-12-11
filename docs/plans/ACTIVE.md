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
| `tracklets.parquet` | written by tracking (step 1.4): `track_id` unique within the run and inside one shot, `det_id` of the detection, role (one per tracklet), box, foot point, raw score, `backfilled` |
| `tracks.parquet` | written by the assembly stage (step 1.7, no model): `track_id`, nullable `match_track_id` (never a player identity), nullable `tracklet_id` and `det_id` (set exactly on observed rows), box, foot point, nullable pitch metres, observed or interpolated, team, raw team score, calibration valid |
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

### 5.1 Detection on GSR valid (step 1.3, 2026-12-11)

`configs/bench_detection.yaml` at `7fbfa5f`, M5 Pro, MPS. Real footage: SoccerNet GSR valid,
58 clips of 3 games, every 25th frame (1,740 frames; 28,374 people, 1,636 balls). Rules of
round R2: people merged at IoU 0.5, the ball within one diameter; GSR `other` boxes are
ignore regions. Operating thresholds leave one game out (each game scored at the F1-best
threshold of the other two); AP needs none. Results:
`outputs/eval/bench_detection__7fbfa5f4f34c.parquet`.

| Arm | AP50 person | Person recall | Person precision | Player recall | Ball recall | Ball precision | s per frame | Peak RSS |
|---|---|---|---|---|---|---|---|---|
| S0 Soccana | 0.910 | 0.901 | 0.929 | 0.906 | 0.465 | 0.766 | 0.058 | 4.1 GB |
| S1 COCO | 0.887 | 0.888 | 0.912 | 0.901 | 0.550 | 0.796 | 0.270 | 1.4 GB |
| S2 A6-1120 | **0.921** | **0.919** | **0.947** | **0.922** | **0.591** | **0.843** | 0.277 | 1.3 GB |
| T2 SoccerTrack | 0.898 | 0.895 | 0.910 | 0.902 | 0.548 | 0.752 | 0.276 | 1.3 GB |

- S2 leads every quality line, in all three games for people. Against S0: 1.8 points of
  person F1 (0.933 against 0.915) and 12.6 points of ball recall, at 4.8 times the time.
  The selection rule (section 5) is applied at step 1.8, with tracking and ball in view.
- People under 50 px tall (4% of people): recall 0.46 (S1) to 0.66 (S2, T2). Balls under
  8 px: 0.02 to 0.05 (64 balls).
- Player recall is about 0.92 at F1-best thresholds, under the provisional 0.95 of
  section 8; a lower threshold trades precision for it. Not tuned here.
- Goalkeepers: S2 and S0 have no keeper class (S2's goalkeeper AP50 0.00, as expected
  from its training labels); T2 0.23. Risk 6.
- Ball AP50 at IoU 0.5 is low for S0 and S2 (0.05, 0.08) while their centre-rule recall is
  not: their ball boxes are shaped unlike GSR's. The centre rule is the one judged.
- Leakage: GSR is Soccana's home ground and S2's train labels are Soccana's, so S0 and S2
  are favoured. The test split was not read.

### 5.2 Step 1.4 plan: tracking (approved by the owner 2026-12-11)

Status: approved 2026-12-11, no code yet. Points marked **Decision** change this plan;
the owner's answers are under Owner decisions.

**What GSR valid asks of a tracker.** Measured on the labels and frames, 2026-12-11:
58 clips of 30 s at 25 fps (43,500 frames, 3 games), 1,349 person tracks (players,
keepers, referees), about 16 people per frame. No clip has a camera cut at the shots
stage's settings (highest cut score 0.15 against the 0.3 threshold), so GSR does not
exercise the reset per shot; unit tests and a stream window with cuts do. GSR keeps a
person's id when they leave the picture and come back: 710 of the 1,349 tracks (53%) do,
after a median 4.1 s out of view (p90 11.3 s). A frame-to-frame tracker cannot bridge
that, so IDF1 on GSR is bounded mostly by re-entry, not by switches in crowds.
Possession needs less: the controller's team, and one id while a player stays in view.
The report therefore splits switches by kind (Metrics).

**Design.**

1. Stage `track` (`engine/track.py`), after `ingest`, `shots` and `detect`. People only
   (player, goalkeeper, referee) from a score floor up. A fresh tracker per shot, so no
   tracklet spans a cut; track ids are unique within a run and never reused across
   shots. ByteTrack is `tracking.ByteTrackTracker` unchanged, fed by a detector that
   replays the `detections` table, so `trackers` stays imported lazily in `tracking`.
   The lost-track buffer is set in seconds and converted at the run's fps. Role per
   tracklet by a score-weighted vote of its boxes' classes.
2. **Decision (contract).** `tracks` carries team and pitch metres, which exist only
   after steps 1.6 and 1.7, and the runner refuses a table written by two stages.
   Proposed: `track` writes a new table `tracklets` (frame columns, `track_id`, `role`,
   box, foot point, `score_raw`, `det_id`); `tracks` is written later by an assembly
   stage without a model (with step 1.7) that adds team and metres, links tracklets in
   metres under the team constraint and fills short gaps as `interpolated`. Contract v1
   is amended without a version bump, as at step 1.2: no `tracks` table has been
   written yet. Alternative: drop team and metres from `tracks` into tables of their
   own; possession would then join three tables.
3. Linking is a function on the tracklets of one shot: `tracklets.associate`
   (Hungarian assignment, team-conflict split) reused, with the distance passed in so
   the set-piece app's behaviour and goldens stay as they are.
4. Benchmark: `engine/bench_tracking.py` and `configs/bench_tracking.yaml`, the same
   `track` code on GSR valid at every frame. Scored with `trackers.eval` (Apache 2.0, a
   port of TrackEval, already pinned with `trackers` 2.7.0, imported lazily in the
   benchmark only). As at step 1.3: GSR `other` boxes are ignore regions; people are
   matched class-agnostic at IoU 0.5.

**Arms.** All on the same cached detections; tracking itself takes minutes.

| Arm | What | Role |
|---|---|---|
| K0 | ByteTrack per shot | candidate |
| K1 | K0, then linking by motion in image space: distances in box heights times 1.8 m, flagged as the image fallback, camera motion not compensated | candidate |
| K2 | K0, then linking by motion in metres on GSR's own pitch positions | oracle: what the assembly stage can gain with ideal calibration |
| K3 | K2 with the team constraint from GSR's team labels | oracle: the same with ideal teams |

Detections: S2 (best at step 1.3) and S0 (4.8 times faster) on all 43,500 frames, and
GSR's own boxes, which separate association errors from detection errors. S1 and T2 are
left out: S2 beat both on every quality line at the same cost. Kit cost is not an arm
here: teammates wear the same kit, so beyond the team constraint it adds mainly what an
imperfect team label misses. It is measured at step 1.6 with real features.

**Metrics.** Per arm and detection input, pooled and per game: HOTA, IDF1, ID switches
per person-minute, of which in view (the person was labelled in the frame before) and
cross-team (the own id joins persons of two GSR teams), fragmentation, detection recall
at IoU 0.5, own ids per GSR person (as the SoccerTrack scorecard's S4), and tracking
seconds per frame. Possession depends on the in-view and cross-team lines; HOTA and
IDF1 are reported to compare with published trackers.

**Protocol.** Parameters (ByteTrack thresholds and buffer; linking gap, speed and
radius) are chosen leave one game out on a small grid fixed in the config, as at step
1.3. Starting values are the set-piece app's ByteTrack
(`setpiece_report_118578_corners`). The test split is not read; it is scored once at
step 1.8. Oracle arms are never selected. Leakage: GSR is S0's home ground and S2's
labels came from S0. Section 5's selection rule is applied at step 1.8.

**Real footage.** The `track` stage on NPL Victoria window `03469`, on the S2 detections
cached at step 1.3: tracklet count and lengths, and a contact sheet with ids at 1 s
steps, checked by eye.

**Cost.** Detections on every GSR valid frame, once, cached by content key: about 3.3 h
with S2 and 45 min with S0 on MPS. Effort M.

**Tests.** No tracklet spans a cut; ids unique within a run; replayed detections give
the same ids as `ByteTrackTracker` on the same boxes; metrics on hand-made fixtures
(perfect tracks give IDF1 and HOTA 1, one swap gives a known IDF1, in-view and
cross-team switches counted); `tracklets` schema; unknown config keys fail; set-piece
goldens and the firewall stay green.

**Not in step 1.4.** Linking across cuts (`match_track_id` stays null),
re-identification, BoT-SORT, kit embeddings, camera-motion compensation (step 1.5 builds
it; K1 can be rerun with it then).

**Owner decisions (2026-12-11).**

1. The contract change in design point 2: accepted. `track` writes `tracklets`; `tracks`
   comes from the assembly stage.
2. OC-SORT, from the same `trackers` package (no new dependency, no re-identification),
   is added as arm K0b, the usual occlusion-robust alternative to ByteTrack. It costs
   minutes on the cached detections and is dropped at step 1.8 unless it beats K0.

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

**Clarification for step 2.1 (owner, 2026-12-11).** The two bullets above conflict: a
non-live shot is called out of play, while the absence of a live main-camera shot is
called unknown. A replay, close-up or off-camera interval is not evidence that the ball
is out of play. Step 2.1 separates four states before any possession metric is built:
observed out of play (ball beyond the lines on a valid calibration, or a restart seen),
replay footage (match time shown again; never counted twice), unobserved live play (the
match goes on off camera) and unknown match state. It fixes the possession denominator
under those states and how replayed match time is kept out of it. This does not widen
step 1.4.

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
| 1.3 | Detection stage (arms S1, S2, S0) | `detection_rfdetr`, `tiling`, `detection` | GSR valid | Done 2026-12-11: `engine/detect.py` (one arm per run, every box from a score floor up, weights gated by the registry) and `engine/bench_detection.py` (same detector code on GSR); 35 new tests (engine 164). GSR valid in section 5.1: S2 best (person AP50 0.921, player recall 0.922, ball recall 0.591), 0.27 s per frame on RF-DETR, 0.06 on Soccana. NPL Victoria window `03469` with S2 (real footage): 1,500 frames in 403 s (0.27 s per frame), median 8 players per frame at score 0.5, contact sheet checked (a spectator behind the boards taken as a player, the keeper as a player). Deviations: T2 benchmarked too; ball on tiles moved to step 1.5 (it needs a ball position); thresholds leave one game out (valid has three games); registry rows take their root (`footage_for` for GSR) |
| 1.4 | Tracking stage (reset per shot, linking) | `tracking`, `tracklets` | IDF1 and switches on GSR valid | Approved 2026-12-11 (section 5.2), not started (M) |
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
