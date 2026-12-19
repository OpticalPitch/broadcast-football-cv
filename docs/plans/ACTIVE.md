# OpticalPitch: active roadmap

Last updated: 2026-12-19. Approved by the owner on 2026-12-11. Baseline: tag
`v0.1.0-setpiece-baseline` (`6225afc`). Working branch: `refactor/match-intelligence`.
Phase 1 closed on 2026-12-15 (section 5.9): accepted at its pooled component and runtime
targets, engine configuration frozen at `f6a8455`. Step 2.1 approved on 2026-12-15
(section 5.10). Current work: Phase 2. Both annotation passes of the development windows are
done and the labels are frozen (sections 5.16 and 5.17); the plan for
condition E (step 2.3 part 2) is approved, its code is written, its inputs are complete
and the team mapping is confirmed; the first score (E1) misses four of its seven targets,
mostly for want of calibration. The image fallback (E2) ran once and passes its bar on all
eight matches, though not without Belarus; with it P3 misses three of the seven targets, wrong
attribution now among them. The error analysis is done; its one proposal, cutting tracks where
the kit changes team, passes its rule on GSR valid and is built in, off by default. The one
run on the 17 windows with it waits for the owner (section 5.18).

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
| `tracks.parquet` | written by the assembly stage (step 1.7a, no model): `track_id`, nullable `match_track_id` (never a player identity), nullable `tracklet_id` and `det_id` (set exactly on observed rows), box, foot point, nullable pitch metres, observed or interpolated, team, raw team score, `team_reason`, calibration valid, nullable velocity `vx_mps`, `vy_mps`, `speed_mps` (only with metres) |
| `camera_motion.parquet` | written by the motion stage (step 1.5): homography `m00` to `m22` from the previous processed frame, `valid`, `n_inliers`; a shot's first frame is never valid |
| `ball_image.parquet` | written by the ball stage (step 1.5): `x_px`, `y_px`, `diameter_px`, `ball_state` observed, bridged or missing, `det_id` and `score_raw` set exactly on observed rows; position null exactly when missing |
| `ball.parquet` | written by the assembly stage (step 1.7a, no model) from `ball_image` and the calibration: pixels, `diameter_px`, observed, bridged or missing, `det_id` (exactly on observed rows), calibration valid, nullable pitch metres on the ground-plane assumption (only where valid), velocity, `size_ratio`, projection reliable (false without metres) |
| `calibration.parquet` | image-to-pitch homography, key frame or propagated, valid, reason, loss, jump |
| `possession.parquet` | written by the possession stage (step 2.2, no model), one row per processed frame, replacing the unproduced v1 columns (owner decision 2.1-4, no version bump): `dur_s`; view state; play state, ball observation, ball height, ball control; nullable `controller_track_id`; team possession; evidence mode; one reason code; `dist`, `dist_unit`, `second_dist`, `rel_speed`; nullable `conf_raw` (`docs/possession.md`, section 8) |
| `possession_spans.csv`, `match_stats.json`, `quality_report.json` | analyst exports (step 2.4, `engine/exports.py`), written by the runner beside `run.json` after every run that writes `possession` and `ball`, from those tables only: spans (a contract table, `possession_spans`), `docs/possession.md` section 6's partition and shares, section 6.2's coverages; their versions and SHA-256 in `run.json` |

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

### 5.2 Tracking on GSR valid (step 1.4, 2026-12-11)

Status: done 2026-12-11 on `phase1/tracking`, benchmark run. Plan approved by the owner 2026-12-11
(decisions at the end of this section).

**What GSR valid asks of a tracker.** 58 clips of 30 s at 25 fps (43,500 frames, 3
games), 1,349 person tracks (players, keepers, referees), about 16 people per frame. No
clip has a camera cut at the shots stage's settings (highest cut score 0.15 against
0.3), so GSR does not exercise the reset per shot; unit tests and a stream window with
cuts do. GSR keeps a person's id when they leave the picture and come back: 710 of the
1,349 tracks (53%) do, after a median 4.1 s out of view (p90 11.3 s).

**As built.**

1. Stage `track` (`engine/track.py`), after `ingest`, `shots` and `detect`, writes
   `tracklets`. People only (player, goalkeeper, referee) from a score floor up. A fresh
   tracker per shot, so no tracklet spans a cut; ids are unique within a run and never
   carried across shots. Every processed frame of a shot is fed in order with its time
   in seconds, empty frames too, so the Kalman step and the lost-track buffer follow
   elapsed time through detection gaps and after the frame-rate conversion of `ingest`.
   The buffer is set in seconds. A new track's first frames, which the tracker reports
   without an id, are given back to it (backfill), so no followed box is lost. Role per
   tracklet by a score-weighted vote of its boxes' classes. ByteTrack and OC-SORT come
   from the pinned `trackers` 2.7.0 (Apache 2.0), imported lazily inside the stage.
2. Contract: `tracklets` (frame columns, `track_id`, `det_id`, `role`, box, foot point,
   `score_raw`, `backfilled`), with rules: a detection in one tracklet only, a tracklet
   in one shot only, one role per tracklet. `tracks` keeps its columns and gains
   `tracklet_id` and `det_id`, set on observed rows and null on interpolated ones, so
   every track row traces back to its tracklet and detection. The assembly stage (with
   step 1.7) writes `tracks` from tables already written; it runs no detector or model.
   Contract v1 amended without a version bump: no `tracks` table had been written.
3. Linking: `tracklets.associate` takes the distance as a function; its default is the
   pitch distance the set-piece app used, so the app and its goldens are unchanged.
4. Benchmark: `engine/bench_tracking.py`, `configs/bench_tracking.yaml`; the stage's own
   `track_shot` on every GSR valid frame, on cached detections (S2, S0; the same cache
   keys as step 1.3) and on GSR's own boxes. Scored with `trackers.eval`. Metric
   definitions and denominators are in the module docstring; the main ones below.

**Metrics** (pooled and per game; person-minutes are labelled GSR person boxes over 25
over 60):

- HOTA, DetA, AssA, IDF1, IDSW and Frag (fragmentation) from `trackers.eval`.
- A switch is a GSR person matched to another own id than at its previous match. In
  view: the person was labelled on every frame in between. Re-entry: there was a label
  gap. Both per person-minute.
- A transfer is an own id matched to another GSR person than at its previous match;
  cross-team when the two persons' GSR teams differ (left, right, referee). Per
  person-minute. This is the line possession depends on.
- Re-entry recovery: of the label gaps with a match just before and just after, the
  share with the same own id on both sides.
- IDF1 by segment: IDF1 against GSR ids split at every label gap. For an arm without
  linking, its difference to IDF1 is what re-entry costs. Not comparable across linking
  arms (their correct links count against them).
- Coverage: matched GSR person boxes over all labelled ones. Detection recall: the same
  for the input boxes above the score floor before tracking, the ceiling of coverage.
- Linking arms: link precision, correct links over links whose two tracklets both have
  a majority GSR person; cross-team links among them.
- Own ids per GSR person; tracking and linking seconds per frame; peak RSS.

**Arms and grids**, fixed in the config before any result (`d82bddb`); the first grid
point is the starting value:

| Arm | What | Grid (LOGO) |
|---|---|---|
| K0 | ByteTrack per shot; floor 0.1, high 0.6, IoU 0.1, 1 frame to confirm | buffer 1, 2, 4 s × activation 0.25, 0.5 |
| K0b | OC-SORT per shot; floor 0.1, IoU 0.3, 3 frames to confirm, direction weight 0.2 | buffer 1, 2, 4 s × high 0.6, 0.4 |
| K1 | K0, then linking in image space: foot-point distance over box height times 1.8 m, unit `px_norm`, camera motion not compensated | gap 2, 5, 10 s × radius 1.5, 3 |
| K2 | K0, then linking in metres on a homography fitted per frame to GSR's pitch positions (oracle) | as K1 |
| K3 | K2 with GSR's teams kept apart (oracle) | as K1 |

Linking speed limit 7 m/s, tracklets of 3 frames up. LOGO: each game gets the grid point
with the best IDF1 on the other two; a linking arm links the tracklets its tracker chose
for that game. Oracle arms are reference only: they read GSR inside the benchmark and
never reach the stage. The ByteTrack activation axis turned out inert: a track is born
only from a box above `high_conf_det_threshold` (0.6), so an activation threshold below
it changes nothing.

**Results.** M5 Pro, MPS, `configs/bench_tracking.yaml` at `db66e2c`, results
`outputs/eval/bench_tracking__db66e2c1961d.parquet`. Pooled over 3 games:

Switches, transfers per person-minute (471.6 person-minutes); Frag a count; IDF1 by
segment in brackets where not comparable (linking arms); cross-team links of links made.

| Input | Arm | HOTA | AssA | IDF1 | IDF1 by segment | Coverage | In-view switches | Re-entry switches | Cross-team transfers | Re-entry recovery | Own ids per person | Frag | Link precision | Cross-team links |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S2 | K0 | 0.555 | 0.453 | 0.671 | 0.805 | 0.946 | 5.96 | 1.84 | 2.85 | 0.01 | 2.95 | 10,698 | | |
| S2 | K0b | 0.551 | 0.450 | 0.674 | 0.746 | 0.908 | 4.91 | 1.38 | 2.48 | 0.25 | 2.94 | 11,679 | | |
| S2 | K1 | 0.558 | 0.458 | 0.711 | (0.683) | 0.946 | 5.93 | 1.15 | 3.96 | 0.39 | 2.60 | 10,698 | 0.29 | 525 of 1,366 |
| S2 | K2 oracle | 0.565 | 0.470 | 0.717 | (0.699) | 0.946 | 5.92 | 1.10 | 3.70 | 0.41 | 2.54 | 10,698 | 0.37 | 428 of 1,244 |
| S2 | K3 oracle | 0.582 | 0.499 | 0.742 | (0.704) | 0.946 | 5.93 | 0.95 | 3.17 | 0.49 | 2.49 | 10,698 | 0.56 | 0 of 1,161 |
| S0 | K0 | 0.498 | 0.391 | 0.589 | 0.713 | 0.937 | 12.13 | 1.82 | 3.77 | 0.01 | 4.13 | 12,011 | | |
| S0 | K0b | 0.497 | 0.383 | 0.601 | 0.679 | 0.893 | 8.30 | 1.40 | 2.56 | 0.23 | 3.79 | 12,555 | | |
| S0 | K1 | 0.494 | 0.385 | 0.627 | (0.616) | 0.937 | 12.07 | 1.18 | 5.82 | 0.36 | 3.55 | 12,011 | 0.22 | 894 of 2,673 |
| S0 | K2 oracle | 0.503 | 0.400 | 0.634 | (0.634) | 0.937 | 12.05 | 1.18 | 5.44 | 0.36 | 3.45 | 12,011 | 0.31 | 729 of 2,476 |
| S0 | K3 oracle | 0.520 | 0.426 | 0.654 | (0.646) | 0.937 | 12.05 | 1.05 | 4.29 | 0.43 | 3.43 | 12,011 | 0.44 | 0 of 2,249 |
| GSR boxes | K0 | 0.872 | 0.763 | 0.817 | 0.973 | 0.998 | 2.71 | 1.83 | 0.88 | 0.03 | 2.48 | 1,108 | | |
| GSR boxes | K0b | 0.819 | 0.683 | 0.762 | 0.874 | 0.983 | 3.33 | 1.60 | 0.79 | 0.14 | 2.64 | 2,237 | | |
| GSR boxes | K1 | 0.882 | 0.780 | 0.861 | (0.835) | 0.998 | 2.41 | 1.23 | 1.71 | 0.34 | 2.07 | 1,108 | 0.39 | 422 of 1,084 |
| GSR boxes | K2 oracle | 0.901 | 0.816 | 0.884 | (0.836) | 0.998 | 2.38 | 1.07 | 1.57 | 0.43 | 1.96 | 1,108 | 0.52 | 354 of 1,057 |
| GSR boxes | K3 oracle | 0.932 | 0.871 | 0.916 | (0.841) | 0.998 | 2.42 | 0.90 | 1.07 | 0.52 | 1.90 | 1,108 | 0.72 | 0 of 1,000 |

DetA: S2 0.68, S0 0.64, GSR boxes 1.00 (K0b 0.98). Detection recall from the 0.1 floor
before tracking: S2 0.956, S0 0.947. LOGO choices (the same for every game unless
listed): ByteTrack buffer 2 s for game 2 and 1 s for games 3 and 5 on S2, 1 s on S0, 4 s
(2 s for game 5) on GSR boxes; OC-SORT buffer 4 s at high 0.6 on every input; linking
gap 10 s (the grid's edge) for every arm, input and game, radius 1.5 or 3 m.

Per game (IDF1; in-view switches, cross-team transfers per person-minute; coverage):

| Arm (S2) | IDF1 g2 / g3 / g5 | In-view switches | Cross-team transfers | Coverage |
|---|---|---|---|---|
| K0 | 0.638 / 0.713 / 0.647 | 8.01 / 4.89 / 5.49 | 3.13 / 2.55 / 2.98 | 0.937 / 0.955 / 0.941 |
| K0b | 0.629 / 0.719 / 0.658 | 6.43 / 3.78 / 4.97 | 2.38 / 2.26 / 2.81 | 0.895 / 0.915 / 0.911 |
| K1 | 0.664 / 0.751 / 0.701 | 7.97 / 4.85 / 5.49 | 4.53 / 3.30 / 4.27 | as K0 |
| K2 oracle | 0.669 / 0.753 / 0.716 | 7.96 / 4.84 / 5.47 | 4.03 / 3.17 / 4.04 | as K0 |
| K3 oracle | 0.692 / 0.772 / 0.748 | 7.97 / 4.85 / 5.47 | 3.44 / 2.80 / 3.38 | as K0 |

Games 2, 3 and 5 differ more from each other than most arms do: game 2 has 1.6 to 1.7
times game 3's in-view switches on every arm.

**Findings.**

1. Detection drives identity. With GSR's boxes ByteTrack makes 2.7 in-view switches per
   person-minute; on S2 5.96, on S0 12.1. S2's better boxes halve S0's switches and
   gain 8.2 IDF1 points with the same tracker. The detector choice at step 1.8 has to
   be judged on tracking too, not on detection lines alone; this weighs against S0 for
   people, which step 1.3 favoured on cost.
2. Re-entry, measured (IDF1 by segment minus IDF1, K0): 15.6 of the 18.3 IDF1 points
   lost on GSR boxes, but 13.4 of 32.9 on S2 and 12.4 of 41.1 on S0. Re-entry dominates
   only with perfect boxes; on detector input, detection errors and in-view switches
   cost more.
3. In-view switches on S2 (ByteTrack, 1 s): 3.4 per person-minute come between two
   consecutive labelled frames where the person was matched on both (2.6 of them while
   the old id is still on the picture: a swap or a second box on one person), 2.5 after
   one or more missed frames. OC-SORT cuts the first kind to 0.9 and raises the second
   to 4.0 (diagnostic script, not in the results file).
4. OC-SORT against ByteTrack: on S2, IDF1 +0.3 points pooled, by game -0.9, +0.6, +1.1
   (inconsistent); in-view switches -18% and cross-team transfers -13%, lower in every
   game and on S0 too (S0: -32%, -32%); coverage -3.8 points, lower in every game (S0
   -4.4). On GSR boxes it is worse on HOTA, IDF1, coverage and in-view switches. With
   its high threshold at 0.4, coverage comes back to 0.927 but in-view switches rise
   to 7.0.
5. ByteTrack's grid is flat: IDF1 0.670 to 0.671 at every point on S2 (the buffer
   changes in-view switches by about 1%); the activation axis is inert (above).
6. Linking raises IDF1 and re-entry recovery but makes possession's line worse. K1 on S2:
   IDF1 +4.0 points (+2.6, +3.8, +5.4 by game), re-entry recovery 0.01 to 0.39, but
   cross-team transfers +39% (higher in every game) and 38% of links join persons of two
   teams. Ideal metres (K2) only lift link precision from 0.29 to 0.37. Ideal teams (K3)
   remove cross-team links yet still leave cross-team transfers above K0 (3.17 against
   2.85), most likely because linked tracklets are not pure: a link that continues a
   tracklet which ended on another team's player adds a transfer. Linking is therefore
   left to the assembly stage under the team constraint, judged on cross-team transfers,
   and measured again with real teams and calibration (steps 1.6, 1.7).
7. Real footage shows the same weak point: a fast pan breaks most ids at once
   (NPL `03469`, below), which GSR's metrics average away.

**Provisional recommendation.** K0, ByteTrack per shot, at the starting values:
score floor 0.1, buffer 1 s, high threshold 0.6, IoU 0.1, one frame to confirm, with
backfill (the `track` block of the engine configs, unchanged). No linking in the
stage. OC-SORT's gains on in-view switches and cross-team transfers are consistent,
but it costs about 4 points of coverage in every game and its IDF1 gain is not
consistent, so by the rule above the simpler arm stays. K0b is kept as a candidate
for step 1.8, where the choice is made end to end (possession needs both coverage and
few cross-team transfers); a ByteTrack point with three frames to confirm, which may
give part of OC-SORT's gain at less coverage cost, needs a grid fixed before results
there. Nothing is selected on the test split; it was not read.

**Real footage.**

- NPL Victoria window `03469` (one shot, 1,500 frames at 25 fps from 60, S2 detections
  of step 1.3, K0 at its starting values): stage 0.9 s; 134 tracklets (122 player, 12
  referee), span median 2.2 s, p90 10.9 s, longest 23 s. Contact sheets at 1 s steps:
  ids hold through normal play; a fast, motion-blurred pan at 16 to 17 s (frames 401 to
  424, not a cut) breaks most ids at once, the case camera-motion compensation (step
  1.5) is for.
- Venezuela window `01542` (cuts, 60 fps constant rate, 25 fps processed; engine run
  from `ingest`): ingest 1.5 s, shots 12.4 s, detect (S2) 436 s, track 0.9 s, peak RSS
  1.4 GB. Three shots (frames 1 to 52, 53 to 112, 113 to 1,500), cuts confirmed on frame
  strips. 111 tracklets; ids 0 to 20, 21 to 38 and 39 to 110 by shot, none in two
  shots. Shot 1 is a camera behind the goal that the shots stage labelled `main_wide`, a
  limit of the main-camera rule (step 1.7 or the shots stage, not tracking).

**Runtime and memory.** On the M5 Pro:

- Tracking: ByteTrack and OC-SORT under 1 ms per frame (0.5 ms on S2); linking under
  0.5 ms per frame. The `track` stage takes 0.9 s for a 1,500-frame window.
- Detections for the benchmark, once per content key: S0 2,701 s for 43,500 frames
  (0.062 s per frame), peak RSS 6.0 GB; S2 13,865 s of measured time (0.32 s per frame),
  peak RSS 3.2 GB. The S2 run overlapped periods when the Mac slept, so step 1.3's 0.277
  s per frame stands as its rate.
- Benchmark with cached detections (tracking the S2 grids, scoring all three inputs, 12
  worker processes): 516 s wall, main process peak RSS 2.7 GB (workers not counted).
- Venezuela engine run from the video: about 451 s, of which detection 436 s; peak RSS
  1.4 GB.

**Limitations.**

- Three games. Per-game spread is reported, no interval: the frame count is no measure
  of confidence.
- Leakage: GSR is S0's home ground and S2's labels came from S0; both are favoured.
- GSR has no cut: the reset per shot is checked by unit tests and one stream window, not
  scored.
- K1's distances are not metres: perspective, pose and cropping change a box's height,
  and a pan or zoom during the gap moves a foot point without the player moving.
- K2 and K3 use ideal calibration and teams; real ones will do worse. They bound what the
  assembly stage can gain, not what it will.
- IDF1 by segment is not comparable across linking arms.
- In-view switches count a change of id across missed frames too (finding 3 splits
  them); the split is a diagnostic, not a stored metric.
- Linking's LOGO choice sits at the grid's edge (gap 10 s); a longer gap was not tried.

**Deviations from the plan.**

- The stage wraps `trackers` directly, not `tracking.ByteTrackTracker`: it needs
  timestamps, detection ids and OC-SORT. A test checks it gives the same ids as
  `ByteTrackTracker` on the same boxes.
- Backfill of a new track's first frames (not in the plan): without it, every
  tracklet's first frame is lost.
- Cut window: Venezuela `01542`, not North Macedonia `02333`, which `ingest` refused for
  a variable frame rate (as most 30 fps stream windows are).
- `bench_detection.run_arm` split so the tracking benchmark reuses its cached
  predictions under the same keys; its results are unchanged.
- New engine config `engine_venezuela_01542`; `engine_npl_vic_03469` gains the `track`
  stage.
- Re-entry recovery, IDF1 by segment, transfers and link precision added to the metrics
  (owner review 2026-12-11).

**Owner decisions (2026-12-11).**

1. Contract: `tracklets` table and a later assembly stage; v1 amended without a version
   bump while existing artefacts stay compatible; traceability from tracks to tracklets
   and detections; no inference in assembly.
2. OC-SORT is arm K0b, from the locked `trackers`, on the same cached detections. Kept
   after step 1.8 only if better by a meaningful and consistent margin. No other tracker,
   no re-identification.
3. K2 and K3 are oracle arms; ground truth never enters the inference path. Report
   per game and pooled; LOGO selection on grids fixed before results; the simpler arm
   when gains are small, inconsistent or cost coverage. No test split before step 1.8.
4. No new detector configuration now. Steps 1.5 and 1.8 consider separate detectors for
   players and ball (S0 for players, S2 for the ball), judged end to end.

### 5.3 Camera motion and ball on GSR valid (step 1.5, 2026-12-11)

Status: done 2026-12-11 on `phase1/ball`, benchmark run. Plan approved by the owner
2026-12-11 (all four questions as recommended, after the plan below). The plan as
approved comes first; results, findings and the recommendation follow it.

**What GSR valid asks of a ball stage.** Measured on the labels, the S2 and S0 boxes
cached at step 1.4 (every frame, from score 0.01) and the images, 2026-12-11:

- 40,439 of 43,500 frames (93.0%) have a labelled ball (games 2, 3, 5: 90.2%, 94.8%,
  93.5%); 461 frames label two balls. Diameter (longer side) p10, p50, p90: 9, 14 and
  21 px; 4.1% are under 8 px. 123 gaps without a ball label, median 0.2 s, p90 2.5 s;
  the 34 gaps over 0.5 s hold 2,745 frames.
- The ball's speed in the image, camera motion included: p50, p95, p99 of 4.0, 28.3 and
  51.1 px per frame (0.30, 1.63 and 2.62 diameters per frame).
- The camera: frame-to-frame motion from the images (`touch.camera_motion`, the touch
  settings) on 3 clips of 250 frames took 8 ms per frame with the JPEG decode, never
  failed, median 760 to 790 inliers. The image centre moves up to 33.5 px per frame (p95
  1.7 to 28.6 px by clip), as fast as the ball's own p95. Without compensation a pan
  looks like ball motion and moves every static object.
- S2's ball boxes: the top box at score 0.25 is on the ball in 59.7% of labelled frames
  and elsewhere in 7.6%. Some box from the 0.01 floor is on the ball in 81.5%, at 18.4
  boxes per frame (1.1 from 0.1). S0: 48.8%, 7.3% and 62.3%.
- Ceiling of a chain on these boxes (oracle: a box on the ball picked whenever there is
  one, then straight bridges of up to 10 frames): S2 0.890, S0 0.697, S2 and S0 pooled
  0.892. Bridged frames are on the ball in 77% of cases. The ball's open-play problem
  is choosing among boxes, not finding more: S2 has headroom of 29 points over its top
  box, and S0 adds nothing to S2.

**Design.**

1. Stage `motion` (`engine/motion.py`), after `ingest`, `shots` and `detect`: the
   frame-to-frame homography of every processed frame from the previous one,
   `touch.camera_motion.LkCameraMotion` reused. Frames stream from the video. The first
   frame of every shot is invalid, so nothing is carried across a cut. **Masked**:
   corners are taken only outside the people and ball boxes of `detections` (above the
   operating threshold, boxes grown by a margin), so players running with the camera
   cannot pull the fit. Reused later by calibration propagation (step 1.7,
   `carry_homography`) and possibly by tracking (question 2).
2. Stage `ball` (`engine/ball.py`), after `motion`: one chain per shot from
   `detections` of class ball, `touch.ball_track.ChainBallTracker` reused (Kalman
   tracklets, a dynamic program over them, RTS smoothing, straight bridges). A fresh
   chain per shot; no bridge across a cut. Every row keeps the `det_id` of the box it
   observed.
3. **Decision (contract).** The `ball` table carries pitch metres, a ground assumption,
   a speed in m/s and projection reliability, which exist only after calibration (step
   1.7), and the runner refuses a table written by two stages. Proposed, as at step 1.4:
   `ball` stage writes a new table `ball_image` (frame columns, `x_px`, `y_px`,
   `diameter_px`, image velocity, `ball_state` observed, bridged or missing, `det_id`
   set exactly on observed rows, `score_raw`); the assembly stage (step 1.7) writes
   `ball` from it and the calibration, with no model. And a new table `camera_motion`
   (frame columns, `h00` to `h22` from the previous processed frame, `valid`,
   `n_inliers`). Rules: image position null exactly when the ball is missing; a shot's
   first frame has invalid motion. Contract v1 amended without a version bump: no
   `ball` table has been written.
4. **Decision (units).** CLAUDE.md asks for thresholds in pitch metres and seconds. The
   ball stage runs before calibration and has to follow a ball in flight, where a
   ground-plane projection is wrong. Proposed: times in seconds (the Project 2 frame
   counts converted at the run's frame rate), distances in ball diameters (0.22 m, the
   one physical scale in the image, as Project 2 did), metres from the assembly stage
   on. The same exception as section 6's image fallback.
5. Benchmark: `engine/bench_ball.py`, `configs/bench_ball.yaml`; the stages' own
   functions on every GSR valid frame, on the cached detections. Ball scored by
   `touch.ball_track_eval.count_clip` (a whole clip is its window; no touches). Camera
   motion scored against per-frame homographies fitted to GSR's pitch positions of the
   people (the oracle of K2), frames with at least 8 people; the fit's own residual is
   reported as the noise floor.

**Arms.** All on the cached detections; no detector runs (B4 aside).

| Arm | What | Role |
|---|---|---|
| C0 | frame-to-frame motion, the touch settings, no mask | candidate |
| C1 | C0 with people and ball boxes masked | candidate |
| B0 | top ball box per frame from a threshold (LOGO best F1), no tracking | baseline: what possession gets without a ball stage |
| B1 | chain, static test in image pixels (Project 2's step A) | candidate |
| B2 | chain, static test on stabilised positions (Project 2's round 3) | candidate |
| B3 | B2 with tracklets, chain and smoothing run on stabilised positions (the pixels of the shot's first frame; diameters scaled by the local zoom), mapped back to each frame | candidate: compensation in the motion model, not only in the static test |
| B4 | the best of B1 to B3 plus S2 run again on a crop around the predicted ball on frames without an observed box | conditional (below) |

Ball inputs: S2 and S0 ball boxes, both cached. B2 and B3 use the better of C0 and C1.
B4 runs only if the best of B1 to B3 stays under section 8's hit target (0.65) on valid,
pooled under LOGO: about 1 h of S2 on MPS for roughly a quarter of the frames. Not
done otherwise, because the ceiling above says the boxes are mostly there.

**Metrics.** Pooled and per game.

- Ball: hit (position within one diameter of a labelled ball, of labelled frames), off
  the ball (a position elsewhere), no position; each split into observed and bridged;
  median error in pixels; hit by ball size (under 8, 8 to 12, 12 to 20, over 20 px)
  and by camera speed (GSR's oracle motion, terciles), the line compensation should
  move; frames in runs without a position longer than 0.5 s (section 6's `max_gap`,
  where possession turns unknown); steps faster than the top ball speed; positions on
  frames GSR did not label (a diagnostic: GSR may leave a visible ball unlabelled);
  seconds per frame.
- Motion: a GSR frame's oracle homography carried forward by the estimated motion over
  1 frame, 1 s and 5 s, scored on the people's GSR pitch positions there: median and
  p90 error in metres, next to no motion (identity) and the oracle's residual. The 1 s
  line is what step 1.7 needs between key frames. Valid share, seconds per frame.

**Protocol.** The chain's parameters are Project 2's, set from physics, converted to
seconds. A small grid fixed in the config before any result, LOGO over the 3 games:
score floor 0.05 and 0.01, start score 0.25 and 0.1, bridge up to 0.4 s and 0.8 s.
Selection: the highest hit with off the ball at most 0.20 (section 8's bound) on the
other two games; if no point meets it, the lowest off-ball share. Motion has no grid:
C0 and C1 at the touch settings. Section 5's rule decides between arms; the simpler arm
when gains are small or inconsistent. The test split is not read.

Leakage: Project 2 chose the chain's design (step A, the stabilised static test, the
bridge bound) after seeing its numbers on 33 GSR set-piece windows, 10 of them valid
clips and 11 test clips. GSR test is therefore not clean for the ball: step 1.8 reports
it with and without those 11 clips. S0 and S2 are favoured on GSR as before.

**Real footage.**

- NPL Victoria `03469` (one shot, S2 detections cached): motion valid share; ball
  observed, bridged and missing shares; contact sheets with the ball at 1 s steps and
  a frame strip over the fast pan (frames 395 to 430), checked by eye.
- Venezuela `01542` (three shots): motion invalid exactly at the two cuts; no ball run
  spans a cut; the same sheets.

**Cost.** Motion about 8 ms per frame: about 6 min per arm on GSR valid, under 1 min a
window. The chain takes minutes on cached boxes. No detector run unless B4. Effort M.

**Tests.** Motion recovers a known homography on a synthetic pan and zoom; masked
corners never fall inside a box; a shot's first frame is invalid; a chain resets at a
cut; the same track at 25 and 50 fps once frame counts are seconds; `ball_image` and
`camera_motion` schema rules; stabilised and back-mapped positions round-trip; oracle
homography fit on fixtures; unknown config keys fail; the Project 2 tests, set-piece
goldens and the firewall stay green (`touch.ball_track` and `touch.camera_motion` are
reused without change in behaviour).

**Not in step 1.5.** Ball height or flight detection (the assembly stage's
`projection_reliable`), pitch metres for the ball, a mask for broadcast overlays (the
RANSAC fit keeps the majority motion; revisit if C1 fails on frames with little
texture), tiles over the whole frame (Project 2: 1.4 s per frame), a trained ball
model, a ball across cuts, player-to-ball rules (Phase 2).

**Questions for the owner** (answered 2026-12-11: all four as recommended).

1. The contract change in design point 3 and the units in design point 4.
2. Arm K0c: the step 1.4 ByteTrack on people boxes mapped into the shot's stabilised
   pixels by the chosen motion, scored on GSR valid with section 5.2's metrics. It is
   K0 with camera-compensated input, not another tracker, and targets the pan that
   broke the ids on NPL `03469`. Costs minutes. Recommended: yes, measured here,
   decided at step 1.8 with K0 and K0b.
3. Separate detectors (decision 4 of section 5.2). The evidence now runs against S0 for
   people with S2 for the ball: S2 is better on people (step 1.3; half S0's in-view
   switches at step 1.4) and on the ball (ceiling 0.89 against 0.70), and the split
   costs S2's full pass plus S0's, so it is slower than S2 alone. Recommended: drop the
   split from step 1.8; step 1.8 still weighs S2 against S0 for runtime.

**As built.**

1. Stage `motion` (`engine/motion.py`) writes `camera_motion`: the homography `m00` to
   `m22` of every processed frame from the previous one, `valid`, `n_inliers`.
   `touch.camera_motion.LkCameraMotion.estimate` gains an optional mask (without one it
   behaves as before); the stage masks people and ball boxes from score 0.3 up, each
   grown by 10% of its height on every side. A shot's first frame is invalid.
2. Stage `ball` (`engine/ball.py`) writes `ball_image`: Project 2's `ChainBallTracker`,
   one chain per shot. Lengths are in ball diameters (the shot's median diameter of boxes
   from the start score up), times in seconds, converted at the run's frame rate.
   `compensation` is `none` (B1), `static` (B2) or `full` (B3); in `full`, a frame
   without valid motion inside a shot counts as a still camera, so a failed estimate does
   not split the shot. A bridged row's diameter is interpolated between observed rows.
3. Schema rules: a homography is all set or all null, a valid row has one, a shot's first
   frame is never valid; the ball's position is null exactly when it is missing, and
   `det_id` is set exactly on observed rows.
4. Benchmark `engine/bench_ball.py`, `configs/bench_ball.yaml` on the step 1.4 cached
   detections (no detector run). Arms, grids and the selection rule were fixed in the
   config before any result. A smoke run on 6 of the 58 clips checked the code first;
   its numbers were seen, and K0c's motion arm (C1) was set from it before the full run,
   which chose C1 too.
5. Arm K0c in `bench_tracking`: K0's grid on people boxes mapped into the pixels of the
   clip's first frame by C1, mapped back to image boxes before scoring.

**Results.** M5 Pro, `configs/bench_ball.yaml` and `configs/bench_tracking.yaml` at
`d4d66c2` (clean tree), results `outputs/eval/bench_ball__d4d66c286c56.parquet` and
`outputs/eval/bench_tracking__d4d66c286c56.parquet`. GSR valid: 43,500 frames, 40,439 with
a labelled ball. K0 to K3 reproduce section 5.2 exactly.

Camera motion: GSR's oracle homography carried forward by the estimated motion and scored
on the people's GSR pitch positions; median and p90 in metres, pooled.

| Arm | 1 frame | 1 s | 5 s | Valid share | Median inliers |
|---|---|---|---|---|---|
| C0 (no mask) | 0.10 / 0.30 | 0.67 / 1.73 | 2.69 / 6.77 | 1.000 | 778 |
| C1 (masked) | 0.10 / 0.29 | 0.34 / 1.11 | 0.87 / 3.31 | 1.000 | 798 |
| No motion | 0.16 / 0.47 | 2.72 / 8.57 | 12.03 / 31.00 | | |

The oracle's own residual, the floor: median 0.08 m, p90 0.23 m. At 1 s by game (median):
C0 0.55, 0.69, 0.74; C1 0.36, 0.32, 0.36. C1 is chosen for the ball arms.

Ball, pooled under LOGO. Hit, off and none are shares of labelled frames; hit observed
and hit bridged are shares of labelled frames in that state; lost runs are frames in runs
without a position over 0.5 s, of all frames; unlabelled is the share of frames without a
GSR ball that get a position.

| Input | Arm | Hit | Off | None | Hit observed | Hit bridged | Bridged | Median error px | Lost runs | Unlabelled |
|---|---|---|---|---|---|---|---|---|---|---|
| S2 | B0 | 0.605 | 0.080 | 0.316 | 0.883 | | 0 | 2.5 | 0.170 | 0.170 |
| S2 | B1 | 0.718 | 0.199 | 0.083 | 0.862 | 0.314 | 0.132 | 3.4 | 0.098 | 0.653 |
| S2 | B2 | 0.720 | 0.195 | 0.085 | 0.867 | 0.320 | 0.134 | 3.3 | 0.100 | 0.647 |
| S2 | B3 | 0.694 | 0.191 | 0.115 | 0.865 | 0.314 | 0.131 | 3.3 | 0.130 | 0.619 |
| S0 | B0 | 0.507 | 0.096 | 0.397 | 0.840 | | 0 | 2.8 | 0.248 | 0.163 |
| S0 | B1 | 0.580 | 0.190 | 0.230 | 0.821 | 0.373 | 0.118 | 3.6 | 0.256 | 0.309 |
| S0 | B2 | 0.595 | 0.196 | 0.210 | 0.859 | 0.347 | 0.164 | 3.6 | 0.241 | 0.268 |
| S0 | B3 | 0.585 | 0.210 | 0.205 | 0.857 | 0.340 | 0.186 | 3.8 | 0.231 | 0.370 |

Per game on S2 (hit / off, games 2, 3, 5):

| Arm | Game 2 | Game 3 | Game 5 |
|---|---|---|---|
| B0 | 0.607 / 0.052 | 0.524 / 0.104 | 0.692 / 0.079 |
| B1 | 0.713 / 0.152 | 0.661 / 0.281 | 0.787 / 0.150 |
| B2 | 0.718 / 0.142 | 0.665 / 0.274 | 0.782 / 0.156 |
| B3 | 0.676 / 0.133 | 0.648 / 0.279 | 0.760 / 0.146 |

S2 B1 hit by ball size: under 8 px 0.140 (4% of labelled frames), 8 to 12 px 0.660, 12
to 20 px 0.765, over 20 px 0.817. By camera speed (the image centre's shift under C0):
under 2 px per frame 0.657 (15,608 frames), 2 to 10 px 0.750 (16,571), over 10 px 0.772
(8,206). LOGO choices on S2: score floor 0.05 and start score 0.25 for every chain arm and
game, bridges up to 0.4 s (games 2 and 5) or 0.8 s (game 3); B0's threshold 0.25, 0.25,
0.2. The grid trades hit for off: its other points reach hit 0.732 at off 0.265 (B1).

K0c, people (pooled; section 5.2's metrics):

| Input | Arm | HOTA | IDF1 | IDF1 by segment | Coverage | In-view switches | Re-entry switches | Cross-team transfers | Own ids per person |
|---|---|---|---|---|---|---|---|---|---|
| S2 | K0 | 0.555 | 0.671 | 0.805 | 0.946 | 5.96 | 1.84 | 2.85 | 2.95 |
| S2 | K0c | 0.549 | 0.660 | 0.791 | 0.946 | 7.68 | 1.83 | 3.31 | 3.32 |
| S0 | K0 | 0.498 | 0.589 | 0.713 | 0.937 | 12.13 | 1.82 | 3.77 | 4.13 |
| S0 | K0c | 0.494 | 0.586 | 0.709 | 0.937 | 14.07 | 1.82 | 4.22 | 4.45 |
| GSR boxes | K0 | 0.872 | 0.817 | 0.973 | 0.998 | 2.71 | 1.83 | 0.88 | 2.48 |
| GSR boxes | K0c | 0.864 | 0.805 | 0.963 | 0.999 | 3.33 | 1.86 | 0.82 | 2.35 |

S2 by game (games 2, 3, 5): IDF1 K0 0.638, 0.713, 0.647 against K0c 0.623, 0.711, 0.630;
in-view switches 8.01, 4.89, 5.49 against 9.78, 5.21, 8.84.

**Findings.**

1. The chain is worth 11 points of hit over the top box on S2 (B1 0.718 against B0 0.605;
   +10.6, +13.7, +9.5 by game) and cuts frames in lost runs from 17.0% to 9.8%. It pays
   in off-ball positions: 0.080 to 0.199. Of the 23 points of labelled frames it fills,
   about half become hits and half off-ball positions.
2. Bridges are the weak part. They cover 13% of labelled frames, are on the ball in 31%,
   and give 0.091 of the 0.199 off-ball share. Observed rows are on the ball in 86%. The
   ceiling estimate above had bridges on the ball in 77%: the chain bridges between the
   wrong tracklets, or bridges where the ball left a straight line.
3. Section 8's off-ball bound (0.20) is met pooled by a hair (0.199 at B1, 0.195 at B2)
   and missed in game 3 (0.28) on every chain arm. The bound decides the grid choice;
   any point with more hit has more than 0.20 off.
4. Camera compensation does not help the ball on GSR. B2 against B1: +0.2 points pooled,
   +0.5, +0.4, -0.5 by game (small and inconsistent). B3 is worse in every game (-3.7,
   -1.3, -2.7). Hit is highest when the camera moves fastest: the broadcast camera
   follows the ball, so a fast pan keeps it nearly still in the image, and stabilising
   turns that into a fast ball. Why B3 loses more than that was not measured; drift of
   the chained motion over a 30 s clip (C1's p90 3.3 m at 5 s) is a candidate.
5. Camera compensation does not help people either (K0c). On S2 in-view switches rise
   29% (higher in every game) and cross-team transfers 16%; on GSR's own boxes in-view
   switches rise too (2.71 to 3.33). Not
   a tracker artefact: on 4 clips of GSR boxes, ids are identical after shifting all
   boxes by 3,000 px or scaling them by 0.5 or 2. Not frame-to-frame overlap either: the
   same person's boxes on consecutive frames overlap more after stabilisation (IoU p10
   0.69 against 0.54). Stabilised boxes vary more in height over a clip (p95 1.64 times
   the person's median against 1.38) and are the box around a warped quadrilateral, so
   neighbours may overlap more; a candidate, not verified (diagnostic scripts, not in
   the results files).
6. Masking matters for motion. C1 halves C0's error after 1 s (0.34 against 0.67 m
   median) and cuts it by three after 5 s, in every game: players moving with the camera
   do pull the unmasked fit. After 1 s, the 0.34 m median is four times the oracle's
   floor (people's positions, not lines). This is a first indication for step 1.7, not a
   validation of calibration over time (owner review, 2026-12-11): step 1.7 measures the
   propagated calibration itself, its drift as it accumulates, its error distribution
   and its valid coverage.
7. S2 against S0: 14 points of hit on every chain arm (0.718 against 0.580), as the
   ceiling predicted (0.89 against 0.70).
8. Balls under 8 px are almost never hit (0.14); they are 4% of labelled frames.
9. Off-ball share is understated: B1 places a ball on 65% of the 3,061 frames GSR leaves
   without one (B0 17%). GSR may leave a visible ball unlabelled, but most such frames
   are likely a ball out of the picture. Checked on a sample at step 1.5a (section 5.4):
   about 61% of those positions are on a wrong object.

**Provisional recommendation** (until step 1.8). Camera motion: C1 (`motion` block of the
engine configs). Ball: B1 on S2, Project 2's chain in image pixels, score floor 0.05,
start score 0.25, bridges up to 0.4 s: the grid point with the highest hit within the
0.20 bound on all of valid (hit 0.715, off 0.193, in sample). B2 is not better by a
consistent margin, so the simpler arm, which does not depend on motion, stays; B3 is
rejected. B4 was not run: B1 is above the 0.65 target. K0c is measured and worse than K0
on every input; step 1.8 keeps K0 and K0b. The cause of K0c's loss is an open research
finding, deferred unless it becomes relevant downstream (owner, 2026-12-11). Camera
compensation stays off for the ball and people trackers; C1 serves calibration only. The motion stage stays for calibration (step 1.7). Worth a proposal before
Phase 2, because possession reads the off-ball share directly: bridges only between
tracklets that agree in velocity, or a shorter bridge bound, with a grid fixed before
results.

**Real footage** (contact sheets checked by eye by Claude, not by the owner).

- NPL Victoria `03469` (one shot, 1,500 frames, S2 detections of step 1.3): motion 10.1 s
  (6.7 ms per frame from the video), valid on 1,499 frames (all but the shot's first),
  median 394 inliers (minimum 57). Ball 0.2 s: observed 84.7%, bridged 8.7%, missing
  6.6%; longest run without a position 35 frames (1.4 s). At 1 s steps, the mark is on
  the ball on 53 of the 57 frames with a position; 4 are doubtful (3 bridged, 1
  observed near the boards). Frames 395 to 430, the fast pan that broke most people's
  ids at step 1.4: the ball is held on all 36 frames (31 observed, 5 bridged, the bridge
  on the ball), without compensation.
- Venezuela `01542` (three shots, cuts at frames 53 and 113): motion invalid exactly on
  frames 1, 53 and 113, valid on the other 1,497; median 754 inliers. One chain per
  shot, so no ball state crosses a cut. Shot 0 (52 frames): observed and on the ball
  throughout. Shot 1 (60 frames, the goal camera the shots stage calls `main_wide`):
  after a missing first frame, 58 observed rows on one point far upfield (x within
  0.2 px), score 0.2 to 0.3; too small to say by eye whether it is a ball at rest or a
  fixed object. Shot 2 (1,388 frames): observed 90.0%, bridged 8.1%, missing 1.9%; at 1 s
  steps the mark is on the ball on 51 of the 54 frames with a position, 3 doubtful (all
  bridged).

**Runtime and memory.** M5 Pro. Motion: 13 ms per frame on GSR with JPEG decoding (64 s
for 43,500 frames with 12 workers), 6.7 to 6.9 ms per frame in the stage from the video.
Ball chain: 0.1 ms per frame. Ball benchmark main process peak RSS 2.3 GB. The tracking
benchmark rerun, K0c included: about 12 min wall, main process peak RSS 3.5 GB.

**Limitations.**

- Three games; per-game spread, no interval.
- Leakage: GSR is S0's home ground and S2's labels came from S0; Project 2 chose the
  chain's design on 10 valid clips (and 11 test clips, so step 1.8 reports GSR test with
  and without them).
- Off-ball share counts labelled frames only (finding 9).
- GSR has no cut: the reset at cuts is checked by unit tests and the Venezuela window.
- Motion is scored on people's positions under an oracle homography, not on pitch lines.
- Camera speed is C0's image-centre shift, a covariate, not ground truth.
- The real-footage checks are by eye on sampled frames, by Claude.

**Deviations from the plan.**

- The ball is scored by a vectorised scorer in `bench_ball` with `count_clip`'s hit
  definition, not by `count_clip` (43,500 frames per variant).
- `ball_image` has no image velocity column; speed is the assembly stage's, in metres.
- `camera_motion` columns are `m00` to `m22`, not `h00` to `h22`.
- Camera-speed bins fixed at 2 and 10 px per frame instead of terciles (39%, 41% and 20%
  of labelled frames).
- In `full` compensation, invalid motion inside a shot counts as a still camera.
- K0c's motion arm was set in `bench_tracking.yaml` from the smoke run (C1), before the
  full ball run chose it.
- `touch.camera_motion.LkCameraMotion.estimate` gains an optional mask; the touch tests
  and set-piece goldens are unchanged and green.
- The engine configs `engine_npl_vic_03469` and `engine_venezuela_01542` gain the
  `motion` and `ball` stages.

### 5.4 Ball tracking reliability (step 1.5a, 2026-12-11)

Status: done 2026-12-11 on `phase1/ball-reliability` (stacked on `phase1/ball`),
benchmark run. Requested by the owner 2026-12-11 after the step 1.5 review; the plan
below was committed (`9f43c08`) before any new arm was run. Results follow the plan.

**Why.** B1's off-ball share (0.199) sits at section 8's bound, and possession reads it
directly. Bridged rows are on the ball in 31% of cases and give about half of it. From
the rounded step 1.5 figures, dropping every bridged position would move B1 to about
0.677 hit and 0.108 off. That is a hypothesis from aggregates; this step measures it.

**What "bridged" is.** In B1, a positioned frame without a box comes from one of two
mechanisms, both written as `bridged`. A predicted gap lies inside one tracklet: the
Kalman filter predicts through at most `max_gap_s` (0.2 s) without an accepted box, then
the RTS smoother fills it. A bridge lies between two linked pieces of the chain: up to
`max_bridge_s` (0.4 s) on a straight line. Both are measured, separately.

**Design.** No new model, dependency or detector run. The chain is unchanged: it picks
the same boxes, so observed rows do not change. Two output rules, applied in the ball
stage after the chain, turn positions into `missing`:

1. `gap_fill_max_s`: a run of positioned frames without a box longer than this is
   missing (null: no limit). It applies to predicted gaps and bridges.
2. `gap_check_diam`: a bridge (between pieces only) is missing unless its endpoints agree
   with at most one change of velocity inside the gap. With the smoothed positions and
   velocities at the last box before the gap (p_A, v_A) and the first box after it (p_B,
   v_B), over the gap's duration T, the residual is the smallest distance
   |p_A + v_A t + v_B (T - t) - p_B| over t in [0, T]: the ball leaves A at its own
   velocity, a touch, deflection or bounce at time t changes it once, and it arrives at
   B at B's velocity. Constant velocity is the case v_A = v_B, not an assumption. The
   bridge is kept if the residual is at most this many ball diameters (the mean of the
   two endpoint boxes); null: no check. The camera's motion is part of both velocities
   (image pixels), so a steady pan needs no correction; a change of pan speed inside
   the gap counts against the bridge, which then turns missing, the safe side.

Stage `ball` goes to version 2 with the two keys; null and null reproduce step 1.5's B1.
The chain's own link rule (`max_bridge_s`, which decides which tracklets join) stays as
in step 1.5: changing it changes which boxes are observed, a different mechanism.

**Arms**, all S2, compensation none, each on the step 1.5 chain grid (score floor 0.05
and 0.01, start score 0.25 and 0.1, link up to 0.4 and 0.8 s; 8 points) times its own
values. Fixed here before any result:

| Arm | `gap_fill_max_s` | `gap_check_diam` | Points |
|---|---|---|---|
| B1 | null | null | 8 (step 1.5's B1, reproduced) |
| B1a | 0 (no position without a box) | null | 8 |
| B1b | 0.1, 0.2, 0.4 | null | 24 |
| B1c | null | 1, 2 | 16 |
| B1d | 0.1, 0.2, 0.4 | 1, 2 | 48 |

At 25 fps, 0.1, 0.2 and 0.4 s are gaps of at most 2, 5 and 10 frames. B1d runs with the
others (the chain runs take seconds); it is only recommended under the rule below.

**Selection rule**, fixed here. A wrong position costs possession more than a missing one
(a missing ball turns possession unknown; a wrong one assigns it), so the utility is
U = hit - 2 off: a position is worth returning only if it is right at least two times in
three.

1. Within an arm, per game: the point with the highest U on the other two games pooled,
   among points with hit at least 0.65 and off at most 0.20 there; if none, the point
   with the lowest off. Ties go to the earlier point.
2. Between arms, on the held-out results: an arm replaces B1 only if pooled hit is at
   least 0.65 and off at most 0.20, off falls in every game, and pooled off falls by at
   least 3 points. Among arms that qualify, the highest pooled U; within 1 point of U,
   the simpler arm (B1a, then B1b, B1c, B1d).
3. Off at about 0.15 or lower is the desirable target, reported, not a gate. Game 3 is
   reported on its own against the 0.20 bound.

If no arm qualifies, B1 stays, the limitation is recorded and Phase 1 goes on.

**Metrics**, pooled and per game; denominators:

- Over labelled frames (`n_gt`, frames with at least one GSR ball): hit, off, none;
  observed coverage and bridged coverage (positions of that state); U.
- Over positions on labelled frames: precision, hit / (hit + off).
- Over positions of one state on labelled frames: hit observed, hit bridged.
- Over bridged positions on labelled frames: hit and median error in diameters by gap
  length (1 to 2, 3 to 5, 6 to 10, over 10 frames) and by kind (predicted, bridge).
- Over labelled frames: hit by ball size (under 8, 8 to 12, 12 to 20, over 20 px), by
  occlusion (the labelled ball's centre inside a GSR person box, or not; GSR has no
  visibility flag) and by camera speed (C0, as step 1.5).
- Over all frames: lost runs (frames in runs without a position over 0.5 s). Over frames
  without a GSR ball: share with a position. Chain seconds per frame.

**Quality metadata, decided by this rule before the run.** For the recommended
configuration, a candidate column is added to `ball_image` only if hit among bridged
positions differs by at least 15 points between its bins, each with at least 200
labelled frames: `gap_s` (the duration of the gap a bridged row fills, set exactly on
bridged rows) and `gap_kind` (predicted or bridge). Both are physical facts of the track,
not scores; no confidence or probability column is added. If the recommended arm has no
bridged rows, nothing is added. `ball_state` keeps observed, bridged and missing apart in
every case, so possession can refuse bridged rows on its own.

**Frames without a GSR ball** (finding 9 of section 5.3). B1 (step 1.5's configuration)
puts a ball on 65% of the 3,061 frames without a label. Not every such position is
wrong. A sample of 56 frames: 4 cells (observed or bridged, times a label gap of at most
0.5 s or longer), 12 frames each, 4 per game, drawn at random (fixed seed) within the
cell and spread over C0's camera speed bins; plus 8 frames whose position moved under one
diameter over the previous second (static predictions). Each frame shown as a crop at full
resolution around the position and the whole frame, with the distance to the GSR ball
at the edges of the label gap. Classes: visible but unlabelled ball (position on it),
ball out of the picture, ball occluded, wrong object with the ball visible elsewhere,
ambiguous. First pass by Claude; the sheet goes to the owner for the cases that need
the owner's eye. Shares are reported per cell with their counts; whole-population shares only
weighted by cell size, and only as an indication (56 frames). The Venezuela `01542`
static point (shot 1) gets its own strip at full resolution. Annotation limits are
reported apart from model failures. GSR (research under the NDA) and the Venezuela
window (owner decision 4) both allow this evaluation; sheets stay under `outputs/`.

**Protocol.** GSR valid only; the test split is not read. LOGO as above. Cached S2 boxes
and C0 motion (camera speed only). Results to `outputs/eval/bench_ball_gaps__<commit>.parquet`.
All of this is development data seen before: the numbers are not an independent
validation; step 1.8's single test pass is.

**Not in step 1.5a.** B4 (crop re-detection), unless the reliability analysis shows the
missing boxes, not the choice among them, limit the result; camera compensation for ball
or people (C1 stays for calibration only); the cause of K0c's loss (an open finding,
deferred); a new model or tracker; the possession engine.

**Tests.** Gap rules: a long gap turns missing, a short one stays; null and null equal
version 1's rows; a bridge with a touch in the middle (one velocity change) passes, a
jump to another object fails; predicted gaps are not checked; observed rows never
change; config keys fail loudly. Set-piece goldens and the firewall stay green.

**As built.** Stage `ball` version 2 (`engine/ball.py`): `gap_fill_max_s` and
`gap_check_diam` as planned, applied per shot after the chain, in the pixels the chain
runs in; `bridge_residual` is the one-change-of-velocity test. Null and null give step
1.5's rows: B1's grid reproduces section 5.3's grid numbers exactly. The stage also
returns each row's gap kind and length as diagnostics; they are not written to
`ball_image`. Benchmark `engine/bench_ball_gaps.py` and `configs/bench_ball_gaps.yaml`,
with the arms, grids and rule of the plan (commit `9f43c08`, before the run).
`bench_ball.motion_for` returns the motion card (sizes for the camera speed).

**Results.** M5 Pro, `configs/bench_ball_gaps.yaml` at `12ee775` (clean tree), results
`outputs/eval/bench_ball_gaps__12ee775b8092.parquet`; 198 s wall, peak RSS 2.8 GB, chain
0.1 ms per frame on every arm. Held out under LOGO, pooled over the 3 games (40,439
labelled frames):

| Arm | Hit | Off | None | Precision | U | Observed cov | Bridged cov | Hit observed | Hit bridged | Lost runs | Unlabelled with a position |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | 0.715 | 0.193 | 0.092 | 0.788 | 0.330 | 0.785 | 0.123 | 0.861 | 0.322 | 0.109 | 0.602 |
| B1a | 0.675 | 0.121 | 0.204 | 0.848 | 0.432 | 0.796 | 0 | 0.848 | | 0.092 | 0.459 |
| B1b | 0.695 | 0.134 | 0.171 | 0.839 | 0.427 | 0.787 | 0.042 | 0.860 | 0.437 | 0.107 | 0.457 |
| B1c | 0.715 | 0.154 | 0.131 | 0.823 | 0.406 | 0.786 | 0.083 | 0.861 | 0.463 | 0.106 | 0.530 |
| B1d | 0.695 | 0.128 | 0.177 | 0.844 | 0.438 | 0.787 | 0.036 | 0.860 | 0.498 | 0.107 | 0.450 |

Per game (hit / off; games 2, 3, 5):

| Arm | Game 2 | Game 3 | Game 5 |
|---|---|---|---|
| B1 | 0.713 / 0.152 | 0.654 / 0.264 | 0.787 / 0.150 |
| B1a | 0.677 / 0.092 | 0.612 / 0.151 | 0.743 / 0.114 |
| B1b | 0.693 / 0.106 | 0.632 / 0.188 | 0.768 / 0.098 |
| B1c | 0.714 / 0.128 | 0.652 / 0.209 | 0.786 / 0.117 |
| B1d | 0.693 / 0.103 | 0.632 / 0.179 | 0.767 / 0.094 |

LOGO choices: B1 took step 1.5's point (floor 0.05, start 0.25, link 0.4 s) in every
game; B1b and B1d the 0.1 s fill limit and B1c and B1d the 1-diameter check in every
game, with links up to 0.4 or 0.8 s. Bridged positions of B1 at step 1.5's point (2,022
bridges and 2,962 predicted frames on labelled frames), hit and median error in ball
diameters by gap length:

| Kind | 1 to 2 frames | 3 to 5 | 6 to 10 |
|---|---|---|---|
| Bridge (between pieces, straight line) | 0.19, 6.1 (309) | 0.07, 12.9 (610) | 0.15, 22.3 (1,103) |
| Predicted (inside a tracklet) | 0.49, 1.0 (1,391) | 0.41, 1.8 (1,571) | |
| Bridge kept by the 1-diameter check | 0.62, 0.7 (79) | 0.42, 1.4 (67) | 0.76, 0.5 (164) |

Hit of B1 against B1a by condition: labelled ball inside a GSR person box 0.488 against
0.406 (11,200 frames), outside 0.803 against 0.779 (29,239); under 8 px 0.140 against
0.119; camera under 2 px per frame 0.654 against 0.625, over 10 px 0.772 against 0.719.

**Findings.**

1. The hypothesis holds. At step 1.5's point, dropping every position without a box
   moves hit from 0.715 to 0.676 and off from 0.193 to 0.109 (predicted from the
   rounded aggregates: 0.677 and 0.108). Under LOGO: 0.675 and 0.121.
2. Bridges between pieces are almost never on the ball: 13% of 2,022 frames, median 6
   to 22 diameters away. They are jumps from the ball to another object (or back), not
   interpolation of a hidden ball. Predicted gaps inside a tracklet are near the ball
   (median 1.0 to 1.8 diameters) but inside one diameter only 41 to 49% of the time.
3. The trajectory check works where it is meant to: it keeps 310 of 2,022 bridge frames, and
   those are on the ball 62 to 76% of the time against 7 to 19% for all of them. B1c
   keeps B1's hit (0.715) and lowers off to 0.154, in every game.
4. Every new arm qualifies under the rule: off falls in every game and by at least 3
   points pooled, with hit above 0.65. B1d has the highest U (0.438), B1a is within 0.01
   (0.432), so the rule picks B1a, the simpler. All five arms leave lost runs about
   unchanged: gaps under 0.5 s never made a lost run.
5. Game 3: off goes from 0.264 to 0.151 under B1a, under the 0.20 bound; its hit drops to
   0.612, under 0.65 (pooled 0.675). B1c keeps game 3 at 0.652 hit but 0.209 off.
6. What is left of off is the chain taking a wrong box: observed rows are on the ball in
   85 to 86%, and the remaining 0.12 is all observed. B4 would not help (it adds boxes
   where none were found); the frames without a GSR ball below show the same failure.
7. Occlusion matters: the ball is hit in 49% of frames where its centre is inside a
   person box against 80% elsewhere; dropping gaps costs most there (0.488 to 0.406).

**Frames without a GSR ball.** B1 at step 1.5's point puts a ball on 1,844 of the 3,061
frames GSR leaves without one (60%; step 1.5's 65% was the LOGO mix). By cell: observed
in a label gap over 0.5 s 1,172, bridged long 464, bridged short 121, observed short 87;
96 static. Sample of 56 frames (`outputs/bench_ball_gaps/adjudication/`, sheets and
`sample.csv`), first pass by Claude:

| Cell (frames) | Visible ball | Occluded, position near | Out of picture | Wrong object | Ambiguous |
|---|---|---|---|---|---|
| Bridged, short gap (121) | 1 | 4 | 1 | 5 | 1 |
| Bridged, long gap (464) | 2 | 0 | 0 | 9 | 1 |
| Observed, short gap (87) | 3 | 3 | 0 | 5 | 1 |
| Observed, long gap (1,172) | 1 | 0 | 0 | 7 | 4 |
| Static (extra 8) | 0 | 0 | 0 | 8 | 0 |

Weighted by cell size, as an indication only (48 frames, one adjudicator): about 61% of
these positions are on a wrong object, 15% on or next to a hidden or visible ball, 24%
unclear. Wrong objects are boots and socks of players near the ball, spectators and
signs in the stands, a marker on the grass and empty grass at the end of a bridge. All 8
static predictions are wrong objects (an object in the stands four times, standing
players' boots three times, a marker once). So GSR's missing labels are mostly real
(no ball in sight, often a stoppage), finding 9 of section 5.3 holds, and the off share
on labelled frames understates the stage's wrong positions. Annotation limits are real
but smaller: 7 of the 48 frames show the ball with no GSR label (#2, #15, #19, #26,
#28, #32, #43), the ball held out of play in #15 and probably by the keeper in #19. For
the owner's eye: the ambiguous #11, #18, #27, #40, #45, #47 and #48 (#47 and #48 show a
second ball-like object by the touchline during a 7.9 s label gap) and the visible-ball
calls #2, #15 and #19.

Venezuela `01542`, shot 1 (the goal camera): at four times zoom over frames 54 to 112 the
point is a lamp on the far structure above the advertising boards, against the hills,
not a ball. Wrong object, kept as observed because the static test only down-weights a
static tracklet when nothing else competes. B1a does not touch it (it is observed).

**Quality metadata.** By the rule fixed before the run, nothing is added: the
recommended arm has no bridged rows. Had bridges been kept, `gap_kind` would have
qualified (bridge against predicted, 13% against 45% hit). `ball_state` keeps observed,
bridged and missing apart, so a later configuration with bridges can still be refused
row by row by possession.

**Recommendation** (provisional, until step 1.8). B1a: Project 2's chain on S2 in image
pixels, no position on a frame without a box (`gap_fill_max_s: 0`), score floor 0.05,
start score 0.25, link up to 0.8 s (the 5.4 rule applied to all of valid: U 0.459 at
hit 0.678 and off 0.109, in sample). The engine configs carry it. B1c is the
alternative if coverage matters more than the rule's weight on wrong positions (same
hit as B1, off 0.154); B1d's 0.006 more U does not pay for two rules. Camera
compensation stays off; C1 stays for calibration.

**Real footage** (checked by eye by Claude). NPL Victoria `03469` with B1a: observed
84.9%, missing 15.1%, longest run without a position 23 frames (0.9 s); at 1 s steps
the mark is on the ball on 49 of the 50 frames with a position (1,301 near the boards,
doubtful as at step 1.5). The 3 doubtful bridged frames of step 1.5 are now missing, and
so are 4 bridged frames that were on or next to the ball; frames 395 to 430 of the fast pan: 31
observed on the ball, 5 missing (step 1.5's bridge on the ball). Venezuela `01542`:
observed 89.9%, missing 10.1%; shot 1 still carries the lamp.

**Is the pipeline ready for step 1.6?** Yes for the ball: B1a meets section 8 pooled
(hit 0.675, off 0.121) with off under 0.15, and possession receives only observed
positions. Not solved, and recorded as limitations: game 3's hit (0.612); wrong boxes
taken by the chain, which are now the whole off share; positions on frames without a
visible ball (stoppages, static objects), which GSR's labelled frames do not count.
Step 1.6 does not depend on them. The static-object case (a static tracklet with no
competitor is still taken) is the cheapest next lever, for a proposal at step 1.8 or
2.3 with a grid fixed before results, not now.

**Limitations.**

- All on GSR valid, seen at step 1.5: a development result, not a validation. Step 1.8's
  test pass is the first independent one.
- The utility weight (2) is a stated preference, not a measured cost, and the ranking
  depends on it: at a weight of 1, B1d leads and B1a is last of the new arms; at 0.5,
  B1c leads.
- The occlusion proxy is a box test, not GSR visibility.
- The adjudication is one adjudicator on 56 frames; shares are indications.
- The gap kind of a removed gap is kept only as a diagnostic, not in the table.

**Deviations from the plan.** None in arms, grid or rule. The sample's 8 static frames
came from 4 clips (one object in the stands drawn four times); the cells were drawn as
planned. B1's LOGO numbers differ slightly from section 5.3's (0.715 and 0.193 against
0.718 and 0.199) because the within-arm rule now maximises U instead of hit; the grid
numbers are identical.

### 5.5 Teams on GSR valid (step 1.6, 2026-12-12)

Status: done 2026-12-12 on `phase1/teams` (off `refactor/match-intelligence` at `1014e5b`).
The proposal was written before any team arm was run (`80a4c74`) and approved by the owner
the same day (all five decisions at the end of the proposal); results, selection and real
footage follow the decisions.

**State checked before writing (2026-12-12).** PRs 218, 219 and 220 are merged into
`refactor/match-intelligence` (`1014e5b`), PRs 213 to 217 before them. CI runs on `main`
only, so the stacked step PRs reported no checks. The fast suite on this branch at `1014e5b`:
1,994 passed, 24 skipped (run without `BFCV_WORKSPACE`, which one cache test does not
isolate). `main` has no ACTIVE.md since `9106f3a`, as intended: the plan lives here.

**What exists, and what it showed.** Every number below is on GSR clips, with player boxes
of the time (Soccana) and one fit per clip or window; none is on S2 tracklets or over a
run of many shots.

| Evidence | Method | Data | Result |
|---|---|---|---|
| Thesis port (`team.py`) | torso HSV mean, KMeans k=3 | 31 GSR set-piece clips | purity 0.86 to 0.88 |
| A1 (`team_embedding.py`) | DINOv2-small torso band, UMAP 3-d, KMeans k=2 | same | purity 0.85; SigLIP 0.70, a recorded negative |
| H1 | A1, 31 frames per clip | 125 held-out GSR clips, all four splits | median 0.93, 16 clips under 0.7 |
| H1e | diagnosis | 157 clips | in low clips the clusters follow box size, not kit; lift is the honest companion of purity |
| H1g screening | colour histogram alone; DINOv2 and colour | 157 clips | colour alone 0.94 median, 2 clips under 0.7; both 0.95, 4 under 0.7 (selected on the tie rule; colour alone the closest alternative) |
| H1g pipeline (`pipeline_team_colour`) | DINOv2 and colour | 125 held-out clips | median 0.97, worst tenth 0.84, 4 under 0.7 |
| NC1 (`touch.window_teams`) | H1g over 600-frame windows | 33 set-piece clips | median 0.924, lowest 0.79: longer windows are less pure |
| SoccerTrack steps 3 to 9 | HSV, learned CNN (`team_feature`), keeper rules | panorama, 7 to 10 matches | learned feature failed its gate on field purity (0.937 against HSV 0.959); keeper position rules failed (0.527); keepers solved only by the owner's check |

Reused: `team.jersey_hsv`, `team_embedding` (`HfImageEmbedder`, `ColourHistEmbedder`,
`reduce_dims`, `crop_box`, `sample_rows`), the H1g settings value for value, and the purity
and lift definitions of H1e and `touch.window_teams`. Not reused, with reasons: the learned
CNN (failed its gate, trained on panorama crops), SigLIP (negative in A1), `goalkeeper_rule`
(needs T2's keeper class; S2 has none). `team.py` and `team_embedding.py` are shared with
the frozen set-piece app and are not changed.

**What step 1.6 has to solve that the evidence did not.**

1. S2 has no goalkeeper class: on GSR valid it emits player, referee and ball only (no
   goalkeeper box at any score). GSR valid has 77 keeper tracks (26,020 rows, 3.7% of
   person rows) and 127 referee tracks (61,847 rows, 8.8%).
2. Fits so far were per clip. A run of 5 to 10 min has many shots, and A and B must mean the
   same team in all of them; NC1 suggests a longer fit loses purity.
3. S2 tracklets are not pure: step 1.4 measured 2.85 cross-team transfers per person-minute
   (K0). One label per tracklet cannot be right on both sides of such a switch.
4. Unknown must be an output: a tracklet with too little or ambiguous evidence gets no team.

**Design (stage `teams`, `engine/teams.py`, after `track`).** No new dependency, model or
training. DINOv2-small comes from the registry row `dinov2_small` (hash-checked, local
Hugging Face cache, never downloaded), imported lazily inside the stage adapter, on CPU for
determinism (as H1g).

1. Sampler, fixed for all arms. Per tracklet up to 16 candidate rows, evenly spaced. A
   candidate is usable when its box is at least 24 px tall. It is flagged occluded when
   other person boxes of the same frame cover more than 30% of its torso band. Every
   candidate is embedded once and cached by content key (tracklets key, sampler, feature,
   model hash); the grid only selects among them, at most 8 per tracklet, evenly spaced.
2. Fit set: tracklets with role player (the detector vote), in `main_wide` shots, at least
   3 usable crops and at least 1 s long. Feature per tracklet: the unit mean of its crops'
   features (H1g's rule for two features side by side). UMAP (H1g settings) and KMeans k=2
   on the fit set give two prototypes.
3. Assignment: every player tracklet with at least `n_min` usable crops goes to the nearer
   prototype (UMAP `transform` for tracklets outside the fit set). Margin
   `(d_far - d_near) / (d_far + d_near)`, in [0, 1], stored as `team_conf_raw`; under
   `m_min` the team is unknown.
4. Referees: role referee (S2's vote, AP50 0.90 at step 1.3) gives team `referee` and stays
   out of the fit. Arm R1 adds a referee kit: a player tracklet nearer the mean feature of
   the run's referee tracklets than to both prototypes becomes referee.
5. Keepers and other outliers: a tracklet farther from its prototype than the `q` quantile
   of the fit set's own distances is an outlier (a keeper, a misread referee, staff). Arms
   in the table below decide what it becomes.
6. Names: A is the cluster holding the fitted tracklet with the smallest `track_id`. A and
   B are consistent within a run only; naming them after clubs (from `source.json` kits)
   is later work.

**Contract: `tracklet_teams`**, one row per tracklet of `tracklets`, keyed by `track_id` (since
section 5.18 by `track_id` and `first_frame`: one row per part of a cut tracklet),
like `shots` a table of entities with frame ranges, not of frames:

| Column | Content |
|---|---|
| `run_id`, `shot_id`, `track_id`, `first_frame`, `last_frame` | the tracklet |
| `team` | A, B, referee, unknown (`schema.TEAMS`) |
| `role` | player, goalkeeper, referee, unknown: the stage's role; `tracklets.role` keeps the detector vote |
| `team_conf_raw` | the margin, null when the tracklet has no feature |
| `reason` | kit, referee_class, referee_kit, keeper_side, few_crops, low_margin, outlier, no_fit |
| `n_crops`, `fitted` | usable crops used; in the fit set or not |

Rules: exactly one row per tracklet; team referee exactly when role referee; team unknown
exactly when the reason is few_crops, low_margin, outlier or no_fit. The assembly stage
(1.7) joins it on `track_id` for `tracks.team` and `team_conf_raw`, links tracklets only
within a team or with unknown, and may give keepers a team from calibrated positions.
Contract v1 amended without a version bump: no table of this name has been written.

**Benchmark: one run per GSR game.** GSR valid clips have no cuts (section 5.2), so a clip
alone cannot test consistency across cuts. Each game's clips, in match time order, form
one pseudo-run and each clip is one shot: game 2 has 18 clips, game 3 has 21, game 5 has
19, 9 to 10.5 min each, the length of the v0.2 segment. The cut between two clips is
harder than a broadcast cut (minutes apart, both halves), so consistency is tested
strictly.

Team identity across clips. GSR's `left` and `right` name the side a team defends in a
clip, not the team. The half rule (sides swap at half-time) fails at least once: SNGS-092
(game 5, second half) is labelled the other way round from SNGS-091 and the rest of that
half; the kits on a frame confirm it. Identity is therefore taken per clip from the GSR
field-player boxes themselves: per game, each clip's two sides are oriented to two kit
groups by their median torso Lab colour (two-way choice per clip, the two sides always
different teams), and checked against the half rule. Every clip where the two disagree is
looked at on a frame and decided by eye before any arm is scored, and listed in the
results. Keepers take the identity of their side in that clip; referees have none. This
uses GSR boxes and pixels only, never a prediction.

Inputs: S2 K0 tracklets from the step 1.4 cache (primary; selection is made here). GSR's
own boxes through K0 with GSR roles (reference: no detection or role error). S0 K0 for the
selected configuration only, for step 1.8. Own rows are matched to GSR people per frame
(IoU 0.5, as step 1.4; GSR `other` boxes are ignore regions).

**Arms**, fixed here before any result. Feature arms share the sampler and rules above:

| Arm | Feature, scope | Source |
|---|---|---|
| T0 | torso HSV mean (`team.jersey_hsv`), KMeans k=2, one fit per run | thesis, SoccerTrack step 3d |
| T1 | DINOv2-small torso band, UMAP, KMeans k=2, per run | A1 |
| T2 | grass-masked Lab a by b histogram of the torso band, UMAP, KMeans k=2, per run | H1g variant 2, no model |
| T3 | T1 and T2 side by side, per run (the `pipeline_team_colour` team section) | H1g, incumbent |
| T3s | T3 fitted per shot (shots with at least 6 fit tracklets), each shot's clusters aligned to the run prototypes by the Hungarian method on feature means; smaller shots assigned by the run prototypes | scope arm |

Grid per feature arm (16 points, leave one game out; the first point is H1g as built):
`n_min` 1, 3 times `m_min` 0, 0.05, 0.10, 0.20 times occlusion filter off, on.

Rule arms on the selected feature arm: R0 (referee from the detector only) and R1
(referee kit). Keepers: G0, outliers keep their nearest team; G1, outliers get team and
role unknown, `q` 0.95 or 0.99 by LOGO; G2, G1 then an image side vote: in each frame of
the outlier, the team whose field players' median foot x lies nearer the outlier's foot x
gets the vote (frames with at least 3 players of each team); the majority team if it has
at least 70% of the votes, else unknown, and role goalkeeper. G2p (oracle, reference only):
G2 on GSR pitch x, the bound for a rule the assembly stage could apply after calibration.

Diagnostic for step 1.7 (reference, nothing selected): K1t, step 1.4's K1 image linking
with the selected teams kept apart (unknown links to either), scored with section 5.2's
metrics next to K0, K1 and the K3 oracle. It tells 1.7 how much of K3's gain real teams
deliver.

**Metrics**, pooled and per game. One A/B mapping per run (the better of the two) for all
run metrics; a mapping per shot only for purity.

- Field-player rows (own rows matched to a GSR player): correct, wrong, unknown and
  referee shares; U = correct - 2 wrong (as section 5.4: a wrong team assigns possession,
  an unknown one leaves it unknown); accuracy on assigned rows; coverage.
- Purity per shot (shots with at least 100 assigned matched rows, mapping per shot): median,
  worst tenth, shots under 0.8 (section 8), lift.
- Consistency across cuts: shots whose own best mapping differs from the run's (flips);
  accuracy with per-shot mappings minus accuracy with the run mapping.
- Temporal: A to B changes per GSR person-minute over consecutive matched rows of one
  person (unknown skipped), within a tracklet (zero by construction, checked) and across
  tracklets. Tracklet impurity ceiling: the share of field-player rows whose GSR team
  differs from their tracklet's majority team, an input property.
- Keeper rows: role goalkeeper; team correct, wrong, unknown. Outlier precision: GSR keeper
  rows over outlier rows.
- Referee rows: labelled referee (recall); labelled A or B (leak). False referee: field-
  player rows labelled referee.
- Rows matched to no GSR person (outside ignore regions) that carry A or B, over all A and
  B rows.
- Unknown reasons; crop decode and embedding seconds per tracklet and per frame; peak RSS.

**Selection rule**, fixed here:

1. Within an arm, per game: the grid point with the highest U on the other two games
   pooled, among points with coverage at least 0.80 there; if none, the highest U. Ties go
   to the earlier point.
2. Feature arms (per run, S2, held-out results): T3 stays unless another arm has pooled U at
   least 2 points higher and higher in at least 2 of 3 games, or is simpler (T0 and T2 run
   no model) and within 1 point pooled and not more than 2 points lower in any game.
   Section 5's runtime rule applies.
3. Scope: the per-shot variant of the selected feature replaces the run fit only with pooled
   U at least 1 point higher, higher in at least 2 of 3 games, and no more flips.
4. R1 is adopted if the referee leak falls by at least half and false referees stay at most
   0.5% of field-player rows.
5. G1 replaces G0 if the keepers' wrong-team share falls by at least 10 points and field-
   player U falls by at most 0.5 points. G2 replaces G1 only if outlier precision is at
   least 0.8 and keeper team accuracy on assigned keeper rows at least 0.9. Otherwise the
   stage writes keepers as role and team unknown, and a keeper rule waits for calibrated
   positions in assembly, judged against G2p.
6. Section 8's targets (purity median at least 0.92, at most 10% of shots under 0.8) are
   reported for the selected configuration as an indication on valid, not as a gate.

If the impurity ceiling shows that per-tracklet labels lose more than 2 points of field-
player accuracy on S2, that is recorded for the tracker choice at step 1.8 (K0b had 13%
fewer cross-team transfers) rather than solved here with a tracklet split rule.

**Real footage.** Venezuela `01542` (three shots: are A and B the same kits on both sides of
each cut; shot 1 is the camera behind the goal) and NPL Victoria `03469` (one shot, fast pan):
contact sheets at 1 s steps with boxes coloured by team and unknown marked. First pass by
Claude, the sheets to the owner. No stream spot labels exist, so no number is claimed there.

**Leakage and the test split.** H1g's recipe (T3, and T2 as runner-up) was chosen in
2026-10 on GSR clips that include valid clips, so both are mildly favoured here. GSR test
was read for team purity by H1 and H1g in 2026-10: at step 1.8 its team numbers are not a
first reading, and the final segment is the unseen check for teams. The test split is not
read in this step. DINOv2's pretraining terms are unverified (registry); research use only.
Three games: per-game spread is reported, no interval.

**Cost.** About 4,500 S2 tracklets and 2,900 GSR-box tracklets, at most 16 crops each:
about 120,000 crops from about 25,000 decoded frames, on CPU, once (cached). Expected well
under an hour; measured and reported. The engine stage itself decodes only sampled frames.

**Tests.** Sampler (spacing, size and occlusion flags), margin and unknown rules, A and B
naming, referee and keeper rules, per-shot alignment, the `tracklet_teams` contract rules,
a synthetic two-kit video through the engine runner (cache hit and miss, schema), the
identity orientation of GSR clips on a fixture, and the import firewall (no optional
package at import time).

**Owner decisions requested.**

1. Contract: the per-tracklet table `tracklet_teams` above (like `shots`, with a stage
   role next to the detector's), v1 amended without a version bump.
2. Anchoring: one team fit per run over main-camera shots, so A and B hold across cuts by
   construction; a per-shot fit only as arm T3s. A and B are not consistent across runs
   (v0.3).
3. Benchmark: one pseudo-run per GSR game with clips as shots; team identity per clip from
   GSR boxes' kits (the half rule fails on SNGS-092); U = correct - 2 wrong with LOGO, as
   section 5.4.
4. Keepers: with no keeper class, keepers stay unknown unless the image rule G2 clears the
   bar; a calibrated keeper rule moves to assembly, with G2p as its bound now.
5. K1t, team-gated linking, measured here as a reference for step 1.7.

**Owner decisions (2026-12-12).** All five approved as written: the `tracklet_teams`
contract; one fit per run; the per-game pseudo-runs with kit identity and U; keepers
unknown unless G2 clears its bar; K1t as a reference for step 1.7.

**Results.** M5 Pro, CPU for DINOv2, `configs/bench_teams.yaml` at `57cff6c` (clean),
results `outputs/eval/bench_teams__57cff6c5199d.parquet`, card
`outputs/bench_teams/bench.json`.
Wall time 17 min, with S2's and GSR boxes' crop features read from the cache written by a
first attempt (19 min; it stopped on a read-only array bug after writing them, fixed in
`57cff6c`). The feature pass is the cost: on S2, 94 s decoding and 520 s DINOv2 for 2,934
tracklets. Peak RSS 3.2 GiB. Team identity: 57 of 58
clips agree between kit and half rule; SNGS-092 decided by kit, as checked by eye before
scoring. Held-out (leave one game out) results, pooled over the three games; field rows are
own rows matched to a GSR field player:

| Input | Arm | U | Accuracy | Coverage | Purity median | Purity worst tenth | Shots under 0.8 | Flips | Changes per person-min | Keeper wrong | Referee leak | s per tracklet |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S2 | T0 HSV | 0.604 | 0.890 | 0.903 | 0.890 | 0.781 | 15.5% | 0 | 2.56 | 0.352 | 0.042 | 0.032 |
| S2 | T1 DINOv2 | 0.766 | 0.930 | 0.969 | 0.936 | 0.863 | 1.7% | 0 | 2.62 | 0.141 | 0.054 | 0.209 |
| S2 | T2 colour | 0.735 | 0.916 | 0.983 | 0.914 | 0.817 | 8.6% | 0 | 2.54 | 0.449 | 0.054 | 0.033 |
| S2 | **T3** DINOv2 and colour | **0.783** | 0.948 | 0.927 | 0.952 | 0.894 | 1.7% | 0 | 2.23 | 0.137 | 0.041 | 0.210 |
| S2 | T3s per-shot fit | 0.754 | 0.924 | 0.978 | 0.911 | 0.845 | 6.9% | 0 | 2.88 | 0.515 | 0.054 | |
| S2 | R1 referee kit | 0.775 | 0.956 | 0.892 | 0.956 | 0.907 | 0% | 0 | 1.98 | 0.114 | 0.021 | |
| S2 | G1 outliers unknown | 0.783 | 0.948 | 0.927 | 0.952 | 0.894 | 1.7% | 0 | 2.23 | 0.137 | 0.041 | |
| S2 | G2 side vote | 0.783 | 0.948 | 0.927 | 0.952 | 0.895 | 1.7% | 0 | 2.25 | 0.144 | 0.041 | |
| S2 | G2p oracle side | 0.783 | 0.948 | 0.927 | 0.952 | 0.894 | 1.7% | 0 | 2.25 | 0.152 | 0.041 | |
| GSR boxes | T0 | 0.820 | 0.949 | 0.967 | 0.958 | 0.821 | 8.6% | 0 | 0.92 | 0.376 | 0.001 | 0.026 |
| GSR boxes | T1 | 0.971 | 0.991 | 0.999 | 0.990 | 0.946 | 0% | 0 | 1.05 | 0.237 | 0.001 | 0.176 |
| GSR boxes | T2 | 0.970 | 0.990 | 0.999 | 0.987 | 0.946 | 0% | 0 | 1.12 | 0.243 | 0.001 | 0.027 |
| GSR boxes | T3 (= final) | 0.972 | 0.991 | 0.999 | 0.981 | 0.945 | 0% | 0 | 1.09 | 0.411 | 0.001 | 0.177 |
| S0 | final | 0.779 | 0.930 | 0.986 | 0.934 | 0.866 | 0% | 0 | 4.59 | 0.148 | 0.082 | 0.184 |

Selected configuration (S2, final) per game, games 2, 3 and 5:

| Metric | Game 2 | Game 3 | Game 5 | Pooled |
|---|---|---|---|---|
| U | 0.781 | 0.771 | 0.800 | 0.783 |
| Accuracy on assigned rows | 0.950 | 0.950 | 0.945 | 0.948 |
| Coverage | 0.919 | 0.907 | 0.957 | 0.927 |
| Purity worst tenth | 0.907 | 0.882 | 0.912 | 0.894 |
| Keeper rows: correct, wrong, unknown | 0.03, 0.00, 0.98 | 0.03, 0.38, 0.59 | 0.43, 0.04, 0.54 | 0.15, 0.14, 0.71 |
| Referee leak | 0.042 | 0.022 | 0.062 | 0.041 |

Other measures of the selected configuration on S2: referee recall 0.946, false referee
0.3% of field rows, unknown 7.0% of field rows (reason low margin 7.0%, few crops 0.01%),
A or B rows matched to no GSR person 5.6%, team changes within a tracklet 0 (by
construction, checked), tracklet impurity ceiling 7.0% of field rows (GSR boxes 0.8%, S0
6.4%). Tracklets: 2,421 kit, 237 referee class, 224 low margin, 52 few crops.

**Selection, by the rule fixed above.**

1. Within each arm, LOGO picks `m_min` 0.2 with the occlusion filter off in every game
   (`n_min` 1 in game 2, 3 in games 3 and 5; the two give the same U to the third
   decimal). On all of valid (the 5.4 rule applied in sample) points 6 and 14 tie at
   U 0.7832, coverage 0.927; the earlier point, `n_min` 1, goes into the engine configs.
2. Feature: **T3 stays**. No arm beats it by 2 points (T1 is 1.7 lower; T2 4.8 lower,
   T0 17.9 lower); neither simpler arm is within 1 point; the runtime rule finds no arm
   at half T3's cost within 2 points (T2 costs 0.16 times as much but is 4.8 points lower).
3. Scope: **one fit per run**. T3s is 2.9 points lower and lower in all three games.
4. R1: **not adopted**. It lowers the referee leak from 0.041 to 0.021 (a 47% cut against
   50%), labels 6.4% of field rows referee (14.4% in game 3) against the 0.5% bar, and
   takes 59% of keeper rows to referee.
5. Keepers: **G0** (outliers keep their nearest team). G1 does not lower the keepers'
   wrong share (0.137 to 0.137) because the outlier test misses the keepers that go
   wrong: at `q` 0.95 its precision is 0.57. G2 is not reached (it needs G1); measured
   anyway, its outliers at `q` 0.99 are keepers 96% of the time but cover only a quarter
   of the 24,646 matched keeper rows, and keeper accuracy on all assigned keeper rows is
   0.70 against 0.9.
6. Section 8's targets on S2 (indication, not a gate): purity median 0.952 (target 0.92),
   shots under 0.8: 1 of 58 (1.7%, target at most 10%).

**K1t, the reference for step 1.7** (S2, pooled, same linking grid as section 5.2):

| Arm | HOTA | AssA | IDF1 | Re-entry switches per min | Cross-team transfers | Re-entry recovery | Own ids per person | Link precision | Cross-team links |
|---|---|---|---|---|---|---|---|---|---|
| K0 | 0.556 | 0.454 | 0.671 | 1.84 | 1,338 | 0.01 | 2.95 | | |
| K1 | 0.558 | 0.459 | 0.711 | 1.15 | 1,863 | 0.38 | 2.59 | 0.29 | 527 of 1,370 |
| K1t (predicted teams) | 0.575 | 0.486 | 0.733 | 1.01 | 1,573 | 0.46 | 2.51 | 0.43 | 141 of 1,278 |
| K3 oracle (section 5.2) | 0.582 | 0.499 | 0.742 | 0.95 | | 0.49 | 2.49 | 0.56 | 0 of 1,161 |

K1t is higher than K0 and K1 in HOTA, AssA and IDF1 in every game, and recovers about 70%
of K3's gain over K1 in HOTA and IDF1. Its 141 cross-team links come from wrong or unknown
team labels (unknown may link to either).

**Findings.**

1. The feature matters much less than the tracklets. On GSR boxes T1, T2 and T3 are within
   0.2 points (U about 0.97); on S2 they spread over 4.8 points and lose 19 points of U
   against GSR boxes. S2 tracklets mix teams (impurity ceiling 7.0%, against 0.8% on GSR
   boxes) and S2 boxes are smaller and cut off. This is above the 2-point line the plan
   fixed, so it is recorded for step 1.8's tracker choice (K0b) and not solved here.
2. One fit per run holds A and B across cuts: no shot in any arm takes the other mapping
   (0 flips of 58), including the cut between halves. Per-shot fits are worse, mainly on
   keepers (wrong share 0.515).
3. The margin rule is the lever: U rises from 0.761 at `m_min` 0 to 0.783 at 0.2 in every
   game, coverage falling from 0.997 to 0.927. 0.2 is the edge of the fixed grid: a higher
   value may be better and was not tried (no tuning after the results).
4. Keepers cannot be handled from kit alone. In game 3 both keepers wear kits nearer the
   other team's in feature space (0.38 to 0.41 of keeper rows wrong under every feature,
   on GSR boxes too; their kits, red and pale grey, are on a crop sheet of game 3 by
   Claude). In games 2 and 5 keepers mostly fall under the margin and stay unknown. As
   decided, keepers wait for calibrated positions in assembly; G2p shows that a side vote
   alone does not reach 0.9 because the keepers the outlier test misses keep their kit
   label, so the assembly rule needs its own keeper test, not this outlier rule.
5. The detector's referee vote is the referee rule (recall 0.946, false referee 0.3%).
   The 4.1% leak is S2's referee class missing referees; a kit rule trades it for false
   referees and keepers labelled referee.
6. S0 confirms the configuration (U 0.779) with more switches inside its tracklets (4.59
   team changes per person-minute) and a weaker referee class (leak 0.082).

**Real footage** (checked by eye by Claude; the sheets are for the owner, at 1 s steps,
A red, B blue, referee yellow, unknown grey, in `outputs/bench_teams/sheets/`, with
the GSR keeper crops of finding 4). Teams stage 28.8 s on Venezuela `01542`
(111 tracklets) and 30.6 s on NPL Victoria `03469` (134 tracklets), CPU, upstream stages
cached.

- Venezuela `01542`: yellow kits are A and orange kits B in all three shots, including the
  camera behind the goal (shot 1) after the first cut and the wide shot after the second;
  the green keeper in shot 1 is B, the orange side's keeper, so correct. 16% of rows are
  unknown (9 low-margin tracklets, mostly small players far from the camera in shot 2);
  the black-kit referee is a referee when S2 calls him one.
- NPL Victoria `03469`: blue kits A, red kits B throughout the fast pan; the referee
  (fluorescent kit) is a referee; no unknown tracklet.
- No stream spot labels exist, so no number is claimed on real footage.

**Recommendation** (provisional, until step 1.8). T3, one fit per run over main-camera
shots, `m_min` 0.2, `n_min` 1, occlusion filter off, referees from the detector only,
no keeper rule in this stage (keepers labelled by kit or unknown). The engine configs
carry it. For step 1.7: link tracklets only within a team or with unknown (K1t), give
keepers a team from calibrated positions with a keeper test of its own, and keep
`team_conf_raw` next to the team so possession can refuse low-margin rows.

**Limitations.**

- All on GSR valid, three games: a development result, not a validation. H1g's recipe was
  chosen on GSR clips that include valid ones, which favours T3 and T2 mildly. Step 1.8's
  test pass is the first independent one for this pipeline; GSR test is not a first
  reading for teams (H1 and H1g read it in 2026-10).
- One label per tracklet: with S2 K0 tracklets, 7.0% of field rows cannot be right.
- Keepers: 14% of keeper rows get the wrong team (38% in game 3) and none gets role
  goalkeeper. Possession must treat a keeper's team as unreliable until assembly.
- A and B are named per run, not after clubs; a run with no main-camera shot (or under 6
  fit tracklets) gets every team unknown (`no_fit`), not tested on real footage.
- The utility weight (2) is a stated preference, as in section 5.4.
- DINOv2's pretraining image terms are unverified (registry): research use only.
- sklearn prints matmul overflow warnings during KMeans on this machine; they also appear
  on clean random data with finite results (numpy 2 with Apple's Accelerate), so they do
  not affect the numbers.

**Deviations from the plan.** None in arms, grid or rule. G2 and G2p were run and reported
even though G1 was not adopted, as the plan's table listed them. The S0 confirmation ran
the final configuration's grid (16 points, LOGO) rather than a single point, as for GSR
boxes. The in-sample choice of `n_min` (rule 1 on all of valid) is the same as section
5.4's practice; the plan did not state it for step 1.6.

### 5.6 Calibration on GSR valid (step 1.7, 2026-12-12)

Status: done 2026-12-12 on `phase1/calibration` (off `refactor/match-intelligence` at
`3969f84`). The proposal was written before any calibration arm was run or scored
(`6c2bdc1`) and approved by the owner the same day (all four decisions at the end of the
proposal); results, selection and real footage follow the decisions.

**State checked before writing (2026-12-12).** PR 221 is merged into
`refactor/match-intelligence` (`3969f84`). The fast suite at `3969f84`: 2,030 passed, 24 skipped
(run without `BFCV_WORKSPACE`). One timing run, not scored: TVCalib at H1's settings on CPU
over 250 frames of SNGS-021 (every third frame) took 176 s, 0.70 s per frame
(segmentation about 150 s, the optimiser 26 s for the one batch); its homographies were
deleted unread. The optimiser's cost is per batch of up to 256 frames, so NC2's 2.9 s per
frame (batches of about 22) overstates the cost of long runs by four.

**What exists, and what it showed.** All on GSR clips with the TVCalib segmenter
`train_59.pt` (registry row `tvcalib_segmenter_train59`, research-only).

| Evidence | Method | Data | Result |
|---|---|---|---|
| H1 (2026-10) | live TVCalib on every frame, 2,000 optimiser steps, CPU | 131 held-out GSR clips, frames 1 to 31 | calibration error median 0.68 m, p90 1.93 m; 8 clips with a median over 2 m; position error 0.83 m, 2.07 m (section 8's basis) |
| H1b, H1d | the TVCalib loss and three scene signals against frames over 2 m and 5 m | H1's frames | the loss finds collapsed fits (77 of 96 frames over 5 m at 1% of good frames lost); the jump between neighbouring frames finds the same 75 without dropping a correct clip; nothing finds a fit that converged to the wrong place (SNGS-089, 10 m off, smooth and plausibly zoomed) |
| H1c | loss guard at 0.024 in the pipeline | H1's clips | not adopted: a dropped frame had nothing in its place, and the guard removed a correct clip (SNGS-074) |
| NC2 | TVCalib key frames every 25 frames, carried forward by Project 2's unmasked motion | 33 GSR set-piece windows, about 21 s each | median 0.72 m, p90 1.73 m, 1.0% of boxes over 5 m; key frame 0.57 m, 1 to 12 frames carried 0.64 m, 13 to 24 frames 0.83 m; carried from one frame without refresh, 8 m off beyond 300 frames |
| Section 5.3 | GSR's oracle homography carried by C0 and C1 | GSR valid | C1 median 0.34 m after 1 s and 0.87 m after 5 s (p90 3.31 m); the oracle's residual, the floor, 0.08 m |
| `lines/` | own line segmenter trained on synthetic renders | | failed (+4.33 m, audit 2026-12-11); not an arm |

Reused: `calibration` (`image_to_pitch`, `parse_tvcalib`, the TVCalib command and run
settings), `touch.camera_motion.carry_homography` and the C1 `camera_motion` table,
`touch.window_calib.key_frames`, H1d's nine-point jump, and `bench_ball`'s GSR loading,
foot points and motion cache. `calibration.py` is shared with the frozen set-piece app: it
gains a function to stage decoded frames; `calibrate` and the goldens do not change.

**What step 1.7 has to solve that the evidence did not.**

1. A whole run. NC2 covered 21 s windows that start at a set piece; a run is 5 to 10 min of
   open play and many shots. Nothing is carried across a cut.
2. A rejected key frame must cost little. In H1c a dropped frame left a hole; with motion,
   the neighbouring key frames can stand in, so a guard can be strict and its false
   rejections cost coverage only where the neighbours are missing too.
3. Drift as it accumulates, from a real seed and from motion alone, against the time
   carried; not the 1 s figure of section 5.3 (owner review, 2026-12-11).
4. Spurious motion at a switch. Under forward carry the homography steps at every key
   frame: a step of 0.5 m in 1/25 s moves every player and the ball by 12.5 m/s on the
   pitch, and possession reads relative speed (`v_rel` 3 m/s, section 6).
5. Valid must mean something. TVCalib returns a finite matrix on every frame (H1), so a
   valid share alone says nothing; it is reported next to the share of valid frames over
   5 m.

**Design (stage `calibrate`, `engine/calibrate.py`, after `motion`).** No new dependency,
model or training.

1. Key frames, per `main_wide` shot: its first frame and every `key_every_s` after it.
   Frames of other shot types get no homography (`source` none, reason
   `not_main_camera`).
2. TVCalib on the key frames: `bfcv.calibration`'s live run at H1's settings (2,000 steps,
   CPU, seed 10), one subprocess per run, batches of 256. Key frames are decoded from the
   video and staged as JPEG (quality 95) in a temporary directory deleted after the run:
   the one exception to "no JPEG frame dumps", because TVCalib reads files. Each fit
   (centred world to image) becomes image pixels to corner-origin pitch metres
   (`image_to_pitch`). Fits are cached per key frame by content key (video fingerprint,
   source frame, TVCalib settings, segmenter SHA-256), so a new interval or guard does not
   refit a frame already done. The segmenter is gated by its registry row and its hash is
   checked before the run; the TVCalib checkout comes from `TVCALIB_DIR` and nothing is
   downloaded.
3. Guards on key frames. A rejected key frame keeps its row, with `key_status` saying why,
   and takes a carried homography like any other frame.
   - `failed`: no matrix, or a non-finite or singular one.
   - `loss_guard`: `loss_ndc_total` over `max_loss` (H1b's 0.024).
   - `consistency_guard`: the key frame's fit against each neighbouring key frame's fit
     carried to it by the motion, as the median distance over H1d's nine image points (25,
     50 and 75% of the width at 60, 75 and 90% of the height) in metres. Rejected when it
     disagrees by more than `max_disagree_m` with every neighbour it can be compared with
     (a neighbour that passed the loss guard, reachable by valid motion). A key frame with
     no such neighbour is not checked.
4. Propagation inside a shot, from accepted key frames, through C1's `camera_motion`:
   - **P0, forward:** the previous accepted key frame carried forward (NC2).
   - **P1, nearest:** the nearer accepted key frame in time, carried forward or backward
     (the inverse motion).
   - **P2, blend:** both neighbours carried to the frame; the nine points' pitch positions
     interpolated linearly in time between them and the homography fitted to the nine
     (least squares); one side only where only one reaches.
   A carry stops where the motion is invalid inside the shot or more than `max_carry_s`
   from its key frame. A frame no carry reaches is invalid (reason `motion_break` or
   `carry_limit`; `no_key_frame` if the shot has no accepted key frame).
5. Pitch: TVCalib's model is a 105 by 68 m pitch; on a pitch of another size the metres are
   scaled to it. `source.json` records the assumption; not corrected in v0.2.

**Contract: `calibration`**, one row per processed frame (section 4's columns, amended):

| Column | Content |
|---|---|
| frame columns | as every table |
| `h00` to `h22` | image pixels to pitch metres, corner origin; null when invalid |
| `source` | keyframe (an accepted key frame's own fit), propagated, none |
| `valid`, `reason` | reason ok, not_main_camera, no_key_frame, motion_break, carry_limit |
| `key_frame`, `carry_s` | new: the accepted key frame the homography comes from (the nearer one under P2) and the seconds from it |
| `key_status` | new: on key frame rows accepted, failed, loss_guard, consistency_guard; null elsewhere |
| `loss` | TVCalib's `loss_ndc_total` on key frame rows |
| `jump_m` | the median distance over the nine points between this frame's homography and the previous frame's carried to it by the motion; null on a shot's first frame and next to an invalid frame. Zero under P0 and P1 except at a switch: the spurious step possession would read as speed |

Rules: the homography is set exactly when valid; reason ok exactly when valid; `key_frame`
and `carry_s` set exactly when valid, the key frame in the row's shot; source keyframe
exactly when `carry_s` is 0 and `key_frame` is the row's frame; `key_status` set exactly
on key frame rows. Contract v1 amended without a version bump: no `calibration` table has
been written.

**Benchmark** (`engine/bench_calibration.py`, `configs/bench_calibration.yaml`). GSR valid:
58 clips, 3 games, 43,500 frames; each clip is one main-camera shot (GSR valid has no cuts,
section 5.2).

- TVCalib once, cached: every fifth frame of every clip (frames 1, 6, 11 and so on; 8,700
  frames, about 1.7 h on CPU), which holds the key frames of every interval in the grid;
  and every frame of six clips, the earliest of each half of each game by match time
  (SNGS-021, 029, 039, 049, 078, 086; 4,500 frames, about 0.9 h), for arm F below. GSR's
  JPEG frames are staged as they are.
- Motion: C1 on GSR valid from the step 1.5 cache (`outputs/bench_ball/motion`), the
  engine stage's code and settings.
- The stage's own functions (key frames, guards, propagation) run on these; no TVCalib
  call inside the grid.

Error. For each GSR person (player, goalkeeper, referee) with a pitch position: the bottom
middle of its image box projected by the frame's homography, against its `bbox_pitch`
bottom middle at the corner origin, in metres. Frame error: the median over its people. A
frame is judged with at least 4 such people (42,675 of the 43,500 frames). A valid judged
frame is good up to 2 m (H1b's line), wrong from 2 to 5 m, failed over 5 m. GSR's pitch
positions come from GSR's own calibration of each frame, so the error is agreement with
GSR's annotation, as in every earlier number; the oracle's residual (0.08 m) is the floor.

**Arms**, fixed here before any result:

| Arm | Key frames | Propagation | Role |
|---|---|---|---|
| P0 | every `key_every_s` | forward (NC2) | incumbent |
| P1 | same | nearest, forward or backward | candidate |
| P2 | same | blend of both neighbours | candidate |
| F | every frame, six clips | none; the consistency guard against the previous and next frame | reference: what motion adds over fitting every frame |
| D-oracle | GSR's oracle homography as seed, every 5 s | forward and backward without refresh, to the clip's ends | reference: drift from motion alone |
| D-tvcalib | an accepted TVCalib fit as seed, every 5 s | same | reference: drift from a real seed |

Grid per propagation arm, LOGO over the three games: `key_every_s` 0.2, 0.4, 1, 2 times
`max_loss` off, 0.024 times `max_disagree_m` off, 1, 2, 4 times `max_carry_s` 1, 2, 5 (96
points). The first point is NC2 as built: 1 s, no guard, carry up to 1 s.

**Metrics**, pooled and per game.

- Position error over all GSR people on valid frames: median, p90, p99; shares over 2 m
  and 5 m.
- Frames: valid coverage of all frames and of judged frames; good, wrong and failed shares
  of judged frames; failed among valid judged frames (section 8: at most 2%);
  U_cal = good - 2 (wrong + failed), over judged frames (as sections 5.4 and 5.5: a wrong
  position misleads possession, a missing one leaves it unknown).
- Guards: key frames by status; the share of wrong and failed key frames rejected; the
  share of rejected key frames whose own fit is good (the cost).
- Drift (D arms, and the selected arm by its own `carry_s`): error by time carried, 0, up to
  0.2, 0.2 to 0.5, 0.5 to 1, 1 to 2, 2 to 5, 5 to 10 and 10 to 30 s: median, p90, p99,
  share over 2 m.
- Smoothness: `jump_m` median, p95 and p99, and the share of frames over 0.2 m (5 m/s at
  25 fps).
- Per clip: median frame error, clips over 2 m by name, clips under 85% coverage.
- Cost: TVCalib seconds per key frame and minutes per 10 min of video at each interval;
  propagation ms per frame.

**Selection rule**, fixed here:

1. Within an arm and interval, per game: the grid point with the highest U_cal on the other
   two games pooled; ties go to the earlier point.
2. Interval, per propagation arm: the highest pooled U_cal, unless it costs more than twice
   the TVCalib time of a longer interval that is less than 2 points lower (section 5's
   runtime rule); then the cheaper.
3. Propagation: P0 stays unless P1 or P2 has pooled U_cal at least 1 point higher and
   higher in 2 of 3 games. Then, if the selected arm is not P2, P2 replaces it when its
   pooled U_cal is at most 0.5 points lower and its `jump_m` p99 lower: it has no step at
   a switch, which speed needs.
4. Section 8's calibration targets are reported for the selected configuration as an
   indication on valid, not as a gate.
5. F is a reference only: TVCalib on every frame costs about 17.5 min per minute of video,
   outside section 8's runtime budget.

**Real footage.** Venezuela `01542` (three shots: no carry across either cut; shot 1 is the
camera behind the goal, where TVCalib's fit should be rejected or wrong, and which one is
reported) and NPL Victoria `03469` (one shot, 60 fps AV1, the fast pan at frames 395 to
430). Contact sheets at 1 s steps with the pitch lines drawn by each frame's homography, and
a strip over the fast pan; valid share, key frames by status, `jump_m`. First pass by
Claude, the sheets to the owner. No ground truth exists there, so no error is claimed.

**Leakage and the test split.** TVCalib's segmenter was trained on SoccerNet-Calibration,
whose images come from SoccerNet games that may include GSR valid's: optimistic. The loss
threshold 0.024 was set on H1's frames 1 to 31 of GSR clips of every split, valid
included: mildly favoured. C1 was chosen on GSR valid (section 5.3). The test split is not
read in this step; step 1.8 reads GSR test once. Three games: per-game spread, no interval.

**Cost.** TVCalib for the benchmark about 2.6 h on CPU, once (under `caffeinate`); the grid
minutes. In the engine, 1 s key frames on 10 min of video are 600 fits, about 7 min.
Effort M.

**Tests.** Key frames per `main_wide` shot, never across a cut; forward and backward carry
recover a known homography on a synthetic pan and zoom; P2 equals the key frame's fit at
its key frame and moves without a step between key frames; each guard on constructed fits;
carry limit and motion break; the `calibration` contract rules; the TVCalib adapter with a
fake `run` (staging, batches, parsing, the work directory removed); key frame cache hit and
miss; the registry gate for the segmenter; the import firewall (TVCalib only as a
subprocess); the GSR error on a fixture. Set-piece goldens and the touch tests stay green.

**Not in step 1.7.** The assembly stage (decision 1 below); new calibration models or a
trained segmenter (section 10); lens distortion; pitch sizes other than 105 by 68; finding
a fit that converged to the wrong place (H1d: not found from the clip alone); ball height.

**Owner decisions requested.**

1. Scope: step 1.7 is the calibration stage and its benchmark only. The assembly stage
   (`tracks` and `ball`: pitch positions, speed, ground assumption, K1t linking within a
   team, a keeper rule from calibrated positions) becomes step 1.7a, proposed after 1.7's
   results because it reads the calibration chosen here. Section 4 now names assembly as
   step 1.7. Recommended: split.
2. Contract: `calibration` gains `key_frame`, `carry_s` and `key_status`, with the reason
   list above; shots other than `main_wide` get no homography. v1 amended without a version
   bump.
3. Benchmark: TVCalib on every fifth GSR valid frame plus every frame of six clips (about
   2.6 h); error against GSR's pitch positions; U_cal with the 2 m line and weight 2, LOGO.
   The loss and consistency guards are grid options here, not ruled out by H1c, because a
   rejected key frame is now replaced by a carry.
4. Smoothness: P2 preferred at up to 0.5 points lower U_cal when its `jump_m` p99 is lower.

**Owner decisions (2026-12-12).** All four approved as written: assembly split into step
1.7a; the contract amendment (`key_frame`, `carry_s`, `key_status`, the reason list, no
homography outside `main_wide`); the benchmark (every fifth GSR valid frame plus every
frame of six clips, U_cal, LOGO, both guards as grid options); P2 preferred within 0.5
points when its `jump_m` p99 is lower.

**Results.** M5 Pro, CPU, `configs/bench_calibration.yaml` at `38848a5` (clean), results
`outputs/eval/bench_calibration__38848a5c7898.parquet`, card
`outputs/bench_calibration/bench.json`. TVCalib fits: 64 calls (58 clips every fifth
frame, 6 clips every frame; 13,200 frames), three side by side, about 77 min wall;
1.16 s per frame per call side by side (0.70 s alone, the timing run above). Scoring the
96-point grid of three arms on 43,500 frames: 13 s; the whole scoring run 41 s, peak RSS
2.6 GiB. 42,675 frames judged (at least 4 GSR people with a position).

Held-out (leave one game out) U_cal, pooled, by arm and interval:

| Arm | 0.2 s | 0.4 s | 1 s | 2 s |
|---|---|---|---|---|
| P0 forward | 0.873 | 0.873 | 0.873 | 0.859 |
| P1 nearest | 0.872 | 0.875 | 0.863 | 0.863 |
| P2 blend | 0.874 | **0.878** | 0.873 | 0.869 |

The three arms at their selected interval and NC2 as built (P0, 1 s, no guard, carry up
to 1 s; in sample, the grid's first point):

| Arm | U_cal | Coverage | Good | Wrong | Failed | Error median | p90 | p99 | Rows over 2 m | Rows over 5 m | `jump_m` p99 | Frames over 0.2 m jump | TVCalib min per 10 min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NC2 as built | 0.843 | 1.000 | | | | | | | | | | | 7 |
| P0, 1 s | 0.873 | 0.999 | 0.957 | 0.037 | 0.005 | 0.65 m | 1.59 m | 4.34 m | 6.0% | 0.72% | 0.62 m | 3.1% | 7 |
| P1, 2 s | 0.863 | 1.000 | 0.954 | 0.040 | 0.005 | 0.65 m | 1.63 m | 4.31 m | 6.3% | 0.68% | 0.46 m | 1.6% | 3.5 |
| **P2, 1 s** | **0.873** | 1.000 | 0.958 | 0.038 | 0.004 | 0.61 m | 1.52 m | 4.20 m | 5.6% | 0.63% | **0.10 m** | 0.3% | 7 |

(TVCalib minutes use 0.70 s per fit alone; the card's `tvcalib_min_per_10min` uses the
side-by-side 1.16 s and reads 11.6 at 1 s.)

Selected configuration (P2, 1 s) per game, games 2, 3 and 5:

| Metric | Game 2 | Game 3 | Game 5 | Pooled |
|---|---|---|---|---|
| U_cal | 0.802 | 0.900 | 0.908 | 0.873 |
| Good, wrong, failed (judged frames) | 0.934, 0.063, 0.003 | 0.967, 0.031, 0.002 | 0.969, 0.023, 0.008 | 0.958, 0.038, 0.004 |
| Error median, p90 | 0.71 m, 1.97 m | 0.61 m, 1.36 m | 0.56 m, 1.40 m | 0.61 m, 1.52 m |
| `jump_m` p99 | 0.15 m | 0.07 m | 0.08 m | 0.10 m |
| Key frames rejected: loss, consistency | 1.5%, 0% | 1.9%, 0% | 1.8%, 1.1% | 1.7%, 0.3% |

Guards, selected configuration: 1,740 key frames; none failed (TVCalib returned a finite
matrix on every frame, as in H1); 5.0% of key frames have an own fit over 2 m; the guards
reject 22% of those, and 41% of the key frames they reject were good.

Drift, pooled (row errors by time carried without refresh, both directions; seeds every
5 s; D-tvcalib seeds only from fits within the loss guard):

| Time carried | 0 | to 0.2 s | 0.2 to 0.5 | 0.5 to 1 | 1 to 2 | 2 to 5 | 5 to 10 | 10 to 30 |
|---|---|---|---|---|---|---|---|---|
| D-oracle median | 0.10 m | 0.13 | 0.21 | 0.30 | 0.43 | 0.69 | 1.25 | 2.55 |
| D-oracle p90 | 0.29 m | 0.42 | 0.67 | 1.00 | 1.43 | 2.61 | 5.78 | 14.8 |
| D-oracle over 2 m | 0.5% | 0.6% | 1.2% | 2.5% | 5.3% | 15.1% | 33.2% | 58.1% |
| D-tvcalib median | 0.66 m | 0.64 | 0.65 | 0.68 | 0.74 | 0.95 | 1.40 | 2.51 |
| D-tvcalib p90 | 1.62 m | 1.57 | 1.62 | 1.70 | 1.90 | 2.89 | 5.64 | 15.6 |
| D-tvcalib over 2 m | 6.3% | 5.9% | 6.6% | 7.1% | 9.0% | 18.5% | 35.4% | 58.3% |

Under the selected configuration 97% of valid frames are carried at most 0.5 s (blend's
nearer key frame), 0.4% over 1 s; error by carry is flat up to 2 s (median 0.61 to 0.66 m).

Arm F against the selected configuration on the same six clips (4,500 frames, F's guards
by LOGO: loss 0.024 and consistency 2 m in every game):

| | U_cal | Coverage | Good | Wrong | Error median, p90 | `jump_m` median, p99 |
|---|---|---|---|---|---|---|
| F, TVCalib every frame | 0.829 | 0.984 | 0.933 | 0.052 | 0.63 m, 1.71 m | 0.28 m, 1.82 m |
| P2, 1 s | 0.854 | 1.000 | 0.952 | 0.049 | 0.64 m, 1.64 m | 0.02 m, 0.19 m |

Per clip (selected configuration): no clip has a median frame error over 2 m and none is
under 85% coverage. Five clips have U_cal under 0.5: SNGS-023 (-0.17, median 1.07 m),
051 (0.28), 091 (0.35), 089 (0.36; H1d's fit converged to the wrong place) and 028 (0.45).

**Selection, by the rule fixed above.**

1. LOGO picks loss guard 0.024 and carry up to 5 s at every interval of every arm; the
   consistency guard at 2 m in games 3 and 5 (1 s) and none in game 2. On all of valid,
   P2 at 1 s: loss 0.024, consistency 2 m, carry 5 s (U_cal 0.874 in sample); the engine
   configs carry it. The consistency guard adds 0.08 points in sample over no guard
   (0.8742 against 0.8734): a negligible gain (see the real footage).
2. Interval: P2's best is 0.4 s (0.878); 1 s is 2.5 times cheaper and 0.5 points lower,
   so **1 s**. The same rule gives P0 1 s and P1 2 s.
3. Propagation: neither P1 nor P2 is 1 point above P0 (P2 -0.01, P1 -1.0), so P0 stays;
   then P2 is within 0.5 points (0.01 lower) with `jump_m` p99 0.10 m against 0.62 m, so
   **P2 replaces it**.
4. Section 8's calibration targets on valid (indication, not a gate): position error
   median 0.61 m (target at most 1.0), p90 1.52 m (2.5), valid coverage 100% of
   main-camera frames (85%), over 5 m among valid judged frames 0.4% (2%). All met on
   valid, with the leakage below.
5. F is a reference only.

**Findings.**

1. The error is TVCalib's own, not the propagation's. D-tvcalib's error barely moves in the
   first 2 s (median 0.66 to 0.74 m) and the selected arm's error by carry is flat; the
   oracle seed shows what motion alone adds (0.30 m median after 1 s, 0.69 m after 5 s).
   Shorter intervals buy little (0.4 s +0.5 points at 2.5 times the cost).
2. Fitting every frame is worse, not better: F is 2.5 points lower than P2 at 1 s on the
   same clips and jitters (`jump_m` median 0.28 m, 7 m/s of spurious speed at 25 fps).
   Motion between key frames smooths TVCalib's frame-to-frame noise.
3. Blend removes the switch step: `jump_m` p99 0.10 m against 0.62 m forward, frames over
   0.2 m 0.3% against 3.1%, at the same U_cal. Possession reads speed, so this is the
   reason P2 is selected.
4. The guards are weak on GSR. The loss guard rejects 1.7% of key frames, the consistency
   guard 0.3%; together they catch 22% of key frames over 2 m and 41% of what they reject
   was good. Most wrong fits are plausible and smooth (H1d): nothing in the clip finds them.
5. Game 2 is the weak game (U_cal 0.80, 6.3% of frames wrong); five clips carry most of
   the wrong frames. Long carries are safe up to about 2 s and not beyond: D-oracle's share
   over 2 m reaches 15% at 2 to 5 s and a third at 5 to 10 s.

**Real footage** (checked by eye by Claude, full-size frames included; the sheets are for
the owner: pitch lines drawn by each frame's homography, yellow on a key frame's own fit,
magenta when propagated, at 1 s steps and over a strip, in
`outputs/bench_calibration/sheets/`, with the two scratch scripts that drew them).
Calibration stage 78.5 s on Venezuela `01542` and 77.1 s on NPL Victoria `03469` (62 and
60 key frames, CPU, upstream stages cached), peak RSS 2.4 GiB.

- Venezuela `01542`: shots 0 and 2 valid (1,440 of 1,500 frames). Shot 1, the camera
  behind the goal (typed `main_wide` by the shots stage), has all three key frames over the
  loss guard (0.14 to 0.17), so it is invalid (`no_key_frame`): rejected, not wrong. The
  lines sit on the pitch markings through shot 2 up to frame 1438. **Then a failure:**
  during a fast pan and zoom at the end of the window, key frames 1463 and 1488 are
  rejected by the consistency guard although their own fits are right (drawn on the frames),
  because the motion that carries 1438 to them is wrong while flagged valid: the carried
  homography is 7.8 m off the own fit at 1463 and 17.1 m at 1488. The stage then carries
  1438 forward for 2.5 s, and the last 62 frames are wrong by several metres to over 10 m.
  The guard took the motion's side against two correct fits.
- NPL Victoria `03469`: frames 1 to 726 valid (48%), none after. Up to frame 601 the lines
  sit on the markings; key frame 276 is rejected by consistency and the propagated
  homography there fits the markings better than its own fit (2.3 m apart). Frame 601 is
  the last accepted key frame: frames 602 to 726 are carried from it for up to 5 s and
  drift visibly off the markings by 4 to 5 s (a few metres, by eye). After it the camera
  is mostly close on midfield with few lines; of the 60 key frames 26 fail the loss guard
  and 14 fail consistency. The 14 have low losses (0.002 to 0.02) but their own
  fits are collapsed or off the image (drawn for 1001, 1026, 1076, 1101, 1351, 1376,
  1401): the consistency guard caught fits the loss guard passed. Over the fast pan
  (frames 395 to 430) the lines follow the markings; key frames 401 and 426 are accepted,
  and blend spreads their disagreement through the motion as 0.34 to 0.52 m per frame
  (alternating with the 60 to 25 fps frame spacing): 9 to 13 m/s of spurious speed for
  1 s; `jump_m` over 0.2 m on 4.8% of the window's frames against 0.3% on GSR.
- No ground truth exists for either window, so no error is claimed.

**Recommendation** (provisional, until step 1.8). P2 blend, key frames every 1 s per
main-camera shot, loss guard 0.024, consistency guard 2 m, carry up to 5 s; the engine
configs carry it. Two open findings for the owner, not changed here (no tuning after the
results):

1. The consistency guard. On GSR it is worth 0.08 points; on NPL Victoria it removes
   collapsed low-loss fits the loss guard passes; on Venezuela it rejected two correct key
   frames because the motion was wrong. Keeping it is the rule's choice. A fix is a motion
   check, not a guard change: when two key frames that both pass the loss guard disagree
   through the motion, the motion between them is suspect too (step 1.8, with section
   5.3's finding on C1's p90 after 5 s).
2. Carry length. `max_carry_s` 5 s was picked at the grid's edge; on GSR, D-oracle's share
   over 2 m is 15% at 2 to 5 s. With 1 s key frames almost nothing is carried beyond 1 s
   on GSR, but on real footage with rejected key frames the stage carries up to 5 s (as on
   Venezuela, and on NPL Victoria after its last accepted key frame, where the lines are
   visibly off by 4 to 5 s). A 2 s limit would turn those frames invalid instead of wrong;
   on GSR (P2, 1 s, both guards, in sample) 2 s gives U_cal 0.872 and coverage 0.997
   against 0.874 and 1.000 at 5 s, because almost nothing is carried that far there.

**Limitations.**

- All on GSR valid, three games: a development result. The segmenter was trained on
  SoccerNet-Calibration, whose images may include GSR valid's games, and the loss guard
  was set on H1's GSR frames of every split: both optimistic. GSR clips are broadcast main
  camera, 30 s, no cuts and mostly wide; the NPL window shows that close midfield views
  fail far more often (52% invalid).
- GSR's pitch positions come from GSR's own calibration, so the error is agreement with
  GSR's annotation (floor 0.08 m, the oracle's residual).
- C1 motion was chosen on GSR valid (section 5.3) and is flagged valid where it is wrong
  (Venezuela's last 2.5 s); the drift arms show the error it adds when it is right.
- TVCalib is CPU-only here and unseeded in its line sampling: two runs on the same frame
  can differ slightly; fits are cached, so the benchmark's numbers are reproducible from
  the cache, not from a fresh TVCalib run.
- Lens distortion, pitch sizes other than 105 by 68 m and ball height are not handled.

**Deviations from the plan.** (1) D-tvcalib seeds only from fits within the loss guard
(0.024), the plan's "an accepted TVCalib fit"; the module first took any finite fit and
was changed before the scoring run (`38848a5`). (2) The consistency guard needs at least
two comparable neighbours before it can reject (the plan said "a key frame with no such
neighbour is not checked"): with one neighbour, which of the two is wrong cannot be told.
(3) The real-footage sheets were drawn by scratch scripts kept with the outputs, not by
committed code, as in sections 5.3 to 5.5. No deviation in arms, grid or rule.

**Owner decisions on the open findings (2026-12-12).**

1. The consistency guard stays (2 m). The motion check that would have saved Venezuela's
   two correct key frames is step 1.8's, with section 5.3's C1 finding.
2. `max_carry_s` is 2 s, not 5 s, in both engine configs: a frame more than 2 s from an
   accepted key frame is invalid (`carry_limit`) rather than drifting. This is a choice
   against the rule's in-sample pick, made on the drift table and the real footage, not a
   new benchmark run. From the same grid (`38848a5`, P2, 1 s, loss 0.024, consistency
   2 m, in sample): carry 2 s U_cal 0.872, coverage 0.997; carry 5 s 0.874, 1.000.

Effect on the real footage (calibration stage re-run from the cached TVCalib fits, 0.1 s
each; no new fits):

- NPL Victoria `03469`: frames 652 to 726, carried 2 to 5 s from key frame 601 and
  visibly off the markings, are now `carry_limit`. Valid 651 of 1,500 frames (43%), was
  726 (48%). Nothing before frame 652 changed.
- Venezuela `01542`: only frames 1489 to 1500 become `carry_limit` (valid 1,428, was
  1,440). Frames 1439 to 1488, carried up to 2 s from 1438 through the wrong motion, stay
  valid and wrong: the carry limit does not fix a motion failure, and the guard is kept,
  so that failure remains open for step 1.8.

### 5.7 Assembly on GSR valid (step 1.7a, 2026-12-12)

Status: proposal on `phase1/assembly` (off `refactor/match-intelligence` at `682bb23`),
written before any assembly arm was built or scored (`105b3ef`), approved by the owner the
same day (all five decisions at the end), implemented and benchmarked 2026-12-13
(results and open findings at the end); owner decisions on the open findings 2026-12-13.

**State checked before writing (2026-12-12).** PR 224 (step 1.7 re-landed after the
revert in PR 223, carry 2 s, consistency guard kept) is merged (`682bb23`). The fast suite
at `682bb23`: 2,080 passed, 24 skipped (run without `BFCV_WORKSPACE`). The caches the
benchmark below reads are on disk: S2 detections and K0 tracklets on every GSR valid
frame (`outputs/bench_tracking`), the teams stage's crop features
(`outputs/bench_teams/features`), TVCalib fits on every fifth frame
(`outputs/bench_calibration/fits`) and C1 motion (`outputs/bench_ball/motion`). GSR valid
labels a pitch position for people and the ball (the bottom middle of the box through
GSR's own calibration, so the ball's is a ground projection too), the roles player,
goalkeeper, referee and ball, and the side, left or right. It has no ball height.

**What the earlier steps hand over.**

| From | Table | Known weakness |
|---|---|---|
| 1.4 | `tracklets`: K0 ByteTrack per shot, ids reset at cuts | S2: 5.96 in-view switches and 2.85 cross-team transfers per person-minute; a fast pan breaks most ids at once |
| 1.5a | `ball_image`: B1a in pixels, no position without a box | 12.1% of positions off the ball on GSR; about 61% of positions on frames without a GSR ball are wrong objects |
| 1.6 | `tracklet_teams`: T3, one fit per run, `m_min` 0.2, G0 keepers | 7% of field rows sit in tracklets whose majority is the other team; keepers 14% wrong (game 3: 38%), none with role goalkeeper |
| 1.7 | `calibration`: P2 blend, 1 s key frames, loss 0.024, consistency 2 m, carry 2 s | error median 0.61 m, p90 1.52 m on GSR; Venezuela frames 1439 to 1488 wrong through a motion failure (step 1.8) |
| 5.5 | K1t, team-gated image linking (reference) | IDF1 0.733 against K0's 0.671, but cross-team transfers 1,573 against K0's 1,338 (+18%) |

**What step 1.7a has to solve.**

1. Pitch metres for every person and the ball where the calibration is valid, null
   elsewhere (section 4).
2. Velocity as a vector, not only a speed: possession compares the ball's motion with the
   player's (`v_rel`, section 6), so both tables need `vx` and `vy`.
3. Short gaps: a player hidden behind another for 0.3 s should not lose control of the
   ball for want of a row.
4. Keepers: S2 has no keeper class and kit fails in game 3 (section 5.5, finding 4).
5. The ground assumption: a ball in the air projects beyond its true position, and
   nothing in our data measures ball height.
6. Whether to link at all. Possession in v0.2 reads each row's team and one controller
   per frame; no v0.2 output reads identity across tracklets, which is what IDF1 scores.
   Linking can give possession a team for an unknown tracklet; it costs cross-team
   transfers, and K1t raised them by 18% over no linking. Section 5.5 recommended
   linking within a team (K1t) before that cost was set against what v0.2 consumes. Here
   linking is an arm that has to earn its place on possession's lines, not on IDF1
   (decision 2).

**Design (stage `assemble`, `engine/assemble.py`, after `calibrate`).** It reads
`frames`, `shots`, `tracklets`, `tracklet_teams`, `ball_image`, `camera_motion` and
`calibration`, and runs no model (section 5.2, owner decision 1). No new dependency.
Nothing is carried across a cut; `match_track_id` stays null in v0.2. `tracklets` and
`velocity` are shared with the frozen set-piece app and are used unchanged.

1. People. Each observed row's foot point (box bottom middle, as GSR) through its frame's
   homography; metres null and `calib_valid` false where the calibration is invalid.
2. Linking (arms below), within a shot only, by `tracklets.associate`: one assignment,
   tracklets of known, different teams never linked, a chain that would join two teams
   through unknown tracklets cut at its dearest link. A track takes the `track_id` of its
   first tracklet. A row's team is its own tracklet's; with `inherit` on, an unknown
   tracklet whose linked tracklets all have one team takes that team (`team_reason`
   linked). Linking never changes a known label.
3. Gap fill. Inside a track, between two observed rows at most `gap_fill_max_s` apart and
   both with metres: rows on the straight line in pitch metres, only on frames with a
   valid calibration. The box keeps the interpolated size, placed at the foot point the
   inverse homography gives. `pos_source` interpolated, `tracklet_id` and `det_id` null.
4. Velocity. `bfcv.velocity` (a least-squares line over `window_s` around the row, the
   estimator the set-piece app uses) per track on pitch metres; null with fewer than
   `min_samples` rows in the window or a speed over `max_speed_mps` (12 m/s for people,
   as the set-piece configs).
5. Keepers, per tracklet (arms below). G3, a position test of its own: a tracklet of role
   player or unknown in a `main_wide` shot, with metres on at least half its rows, is a
   keeper when on at least `keeper_share` of those rows it is the non-referee person of
   the frame nearest one goal line and inside that penalty area. Its team comes from
   section 5.5's side vote on pitch x: in each frame with at least 3 field players of each
   team, the team whose field players' median x is nearer that goal gets the vote; the
   majority team if it holds at least 70% of the votes, else unknown. Role goalkeeper,
   `team_reason` keeper_side.
6. Ball. The ground contact point of the image box (`x_px`, `y_px + diameter_px / 2`,
   GSR's bottom middle) through the homography, on observed and bridged rows with a valid
   calibration; `ground_assumed` true on every row with metres. Velocity by the same
   estimator over `ball_window_s`, null over 40 m/s. The projection check (decision 4):
   `size_ratio` is the observed diameter over the diameter a 0.22 m ball would have at its
   projected ground point (the homography's local scale there). A ball above the ground
   projects farther from the camera than it is, where a ball would look smaller, so the
   ratio rises above 1. `projection_reliable` is false where there are no metres, where
   `size_ratio` is over `air_ratio` (start 1.5; GSR's ball boxes are about 9 px, so one
   pixel is 10% of the ratio) or the speed over `v_flight` (start 25 m/s). Both are
   starting values, not tuned here.

**Contract amendments**, v1 without a version bump (no `tracks` or `ball` table has been
written):

| Table | Change |
|---|---|
| `tracks` | gains `vx_mps`, `vy_mps`, `speed_mps` (null exactly where the velocity is), `team_reason` (section 5.5's reasons plus linked) |
| `ball` | gains `det_id` (set exactly on observed rows, as `tracks`), `diameter_px`, `vx_mps`, `vy_mps`, `size_ratio`, `calib_valid` |

Rules added: velocity only on rows with metres; metres only where `calib_valid`;
`projection_reliable` false on rows without metres; on `tracks`, team referee exactly
when role referee and team unknown exactly when `team_reason` is an unknown reason, as in
`tracklet_teams`.

**Benchmark** (`engine/bench_assembly.py`, `configs/bench_assembly.yaml`). GSR valid, one
pseudo-run per game with each clip a shot (as section 5.5): S2 detections, K0 tracklets,
T3 teams at the engine configuration, the calibration at the engine configuration (P2,
1 s, loss 0.024, consistency 2 m, carry 2 s) from the cached fits, C1 motion, B1a ball.
No detector, TVCalib or DINOv2 call is expected; a teams feature cache miss is recomputed
by the stage's code on CPU. Own person rows are matched to GSR people per frame by
`bench_tracking.clear_matches` at IoU 0.5 (sections 5.2 and 5.5); interpolated rows carry
a box and are matched the same way. The own ball is compared with GSR's ball on the same
frame.

**Metrics**, pooled and per game.

- Positions, over GSR person rows on frames with a valid calibration: matched own rows
  with metres (coverage); their error to GSR's position (median, p90, share over 2 m), by
  `pos_source`; U_pos = good (at most 2 m) - 2 wrong (over 2 m) over those GSR rows, so
  a missing row counts zero (the 2 m line and weight 2 as section 5.6).
- Teams on `tracks` rows: section 5.5's U, accuracy on assigned rows and coverage on field
  rows; cross-team transfers per person-minute (section 5.2); IDF1 for reference only.
- Keepers: GSR keeper rows with role goalkeeper; their team correct, wrong, unknown; field
  rows labelled goalkeeper (false keepers); G2p (section 5.5) as the bound.
- Velocity: a reference velocity from GSR's positions per GSR person with the same
  estimator at a fixed 1.0 s window (people) and 0.2 s (ball), a convention since GSR has
  no velocity; own error on matched rows (speed median and p90, vector error median); own
  rows over 10 m/s (people) and 40 m/s (ball), the spurious speed possession would read.
- Ball, on frames with a GSR ball: own ball with metres; error to GSR's ball point (median,
  p90, within 1 m and 2 m) for observed and bridged rows apart; `size_ratio` on GSR ball
  rows and the share flagged unreliable (diagnostic: GSR has no height to check it
  against).
- Runtime: stage seconds per 10 min of video; peak RSS.

**Arms and grids**, fixed here before any result:

| Component | Arms | Grid (LOGO, first point the incumbent) |
|---|---|---|
| Linking | L0 none (incumbent); L1 K1t, image distance (`px_norm`); L2 pitch metres on the stage's calibration, no link where either end lacks metres | L1, L2: gap 2, 5, 10 s × radius 1.5, 3 m (section 5.2) × `inherit` off, on |
| Gap fill, on the selected linking arm | `gap_fill_max_s` | 0, 0.5, 1 s |
| Velocity | `window_s` people; `ball_window_s` | 0.4, 0.6, 1.0 s; 0.12, 0.2, 0.4 s |
| Keepers | G0 kit (incumbent); G3 position test; G2p oracle (reference) | G3: `keeper_share` 0.6, 0.8 |

**Selection rule**, fixed here:

1. Within an arm, per game: the grid point with the highest value of the component's
   measure on the other two games pooled; ties go to the earlier point.
2. Linking: L0 stays unless L1 or L2 raises field-row team U by at least 1 point pooled
   and in 2 of 3 games, with cross-team transfers per person-minute at most 5% above L0.
   IDF1 is reported, not selected on.
3. Gap fill: the highest U_pos.
4. Velocity: the lowest p90 speed error, people and ball apart; ties go to the shorter
   window.
5. Keepers: G3 replaces G0 when keeper team accuracy on assigned keeper rows is at least
   0.9, false keepers at most 0.5% of field rows and field-row U falls by at most 0.5
   points (section 5.5's bar for G2). Otherwise G0 stays and possession treats a keeper's
   team as unreliable.
6. The ball's projection check is reported, not selected (no truth).

**Real footage.** Venezuela `01542` and NPL Victoria `03469`: top-view strips at 1 s steps
(players by team, keepers marked, ball, frames without metres marked) next to the frame,
first pass by Claude, the sheets to the owner; spurious speed shares; Venezuela frames
1439 to 1488 are expected wrong (the step 1.7 failure) and are reported as such, NPL
Victoria frames after 651 have no metres. No ground truth there, so no error is claimed.

**Leakage and the test split.** Every input was chosen on GSR valid (detector, tracker,
teams, calibration, motion, ball), so assembly's numbers there are favoured by all of
them. GSR's positions come from GSR's own calibration: errors are agreement with GSR.
The velocity reference is a convention. The test split is not read; step 1.8 reads it.

**Cost.** The benchmark reads caches only: minutes. The stage on a 1,500-frame window: a
few seconds. Effort M.

**Tests.** Metres null exactly where the calibration is invalid; the foot point round
trip through the homography and its inverse; linking never crosses a shot and never joins
known different teams, and `inherit` only fills unknown; gap fill within the limit and
only on valid frames; velocity on synthetic constant motion and its null rules; G3 on
constructed frames (nearest the goal line, the side vote, unknown under 70%); the ball's
contact point and `size_ratio` on a synthetic homography (1 on the ground, above 1 for a
raised ball); the contract rules; the stage cache key; the import firewall.

**Not in step 1.7a.** A ball height estimate or a trained airborne classifier; identity
across cuts (`match_track_id`); jersey numbers; the motion check behind Venezuela's
failure (step 1.8); possession itself (Phase 2); SoccerTrack (section 5's table lists it
for ball metres; its fixed panorama camera does not test the broadcast calibration this
stage depends on).

**Owner decisions requested.**

1. Contract: stage `assemble` writes `tracks` and `ball`; `tracks` gains velocity and
   `team_reason`, `ball` gains `det_id`, `diameter_px`, velocity, `size_ratio` and
   `calib_valid`; v1 amended without a version bump.
2. Linking: no linking is the incumbent, and linking is adopted only on possession's lines
   (field-row team U, cross-team transfers), not on IDF1. This revises section 5.5's
   recommendation to link within a team. Recommended.
3. Keepers: G3, a position test of its own with a side vote, against G0 and the G2p
   bound, at section 5.5's bar.
4. Ball height: there is no ground truth for it in our data. The stage stores
   `size_ratio` and speed and sets `projection_reliable` at starting values; the
   thresholds are set in step 2.3 against the owner's possession labels. Optional
   diagnostic: Claude labels 100 GSR ball moments as ground or air by eye on short
   strips, the owner checks 20. Recommended: the diagnostic, no selection from it.
5. Benchmark: GSR valid, per-game pseudo-runs, from caches only; U_pos with the 2 m line
   and weight 2; the velocity reference at fixed windows as a convention.

**Owner decisions (2026-12-12).** All five approved as written: the contract amendment
(stage `assemble`; `tracks` gains velocity and `team_reason`, `ball` gains `det_id`,
`diameter_px`, velocity, `size_ratio` and `calib_valid`; no version bump); no linking as
the incumbent, linking judged on field-row team U and cross-team transfers, not IDF1; G3
against G0 at section 5.5's bar; ball height stored as signals with thresholds set in
step 2.3, plus the by-eye diagnostic (100 GSR ball moments, the owner checks 20); the
benchmark from caches with U_pos and the fixed-window velocity reference.

**Results** (2026-12-13). M5 Pro, CPU, `configs/bench_assembly.yaml` at `9d1ac90` (clean),
results `outputs/eval/bench_assembly__9d1ac9014f66.parquet`, card
`outputs/bench_assembly/bench.json`. Every input came from the earlier caches; no detector,
TVCalib or DINOv2 call. The benchmark took about 20 minutes; the stage itself runs in
about 1 s per 10 min of video (peak RSS of the benchmark 3.8 GB, the crop features).
Held-out numbers below are LOGO over the three games, pooled.

*A bug found on the way (ball stage, step 1.5).* `ball_image.diameter_px` and `score_raw`
on observed rows were another frame's box: the stage looked boxes up by `det_id` alone,
which is unique only within a frame. Positions, `det_id` and the chain's gap rules were
right (they index boxes directly). Found because `diameter_px` correlated 0.02 with GSR's
ball box size; fixed in stage version 3 (`9d1ac90`, with a test), after which it is
0.873. Affected before: step 1.5's `fast_steps` diagnostic (speed in diameters) and the
circle sizes on step 1.5a's sheets; the hit and off-ball figures of sections 5.3 and 5.4
do not read these columns. The results here are after the fix (a first run before it
gave the same selection).

| Arm (held out, pooled) | team U | accuracy | coverage | IDF1 | cross-team transfers /min |
|---|---|---|---|---|---|
| L0 no linking | 0.783 | 0.948 | 0.927 | 0.671 | 2.84 |
| L1 image, selected point (`inherit` off in every game) | 0.783 | 0.948 | 0.927 | 0.691 | 2.97 (+4.8%) |
| L2 pitch, selected point (`inherit` off in every game) | 0.783 | 0.948 | 0.927 | 0.694 | 2.92 (+2.8%) |
| L1, 10 s, 3 m, `inherit` on (in sample) | 0.765 | 0.931 | 0.966 | 0.733 | 3.34 |
| L2, 10 s, 3 m, `inherit` on (in sample) | 0.766 | 0.931 | 0.965 | 0.744 | 3.30 |

1. Linking: L0 stays. Without `inherit` a link cannot change a team, so U is unchanged
   and only IDF1 and the transfers move; with it, coverage rises to 0.97 but U falls in
   every point: the teams given through a link are right less than two times in three.
   Decision 2's reading holds: what linking buys is identity, which v0.2 does not read.
2. Positions (final configuration): U_pos 0.715, coverage 0.949 of GSR rows on valid
   frames (99.9% of GSR rows), error median 0.78 m, p90 1.84 m, 8.2% over 2 m. By game:
   game 2 0.555 (median 0.91 m, p90 2.32 m), game 3 0.803, game 5 0.742. About 0.17 m
   above the calibration's own median (0.61 m, section 5.6): the foot point and box.
3. Gap fill: U_pos 0.7148 (0 s), 0.7153 (0.5 s), 0.7153 (1 s); LOGO picks 1 s in games
   2 and 5, 0.5 s in game 3; 1 s on all three pooled. Filled rows are 1.1% of rows and
   less accurate (median 1.06 m, p90 2.88 m). U_pos does not penalise an extra row, and
   on Venezuela 37% of filled rows overlap an observed box at IoU 0.5 or more (a second
   row on a person tracked under another id, or on a neighbour): see finding 3.
4. Velocity (people, against GSR's 1 s reference): 0.6 s gives speed error median
   0.37 m/s, p90 1.39 m/s; 1.0 s gives 0.30 and 1.17 m/s, vector error median 0.54 m/s,
   0.16% of rows over 10 m/s; selected in every game. Ball: 0.12 s and 0.2 s round to the
   same two frames each side at 25 fps, so they tie and the rule takes 0.12 s; 0.4 s is
   worse. Ball speed error median 0.63 m/s, p90 7.33 m/s; 6.9% of ball speeds over
   40 m/s (spurious; the speed cap nulls them in the table).
5. Ball metres: on GSR's ball frames the own ball is on GSR's ball in 67.4% (with metres
   66.7%); error to GSR's point median 1.08 m, p90 3.57 m, 46% within 1 m, 79% within
   2 m (no bridged rows under B1a).
6. Keepers: G0 gives no row role goalkeeper; keeper teams 15.2% correct, 13.7% wrong,
   71.0% unknown (game 3: 6.7% correct, 38.0% wrong). G3 (`keeper_share` 0.6 in every
   game): role goalkeeper on 78.3% of keeper rows, team 60.4% correct, 10.1% wrong, 29.5%
   unknown, accuracy 0.856 (games 0.975, 0.735, 0.867); false keepers 0.11% of field rows;
   field-row U 0.14 points lower. It misses only the accuracy bar (0.9), in game 3, so G0
   stays and possession treats a keeper's team as unreliable (decision 3).
7. Ball height (decision 4; no selection). After the fix, the own diameter is 1.34 times
   GSR's box (median 20.4 against 15 px; the proposal's "about 9 px" was wrong), so
   `size_ratio` sits at median 1.61 on GSR balls and 72% are over the starting 1.5. The
   same ratio from GSR's boxes has median 1.14: the geometry holds, the box convention
   does not. By eye (Claude, 100 moments stratified on the pre-fix flag, labelled blind:
   `outputs/bench_assembly/ball_height/`): 22 air, 62 ground, 16 unsure. On the 84 sure
   ones, AUC for air: `size_ratio` 0.733, the ratio from GSR's boxes 0.859, speed 0.663.
   Over 1.5 catches 19 of 22 air balls and flags 41 of 62 ground balls; over 2.0, 8 of 22
   and 2 of 62. The owner's 20 are listed in `owner_check.csv` there (8 air, 8 ground,
   4 unsure, seed 0).

*Real footage* (engine runs with the stage at the selection; first pass by Claude on
top-view strips at 1 s, `outputs/bench_assembly/sheets/`). Venezuela `01542`: metres on
95.6% of person rows, team unknown 16.3%, 0.6% of speeds over 10 m/s, 0.3% of rows more
than 5 m off the pitch; kits map to the same team throughout; positions agree with the
markings in the frame by eye; frames 1439 to 1488 wrong as expected (step 1.7's motion
failure; at 1476 people leave the pitch); a resting ball reads `size_ratio` 1.61, median
1.79 over the window, so only 39 of 1,279 ball rows with metres are reliable. NPL Victoria
`03469`: metres on 37% of person rows (calibration 43% valid), 0.35% of speeds over
10 m/s; 220 of 616 ball rows with metres reliable; gap-filled boxes at frame 426 stand
where nobody is (87% of its filled rows overlap no observed box).

**Selected (engine configs, until step 1.8):** no linking, gap fill 1 s, velocity 1.0 s,
ball velocity 0.12 s, G0 keepers, ball height signals at the starting values. Gap fill
and `air_ratio` changed by the owner's decisions below (0 s and 2.0).

**Deviations.** D-match: own rows are matched to GSR per frame by most overlap (Hungarian
at IoU 0.5), not by `clear_matches`' continuity, since positions are scored per frame.
D-gain: rule 2's "at least 1 point pooled and in 2 of 3 games" read as 1 point in each.
D-keeper-measure: rule 1's measure for the keeper grid is keeper U (correct - 2 wrong over
keeper rows). The velocity grid is scored per point but only the selection is written to
the results table. The ball stage fix is outside the step.

**Open findings for the owner.**

1. The velocity selection is circular: the reference is a 1.0 s fit to GSR's positions,
   and the 1.0 s window wins against it. The rule was applied (1.0 s); the set-piece app
   uses 0.6 s. Step 2.3 can judge the window on possession labels. Keep 1.0 s until then,
   or 0.6 s?
2. `projection_reliable` at `air_ratio` 1.5 is false on most ground balls (S2's boxes are
   1.34 times GSR's). Decision 4 leaves the threshold to step 2.3. Keep 1.5 until then
   (the flag is close to useless), or an interim 2.0 (on the 84 sure moments: 8 of 22 air
   balls caught, 2 of 62 ground balls flagged)?
3. Gap fill gains 0.0006 U_pos and adds rows on people already tracked under another id.
   Recommended: 0 s (no fill) for v0.2, against the rule's 1 s.
4. Keepers: G3 finds keepers (role 0.78) but its side vote gives game 3 the wrong team on
   21% of keeper rows. A per-half side check is a step 2.x candidate; not tuned here.

**Owner decisions on the open findings (2026-12-13).**

1. Velocity: keep 1.0 s until step 2.3 judges the window on possession labels.
2. `air_ratio`: an interim 2.0 until step 2.3 sets it (on the 84 sure moments: 8 of 22
   air balls flagged, 2 of 62 ground balls).
3. Gap fill: 0 s (no fill), against the rule's 1 s.
4. Keepers: later. G0 stays; a keeper rule (G3 with a per-half side check, or another)
   is a step 2.x candidate, and possession treats a keeper's team as unreliable until then.

Both engine configs carry 1 to 3 (G0 was already there). Reruns of the assemble stage on
the real footage (every earlier stage cached, about 0.1 s each): Venezuela `01542`, person
rows with metres 95.6% to 95.5% (no filled rows), ball rows with metres reliable 39 to
1,062 of 1,279 (`size_ratio` median 1.79; 14.5% over 2.0); NPL Victoria `03469`, person
rows with metres 37% to 36.3%, ball rows reliable 220 to 531 of 616 (median 1.55; 11.5%
over 2.0). The GSR figures above are unchanged: gap fill 0 s is the grid point with U_pos
0.7148, and `air_ratio` is not scored. Not checked by eye after the change.

### 5.8 Benchmark report and selection (step 1.8, 2026-12-13)

Status: proposal on `phase1/benchmark` (off `refactor/match-intelligence` at `b5df74d`),
written before any step 1.8 arm was built, run or scored (`b9be496`). Approved by the
owner 2026-12-13 (all five decisions as recommended, at the end). Part A done
2026-12-13 (results at the end): S2, K0b, M0. Checkpoint approved by the owner
2026-12-13 (frozen configuration and targets, at the end). Parts B and C done
2026-12-14 (results at the end): every final GSR target met on test; runtime met.

**State checked before writing (2026-12-13).** PR 226 is merged (`b5df74d`): the engine
configs run velocity 1.0 s, `air_ratio` 2.0, gap fill 0 s and G0 keepers. The fast suite
on the same tree: 2,099 passed, 24 skipped (run without `BFCV_WORKSPACE`). On disk: S2
and S0 detections on every GSR valid frame (`outputs/bench_tracking/detections`), the
teams stage's crop features (`outputs/bench_teams/features`), C0 and C1 motion
(`outputs/bench_ball/motion`) and the TVCalib fits on every fifth valid frame
(`outputs/bench_calibration/fits`). GSR test is on disk with labels: 49 clips of three
games (7, 8 and 11; 16, 19 and 14 clips), 36,750 frames. No step of this plan has read it.

**What step 1.8 has to settle.** From section 7's row and the open items of sections 5.2
to 5.7:

1. Tracker. K0 against K0b (OC-SORT) end to end, on what possession reads, not on IDF1
   (section 5.2, owner decision 2: kept only if better by a meaningful and consistent
   margin). Section 5.5 finding 1 adds a reason: S2's K0 tracklets mix teams (impurity
   ceiling 7%). Section 5.2 also left a ByteTrack point with more frames to confirm for a
   grid fixed here.
2. Detector. S2 against S0 under section 5's runtime rule, end to end. S2 costs 4.8 times
   S0's time; step 1.3 compared them on detection lines only, and steps 1.4 to 1.6 showed
   S2 ahead on tracking, ball and teams one stage at a time.
3. The motion check behind Venezuela's failure (section 5.6, owner decision 1 on the open
   findings). The consistency guard rejected two correct key frames because the motion
   between them was wrong while flagged valid; frames 1439 to 1488 stay valid and wrong.
4. The first independent reading. GSR test once, at a frozen configuration, on section
   8's GSR rows; the ball with and without Project 2's 11 test clips (section 5.3).
5. Runtime and memory for 10 min of video, cold and warm (section 8).
6. Section 8's GSR targets, final before the test is read (section 2, decision 8). The
   IDF1 row reads "set after step 1.8".

**Design.** Three parts in order, with an owner checkpoint between A and B, so the test
split is read once, at a configuration nobody changes afterwards.

*Part A: development, on GSR valid.* New `engine/bench_pipeline.py` and
`configs/bench_pipeline.yaml`. One pseudo-run per game, each clip a shot (as sections 5.5
and 5.7), runs every stage's own code from detections to `tracks` and `ball` at the
engine configuration, once per arm. No detector or TVCalib call: both detectors' boxes
and the fits are cached. Computed once on CPU and cached: C1 motion with S0's boxes as
the mask, and teams crop features for tracklets not seen at step 1.6.

| Component | Arms | Grid (LOGO; first point the incumbent) |
|---|---|---|
| Tracker | K0 ByteTrack (incumbent); K0b OC-SORT; K0d ByteTrack with more frames to confirm | K0b: section 5.2's grid; K0d: `minimum_consecutive_frames` 2, 3 (backfill on, as K0) |
| Detector | S2 (incumbent); S0 | each with every tracker arm |
| Motion check | M0 (incumbent, section 5.6's guard); M1 below | none |

M1, in stage `calibrate` (version 2, key `motion_check`; off reproduces version 1). A
loss-passing key frame that disagrees with every compared neighbour is rejected, as now,
only when the motion around it is corroborated: its nearest candidate on each side,
compared with each other through the motion, agree within `max_disagree_m` (at a shot's
end, the two nearest candidates on its one side). Otherwise the motion is suspect, not the
fit: the key frame is accepted, and every frame strictly between two accepted key frames
that disagree through the motion is invalid, with a new reason `motion_suspect`. No
carry, forward, backward or blended, crosses such a pair. On Venezuela this should accept
key frames 1463 and 1488 and turn the frames between them and 1438 invalid. The risk: two
neighbouring collapsed fits that disagree with each other would now pass, which section
5.6 saw the guard catch on NPL Victoria. Rule 4 checks it.

**Measures**, pooled and per game, on GSR player rows (role player; referees and keepers
apart) on frames where the own calibration is valid:

- U_pt, the row possession reads: where a player is and for which team. A GSR row is
  good when its matched own row (per frame, Hungarian at IoU 0.5, as section 5.7's
  D-match) is within 2 m of GSR's position and has the right team (A and B mapped to GSR's
  sides as in section 5.5); wrong when the matched row is over 2 m away or has the other
  team or referee; zero when unmatched or team unknown. U_pt = (good - 2 wrong) over GSR
  rows: the 2 m line and weight 2 of sections 5.6 and 5.7.
- Ball U = hit - 2 off (section 5.4) on GSR ball frames, with hit and off apart.
- For reference: cross-team transfers per person-minute (section 5.2), team U, accuracy
  and coverage, the impurity ceiling (section 5.5), U_pos (section 5.7), IDF1 and in-view
  switches.
- Calibration (motion check): U_cal, coverage, error median and p90 (section 5.6), and
  the share of frames `motion_suspect`.
- Seconds per frame by stage, peak RSS.

**Selection rule**, fixed here:

1. K0b's and K0d's grid points: LOGO on U_pt, as section 5.7's rule 1.
2. Tracker, per detector: K0b or K0d replaces K0 when U_pt rises by at least 1 point pooled
   and in every game, with cross-team transfers at most 5% above K0's. If both qualify,
   the higher pooled U_pt; on a tie, K0d (the incumbent's tracker).
3. Detector, each at its selected tracker: section 5's rule. S0 is 4.8 times faster, so
   S2 stays only if it gains at least 2 points pooled on U_pt or on ball U; otherwise S0.
4. Motion check: M1 replaces M0 when, on GSR valid, pooled U_cal falls by at most 0.5
   points and coverage by at most 1 point (GSR shows no failure of this kind, so this bar
   only guards against harm), and on real footage frames 1439 to 1488 of Venezuela
   `01542` become invalid or right by eye, and no NPL Victoria `03469` key frame that
   section 5.6's guard rejected as a collapsed fit is accepted. Otherwise M0 stays and
   the failure stays a recorded limitation.

Real footage for Part A: Venezuela `01542` and NPL Victoria `03469` rerun at the selected
arms, top-view strips as in section 5.7. First pass by Claude; the sheets go to the owner.

*Checkpoint (owner).* Part A's report goes to the owner with the configuration to freeze
(engine configs at one commit) and proposed final targets for section 8's GSR rows, each
next to valid's number at that configuration. The test split is read only after the owner
approves both.

*Part B: GSR test, once.* `bench_pipeline` at the frozen commit, one pseudo-run per game
(7, 8, 11). Section 8's GSR rows:

- player recall and precision at IoU 0.5, at the operating threshold chosen on all of
  valid, on every 25th frame (as section 5.1);
- ball hit within one diameter and wrong-object share (the selected ball arm), on all of
  test and without SNGS-116, 122, 125, 131, 135, 140, 145, 187, 193, 198 and 199 (Project
  2's test clips, `data/labels/touch_windows.csv`);
- IDF1 and in-view switches;
- team purity median and share of shots under 0.8 (each clip a shot);
- calibration error median and p90, valid coverage, share over 5 m among valid frames.

Also U_pt, U_pos, ball metres and velocity against section 5.7's reference convention,
with valid's numbers at the same configuration next to every line. Nothing changes after
the reading. A missed target is reported as missed.

*Part C: runtime and memory.* No 10 min broadcast video is on disk: every stream window
is about 60 s, and the final segment is not placed. Ten windows stand in for 10 min: the
earliest window of each of the eight matches whose windows are 60 fps constant rate
(Azerbaijan, Belarus, Estonia, Kazakhstan, Lithuania, NPL Victoria, Serbia 2, Venezuela)
and the second earliest of Azerbaijan and Belarus. A window that ingest refuses is
reported and replaced by its match's next one. Each runs the full engine at the frozen
configuration into a fresh output root (cold), then again (warm). Reported: seconds by
stage summed over the ten, the largest peak RSS, against section 8 (3 h cold, 10 min
warm, 16 GB). Ten short runs load the models ten times and cannot show memory growth over
one long run, so the figure is labelled "ten 60 s windows, summed". Per window also: the
main-camera share and the calibration valid share, a first look at coverage beyond the
two development windows. No error is claimed there.

**Contract.** If M1 is adopted, `calibration.reason` gains `motion_suspect` (v1 amended
without a version bump, as before). Nothing else changes.

**Leakage and the test split.** Every choice is made on GSR valid. GSR test is a first
reading for the pipeline as a whole, for tracking and for positions, but not for every
part. Ball: Project 2 designed the chain on 11 test clips (reported without them).
Teams: H1 and H1g read GSR test in 2026-10. Calibration: the loss guard (0.024) was set
on H1's frames of every split, test included, and TVCalib's segmenter was trained on
SoccerNet-Calibration, whose images may include test games. Detection: GSR is S0's home
ground and S2's labels came from S0. Those parts read optimistic on test. The final
segment (step 2.6) stays the unseen check. Three test games: per-game spread, no interval.

**Cost.** Part A: about an hour of compute (S0 motion masks, crop features for new
tracklets, the grid on cached inputs). Part B: S2 detection on 36,750 frames about 2.8 h
on MPS (S0 about 40 min), TVCalib on 1 s key frames about 1,500 fits, about 18 min on
CPU, the rest minutes; under `caffeinate`. Part C: about 8 min per window cold (detection
about 400 s), about 80 min in all. Effort M (two to three days with the checkpoint).

**Tests.** K0d through the stage (frames to confirm with backfill); M1 on constructed key
frames (a bad fit between corroborating neighbours rejected; correct fits across wrong
motion accepted, the frames between invalid `motion_suspect`; off equals version 1); U_pt
on constructed matches; a `bench_pipeline` pseudo-run equals the engine stages' output on
a fixture; the contract rule for the new reason; the import firewall.

**Not in step 1.8.** K0c (section 5.3 finding 5 is unresolved, so by section 7's row it
is not run); separate detectors for players and ball (dropped 2026-12-11); linking
(step 1.7a); a keeper rule (owner, 2026-12-13: later); the velocity window, ball height
thresholds and the static-object ball lever (step 2.3, on possession labels); cut
precision (needs the owner's cut labels); SoccerTrack; any training.

**Owner decisions requested.**

1. Scope and order: Parts A, B and C in one step, the test split read only after a
   checkpoint where the owner approves the frozen configuration and the targets.
   Alternative: the motion check as its own step 1.7b before 1.8. Recommended: one step.
2. Selection: U_pt as the end-to-end measure for tracker and detector, the K0d grid (2
   and 3 frames to confirm) and rules 1 to 3 as written.
3. The motion check M1 as designed, rule 4, and `motion_suspect` in the contract.
4. Targets: final targets for section 8's GSR rows proposed at the checkpoint. For IDF1,
   recommended: reported, not a target, since v0.2 reads no identity across tracklets
   (section 5.7, decision 2); cross-team transfers per person-minute as the target
   instead.
5. Runtime from ten 60 s windows, summed, until a 10 min video exists; the final
   segment's run at step 2.6 is the real check.

**Owner decisions (2026-12-13).** All five approved as recommended: one step with the
checkpoint before the test split; U_pt, the K0d grid and rules 1 to 3; M1, rule 4 and
`motion_suspect`; IDF1 reported, not a target, with cross-team transfers per person-minute
as the target instead; runtime from ten 60 s windows, summed. The owner asked for Part A.

**Part A results (2026-12-13).** `bench_pipeline` at `85821c1` (clean), 12,671 s on the
M5 Pro, peak RSS 4.4 GB: 18 tracker points over two detectors, 14 of them with new teams
crop features on CPU (about 11 min each; the cost estimate of an hour left them out).
Results: `outputs/eval/bench_pipeline__85821c1348f2.parquet`, decisions in
`outputs/bench_pipeline/bench.json`. The selected configuration alone
(`bench_pipeline_frozen`, `f6a8455`) reproduces every number below to the fourth digit
(`outputs/eval/bench_pipeline_frozen__f6a84555057c.parquet`). GSR valid, 43,500 frames,
609,357 GSR player rows on frames with a valid calibration. Every arm runs with M0 (rule
4 below). A and B are mapped to GSR's sides per game by majority, as section 5.5's
per-run mapping.

*Motion check first (rule 4).* On GSR valid, M1 costs 0.09 points of U_cal (0.872 to
0.871, S2) and 1.44 points of coverage (99.8% to 98.4%; S0 1.27): over the 1 point bar.
1.8% of frames become `motion_suspect`; the frames M1 removes were mostly right. On real
footage (first pass by Claude from the cached fits and motion, sheets and scripts in
`outputs/bench_pipeline/motion_check/`): on Venezuela `01542` M1 does what it was built
for: it accepts key frames 1463 and 1488, which are right by eye, and the frames between
1439 and 1487 turn invalid instead of wrong; it also turns 1339 to 1362 invalid, which were right
(1350, 1361), so valid frames fall from 1,428 to 1,368. On NPL Victoria `03469` it accepts
13 key frames that M0 rejected (626, 751, 776, 901, 976, 1001, 1026, 1076, 1101, 1226,
1351, 1376, 1401); 1001, 1026 and 1076 draw the whole pitch in miniature and 1351 and
1376 draw nothing on the frame: collapsed fits, which rule 4 forbids. Valid frames fall
from 651 to 568 (883 frames `motion_suspect`). M1 fails both parts; **M0 stays** and
Venezuela's frames 1439 to 1488 stay a recorded limitation (wrong and flagged valid).
Stage `calibrate` version 2 keeps `motion_check: false`, which reproduces version 1.

*Trackers (rules 1 and 2)*, U_pt held out (each game at the point chosen on the other
two), cross-team transfers per person-minute pooled:

| Detector | Arm | U_pt pooled | Game 2 | Game 3 | Game 5 | Transfers | IDF1 | In-view switches per min | Impurity ceiling |
|---|---|---|---|---|---|---|---|---|---|
| S2 | K0 ByteTrack | 0.539 | 0.382 | 0.607 | 0.587 | 2.84 | 0.671 | 5.9 | 7.0% |
| S2 | **K0b OC-SORT** | **0.616** | 0.473 | 0.688 | 0.648 | **2.21** | 0.630 | 7.0 | 3.8% |
| S2 | K0d | 0.532 | 0.369 | 0.600 | 0.584 | 2.77 | 0.671 | 5.6 | 7.0% |
| S0 | K0 ByteTrack | 0.543 | 0.403 | 0.605 | 0.584 | 3.77 | 0.589 | 12.1 | 6.4% |
| S0 | **K0b OC-SORT** | **0.621** | 0.456 | 0.701 | 0.662 | **2.92** | 0.555 | 14.1 | 3.4% |
| S0 | K0d | 0.537 | 0.414 | 0.587 | 0.578 | 3.69 | 0.595 | 11.3 | 6.5% |

K0b's grid, pooled on S2 (S0 in brackets): buffer 1 s with high threshold 0.6 0.577
(0.580), with 0.4 **0.616** (0.621); 2 s 0.568 (0.569) and 0.609 (0.600); 4 s 0.553
(0.550) and 0.582 (0.580). LOGO chose buffer 1 s, threshold 0.4 in every fold for both
detectors. K0b gains 7.7 points on S2 (9.1, 8.2 and 6.1 by game) and 7.8 on S0 (5.3, 9.6,
7.8), with fewer transfers: **K0b replaces K0** for both. K0d loses in every game on S2
(-1.3, -0.7, -0.4; frames to confirm 3 chosen everywhere, 2 pooled 0.529): not adopted.
Where K0b gains: team U 0.783 to 0.873 and team coverage 0.927 to 0.985 (its tracklets mix
teams half as often, section 5.5 finding 1), wrong rows 11.6% to 10.1%. U_pos is flat
(0.715 to 0.707).

*Detector (rule 3)*, each at K0b: S2 against S0, U_pt -0.5 points (0.616 against 0.621),
ball U +12.4 points (0.459 against 0.335; hit 0.678 against 0.529, off 0.109 against
0.097). S2 leads by more than 2 points on ball U: **S2 stays**, on the ball alone. On the
player rows the two are level, on S0's home ground (leakage in S0's favour), with S0 at
1.3 times S2's cross-team transfers and twice its in-view switches.

*Per stage time* (seconds per frame, S2 at K0b): detection 0.277 (section 5.1, not
measured here), tracking 0.0006, teams crop features 0.018 on CPU, assembly 0.00001.
Detection is 94% of the time; the end-to-end figure is Part C's.

**Selected (engine configs from `f6a8455`):** S2 (unchanged); K0b OC-SORT at buffer
1 s, high threshold 0.4, three frames to confirm, IoU 0.3, direction weight 0.2,
`delta_t` 3, backfill on; M0 (`motion_check: false`); every other stage as after PR 226.
Valid at this configuration: U_pt 0.616 (by game 0.473, 0.688, 0.648), team U 0.873,
accuracy 0.962, coverage 0.985, purity median 0.967 with 0 of 58 shots under 0.8, U_pos
0.707, IDF1 0.630, in-view switches 7.0 and cross-team transfers 2.21 per person-minute,
ball hit 0.678 and off 0.109, calibration error median 0.61 m and p90 1.52 m, coverage
99.8%, 0.6% of valid frames over 5 m.

*Real footage at the selection* (engine runs at `f6a8455`, every stage before `track`
cached; first pass by Claude on top-view strips at 1 s,
`outputs/bench_pipeline/sheets/`; K0 rerun into a scratch root for the comparison):

| Window | Tracker | Rows | Tracklets | Rows with metres | Team unknown | Speeds over 10 m/s |
|---|---|---|---|---|---|---|
| Venezuela `01542` | K0 | 21,482 | 111 | 95.5% | 16.4% | 0.6% |
| Venezuela `01542` | K0b | 20,268 | 162 | 95.5% | 0.0% | 0.6% |
| NPL Victoria `03469` | K0 | 13,677 | 134 | 36.3% | 0.0% | 0.3% |
| NPL Victoria `03469` | K0b | 12,502 | 153 | 35.3% | 0.0% | 0.1% |

On Venezuela the 9 `low_margin` tracklets under K0 (16.4% of rows) are gone: under K0b
the smallest kit margin is 0.46 (K0 median 0.64, K0b 0.79), so the teams stage abstains on
nothing in either window. By eye (Venezuela 301 to 426, 1051 and 1151; NPL Victoria 476
and 551): one field player with the wrong team in about 20 at Venezuela 301 and
one at NPL 551, the rest right; the keeper gets a kit team (G0, unreliable as decided);
players in a tight cluster are missed by the detector, as before. Positions agree with
the markings by eye; frames 1439 to 1488 are wrong as recorded.

**Deviations.** D-eye-first: rule 4's real-footage part was judged before the arms ran
and entered as `arms_motion_check: false`, so the arms did not wait for the GSR bar (the
first launch took the GSR bar alone and was stopped before any arm finished). Both parts
fail, so the order changes nothing. D-measures: purity per shot and the share over 5 m
were added after the selection, for the checkpoint and Part B; nothing was selected on
them. D-cost: Part A took 3.5 h, not an hour (teams features per tracker point).

**Findings for the owner.**

1. K0b fragments more. IDF1 falls 0.671 to 0.630 and in-view switches rise 5.9 to 7.0
   per minute (ids per GSR person 2.95 to 3.57): shorter but purer tracklets. v0.2 reads
   no identity across tracklets (section 5.7, decision 2), so the rule stands; anything
   that later reads identity pays for it.
2. The chosen high threshold (0.4) is the grid's lowest value, and its gain over 0.6 is
   3 to 4 points at every buffer. The optimum may lie lower. The grid was fixed in advance and
   is not widened here; widening it later would be a choice on valid again.
3. S2 stays on the ball alone. At 4.8 times S0's detection time, it buys 12.4 points of
   ball U and half the transfers, and no U_pt.
4. The teams stage no longer abstains on either real window. That is the purer tracklets
   at work (GSR: coverage 0.985, accuracy 0.962), but it also means a wrong label now
   shows as a team, not as unknown.

**Checkpoint (owner): configuration and targets.** Freeze the engine configs at
`f6a8455` (the selection above; detection weights, TVCalib and the registry unchanged).
Proposed final targets for section 8's GSR rows, read once on GSR test in Part B, each
next to valid's number at the frozen configuration (in sample: every choice was made on
valid):

| Row | Valid (frozen) | Section 8 now | Proposed |
|---|---|---|---|
| Player recall and precision at IoU 0.5 | 0.922 and 0.947 (section 5.1, S2 at the thresholds of the other games) | at least 0.95 and 0.90 | at least 0.90 and 0.90. The 0.95 came from another count (95.7% held out in Project 1) and valid already misses it |
| Ball hit within one diameter; off the ball (share of GSR ball frames) | 0.678 (games 0.677, 0.615, 0.749); 0.109 (0.092, 0.149, 0.081) | at least 0.65; at most 0.20 | at least 0.65; at most 0.15, on test without Project 2's 11 clips; all of test reported too |
| IDF1, in-view switches | 0.630; 7.0 per min | set after step 1.8 | reported, no target (decision 4) |
| Cross-team transfers per person-minute | 2.21 (1.98 to 2.48 by game) | none | at most 2.5 (decision 4: the identity target) |
| Team purity median; shots under 0.8 | 0.967; 0 of 58 | at least 0.92; at most 10% | unchanged. Test was read for team purity in 2026-10 (H1, H1g): optimistic |
| Calibration error median and p90; valid coverage; over 5 m among valid frames | 0.61 m and 1.52 m; 99.8% of judged frames; 0.6% | at most 1.0 m and 2.5 m; at least 85%; at most 2% | unchanged. GSR coverage says nothing about real footage (NPL Victoria 43% valid) |
| U_pt (new) | 0.616 (0.473 to 0.688 by game) | none | reported, no target: no outside reference yet |

The test split is not read until the owner approves both the frozen configuration and
these targets.

**Owner decision at the checkpoint (2026-12-13).** Both approved as proposed: the engine
configs are frozen at `f6a8455` (merged with PR 227, `871cdb0`), and section 8's GSR rows
carry the proposed targets. Part B reads GSR test once at that configuration; Part C
follows.

**Part B results: GSR test, read once (2026-12-13 to 14).** `bench_frozen_test` at
`9cbbb64` (clean; engine configs and stage code equal to `f6a8455`, checked by diff),
results `outputs/eval/bench_frozen_test__9cbbb640e028.parquet`, judged targets in
`outputs/bench_test/frozen/bench.json`. Inputs: S2 on all 36,750 test frames (about 2.7 h on
MPS, cached), TVCalib on the 1 s key frames (CPU), the bench itself 14.5 min, peak RSS
3.4 GB. Detection lines at the operating thresholds chosen on all of valid (person 0.5,
ball 0.26), on every 25th frame (1,470 frames). Valid next to every line is
`bench_frozen_valid` at the same commit, which reproduces Part A.

| Row | Target (final) | Test pooled | Game 7 | Game 8 | Game 11 | Valid | Judged |
|---|---|---|---|---|---|---|---|
| Player recall | at least 0.90 | 0.920 | 0.933 | 0.885 | 0.944 | 0.922 | met |
| Person precision | at least 0.90 | 0.940 | 0.957 | 0.904 | 0.958 | 0.948 | met |
| Ball hit, without Project 2's 11 clips | at least 0.65 | 0.729 | 0.752 | 0.709 | 0.736 | 0.678 | met |
| Ball off, without the 11 clips | at most 0.15 | 0.099 | 0.063 | 0.100 | 0.136 | 0.109 | met |
| Ball hit and off, all of test | reported | 0.714, 0.100 | 0.738, 0.057 | 0.708, 0.095 | 0.697, 0.154 | | |
| IDF1; in-view switches per min | reported | 0.640; 7.5 | 0.647; 7.2 | 0.596; 10.2 | 0.677; 5.1 | 0.630; 7.0 | |
| Cross-team transfers per person-minute | at most 2.5 | 2.46 | 2.30 | 3.39 | 1.68 | 2.21 | met |
| Team purity median; shots under 0.8 | at least 0.92; at most 10% | 0.932; 0 | 0.907; 0 | 0.965; 0 | 0.934; 0 | 0.967; 0 of 58 | met |
| Calibration error median; p90 | at most 1.0 m; 2.5 m | 0.59 m; 1.47 m | 0.58; 1.53 | 0.70; 1.95 | 0.51; 1.08 | 0.61; 1.52 | met |
| Valid coverage; over 5 m among valid frames | at least 85%; at most 2% | 99.0%; 1.5% | 100%; 1.8% | 97.2%; 2.7% | 100%; 0.1% | 99.8%; 0.6% | met |
| U_pt | reported | 0.580 | 0.550 | 0.423 | 0.765 | 0.616 | |

All eleven targets are met pooled; no target was set per game. Also, pooled (valid in
brackets): U_pos 0.711 (0.707), position error median 0.74 m and p90 1.78 m (0.77, 1.82),
team U 0.830 (0.873), accuracy 0.944 (0.962), coverage 0.998 (0.985), impurity ceiling
4.6% (3.8%). Ball in metres against section 5.7's reference convention: hits with metres
0.696 (0.667), error median 0.93 m and p90 4.11 m (1.08, 3.57), within 2 m 79.9% (79.1%),
speed error median 0.71 m/s and p90 7.7 m/s (0.63, 7.3), ball speeds over the implausible
line 9.0% (6.9%). Keepers (G0, unreliable as decided): 48% of keeper rows with the right
team, 29% wrong, 20% unknown.

**Part C results: runtime and memory (2026-12-14).** `bench_runtime` at `9cbbb64`
(clean), engine at the frozen configuration, each window in its own process into a fresh
root under `outputs/bench_runtime/runs`, results
`outputs/eval/bench_runtime__9cbbb640e028.parquet`. All ten windows ran; none was
refused or replaced. Nothing else ran on the machine. **Ten 60 s windows, summed (600 s
of video):**

| | Seconds | Target |
|---|---|---|
| Cold, wall time | 5,268 (1 h 28 min; 8.8 times real time) | at most 3 h: met |
| Cold by stage | detect 3,929 (75%), calibrate 739, teams 345, motion 99, shots 96, ingest 17, track 11, ball 3, assemble 1 | |
| Warm, wall time | 8.9 (every stage a cache hit) | at most 10 min: met |
| Largest peak RSS of one window | 2,142 MiB cold, 220 MiB warm | at most 16 GB: met |

Detection runs at 0.26 s per frame on 1,500 frames per window, as section 5.1 measured.
Ten short runs load the models ten times and cannot show memory growth over one long run;
the final segment's run (step 2.6) is the real check.

Coverage per window (a first look; no error is claimed):

| Window | Main-camera share | Calibration valid of main-camera frames | Key frames accepted |
|---|---|---|---|
| Azerbaijan `01527` | 88.5% | 92.2% | 41 of 54 |
| Azerbaijan `02214` | 14.0% | 100% | 9 of 9 |
| Belarus `01348` | 100% | 5.0% | 1 of 60 |
| Belarus `01954` | 96.8% | 15.6% | 3 of 60 |
| Estonia `01728` | 77.5% | 74.3% | 22 of 47 |
| Kazakhstan `01565` | 83.9% | 97.0% | 42 of 51 |
| Lithuania `01563` | 93.9% | 100% | 56 of 58 |
| NPL Victoria `01825` | 100% | 71.9% | 24 of 60 |
| Serbia 2 `01609` | 100% | 96.7% | 47 of 60 |
| Venezuela `01542` | 100% | 95.2% | 57 of 62 |

**Deviations.** D-identity: on test the team identity check disagreed on SNGS-126, 131 and
197 (kit against the half rule); by eye on contact sheets (`outputs/bench_test/identity/`)
all three have left and right swapped against their neighbours, so all three take the kit
side (`bench_teams_test.yaml`, `checked`), as SNGS-092 on valid; decided before any score
was read. D-label: `bench_calibration` named every split "valid" in its clip info; the
label now follows the split (cache keys unchanged). D-fits: TVCalib on test fits only
the 1 s key frames the frozen `calibrate` reads (`fit_every: 25`), not every fifth frame
as on valid; the frozen configuration reads nothing else. D-ball-metres: the first
reading left the ball in metres out (the assembly's ball scoring was off, as in Part A,
which had no GSR balls); fixed in `1f29e92` and both splits rerun from the caches at that
commit (`bench_frozen_*__1f29e925a900.parquet`); every other number is identical. No
setting changed after the reading.

**Leakage, as read.** Every choice was made on valid. Leaving out Project 2's 11 clips
raises ball hit (0.714 to 0.729): the chain does not read better on the clips it was
designed on. Team purity, read on test in 2026-10, is lower on test than on valid (0.932
against 0.967). Detection on S0's home ground and calibration with a loss guard set on
every split stay optimistic by construction. Three test games: per-game spread, no
interval.

**Findings for the owner.**

1. GSR test passes every final target, and its U_pt (0.580) is 3.6 points under valid's,
   inside valid's spread by game (0.473 to 0.688). Nothing suggests the selection was
   tuned to valid beyond that.
2. Game 8 is weak everywhere: player recall 0.885, cross-team transfers 3.39, in-view
   switches 10.2, 2.7% of valid frames over 5 m, U_pt 0.423, ball within 2 m 68.7%. Taken
   alone it would miss three targets. Checked by eye after the merge (follow-up below).
3. Detection is 75% of cold time and calibration 14%. At 8.8 times real time, a full
   match (about 95 min) takes about 14 h cold on the M5 Pro; v0.2's 10 min target holds.
4. Calibration coverage on real footage is the open risk. On both Belarus windows TVCalib
   fails the loss guard on 51 to 54 of 60 key frames (median loss 0.13 to 0.14 against
   0.011 to 0.020 elsewhere), so 5% and 16% of main-camera frames are valid. One frame of
   each by eye: a low camera close to the touchline, an artificial pitch at night, few
   markings in view and extra goals and markings beside the pitch. Estonia and NPL
   Victoria lose about a quarter. GSR's 99% says nothing about such grounds. The
   follow-up below corrects the cause: the markings are visible, the segmenter
   mislabels them.
5. Azerbaijan `02214` is 14% main camera by the shots stage; not checked by eye.

**Follow-up: game 8 and Belarus checked by eye (2026-12-14, after PR 228 merged).**
Diagnosis only. No setting changed and nothing was reread for a score. The frozen arm was
recomputed per clip from the Part B caches; the pooled values reproduce Part B (game 8
U_pt 0.423). Sheets, tables and scratch scripts are in `outputs/bench_test/findings/`
(not committed).

*Belarus (findings 4).* The guards are right; TVCalib's segmenter is the cause.

- All 120 key frames of the two windows drawn with their raw fits. Every loss-guard
  rejection on the sheets is wrong by eye, and so are the four consistency-guard
  rejections looked at (`01348` frames 51, 101, 226 and 351, loss 0.010 to 0.017).
- Of the four accepted keys, three look right (`01348` 1476, `01954` 913 and 938). One is
  wrong: `01954` frame 226, a blurred replay, where the fit draws a penalty area on empty
  grass (loss 0.004).
- The earlier reading "few markings in view" was wrong. `01954` frames 1 to 201 show the
  centre circle and the halfway line clearly, and TVCalib still fails (loss 0.17 to 0.56).
  The segmenter gives the lines the wrong classes on this low camera. In frame 1 the
  halfway line comes out as "Side line right" (a goal line), and in frame 101 "Middle line"
  is missing. With wrong classes no camera fits, so the loss is high.
- The camera prior is not the cause. TVCalib's prior (camera 40 to 110 m from the centre
  line across, 5 to 40 m high) against a low, near one (36 to 60 m, 2 to 14 m high, pan
  up to 60 degrees): 14 of 120 key frames under the loss guard either way, median loss
  0.142 and 0.159 against 0.149 and 0.126. The rerun in one batch of 120 reproduces the
  stage's losses closely, not exactly (correlation 0.95 and 0.89; the batch differs).
- The shots stage counts replays and transition wipes in `01954` as main camera (frames
  476 to 601 carry a "RePlay" overlay; 476 and 638 are wipes). This is section 9's risk 5,
  and here it gave the one false accept.

*Game 8 (finding 2).* Teams are not the problem (purity median 0.965, the best of the
three games; team wrong 4.1% of U_pt rows). Two things are.

1. Accepted wrong calibrations on midfield views. Of game 8's 482 accepted key frames
   with GSR error, 7.1% are over 2 m and 2.7% over 5 m. Game 7 has 4.1% and 0.9%, game 11
   0.7% and 0, and valid's games at most 5.7% and 0.7%. Over 5 m: 434 of 13,104 judged
   valid frames in game 8, 186 of 11,697 in game 7, none in game 11. They sit in five
   clips (SNGS-136, 138, 143, 144, 148); without them game 8's U_pt is 0.556, not 0.423.
   The typical view shows only an arc of the centre circle and the far touchline. Here
   the segmenter labels the lines correctly (checked on four frames). Two features do
   not fix the camera, so TVCalib returns a wrong fit with a low loss (0.013 to 0.020) and
   places a penalty area on empty grass. Consecutive keys are wrong in the same way, so
   the consistency guard passes them (SNGS-148 keys 426 to 476: 13 to 16 m off). The
   same class confusion as on Belarus also occurs on GSR: SNGS-143 frame 1 shows the
   halfway line labelled as goal posts and small area (loss 0.56, rightly rejected).
2. Cross-team transfers come from crowded goalmouths at set pieces, far from the camera
   (SNGS-135, 136, 142 and 145: 6.0 to 8.6 per person-minute; player recall 0.75 on
   SNGS-135 and 142, in one frame 11 of 17 people). The mean over game 8's clips is 3.3
   with them and 2.2 without. SNGS-145 also blurs on a fast pan. These are the scenes
   the set-piece work cares about most, and the pooled numbers hide them.

*Leakage.* The test split was read once at `9cbbb64` for Part B. This follow-up looked
at test clips frame by frame after that reading. Any fix below must be chosen on GSR
valid. A later reading of test is a second reading and must be reported as such.

*Options for the owner (none decided).*

1. A feature guard on key frames: refuse a fit whose segmentation has too few distinct
   line classes, or no straight line besides the far touchline. The TVCalib wrapper
   exports only the homography and the loss, so the segmentation would have to be
   exported first. Tune on valid. Expected to help game 8's midfield views, not Belarus.
2. Belarus-type grounds: a fit that ignores the segmenter's classes, another line
   detector, or treating such grounds as out of scope for v0.2 with the coverage loss
   stated. New calibration models are deferred (section 10), so the first two need an
   owner decision.
3. Replays: the one false accept on Belarus came from a replay that the shots stage
   counted as main camera (section 9, risk 5; section 10 defers a replay detector unless
   leakage is material).
4. Report detection and identity on crowded goalmouth frames as their own line, so that
   set-piece weakness is visible instead of averaged away.

*Owner decisions on the options (2026-12-15, with the Phase 1 closure).*

1. Feature guard: recorded as a targeted follow-up candidate, not a Phase 1 change.
   Accepted low-loss but geometrically ambiguous midfield fits are a real reliability
   problem. No new calibration model and no segmentation infrastructure before Phase 2.
   First check whether the existing TVCalib wrapper can expose enough segmentation
   evidence with a minimal change (done, section 5.9); propose the design and its
   evaluation on development data; implement before possession only if possession would
   otherwise give materially unreliable results. The frozen configuration stays
   reproducible. Any change informed by the game 8 look is post-test development, and a
   later GSR test reading is a second reading, not an independent confirmation.
2. Belarus-type grounds: the current calibration does not reliably support this camera
   domain. TVCalib is not replaced, no pitch-line detector is trained and no second
   calibration pipeline is built in this cycle. The supported camera conditions and the
   coverage limits are documented (section 5.9, README). Possession must be able to use a
   separately validated image-space fallback, or return unknown, where no reliable
   pitch position exists; image-space estimates are never presented as pitch metres.
3. Replays: directly relevant to possession statistics. Step 2.1 separates live play,
   replays, close-ups, unobserved play and stoppages. Replay leakage is measured on
   annotated development footage before deciding on a replay detector. A main-camera
   shot is not evidence of live play.
4. Crowded goalmouths: approved as a separate reporting line for detection and tracking.
   No detector or tracker optimisation cycle for them now; the findings are kept for the
   set-piece and model optimisation work.

### 5.9 Phase 1 closure (2026-12-15)

Status: Phase 1 accepted by the owner on 2026-12-15 at the level of its approved pooled
component and runtime criteria (sections 5.8 and 8). This is not a claim that the engine
generalises to any football footage, and no possession accuracy has been measured. Branch
`phase1/closure` (off `refactor/match-intelligence` at `35ec337`), PR into
`refactor/match-intelligence`; the Phase 1 integration into `main` waits for the owner.

**State checked (2026-12-15).** `origin/refactor/match-intelligence` at `35ec337` (PR 229
merged), no open PRs, clean main checkout. `main` is one commit ahead of the branch point
(`9106f3a`, the deletion of this file, 2026-12-11, made while the plan lived on the
research branches) and 70 commits behind. This branch merges `main` and keeps this file
(`eb0882c`); nothing else differed, so the integration PR is conflict-free once this PR
is in. Nothing was force-pushed.

**Frozen configuration, checked against the files, not restated.** The engine configs
(`configs/engine_npl_vic_03469.yaml`, `configs/engine_venezuela_01542.yaml`) and every
stage module under `src/bfcv/engine/` are unchanged since `f6a8455` (`git diff f6a8455`
touches only the benchmark harness: `bench_frozen.py`, `bench_runtime.py`, the `*_test`
configs, the ball-in-metres fix in `bench_pipeline.py` and a split label in
`bench_calibration.py`). The two engine configs differ only in the video and the header
comment. What they carry:

| Component | Arm | Where in the config |
|---|---|---|
| Detection | S2, RF-DETR M fine-tuned on A6 at 1120, every box from score 0.01 | `detect.arm` (`sha256: b2cac9dd…`) |
| Player tracking | K0b, OC-SORT, buffer 1 s, high threshold 0.4, reset per shot | `track` |
| Camera motion | C1, people and ball masked; calibration only | `motion` |
| Ball | B1a, the chain in image pixels, no position without a box | `ball` (`gap_fill_max_s: 0.0`, `gap_check_diam: null`) |
| Teams | T3, DINOv2-small and colour, one fit per run, `margin_min` 0.2, no keeper or referee rule | `teams` |
| Calibration | TVCalib key frames every 1 s, P2 blend, loss 0.024, consistency 2 m, carry at most 2 s | `calibrate` |
| Calibration motion check | M0 (none) | `calibrate.motion_check: false` |
| Assembly | L0 (no linking), no player gap fill, velocity 1.0 s, interim `air_ratio` 2.0 | `assemble` |

Some header comments in those configs still say "until step 1.8". They are left as they
are: editing a frozen file for its comments is not worth the doubt it raises.

B1c and B1d stay reproducible ball alternatives for step 2.3: both are settings of the
same ball stage (`gap_fill_max_s`, `gap_check_diam`), with grids in
`configs/bench_ball_gaps.yaml` and results in
`outputs/eval/bench_ball_gaps__12ee775b8092.parquet`. Their grid point is taken by
section 5.4's rule on GSR valid before possession reads them.

**Results checked.**

- GSR test: `outputs/bench_test/frozen/bench.json` (commit `1f29e92`, clean) holds the
  eleven judged values of section 5.8, all met, equal to the table there.
- GSR valid, rerun from the caches at `35ec337` (clean):
  `bench_frozen_valid` (about 20 min, results
  `outputs/eval/bench_frozen_valid__35ec3379aef3.parquet`). All 344 rows match
  `bench_frozen_valid__1f29e925a900.parquet` exactly except timings and peak memory: the
  same eleven judged values (player recall 0.922, precision 0.948, ball hit and off
  without the 11 clips 0.678 and 0.109, transfers 2.21, purity 0.967, calibration 0.61 m
  and 1.52 m, coverage 99.8%, over 5 m 0.6%) and U_pt 0.616.
- Runtime: `outputs/eval/bench_runtime__9cbbb640e028.parquet` is on disk; not rerun (a
  cold rerun takes 1.5 h and needs a fresh output root).

**Regression suite at this branch (2026-12-15, M5 Pro, without `BFCV_WORKSPACE`).**

| Check | Environment | Result |
|---|---|---|
| CI research job, locally | `uv sync --locked --group research --group rfdetr` | 2,143 passed, 4 skipped, 25 deselected (golden); no engine test skipped. Skips: RF-DETR weights, `pycocotools`, the SigLIP cache, `pytorch_lightning` |
| CI product job, locally | `uv sync --locked` | 841 passed, 9 skipped; no research package installed; `bfcv --help` starts |
| Set-piece goldens | workspace `data/golden` | 55 passed (`-m "golden and not slow"`) |
| Licence check | `uv sync --locked --group rfdetr --group embedding` | `licence check: ok` |
| Ruff | | check and format clean |

The firewall (`tests/test_import_firewall.py`) and the wheel test (`tests/test_wheel.py`)
are part of both jobs and pass. Set-piece baseline: against `v0.1.0-setpiece-baseline`
(`6225afc`) the frozen app's modules differ in one comment (`pilot/briefing.py`) and in
`tracklets.associate`, which takes an optional distance function with the old pitch
distance as its default; the goldens pass.

**CI.** `.github/workflows/ci.yml` ran on `main` only, so no research PR since 213 had CI.
Change: push and pull request triggers on `main` and `refactor/match-intelligence`. All
three jobs (product, research, licences) run unchanged on both. The research job is the
one that runs the engine's tests (locally 2,143 tests with every engine module, see
above); the product job runs the firewall without research packages. CI reads no
footage, weights, credentials or benchmark outputs: tests that need them skip, and
goldens are skipped because `data/golden` is not in git. Stacked PRs whose base is
another step branch get CI only once retargeted onto `refactor/match-intelligence`.

**Calibration feature guard: what the wrapper can expose (inspection, no change made).**
TVCalib runs as a subprocess, `$TVCALIB_DIR/run_inference.py`, which writes `calib.json`
with the homography and the loss only. Inside that script the segmentation is already
reduced to what a guard needs: `keypoints_raw`, one dictionary per image from line class
(for instance `Middle line`, `Side line top`, `Circle central`, `Big rect. left main`) to
the extremity points of that line found in the mask. It is computed and then dropped. A
guard needs no new model and no new segmentation code: writing those per-class point
lists next to `calib.json` (a sidecar file, so `calib.json` and its parser stay as they
are) is a change of a few lines. Two caveats:

1. `run_inference.py` is not under version control: it is an untracked file in the
   TVCalib checkout (`git status` there shows it and two modified files). The calibration
   stage therefore depends on a script no commit pins. Recommendation, independent of the
   guard: copy it into `tools/` beside `tools/tvcalib_optim.py` (MIT, with its notice) or
   record its SHA-256 in `run.json`.
2. The cached fits (`outputs/bench_calibration/fits`, the runs' `fits__*.parquet`) have
   no class evidence. Evaluating a guard means running segmentation and line extraction
   again on the key frames, not the 2,000-step optimiser. On the 1 s key frames of GSR
   valid (about 1,740 frames) that is about 20 min on CPU.

*Proposed guard (G-feat), not implemented.* On each key frame, from the extracted line
classes: refuse the fit when there is no straight line across the pitch (`Middle line`, a
goal line, the front line of a penalty or goal area) or no straight line along it (a
touchline, a side of a penalty or goal area), or fewer than `k` classes in all. Circles do
not count towards either direction. Game 8's failures (an arc of the centre circle and the
far touchline) fail the first condition; a midfield view with the halfway line passes. The
guard is a refusal only: a refused key is invalid and propagation and carry work as today.
`k` from {2, 3, 4}, the direction rule on or off.

*Proposed evaluation.* On GSR valid only, from the rerun segmentation and the cached fits:
accepted keys over 2 m and over 5 m, valid coverage, U_cal and U_pt, held out by game
(LOGO), as sections 5.6 and 5.8. Rule fixed before the run: adopt the simplest setting
that halves the share of accepted key frames over 5 m on valid while costing at most 2
points of valid coverage on valid and on the main-camera frames of the ten runtime
windows; otherwise not adopted. The engine configs stay at `f6a8455` unless the owner
approves; a guarded configuration gets new config names. A later GSR test reading is a
second reading. Expected to help game 8's midfield views, not Belarus.

*Timing.* Not before step 2.2. Recommendation: build the possession engine on the frozen
configuration; in step 2.3, check whether wrong attributions or wrong out-of-play states
cluster on frames whose calibration comes from a key without a cross line. Implement the
guard then, if they do. Possession compares distances within one frame through one
homography, so a wrong fit hurts its out-of-play test (absolute position) more than its
player-to-ball test (relative distance near the ball).

**Supported camera conditions (measured, v0.2).** Elevated main broadcast camera near the
halfway line, pitch lines visible, 25 to 60 fps constant frame rate, 1080p. GSR (SoccerNet
broadcast): valid coverage 99%. Stream windows: Kazakhstan, Lithuania, Serbia 2,
Venezuela and Azerbaijan `01527` 92 to 100% of main-camera frames; Estonia and NPL
Victoria 72 to 74% (close midfield views fail TVCalib); Belarus 5 and 16% (low camera near
the touchline, artificial pitch at night, segmenter mislabels the lines). Not supported:
low or touchline cameras, tactical or fixed cameras (SoccerTrack's panorama has its own
homography and is not run through TVCalib), variable frame rate video (refused by ingest).
Where calibration is invalid, `tracks` and `ball` keep image positions with null metres.

**Crowded goalmouths (approved reporting line, not implemented).** Definition fixed now,
before any reading: a GSR frame is crowded when at least 8 annotated people (players and
keepers, from GSR's pitch positions) stand inside one penalty area. Lines: player recall
and precision on those frames, cross-team transfers per person-minute and in-view switches
on those frames, next to the pooled line, by game. Read on valid; on test only as part of
a reading made for another reason, and then labelled as a second reading.

**Branches after the gate (proposed).** 1. This PR into `refactor/match-intelligence`.
2. PR `refactor/match-intelligence` into `main` (the phase gate, owner decision 3), a merge
commit, no squash, so the step history stays. 3. Tag `v0.1.1-phase1` on the merge commit
(optional; `v0.2.0` stays for the milestone). 4. Fast-forward `refactor/match-intelligence`
to `main` (no force needed) and keep it as the Phase 2 integration branch; each Phase 2
step branches from it (`phase2/...`), one PR per step, as in Phase 1. Step 2.1's documents
are on `phase2/possession-definitions`, stacked on this branch until the gate.
Leftover local Phase 1 worktrees and branches whose remotes are gone can be removed after
the gate (owner's call; none is deleted here).

**Remaining limitations carried into Phase 2.** Game 8's accepted wrong midfield fits;
Belarus-type grounds; replays and wipes counted as main camera; crowded goalmouths; S2 has
no keeper class and keepers are about half right; `air_ratio` 2.0 flags 8 of 22 airborne
balls in section 5.7's by-eye sample; the velocity window 1.0 s is circular; S2's labels come from
Soccana, trained on SoccerNet, so GSR numbers are optimistic for S2 as for S0.

### 5.10 Possession definitions and the development benchmark (step 2.1, 2026-12-15)

Status: approved by the owner on 2026-12-15 (decisions 2.1-1 to 2.1-7 below, as
proposed); merged as PR 232. Written before any possession code or output existed. The
definitions are `docs/possession.md`; the annotation instructions
`docs/possession-annotation.md`.

**What it settles.** Section 6's clarification of 2026-12-11 (four states, the
denominator, replays). `docs/possession.md` separates three dimensions: what the video
shows (live, replay, other view, unknown), what the match and ball do (play state, ball
observation, ball height, ball control) and who has the ball (controller track, team
possession A, B, contested, unattributed, unknown, none). It fixes how possession starts,
persists through passes, flights and short loose phases, changes and ends; contested,
missing and false balls; cuts (a reset, nothing bridged); identity changes; unknown teams;
keepers and referees; the evidence hierarchy (spatial, image fallback with its own bar,
unknown); one duration partition that sums to the source duration; and the evaluation.

**Development benchmark (step 2.3), as proposed.**

- References: owner annotations of 17 development windows (two earliest windows of each of
  the eight matches ingest accepts, plus NPL Victoria `03469`; 17 min), chosen by rule
  before any possession output; SoccerTrack v2 events converted to last-touch intervals
  (`docs/possession.md`, 7.1), with the warning that its ball track is interpolated
  between the same events.
- Conditions: G, ground-truth inputs on SoccerTrack v2 (logic only, fixed camera); E, the
  frozen engine's tables on the broadcast windows against the annotations.
- Arms: P0 nearest player, P1 the reel's rule (45 px for 40 frames), P2 the engine in
  spatial mode, P3 with the image fallback if it passes its bar.
- Tuning: leave one match out (eight broadcast matches; nine SoccerTrack matches, 128057
  held out). The final segment and 128057 are not read until step 2.6.
- First measurement, from annotation pass 1 alone: replay leakage of the shots stage
  (reference replay and other-view time called `main_wide`). Under 2% of live-view time:
  no replay detector is proposed.

**Owner decisions (step 2.1), approved 2026-12-15.** 2.1-1 to 2.1-5 at the end of
`docs/possession.md` (video states; possession rules; denominators; the `possession`
contract replaced before its first producer, without a version bump; evaluation), and:

6. **2.1-6 Annotation.** `docs/possession-annotation.md`: the 17 windows, two passes,
   three CSV files under `data/annotations/possession/` (not in git), the conventions for
   ambiguous situations, the final segment's labels written before its run and hashed.
7. **2.1-7 Section 8's possession rows** as amended below: all-interval accuracy and wrong
   confident attribution added so abstention cannot raise the score, replay leakage added,
   and the unknown share defined on the reference's live-view time.

### 5.11 Possession engine (step 2.2, 2026-12-15)

Status: done. PR 233 (`phase2/possession-engine`, off `refactor/match-intelligence` at
`72be825`) merged by the owner on 2026-12-15; the ten interpretations below approved as
written.

**What changed.** A `possession` stage (`src/bfcv/engine/possession.py`, version 1) reads
`frames`, `shots`, `tracks` and `ball` and writes `possession`, one row per processed
frame, as `docs/possession.md` defines it, in spatial mode (arm P2). It runs no model; its
cache key covers its 14 thresholds, so a new threshold reruns it alone. The contract's
`possession` table is replaced by section 8 of `docs/possession.md` (decision 2.1-4), with
cross-column rules: non-live frames carry no possession, play or ball state; team `none`
on a live frame exactly when play is stopped; evidence mode `none` exactly when no team
value is decided; a controller exactly on player control; contested team exactly on
contested ball control; `dur_s` over 0.

Each live shot runs on its own (4.7), in three passes: false balls (4.5), control and
contest intervals with hysteresis and back-dating (4.1, 4.4, 4.8), then team possession,
play state and evidence (4.2, 4.6, 4.9). The module docstring states the rules as coded.

**Files.** `src/bfcv/engine/possession.py` (new), `src/bfcv/engine/schema.py` (contract),
`src/bfcv/engine/run.py` (stage registered), `tests/test_engine_possession.py` (new),
`tests/test_engine_schema.py`, `tests/test_engine_run.py` (the stand-in stage's columns),
`tests/import_graph.py` (the stage is engine core: core dependencies only).

**Reused.** The stage runner and its cache, the contract tables, the assembly stage's
`projection_reliable` (so `air_ratio` 2.0 and `v_flight` 25 m/s stay in one place).

**Tests (fixtures, synthetic).** 36 scenario tests build contract tables from positions in
pitch metres over time and run the stage's function: dribble; back-dated control; a fast
ball passing a player; referees; an airborne ball near a player; completed pass;
interception; loose ball beyond its limit; clearance in the air within and beyond its
limit; a 50-50 contest; a challenge on a player in control; a contest that leaves both;
a cut with a loose ball and with control; short and long ball gaps; invalid calibration;
a new track on the controller; controllers of unknown team; a ball beyond the touchline
and a throw-in; a short excursion beyond the line; static and jumping false balls; play
state without evidence; durations; views; parameters; the stage through the runner's
context. Eight rules were broken one at a time (back-dating, gap hold, flight limit,
contest only without control, track handover, static rejection, relative speed,
stoppage): each broke at least one test. 11 new contract tests. Full fast suite: 2,188
passed, 24 skipped.

**Real footage, invariants only.** The ten runtime windows' existing tables (step 1.8 Part
C, `outputs/bench_runtime/runs`) went through the stage's function in memory: every table
valid, 1,500 rows each, durations summing to the source duration exactly; 2.7 s for 600 s
of video. No possession value was printed, saved or looked at, and none is reported here:
all ten are annotation development windows, and section 1 of
`docs/possession-annotation.md` keeps possession output away from them until the owner has
labelled them. For the same reason the two engine configs (`engine_npl_vic_03469`,
`engine_venezuela_01542`) get no `possession` stage in this step; step 2.3 adds it after
annotation pass 2.

**Interpretations (where `docs/possession.md` is silent or loose), for the owner to confirm
or overrule.** Each is one place in the code.

1. An invalid calibration on a frame with a ball holds every state for `t_gap_max`, like a
   missing ball, then turns possession `unknown` (`calibration_invalid`). Section 4.2 can
   be read as `unknown` at once; holding avoids a reset on a one-frame flicker.
2. A frame with a ground ball in metres but no player in metres is evidence-free like a
   missing ball (`no_candidate`).
3. The loose limit runs from the end of the last control or contest (4.4 says possession
   "continues under the loose limit" after a contest, not from when). Once the ball has
   been in the air since the last control, the flight limit (4 s) covers the whole phase,
   landing included; otherwise a 3 s flight that lands would be `unattributed` at once.
4. A contest is established only while nobody controls the ball ("neither has established
   control alone", 4.4): an opponent challenging a player in control does not make the
   ball contested; possession changes when the ball leaves the controller (`r_exit`,
   `t_exit`) and the opponent establishes control, or the opponent wins it outright while
   the controller is beyond `r_contest`. A contest ends when the ball is beyond `r_exit`
   from both teams for `t_exit`, or someone establishes control.
5. "Moving" in 4.6 is a ball speed of at least `v_moving` (new threshold, 1.0 m/s), with
   the ball's metres inside the pitch.
6. A controller whose track vanishes without a successor (4.8) keeps control for
   `t_gap_max`, then loses it from the frame after it was last seen.
7. False balls: the static test measures one diameter of the run's first box and needs no
   player within `r_exit` in metres on any frame of the run; the speed test compares ground
   balls only (an airborne projection is not a position), from the last accepted one with
   no time limit, so a false first ball stops blocking once the elapsed time makes the
   true one reachable.
8. Ball height: an observed ball without metres is `unknown`, not `in_flight` as 3.2's last
   clause reads; spatial mode treats such frames as evidence-free either way, so no
   possession value changes. Non-live frames keep the raw observation (`observed` or
   `missing`, never `rejected`): `ball_obs` has no `unknown` value.
9. A gap frame's reason is its gap code (`ball_missing_hold`, `ball_rejected`,
   `calibration_invalid`, `no_candidate`) even inside a held control or contest; the team
   value shows what was held.
10. `conf_raw` is null throughout: no rule score is defined yet.

**Deviations.** The module is `src/bfcv/engine/possession.py`, a stage, not
`src/bfcv/possession.py` (section 3): it gets the runner's content-addressed cache and
stays out of the wheel with the engine. Not in this step: the image fallback (P3; step
2.3 measures its bar), arms P0 and P1 (step 2.3), restart rule 2 of 4.6 (allowed by 4.6),
exports (step 2.4).

**Remaining limitations.** No replay is ever `replay` (risk 5). The interim `air_ratio`
misses most airborne balls (4.3), so headers and long balls will often look like ground
balls passing players; fast ones fail `v_rel`. Keepers holding the ball in their hands
(4.10). Two teammates alternating as the nearest can delay control, as each frame's
winner starts its own streak. All thresholds are starting candidates.

**Recommended next step.** Step 2.3, in two parts so annotation does not block it:
condition G on SoccerTrack v2 first (the event conversion of 7.1, ground-truth inputs,
arms P0 to P2, leave one match out over nine matches, 128057 untouched), then condition E
once the owner's two annotation passes exist (replay leakage from pass 1 first).

### 5.12 Possession evaluation, condition G on SoccerTrack v2 (step 2.3, part 1, 2026-12-15)

Status: part 1 done. PR 234 (`phase2/possession-g`) merged by the owner on 2026-12-15;
decisions 2.3-1 to 2.3-3 approved as recommended (end of this section). The plan below was
committed (`b8da474`) before any possession accuracy was computed. Part 2, condition E,
waits for annotation.

**What was looked at before this plan.** (1) The ball arrays' `status` field (below,
diagnostic D1) on the nine development matches. (2) On 117092's first half only: the
stage at its starting candidates was run once to time it (16.5 s for 67,375 frames) and
to check that the inputs build; its state shares were seen (57% `unattributed`,
`loose_expired`), no accuracy. (3) On the same half, the distance from the ball to the
acting side's nearest player at the frames of touch events: median 1.25 m, within 1.2 m
on 45% of events, within 2 m on 78%, within 3 m on 94%. Both inputs are rounded to a 1.05
m by 0.68 m grid (release notes v1.2), which explains part of it. Finding (3) set the range of the
`r_enter` grid below.

**Data.** SoccerTrack v2 v1.2, nine matches (117092, 117093, 118575, 118576, 118577,
118578, 128058, 132831, 132877), both halves: 18 runs, about 1.2 million frames at 25 fps.
128057 is not read; the code refuses any match whose registry row has split `test`. 118578
set set-piece thresholds earlier (optimistic, reported apart). CC BY 4.0, registry rows
`soccertrack_v2_*`. Nothing from the dataset is committed.

**Inputs (condition G).** Per half, one run with one `main_wide` shot over the whole half
(fixed camera, no cuts, no replays): every frame `live`.

- `tracks`: GSR objects of role `player` and `goalkeeper` (the files hold no referees),
  GSR `track_id`, pitch metres from `bbox_pitch` (bottom middle, moved to the corner
  origin), team A for side `left`, B for `right`, per half. Velocities by the assembly
  stage's estimator at the frozen windows (players 1.0 s, ball 0.12 s).
- `ball`: the ball arrays' positions, `observed` where finite, `missing` where NaN. The
  ball's position is its true ground-plane position, so `projection_reliable` uses speed
  only (`v_flight` 25 m/s); there is no size signal. For the static test (4.5), image
  pixels are metres times 100 and the diameter 22 px (0.22 m): on a fixed camera a ball
  static in the image is static on the pitch.
- Extraction: the 2.7 GB GSR files are read once per half into a cache keyed by the
  files' fingerprints and the extractor's version.

**Reference: the event conversion of `docs/possession.md` 7.1**, with these readings where
7.1 is silent: an event's frame is its `frame` field; exact duplicates are dropped; the
reference starts at the half's first touch and ends at its last event, frames outside are
unreferenced and not scored; a touch followed by `OUT` or `GOAL` before any other touch
counts as a change (the side up to `t_ref_max`, then `unattributed`, until the stoppage
event); `BALL PLAYER BLOCK` is skipped entirely; the stoppage runs from the `OUT` or
`GOAL` frame to the frame before the next touch. Sides map to A (`left`) and B (`right`)
as the tracks do. Circularity (7.1): the ball is interpolated between the same events.

**Arms.** All read the same inputs and are scored by the same code.

- P0: per frame with an observed ball, the team of the nearest field player in metres.
- P1, the reel's rule, literally: a player gains possession on the 40th consecutive frame
  with the ball within 45 px of their foot point; the team holds until another player
  qualifies (the nearest, if several qualify on one frame); `unknown` before the first.
  Pixels: the ball's and the player's pitch positions through the match's released
  calibration (`soccertrack_calibration.to_video`), scaled to a frame height of 1,080 px
  (heights 1,080 to 1,906 px). The reel's resolution and frame rate are unknown: an
  assumption.
- P2, the stage (`possession_table`), spatial mode, at the starting candidates (P2-start)
  and tuned (P2-lomo).

**Grid (P2), fixed now.** `r_enter` in {1.2, 1.6, 2.0, 2.5, 3.0} m with `r_contest` =
`r_enter` (the definition); `r_exit - r_enter` in {0.8, 1.6} m; `v_rel` in {3, 5, 8} m/s;
`t_enter` in {0.12, 0.2, 0.4} s: 90 points, the starting candidates first. Fixed:
`t_loose_max` 2 s and `t_flight_max` 4 s (definitions; the reference's loose limit is
`t_loose_max` itself, so tuning them on it would be circular), `t_exit` 0.2, `t_gap_max`
0.5, `v_reject` 40, `t_static` 2, `m_out` 1.0, `t_out` 0.4, `v_moving` 1.0. Velocity
windows and `air_ratio` are not tuned here: their effect is a broadcast question, for
condition E.

**Selection rule, fixed now.** Leave one match out over the nine: for each held-out match,
the grid point with the highest pooled all-interval accuracy on the other eight; ties
within 0.0005 go to the lower wrong confident attribution, then to the earlier grid
point. P2-lomo is each match scored at its fold's point. The same rule on all nine gives
condition G's frozen setting, read once on 128057 at step 2.6 (section 8). It does not set
condition E's thresholds: those are tuned on the broadcast windows (7.2). All-interval
accuracy is the objective because abstention cannot raise it.

**Metrics** (`docs/possession.md` 7.3), time-weighted, per half, per match and pooled,
with and without frames within 0.2 s of a reference boundary: conditional accuracy,
all-interval accuracy, known-team coverage, wrong confident attribution, state accuracy
with its confusion matrix (P2's `none` on a live frame is `stopped`), team A share error
(each on its own coverage, and on the time both cover), transition timing (one-to-one
within 3 s, same direction; median and p90 offset; missed and spurious per minute of
referenced in-play time) and the `contested`, `unattributed` and `unknown` shares beside
the reference's. Section 8's comparison with P1 is on the frames where both decide.
Replay leakage does not apply (no replays). The breakdown by evidence mode and
calibration band is trivial here (all spatial, all valid) and is not reported.

**Diagnostic D1: the ball arrays' `status`** (not documented by the dataset; read from the
data). On M1 to M8 it takes 0, 1, 2 and 3 on every frame; on 132831 and 132877 it is 4
throughout. Read against the touch events: 0 after every `OUT` and before every restart,
1 and 2 follow one club each (the club, not the side: they swap at half time), 3 rare
(about 6% of frames). It looks like the data provider's own possession and dead-ball
flag. It is not the approved reference and selects nothing. Reported: the event
reference's agreement with it on reference A or B time, and the arms' accuracy against it
(1 and 2 mapped to A and B per half by the majority at touch events, 0 as `stopped`, 3 as
`unattributed`), labelled as an inferred reading.

**Deviation found before the run.** The registry gate refused 132831: its row has split
`test` (Project 1's detector test match), which 7.2 and the data list above missed. The
run uses the other eight matches (16 halves, leave one match out over eight); 132831 is
not read. Whether 132831 joins the development matches (its test status belongs to the
detector decision; this benchmark reads only annotations) or stays held out beside 128057
for step 2.6 is an owner decision.

**Planned outputs.** `src/bfcv/engine/possession_eval.py` (metrics, arms P0 and P1; reused
by condition E), `src/bfcv/engine/bench_possession_g.py` (inputs, event conversion,
grid, selection), config `bench_possession_soccertrack`, tests on synthetic events and
frames. Outputs under `outputs/bench_possession_soccertrack/` (not in git).

**Results (run at `ea872ae`, 2026-12-15).** Eight matches, 16 halves, 12.5 h referenced,
8.4 h of it reference A or B, 2,404 reference transitions (4.2 per in-play minute). 90
grid points on 16 halves in 354 s wall on 14 processes (the stage takes about 2 s per half
after the candidate grouping was vectorised; output identical, checked on a shuffled real
half and by the 36 stage tests). `outputs/eval/bench_possession_soccertrack__ea872aeedade.parquet`,
`outputs/bench_possession_soccertrack/` (decisions, per-frame predictions, card).

*Selection.* Every fold, and all eight together, picks grid point 70: `r_enter` 2.5 m,
`r_exit` 4.1 m, `v_rel` 8 m/s, `t_enter` 0.12 s. Two of the four sit at the edge of the
grid (`v_rel` at its largest, `t_enter` at its smallest), so the optimum may lie beyond
it. These values fit the dataset's inputs (positions rounded to a 1.05 m by 0.68 m grid,
an interpolated ball) and are not broadcast thresholds.

*Pooled, time-weighted (P2-lomo: each match at its fold's point).*

| Metric | P0 | P1 | P2-start | P2-lomo |
|---|---|---|---|---|
| Conditional accuracy | 0.764 | 0.754 | 0.928 | 0.881 |
| All-interval accuracy | 0.764 | 0.751 | 0.301 | 0.779 |
| Known-team coverage | 1.000 | 0.996 | 0.324 | 0.884 |
| Wrong confident attribution | 0.236 | 0.245 | 0.023 | 0.105 |
| State accuracy | 0.514 | 0.506 | 0.278 | 0.559 |
| Team A share error, mean and max over halves (points) | 7.0, 22.4 | 6.3, 22.3 | 5.4, 14.7 | 4.1, 14.3 |
| Transition offset median, p90 (s) | 0.44, 1.56 | 1.28, 2.60 | 1.20, 2.56 | 0.88, 2.32 |
| Missed, spurious transitions per minute | 0.4, 60.8 | 2.3, 6.5 | 3.4, 1.3 | 1.6, 5.0 |
| Predicted unattributed, contested, unknown share | 0, 0, 0 | 0, 0, 0.003 | 0.55, 0.01, 0.11 | 0.12, 0.04, 0.04 |

Without frames within 0.2 s of a reference change, every accuracy moves by under one
point (P2-lomo conditional 0.887, all-interval 0.788): boundary jitter is not the error.
By match, P2-lomo's conditional accuracy runs from 0.859 (118577, 118578) to 0.919
(132877), all-interval from 0.717 (118577) to 0.827 (132877); 118578 (used for set-piece
thresholds) is not better than the rest.

*Section 8 preview (development only; the reading is 128057 at step 2.6).* On the frames
where both decide, P2-lomo 0.881 against P1 0.763: 11.8 points above P1 and over 0.80.
By match it is above P1 everywhere, by 8.9 to 21.8 points, but by 10 or more in only five
of eight (117093 9.7, 128058 9.4, 118578 8.9): one held-out match can miss the 10-point
bar by chance. Share error: mean 4.1 points, but 118576 13.4 (14.3
and 12.6 by half) and 118575's first half 8.2. Transition median 0.88 s, within 1.0 s.

*Findings.*

1. **The starting candidates abstain on two thirds of possession time** (coverage 0.32,
   55% `unattributed` from `loose_expired`): on these inputs the ball is within 1.2 m of
   the acting side at only about half of the touch events, so control is rarely
   established. Tuned, the stage gains 48 points of all-interval accuracy, mostly by
   coverage; conditional accuracy falls from 0.93 to 0.88. Condition E must be tuned on
   its own data: these thresholds describe the dataset's rounding, not footballers.
2. **Where P2-lomo is wrong**, by its reason code on reference A or B time: control held
   (33 of 53 min wrong), then a loose ball within its limit (15 min), then a change of
   control too early or late (3 min). Its abstentions are contests (26 min) and expired
   loose balls (24 min); rejected balls 5 min (a static ball with nobody near, all true
   balls here). A wrong `control_held` is a player standing near the ball's line while
   the provider credits the other side: with no height signal here, passes and clearances
   in the air pass players as ground balls (4.3).
3. **Stoppages are mostly not seen.** Reference stopped time (23% of referenced time; the
   ball out, free kicks, goals) is called A or B on half of it and stopped on 7%: rule 1
   of 4.6 needs the ball beyond a line, and a foul leaves it on the pitch. This inflates
   the predicted team time and the share error, not the conditional accuracy. Restart rule
   2 is the candidate, judged on condition E.
4. **Share error grows with a lopsided match.** 118576's reference share is 22% and 77% by
   half; P2 says 37% and 64%. Errors in both directions pull a share towards 50%, so a 4
   point mean hides 13 points on the most one-sided match. Section 8's 5-point row on one
   match (128057) depends on how one-sided it is.
5. **P0 and P1 are close** (conditional 0.76 and 0.75): P1's 40-frame streak buys stable
   transitions (6.5 spurious per minute against 60.8) but not accuracy.
6. **D1, the ball arrays' `status`, agrees with the event reference**: on the time both
   call A or B, 98.4% agreement, covering 93.3% of status A or B time; transition median
   0.08 s. The arms score within 1.5 points of their event scores against it. The
   conversion of 7.1 is therefore consistent with the provider's own possession flag; and
   that flag (M1 to M8 only; 132831 and 132877 carry 4 throughout) marks stoppages the
   events miss.

**Disclosed looks before the run.** Besides those listed at the top of this section:
132831's events and ball `status` were read once (the `status` survey) before the gate
showed its test split; no possession output exists for it.

**Owner decisions requested.**

1. **2.3-1 132831.** Add it to the development matches and rerun (10 min; its test status
   belongs to the detector decision) or hold it out beside 128057 for step 2.6 (two
   held-out matches instead of one). Recommendation: hold it out; the step 2.6 reading
   then rests on two matches.
2. **2.3-2 Grid edge.** Point 70 sits at the largest `v_rel` and the smallest `t_enter`.
   Either accept it as condition G's frozen setting (recommended: it only matters for the
   128057 reading, which tests the logic, and the gain from point 61 to 70 is 0.6 points),
   or fix an extended grid now (`v_rel` 12, no limit; `t_enter` 0.08, 0.04) and rerun.
3. **2.3-3 D1.** Report the `status` comparison beside the event reference at step 2.6 as
   a second, inferred reference (recommended), or drop it.

**Owner decisions (2026-12-15).** All three approved as recommended.

1. **2.3-1:** 132831 is held out beside 128057. Condition G's development matches are the
   eight above; step 2.6 reads 128057 and 132831 once each. The registry already refuses
   both (split `test`), and the config lists neither. The look at 132831's events and ball
   `status` before the gate (disclosed above) stays on record.
2. **2.3-2:** grid point 70 is condition G's frozen setting: `r_enter` 2.5 m, `r_exit`
   4.1 m, `r_contest` 2.5 m, `v_rel` 8 m/s, `t_enter` 0.12 s, the other parameters as fixed
   in the plan above. It is the same rule's choice on all eight matches (the plan said
   nine; 132831 is out). No extended grid is run. The setting is for the held-out reading
   of the logic only and is not a starting point for condition E.
3. **2.3-3:** at step 2.6, D1 is reported beside the event reference as a second,
   inferred reference, never as the approved one. It applies only to a held-out match
   whose `status` takes 0 to 3: 132831 carries 4 throughout (seen in the survey), so it
   has no D1 reading; 128057's `status` has not been read.

**Reading at step 2.6 (2.3-4, approved by the owner on 2026-12-15 as proposed).**
Section 8's condition G rows are read on the two matches pooled, time-weighted, as the
GSR test rows were read pooled, and each match is reported beside it. Conditional accuracy
and the margin over P1 are pooled on the frames where both decide; the transition median
is pooled over matched transitions; the share error, a per match quantity, is the mean of
the two matches' errors, each reported with its halves. Finding 4 applies: the share error
depends on how one-sided each match is.

**Next.** Condition E (part 2) waits for the owner's annotation passes of the 17
windows; replay leakage first, from pass 1 alone (7.4).

### 5.13 Possession exports and quality report (step 2.4, 2026-12-15)

Status: done, PR 236 merged. Interpretations 1 to 9 below approved by the owner on
2026-12-15 as proposed.

**What changed.** `src/bfcv/engine/exports.py` computes the three analyst exports of
`docs/possession.md` section 8 from the `possession` table and the `ball` table's
`calib_valid`, and nothing else: no model, no change to any possession value.

- `possession_spans.csv`: one row per maximal run of frames of one shot with one team
  possession value: shot, view state, value, first and last frame, start and end `t_s`
  (end exclusive), `dur_s`, start and end reason, spatial and image evidence shares, ball
  observed share, number of controller tracks. It is a contract table
  (`schema.POSSESSION_SPANS`) with partition rules: spans numbered in frame order, each
  starting on the frame after the previous one ends, never two adjacent spans of one shot
  with one value.
- `match_stats.json`: section 6.1's partition (R, O, V, P, T_A, T_B, C, U, K by name), the
  derived durations (S, L, I, unobserved, unknown, known-team), section 6.3's shares, each
  as value, numerator, denominator and the denominator's name, the excluded time
  itemised, `t_flight_max` and `t_loose_max`, every possession threshold, the run, the
  possession stage's cache key, the source's path, fingerprint, frame rate and kits, and
  the run's `commercial_status`. The scope sentence of 6.3 (observed live time of this
  segment only, no extrapolation) is in the file.
- `quality_report.json`: section 6.2's coverages of live view (ball observed, missing,
  rejected; calibration valid; spatial and image evidence), ball states inside possession
  (in flight, loose, missing, rejected, any), unknown time after cuts, seconds per reason
  code (all twenty, summing to the source duration), rejected balls and shot counts.

The runner (`run_engine`) writes the three files beside `run.json` after every run whose
stages write both `possession` and `ball`, each replaced in one move, and records the
export and schema versions (the CSV cannot carry them) and each file's SHA-256 in
`run.json`. A run that no longer writes those tables has its old export files removed, so
a stale export never sits beside a new `run.json`. Exports are recomputed on every run,
cached stages or not (about 1.2 s for a 45 min half); they are not content-addressed.

Every duration is a sum of `dur_s`. Each export checks its own sum against the source
duration (relative tolerance 1e-9) and refuses to write otherwise. A share with a zero
denominator is null, never NaN. Floats are written with twelve significant digits.

**Files.** `src/bfcv/engine/exports.py` (new), `src/bfcv/engine/schema.py` (table
`possession_spans`, its end reasons and rules), `src/bfcv/engine/run.py` (exports after
the stages, `run.json` field `exports`), `tests/test_engine_exports.py` (new),
`tests/test_engine_schema.py`, `tests/test_engine_run.py`, `tests/test_engine_possession.py`,
`tests/import_graph.py` (the module is engine core: core dependencies only).

**Reused.** The contract and its validation (`schema`), the possession stage's frame
durations (through `dur_s`), the runner's stage keys and provenance.

**Tests (fixtures, synthetic).** 21 export tests on hand-built `possession` tables (every
row of the partition with known lengths; spans split at a cut even for the same value;
end reasons; shares and controllers; spans expanding back to the frame values on a
random table; null shares and valid JSON without known-team time or live view; unknown
after cuts across four shots; rejected runs; a `ball` table of other frames refused;
files written and replaced), 10 contract tests for `possession_spans`, 2 runner tests
(exports and their hashes in `run.json`; old exports removed) and one end-to-end test on
the possession stage's own table (an interception, a cut, a close-up). Eight rules were
broken one at a time (no split at a cut, the span's own reason as its end reason, all of K
counted as in play, C left out of in play, unknown after a cut running past the first
control, a contest counted as control, calibration counted on non-live frames, rejected
frames counted as runs): each broke at least one test. Full fast suite: 2,246 passed, 25
skipped.

**Real data, invariants only (condition G development, at `d701be7`).** On the eight
development matches' 16 halves (1,123,899 frames; not 128057 or 132831, which the registry
gate refuses), the stage's tables at grid point 70 went through `write_exports` and back
through `read_spans`. On every half: the source duration equals the time the frames span
exactly; the partition, the spans and the reason durations sum to it within 1e-12 s;
expanding the 10,117 spans gives back every frame's team value. 1.2 s per half (18.9 s in
all), outside the stage. The stream windows were not used: no engine config has a
`possession` stage before annotation pass 2 (section 5.11), so no export exists for them.
The script (`check_exports_g.py`) stays outside the repository.

**Interpretations (where section 8 or 6 is silent), approved by the owner on
2026-12-15.**

1. **Spans end at every cut**, even when the value is the same on both sides: a cut
   resets every state (4.7). `none` spans cover both non-live views and stoppages; their
   `view_state` tells which.
2. **End reason** is the reason code of the frame after the span in the same shot, else
   `shot_end` (a cut follows) or `run_end`. The two extra values exist only in the export.
3. **Evidence shares** are the spatial and image shares of the span's time; the span also
   gets the ball observed share and the number of distinct controller tracks (a count of
   track ids, never of players).
4. **Unknown after cuts**: in each live shot, the `unknown` time before its first player
   control (a contest is not control; all of it when the shot has none). The run's first
   shot counts, as its start resets every state like a cut; its part is given apart.
5. **Ball states inside possession** (6.2): in flight, loose, missing and rejected, each a
   share of T_A + T_B, and their union. Rejected is its own row: a wrong ball and a missing
   one are different failures (3.2).
6. **Calibration coverage** is the share of live view with the assembly stage's
   `ball.calib_valid`, the flag the possession stage reads.
7. **Rejected balls**: seconds on live frames, the number of maximal runs of rejected
   frames within a shot, and the share of ball-box time (observed plus rejected).
8. **No replay detector**: `match_stats.json` says `replay_detected: false`, so its zero
   replay time is not read as no replays (risk 5). Registry-recorded gaps (6.1) are null
   with a note: the registry records none.
9. **When exports are written**: by the runner, after any run that writes `possession`
   and `ball`, not as a stage (a stage writes only Parquet contract tables) and not by a
   separate command. They are cheap, so not cached.

**Deviations.** None from section 8's list. Additions beyond it: the span's ball observed
share and controller count; the excluded time itemised in `match_stats.json` as well as the
partition; reason durations on non-live frames (`non_live_view`) so the reasons sum to S.

**Remaining limitations.** The exports inherit every limitation of the possession table
(section 5.11 and 5.12): no replay detection, stoppages mostly not seen (condition G
finding 3: on the development halves P is 0 to 7% of each half, against the reference's
23% of referenced time), thresholds not tuned for broadcast. No export carries a team share for a whole match.
The viewer (step 2.5) will read these files and the tables; nothing reads them yet.

**Recommended next step.** Step 2.5, `render/clip_view.py` (annotated MP4 and HTML viewer
with synced top view, timeline and quality strip), developed on SoccerTrack condition G
development halves or synthetic tables until annotation pass 2 lifts the restriction on
the stream windows. Condition E (step 2.3 part 2) still waits for the annotation passes.

### 5.14 Clip viewer (step 2.5, 2026-12-15)

Status: done, PR 237 merged. Interpretations 1 to 8 below approved by the owner on
2026-12-16 as proposed. The plan was committed (`6ac6bb6`) before anything was rendered
from real footage.

**Owner decision 2.5-1 (2026-12-15).** The viewer's real-footage check uses one condition
G development half and one stream window outside the 17 annotation windows, Venezuela
`02930`, run with a `possession` stage. The annotation rules (`docs/possession-annotation.md`,
section 1) bind per window, so the 17 windows stay unrendered; the owner accepted seeing
engine output for a match whose other windows are still to be labelled.

**Purpose.** Show, frame by frame, what the engine decided and on what evidence, before
step 2.6: people, ball and the possession call on the picture, the pitch from above, and
where along the clip possession, ball and calibration were known. The viewer reads
tables only; it runs no model and changes no value.

**Inputs.** A run folder (section 4). `run.json` and the stage cards (`stage.json`, its
`tables`) locate each table. Required: `frames`, `shots`. Drawn when present: `tracks`,
`ball`, `calibration` (validity), `possession`, the three exports. The video is resolved
under `VIDEO_LOCAL_DIR` from `source.json`; it must have the recorded fingerprint and a
registry row that allows analysis. An export whose SHA-256 differs from `run.json` is
refused as stale.

**Outputs**, in `<run>/view/`:

- `clip.mp4`: H.264 at the processed frame rate, one video frame per processed frame of the
  chosen range, in frame order. Each picture is that frame's `source_frame`, scaled to a
  set width, under a strip with time, frame, shot and shot type, view state, team
  possession and reason code, ball observation, calibration validity and evidence mode. On
  the picture: each `tracks` row as a foot ellipse in its team colour with its track id
  (an id, never a player), interpolated rows dashed; the controller marked; the ball as a
  ring when observed, dashed when bridged, a cross when the possession stage rejected it,
  nothing when missing.
- `index.html`: one file, fonts embedded, no network request. The MP4; a whole-pitch top
  view (players where they have pitch metres, the ball only where its projection is
  reliable, "no calibration" otherwise); a timeline of the possession spans with cuts and
  non-live views; a quality strip (ball observation, calibration validity, evidence
  mode); a click on the timeline seeks. Totals from `match_stats.json` and
  `quality_report.json`, labelled as whole-run figures. The run's `commercial_status` and
  the footage's redistribution permission are printed on the page.
- `view.json`: the range, the code revision, the SHA-256 of every table and export read,
  the video fingerprint and the SHA-256 of both outputs.

**Command.** `python -m bfcv.engine view <run folder> [--from S] [--to S] [--width PX]`,
apart from `run` because rendering decodes and encodes the video; not cached. Code:
`src/bfcv/render/clip_view.py` (loading, checks, MP4) and `src/bfcv/render/clip_page.py`
(the page), core dependencies only and outside the wheel, like the engine.

**Sync rule.** The MP4's k-th frame (from 0) is processed frame `first + k`. The page maps
the video's media time t to k = floor(t × fps + 1e-6), by `requestVideoFrameCallback`
where the browser has it, and draws the payload's k-th row.

**Validation, fixed now.**

1. Fixtures: a synthetic 60 fps video whose pixels encode each decoded frame's index,
   processed at 25 fps over three shots (one cut, one non-live shot), with missing
   balls, invalid calibration and a rejected ball. Decoded again, the MP4 has exactly one
   frame per table frame of the range; each frame's encoded index equals its row's
   `source_frame`; the ball marker sits at the row's pixels. The page's payload has one
   row per MP4 frame, with the same frame numbers. Refusals: a changed video, a stale
   export, a range outside the run, a missing required table.
2. Real footage, by eye (Claude, then the owner):
   - Venezuela `02930`: the frozen engine (`engine_venezuela_01542`'s stages, `f6a8455`)
     plus `possession` at condition G's frozen point 70 (`r_enter` 2.5, `r_exit` 4.1,
     `r_contest` 2.5, `v_rel` 8, `t_enter` 0.12, the other values at their starting
     candidates). New config `engine_venezuela_02930`.
   - Condition G development half 118575 1st, 600 to 1,200 s (chosen before looking): the
     stage's table at point 70 on the GSR inputs, with GSR's image boxes, packed as a run
     folder by a script outside the repository.

   Checked: frame numbers continuous; a cut resets the overlays; ellipses and ball marks
   sit on the people and the ball; top view and timeline follow the video; frames without
   calibration show no top-view positions.

No accuracy is reported. Venezuela `02930` has no reference and point 70 is not tuned for
broadcast: its possession output is looked at, not scored, and never used to choose a
parameter.

**Not in this step.** Editing labels, a server, overlays switched in the browser (they are
burned into the MP4), whole-match viewing.

**Results (2026-12-15, at `33a9354`).** Done, for the owner to review (PR on
`phase2/viewer`). Interpretations 1 to 8 below are for the owner to confirm or overrule.

*What changed.* `src/bfcv/render/clip_view.py` loads and checks a run folder
(`load_run`), picks frames by time (`frame_range`), builds one overlay per processed frame
(`overlays`), draws it (`draw_frame`), writes the MP4 (`render_mp4`) and the three outputs
(`write_view`). `src/bfcv/render/clip_page.py` writes the page from the same overlays.
`python -m bfcv.engine view` is the command. Both modules are in `ENGINE_CORE` (core
dependencies only) and outside the wheel. New config `engine_venezuela_02930`.

*Reused.* The contracts and their validation (`schema`), the runner's stage cards and
`run.json` export hashes, the exports' span reader, the detection stage's frame reader
(`read_frames`, seek with the sequential fallback), the registry gate, the brand theme.

*Tests (fixtures, synthetic).* 40 new tests on a run made by `run_engine` with the real
ingest and possession stages: a 60 fps video whose pixels encode each decoded frame's
index, three shots (two cuts, one close-up), 0.6 s without calibration, missing and
bridged balls. Decoded again, the MP4 has one frame per table frame and each frame's
encoded index equals its row's `source_frame`, over the whole run and over a range across
both cuts; a ball that jumps sides every frame shows each frame's overlay sits on its own
picture; the page's payload has one row per MP4 frame; its possession runs equal the spans
export; refusals of a folder that is not a run, a changed video, a stale export, a
missing table, an unregistered video and an empty range; the command end to end. Ten
rules were broken one at a time (source frame off by one, overlay drawn on the next frame,
ball projection without its reliability flag, stale export accepted, changed video
accepted, timeline runs across cuts, people without metres on the top view, interpolation
not flagged, calibration ignored, redistribution notice dropped): each broke at least one
test (the overlay one only after the jumping-ball test was added). Full fast suite: 2,286
passed, 25 skipped.

*Real footage, by eye.* Both runs rendered at `33a9354`, clean tree; outputs stay under
`outputs/` (not committed).

- Venezuela `02930`, full engine cold: 650 s (detection 473 s, teams 70 s, calibration
  73 s, possession 0.1 s). Six shots (three main camera, three close-ups; cuts before
  frames 474, 515, 781, 838 and 1,140); calibration valid on 1,002 of 1,500 frames.
  View: 1,500 frames at 1,280 px in 9 s; MP4 22.5 MB, page 0.6 MB.
- Condition G 118575 1st, 600 to 1,200 s: 15,000 frames (15,001 to 30,000) at 1,920 px in
  80 s; MP4 84 MB, page 7.3 MB.

Checked: the decoded frame count equals the range on both; stills at MP4 frames 100,
4,000 and 9,000 (G) and 250, 472, 473, 1,200 and 1,450 (Venezuela) carry frames
`first + k` in the strip; the cut between frames 473 and 474 starts new track ids and
turns possession to `other_view`; ellipses sit at the players' feet on the broadcast
stills; frames without calibration show no top-view positions and the notice; in
headless Chrome, the page opened at frames 474, 1,201 and 24,001 shows the same frame in
its readout as in the picture's strip. Continuous playback (`requestVideoFrameCallback`)
was not checked by a test: the owner should play both pages.

*Findings (looked at, not scored).*

1. SoccerTrack v2's image boxes (GSR `bbox_image`) on the 118575 panorama sit below and
   behind the players: on frame 15,101, one running player checked at offsets of -12 to
   +25 frames fits best 1 to 2 frames earlier in the video, and the box covers the lower
   body with its bottom about 10 px below the feet. The pitch positions projected through
   the released calibration land at the box bottoms too. Condition G reads metres and
   events on one clock, so it is not affected; arm P1 used these projected pixels
   (40-frame rule). Not investigated further. The viewer draws what the table holds.
2. Venezuela `02930` is a night match: for much of the first shot the ball stage follows
   a floodlight above the stand, which the possession stage's static test then rejects.
   The exports give 44.0 s of live view, a team decided on 16.4% of it, 36.6 s of unknown
   after cuts. One window at a setting not tuned for broadcast: a description, not a
   measurement.
3. Shot types are per shot: shot 5 opens as a close view and zooms out, labelled main
   camera throughout. Its first frames have no valid calibration, so possession is
   `unknown` (`calibration_invalid`) there, not wrong.

*Interpretations, approved by the owner on 2026-12-16 as proposed.*

1. Overlays are burned into the MP4, as planned; nothing is switched in the browser.
2. Calibration validity comes from the `calibration` table when the run has one, else from
   `ball.calib_valid` (the flag the possession stage reads).
3. Timeline runs end at every cut, as spans do; the possession row equals the spans
   export clipped to the range.
4. The top view uses stored coordinates (x along the touchline, y across), not turned to
   an attacking direction (section 4); the ball appears only where its projection is
   reliable.
5. Totals are the run's exports, labelled "whole run", not recomputed for the range
   shown.
6. An end time past the run is clipped to its end; only a range with no frame is refused.
7. Not cached: each `view` rewrites `<run>/view/`; `view.json` records the SHA-256 of every
   input and output, so a stale view can be detected.
8. Default width 1,280 px; the strip shrinks its text to fit any width.

*Deviations.* Additions: a `#frame=N` link that opens the page at one frame (used for the
browser check), frame-step buttons and arrow keys. The G pack is a script outside the
repository, as planned (`pack_g_half.py`).

*Remaining limitations.* Chrome only (Safari and Firefox not opened). H.264 comes from
OpenCV's writer (AVFoundation on macOS); where only MPEG-4 is available, browsers may not
play the MP4. The page holds every frame's top-view positions: 7.3 MB for 10 min, so
whole-match viewing would need paging (out of scope). Track ids are shown, never
identities.

**Next.** Condition E (step 2.3 part 2) and step 2.6 wait for the annotation passes and
the final segment.

### 5.15 Annotation loader and validator (step 2.3a, 2026-12-16)

Status: done 2026-12-16; interpretations 1 to 7 approved by the owner as proposed
(2026-12-16); results at the end of this section. Written before any annotation exists
(`data/annotations/possession/` is absent on 2026-12-16).

**Purpose.** Condition E (step 2.3 part 2) and step 2.6 read the owner's labels
(`docs/possession-annotation.md`); its section 5 already names "a small validator (step
2.3)". Built now, before pass 1 starts, it lets the owner check each window as soon as it
is labelled, so a slip (a gap, an overlap, a misspelt state, a row past the end of the
video) is fixed while the window is fresh, not found weeks later when scoring. It is a
checker, not an annotation tool: the owner still labels with a video player and a
spreadsheet. It reads the labels, the videos' frame timestamps and the registry; it reads
no engine output, renders no frame and computes no score.

**What it adds.**

- `src/bfcv/engine/annotations.py` (`ENGINE_CORE`, core dependencies only):
  `DEV_WINDOWS` (the 17 `window_id`s and files of `docs/possession-annotation.md`
  section 2), `check(folder, ...) -> Report` (every issue with its file, line, window and
  message, plus a summary per window) and `load(folder, ...) -> Annotations` (the three
  tables, typed and sorted; raises `AnnotationError` listing every error if the check
  finds one). Condition E will call `load`.
- `python -m bfcv.engine annotations [FOLDER] [--final] [--no-video] [--init]`: prints the
  report, exit status 1 on any error. `FOLDER` defaults to
  `<workspace>/data/annotations/possession/dev` (`bfcv.workspace`, never `REPO_ROOT`).
  `--init` writes the three files with their header rows, and `windows.csv` with the 17
  `window_id`s and `video` paths filled in; it refuses if any of the three files exists.

**Checks.** Errors make the check fail; warnings are printed and do not. Times are floats
in seconds; two boundaries are equal within 1e-6 s. Line numbers count the header as
line 1.

*All three files.* UTF-8, comma (or semicolon: changed 2026-12-16, see below), header row. The exact column set of section 4 (order
free); a missing or unknown column is an error. Cells read as text (`NA` stays `NA`), then
typed.

*`windows.csv`.*

- Errors: duplicate `window_id`; in the development folder, a `window_id` outside the 17,
  or a `video` that differs from its row in section 2; a video missing under
  `VIDEO_LOCAL_DIR`, or without a registry row that allows analysis; `left_to_right` not
  `A`, `B` or empty; a date not `YYYY-MM-DD`; `pass2_done` without `pass1_done`;
  `minutes_spent` not empty or a number of at least 0; `team_a` or `team_b` empty once
  `pass2_done` is set (A and B are undefined without them).
- Warnings: one of the 17 windows absent (listed as not started); `team_a` equal to
  `team_b`.

*`views.csv`*, per window, rows sorted by `start_s`.

- Errors: a `window_id` not in `windows.csv`; `view` or `cut_at_start` outside its values;
  `start_s` not below `end_s`, or negative; overlap; gap between consecutive rows; the
  first row not starting at 0 or its `cut_at_start` not `none`; a row ending after the
  playable end plus 0.1 s; once `pass1_done` is set, the last row ending more than 0.1 s
  before the playable end.
- Warnings: two consecutive rows with the same `view` and `cut_at_start` `none` (a
  needless split); a `replay` row with `cut_at_start` `none`.
- Playable end: the last decoded frame's presentation time plus one frame, from ingest's
  `decoded_timestamps_ms` (the frames that play, not the container header; the NPL
  Victoria edit lists of section 3). `--no-video` skips it and the video file checks, and
  the report says they were not checked.

*`possession.csv`*, per window, rows sorted by `start_s`.

- Errors: a `window_id` not in `windows.csv`; rows for a window whose `pass1_done` is
  empty; `state` outside its six values; a flag outside `keeper`, `set_piece`,
  `in_flight`, `unsure`, or repeated; `keeper` on a state other than `A` or `B`; times as
  for views; overlap; a row not inside one `live` row of `views.csv` (outside live time,
  or across a view boundary, which is a cut or a change of view); once `pass2_done` is
  set, any `live` time not covered.
- Warnings: two consecutive rows in one `live` row with the same `state` and flags.

*In progress.* Before a pass's date is set, its rows are checked for values, order,
overlaps and gaps, and the report gives how far the window is labelled (seconds of the
playable end, or of `live` time). Completeness is required only once the date is set.

**Report.** Per window: pass 1 and pass 2 dates, seconds labelled out of the playable
end, `live`, `replay`, `other_view` and `unknown` seconds, cuts by kind, possession
seconds by state, `unsure` seconds. Then every issue, errors first.

**Final segment.** The development entry points refuse any folder with a path part named
`final`. `--final` checks `data/annotations/possession/final/` with the same rules (the
17-window list does not apply) and prints only the issues, the number of rows per file
and each file's SHA-256 for this document (section 5 of the annotation instructions); no
seconds by state or view, so nothing about the final labels' content reaches development.
`load(..., final=True)` is for step 2.6's code only.

**Validation, fixed now.**

1. Synthetic, in `tmp_path`: a complete valid folder for two windows (one with a cut, a
   replay, a non-live view and every possession state and flag) passes with no issue and
   loads to the expected tables; the same folder in progress (pass dates empty, rows up to
   the middle of the window) passes with progress reported. The playable end comes from
   a short synthetic video (`tests/clip_fixture.write_video`) and its registry row
   (`write_registry`).
2. Rules broken one at a time, each must fail with its own message: a gap, an overlap, a
   misspelt state, a possession row across a view boundary, a possession row on replay
   time, live time left uncovered after `pass2_done`, a row past the playable end, a
   view list that stops short after `pass1_done`, an unknown column, a duplicate
   `window_id`, `keeper` on `contested`, a window outside the 17, an unregistered video,
   a `final` path without `--final`.
3. `DEV_WINDOWS` equals the table of `docs/possession-annotation.md` section 2, parsed
   from the document, so the two cannot drift.
4. `--init` writes files that pass the check as "not started", and refuses to overwrite.
5. `--final` output holds no state or view seconds (asserted on the printed text).
6. The import firewall (`tests/test_import_firewall.py`) covers the new module.

No real labels exist, so there is no real-data check in this step. The first real use is
the owner's first window of pass 1; any rule that proves wrong on real labels is changed
with its date in this section, not silently.

**Effort.** S.

**Interpretations, approved by the owner on 2026-12-16 as proposed.**

1. Strict columns: an unknown or missing column is an error, as for configs.
2. Completeness (no gap to the end, live time covered) is required only once the pass's
   date is set; before that the check reports progress.
3. The playable end comes from decoding the frame timestamps (some seconds per window),
   not from the container header; the end may differ from it by up to 0.1 s (the
   labelling precision).
4. No rule on decimals: section 3's 0.1 s and 0.04 s are guidance for the annotator, not
   checked.
5. A view change without a cut (`cut_at_start` `none`) is allowed; only a needless split
   of one view and a replay that starts without a cut are warned about.
6. `--final` prints issues, row counts and hashes only, never label content.
7. `--init` writes templates; it is the only thing the command writes, and only into an
   empty folder.

**Not in this step.** Per-frame reference states and any score (condition E); the replay
leakage measurement of `docs/possession.md` 7.4 (it needs the shots stage on the windows
after pass 1); agreement between two annotators; editing or merging labels; any
labelling interface.

**Results (2026-12-16).** Built as planned: `src/bfcv/engine/annotations.py` (in
`ENGINE_CORE`), `python -m bfcv.engine annotations`, and 51 tests in
`tests/test_engine_annotations.py`.

- Validation 1 to 6 hold: the complete two-window folder passes with no issue and loads
  sorted and typed; the folder in progress passes and reports its progress; 31 slips, each
  on its own, fail with their own message and file: every error rule above, the plan's
  list included (an unregistered video, a missing video, a missing file and a `final`
  path in tests of their own); `DEV_WINDOWS` equals section 2's table parsed from the
  document; `--init` writes files that pass as not started and refuses a second time;
  `--final` prints no state or view name and no seconds; the import firewall covers the
  module. Seven mutations of the code (the `final` refusal, live coverage, replay time,
  the end past the video, the playable end's last frame, the final hashes, the final
  summaries) each fail a test.
- Details fixed while building, within the plan: a missing or repeated column stops that
  file's rows from being read (an unknown column is an error, but the rows are still
  read); the cross-file checks that need such a file are skipped, so one slip gives one
  message. Likewise a window that loses a row to invalid times (not a number, negative,
  empty interval) is not judged for its first row, gaps, end or possession coverage,
  which would only repeat that error. Gaps are an error in `views.csv` only; in
  `possession.csv` gaps are allowed until `pass2_done`, when uncovered `live` time is the
  error. A UTF-8 byte order mark (as some spreadsheets write) is accepted. Rows whose
  cells are all empty are skipped. The playable end is decoded only for a window that has
  view rows or `pass1_done`.
- Real footage, no labels (2026-12-16): `--init` into a scratch folder, then the check
  with videos: the 17 videos exist under `VIDEO_LOCAL_DIR` and have registry rows that
  allow analysis; 0 errors, 0 warnings. Playable end on four windows: 60.000 s each
  (NPL Victoria `03469` and `01825`, Venezuela `01542`, Belarus `01348`), against
  container headers of 63.4, 61.0, 61.9 and 64.0 s; 1.2 to 2.0 s of decoding per window.
  So the header overstates the duration on Venezuela and Belarus too, not only NPL
  Victoria: labelling to the header's end would fail the check, as intended.

**Change, 2026-12-16 (owner): semicolons accepted.** The owner's first export from
Numbers (German region, decimal comma) wrote `views.csv` with semicolons, and the check
read its header as one unknown column. A file whose header line has a semicolon and no
comma is now read as semicolon-separated, each file on its own; everything else is read
as comma-separated, as before. Decimals stay points: `12,4` is still "not a number". A
header of one field now says to separate the fields with commas or semicolons. Three new
tests (a semicolon folder passes and loads to the same tables as the comma one, a comma
inside a field included; a decimal comma fails; the one-field message). No labels are
affected: none had been read before the change.

### 5.16 Replay leakage from annotation pass 1 (2026-12-19)

Status: measured on the 17 development windows. The owner approved the label corrections
below on 2026-12-19. Rule: `docs/possession.md` 7.4, fixed before the measurement.
Rescored the same day after two further label corrections (last two rows of the table
below); first reported as 1.84% of 837.4 s.

**Result.** 15.4 s of reference `replay` and `other_view` time is called `main_wide` by the
shots stage: **1.85% of the 833.6 s of live-view time**, under the 2% threshold. By the
rule no replay detector is proposed. The margin is 1.3 s, so one more replay like the two
below would cross the threshold.

| | Seconds | Called `main_wide` | Share |
|---|---|---|---|
| Reference `replay` | 85.5 | 12.6 | 14.7% |
| Reference `other_view` | 101.0 | 2.8 | 2.8% |
| Both | 186.5 | 15.4 | 8.2% |

- Three shots carry 14.8 of the 15.4 s: the replay in Estonia `02505` (6.9 s), the replay
  in Belarus `01954` (5.5 s) and the camera behind the goal in Venezuela `01542` (2.4 s,
  `other_view`). The rest is runs of at most 0.2 s at boundaries, the labels' precision.
- Both leaked replays are wide or medium views. The close-up replays of Azerbaijan
  `02214`, Lithuania `02267` and Venezuela `02236` are not called `main_wide`, apart from
  boundary frames.
- The opposite error: 0.35 s of live time (0.04%) is not `main_wide`, all in runs of at most
  0.2 s at boundaries. The 4.1 s first reported were mostly label errors: the shots stage
  had called the two close-ups below correctly.

**Method.** The shots stage with the frozen engine's settings (configuration of
`bench_runtime`), on processed frames at 25 fps, each frame weighted by its duration and
compared with the view label at its time. Ten windows come from the `bench_runtime` runs;
the other seven were run on 2026-12-19 with the ingest and shots stages only. Two of the ten
(Belarus `01954`, Azerbaijan `02214`) were rerun and gave identical tables. No possession
output was produced, so pass 2 stays independent. The script, the runs and the result are in
`outputs/replay_leakage/` (not committed).

**Label corrections.** As first labelled, the share was 8.20% (65.1 of 793.2 s). Raw frames
contradicted the labels of six windows, although the check of section 5.15 passed: it tests
the form of the rows, not what the video shows. The main slip was the row after a replay's
closing wipe, labelled `replay` although the current match was back.

| Window | Correction |
|---|---|
| Estonia `02505` | 23.5 to 60 s is `live`, not `replay` |
| Lithuania `02267` | 41.2 to 60 s is `live`, 25.6 to 28.6 s `other_view`, not `replay` |
| Belarus `01954` | 18.0 to 25.5 s is `replay`, not `live` |
| Lithuania `01563` | 37.1 to 40.7 s is `other_view`, not `live` |
| Azerbaijan `02214` | 9.9 to 33.8 s is `replay`, 33.8 to 42.3 s `other_view` (they were swapped) |
| Venezuela `02236` | the replay ends at 58.2 s, then `other_view` |
| Azerbaijan `02214` (second round) | 42.3 to 45.68 s is `other_view` (a close-up), not `live` |
| Kazakhstan `01565` (second round) | 2.1 to 2.5 s is `other_view` (a close-up), not `live` |

The corrected rows carry the date in `notes`; the first version is kept beside the file.

**Limits.**

- The corrections were drafted by Claude from raw frames, after the engine's disagreements
  with the first labels were known, and approved by the owner. All 17 windows were looked
  at, not only those that disagreed, but at one frame every 2 to 2.5 s: a shorter slip can
  remain. Two did, and were found during the review of pass 2. The reference is therefore
  less independent than section 1 of `docs/possession-annotation.md` intends for a first
  labelling.
- Replays occur in five of the 17 windows. The share depends on which windows were drawn.
- Section 8's replay leakage target (at most 5% of replay and other-view time attributed) is
  another quantity. The 8.2% above is its upper bound on these windows; the attributed part
  is known only after pass 2 (condition E).
- Cuts inside some replays and close-ups are probably missing from the labels (Azerbaijan
  `02214` between 39.4 and 42.3 s, Venezuela `02236` inside the replay). They do not change
  this result. They must be added before cut precision and recall are scored.

**Next.** Pass 2 on the 17 windows (834 s of live time; done, section 5.17), then condition E
(step 2.3 part 2).

### 5.17 Annotation pass 2 and the label freeze (2026-12-19)

Status: pass 2 (possession) is complete on all 17 development windows; the owner closed it
on 2026-12-19 (`pass2_done`). The check of section 5.15 reports 0 errors and 0 warnings. The
labels are frozen as hashed below, before any possession output of the engine exists for
these windows. Refrozen twice the same day, after the keeper flags (see "Keeper flags" below)
and after the last open scene was settled; the figures here are those of the latest files.

**Frozen files** (`data/annotations/possession/dev/`, not committed).

| File | SHA-256 |
|---|---|
| `windows.csv` | `7ca8a5b4073cb94c7d088e0a6c582397ea8d7a730f8e50ce181607328cf53445` |
| `views.csv` | `6bcc18045aad199dfa77b560edc0ad0eea7b80890fa4f51217002a8ba3cfe97b` |
| `possession.csv` | `2385bb93b23c9e11e268129ec9faea92158fd827cbea6acd676f7e53217928d0` |

Earlier freezes of `possession.csv`: first
`077524e7f8f263d99ee75a465074ed6abae49cdd4456d3b85c0a8b4b1831aa22`, with keeper flags
`b5cdf7ca1710e93dff9cdc0e6af00e01c616a148d43c20d52ea080bc97764b9a`.

**Freeze rule.** Once condition E has produced a result, a label changes only for an error
visible in the video, never because the engine disagrees. Each change is recorded here with
its date, reason and new hash, and the scores are given before and after it.

**What the labels hold.** 124 rows over 833.5 s of `live` time:

| State | Seconds | Share |
|---|---|---|
| `A` | 292.5 | 35.1% |
| `B` | 315.3 | 37.8% |
| `stopped` | 193.6 | 23.2% |
| `contested` | 27.8 | 3.3% |
| `loose` | 4.4 | 0.5% |
| `unknown` | 0.03 | 0.0% |

A or B time, the base of the accuracy metrics, is 607.7 s. Per match it runs from 27.1 s
(Lithuania) to 110.3 s (NPL Victoria); Lithuania `02267` has none, all its live time is
`stopped`.

**How the labels came about.** The owner labelled all 17 windows. Claude then reviewed them
against raw frames in three rounds and reported scenes that looked wrong. The owner corrected
some of them; ten corrections were proposed and entered by Claude after the owner approved
them. They cover 36.8 s (4.4% of live time) and are marked in `notes`. "Before" is the label each
one replaced:

| Window | Seconds | Before | Now |
|---|---|---|---|
| Azerbaijan `01527` | 17.6 to 20.9 | `B` | `stopped` |
| Azerbaijan `01527` | 34.25 to 35.817 | `contested`, `unknown` | `B` |
| Azerbaijan `01527` | 51.617 to 53.4 | `loose` | `B` |
| Belarus `01954` | 0 to 7.9 | `A` | `stopped` |
| Estonia `02505` | 0 to 2.7 | `B` | `stopped` |
| Estonia `02505` | 12.7 to 16.6 | `A` | `stopped` |
| Kazakhstan `01565` | 26.4 to 36.0 | `B` | `A` |
| NPL Victoria `02647` | 22.267 to 26.2 | `B` | `contested` |
| Venezuela `01542` | 7.5 to 8.8 | `A` | `B` |
| Venezuela `01542` | 8.8 to 9.6 | `B` | `contested` |

From the earliest saved copy that covers all 17 windows to the frozen version, the state
changed on 67.0 s (8.0% of live time), 26.1 s of it between `A` and `B`. Claude also filled
in the kit columns of `windows.csv`. No possession output of the engine was used in the
labelling or the review: none exists for these windows.

**Keeper flags (2026-12-19, after the first freeze).** No keeper possession had been flagged,
so keepers could not have been scored apart, as `docs/possession.md` 4.10 intends. The owner
went through the windows again and flagged eight spells. Claude compared them with raw frames,
looked through the other windows (one frame every 2 s, denser near the goals) and found no
missed spell. The owner approved the corrections below, which Claude entered. The result is
six spells, 10.1 s:

| Window | Seconds | Team |
|---|---|---|
| Belarus `01954` | 25.5 to 25.65 | `B` |
| Estonia `02505` | 23.5 to 24.867 | `B` |
| NPL Victoria `03469` | 27.4 to 28.25 | `A` |
| Serbia 2 `01609` | 25.683 to 27.317 | `A` |
| Serbia 2 `01609` | 41.45 to 42.067 | `A` |
| Venezuela `01542` | 46.45 to 51.95 | `B` |

- Two conventions were missing and are now in `docs/possession-annotation.md`, section 6: the
  flag ends when the ball leaves the keeper, and a single touch is not flagged. By them the
  Belarus spell ends at 25.65, not 26.317, and two flags were removed (the goal kick in
  Serbia 2 `01609` at 16.1 s and a first-time clearance in NPL Victoria `01825` at 44.25 s).
- The state changed on 2.4 s, none of it between `A` and `B`. Serbia 2 `01609`: `A` starts at
  the goal kick, 16.083 s, not 16.533 s (owner). Lithuania `01563`: after the keeper's parry
  `loose` from 27.1 to 27.8 s, then `stopped`, where it had been `A` until 29.05 s (the owner
  changed it to `loose` from 27.75 s; Claude proposed the times now used).

**Last open scene (2026-12-19, after the keeper flags).** In NPL Victoria `02647` it was not
clear who played the ball out of the scrum, and 22.267 to 26.2 s was `contested`. The owner
settled it: `contested` to 24.0 s, `A` to 25.417 s, `loose` to 26.2 s. The state changed on
2.2 s, none of it between `A` and `B`. No possession output of the engine existed yet.

**Limits.**

- The reference is not fully independent. The final labels are partly Claude's reading of the
  frames, approved by the owner, and the owner's own later corrections followed Claude's
  hints. The 8.0% is not an agreement figure between two annotators. None exists; a second
  annotator on two windows (`docs/possession-annotation.md`, section 7) would give one.
- The `live` intervals under the labels were corrected after the shots stage's disagreements
  were known (section 5.16).
- In Lithuania `01563` the moment the ball crosses the goal line (27.8 s) is an estimate: the
  ball is small and in the air.
- The other flags are nearly absent: `set_piece` on two rows, `in_flight` and `unsure` on
  none. An empty flag there is not evidence that the case did not occur.
- Six keeper spells, 5.5 of the 10.1 s in one of them, are too few for an accuracy figure on
  keepers. They can only be reported case by case.
- Labelling time was not recorded (`minutes_spent` is empty).
- The cuts probably missing from `views.csv` (section 5.16) are still open. Adding them
  changes that file's hash, not the possession labels.

**Next.** A written protocol for condition E, for the owner's approval before the first run:
above all, how thresholds are set by leaving one match out, so that no match is both tuned on
and scored (`docs/possession.md` 7.2).

### 5.18 Possession evaluation, condition E on the broadcast windows (step 2.3, part 2): plan (2026-12-19)

Status: plan approved by the owner on 2026-12-19, with decisions 2.3-5 to 2.3-9 (end of this
section) as recommended. No possession value of the engine existed for the 17 windows at
approval. Definitions: `docs/possession.md` section 7; labels: section 5.17.

**Question.** How well does the possession stage work on broadcast video, with the frozen
engine's own tracking, ball, teams and calibration as inputs, and which thresholds does it
carry into the one reading of the final segment (step 2.6)? This is a development result:
thresholds are set on these windows.

**What was looked at before this plan.** Only inputs and labels, on the ten windows with full
engine tables (`outputs/bench_runtime/runs`), on reference A or B time (399 s):

| Input | All ten | Without Belarus |
|---|---|---|
| Shot is `main_wide` | 100% | 100% |
| Ball observed | 87.2% | 87.3% |
| Calibration valid | 71.0% | 90.0% |
| Ball observed in metres on this frame, or at most 0.5 s before | 71.5% | 90.7% |

1. The last row is a ceiling on what spatial mode can decide, before any possession logic:
   beyond `t_gap_max` it must say `unknown`. Belarus (5.5% and 19.9%) makes 75% of the loss;
   its camera is outside the supported conditions (section 5.9).
2. With a 71.5% ceiling, section 8's all-interval target (0.60) would need 84% of the
   decidable time right. The image fallback (P3) is therefore material on these windows.
3. A longer `t_gap_max` would not help: 1.0 s gives 72.9%, 2.0 s 74.4%.
4. The windows are one-sided. Naming the team that has more of the ball in each window, for
   the whole window, would score 0.81 conditional and all-interval accuracy (0.74 with one
   team per match). It needs the labels, so it is no arm, but 0.80 alone proves little here.
5. The labels hold only 40 changes between A and B inside one live interval, 13 of them in
   NPL Victoria: too few for a firm statement on transition timing.

**Inputs.** All 17 windows through the frozen engine (configuration of `bench_runtime`,
section 5.9) at one commit, up to `assemble`. Eleven have a full run (the ten above and NPL
Victoria `03469`), reused where the cache keys still hold. Six have none (Estonia `02505`,
Kazakhstan `02269`, Lithuania `02267`, NPL Victoria `02647`, Serbia 2 `02333`, Venezuela
`02236`): about 9 min each on MPS, about 1 h, under `caffeinate`. The table above is then computed for all 17 and
committed before any possession is run. The registry gate applies (research use).

**Team names.** The engine's A and B are arbitrary in every run (A is the cluster with the
smallest `track_id`), the labels' A and B are kits. One mapping per window is fixed from kits
alone: a sheet of 12 random player crops (seed 42) per engine cluster, no possession and no
ball shown. Claude proposes the mapping, the owner confirms it, and it is hashed before the
first score. A mixed cluster takes the kit of most of its crops, and the mix is reported. The
mapping is never chosen by score. If a window scores better with the names swapped, that is
reported and the kits are looked at again; only the kits can change the mapping.

**Reference per frame.** The label at the processed frame's time `t_s` (25 fps, half-open
intervals), weighted by the frame's duration.

- `loose` is scored as `unattributed`; `unknown` (0.03 s) is not scored. `contested` is a
  state of its own and counts as in-play time.
- `replay` and `other_view` are one state, non-live, in the state accuracy, as the engine
  never writes `replay`. Live time the engine calls non-live counts as abstention.
- Transitions are counted inside one live interval of the labels, never across a cut or a
  replay; a change across a stoppage counts, as in condition G.
- The share error is taken per match, from the summed seconds of its windows.

`possession_eval.py` gains these options; condition G's numbers must not change (its tests,
and its stored result recomputed on one half).

**Arms** (`docs/possession.md` 7.5), same tables, same frames:

- P0, nearest player: metres where calibrated, box heights elsewhere.
- P1, the reel's rule: 45 px for 40 processed frames at 1080p, literal. It starts again at
  every shot, as all arms read the same shots.
- P2, the stage in spatial mode: P2-start (starting candidates) and P2-lomo (tuned).
- P3, P2 with the image fallback on frames without valid calibration (below).

**Grid (P2), 120 points.** `r_enter` {1.2, 1.6, 2.0, 2.5, 3.0} m with `r_contest` equal to it;
`r_exit - r_enter` {0.8, 1.6} m; `v_rel` {3, 5, 8, 12} m/s; `t_enter` {0.2, 0.12, 0.4} s;
starting candidates first. It is condition G's grid plus `v_rel` 12, because G's choice sat at
its largest `v_rel`. `t_enter` does not go below 0.12 s: three frames are the least that tells
a control from a ball passing by. G's frozen point is in the grid without special status.

Fixed: `t_loose_max` 2 s and `t_flight_max` 4 s (approved definitions, 2.1-2), `t_gap_max` 0.5
(finding 3), and the other parameters as in condition G. After the selection, `t_loose_max`
{1, 3, 4} is reported as a sensitivity and selects nothing: the owner labelled "short" by
football judgement, with only 4.4 s of `loose` in all. The grid is not extended after a
result, also if the choice lies at an edge.

**Selection.** Leave one match out over the eight matches: both or all three windows of a
match are always on the same side. For each held-out match, on the other seven:

1. keep the points with wrong confident attribution of at most 10% (section 8's bound);
2. take the highest pooled all-interval accuracy;
3. points within 0.005 of it count as tied (3 s of 608 s, less than one misjudged spell):
   the lower wrong confident attribution wins, then the earlier grid point.

If no point passes 1, the one with the lowest wrong attribution is taken and reported as such.
Each match is scored at the point chosen without it; the pooled eight are **P2-lomo, the only
headline number**. The same rule on all eight gives the setting frozen for step 2.6; its own
score on these windows is in-sample and is labelled so. The spread of the eight choices is
reported: if they disagree, the data do not determine the thresholds.

**Image fallback (P3).** Step E2, after P2 is frozen, with a protocol fixed here so that P2's
result cannot shape it. Distances in box heights (`docs/possession.md` 5.2), each frame judged
in its own mode; a change of mode resets nothing.

- Grid, 32 points: `r_enter_img` {0.67, 0.5, 0.9, 1.2}; `r_exit_img - r_enter_img` {0.43,
  0.9}; `v_rel_img` {1.7, 2.8, 4.5, 6.7} box heights per second; times as P2's choice.
- Tuning: image mode alone on all live frames of the other seven matches, calibrated or not,
  with the selection rule above. Uncalibrated frames alone would be almost only Belarus.
- Bar: 5.2's two conditions (accuracy at most 5 points below spatial mode, wrong attribution
  at most 3 points above) must hold twice: on the frames the fallback decides inside P3, as
  5.2 says, and, as these are mostly one match, for image mode alone against spatial mode on
  calibrated frames. If either fails, P3 stays off and those frames stay `unknown`.

**Reported.** All metrics of 7.3, per window, per match and pooled, with and without the
0.2 s around label boundaries, by evidence mode, calibration band and ball observation band;
P2 against P1 on the frames where both decide. In addition:

- *Without Belarus*, beside every pooled number. The pooled eight stay the headline.
- *Accuracy on A time and on B time of each match, and their mean*, beside finding 4's 0.81
  and 0.74: a score earned by naming the dominant team shows up here.
- *Uncertainty:* a 90% interval from resampling the eight matches (10,000 draws, seed 42),
  also for P2 minus P1. With eight matches it is rough and is called so.
- *Keeper spells:* the six of section 5.17, one by one, no rate.
- *Replay leakage*, the attributed part: at most 5% (section 8).
- *Transitions:* counts and offsets, no pass or fail (finding 5).

**Error analysis.** Wrong and abstained seconds by reason code. Then the 20 longest wrong
spans by eye, each put down to one cause: ball, team, tracking, calibration, possession
logic, view, or label. A label error follows the freeze rule of section 5.17: visible in the
video, recorded, scored before and after.

**What follows from the result, fixed now.** P2-lomo (and P3, if it passes) beside section 8's
rows, each met or missed, as a development reading.

| Result on the pooled eight | Next |
|---|---|
| All-interval at least 0.60, wrong at most 10%, conditional at least 0.80 and 10 points above P1 | Freeze the setting; step 2.6 can be proposed |
| One of them missed | No new grid. One proposal for the largest cause of error, from 7.5's list (ball, keeper rule, restart rule, calibration guard, replay detector), for the owner's decision |

One such follow-up round is planned at most: every further look at the same 17 minutes makes
the numbers more optimistic. The final segment is not touched in either case.

**Limits known in advance.**

- Small: 17 min, eight matches, 608 s of A or B time.
- Optimistic: S2 (the detector) saw frames of all eight matches in training, so these
  inputs are better than on an unseen match. Only the final segment can show by how much.
- The reference was revised with Claude's help (section 5.17) and has no second annotator.
- The gap between G and E mixes camera domain and input quality (7.2).

**Order of work.** Each step ends in a commit, so the order can be checked afterwards.

1. This plan, merged.
2. Code and synthetic tests: `bench_possession_e.py`, a config (name by `configs/README.md`),
   the options in `possession_eval.py`. No real window in the tests.
3. The missing engine runs; the input table for all 17 windows.
4. The team mapping: sheets, owner confirmation, hash.
5. E1: one run of P0, P1 and P2 (grid, selection, scores). Results in this section.
6. E2: the image fallback in the stage, with tests; one run of P3; its bar.
7. Error analysis and the recommendation.

**Order of work, step 2 (2026-12-19): code done, no score computed.**
`engine/possession_windows.py` (labels to a reference per frame, input table, crop sheets),
`engine/bench_possession_e.py` (arms P0 to P2, selection, metrics), the options in
`possession_eval.py`, `configs/bench_possession_broadcast.yaml`. One step at a time:
`python -m bfcv.engine bench bench_possession_broadcast --step runs`, `inputs`, `sheets` or
`score`. Each refuses to run before what it needs exists: `score` needs the confirmed and
hashed team mapping, which is still empty, and every step the label hashes of section 5.17.

- Tests on constructed windows only. Of 19 deliberate faults (a match leaking into its own
  fold, names not mapped, transitions across cuts and others) the first tests missed four;
  all 19 are caught now.
- Condition G is unchanged: on half `117092_1st` all 368 stored values and the predictions
  come out identical.
- The eleven existing runs hold under the frozen configuration (checked by cache key).
- The input table, on the ten windows this plan looked at, gives the numbers above. Valid
  calibration is 70.9%, not 71.0%: the code weights frames by duration, the plan counted them.

Interpretations where this section is silent, fixed before any score and approved by the
owner on 2026-12-19:

1. Label times are written to the millisecond. A frame less than 1 ms before a boundary
   belongs to what follows it.
2. Coverage bands are per window, by its own share of reference live time: valid calibration
   split at 50% and 90%, ball observed at 80% and 90%.
3. The mean of the accuracies on A and on B time is taken per match. Pooled, it is the mean
   over the matches where both exist.
4. If no grid point is within 10% wrong attribution and two share the lowest value, the
   earlier one is taken.
5. Transition timing has no met or missed beside section 8's row (finding 5).
6. The interval from resampling matches does not repeat the selection inside a draw, so it
   leaves out the uncertainty of the choice itself.
7. P0 and P1 decide only on frames the engine calls live, and pick from the same people as
   the stage (no referees).

**Order of work, step 3 (2026-12-19): all 17 windows have engine tables; no possession run.**
The six missing runs took 8.4 to 9.1 min each on MPS (52 min in all). Input table at commit
`a68f5cb`, on reference A or B time, from labels and inputs only:

| Match | A or B time | Ball observed | Calibration valid | Ball in metres, at most 0.5 s old |
|---|---|---|---|---|
| Azerbaijan | 47.7 s | 84.8% | 91.4% | 92.0% |
| Belarus | 96.8 s | 86.8% | 11.5% | 11.8% |
| Estonia | 69.9 s | 82.2% | 80.1% | 80.6% |
| Kazakhstan | 102.2 s | 87.0% | 98.4% | 98.2% |
| Lithuania | 27.1 s | 85.1% | 100% | 98.8% |
| NPL Victoria | 110.4 s | 84.6% | 49.6% | 51.1% |
| Serbia 2 | 89.5 s | 86.3% | 88.9% | 89.9% |
| Venezuela | 64.3 s | 88.9% | 99.2% | 99.1% |
| **All 17 windows** | 608.0 s | 85.8% | 71.8% | **72.3%** |
| Without Belarus | 511.1 s | 85.6% | 83.2% | 83.7% |

1. The ceiling on spatial mode is 72.3% (the ten windows gave 71.5%). The all-interval target
   of 0.60 needs 83% of the decidable time right. `t_gap_max` 1.0 s would give 73.4%, 2.0 s
   74.7%: finding 3 holds.
2. Without Belarus the ceiling falls from 90.7% to 83.7%. The second weak match is NPL
   Victoria: `02647` has no valid calibration at all (none of its 60 key frames is accepted:
   32 fail the loss guard, 28 the consistency guard), `03469` has 40.6%, `01825` 71.5%.
3. Belarus makes 51% of the time without a usable ball position and NPL Victoria 32%. The
   plan called these frames mostly or almost only Belarus, from the ten windows. The protocol
   of E2 stays as fixed.
4. Lithuania `02267` has no A or B time: it enters the state accuracy and the false
   attribution on non-live time, not the possession accuracy.
5. Naming the dominant team scores 0.81 per window and 0.74 per match, as in finding 4.

**Order of work, step 4 (2026-12-19): team mapping confirmed by the owner, before any score.**
From the crop sheets (12 per cluster, seed 42), kits only. The engine's A is the labels' A in
nine windows (both Azerbaijan, both Belarus, both Kazakhstan, NPL Victoria `02647`, Serbia 2
`01609`, Venezuela `02236`) and the labels' B in the other eight. It is in
`configs/bench_possession_broadcast.yaml`, SHA-256 `d3043d2f69d5`.

Two clusters are mixed, both the engine's A. NPL Victoria `01825`: 5 blue, 3 red, 4 other or
unclear; the engine's B has 10 red of 12. Estonia `02505`: 5 red and black, 5 people in bibs
beside the pitch, 2 yellow; the engine's B is all yellow. Both take the kit of most of their
player crops; team errors are to be expected there.

**Order of work, step 5 (2026-12-19): E1, one run at `e7c35d4`.** P2-lomo against section 8,
a development reading:

| Metric, pooled eight | P2-lomo | 90% interval | Without Belarus | Target | |
|---|---|---|---|---|---|
| All-interval accuracy | 0.519 | 0.347 to 0.701 | 0.605 | at least 0.60 | missed |
| Wrong confident attribution | 8.5% | 4.7 to 12.8% | 10.1% | at most 10% | met |
| Conditional accuracy | 0.860 | 0.815 to 0.906 | 0.857 | at least 0.80 | met |
| Above P1 on the same frames (162 s) | 8.2 points | 3.0 to 15.9 | 8.4 points | at least 10 | missed |
| Share error, mean over matches | 12.3 points | | 11.4 points | at most 5 | missed |
| Unknown share of live time | 40.7% | | 32.4% | at most 25% | missed |
| Replay time given to a team | 0.1% | | | at most 5% | met |

| Arm, pooled eight | Conditional | All-interval | Coverage | Wrong | Team changes (reference 40) |
|---|---|---|---|---|---|
| P0, nearest player | 0.759 | 0.645 | 0.850 | 20.5% | 604 |
| P1, the reel's rule | 0.801 | 0.305 | 0.381 | 7.6% | 3 |
| P2-start | 0.885 | 0.424 | 0.479 | 5.5% | |
| **P2-lomo** | **0.860** | **0.519** | **0.604** | **8.5%** | 41 (13 matched) |
| P2-all, in-sample | 0.876 | 0.528 | 0.602 | 7.5% | 39 (13 matched) |

| Match | A or B time | Conditional | All-interval | Wrong | Mean of A and B time, all-interval |
|---|---|---|---|---|---|
| Azerbaijan | 47.7 s | 0.916 | 0.709 | 6.5% | 0.692 |
| Belarus | 96.8 s | 1.000 | 0.064 | 0.0% | 0.039 |
| Estonia | 69.9 s | 0.856 | 0.395 | 6.7% | 0.283 |
| Kazakhstan | 102.2 s | 0.926 | 0.863 | 6.9% | 0.572 |
| Lithuania | 27.1 s | 0.906 | 0.886 | 9.2% | 0.903 |
| NPL Victoria | 110.4 s | 0.864 | 0.293 | 4.6% | 0.245 |
| Serbia 2 | 89.5 s | 0.796 | 0.705 | 18.1% | 0.705 |
| Venezuela | 64.3 s | 0.757 | 0.625 | 20.1% | 0.567 |

1. The loss is abstention, not error. Of 608 s of A or B time 315.5 s are right, 51.5 s wrong
   and 241 s undecided, 144 s of these for invalid calibration and 53 s for a ball missing too
   long. Where the stage works in metres, all-interval accuracy is 0.835.
2. The choice is stable: six of eight folds and all eight together take point 70 (`r_enter`
   2.0, `r_exit` 3.6, `v_rel` 12, `t_enter` 0.12). Without Estonia it is point 58, without
   Serbia 2 point 31. `v_rel` and `t_enter` lie at an edge of the grid, which is not extended.
3. P0 passes the all-interval target because it decides almost always, with 20.5% wrong and
   604 team changes for 40. All-interval accuracy alone does not show a usable output.
4. Stoppages are hardly recognised: of 194 s labelled `stopped` 9.5 s are called so and 65 s
   go to a team. This enters the share error, not the accuracy on A or B time.
5. The estimate says little about the weaker team: on Kazakhstan B (6% of its A or B time)
   conditional accuracy is 0.24, on Estonia A 0.00.
6. Names swapped, Azerbaijan `02214` alone would score better (2.7 s of A or B time). As the plan
   asks, its sheet was read again: engine A 12 of 12 purple, B 8 white, 2 green keeper, 2
   purple. The mapping stays.
7. Keeper spells, P2-lomo: right on both of Serbia 2 `01609` (1.6 and 0.6 s); no team on Belarus
   `01954` (0.2 s), Estonia `02505` (1.4 s) and NPL Victoria `03469` (0.9 s); wrong on Venezuela
   `01542` (5.5 s), part of the longest wrong span (7.0 s).
8. `t_loose_max` 1, 3 and 4 s give 0.505, 0.520 and 0.520: not sensitive.

By the table above ("What follows"), this is the row "one of them missed": no new grid. The
proposal for the largest cause waits for E2, which aims at that cause (calibration), and for
the error analysis.

**Order of work, step 6 (2026-12-19): E2's code done, not run on any real window.**
The fallback is in the stage (`engine/possession.py`) behind the optional parameters `image`;
no engine config sets them. `engine/bench_possession_e2.py` is the benchmark step
`--step image`: grid, selection, arms, bar. P2's points are fixed in the config as E1 chose
them.

- P2 is unchanged: at five grid points on all 17 windows every column of the table is
  identical, and E1 recomputed with the new code gives all 28,448 values and the decisions
  again.
- Tests on constructed scenes only. Of 23 deliberate faults the first tests missed four (one
  of them in a guard that did nothing, now removed); the rest are caught now.

Interpretations where the plan and `docs/possession.md` 5.2 are silent, approved by the
owner on 2026-12-19 as proposed, before the one run:

1. Relative speed: the slope of ball minus foot point over 0.12 s (the assembly's window for
   the ball), at least three positions, in the player's own box heights. A moving camera
   shifts both and cancels. Unknown speed disqualifies nobody, as in spatial mode.
2. Ball height is not judged: `size_ratio` needs a calibration. A ball in the air over a
   player's feet counts as a ball on the ground there.
3. Image mode takes no line decision, does not test a ball's jump (40 m/s is in metres) and
   hands no control from one track to the next (4.8 compares places, which the camera
   shifts). The test for a still, false ball does use box heights.
4. A frame's mode is its own; a held gap takes the mode of the last frame with evidence.
5. "Image mode alone" reads the window as if no frame had a valid calibration.
6. The bar's accuracy is conditional accuracy; its wrong attribution is a share of the
   reference A or B time on the frames compared. The spatial side is P2-lomo: on the frames
   it decides (first condition) and on calibrated frames (second).
7. Each fold takes its times from its own P2 point (0.12 s in all of them).
8. The bar is read on the pooled eight matches. The reading without Belarus stands beside it
   and decides nothing.

**Order of work, step 6, result (2026-12-19): E2, one run at `e0582fe`.** The bar passes on
the pooled eight, so by the rule above the fallback is on and P3 counts. It does not pass
without Belarus.

| Bar | Image mode | Spatial mode | Difference (points) | Allowed | |
|---|---|---|---|---|---|
| Inside P3, conditional accuracy | 0.844 (143 s) | 0.860 (378 s) | -1.6 | -5 | met |
| Inside P3, wrong | 13.1% | 13.6% | -0.5 | +3 | met |
| Calibrated frames, conditional accuracy | 0.864 (437 s) | 0.860 (437 s) | +0.4 | -5 | met |
| Calibrated frames, wrong | 11.6% | 11.7% | -0.1 | +3 | met |
| *Without Belarus:* inside P3, conditional accuracy | 0.788 (71 s) | 0.857 (372 s) | -7.0 | -5 | missed |
| *Without Belarus:* inside P3, wrong | 19.0% | 13.8% | +5.1 | +3 | missed |

P3-lomo against section 8, a development reading:

| Metric, pooled eight | P2-lomo | P3-lomo | 90% interval, P3 | P3 without Belarus | Target | P3 |
|---|---|---|---|---|---|---|
| All-interval accuracy | 0.519 | 0.691 | 0.614 to 0.770 | 0.704 | at least 0.60 | met |
| Wrong confident attribution | 8.5% | 12.3% | 8.7 to 16.0% | 13.6% | at most 10% | missed |
| Conditional accuracy | 0.860 | 0.849 | 0.808 to 0.892 | 0.838 | at least 0.80 | met |
| Above P1 on the same frames | 8.2 points | 7.2 points | 3.7 to 10.5 | | at least 10 | missed |
| Share error, mean over matches | 12.3 points | 13.1 points | | 13.4 points | at most 5 | missed |
| Unknown share of live time | 40.7% | 19.7% | | 18.3% | at most 25% | met |
| Replay time given to a team | 0.1% | 1.0% | | 1.1% | at most 5% | met |

| Match | All-interval, P2 | P3 | Wrong, P2 | P3 |
|---|---|---|---|---|
| Azerbaijan | 0.709 | 0.785 | 6.5% | 6.5% |
| Belarus | 0.064 | 0.620 | 0.0% | 5.6% |
| Estonia | 0.395 | 0.435 | 6.7% | 11.0% |
| Kazakhstan | 0.863 | 0.863 | 6.9% | 6.9% |
| Lithuania | 0.886 | 0.886 | 9.2% | 9.2% |
| NPL Victoria | 0.293 | 0.633 | 4.6% | 16.0% |
| Serbia 2 | 0.705 | 0.779 | 18.1% | 20.8% |
| Venezuela | 0.625 | 0.625 | 20.1% | 20.1% |

1. The fallback adds and takes nothing away: on every frame of A or B time where P2 names a
   team, P3 names the same one. It decides 128 s more, 104.5 s right and 23.5 s wrong (82%).
   Belarus gives 59 s of these (91% right), NPL Victoria 50 s (75% right).
2. The bar rests on Belarus, which is half of the time image mode decides on. Leaving out any
   other single match it still passes; without Belarus it fails. The comparison inside P3
   also sets different frames against each other. The second condition compares the same
   frames and holds with and without Belarus.
3. P3 exchanges one missed target for another. All-interval accuracy and the unknown share
   are now met, wrong attribution is not.
4. The choice is stable: seven folds and all eight together take image point 8 (`r_enter`
   0.5, `r_exit` 0.93, `v_rel` 1.7 box heights), without Belarus point 12 (`r_exit` 1.4). But
   only the fold without NPL Victoria has a point within the bound of 10% wrong; the others
   take the lowest wrong attribution, as the rule says. On all eight matches no point is
   within it (lowest 11.0%). `r_enter` and `v_rel` are the smallest of the grid, which is
   not extended.
5. During stoppages P3 gives 84.8 of 194 s to a team, P2 64.6 s.
6. Keeper spells: three more are right (Belarus `01954`, NPL Victoria `03469`, and 1.1 of 1.4 s
   on Estonia `02505`); Venezuela `01542` stays wrong.
7. Checks: P1 and P2-lomo give E1's stored values exactly; the bar and the pooled accuracies
   were counted again from the stored predictions with separate code, with the same result.

By the table "What follows" this is again the row "one of them missed": nothing is frozen, no
new grid. The engine configs do not set `image` yet; that waits for the owner, together with
the proposal from the error analysis (49 wrong spans, 75.0 s; the 20 longest hold 57.8 s).

**Order of work, step 7 (2026-12-19): error analysis of P3-lomo.** The 20 longest wrong spans,
looked at by Claude on frames with the engine's boxes, ball and state, and for doubtful
tracks on crops over the track's whole life; not yet checked by the owner. One cause each:
the earliest error without which the wrong team would not have been named.

| Cause | Seconds | Spans | Matches | What happens |
|---|---|---|---|---|
| Ball | 17.6 | 6 | 4 | a white or yellow boot taken for the ball (4 spans, 12.1 s, three of them Serbia 2), a marker cone, a spare ball beside the goal |
| Tracking | 17.5 | 7 | 4 | a track jumps to an opponent, mostly in a duel; the teams stage gives the whole track one team, wrong on one side of the jump |
| Team, keeper | 11.1 | 2 | 2 | the keeper has the ball and the teams stage gives him the other team |
| Possession logic | 8.3 | 4 | 4 | a near opponent in a duel, or one the ball passes, gets the control (3); a short touch does not (1) |
| Calibration | 3.4 | 1 | 1 | wrong scale makes a ball on the ground look airborne, no control possible |
| View, label | 0 | 0 | 0 | |

| # | Window | Start | Seconds | Cause | # | Window | Start | Seconds | Cause |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Venezuela `01542` | 46.1 | 7.0 | keeper | 11 | Belarus `01348` | 35.8 | 2.6 | ball (spare ball) |
| 2 | Serbia 2 `01609` | 46.7 | 4.7 | tracking | 12 | Serbia 2 `02333` | 38.6 | 2.5 | logic |
| 3 | Kazakhstan `02269` | 11.1 | 4.2 | keeper | 13 | Venezuela `01542` | 14.4 | 2.2 | logic |
| 4 | Serbia 2 `01609` | 27.4 | 3.7 | ball (boot) | 14 | NPL Victoria `03469` | 44.8 | 1.8 | tracking |
| 5 | Serbia 2 `02333` | 5.0 | 3.4 | ball (boot) | 15 | Kazakhstan `01565` | 38.7 | 1.8 | tracking |
| 6 | Serbia 2 `02333` | 33.4 | 3.4 | ball (boot) | 16 | Belarus `01348` | 15.6 | 1.8 | logic |
| 7 | NPL Victoria `01825` | 2.7 | 3.4 | calibration | 17 | NPL Victoria `01825` | 24.5 | 1.8 | tracking |
| 8 | Estonia `01728` | 19.0 | 3.1 | tracking | 18 | NPL Victoria `03469` | 39.0 | 1.8 | logic |
| 9 | Estonia `01728` | 44.0 | 2.9 | ball (cone) | 19 | Azerbaijan `02214` | 45.7 | 1.6 | ball (boot) |
| 10 | NPL Victoria `03469` | 0.0 | 2.8 | tracking | 20 | NPL Victoria `01825` | 15.7 | 1.4 | tracking |

1. Ball and tracking are level: 0.1 s apart, and spans 11 and 20 show both faults. Putting
   either one the other way changes the order.
2. The abstained 113.0 s are mostly the ball: missing too long 43.9 s, missing 16.0 s, rejected
   13.7 s; then loose too long 12.4 s.
3. If every span of a cause vanished, wrong attribution would fall from 12.3% to 9.4% (ball),
   9.5% (tracking), 10.5% (keeper), 11.0% (logic) or 11.8% (calibration). These are upper
   bounds for the 20 spans, not forecasts.

Sheets, close-ups and the scripts that drew them: `outputs/bench_possession_broadcast/image/spans/`
(local, footage).

**The one proposal (for the owner; nothing built): cut a track where its kit changes team.**
A tracklet whose crops change from one team's kit to the other's, and stay there, is cut at the
change; each part gets its own team.

- *Why this and not the ball.* The rule above asks for the largest cause and names a list, and
  tracks that change player are not on it: this deviates and needs the owner's word. By
  seconds the two causes are level. The seven tracking spans share one mechanism, found in
  four matches and visible in the kit. The ball spans have three different mechanisms, and
  the gap rules on 5.4's list (B1c, B1d) aim at none of them; a better ball detector means
  training. The keeper rule (G3) already missed its bar.
- *Where it is tuned.* GSR valid only, leave one game out as in section 5.5. There 3.8% of
  field rows still sit in tracklets of the other team's majority with the current tracker
  K0b (7.0% with K0, 0.8% on GSR's own boxes). Section 5.5 left a split rule aside for the
  choice of tracker, which has been made (section 5.8).
- *Adopted if,* on GSR valid, that 3.8% falls and team U and U_pt rise in every game;
  otherwise it stops there and the windows are not read again.
- *Then* one run on the 17 windows with every possession parameter as it is now (P2's and the
  fallback's points), no new grid. Detection, ball, tracking and calibration come from the
  cache; teams, assembly and possession run again.
- *Limits.* At best it brings wrong attribution just under 10%. It is not aimed at the margin
  over P1 or the share error, so missed rows of section 8 are likely to remain. This is the
  one follow-up round of decision 2.3-9.

**The cut, fixed before any result (2026-12-19; the owner approved building and testing it on
GSR valid the same day).** Branch `phase2/team-change-split`.

*Rule.* After the run's fit (section 5.5) and before the labels:

1. Crops. A player tracklet gets a crop every 0.4 s over its whole life (the fit and the
   labels keep their 16 candidates and 8 crops). Crops that are too small or occluded by
   the sampler's own flags carry no evidence: in a duel the torso shows the opponent.
2. Evidence. Each crop's feature is put on the line between the mean features of the two
   fitted teams: +1 at team A's mean, -1 at team B's, limited to that range. One crop is
   worth at most 0.4 s of evidence, so a single odd crop can never cause a cut.
3. Cut. Of all ways to divide the tracklet into stretches of team A and team B, take the one
   with the most evidence, where every cut costs `2 * evidence_s`. A tracklet is then cut
   once only when both sides carry at least `evidence_s` seconds of clear evidence. The cut
   lies midway between the last crop of one stretch and the first of the next.
4. Labels. Each part is a tracklet of its own from there on (new id, no velocity or gap fill
   across the cut). The run is not fitted again: the parts are placed in the same fit with
   the same label rules, and every tracklet that is not cut keeps its team exactly.

*Grid.* `evidence_s` 6, 4, 3, 2, 1 s, one parameter. Leave one game out, by team U pooled over
the other two games; a tie goes to the larger value (fewer cuts). 0.4 s is fixed.

*Judged* by the rule above on the held-out readings: impurity falls pooled, team U and U_pt
rise in each of the three games, against S2 and K0b as it is. Impurity can only fall when a
tracklet is cut, so the two U's decide. Also reported, not judged: number of cuts, the share
of cuts that separate two teams in GSR's truth, coverage, IDF1, cross-team transfers.

*Build order.* The rule is library code in `engine/teams.py`, the test
`engine/bench_team_split.py` with `configs/bench_team_split.yaml`. The stage, the
`tracklet_teams` contract and the engine configs change only if it is adopted.

**Result on GSR valid (2026-12-19, one run at `f16e259`): adopted.** Held out, leave one game
out; every fold picks `evidence_s` 1 s.

| | Game 2 | Game 3 | Game 5 | Pooled |
|---|---|---|---|---|
| Impurity ceiling | 3.3% to 1.0% | 3.9% to 0.7% | 4.1% to 0.9% | 3.8% to 0.9% |
| Team U | 0.889 to 0.963 | 0.867 to 0.975 | 0.867 to 0.961 | 0.873 to 0.967 |
| U_pt | 0.473 to 0.529 | 0.688 to 0.786 | 0.648 to 0.734 | 0.616 to 0.699 |
| Team accuracy | 0.965 to 0.989 | 0.956 to 0.992 | 0.967 to 0.989 | 0.962 to 0.990 |
| Cuts (right, same team, no truth) | 47 (45, 2, 0) | 88 (79, 5, 4) | 73 (68, 5, 0) | 208 (192, 12, 4) |

- 195 of 3,909 tracklets are cut. Of the 204 cuts with a truth on both sides, 192 (94%)
  separate two teams. Coverage rises from 0.985 to 0.996, cross-team transfers fall from 2.21 to
  1.98 per person-minute, IDF1 stays at 0.630; in-view switches rise from 7.00 to 7.20, because
  a cut inside one player's track is one.
- *Pooled over the grid* (6, 4, 3, 2, 1 s): team U 0.903, 0.920, 0.933, 0.950, 0.967; U_pt
  0.642, 0.658, 0.669, 0.684, 0.699. Better at every step down, so the choice sits at the edge
  of the grid. Shorter values were not in the grid and were not tried.
- *Checks.* The baseline equals the stored S2 and K0b result exactly (108 values); the impurity
  of all five points was counted again from the saved cuts by a separate script; after the
  rule moved into the stage, a second run from the caches (`131c065`) gives the same 852 values
  and the same cuts.
- *Limits.* Three games, and the detector, tracker and teams stage were chosen on them too. The
  gain in team U does not say how much possession gains: a change shorter than 1 s of clear
  evidence, or one between two players of a team, is still not seen.

Built in after that: `teams.split` (`evidence_s`, `every_s`) in the teams stage,
`tracklet_teams` with one row per part (key `track_id`, `first_frame`; parts disjoint; every
table written before stays valid, so `schema_version` stays 1), and assembly, which makes each
part a track of its own with the tracklet's `tracklet_id`. No config sets `split` yet: without
it the stage's output is unchanged.

**Next (waits for the owner).** The one run on the 17 windows with `split: {evidence_s: 1.0}`,
everything else as it is. It is the last round these windows allow (decision 2.3-9).

**Owner decisions (2026-12-19).** All five approved as recommended.

1. **2.3-5 Selection rule.** Highest all-interval accuracy among points with at most 10% wrong
   attribution, tie 0.005; not condition G's rule without the bound. Section 8 asks for
   both, and G's choice ended at 10.5% wrong.
2. **2.3-6 Image fallback.** Built and tested as E2: it is the only way to decide anything on
   a camera like Belarus. If it fails its bar, those frames stay `unknown`.
3. **2.3-7 Second condition for the bar.** Image mode must also hold against spatial mode on
   calibrated frames. This is stricter than `docs/possession.md` 5.2.
4. **2.3-8 Headline.** All eight matches, with the reading without Belarus beside it.
5. **2.3-9 Follow-ups.** At most one round on these windows before step 2.6.

## 6. Possession definitions (superseded by `docs/possession.md`, approved 2026-12-15)

The text below is the plan of 2026-12-11, kept as written. Its thresholds are the starting
candidates of `docs/possession.md`; its states are replaced there.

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
component is scored on GSR. **Closed 2026-12-15** (section 5.9): accepted at the level of
the pooled component and runtime targets of section 8, not as a claim of generalisation;
the configuration at `f6a8455` is the reference baseline for Phase 2.

| Step | Change | Reuses | Validation | Status |
|---|---|---|---|---|
| 1.1 | `engine/schema.py`, `engine/run.py`, `engine/__main__.py` | `video.video_fingerprint`, `eval.results`, `workspace` | synthetic video: resume, cache hit and miss, schema rejection | Done 2026-12-11: 82 tests (contracts, cache, resume, registry gate, entry point); smoke run on one stream window writes `source.json` and `run.json` |
| 1.2 | Ingest and shots stages | `video.resample_indices`, `shots.detect_shots` | one NPL Victoria window; cut precision and recall once labels exist | Done 2026-12-11: 27 new tests (engine 109); NPL Victoria window `03469` (real footage): 3,600 decoded frames (header 3,804), 1,500 processed, one main-camera shot, confirmed on a contact sheet, highest cut score 0.145 against the 0.3 threshold; cold 13 s, warm 0.3 s, 845 MiB peak. Cut precision and recall not measured: this window has no cut. Deviations accepted by the owner 2026-12-11: contract v1 amended without a version bump (new `frames`; `shots` signals replace `score_raw`); `source.json` frame count and duration renamed `container_*`. Registry rows gain `root` (`VIDEO_LOCAL_DIR` or `SOCCERNET_LOCAL_DIR`) so SoccerNet GSR can be registered; only `VIDEO_LOCAL_DIR` rows cover engine videos |
| 1.3 | Detection stage (arms S1, S2, S0) | `detection_rfdetr`, `tiling`, `detection` | GSR valid | Done 2026-12-11: `engine/detect.py` (one arm per run, every box from a score floor up, weights gated by the registry) and `engine/bench_detection.py` (same detector code on GSR); 35 new tests (engine 164). GSR valid in section 5.1: S2 best (person AP50 0.921, player recall 0.922, ball recall 0.591), 0.27 s per frame on RF-DETR, 0.06 on Soccana. NPL Victoria window `03469` with S2 (real footage): 1,500 frames in 403 s (0.27 s per frame), median 8 players per frame at score 0.5, contact sheet checked (a spectator behind the boards taken as a player, the keeper as a player). Deviations: T2 benchmarked too; ball on tiles moved to step 1.5 (it needs a ball position); thresholds leave one game out (valid has three games); registry rows take their root (`footage_for` for GSR) |
| 1.4 | Tracking stage (reset per shot, linking) | `tracking`, `tracklets` | IDF1 and switches on GSR valid | Done 2026-12-11: `engine/track.py` writes `tracklets` (a fresh tracker per shot, ids unique within a run, elapsed time fed on every frame, backfill of births), `tracks` gains `tracklet_id` and `det_id`; `engine/bench_tracking.py` on GSR valid with arms K0, K0b, K1 and oracles K2, K3 on S2, S0 and GSR boxes (section 5.2). Provisional: K0 ByteTrack at its starting values, no linking in the stage; S2 IDF1 0.671, 5.96 in-view switches and 2.85 cross-team transfers per person-minute, coverage 0.946. Real footage: NPL Victoria `03469` (ids hold, a fast pan breaks them) and Venezuela `01542` (three shots, ids reset at both cuts). Deviations in section 5.2 |
| 1.5 | Ball stage with masked camera motion | `touch.ball_track`, `touch.camera_motion`, `touch.ball_track_eval` | GSR ball | Done 2026-12-11: `engine/motion.py` writes `camera_motion`, `engine/ball.py` writes `ball_image`; `engine/bench_ball.py` on GSR valid (section 5.3); 43 new test functions (engine 254 tests). Provisional: C1 masked motion (0.34 m median after 1 s against 0.67 unmasked) and B1, Project 2's chain on S2 in image pixels: hit 0.718, off 0.199 (game 3: 0.28), against 0.605 and 0.080 for the top box. Compensation does not help the ball (B2 +0.2 points, inconsistent; B3 -2.4) nor people (K0c: S2 in-view switches 5.96 to 7.68). Real footage: NPL Victoria `03469` (ball held through the fast pan) and Venezuela `01542` (motion invalid exactly at the cuts). Deviations in section 5.3. The separate ball detector is dropped (owner, 2026-12-11) |
| 1.5a | Ball tracking reliability: bridged positions, frames without a GSR ball | `engine/ball.py`, `engine/bench_ball.py` | GSR ball | Done 2026-12-11: stage `ball` v2 with gap rules (`gap_fill_max_s`, `gap_check_diam`); `engine/bench_ball_gaps.py` (section 5.4). Bridges between pieces are on the ball in 13% of cases. Provisional: B1a, no position without a box: hit 0.675, off 0.121 (B1 0.715, 0.193), off lower in every game (game 3: 0.264 to 0.151; its hit 0.612). Frames without a GSR ball: about 61% of positions there are wrong objects (56-frame sample by Claude, owner to check 10). Real footage: NPL Victoria `03469` and Venezuela `01542` rerun with B1a |
| 1.6 | Teams stage, anchored across shots | `team`, `team_embedding` | purity, cross-shot consistency | Done 2026-12-12: `engine/teams.py` writes `tracklet_teams` (one row per tracklet: team A, B, referee or unknown, stage role, margin, reason), one fit per run over main-camera shots; `engine/bench_teams.py` on GSR valid, one pseudo-run per game (section 5.5); 33 new tests. Provisional: T3 (DINOv2-small and colour), `m_min` 0.2, referees from the detector, no keeper rule: S2 U 0.783, accuracy 0.948, coverage 0.927, purity median 0.952, 0 flips across 58 shots; keepers 14% wrong (game 3: 38%). K1t (team-gated linking) IDF1 0.733 against K1 0.711 and K3 0.742, for step 1.7. Real footage: Venezuela `01542` (same kits A and B on both sides of both cuts) and NPL Victoria `03469`. No deviations in arms or rule |
| 1.7 | Calibration stage: key frames, propagation, guard, reset at cuts | `calibration`, `touch.window_calib`, `touch.camera_motion` | GSR calibration: propagated error over time (cumulative drift, error distribution, valid coverage), not the 1 s motion figure of section 5.3 | Done 2026-12-12: `engine/calibrate.py` writes `calibration` (TVCalib key frames per main-camera shot, loss and consistency guards, propagation by C1 motion, fits cached per key frame) and `engine/bench_calibration.py` scores the grid on GSR valid from cached TVCalib fits (section 5.6); 50 new tests. Provisional: P2 blend, 1 s key frames, loss 0.024, consistency 2 m, carry up to 5 s by the rule, 2 s in the engine configs by owner decision (in sample U_cal 0.872, coverage 0.997): held-out U_cal 0.873, coverage 1.0, error median 0.61 m, p90 1.52 m, `jump_m` p99 0.10 m (forward 0.62 m); TVCalib every frame (F) is worse (U_cal 0.829) and jitters. Real footage: Venezuela `01542` (shot behind the goal rejected; last 2.5 s wrong after the consistency guard rejected two correct fits on a motion failure) and NPL Victoria `03469` (48% valid at 5 s carry, 43% at 2 s: close midfield views fail TVCalib). Owner decisions on the open findings: keep the consistency guard, carry 2 s. Assembly moved to step 1.7a. Deviations: D-tvcalib seeds within the loss guard; the consistency guard needs two neighbours |
| 1.7a | Assembly stage: `tracks` and `ball` in pitch metres, speed, ground assumption, K1t linking within a team, a keeper rule from calibrated positions | `calibration`, `tracklets`, `tracklet_teams`, `ball_image` | GSR valid: positions (U_pos), team U and cross-team transfers, keepers, velocity, ball metres (section 5.7) | Done 2026-12-13: `engine/assemble.py` writes `tracks` and `ball` (pitch metres where the calibration is valid, gap fill, velocity, keeper rule G3 as an arm, ball `size_ratio`); `engine/bench_assembly.py` on GSR valid from caches (section 5.7). Provisional: no linking (L1 and L2 raise IDF1, not team U, and add cross-team transfers), gap fill 1 s, velocity 1.0 s (circular, open), G0 keepers (G3 accuracy 0.856 under 0.9): U_pos 0.715, error median 0.78 m, p90 1.84 m; ball within 2 m of GSR's 79%. Ball stage fix (v3): `diameter_px` and `score_raw` were another frame's box. Real footage: Venezuela `01542`, NPL Victoria `03469`. Owner decisions on the four open findings (2026-12-13): velocity 1.0 s until step 2.3, interim `air_ratio` 2.0, gap fill 0 s, keeper rule later (step 2.x) |
| 1.8 | Benchmark report, arm selection, runtime and memory | all | written here | Proposal 2026-12-13 (section 5.8), approved by the owner the same day. Part A done 2026-12-13: K0b OC-SORT (buffer 1 s, high threshold 0.4) replaces K0 for both detectors (S2 U_pt 0.539 to 0.616, ahead in every game; cross-team transfers 2.84 to 2.21); K0d not adopted; S2 stays on ball U (+12.4 points; U_pt level); M1 fails both GSR's bar and the real-footage check, M0 stays; engine configs at `f6a8455`. Checkpoint approved by the owner 2026-12-13 (configuration frozen at `f6a8455`, section 8's GSR targets final). Done 2026-12-14: Part B, GSR test read once at `9cbbb64`, meets all eleven final targets pooled (player recall 0.920, precision 0.940, ball hit 0.729 and off 0.099 without Project 2's clips, cross-team transfers 2.46, purity median 0.932, calibration error 0.59 m and 1.47 m, coverage 99.0%, over 5 m 1.5%; U_pt 0.580 against valid's 0.616); game 8 weak. Part C, ten 60 s windows summed: 5,268 s cold, 8.9 s warm, peak RSS 2.1 GB, all met; calibration valid on 5% and 16% of main-camera frames on the two Belarus windows (TVCalib loss guard). Plan: Part A on GSR valid (trackers K0, K0b, K0d; detectors S2, S0; motion check M1 for Venezuela's failure), owner checkpoint, Part B GSR test once, Part C runtime on ten 60 s windows. Effort M. Planned at first as S. Includes: K0 against K0b on possession's lines (section 5.2), K0c only if section 5.3's finding 5 is resolved; S2 against S0 on runtime; GSR test for the ball with and without Project 2's 11 test clips (section 5.3); K0 against K0b also on the teams' impurity ceiling (section 5.5, finding 1) |

### Phase 2: possession engine and visualisation (v0.2)

| Step | Change | Validation | Status |
|---|---|---|---|
| 2.1 | `docs/possession.md` | owner review | Done 2026-12-15: approved by the owner (decisions 2.1-1 to 2.1-7, section 5.10); `docs/possession.md`, `docs/possession-annotation.md` |
| 2.2 | `possession.py` | synthetic scenarios: pass, dribble, duel, clearance, cut, ball gap, airborne | Done 2026-12-15 (section 5.11, PR 233; interpretations approved by the owner): stage `possession` in `engine/possession.py` (spatial mode, arm P2), contract replaced, 36 scenario tests; real footage: invariants only (annotation independence) |
| 2.3 | Possession evaluation: SoccerTrack events (ground-truth inputs, then pipeline), annotated windows, three arms | development only, parameters frozen before val and test | Part 1 done 2026-12-15 (section 5.12): condition G on eight SoccerTrack v2 matches (132831 and 128057 held out); every fold picks `r_enter` 2.5, `r_exit` 4.1, `v_rel` 8, `t_enter` 0.12; P2 leave one match out: conditional 0.881, all-interval 0.779, coverage 0.884, wrong 0.105, 11.8 points above P1 on the same frames; PR 234 merged; owner decisions 2.3-1 to 2.3-3 approved as recommended: 132831 held out beside 128057 for step 2.6, point 70 frozen for condition G, D1 reported as an inferred second reference; 2.3-4 approved: section 8's condition G rows read pooled over the two held-out matches, share error the mean of the two. Part 2, condition E: replay leakage measured first, from pass 1: 1.85% of live-view time (section 5.16); pass 2 done and labels frozen 2026-12-19 (section 5.17); plan approved 2026-12-19, code and synthetic tests done, inputs of all 17 windows complete, E1 run: P2 leave one match out: conditional 0.860, all-interval 0.519, coverage 0.604, wrong 0.085, 8.2 points above P1; E2 run: the image fallback passes its bar on the pooled eight (not without Belarus); P3 leave one match out: conditional 0.849, all-interval 0.691, coverage 0.814, wrong 0.123; error analysis done, ball and tracking level as largest causes; the one proposal, cutting tracks at a kit change, adopted on GSR valid (team U 0.873 to 0.967, impurity 3.8% to 0.9%), the run on the windows waits for the owner (section 5.18) |
| 2.3a | `engine/annotations.py`: loader and validator of the owner's possession labels, `python -m bfcv.engine annotations` | synthetic folders, rules broken one at a time; the window list equals the annotation instructions | Done 2026-12-16 (section 5.15): `engine/annotations.py`, `python -m bfcv.engine annotations [FOLDER] [--final] [--no-video] [--init]`; 51 tests (31 slips, each with its own message); the 17 real videos found and registered; playable end 60.0 s on four windows whose headers say 61 to 64 s; seven interpretations approved by the owner |
| 2.4 | Exports and quality report | schema tests; durations sum to the segment | Done 2026-12-15 (section 5.13): `engine/exports.py` writes `possession_spans.csv`, `match_stats.json`, `quality_report.json` from `possession` and `ball`; contract table `possession_spans`; 34 new tests; on the 16 condition G development halves (1.12 million frames) the spans and the partition sum to the source duration and the spans give back every frame's value; PR 236 merged; nine interpretations approved by the owner |
| 2.5 | `render/clip_view.py`: annotated MP4 and HTML viewer with synced top view, timeline and quality strip | visual check; rendered frame equals table frame | Done 2026-12-15 (section 5.14): `render/clip_view.py`, `render/clip_page.py`, `python -m bfcv.engine view`; 40 tests (every MP4 frame decoded back to its table frame); real footage by eye: Venezuela `02930` (full engine plus possession at point 70; six shots) and condition G 118575 1st (600 to 1,200 s); PR 237 merged; eight interpretations approved by the owner |
| 2.6 | One run on the unseen segment; report; tag `v0.2.0` (owner) | section 8 | Planned (S) |

### Later milestones (not started)

- v0.3 full matches: long video, cuts and replays, match clock, half-time, team
  consistency, checkpointing, memory.
- v0.4 events: touches, passes, receptions, turnovers, recoveries (reusing `touch/`).
- v0.5 analytics: passing networks, pressing, pitch control, team shape, set pieces moved
  onto the engine's tables.
- v0.6 model optimisation and generalisation: authorised footage, failure mining,
  fine-tuning where a measured weakness justifies it.

## 8. Acceptance criteria (GSR rows final, owner 2026-12-13; the others provisional)

| Metric | Data | Proposed v0.2 target | Basis |
|---|---|---|---|
| Player recall and precision at IoU 0.5 | GSR test | at least 0.90 and 0.90 (final) | valid at the frozen configuration 0.922 and 0.947; the earlier 0.95 came from another count (95.7% held out in Project 1). Test 0.920 and 0.940: met |
| Ball hit within one diameter on frames with a visible ball; wrong-object share | GSR test | at least 0.65; at most 0.15 without Project 2's 11 test clips, all of test reported too (final) | valid 0.678 and 0.109; 70 to 73% at set pieces. Test 0.729 and 0.099 (all of test 0.714, 0.100): met |
| IDF1, identity switches | GSR test | reported, no target (final) | valid 0.630, 7.0 in-view switches per min; v0.2 reads no identity across tracklets. Test 0.640, 7.5 |
| Cross-team transfers per person-minute | GSR test | at most 2.5 (final) | valid 2.21 (1.98 to 2.48 by game). Test 2.46 (game 8 3.39): met |
| Team purity median; segments under 0.8 | GSR test, final segment | at least 0.92; at most 10% (final for GSR) | valid 0.967, 0 of 58; test read for teams in 2026-10 (H1, H1g). Test 0.932, 0: met |
| Calibration position error median and p90; valid coverage; over 5 m among valid frames | GSR test | at most 1.0 m and 2.5 m; at least 85% of live main-camera frames; at most 2% (final for GSR) | valid 0.61 m, 1.52 m, 99.8%, 0.6%. Test 0.59 m, 1.47 m, 99.0%, 1.5%: met |
| U_pt (players: position within 2 m and team) | GSR test | reported, no target | valid 0.616. Test 0.580 |
| Possession state accuracy, time-weighted where both sides are known (conditional accuracy, `docs/possession.md` 7.3) | SoccerTrack 128057 and 132831 pooled (condition G, owner 2026-12-15; reading in section 5.12, 2.3-4), final segment (condition E) | at least 0.80, and 10 points above the reel's rule (P1) on the same frames | Condition G development, eight matches: 0.881, 11.8 points above P1 (section 5.12). On SoccerTrack optimistic: its ball is interpolated between the events the reference comes from |
| All-interval accuracy (abstention counts as wrong) | final segment | at least 0.60 (owner 2026-12-15) | 0.80 at 75% coverage |
| Wrong confident attribution | final segment | at most 10% of reference A or B time (owner 2026-12-15) | |
| Team possession share, absolute error | final segment, SoccerTrack 128057 and 132831 (mean of the two) | at most 5 points | Condition G development: mean 4.1, 13.4 on the most one-sided match (118576) |
| Transition timing error, median | same | at most 1.0 s | |
| Unknown share | final segment | at most 25% of the reference's live-view time, always reported | |
| Replay leakage | final segment | at most 5% of reference replay and other-view time attributed (owner 2026-12-15) | Development windows: 8.2% of that time is called main camera, an upper bound (section 5.16) |
| Runtime for 10 min, cold and warm; peak memory | M5 Pro, MPS | at most 3 h and 10 min; at most 16 GB | 0.25 s per forward pass. Ten 60 s windows summed (step 1.8): 1 h 28 min cold, 9 s warm, 2.1 GB |

Every phase keeps the set-piece goldens, the firewall and the wheel test green. Expected
values are never edited to make a test pass. An intentional change records its reason and
its independent check here.

## 9. Risks (by impact on reliability, then progress)

1. Open-play ball tracking bounds possession accuracy.
2. No independent broadcast possession ground truth without owner annotation.
3. Footage permissions for streams and Wyscout are unverified.
4. TVCalib: converged wrong fits (low loss on midfield views with too few lines, section 5.8 follow-up; a feature guard is proposed in 5.9), wrong line classes on low cameras (Belarus: out of the supported conditions, 5.9), zoom drift, about 40 min per 10 min of video. The TVCalib wrapper `run_inference.py` is not under version control (5.9).
5. Replays and close-ups counted as live play: the shots stage calls replays and wipes main camera (Belarus `01954`). Measured on the annotated development windows before a detector is considered (owner, 2026-12-15): 1.85% of live-view time, under the 2% threshold by 1.3 s (section 5.16).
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
