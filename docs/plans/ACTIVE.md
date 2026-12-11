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

### 5.3 Step 1.5 proposal: camera motion and ball (for owner review, 2026-12-11)

Status: approved by the owner 2026-12-11 (all four questions as recommended, end of this
section); implementation on `phase1/ball`.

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
| 1.4 | Tracking stage (reset per shot, linking) | `tracking`, `tracklets` | IDF1 and switches on GSR valid | Done 2026-12-11: `engine/track.py` writes `tracklets` (a fresh tracker per shot, ids unique within a run, elapsed time fed on every frame, backfill of births), `tracks` gains `tracklet_id` and `det_id`; `engine/bench_tracking.py` on GSR valid with arms K0, K0b, K1 and oracles K2, K3 on S2, S0 and GSR boxes (section 5.2). Provisional: K0 ByteTrack at its starting values, no linking in the stage; S2 IDF1 0.671, 5.96 in-view switches and 2.85 cross-team transfers per person-minute, coverage 0.946. Real footage: NPL Victoria `03469` (ids hold, a fast pan breaks them) and Venezuela `01542` (three shots, ids reset at both cuts). Deviations in section 5.2 |
| 1.5 | Ball stage with masked camera motion | `touch.ball_track`, `touch.camera_motion`, `touch.ball_track_eval` | GSR ball | Approved 2026-12-11 (section 5.3), in progress (M). Consider a separate ball detector (S2's ball recall) next to the people detector (owner, 2026-12-11), judged end to end |
| 1.6 | Teams stage, anchored across shots | `team`, `team_embedding` | purity, cross-shot consistency | Planned (M) |
| 1.7 | Calibration stage: key frames, propagation, guard, reset at cuts | `calibration`, `touch.window_calib`, `touch.camera_motion` | GSR calibration | Planned (M) |
| 1.8 | Benchmark report, arm selection, runtime and memory | all | written here | Planned (S). Includes: separate player and ball detectors (S0 for people, S2 for the ball) against S2 alone, end to end; K0 against K0b on possession's lines (section 5.2) |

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
