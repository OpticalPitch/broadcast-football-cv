# Project 1: Broadcast Pitch Control, Practical Version

Continuation of the MSc thesis pipeline as a lean, practical tool. The thesis repo (`soccernet-setpiece-vision`) stays frozen at tag `v1.0-thesis` as the graded reference. This project lives in a new repo.

## Principles

- Practical tool, not a thesis: no CRISP-DM structure, no report scaffolding, one way to run things.
- Every change is checked against a fixed eval set before it is merged. Few metrics, each tied to a practical question.
- Honest status wording: "validated proof-of-concept" until the ranking test (A4) passes.

## Known Issues (from thesis evaluation)

1. `pc_in_box` sign inversion in the penalty area, clip-level bias about +0.204
2. Autonomous ball positioning in only 21/33 clips
3. Zero-velocity assumption
4. Only tested on one broadcast source
5. Weak cross-clip ranking; pipeline does not beat the GT-mean baseline at frame level

## Constraints

- Ultralytics YOLO is AGPL-3.0: keep detectors behind an interface so they can be swapped.
- SoccerNet data and weights trained on it: non-commercial use only.
- No broadcast frames in public material beyond the short clips SoccerNet approved; prefer pitch-view visuals.

## Step 0: Repo setup and migration

- [x] Tag thesis repo `v1.0-thesis`, add a pointer to the new repo in its README header
- [x] Correct the thesis README headline: ICC describes within-clip dependence, not pipeline vs GT agreement
- [x] Create new repo with this structure:

```
<repo>/
├── src/<pkg>/
│   ├── detection.py
│   ├── tracking.py
│   ├── team.py
│   ├── ball.py
│   ├── calibration.py     # TVCalib wrapper, cached homographies
│   ├── velocity.py
│   ├── pitch_control.py
│   ├── eval/              # small metric set, see Eval
│   └── cli.py             # run | eval | render
├── configs/               # one YAML per experiment
├── notebooks/             # exploration only, read outputs, no pipeline logic
├── tests/
├── docs/                  # TVCalib setup, data licensing
└── README.md              # what it does, current results, one quickstart
```

- [x] Port `_pipeline_core.py` stage by stage behind simple interfaces (`Detector`, `Tracker`, `TeamAssigner`, `BallTracker`, `Calibrator`)
- [x] Regression check per ported stage: new output matches thesis output on the 33 clips
- [x] Keep uv, lockfile, fixed seeds, pytest

### Owner decision 2026-11-21: golden drift on the M5

The goldens were written on an Apple M3 (8 cores), and the slow golden test passed there with exact equality up to 2026-11-16 (`ba8bbc2`). On the owner's new machine, an M5 Pro (18 cores), it fails on SNGS-066 and SNGS-067 by float differences in the last digits. The owner chose option 1: exact bit parity is not reachable on the M5, so the slow test compares float columns within explicit tolerances, and the thread count becomes a config value.

Diagnostics, run 2026-11-21 on the M5 with the unchanged code and goldens:

- Ultralytics 8.3.107 sets `NUM_THREADS = min(8, cpu_count - 1)`: 7 on the M3, 8 on the M5 Pro. `select_device` calls `torch.set_num_threads(NUM_THREADS)` whenever a predictor is set up, so pinning `OMP_NUM_THREADS` or `torch.set_num_threads` beforehand has no effect: runs at 1, 4 and 8 gave identical tables.
- With `ultralytics.utils.torch_utils.NUM_THREADS` overridden, and the count checked inside all 1000 forward passes, 1 thread gave the same tables as the default 8, and 7 threads gave other ones. 7 threads on the M5 does not give the M3's numbers either. The detector drift therefore depends on the thread count and on the hardware.
- The projection drift does not depend on the thread count: the first `x_m` difference of SNGS-066 is the same at 1 and at 7 threads (1.7868230274969223 against 1.7868230274964867, 4e-13 m).
- Largest drift at 8 threads over both clips. Row counts were equal everywhere, and no integer, bool or string column differed. Box pixels 1.83e-4 px, `conf` 1.01e-6, player metres 1.71e-5 m, resting ball 4.3e-13 m (6.6e-6 m at 7 threads, where the ball box moves), pitch control 1.56e-7 (`pc_in_box`). The HSV features did not differ.

Decided:

- Absolute tolerances in `tests/test_pipeline_golden.py`, stated and justified there: box pixels 1e-3 px, `conf` 1e-5, pitch metres (players, the resting ball, the ball of the pitch-control table) 1e-4 m, pitch-control metrics 1e-6. That is 5.5x to 10x the drift measured on the two clips.
- Exact: row counts per frame, column names and dtypes, frame, track id, team, referee flag, the other count columns, ball presence and pitch-control presence. A float column without a tolerance (the HSV features) is exact too.
- The fast golden tests on stored tables stay exact. `data/golden/` and its manifest are untouched.
- `num_threads` is a top-level config value (8 here). It is applied in the Ultralytics adapter (`bfcv.detection.pin_ultralytics_threads`, which overrides `NUM_THREADS`) and for RF-DETR (`torch.set_num_threads`, `bfcv.determinism.set_num_threads`; neither `rfdetr` 1.12.1 nor `trackers` resets the count). It is set in `thesis_baseline`, `a2_team_colour`, `l1_rfdetr_medium` and `a6_r2`. In `thesis_baseline` it is the one value that is not the thesis's: the thesis ran at Ultralytics' default. Without the key, a config runs at the library default as before.
- A pipeline `bfcv run` leaves `run.json` (commit, dirty flag, machine, thread count) next to its detections, and every results table has the columns `machine` and `num_threads`, null where no card says.
- A tolerance is never loosened without another written decision here.

Result, 2026-11-22, full cohort on the M5 at 8 threads, commit `706a12c`, data local and all eleven files matching `tests/golden/MANIFEST.sha256`: **not met. 31 of 33 clips pass, 2 fail.** Two runs gave identical numbers, so the run is reproducible on the M5 at 8 threads.

- SNGS-040: `pc_at_ball` is 1.4e-6 off in frames 10 and 12, over the tolerance of 1e-6. Detections and the ball are within their tolerances. Over the other clips `pc_at_ball` drifts up to 8.65e-7.
- SNGS-100: one track tips over. Track 12: in frame 8 its box moves by up to 0.93 px while its score stays identical, and the foot point moves by 7.6 cm. The position is over 1e-4 m until frame 16, the box over 1e-3 px until frame 31: 24 of 709 detection rows. Two of them have jersey HSV means up to 1.34 off (OpenCV units), since the crop band moved with the box. The returned boxes are ByteTrack Kalman states, so the cause is most likely a near-tie in frame 8 (NMS or the merge of the TTA boxes) going the other way, which the filter then carries for eight frames (7.6, 2.8, 1.0, 0.35, 0.1 cm). Every discrete column is exact (rows, frames, track ids, teams, referee flag). In the pitch control of the clip, 10 of 31 rows move: `pc_in_box` by up to 1.4e-4, `pc_mean` by 1.4e-5.
- Largest drift on the 31 clips that pass: box pixels 3.66e-4 px, `conf` 2.29e-6, player metres 1.79e-5 m, ball 9.3e-6 m (where the ball box moves), pitch control 8.65e-7 (`pc_at_ball`).

Owner decision, 2026-11-22: **a second stage**, with the values proposed (option A). The strict tolerances above stay for every row. Per clip, a bounded number of rows may lie over them, each within a loose bound. The structure and every discrete column stay exact, and those rows are printed.

| Table | Most rows per clip over strict | Loose bound per row |
|---|---|---|
| Detections | 30 (SNGS-100: 24 of 709) | box 2 px, `conf` 1e-4, position 0.2 m, jersey HSV 3.0 (OpenCV units) |
| Pitch control | 15 (SNGS-100: 10 of 31, SNGS-040: 2) | metrics 1e-3, ball 0.2 m |
| Ball | no budget | strict only |

Jersey HSV is exact in the strict stage. It joined the second stage in the same decision, after the check of the rule on the stored tables of SNGS-100 showed that the two tipped rows fail on it as well. A tolerance or a budget is never loosened without another written decision here.

Result of the second stage, 2026-11-22, full cohort on the M5 at 8 threads: **met, 34 passed** (33 clips and the cohort test, 23 min 45 s). Only the two clips above use the budget: SNGS-100 with 24 detection rows and 10 pitch-control rows, SNGS-040 with 2 pitch-control rows. The fast golden tests pass, exact (55).

Check at 7 threads, reported and not judged (SNGS-066 and SNGS-067): both pass with no row over the strict tolerances. The ball drifts by 9.7e-6 m there, since the ball box moves, against 4e-13 m at 8 threads. Players drift by 2.1e-5 m and pitch control by 3.7e-7.

## Eval (build right after Step 0)

One command, `cli eval <config-name>`, writes one results table per run.

| Question | Metric |
|---|---|
| Does the penalty box work? | `pc_in_box` clip-level bias |
| How close are we overall? | Clip-level MAE per metric vs GT |
| Can it rank set pieces? | Spearman between predicted and GT clip ranking |
| Would a coach get the same order? (A4) | Sets of 10 clips: Spearman and top-3 overlap, predicted vs GT |
| How many clips run without help? | Autonomous ball coverage, fallback rate |
| Where does the error come from? | GT substitution: rerun with GT positions / GT teams / GT ball / GT homography, compare MAE |

- [x] Implement the five checks above, nothing more for now
  - [x] GT teams and GT positions substitution. Per-frame Hungarian matching in pitch metres, gate `eval.match_gate_m` (5 m, measured). The player set stays the pipeline's: GT teams gives matched rows their GT side and the rest their cluster's majority side; GT positions moves matched rows to GT and adds no missed players
  - [x] GT homography substitution. Per-frame H fitted from the label box bottoms (`bbox_image` to `bbox_pitch_raw`), cached in `eval.gt_homographies` on the first eval run (needs `SOCCERNET_LOCAL_DIR` once). Pipeline feet reprojected under GT H; the pipeline resting ball is kept
  - [x] Start in plan mode; one PR per substitution, same as the Step 0 cut points
- [x] Wire `bfcv run <config>` to write the stage outputs to the config's `outputs:` paths; needed before A1 so a changed config can be run and then evaluated. Verified end to end: all three tables equal the goldens exactly (33 clips, 44 min CPU). `run` refuses outputs under `data/golden/`, so `thesis_baseline` keeps reading the goldens and new configs write to `outputs/<name>/`
- [x] Store run results with config name and commit hash for comparison
- [x] Machine and thread count in every results table (`machine`, `num_threads`), from the run card the pipeline run leaves next to its tables (2026-11-21, Step 0 decision). Since that decision, the slow golden test compares float columns within stated tolerances. The exact-equality results recorded above were measured on the M3 and stay as written
- [x] Thesis-grade statistics (ICC, Bland-Altman, bootstrap) only when publishing a result, not per run **Closed 2026-11-24 by the owner, not done:** deferred by design; it comes back as its own entry if a result is published.

## A1: Team assignment in the box

- [x] GT substitution first: does `pc_in_box` bias disappear with GT team labels? If not, the problem is elsewhere. It halves (+0.204 to +0.097, box MAE 0.250 to 0.117) but does not disappear. GT players with the pipeline resting ball alone give +0.100, so the other half sits on the ball / attack direction side
- [x] Assign team per tracklet (majority vote) instead of per frame; cheapest fix, try first. Already the case in the thesis port: KMeans clusters per-track mean HSV, 0 of 1065 tracks carry more than one label. The team error is HSV purity plus the k=3 rule (third cluster ignored: 20% of player rows; defence on the attack's side in 14% of frames)
- [x] Replace HSV/KMeans with appearance embeddings, clustering in embedding space. Kept: `a1_dinov2_teams` (DINOv2-small, Apache 2.0, torso band, per-clip UMAP to 3-d, KMeans k=2), the best of 14 variants scored on PC-window crops. Full run against thesis_baseline: `pc_in_box` bias +0.210 (+0.204), clip MAE pc_mean 0.122 (0.197), pc_in_box 0.219 (0.250), pc_in_third 0.107 (0.155), pc_area_gt_0p5 0.134 (0.219), pc_at_ball 0.097 (0.052, worse); Spearman pc_mean 0.58 (0.22), pc_area_gt_0p5 0.56 (0.11). Cluster purity vs GT sides 0.85 (HSV 0.88 with its third cluster). SigLIP on full boxes (`a1_siglip_teams`) was worse (bias +0.311, purity 0.70) and stays as a recorded negative result
- [x] Done when `pc_in_box` bias and box MAE reach the GT-teams bound (+0.097 / 0.117 on the thesis cohort). The remaining ~+0.10 comes from the ball / attack direction side, outside A1. Not reached: no unsupervised variant moves the bias (all +0.19 to +0.32); likely limits are goalkeepers forced into a team by kit with k=2 and ~30 tracks per clip. Next: the ball / attack direction half **Closed 2026-11-24 by the owner, not done:** the bound was not reached, as recorded here and in M1 ("reached with a limit"); the rest of the bias sits on the ball and attack direction side, outside A1.

## A2: Ball coverage

Finding from A1 (thesis goldens, GT players and GT teams, frames 1 to 31): the pipeline resting ball is a median 1.0 m from the GT ball, but in 5 of the 21 paired clips (SNGS-199, 050, 193, 075, 040) it is 20 to 44 m off. The half is always right, so the box side is right, but the attacking team (nearest player to the ball) flips in 68 to 100% of those clips' frames, which inverts `pc_in_box` there. This is the other ~+0.10 of the bias that teams cannot fix (GT players with the pipeline ball give +0.100). Both sides are needed: with pipeline teams the GT ball alone does not lower the bias (+0.218), and with GT teams the bias stays near +0.097 either way. First step: find out which object the ball stage picks in those 5 clips and whether gating would reject it.

- [x] Diagnosis (frames 1 to 31, thesis cohort; the thesis ball pass rerun on CPU reproduces `ball_positions.parquet` exactly). Ball error is the resting ball vs the GT median over frames 1 to 5; 5 m counts as wrong.
  - It is a corner problem. 15 of 16 direct free kicks are right (median 0.8 m, the ball is 11 to 30 px wide). Of 17 corners, 1 is right, 4 wrong and 12 have no ball: the corner ball is 8 to 12 px wide at 1920 px, about 5 to 8 px at the 1280 input. SNGS-193, the fifth wrong clip, is the free kick: its ball has no label before frame 13 and is never detected, so its resting ball is judged against the GT median over frames 13 to 31
  - Wrong picks: the penalty spot in SNGS-199 and 040 (0.6 m from the spot, a stationary track at score 0.40 / 0.27), boots in 075 and 050, part of a player in 193 (raw boxes at score 0.18 to 0.24). ByteTrack is not the cause: raw `predict` at the same conf gives the same picks and the same coverage
  - Recall: at score >= 0.15 the 1280 input finds the corner ball in 3 of 16 labelled corners, 1920 full frame in 5, 640 px tiles at native scale in 9, and 640 px tiles upscaled 2x (imgsz 1280, 20% overlap, 8 tiles per frame) in 13
  - SNGS-079 is found but lands just outside the pitch (a corner ball on the line plus calibration error), so the strict `on_pitch` check drops it; a 2 m margin keeps it
  - Best combination, tuned on these 33 clips with no held-out set: free kicks unchanged (1280 raw, score >= 0.25), corners with 2x tiles, score >= 0.25, only candidates within 3 m of a pitch corner, 2 m pitch margin, max score per frame, thesis frame priority over frames 1 to 31. Result 28 right, 0 wrong, 5 without a ball (067, 125, 145, 193, 199), median error 0.94 m, against the thesis 16 / 5 / 12. Without the corner prior the tiles bring 4 wrong clips back (025, 075, 116, 199); frames 1 to 5 only give 25 right; the penalty spot gate adds nothing once the corner prior and score >= 0.25 are in
  - The corner prior uses the clip's action class (from the labels here, from event data or the analyst in use). Tiling costs about 8x the ball pass, so it runs on corner clips only
  - Order of the build PRs: ball accuracy in eval check 4, then the tiled corner locator as a new `BallTracker` next to the thesis one (config `a2_*`), then the Kalman tracker, then the fallback for the remaining 5 clips (ball in the taker's hands or out of view)
- [x] Ball accuracy in eval check 4: `n_paired`, `median_error_m`, `n_off_5m` over the autonomous clips, against the GT resting ball (median of the GT ball over the `ball:` rest window, else over all GT frames), threshold `eval.ball_off_m: 5.0`. Thesis baseline and A1 (same ball): 21 paired, median 1.13 m, 5 off
- [x] Ball-only detector at 1280 input with SAHI tiling; compare TrackNet or WASB if recall stays low. Built as config `a2_corner_tiles` (A1 teams plus the diagnosis picker): raw `predict` without ByteTrack on frames 1 to 31 at score >= 0.25, own tiling and NMS (no SAHI) on corner clips only, 3 m corner gate on corners, 2 m pitch margin. TrackNet and WASB are not needed for coverage
  - Eval reproduces the diagnosis: 28 of 33 autonomous, 28 paired, median 0.94 m, 0 off 5 m (thesis and A1: 21, 1.13 m, 5 off). No ball in 067, 125, 145, 193, 199
  - `pc_in_box` bias does not move: +0.210 over 28 clips (A1 +0.210 over 21). On the 19 clips both have a ball: A1 +0.190, A2 +0.196, while the ball term `pc_at_ball` MAE drops from 0.081 to 0.016. A2's pipeline ball now scores the same as the GT ball (+0.196), so with pipeline teams the ball is no longer a bias source; the remaining bias is on the team side (GT teams: +0.079)
  - The 9 newly covered clips (025, 079, 086, 103, 116, 140, 154, 167, 187, mostly corners) are harder: bias +0.242, `pc_mean` MAE 0.33, Spearman around 0. They pull the full-cohort numbers down (`pc_mean` MAE 0.18 vs 0.12, Spearman 0.21 vs 0.58), so compare runs on a shared clip set
  - Split by action (A2, 28 clips): free kicks bias +0.167, GT teams bring it to +0.021, so the free-kick bias is the team side. Corners bias +0.261, `pc_mean` MAE 0.35; GT teams only give +0.217, and GT ball, positions and homography give nothing
  - Corner cause (GT labels, frames 1 to 31): the player nearest the ball is the taker, standing off the pitch in 74% of corner frames (median 0.9 m outside, max 2.0 m; the labels may be clipped at 2 m). The pipeline drops players whose foot point is off the pitch, so the nearest remaining player is a median 29 m away and the attacking team flips in 63% of corner frames (free kicks 7%). The GT pitch control keeps all players, off-pitch ones included. A 2 m player margin keeps the taker in every GT corner frame. Not fixed here: thesis behaviour, the fix is its own PR measured through eval
  - [x] Player pitch margin (config `a2_player_margin`, `player_pitch_margin_m: 2.0`, 0.0 in every earlier config). Ball rows unchanged (28, 0 off). Overall bias +0.210 to +0.199. Corners: bias +0.261 to +0.233, `pc_at_ball` MAE 0.091 to 0.043, `pc_mean` MAE 0.347 to 0.332. Free kicks unchanged (+0.167 to +0.169). The GT taker now has a pipeline row within 3 m in 61% of corner frames (34% before), but the nearest pipeline player is still not the GT nearest player in about half the corner frames. The taker is missing in the other 39%: either not detected, projected more than 2 m out, or without a team. Next step is to split those cases
  - Why the taker is missing (player tracker rerun on 15 corner clips, frames 1 to 31, 465 frames, A2 config): in rows 59%, not detected 30%, detected but projected more than 2 m out 10%; no untracked or team-less cases. Not detected means no player box overlaps the taker at all, although he is fully in view (not cut at the image edge, median 79 px tall, the same as detected takers). Raw `predict` at conf 0.01 finds a player box on him at score 0.15 to 0.25 in 30 of these 141 frames and above 0.25 in 12; 34 frames have no box at all; SNGS-154 labels him a referee (score 0.62). Clips 050 and 075 never detect the taker, 167 almost never. The 2 m margin came from clipped labels: `bbox_pitch` stops at 2.0 m, `bbox_pitch_raw` goes up to 2.9 m, and projection error adds a median 1.1 m (p90 3.0 m). 079 and 110 lose the taker mostly to the margin; a 3 m margin keeps the detected taker in 305 of 324 frames (2 m: 276)
  - [x] Clip-level attacking team plus 3 m player margin (config `a2_clip_attack`: `pitch_control.attack_team: clip`, `attack_gate_m: 5.0`, `player_pitch_margin_m: 3.0`; every earlier config sets `attack_team: frame`, the thesis rule). One attacking team per clip: majority vote of the frames whose nearest player is within 5 m of the ball, the per-frame rule only on a tie or without votes. The gate was set from geometry before any eval: the GT taker stands at most 4.1 m from the resting ball (3.0 m on corners), and without the taker the nearest pipeline player on a corner is a median 30 m away. This departs from the thesis per-frame split; the GT reference stays per frame, but its attacking side is constant in 29 of 31 clips
    - Against `a2_player_margin` on the same 28 clips (ball rows unchanged: 28 paired, 0 off): overall bias +0.199 to +0.176, `pc_mean` MAE 0.174 to 0.155, Spearman `pc_mean` 0.31 to 0.46. Corners: bias +0.233 to +0.185, `pc_mean` MAE 0.332 to 0.291, `pc_at_ball` MAE 0.043 to 0.077. Free kicks identical. GT teams substitution bias +0.090 to +0.050
    - 2x2 of rule and margin (reruns of pitch control on both runs' detections): the vote does the bias work. The 3 m margin lowers the corner bias only under the per-frame rule (+0.233 to +0.216); under the vote it changes no vote, only `pc_at_ball` MAE (0.122 at 2 m, 0.077 at 3 m)
    - Per corner clip: 11 of 13 vote, every vote unanimous, and the voter is always on the GT taker's side. 050 and 075 have no votes (taker never detected) and fall back to the per-frame rule. In 025, 140 and 154 the taker sits in the other team's cluster, so the attack is wrong in every frame there; this is why `pc_at_ball` gets worse than per frame and why the per-frame attacking side matches GT in only 57% of corner frames (47% before; free kicks 87% both). The remaining corner error is the taker's team assignment, not the vote
    - GT reference: the taker is missing from the GT labels in many frames of 079, 103, 110 and 116 (GT nearest player more than 5 m from the ball in 18 to 31 of 31 frames), and the GT attacking side flips in 079 and 116, so these clips cannot fully agree with any clip-level rule
  - Side effect: without the ball ByteTrack, the first clip of a run (SNGS-066) loses a thesis quirk. `BYTETracker.__init__` resets the shared id counter, so in the thesis the ball tracker created on frame 1 made later player ids collide with frame-1 ids. Only that clip differs from A1 (872 vs 858 rows, team agreement 98%); all other detections are identical
- [x] Kalman ball tracker with gating, gap interpolation, `ball_lost` flag, per-frame velocity and acceleration. Config `a2_ball_track` (`a2_clip_attack` plus a `ball_track:` section), a fourth output table with one row per frame 1 to 31 (`x_m, y_m, vx_mps, vy_mps, ax_mps2, ay_mps2, observed, ball_lost`), behind a new `BallTrackFilter` protocol. The resting ball is not taken from the track
  - Same boxes as the resting ball locator. A segment starts at the best box that passes the pitch margin and, on corners, the 3 m corner gate; after that the corner gate is off (the kicked ball leaves the corner) and each frame takes the box nearest the prediction inside a chi2 gate (9.21, 2 dof). Gaps up to 5 frames are filled by an RTS smoother; a longer gap ends the segment and the frames outside every segment are `ball_lost` (NaN, no extrapolation)
  - Singer model (acceleration decays with `acc_tau_s` 0.1 s), not plain constant acceleration: on a synthetic rest-then-kick the constant-acceleration filter kept accelerating after the kick (25 m/s became 29 to 40 m/s by frame 31). Parameters chosen on synthetic kicks of 15 to 35 m/s with 0.3 to 1 m box noise (every post-kick box stays in the gate, the acceleration peaks at the kick frame), not on the cohort GT. Known limits from the synthetic tests: about 1 to 2 m/s apparent speed at rest from box noise, up to about 10% speed overshoot right after a hard kick. A ball in the air is projected on the ground plane, so its speed is the apparent ground-plane speed
  - Purely additive: detections, ball positions and pitch control are identical to `a2_clip_attack` (exact table equality), and eval checks 1 to 5 are unchanged
  - Check 4 track rows: 949 frames with a GT ball, 82.4% tracked, median 0.94 m from the GT ball, p90 1.65 m, 0 frames off 5 m. The 5 clips without a ball are lost in every frame; on the 28 clips with a ball 90.1% of frames are tracked. Free kicks 95.5% tracked, median 0.78 m; corners 68.8%, median 1.04 m (fewer boxes: 52% of corner frames have an accepted box, 93% on free kicks)
  - The motion part is not validated on real data yet: frames 1 to 31 hold mostly a resting ball. Tracked speeds: corners median 1.1 m/s, max 5.5 m/s; free kicks median 0.6 m/s, max 15.9 m/s; frames 17 to 31 are a median 0.91 m from the GT ball. Velocity and acceleration in flight need frames past 31, where the ball detector does not run (`max_frame: 31`; tiling makes corners about 8x more expensive). Open for A3 and the Project 2 handover
- [x] Fallback: analyst clicks the ball position once, rest stays automated. Config `a2_ball_fallback` (`a2_ball_track` plus `ball_fallback:`). `bfcv click <config> <clip_id>` shows the clip's frames that have a valid homography; the analyst clicks the resting ball once, frame and full-resolution pixel go to `data/clicks/ball_clicks.csv` (gitignored). A clip without a ball takes its click, projected with the clicked frame's homography, as the resting ball with `autonomous` False; clips with a ball are never touched. Only configs with a fallback write the `autonomous` column, so the thesis schema stays. The Kalman track of a clicked clip stays lost (no boxes)
  - Clicked: 067, 125, 145, 193, 199. In 145 the ball boy still carries the ball through frames 1 to 31, so the click marks the corner spot it is taken from; in that clip the pitch control window shows the setup, not the corner itself
  - All 33 clips have a ball (28 autonomous, 5 fallback, fallback rate 0.15). On the 28 autonomous clips detections, ball positions, pitch control and ball track are identical to `a2_ball_track`
  - Fallback vs GT resting ball: 3 of 5 paired, median 0.76 m, 0 off 5 m (067 1.04 m, 193 0.76 m against the median of its GT frames, which start at 13, 199 0.20 m). 125 and 145 have no GT ball to compare against
  - Pitch control checks now score 31 clips (28 before; the GT reference has 31): `pc_in_box` bias +0.176 to +0.168, `pc_mean` MAE 0.155 to 0.146, `pc_in_box` MAE 0.198 to 0.188, Spearman `pc_mean` 0.46 to 0.49; GT teams bias +0.050 to +0.047. The clicked clips do not pull the numbers down
- [x] Attacking side when no taker is seen (config `a2_attack_fallback`: `a2_ball_fallback` plus `pitch_control.attack_fallback: farther_from_goal`). Taken up 2026-10-10 after the A5 round trip showed again that pitch control hangs on the attacking side
  - Diagnosis on `a2_ball_fallback`, 31 clips, pipeline team clusters mapped to GT sides by the matched players: the clip's attacking side is right in 23 clips and wrong in 8. Where it is right, `pc_mean` is off by a mean 0.056 and the `pc_in_box` bias is +0.081; where it is wrong, 0.403 and +0.419. The 8 clips carry the error: 050 and 075 (no vote, the taker is never detected, the per-frame rule decides), 140 and 193 and 030 and 093 (a vote for the wrong cluster), 025 and 154 (team purity 0.56 and 0.63, no rule can be right). Median team purity 0.86
  - Four rules that need no taker, each as a per-frame vote, tried on GT players and on the pipeline's: fewer players within 25 m of the goal on the ball's side (GT 29 of 31, pipeline 22), players on average farther from that goal (28, 25), farther by the median (27, 22), not the team of the player nearest the goal (28, 17). The vote itself: 23
  - Decided before the run: the mean-distance rule only as the fallback when the vote has no winner, in place of the per-frame rule. Replacing the vote is not on the table: where both exist they disagree in 4 clips and each is right in 2. Expected: 050 and 075 turn right, the other 29 clips keep every row. The rule is picked from four after seeing this cohort, on 2 clips, with no held-out set; it is a rule of geometry (the defending side packs its box) and stays marked as chosen on the cohort
  - Result (run of 2026-10-10, 44 minutes): detections, ball positions and ball track are identical to `a2_ball_fallback` (exact table equality), and pitch control changes in SNGS-050 and SNGS-075 only, as expected. Both turn right: `pc_mean` against GT 0.59 to 0.03 and 0.74 to 0.05. Attacking side right in 25 of 31 clips (23)
    - Over the 31 clips against `a2_ball_fallback`: `pc_in_box` bias +0.168 to +0.137, clip MAE `pc_mean` 0.146 to 0.105, `pc_in_box` 0.188 to 0.162, `pc_area_gt_0p5` 0.157 to 0.113, `pc_in_third` 0.122 to 0.117. Spearman `pc_mean` 0.49 to 0.67, `pc_area_gt_0p5` 0.54 to 0.70, `pc_in_box` 0.23 to 0.31. Ranking sets (A4), median rho: `pc_mean` 0.45 to 0.70 over all clips and 0.16 to 0.43 on corners; `pc_in_box` 0.22 to 0.29, its pass flag unchanged (not passed). GT teams substitution: bias +0.047 to +0.012, `pc_mean` MAE 0.073 to 0.031
    - `pc_at_ball` gets worse: MAE 0.041 to 0.104, Spearman 0.18 to 0.05. In the two clips the taker is not detected, so the attacking side has nobody at the ball and its control there is low, while GT has the taker on it. Under the per-frame rule the nearest player, a defender, was made the attacker, which put control at the ball near 1 for the wrong reason. The metric needs the taker; the fallback cannot give it
    - The 6 clips that stay wrong: 140, 193, 030 and 093 (a vote for the wrong cluster) and 025 and 154 (team purity). In them `pc_mean` is off by a mean 0.25, in the 25 right ones by 0.06. What is left of the error is the team split, as A1 found
- [x] Done when autonomous coverage clearly exceeds 21/33 and every other clip has a working fallback. 28/33 autonomous with 0 off 5 m (thesis 21, 5 off); the other 5 run with one click each, within 1.04 m of the GT ball wherever there is one

## A3: Velocity-aware Pitch Control

The GT reference (thesis `scripts/run_pc_gt_full.py`) is the same zero-velocity model on GT positions, so a velocity config scored against it measures the model change, not pipeline error. Each config is therefore scored against a GT reference built with its own model: GT positions, GT velocities from the GT `track_id` with the same estimator, per-frame GT ball. Velocity comes from the detection rows of frames 1 to 31 only, the frames GT has; speeds above 12 m/s (the LaurieOnTracking `maxspeed`) are treated as 0. Planned order: diagnosis, `velocity.py`, kinematic time-to-intercept, GT reference in eval, config `a3_velocity` against `a2_ball_fallback`. Decision after the diagnosis (2026-10-02): pitch control keeps zero velocity and only `velocity.py` is built, for the Project 2 handover. A3 could only show that velocity is measurable without hurting the ranking; whether the velocity model is closer to reality is A4's question.

- [x] Diagnosis (GT detections and `a2_ball_fallback` detections, frames 1 to 31; velocity from a local linear fit over `frame_idx` per track, windows 0.2, 0.4, 0.6 and 1.0 s; 18082 Hungarian pairs at the 5 m eval gate). The zero-velocity GT reference rebuilt from GT positions matches `pitch_control_gt_full.parquet` exactly (949 frames)
  - Players hardly move in this window: GT speed median 0.5 m/s, p90 1.5 m/s, p99 3.7 to 4.4 m/s; 5 to 6% of GT rows above 2 m/s
  - Upper bound on what velocity can change: the GT reference with GT velocities minus the zero-velocity GT reference (31 clips) moves clip means by 0.006 to 0.019 on average per metric (`pc_in_box` 0.018 to 0.019, max 0.061 to 0.094 in one clip), signed mean within +-0.007, Spearman against the zero-velocity clip ranking 0.95 to 0.996. That is about a tenth of the current pipeline error (`a2_ball_fallback`: `pc_in_box` bias +0.168, `pc_mean` MAE 0.146)
  - Pipeline position jitter around the local fit: median 0.12 to 0.17 m, p90 0.37 to 0.61 m (GT 0.002 to 0.02 m, p90 up to 0.09 m). It inflates pipeline speeds (median 1.84, 1.12, 0.98, 0.82 m/s from the shortest to the longest window; p99 24 to 13 m/s; 4.7 to 1.2% of rows above 12 m/s)
  - Pipeline velocity vs GT velocity on matched rows: error median 1.61, 0.94, 0.78, 0.59 m/s, p90 5.30, 3.88, 3.40, 2.72 m/s. Assuming zero velocity is closer at every window: error median 0.49 to 0.52, p90 1.47 to 1.56 m/s. Corners and free kicks are the same
  - By GT speed (same pairs; windows 0.6 s, 1.0 s, whole 31-frame window): 76 to 78% of rows are below 1 m/s, and there the pipeline loses to zero (closer in 25, 34, 44% of rows). Moving players get the right direction (median cosine 0.90 to 0.98 at 1 to 4 m/s, 0.98 to 0.99 above 4 m/s) and a better median than zero at 1 to 4 m/s, more so with longer windows (2 to 4 m/s, whole window: median error 1.17 vs 2.37 m/s, closer in 83%). The tails stay worse than zero in every band (p90 3.0 to 4.7 vs 1.7 to 3.2 m/s at 1 to 4 m/s), and above 4 m/s (0.6 to 1% of rows) it is a coin flip on magnitude. Usable signal for players who move, noise for the rest
- [x] Velocity from smoothed position deltas (Savitzky-Golay or Kalman), cap implausible speeds. `bfcv.velocity`: `estimate_velocity(rows, VelocityConfig)` gives `Velocities` (`v_mps` (N, 2), `valid` (N,)) for pipeline or GT detections, per `(split, clip_id, track_id)`, negative track ids (referees) invalid. Same estimator as the diagnosis (equal to 1e-13 on synthetic tracks). Not wired into `bfcv run` or a config yet: its first consumer is Project 2, which needs frames past 31. Local linear fit per track over a 1.0 s window (25 frames), speeds above 12 m/s and too-short windows give 0 and are flagged invalid; the window is a config value for Project 2 to retune on its own frames
- [x] Extend time-to-intercept with velocity (Spearman et al. 2017; Fernandez & Bornn 2018). Not built: dropped after the diagnosis, see the next item **Closed 2026-11-24 by the owner, not done:** dropped after the diagnosis below; zero velocity stays.
- [x] Compare against zero-velocity config through eval, keep whichever ranks better. Decided on the diagnosis instead of an eval run: zero velocity kept. Even GT velocities move the clip means by at most 0.019 per metric on average (a tenth of the current error) and keep the ranking (Spearman 0.95 to 0.996), and pipeline velocity is further from GT than zero for the 77% of players who stand still. Revisit if a later window (open play, frames past 31) has players that move

## A4: Ranking test

- [x] Ranking test: sets of 10 set pieces, predicted vs GT ranking; this is the check that decides whether the tool is useful to a coach
  - Built as a sixth eval check, `ranking_sets` (`bfcv.eval.ranking`, settings in `eval.ranking`), on the clip means eval already has, so every config gets it without a rerun. 10000 seeded random sets of 10 clips (C(31, 10) is about 44 million, so sampled); each set is ranked by the pipeline and by the GT clip means. Per metric: median and 10th percentile of the per-set Spearman, the fraction of sets with a positive Spearman, and the mean top-3 overlap (clips in both top 3, highest attacking control first). Over all clips and per action class; a stratum with fewer than 10 clips reports only its size
  - Pass rule, fixed on 2026-10-03 before the first run: on `pc_in_box` over all clips, median Spearman at least 0.6 and mean top-3 overlap at least 2 of 3 (chance 0.9 of 3). `pc_in_box` is the metric a coach would rank set pieces on, and the weakest one so far. The other metrics and the strata are reported, not judged
  - Result (`a2_ball_fallback`, 31 clips, commit f226e0e): not passed. `pc_in_box` median Spearman 0.22 (10th percentile -0.18, positive in 77% of sets), mean top-3 overlap 0.99 of 3, which is chance (0.9). The status wording stays "validated proof-of-concept"; the thresholds are not moved
  - Other metrics over all clips (median Spearman, top-3 overlap): `pc_area_gt_0p5` 0.53, 1.76; `pc_mean` 0.45, 1.59; `pc_in_third` 0.31, 1.37; `pc_at_ball` 0.18, 0.92. None reaches 0.6 and 2
  - Split by action: it is a corner problem again, plus the box. Free kicks (16 clips): `pc_mean` and `pc_area_gt_0p5` 0.83 (10th percentile 0.67, every set positive), top-3 overlap 1.97 and 2.42; `pc_in_third` 0.43, 1.78; `pc_in_box` 0.16, 1.28. Corners (15 clips): every metric 0.16 to 0.24, `pc_in_box` top-3 overlap 0.74, below chance. With 15 or 16 clips the sets of 10 are nearly the same clips, so the stratum numbers are a description of those clips, not a distribution
  - Trend on `pc_in_box`, all clips (clip sets differ: 21, 21, 31): `thesis_baseline` 0.01, 0.68; `a1_dinov2_teams` 0.15, 1.03; `a2_ball_fallback` 0.22, 0.99. On the same 16 free kicks `pc_mean` went from -0.05 (thesis) to 0.79 (A1) to 0.83 (A2): the embedding teams made the free-kick ranking, A2 kept it and added the corners
  - Reading: whole-pitch control on free kicks ranks like GT; the penalty box does not, on either action, and corners do not on any metric. Both point at the team side (GT teams substitution: `pc_in_box` MAE 0.188 to 0.067, bias +0.168 to +0.047), the corner taker's team included. The ranking under GT teams is not measured here
  - Limits: the sets share clips (31 scored clips), so 10000 sets are a sampling resolution and not 10000 trials; the cohort is also the one A1 and A2 were tuned on, with no held-out set; and the reference is the Shaw model on GT positions, not what happened in the match

## A5: Video-agnostic pipeline (after Project 2)

Goal: run on any football video, not only SoccerNet clips. Most of the pipeline already qualifies (detection, tracking, TVCalib, team assignment, the Shaw model are all generic); what is actually SoccerNet-bound is training data, validation, and a few hardcoded assumptions.

- [x] Replace the fixed 250-frame window and frame-1 ball-priority assumption with config values, so the pipeline runs on open play and on clips of arbitrary length, not only on 31-frame set pieces (the values were config values since A2: `windows.fitting_window`, `windows.frame_window`, `ball_detector.max_frame`, `ball.rest_frame`; 2026-10-10 a clip no longer needs a label file or an action class, see "Part 1" below. Open play runs as players, teams and positions; pitch control still needs a resting ball)
- [x] Confirm no other stage silently assumes SoccerNet's coordinate convention, resolution, or frame rate; parameterise what is found (2026-10-10, list under "Part 1" below)
- [ ] Reuse the clip annotator from Project 2 (B1) to hand-label a small ground-truth set on non-SoccerNet footage; without GSR labels this is the only way to validate
- [ ] Domain-shift test: record one or two matches on different footage (own amateur or academy recording with permission, or wide-angle tactical footage), run the unchanged pipeline, compare detection recall, calibration success rate, and Pitch Control error against the SoccerNet-validated numbers
- [ ] Document what breaks (likely candidates: detection recall on unfamiliar camera angles, calibration failure on non-standard pitch markings); decide whether Soccana needs fine-tuning on the new domain or whether errors are acceptable
- [ ] Done when the pipeline runs end to end on at least one non-SoccerNet source with a documented, measured error profile

### Part 1: a plain video file in, and the round trip (2026-10-10)

Built without foreign footage; there is none yet. It will be clips or whole matches from clubs or from the web. No downloader is built: the input is a local file under `VIDEO_LOCAL_DIR`. Footage from a club with written permission is the clean source; footage taken from video platforms is for private research only and goes into no screenshot, repo or training set of a product (see L1). Exception by owner decision of 2026-11-16: the free full-match streams named in L1 are training data for the detector; the rest of the sentence holds for them too.

What kept a video out, and what changed:

- A clip was a GSR directory with a label file. `bfcv.video` cuts a video into the same frame layout (`probe`, `extract_frames`), and `run_clip` takes the frame list from the JPEGs when there is no label file. A labelled clip runs as before: the regression tests against the goldens pass, and a synthetic clip gives the same tables with and without its label file.
- There was no live calibration, only the cache. `bfcv.calibration.calibrate` calls an external TVCalib checkout (`TVCALIB_DIR`) as the thesis batch script did, with the frame size of the video, and writes rows in the cache's format, so `TVCalibCache` serves them. The cohort and `data/golden/` are never recalibrated; a video config may not write under `data/`.
- The ball stage was picked by the label's action class. A video entry names it (`Corner`, `Direct free-kick`) or `none`: then no ball stage runs and there is no pitch control, only players, teams and positions.
- One config entry is one continuous camera shot that starts on the dead ball. Cuts, replays and camera changes are not detected; whole matches need that first.
- Not built, against the plan of this part: calibrating every k-th frame and carrying the homography in between. TVCalib takes 91 s for 31 frames on CPU, so every frame of the window is calibrated, as in the thesis.

What assumes SoccerNet, and its state:

| Assumption | State |
|---|---|
| Label file per clip (frame count, image ids, action class) | optional now; frames and config |
| 1920 by 1080 | TVCalib call takes the size of the video; tiles and detector work from the image; the click window's blank placeholder frame is still 1080p (shown only when a frame is missing) |
| 25 fps | a config value where seconds matter (`ball_track.fps`, velocity, pressure); `bfcv run` prints a note when a video differs. The touch configs of Project 2 count in frames (peak radius 5, rows of 15 frames) and so assume 25 fps |
| Frames 1-based in `img1/` | kept as the internal layout; video frames are written into it |
| Pitch control window on frames 1 to 31, 250 tracked frames, ball searched on frames 1 to 31 | config values, set for a set piece that starts on the dead ball |
| Pitch 105 by 68 m | fixed (`PITCH_LENGTH_M`, `PITCH_WIDTH_M`); other pitches are measured wrong by their difference |
| Pitch origin in the centre (TVCalib) moved to a corner | TVCalib's convention, not SoccerNet's; stays |
| `split` column | `video` for a video clip |
| Eval | needs ground truth, so only labelled clips; foreign footage needs hand labels first (next A5 item) |
| Project 2 (touches, applications, demo) | read the GSR player boxes and teams; not video-ready, outside this part |

Round trip, config `a5_roundtrip`: the first four corners and the first four free kicks of the cohort in clip order (fixed before the run), each re-encoded as MP4 (first 250 frames, H.264, CRF 23, 134 MB of JPEGs to about 11 MB) and run as plain video with live TVCalib; everything else is `a2_ball_fallback`, value for value. Reference: the stored `a2_ball_fallback` run cut to the same 8 clips. Counts and medians, no pass rule. Run time 21.6 minutes for the 8 clips, of which about 12 are calibration.

| 8 clips | `a2_ball_fallback` (JPEG, cached TVCalib) | `a5_roundtrip` (MP4, live TVCalib) |
|---|---|---|
| Clips run, with a ball | 8, 8 | 8, 8 |
| Calibrated frames, valid | 248 of 248 | 248 of 248 |
| Detection rows | 5538 | 5494 |
| GT players matched | 97.8% | 97.9% |
| Pipeline players matched | 87.6% | 88.3% |
| Position error, matched players, median | 0.88 m | 0.90 m |
| Resting ball against GT, median | 1.05 m | 0.94 m |
| Clip MAE `pc_mean` | 0.124 | 0.202 |
| Clip MAE `pc_in_box` | 0.142 | 0.216 |
| Clips with `pc_mean` off by more than 0.3 | 1 | 2 |

- **Detection, positions, calibration and ball survive the round trip.** Player feet move by a median 0.21 m between the live and the cached homography (p90 0.71 m, 1.8% over 2 m); the same players get the same team in at least 92% of the pairs in every clip, up to the cluster names; the resting ball moves by a median 0.49 m.
- **Live TVCalib does not reproduce the cache bit for bit** even on the original JPEGs (SNGS-066, frames 1 to 31: positions differ by a median 0.16 m). The thesis calibrated all 1023 frames in one call; a call per clip batches them differently. Not followed further.
- **Pitch control is the fragile part.** In 5 clips `pc_mean` moves by at most 0.004. In SNGS-103 the attacking side flips to the wrong one (error against GT 0.07 to 0.68), which alone carries the worse clip MAE; SNGS-071 gets better in the box (0.33 to 0.03) and SNGS-109 worse (0.08 to 0.42). The attacking-side vote and the team split near the ball react to changes of a few decimetres. This is the open half of A1 and A2, not something the video path adds, and foreign footage will hit it harder.
- 8 clips, the cohort A1 and A2 were tuned on, and a mild shift (same camera, same pitch, only compression): this says the video path works, not how the pipeline does on other footage.


### First footage outside SoccerNet: one Pixabay corner (2026-10-16)

A smoke test, no labels and no rule. Config `a5_pixabay`: `a5_roundtrip` with one clip and without `eval:`. The clip is an amateur corner under floodlights from Pixabay (Pixabay Content License; machine learning use left unclear by its terms, so not training or evaluation data, see L1): 1920 by 1080, 29.97 fps, 261 frames. It opens on the taker at the corner flag with a narrow view of the corner area, then the camera zooms to the goal mouth.

- **The run goes through end to end** without code changes: frames cut, TVCalib live on frames 1 to 31 (22 s), detection, teams, ball stage.
- **The calibration is wrong.** The pitch lines projected back with the homography of frame 1 do not lie on the painted lines; the opening view shows a corner area with few lines and a spare goal behind it. TVCalib returns a matrix anyway (its loss median 0.15), as H1 found.
- **The detector is not the limit here.** On frame 1 Soccana finds 4 players, the ball and the referee; on frames 100 and 200, 14 and 10 players. The pipeline keeps 1 to 5 players per frame (53 rows over 31 frames) and no ball, since everything that projects off the pitch through the wrong homography is dropped. So no Pitch Control.
- What it says for A5: the first thing that breaks on amateur footage from a single zooming camera is the calibration of a narrow opening view, before detection. Matches recorded with a wide fixed or panoramic camera (Veo, Pixellot) would be the fairer test of the product; this clip is the hard case.

### SoccerTrack v2: panoramic footage with ground truth (drafted 2026-11-25)

**Status: steps 0 to 3e done, teams from GSR scored (owner decision 2026-11-26), step 4 (calibration from keypoints) drafted, inventory of the ten matches read (2026-11-26).** A feasibility check with an expectation and no pass rule; each step's values are the owner's to set before it runs.

SoccerTrack v2 is the footage the Pixabay note above asked for: full matches from a fixed panoramic camera, with per-frame ground truth, under CC BY 4.0 (owner decision of 2026-11-25 in L1). It is not broadcast, so it is not E1's match; it is the domain-shift test of A5 on the camera amateur clubs use, and the first ground truth of the product path that is neither SoccerNet nor UNVERIFIED by its licence.

What it can and cannot say: the detector is A6's S2 (research only), trained on broadcast frames. The check measures how far the broadcast chain carries to a panoramic view, not a product. Numbers are on one match of one camera system.

**Step 0: inventory, no measurement.** On match 117093, first half:
- the video as `bfcv.video.probe` reads it: size, frame rate, frame count, duration;
- the annotation files of the match and their formats: GSR (per frame: track id, role, team side, jersey number, pitch x and y in metres; whether the ball is in it), MOT boxes (whether this match has them), BAS events (whether corners and free kicks are marked), the calibration under `raw/` (keypoints, `mapx`/`mapy`);
- whether the annotation frames line up with the video frames (count and rate).

Written here, then step 1 is fixed. Minutes, nothing trained.

**Step 1: the detector on the panorama.** Values proposed after step 0 and confirmed by the owner on 2026-11-25 ("mache alles was du vorgeschlagen hast und empfiehlst"), with one change made before the run and written here: `TiledDetector` cuts square tiles only, so the tiles are 1080 by 1080 with an overlap of 0.12 (at least 130 px), which gives 5 tiles across the 4096 px width in place of 4 of 1024 by 1080. Config `st2_detection`, run kind `panorama_detection` (`bfcv/soccertrack.py`).

- **Alignment first.** MOT frame *m* is taken as video frame *m* + 1 + *d* of one half. *d* in -50 to 50 and the half are the pair whose MOT box bottom centres lie nearest the GSR `bbox_image` bottom centres (median over the boxes of every 500th MOT frame, each MOT box to its nearest GSR box). The GSR boxes are not person boxes, but their bottom centre is placed at the player's pitch position, which is what this check needs. The pair found and its median distance are reported; the run stops if that median is over 20 px.
- **Frames:** MOT frames 0, 100, ..., 5,900 (60 frames), fixed by the config before the run.
- **Arms:** the player detector of `l1_rfdetr_medium_a6` value for value (S2 weights pinned by sha256, 1120 px, classes player and referee, threshold 0.25, class-agnostic merge at IoU 0.7), on CPU:
  - `full`: the 4096 by 1080 frame as the detector takes it (the model resizes it to its square input);
  - `tiles`: the same detector on 1080 px tiles, overlap 0.12, boxes of overlapping tiles merged per class at IoU 0.7.
- **Scored** against the MOT boxes of those frames, player-class predictions only (goalkeepers are merged into players; the referee class is left out, MOT has no referee): true and false boxes at IoU 0.5 and 0.3 (`bfcv.eval.detection.count_matches`), recall and precision; recall by ground-truth box height in thirds, the cut points taken from the 60 frames' boxes. Precision counts every unmatched player box as false, people off the pitch included, since no ignore regions are given.
- **Expectation, no rule:** the full frame finds few players (the model's square input squeezes the frame to about a quarter of its width); the tiles find most.

**Later steps:** positions (step 2, drafted below), then teams and Pitch Control against the GSR positions; the ball; corners and free kicks from BAS. Each gets its own entry before it runs.

- [x] Step 0 on match 117093, written here (2026-11-25; videos and annotations read, nothing measured)

Step 0, the videos (2026-11-25; the owner's download in `~/Downloads/soccertrack-v2/`, two files, nothing else):

| | 1st half | 2nd half |
|---|---|---|
| File | `117093_panorama_1st_half.mp4`, 3.35 GB | `117093_panorama_2nd_half.mp4`, 3.48 GB |
| Size, codec | 4096 by 1080, H.264, yuv420p | same |
| Frame rate | 25 fps (constant, as ffprobe and `bfcv.video.probe` read it) | same |
| Frames, duration | 67,625, 45:05 | 70,475, 46:59 |

- **25 fps**, the rate every frame setting of the chain is set for: no resampling needed.
- **The picture is one stitched panorama, not a pinhole view.** The pitch lines are strongly curved (touch line and halfway line bend across the frame), the corners of the frame are black, and the near touch line runs a few metres in front of the camera. So a single homography per frame, which TVCalib and every stage of the chain assume, does not map this image to the pitch; the dataset's own calibration (`raw/`: keypoints, `mapx`/`mapy`) is needed, or the frame has to be unwarped first.
- **Players are small.** Read by eye on frame 15,000 (10:00): about 30 px tall on the far side and up to about 90 px near the camera in the native frame; resized to 1120 px wide for RF-DETR, a quarter of that. The proposal of step 1 (full frame against tiles) stands.
Step 0, the annotations (2026-11-25; release v1.2 of the dataset per its `CHANGES_v1_2.md`, in the same folder; read with scripts outside the repo, the pickled arrays of `raw/` not loaded):

| File | What it holds | Usable for |
|---|---|---|
| `117093_1st-002.json`, `117093_2nd-001.json` (GSR, 2.7 and 2.8 GB) | SoccerNet GameState format (`Labels-GameState.json`, the format `bfcv.io` reads): every frame labelled (67,625 and 70,475), 20 to 22 objects per frame, players and goalkeepers only (no referee, no ball), each with track id, team side, jersey, `bbox_pitch` in metres with the origin at the centre spot, and a `bbox_image`; per frame the pitch lines in normalised image coordinates | positions, teams and identities as ground truth for every frame; the pitch lines for calibration |
| GSR `bbox_image` | **not a person box**: its height is 43 px on every one of the 1.49 million boxes of the first half, its width 15 to 87 px; the release notes say boxes of one match were derived from the pitch positions, and these look made the same way | not for scoring a detector |
| `mot/117093.txt` (MOT Challenge, 131,472 boxes) | real person boxes, 22 per frame, 22 ids, frames 0 to 5,975 (about 4 minutes), box height median 46 px (11 to 143), width median 21 px | **the detector's ground truth** (which half and the frame offset to the video are checked in step 1) |
| `ball/117093_<half>_ball.npz` | one row per frame: ball x, y on the pitch in metres (centre origin), `status` 0 to 3 (not documented in the files read) | the ball in pitch space; no ball box in the image |
| `117093_12_class_events.json` (BAS) | 2,252 events with frame and team: pass 951, drive 889, high pass 150, out 80, cross 45, throw-in 39, block 30, shot 23, tackle 20, **free kick 17**, goal 5, header 3. **No corner class** | free kicks as set pieces; corners only indirectly (out, then cross) |
| `raw/`: `keypoints.json` (65 pitch points in metres with their image pixel), `camera_intrinsics.npz` (fisheye model: `K`, 4 distortion coefficients `D`, `Knew`, reprojection error 8.6 px; `rvecs`, `tvecs` are pickled and were not loaded), `mapx`/`mapy` (remap maps, 1080 by 4096), `homography.npy` (3 by 3), padding and tracker XML | the camera of a fixed rig: one calibration for the whole match | mapping detections to the pitch without TVCalib |

- **The match** is Tsukuba University against its own B team (tracker XML, 2023-11-25). Two kits, one club: a team assignment by colour has it easier than in a league match, by kit design not harder.
- **What step 0 says for step 1:** the detector can be scored on the 5,976 frames with MOT boxes, not on the whole match. Positions can be scored on every frame, after the detections are mapped to the pitch with the fixed calibration (fisheye undistortion, then a homography); which way the released maps and homography go is the first thing step 1 checks, against the 65 keypoints.
- [x] Step 1 definitions fixed (owner, 2026-11-25)
- [x] Step 1 run, numbers written here (2026-11-25)

Step 1, the result (run 2026-11-25 on the code of 6fbd391, eval stamped f5f35cc, which adds docs only; `outputs/eval/st2_detection__f5f35cc9d7b2.parquet`; the match now lies under `$VIDEO_LOCAL_DIR/soccertrack_v2/117093/`). The numbers describe S2, a research detector trained on broadcast frames, on one match of one panoramic rig.

- **Alignment:** the 1st half, *d* = 4 (MOT frame *m* is video frame *m* + 5), median foot distance 13.4 px, under the 20 px stop, so the run went on. The 2nd half's best was 96 px. The minimum is flat: every *d* from 1 to 6 lies within 13.4 to 14.4 px.
- **Run:** 60 frames, 3,091 boxes of both arms (1,286 full, 1,805 tiles) in 136 s on CPU; 1,320 MOT boxes scored. The height thirds cut at 41 and 52 px.

| Player class against MOT | full, IoU 0.5 | full, IoU 0.3 | tiles, IoU 0.5 | tiles, IoU 0.3 |
|---|---|---|---|---|
| true, false, missed boxes | 422, 857, 898 | 928, 351, 392 | 760, 916, 560 | 1,073, 603, 247 |
| recall | 0.320 | 0.703 | 0.576 | 0.813 |
| precision | 0.330 | 0.726 | 0.453 | 0.640 |
| recall, boxes under 41 px | 0.136 | 0.516 | 0.564 | 0.793 |
| recall, 41 to 52 px | 0.325 | 0.764 | 0.616 | 0.850 |
| recall, 52 px and over | 0.498 | 0.830 | 0.548 | 0.795 |

- **The expectation holds in its direction:** the tiles find more players than the full frame, and the gap is largest on the smallest third (0.56 against 0.14 at IoU 0.5). The full frame's boxes are too wide: matched to their nearest MOT box, their width is 1.74 times the MOT width (median), the tiles' 1.14 times. That is the square input stretching the frame back out.
- **The alignment is about 3 frames off, so the IoU 0.5 numbers are low for a reason the round did not intend.** Read after the run, with a script outside the repo, not a definition of the round: the horizontal gap between a detection's centre and its nearest MOT box grows with the player's horizontal speed in the MOT track. A straight line through the pairs has a slope of 3.3 frames: 3.24 and 3.38 for the tiles on MOT frames under and from 3,000, 3.43 and 3.50 for the full frame, so there is no drift. The spread of the gap is 2.8 px for players slower than 1 px per frame and 17.4 px for players faster than 3 px per frame. So the scored video frame shows the players about 3 frames later than their MOT boxes: MOT frame *m* is nearer video frame *m* + 2 (*d* = 1) than *m* + 5. The GSR foot points did not fix *d*: their 13 px floor is larger than what 3 frames move most players.
- **A slice read after the run, not a result of the round:** on the 570 MOT boxes of players slower than 1 px per frame, where 3 frames hardly matter, the tiles' recall is 0.896 at IoU 0.5 and 0.960 at IoU 0.3, the full frame's 0.382 and 0.732.
- **Precision** counts people off the pitch and the timing error as false boxes; 129 of the tiles' boxes are of the referee class and are not scored.

**Step 1b, confirmed by the owner on 2026-11-25 ("ja, 1b und Schritt 2 wie vorgeschlagen"), not run yet:** the same round with *d* fixed by the detections in place of the GSR foot points. The tiles arm runs on MOT frames 50, 150, ..., 5,950 (60 frames, none of them scored) at the *d* of step 1; *d* is then corrected by the rounded slope of the horizontal gap on the MOT box speed, as above, and the round reruns on the 60 scored frames with that *d*, everything else as fixed. About 5 min on CPU. Step 1 stands as run either way.

Step 1b as built, fixed before its run (config `st2_detection_1b`, the step 1 run kind with `alignment.by_detections`): the GSR alignment of step 1 runs first, unchanged, with its 20 px stop. Then each MOT box of the 60 calibration frames is paired with the nearest tiles player box by centre distance, if under 30 px; its speed is the horizontal centre speed of its MOT track between MOT frames *m* - 2 and *m* + 2. *d* becomes the GSR *d* minus the rounded slope of the least-squares line of the horizontal gap on that speed. The run stops if fewer than 100 pairs are found. The slope, both *d* and the pairs are written to `alignment.json`; both arms then run on the 60 scored frames at the new *d*.

- [x] Step 1b run, numbers written here (2026-11-25)

Step 1b, the result (run 2026-11-25 on the code of 2e45139, eval stamped 256b1d4, which adds step 2 only; `outputs/eval/st2_detection_1b__256b1d40c820.parquet`):

- **Alignment:** the GSR foot points gave the 1st half and *d* = 4, as in step 1. On the 60 calibration frames, 1,289 pairs gave a slope of 3.38 frames, so *d* = 4 - 3 = 1: MOT frame *m* is video frame *m* + 2.
- **Run:** 60 frames, 3,120 boxes of both arms in 140 s on CPU.

| Player class against MOT | full, IoU 0.5 | full, IoU 0.3 | tiles, IoU 0.5 | tiles, IoU 0.3 |
|---|---|---|---|---|
| true, false, missed boxes | 725, 562, 595 | 1,066, 221, 254 | 1,223, 468, 97 | 1,261, 430, 59 |
| recall | 0.549 | 0.808 | **0.927** | **0.955** |
| precision | 0.563 | 0.828 | 0.723 | 0.746 |
| recall, boxes under 41 px | 0.255 | 0.607 | 0.875 | 0.914 |
| recall, 41 to 52 px | 0.530 | 0.834 | 0.939 | 0.955 |
| recall, 52 px and over | 0.864 | 0.982 | 0.966 | 0.998 |

- **Reading:** with the offset corrected, the tiles find 93% of the players at IoU 0.5, 88% of the smallest third; the full frame 55%, a quarter of the smallest third. The tiles' precision of 0.72 still counts people off the pitch (no ignore regions) as false. On a panorama of this kind, the S2 detector needs tiles.
- **The offset is still a little off, read after the run, not a definition:** the same slope on the 60 scored frames at *d* = 1 is 0.96 (tiles) and 1.07 (full frame), where 3.38 - 3 = 0.38 was expected. Moving *d* by 3 frames moved the slope by about 2.3 frames, so the slope reads the lag about a quarter short, and *d* = 0 (MOT frame *m* is video frame *m* + 1, the plain reading of the file) is probably nearer still. Not rerun: the numbers above stand as the round was fixed, and they are a lower bound for this detector on these frames.

**Before step 2: the released calibration, read 2026-11-25** (scripts outside the repo; `rvecs`, `tvecs` not loaded; nothing measured with the detector):

- **Which way it goes:** `mapx`/`mapy` are OpenCV fixed-point remap maps (`CV_16SC2` and its interpolation table) from the video to an undistorted image with the camera matrix `Knew`: `cv2.fisheye.undistortPoints` with `K`, `D` and `P = Knew` puts video pixel (2280, 583) at (2047.8, 539.9), where the map takes it from. `homography.npy` maps the pitch in metres (corner origin) to that undistorted image, so a video pixel goes to the pitch by undistorting it, then the inverse homography.
- **It is poor on the left of the pitch.** On the 65 keypoints the error is 1.79 m median, 3.60 m at the 75th percentile, 12.65 m at worst. All ten worst points lie at the left goal line and the left far side (the corner at (0, 0): 12.65 m).
- **The GSR positions are not made with it, and are right there.** MOT feet taken to the pitch with the released calibration miss the GSR positions by 6.1 m median in the left 17 m and by 0.7 to 1.2 m between x = 35 and 88 m. A smooth correction of the released mapping, fitted to the 65 keypoints (thin-plate spline on the residuals, smoothing 1.0; leave-one-out on the keypoints 0.42 m median, 2.82 m at worst), puts the same MOT feet on the GSR positions in the left penalty area as well (plotted on five frames, checked by eye).
- **The GSR `bbox_image` is the released calibration run backwards from the GSR positions:** the bottom centres of the GSR boxes taken to the pitch with it land 0.41 m (median) from the GSR positions. So the GSR image boxes inherit the calibration's error on the left. That explains the 13 px floor of the step 1 alignment and why it could not fix *d*.
- **The GSR positions lie on a grid** of 1.05 by 0.68 m (a hundredth of the pitch each way; every position of the first half read is a whole multiple). They are worth up to 0.53 m and 0.34 m of rounding, so position errors under about 0.4 m cannot be told apart.

**Step 2: positions against GSR (drafted 2026-11-25; the values marked *(proposed)* were confirmed by the owner on 2026-11-25 as proposed).** The tiles arm of step 1 maps detected players to the pitch, scored against the GSR positions, which exist on every frame of both halves.

- **Frames** *(proposed)*: video frames 1,000, 2,000, ... of both halves (67 + 70 = 137 frames), fixed by the config before the run. GSR frame *f* is taken as video frame *f*. This is checked first, the way step 1 was read after its run: the gap between a detection's pitch position and its matched GSR position, against the GSR player's speed. The run stops if the slope is over 2 frames *(proposed)*.
- **Detector:** the tiles arm of step 1, value for value; the player class only. The foot point is the bottom centre of the box.
- **Arms, the calibration:**
  - `released`: undistort with `K`, `D`, `Knew`, then the inverse of `homography.npy`;
  - `keypoints` *(proposed)*: `released` plus a thin-plate spline correction fitted to its residuals on the 65 keypoints, smoothing 1.0 (`scipy.interpolate.RBFInterpolator`, BSD).
- **Scored** per frame: detected feet inside the pitch plus 2 m are matched one to one to the GSR players and goalkeepers (Hungarian on pitch distance, no match over 3 m *(proposed)*). Reported per arm: the position error of the matched pairs (median and 90th percentile), the share of GSR players matched within 1, 2 and 3 m, unmatched detections as false, all also by pitch third in x.
- **Expectation, no rule:** `released` about 1 m in the middle and on the right and several metres in the left third; `keypoints` about 1 m everywhere, with the GSR grid's 0.4 m as the floor.

Step 2 as built, fixed before its run (config `st2_positions`, run kind `panorama_positions`, `bfcv/soccertrack_positions.py`):

- A GSR position is the `bbox_pitch` bottom middle plus (52.5, 34) m, players and goalkeepers. The frames of a half are 1,000, 2,000, ... up to its last GSR frame minus 5.
- The timing check runs on the `keypoints` arm's matched pairs. A GSR player's velocity comes from the player's positions at *f* - 5 and *f* + 5. The gap from GSR position to detection is projected on that velocity's direction, and the slope is that of its least-squares line on the speed, over the players faster than 0.05 m per frame. The slope is written to `timing.json` either way.
- Pitch thirds in x cut at 35 and 70 m: a GSR player counts in the third of the player's GSR position, an unmatched detection in the third of its own position.

- [x] Step 2 definitions fixed (owner, 2026-11-25, as proposed)
- [x] Step 2 run, numbers written here (2026-11-25)

Step 2, the result (run and eval 2026-11-25 on 256b1d4; `outputs/eval/st2_positions__256b1d40c820.parquet`). The numbers describe S2, research weights, and the released calibration of one rig, against GSR positions that are themselves rounded to 1.05 by 0.68 m.

- **Run:** 137 frames (67 of the 1st half, 70 of the 2nd), 4,078 boxes in 526 s on CPU. Keypoints: `released` 1.79 m median, 12.65 m at worst; `keypoints` 0.00 m (in sample, as built).
- **Timing:** 1,527 moving pairs of the `keypoints` arm give a slope of -0.44 frames, under the 2 frame stop: GSR frame *f* is video frame *f*.

| Players against GSR, matched within 3 m | `released` | `keypoints` |
|---|---|---|
| GSR players, detections on the pitch | 3,014, 3,588 | 3,014, 3,573 |
| matched, false | 2,235, 1,353 | 2,001, 1,572 |
| precision | 0.623 | 0.560 |
| recall within 1, 2, 3 m | 0.286, 0.617, **0.742** | 0.175, 0.390, 0.664 |
| error of the matched, median and 90th percentile | 1.19 m, 2.32 m | 1.75 m, 2.72 m |
| recall within 3 m, x under 35 m | 0.312 | **0.823** |
| recall within 3 m, x 35 to 70 m | **0.975** | 0.705 |
| recall within 3 m, x 70 m and over | **0.766** | 0.497 |
| median error, the three thirds left to right | 1.86, 0.98, 1.57 m | 1.23, 2.01, 1.78 m |

- **The expectation is met for `released` and not for `keypoints`.** The released calibration places 97.5% of the players in the middle third within 3 m (median 0.98 m) and fails on the left (31%), as read before the run. The keypoint correction mends the left (82%) but costs the middle (71%) and the right (50%).
- **Why, read after the run with a script outside the repo:** in the middle third the correction moves every position about 1.8 to 2.0 m towards the near touch line (it follows the far touch line keypoints, which the released mapping puts about 2 m beyond the line), while the GSR positions there agree with the released mapping. So in the middle, the keypoints and the GSR positions disagree with each other by about 2 m, and this check cannot say which is right. Both arms also put the feet about 0.6 m nearer the camera than GSR in every third (median signed error in y +0.55 to +1.21 m for `released`); the detector's boxes end about 3 px below the MOT boxes (step 1), which is part of it.
- **Precision** counts every detection on the pitch plus 2 m that is not matched within 3 m: people at the touch line, duplicates of a player, and players placed more than 3 m off.
- **What it says for the product path:** on a fixed panoramic rig, a released calibration of this quality gives positions good to about a metre in the middle of the pitch and not near the left goal; positions for set pieces need a calibration that holds near both goals. That is a calibration task, not a detector one.

**Next, proposed, confirmed by the owner on 2026-11-25 ("danach mach 2b und Schritt 3 wie vorgeschlagen"):**
- **Step 2b, one more calibration arm:** `released` corrected by a thin-plate spline fitted to MOT feet paired with GSR positions (MOT frames 0 to 5,975 at *d* = 1, i.e. the first 4 minutes of the 1st half), scored on the step 2 frames after video frame 6,000 only, so no fitted frame is scored. It learns the mapping into the GSR's frame, foot offset included, from data spread over the whole pitch rather than only the lines.
- **Step 3, teams and Pitch Control** against GSR on the step 2 frames, with whichever arm the owner picks (`released` scores best overall today).

**Step 2b as built, fixed before its run** (config `st2_positions_2b`, run kind `panorama_positions` with `calibration.gsr_fit`; the owner confirmed the proposal, the details below are the assistant's under that go):

- **Pairs to fit on:** the MOT boxes of every 25th MOT frame (0, 25, ..., 5,975: 240 frames) at *d* = 1 of step 1b, so MOT frame *m* is video and GSR frame *m* + 2 of the 1st half. A MOT track is tied to a GSR track once for the whole 4 minutes: Hungarian on the median pitch distance of the two over those frames, MOT feet taken to the pitch by `released`. The foot of a MOT box is its bottom centre, as for detections.
- **Arm `gsr_fit`:** `released` plus a thin-plate spline from the MOT foot pixel to the residual of `released` against the tied GSR position. Its smoothing is chosen from 0.1, 1, 10, 100 and 1,000 by 5-fold cross-validation over the 240 fit frames, the folds five contiguous blocks of 48 frames (about 48 s each, so a held-out frame has no near neighbour in the fit), on the median held-out distance; ties go to the larger smoothing. The choice and the cross-validation table are written to the run's outputs.
- **Scored:** as step 2, all three arms, on the step 2 frames that no fit frame touches: frames 7,000 to 67,000 of the 1st half (61) and all 70 of the 2nd half, 131 frames.
- **Expectation, no rule:** `gsr_fit` at least as good as `released` in every third, and better on the left. It is fitted to the GSR's own frame, so this measures how well the detections land where GSR puts the players, not the truth of either.

**Step 3, teams and Pitch Control, as built, fixed before its run** (config `st2_pitch_control`, run kind `panorama_positions` with a `teams` section; details the assistant's under the same go):

- **Frames, detector, arms:** those of step 2b (131 frames, tiles, `released`, `keypoints`, `gsr_fit`).
- **Teams:** the team stage of `l1_rfdetr_medium_a6` (DINOv2-small embedding plus colour histogram, UMAP, KMeans with 2 clusters), fitted once per half on every tiles player box of that half's scored frames, each box its own track (the frames are 40 s apart, nothing to track). The two clusters are named after the GSR sides per half and arm by the majority over that arm's matched pairs.
- **Team purity:** the share of matched pairs (within 3 m) whose named cluster is the GSR side of the player.
- **Pitch Control:** the model of `l1_rfdetr_medium_a6` (grid 60 by 40, 5 m/s, reaction 0.7 s, sigma 0.45 s, players at rest), as the control of the GSR side `left` against `right`, so no attacking team is chosen. Reference: the GSR players with their sides. Candidate: the detected players on the pitch plus 2 m with their named cluster. Per frame: the mean absolute difference of the two surfaces over the whole grid, and over each penalty box; and the difference of the share of the pitch `left` controls. Reported per arm as median and 90th percentile over the frames.
- **Expectation, no rule:** purity well above 0.5 although both teams are one club's two kits; Pitch Control closest with the arm that places players best, the surfaces' difference largest in the left box for `released`.

- [x] Step 2b and step 3 definitions fixed (owner's go of 2026-11-25, details the assistant's, written above before the runs)
- [x] Step 2b and step 3 run, numbers written here (2026-11-25, eval stamped 04a7786, which became bb070e2 when the branch was rebased onto main with #135, docs only)

Step 2b, the result (`outputs/eval/st2_positions_2b__04a77867ca18.parquet`; 131 frames, 3,891 boxes in 482 s on CPU; the GSR timing holds, -0.58 frames):

- **The fit:** 22 of 22 MOT tracks tied to GSR tracks, 5,280 pairs. Held-out median by smoothing: 0.647 m (0.1), 0.632 (1), 0.595 (10), 0.549 (100), 0.508 (1,000). The largest candidate won, so the grid did not bracket the best value; a larger smoothing might do a little better. Not tried: the candidates were fixed before the run.

| Players against GSR, matched within 3 m | `gsr_fit` | `released` | `keypoints` |
|---|---|---|---|
| matched, false (of 2,882 GSR players) | 2,723, 718 | 2,146, 1,284 | 1,910, 1,508 |
| precision | **0.791** | 0.626 | 0.559 |
| recall within 1, 2, 3 m | **0.611, 0.900, 0.945** | 0.291, 0.619, 0.745 | 0.175, 0.391, 0.663 |
| error of the matched, median and 90th percentile | **0.79 m, 1.65 m** | 1.18 m, 2.32 m | 1.74 m, 2.72 m |
| recall within 3 m, thirds left to right | 0.900, 0.976, 0.938 | 0.304, 0.976, 0.767 | 0.818, 0.708, 0.493 |
| median error, thirds left to right | 0.86, 0.69, 0.91 m | 1.96, 0.97, 1.54 m | 1.23, 2.01, 1.73 m |

- **The expectation holds:** `gsr_fit` is at least as good as `released` in every third and far better on the left (90% within 3 m against 30%). It holds on the 2nd half too, which no fit frame comes from: the rig did not move.
- **What it measures:** how well detections land where GSR puts the players, after a spline fitted on 4 minutes of the same match's MOT boxes against its GSR positions. It does not say which of GSR and the keypoints is right in the middle (step 2). For another match of the same rig, the fit needs MOT boxes or other pairs of that match, or the same rig position.

Step 3, the result (`outputs/eval/st2_pitch_control__04a77867ca18.parquet`; same frames and positions as step 2b; teams fitted on 1,966 and 1,925 player boxes per half):

| | `gsr_fit` | `released` | `keypoints` |
|---|---|---|---|
| team purity | 0.560 | 0.551 | 0.555 |
| Pitch Control, mean absolute difference over the grid, median and 90th percentile | 0.437, 0.626 | 0.450, 0.637 | 0.446, 0.635 |
| over the left box | 0.325, 1.000 | 0.325, 1.000 | 0.326, 1.000 |
| over the right box | 0.442, 1.000 | 0.428, 1.000 | 0.430, 1.000 |
| share of the pitch `left` controls, absolute difference | 0.324, 0.487 | 0.317, 0.493 | 0.320, 0.489 |

- **The expectation fails: the team stage does not split the two teams on this footage.** Purity 0.55 to 0.56 is barely above a coin. Read after the run: the two clusters are not the teams. Nearly every box falls into one cluster (1st half 1,055 against 210, 2nd half 1,390 against 68 of the `gsr_fit` arm's matched pairs), and the small one is an outlier group. The Pitch Control numbers follow from that: with half the players on the wrong side, the surfaces differ by about 0.44 per grid point.
- **The kits themselves differ.** Read after the run on 5 frames of the 2nd half (torso band of the matched boxes, about 10 by 12 px): the `left` players' kits are light and pale (Lab L 154, HSV saturation 88), the `right` players' dark and saturated (L 106, saturation 168), about two standard deviations apart. So a plain colour feature could separate them; the embedding stage on crops this small does not.
- **What the positions alone are worth, read after the run, not a result of the round:** with each matched detection given its player's GSR side (unmatched ones left out, which favours this read), Pitch Control from `gsr_fit` differs from GSR's by 0.030 per grid point (median; 0.055 at the 90th percentile), 0.000 and 0.001 in the boxes, and the share of the pitch by 0.007. `released`: 0.097, 0.149 in the left box, share 0.036. So on this rig, once teams are right, positions good to under a metre give Pitch Control close to the ground truth's; the team stage is what stands in the way.

**Next, proposed, confirmed by the owner on 2026-11-26 ("dann 3b und Inventur wie vorgeschlagen"):**
- **Step 3b, a team stage that sees colour on small crops:** the same round with the thesis team stage (`hsv_kmeans`, torso HSV and KMeans, already in `bfcv/team.py`) in place of the embedding stage, everything else as fixed for step 3. Optionally a third arm: KMeans on the mean Lab colour of the torso band.
- **Inventory of the other nine matches** (step 0 for each), so the split by match for the labelling plan can be set.

**Step 3b as built, fixed before its run** (configs `st2_teams_hsv` and `st2_teams_lab`, run kind `panorama_positions` with a `teams` section naming the stage; details the assistant's under the owner's go):

- **Everything of step 3** (frames, detector, the three calibration arms, purity, Pitch Control and its model) except the team stage and how clusters are named.
- **Arm `hsv`:** the team section of `configs/thesis_baseline.yaml` as it stands (`hsv_kmeans`: mean HSV of the torso band, x 0.25 to 0.75 and y 0.15 to 0.45 of the box; KMeans with k = 3, the thesis value, seed 42), each box its own track, fitted once per half.
- **Arm `lab`:** the same torso band and KMeans settings, on the mean CIE Lab colour of the band (OpenCV's 8-bit Lab) in place of HSV. Own code in `bfcv/soccertrack_positions.py`, not a change to `bfcv/team.py`.
- **Naming, for both arms:** each cluster is named after the GSR side most of its matched pairs (within 3 m) have, per half and calibration arm; a cluster with no matched pair is left out, and so are its boxes. With three clusters two can carry the same side; that is the point of k = 3 (a third cluster for goalkeepers and odd crops).
- **Expectation, no rule:** purity of at least 0.8 for one of the two arms (the kits are about two standard deviations apart in lightness and saturation, read after step 3), and with it Pitch Control from `gsr_fit` within about 0.1 per grid point of GSR's.

**Inventory of the other nine matches, read 2026-11-26.** From public metadata only: the dataset's GitHub repo at commit a752d29 (`docs/matches.json`, `docs/calibration-findings.md`, `docs/ground_truth_creation.md`, the baseline configs) and the file listing of the Hugging Face copy (file names and sizes; the files themselves are gated, the owner has no access, nothing was downloaded). Step 0 in full, which reads the files, is for the matches the owner fetches.

| Match | Split in the dataset's baselines | Video, per half | Calibration RMS (repo, 2026-08) | MOT boxes (file size; 117093's 6.22 MB is 5,976 frames) | Notes |
|---|---|---|---|---|---|
| 117092 | train | 3840 by 1906 (from the map size), 6.7 GB | **30.6 px**, the worst | 6.25 MB | other camera geometry; its calibration is three times 117093's error |
| 117093 | train | 4096 by 1080, 3.3 to 3.5 GB | 8.6 px | 6.22 MB | in hand, steps 0 to 3 |
| 118575 | train | 4096 by 1080, 3.6 GB | 10.0 px | 6.12 MB | |
| 118576 | train | 4096 by 1080, 3.6 GB | 9.9 px | 6.23 MB | |
| 118577 | train | 4096 by 1080, 3.6 GB | 9.4 px | 6.25 MB | |
| 118578 | val | 4096 by 1080, 3.5 GB | 9.7 px | **4.54 MB** | fewer MOT boxes than the others (about three quarters) |
| 128057 | **test** (SoccerTrack Challenge 2025) | 4096 by 1080, 3.3 to 3.5 GB | 9.3 px | 6.22 MB | |
| 128058 | train | 4096 by 1080, 3.3 to 3.4 GB | 9.4 px | 6.21 MB | |
| 132831 | **test** (SoccerTrack Challenge 2025) | 3840 by 1504 (from the map size), 6.8 to 6.9 GB | **18.1 px after a fix** | 6.23 MB | two keypoint labels were swapped in the release; its released maps are broken and its GSR labels were made through them ("still need regenerating", per the repo); an 8-class event file too |
| 132877 | train | 4096 by 1084 (from the map size), 3.3 to 3.4 GB | 9.8 px | 6.21 MB | an 8-class event file too |

- **Every match has the same parts:** two half videos, GSR per half (2.7 to 2.9 GB each), BAS (12 classes), the ball per half, `raw/` (calibration, keypoints, tracker XML) and MOT boxes with a clip. So every match brings positions, teams and events for every frame and person boxes for about 4 minutes.
- **Where GSR comes from, per the repo:** the pitch positions are the tracking provider's (BePro) raw data converted to the pitch; the image boxes are those positions projected through the released calibration. That is what step 2 found on 117093, and it means the GSR positions do not depend on the calibration, while the GSR image boxes inherit its errors.
- **Released GSR files declare 3840 by 1504 for every match** (132831's size); the pitch lines inside are normalised by it. The code here reads neither, but anything that does must rescale.
- **The dataset's own split** (provisional in its baseline configs, "matches the SoccerTrack Challenge 2025 test split"): train 117092, 117093, 118575, 118576, 118577, 128058, 132877; val 118578; test 128057, 132831. Proposed for the labelling plan, the owner's to set: take it as it is, so numbers stay comparable with the dataset's baselines. Against it: one of the two test matches (132831) has a different camera geometry and labels made through a broken calibration, so its image-side numbers would test the labels, not the model. An alternative: test on 128057 and 132877 (both of the common geometry), 132831 left out until its GSR is regenerated.
- **What step 0 still has to read per match once fetched:** frame counts and the alignment of MOT to GSR (step 1b found *d* = 1 on 117093, not the obvious 0), the team kits (step 3), the club names in the tracker XML (117093 is one club's two teams).
- **Owner decision, 2026-11-26: the dataset's split is taken as it is** ("Split übernehmen wie vorgeschlagen"): train 117092, 117093, 118575, 118576, 118577, 128058, 132877; val 118578; test 128057, 132831. It is the split of the dataset's baseline configs and of the SoccerTrack Challenge 2025 test set, so numbers stay comparable with the dataset's own. Known with it, a reading and not a rule: 132831's released calibration is broken and its GSR image boxes were made through it, so numbers on its image side (boxes, anything scored in pixels) measure those labels as much as a model until the dataset regenerates them; its GSR pitch positions come from the tracking data and are not affected. The labelling plan and every training task use this split.

- [x] Step 3b definitions fixed (owner's go of 2026-11-26, details the assistant's, written above before the runs)
- [x] Step 3b run, numbers written here (2026-11-26, eval stamped a1154e9; `outputs/eval/st2_teams_hsv__a1154e906768.parquet`, `st2_teams_lab__a1154e906768.parquet`)
- [x] Inventory of the other nine matches, written above (2026-11-26, from public metadata)

Step 3b, the result (same 131 frames, 3,891 boxes, positions and timing as step 3; the fit chose smoothing 1,000 again):

| | `hsv`, `gsr_fit` | `hsv`, `released` | `hsv`, `keypoints` | `lab`, `gsr_fit` | `lab`, `released` | step 3 (embedding), `gsr_fit` |
|---|---|---|---|---|---|---|
| team purity | **0.852** | **0.857** | 0.757 | 0.692 | 0.723 | 0.560 |
| Pitch Control over the grid, median and 90th percentile | **0.254**, 0.481 | 0.265, 0.493 | 0.276, 0.499 | 0.498, 0.646 | 0.508, 0.652 | 0.437, 0.626 |
| over the left box, median | 0.238 | 0.282 | 0.230 | 0.797 | 0.807 | 0.325 |
| over the right box, median | **0.080** | 0.139 | 0.138 | 0.680 | 0.695 | 0.442 |
| share of the pitch, absolute difference, median and 90th percentile | 0.186, 0.417 | 0.188, 0.425 | 0.188, 0.423 | 0.264, 0.511 | 0.255, 0.514 | 0.324, 0.487 |

- **Purity: the expectation holds for `hsv`, not for `lab`.** The thesis HSV stage names 85% of the matched players right (step 3: 56%); the Lab arm 69 to 72%. Its three clusters split as k = 3 was meant to: per half two large clusters, one per side (1st half: 499 of 671 `left`, 451 of 488 `right`; 2nd half: 587 of 630 `left`, 517 of 595 `right`, for the `gsr_fit` arm's matched pairs), and a third, smaller one.
- **Pitch Control: the expectation fails** (0.25 per grid point against about 0.1 expected), and the reason is the 15% left, read after the run: with only the matched detections and their own clusters the difference is still 0.244, so it is not the false detections. About three of 22 players a frame on the wrong side turn the control around each of them. With every matched player on the right side it was 0.030 (step 3). Pitch Control needs teams near 100% right, not 85%.
- **Why the frames alone cannot get there:** the scored frames are 40 s apart, so every box is clustered alone, on a torso band of about 10 by 12 px. The thesis and the pipeline label a player once per track, by the consensus of all its frames; that is what is missing here, not a better colour feature.

**Next, proposed, confirmed by the owner on 2026-11-26 ("dann 3c wie vorgeschlagen"):**
- **Step 3c, teams by track:** around each scored frame, track the tiled player boxes over a window (for example 2 s before and after, 101 frames, the standalone ByteTrack of `l1_rfdetr_medium_a6`), cluster with the `hsv` stage as in step 3b, and give each box of the scored frame the consensus label of its track. Everything else as in step 3b. Cost: about 100 times the detector calls of step 3b, unless the window is sampled (every 5th frame: 21 frames per scored frame, about 20 times, some hours on CPU).
- **With it, or instead:** the per-frame purity and Pitch Control of step 3b are the honest number for a single still frame on this camera; a product that shows Pitch Control on live play would run on tracks anyway.

**Step 3c as built, fixed before its run** (config `st2_teams_track`, run kind `panorama_positions` with `teams.by_track`; details the assistant's under the owner's go):

- **Everything of step 3b's `hsv` arm** (frames, detector, the three calibration arms, the thesis torso band and KMeans with k = 3, majority naming, purity, Pitch Control) except how a box of a scored frame gets its cluster.
- **Window:** for each scored frame *f*, the frames *f* - 50, *f* - 45, ..., *f* + 50 of its half (21 frames, 4 s). The tiled detector runs on each; the boxes of frame *f* are the same as in step 3b.
- **Tracks:** a fresh standalone ByteTrack per window, the `detector.tracker` section of `l1_rfdetr_medium_a6` as it stands but `frame_rate: 5` (the sampled rate, so its lost-track buffer means the same time), frames in order. A box of frame *f* that ByteTrack leaves without a track is a track of its own.
- **Teams:** per row of the player class in every window frame, the thesis torso HSV (`bfcv.team.jersey_hsv`); per half, `bfcv.team.fit_global_kmeans` on the mean HSV of every track (the thesis stage's own steps, with tracks now spanning the window); each box of frame *f* takes its track's cluster.
- **Cost:** 2,751 frames through the tiled detector (21 times step 3b's), about 1.5 h on CPU.
- **Expectation, no rule:** purity above step 3b's 0.85, and Pitch Control from `gsr_fit` nearer the 0.03 that right teams give than the 0.25 of step 3b.

- [x] Step 3c definitions fixed (owner's go of 2026-11-26, details the assistant's, written above before the run)
- [x] Step 3c run, numbers written here (2026-11-26, eval stamped 535cf90; `outputs/eval/st2_teams_track__535cf9078f2c.parquet`)

Step 3c, the result (same 131 scored frames and 3,891 boxes as step 3b; 2,751 window frames through the tiled detector and ByteTrack in 5,416 s on CPU):

| | `gsr_fit` | `released` | `keypoints` | step 3b `hsv`, `gsr_fit` |
|---|---|---|---|---|
| team purity | 0.863 | **0.883** | 0.766 | 0.852 |
| Pitch Control over the grid, median and 90th percentile | 0.285, 0.480 | 0.294, 0.497 | 0.311, 0.490 | 0.254, 0.481 |
| over the left box, median | 0.416 | 0.506 | 0.434 | 0.238 |
| over the right box, median | **0.074** | 0.109 | 0.126 | 0.080 |
| share of the pitch, absolute difference, median | 0.234 | 0.237 | 0.235 | 0.186 |

- **The expectation fails.** Tracks lift purity by one to three points (0.852 to 0.863 on `gsr_fit`); wrong players per frame fall from 3 to 2 (median), but only 4% of the frames have none wrong, and Pitch Control does not improve (0.285 against 0.254; worse in the left box, about the same in the right).
- **Where the wrong ones are, read after the run:** goalkeepers are wrong 44% of the time (243 matched), field players 11% (2,480). One goalkeeper track in the 2nd half is wrong in 65 of 66 frames. A goalkeeper's kit is neither team's, so with k = 3 and naming by majority it lands in whichever cluster is nearest, and it stands exactly where the box metrics look: the left box difference rises with it. Among field players the error does not depend on depth (far 10%, middle 16%, near 11%).
- **Reading:** colour clustering of tiny torso crops, per frame or per short track, reaches about 85 to 88% and stops there on this camera. Pitch Control needs every player right, the goalkeepers above all. The detector has a goalkeeper class (`class_map` merges it into players), and the side of a goalkeeper follows from the goal in front of which the goalkeeper stands. *(Correction after step 3d's run: the A6 weights have the class id but never learned it, since their train labels merge goalkeepers into `player`; R2 measured S2's goalkeeper AP50 at 0.000. See step 3d.)*

**Next, proposed; step 3d confirmed by the owner on 2026-11-26 ("mach 3d"):**
- **Step 3d, goalkeepers apart:** step 3c's tracks and clusters for field players with k = 2 (no third cluster), and every box of the detector's goalkeeper class given the side of the nearer goal's defending team, that side read from the field players' clusters (the team whose players stand deeper on that half in that frame). It needs the goalkeeper class kept apart in the run (its model id before `class_map`), which is a change to how boxes are read, not to the detector.
- **Or stop here for teams on this footage** and take teams from labels for Pitch Control on SoccerTrack v2 (GSR has them for every frame), since the product question of teams on a panoramic rig is a labelling and training question (a team or jersey classifier trained on SoccerTrack's own boxes), not one more clustering variant.

**Step 3d as built, fixed before its run** (config `st2_teams_gk`, run kind `panorama_positions` with `teams.goalkeepers` and `teams.n_clusters`; details the assistant's under the owner's go):

- **Everything of step 3c** (frames, windows, detector weights and thresholds, tracker, torso HSV, the three calibration arms, majority naming, purity, Pitch Control) except the goalkeepers and k.
- **Goalkeepers kept apart:** the detector's goalkeeper class (model class 1) is mapped to a class of its own in place of the player class. The merge of overlapping boxes is across classes already, so the boxes are exactly step 3c's; only the label of some changes. Goalkeeper boxes are players for positions and Pitch Control, as before, but give no colour samples.
- **Field players:** step 3c's tracks and thesis torso HSV, KMeans with k = 2 (no third cluster for goalkeepers and odd crops), once per half.
- **A goalkeeper's cluster:** per half, the cluster whose field players stand farther left in the image on average (mean image x of the box bottom centre over the half's scored frames) defends the left goal, since the pitch's x = 0 end is on the left of the panorama. A goalkeeper box whose bottom centre lies in the left half of the image (x under half the frame width) takes that cluster, otherwise the other one.
- **Reported in addition, for this and later runs of the run kind:** purity split by the GSR role of the matched player (`purity_player`, `purity_goalkeeper`).
- **Expectation, no rule:** goalkeeper purity near 1 (from 0.56 in step 3c); field players about as in step 3c (0.89) or a little better with k = 2; Pitch Control from `gsr_fit` clearly better in the boxes than step 3c's 0.42 (left) and 0.07 (right), the rest of the gap to 0.03 then the field players' share.

- [x] Step 3d definitions fixed (owner's go of 2026-11-26, details the assistant's, written above before the run)
- [x] Step 3d run, numbers written here (2026-11-26, eval stamped 6305726; `outputs/eval/st2_teams_gk__63057261f09a.parquet`)

Step 3d, the result (same 131 scored frames and 3,891 boxes as step 3c; 5,382 s on CPU):

- **The goalkeeper rule never fired.** Not one box of the run came back in the goalkeeper class: the detector's model class 1 is never predicted on this footage, not on the tiles and not on the full frame, not even from a score of 0.05 (checked after the run on frames 7,000 and 30,000 of the 1st half: classes 0, 2 and 3 only). The cause is in A6, not here: the train labels merge goalkeepers into `player` (A6, PR 8, below), so the class id exists and has no training behind it; R2 reported S2's goalkeeper AP50 as 0.000. Step 3c's reading and step 3d's definition missed that; the error is the assistant's.
- **What step 3d measures, then:** step 3c with k = 2 in place of k = 3, nothing else. Goalkeepers are clustered with the field players by kit colour, as in step 3c.

| | `gsr_fit` | `released` | `keypoints` | step 3c, `gsr_fit` |
|---|---|---|---|---|
| team purity | 0.884 | **0.890** | 0.802 | 0.863 |
| field players (GSR role `player`) | **0.906** | 0.895 | 0.819 | 0.89 |
| goalkeepers (GSR role `goalkeeper`) | 0.654 | **0.714** | 0.565 | 0.56 |
| Pitch Control over the grid, median and 90th percentile | **0.228**, 0.460 | 0.237, 0.475 | 0.246, 0.491 | 0.285, 0.480 |
| over the left box, median | 0.310 | 0.370 | **0.302** | 0.416 |
| over the right box, median | **0.033** | 0.054 | 0.052 | 0.074 |
| share of the pitch, absolute difference, median | **0.147** | 0.156 | 0.153 | 0.234 |

(Step 3c's split by role was read after its run on 2,480 field players and 243 goalkeepers, as 89% and 56% right.)

- **k = 2 helps.** Field players 0.89 to 0.906; Pitch Control from `gsr_fit` 0.285 to 0.228 over the grid, the best of steps 3 to 3d (step 3b 0.254), the right box 0.074 to 0.033, which is the 0.03 that right teams give, and the share difference 0.234 to 0.147. The left box stays off (0.310).
- **Goalkeepers, read after the run on `gsr_fit`** (matched goalkeepers by half and goal): 1st half, left goal 53 of 53 right, right goal 41 of 57 (72%); 2nd half, right goal 61 of 67 (91%), left goal 4 of 66 (6%). With two clusters a goalkeeper lands in the team whose kit is nearer to the goalkeeper's own, which is a coin per kit, not per side: three of the four goalkeeper halves come out mostly right, and the one that does not (2nd half, left goal) is the left box's error.
- **Reading:** colour clusters with k = 2 bring the field players to about 90% and, on this match, Pitch Control in the right box to the level of right teams. The left box needs that goalkeeper right, and colour does not do it. A goalkeeper class needs goalkeeper labels in training (they exist in A6's val and test splits only, and SoccerTrack v2's GSR has the role on every frame); a rule by position needs no training.

**Next, proposed; step 3e confirmed by the owner on 2026-11-26 ("dann 3e wie vorgeschlagen"):**
- **Step 3e, goalkeepers by position:** step 3d as run (k = 2), and per scored frame, for each goal, the detected player nearest that goal line on the pitch (by the arm's calibration), if inside the penalty area, takes the side defending that goal, read per half from the field clusters' mean pitch x. Only the run's rule changes; the boxes, tracks and clusters are step 3d's, per box of the scored frames, so it needs no new detector run: step 3d's feet table holds every box with its cluster, and the rule rewrites the label of at most two boxes per frame before scoring.
- **Or stop here for teams on this footage** as proposed after step 3c: teams from GSR for Pitch Control on SoccerTrack v2, and goalkeepers as a class in the labelling plan (a detector trained with them).

**Step 3e as built, fixed before its run** (config `st2_teams_gkpos`, run kind `panorama_positions` with `teams.goalkeepers.by_position`; details the assistant's under the owner's go):

- **Everything of step 3d** (boxes, tracks, k = 2 clusters, the three calibration arms, majority naming, purity, Pitch Control). The config reads step 3d's tables (`out_dir: outputs/st2_teams_gk`) and is only scored, `bfcv eval st2_teams_gkpos`; its run section is step 3d's unchanged, so a `bfcv run` of it would redo step 3d.
- **The rule, per calibration arm, applied before naming and scoring:** in each scored frame and for each goal, the player box whose foot on the pitch lies in that goal's penalty area (16.5 m from the goal line, 40.32 m wide about the pitch's middle in y; the foot may lie up to the score's pitch margin of 2 m behind the goal line) and nearest the goal line is that goal's goalkeeper; a frame with no box in an area has none there. It takes the cluster defending that goal, by `goalkeeper_clusters` on the pitch: per half, the cluster whose field boxes (every player box of the half with a cluster, before the rule) stand at the smaller mean pitch x defends the goal at x = 0.
- **Reported in addition:** per arm, the boxes the rule picks (`keeper_picked`), the share of those matched to a GSR player that are a GSR goalkeeper (`keeper_precision`), and the share of matched GSR goalkeepers whose box the rule picks (`keeper_recall`).
- **Expectation, no rule:** goalkeeper purity from `gsr_fit` well above step 3d's 0.654 (wrong only where a goalkeeper leaves the area or a player stands deeper); field players about step 3d's 0.906, a little lower where a field player is picked; Pitch Control from `gsr_fit` in the left box well below step 3d's 0.310, toward the right box's 0.033.

- [x] Step 3e definitions fixed (owner's go of 2026-11-26, details the assistant's, written above before the run)
- [x] Step 3e scored, numbers written here (2026-11-26, eval stamped e808e46; `outputs/eval/st2_teams_gkpos__e808e465a046.parquet`). Step 3d rescored at the same commit gives its numbers unchanged.

Step 3e, the result (step 3d's 131 frames and boxes):

| | `gsr_fit` | `released` | `keypoints` | step 3d, `gsr_fit` |
|---|---|---|---|---|
| team purity | 0.872 | **0.889** | 0.796 | 0.884 |
| field players | **0.906** | 0.895 | 0.819 | 0.906 |
| goalkeepers | 0.527 | **0.667** | 0.468 | 0.654 |
| boxes picked as goalkeeper | 137 | 125 | 137 | |
| picked and a GSR goalkeeper (precision) | **0.871** | 0.643 | 0.807 | |
| GSR goalkeepers picked (recall) | 0.473 | 0.143 | **0.573** | |
| Pitch Control over the grid, median | 0.230 | 0.244 | 0.246 | **0.228** |
| over the left box, median | 0.310 | 0.358 | **0.302** | 0.310 |
| over the right box, median | 0.180 | 0.192 | 0.204 | **0.033** |
| share of the pitch, absolute difference, median | 0.125 | 0.128 | **0.121** | 0.147 |

- **The expectation fails.** Goalkeeper purity falls (0.654 to 0.527 on `gsr_fit`), the right box loses step 3d's level (0.033 to 0.180) and the left box does not move.
- **Read after the run, on `gsr_fit`:**
  - **The pick is mostly right.** 87% of the picked boxes are goalkeepers.
  - **The goalkeepers leave the area half the time.** Only 47% are picked: a GSR goalkeeper stands at x 15 to 16 m on average, up to 39 m out.
  - **The side is what goes wrong.** In the 1st half every picked goalkeeper is right (50 of 50). In the 2nd half every one is wrong (0 of 65). The clusters' mean pitch x there is 54.6 m and 57.9 m, the wrong way round. GSR's own sides are 12 m apart in both halves (49 and 62 m). Field boxes 8% wrong, a few false boxes on the pitch, and a goalkeeper in the wrong cluster are enough to flip a 3 m gap. The rule then makes the right goalkeeper, who was right by colour (91%), wrong, and leaves the left one wrong.
- **Reading:** where a goalkeeper stands tells who it is, not whose it is. Its side needs the teams first, and a mean over noisy clusters does not give that on this match. Steps 3b to 3e stay between 85% and 89% team purity; the best Pitch Control is step 3d's (0.228 over the grid, right box at the level of right teams, left box 0.31).

**Next, proposed; the first item decided by the owner on 2026-11-26 ("Teams aus GSR wie vorgeschlagen"):**
- **Stop the team variants here.** For Pitch Control on SoccerTrack v2, take the teams from GSR (a Pitch Control MAE of 0.03 in step 3). Put teams and goalkeepers into the one labelling plan: a goalkeeper class in the detector's labels, and a team or kit classifier trained on SoccerTrack's own boxes with GSR's sides. Step 3d's k = 2 by track stays the best unsupervised baseline to beat.
- A further rule variant (for example the goal side by the cluster with more boxes in each third, or by tracks across frames) is possible, but steps 3c to 3e show each rule moving one error to another place.

**Owner decision, 2026-11-26: teams from GSR, as proposed.** The team variants stop with step 3e. Pitch Control on SoccerTrack v2 takes each detection's team from GSR. Teams and goalkeepers go into the one labelling plan (L1, Training data): a goalkeeper class in the detector's labels, and a team or kit classifier trained on SoccerTrack's own boxes with GSR's sides. Step 3d stays the unsupervised baseline the classifier must beat.

**Teams from GSR as built, fixed before scoring** (config `st2_teams_gsr`, run kind `panorama_positions` with `teams.stage: gsr`; details the assistant's under the owner's go). It makes step 3's read after the run ("what the positions alone are worth") a stamped number of its own:

- **Everything of step 3d** (frames, boxes, the three calibration arms, matching, Pitch Control), read from step 3d's tables (`out_dir: outputs/st2_teams_gk`). The config is only scored; `bfcv run` refuses `teams.stage: gsr`, so step 3d's tables cannot be overwritten through it.
- **Teams:** per arm, each detection matched to a GSR player (Hungarian, 3 m, as for the positions) takes that player's side. A detection with no match (false, or more than 3 m off) has no team and is left out of Pitch Control. Goalkeepers are players like every other.
- **What it measures:** Pitch Control from detected positions with right teams, the bound a team stage can reach on this rig. It favours the arm: the missed GSR players are absent from its control, but the false detections are left out as well. Purity is 1 by construction and not reported.
- **Expectation, no rule:** `gsr_fit` near step 3's read, 0.030 per grid point (median) and about 0.00 in the boxes.

- [x] Teams from GSR definitions fixed (owner decision of 2026-11-26, details the assistant's, written above before scoring)
- [x] Teams from GSR scored, numbers written here (2026-11-26, eval stamped 61f17dc; `outputs/eval/st2_teams_gsr__61f17dcda4a6.parquet`)

Teams from GSR, the result (step 3d's 131 frames and 3,891 boxes):

| Pitch Control difference, median (90th percentile) | `gsr_fit` | `released` | `keypoints` | step 3d, `gsr_fit` |
|---|---|---|---|---|
| over the grid | **0.030** (0.055) | 0.097 (0.198) | 0.153 (0.283) | 0.228 (0.460) |
| over the left box | **0.000** (0.084) | 0.149 (0.650) | 0.001 (0.178) | 0.310 |
| over the right box | **0.001** (0.098) | 0.039 (0.351) | 0.146 (0.641) | 0.033 |
| share of the pitch, absolute difference | **0.007** (0.029) | 0.036 (0.140) | 0.054 (0.212) | 0.147 |

- **As expected.** The numbers are step 3's read to the third decimal (same boxes, same matching), now from a stamped run.
- **Reading:** with right teams, `gsr_fit` positions give Pitch Control within 0.03 of GSR's on this rig. The calibration arms order as their positions do: `released` is off on the left (0.149), `keypoints` on the right (0.146). What is left between the detections and that bound is the team stage (0.228 with step 3d's colours), and that is now a labelling and training question (L1, Training data).
- **Caveat:** the bound favours the detections. The players the detector misses are absent from the control, and so are the false detections; and 3 m matching gives a box its side even when it sits up to 3 m off.

**Step 4: a calibration from the keypoints alone (drafted 2026-11-26; every value marked *(proposed)* is the owner's to set before it runs).** Decision 6 of the labelling plan (`docs/plans/labelling-plan-soccertrack.md`, owner 2026-11-26): the calibration is measured before any line labels. A fixed rig is calibrated once per installation, so what the product needs is a mapping from points an installer can click, not a live line segmenter. The only such points in the dataset are the 65 keypoints per match. The question: does an own camera model fitted on them alone place players as well as the arm fitted on GSR (step 2b), which the product cannot use?

What the earlier steps already say, and what makes the step hard to read:
- On 117093 the released calibration is 1.79 m off on the keypoints (median), 12.65 m at worst, all on the left. The thin-plate correction on its keypoint residuals (`keypoints` arm) mends the left and costs the middle.
- **In the middle, the keypoints and GSR disagree by about 2 m** (step 2, read after the run): the far touch line keypoints lie about 2 m beyond where GSR's players put that line. A mapping that fits the keypoints exactly is then about 2 m off against GSR there, even if it is right. Scored only against GSR, the step cannot tell a wrong calibration from biased keypoints, or biased GSR. So the step reports that disagreement as a number of its own, before any bound is read.
- The picture is a stitched panorama. Whether one fisheye model and one homography describe it at all is part of the question: the released model, fitted by the authors, is not good on the left.

Definitions *(proposed)*:
- **Matches:** the train and val matches once fetched (phase 0 of the labelling plan): 117093 now, the other seven train matches and 118578 after. The test matches (128057, 132831) are left for the end-to-end check (M4), so the choice of calibration does not look at them. 117092 (another camera geometry) is reported apart.
- **Arms, each fitted per match on its 65 keypoints only:**
  - `released` and `keypoints`: as in step 2 (references).
  - `refit`, own code: the fisheye camera (`K`: fx, fy, cx, cy; `D`: k1 to k4) and the homography from the pitch to the undistorted image, fitted together on the keypoints by least squares on their reprojection error in video pixels (`scipy.optimize.least_squares`, robust loss `soft_l1`, started from the released values; `Knew` kept as released). 16 parameters on 130 equations.
  - `refit_tps`: `refit` plus a thin-plate spline on its keypoint residuals, the smoothing chosen from 0.1, 1, 10, 100 and 1,000 by leave-one-out on the keypoints.
  - `gsr_fit` (117093 only, a ceiling and not a candidate): step 2b's arm, with step 2b's held-out numbers.
- **Scored, calibration only, no detector:** the MOT boxes of every 25th MOT frame (the labelling plan's frames), their foot point (bottom centre) taken to the pitch by each arm, against the GSR position of the tied track. Tracks are tied as in step 2b, by `released`; the MOT-to-video offset per match comes from that match's step 0. Reported per arm and match:
  - error, median and 90th percentile; share within 1, 2 and 3 m; all by pitch third in x (cuts at 35 and 70 m);
  - the **signed** error in x and y per third, so a shift (the 2 m in the middle, the 0.6 m towards the camera of step 2) shows as a shift and not as noise;
  - on the keypoints: leave-one-out error of `refit` and `refit_tps`;
  - **the disagreement**: how far `gsr_fit` puts the keypoints (117093 only), by group of keypoints (far touch line, near touch line, each goal area).
- **Bound** *(proposed, the owner's to set)*: `refit` or `refit_tps` puts at least 90% of the MOT feet within 3 m of GSR in every third, on the median match. Met: the product calibration of a fixed rig is keypoints clicked once per installation, and no line labels are planned. Not met: the next options are more clicked points per match, another camera model (a cylindrical panorama), or first settling which of GSR and the keypoints is right in the middle; each is its own decision.
- **Cost:** no detector; minutes per match on CPU. A new run kind (`panorama_calibration`, configs `st2_calib_*`) with the fit in `bfcv/soccertrack_calibration.py` (as built; the draft named `bfcv/soccertrack_positions.py`), OpenCV and SciPy only, no new dependency.
- **Expectation, no rule:** `refit` about as good as `released` in the middle and better on the left; `refit_tps` best on the keypoints; neither better than about 2 m in the middle against GSR, if the disagreement is in the keypoints.

Open before it runs (owner): the matches (train and val only, test left out), the arms, the bound and its value (90% within 3 m in every third, median match), and whether the step may start on 117093 alone, before phase 0, as a check of the code and of the disagreement.

**Owner decision, 2026-11-26 ("Werte wie vorgeschlagen, starte auf 117093"):** matches, arms and bound as proposed (train and val matches, test left out; 90% within 3 m in every third on the median match). The step starts on 117093 alone, before phase 0, as a check of the code and of the disagreement; the bound is read only once the train and val matches are in.

**Step 4 as built, fixed before its run** (config `st2_calib_117093`, run kind `panorama_calibration`; details the assistant's under the owner's go):

- **Per match:** the MOT file, its half and offset (117093: 1st half, *d* = 1 of step 1b), the GSR file of that half, the released calibration files and the keypoints. The config lists matches, so the train and val run adds rows, not code.
- **`refit`:** the parameters are fx, fy, cx, cy of `K`, k1 to k4 of `D`, and the eight free entries of the homography (h33 = 1). A keypoint's pitch point goes through the homography to undistorted pixels, through `Knew`'s inverse to normalised coordinates, and through `cv2.fisheye.distortPoints` with `K` and `D` to the video. `scipy.optimize.least_squares` minimises the 130 pixel residuals with `loss: soft_l1`, `f_scale` 5 px (the released calibration's reprojection error is 8.6 px), `x_scale: jac`, from the released values. Players go back to the pitch with the fitted values by the same code as `released` (`FisheyeCalibration.to_pitch`).
- **Leave-one-out on the keypoints**, for `refit`, `refit_tps` and `keypoints`: each keypoint held out in turn, the arm fitted on the other 64, the held-out keypoint's distance on the pitch. `refit_tps` takes the smoothing with the least median leave-one-out distance, ties to the larger.
- **MOT feet:** every 25th MOT frame (0, 25, ..., 5,975 on 117093: 240 frames), tied to GSR tracks by `released` as in step 2b. `gsr_fit` is fitted on these same pairs (step 2b's cross-validation, smoothings 0.1 to 1,000, 5 folds), so it is not scored on them; its MOT numbers are step 2b's held-out ones (0.508 m median).
- **Keypoint groups for the disagreement**, by pitch point, first rule that applies: far touch line (y = 0, the top of the picture), near touch line (y = 68), left goal (x up to 16.5 m), right goal (x from 88.5 m), middle (the rest: the halfway line's interior points). Per arm and group: median distance and median signed error in x and y. `released` and `gsr_fit` are out of sample on the keypoints, `keypoints`, `refit` and `refit_tps` in sample (their leave-one-out numbers next to it).
- **The bound line** is printed on every run; on fewer matches than the train and val ones it is informative only.
- **Expectation for 117093, no rule:** `refit` at least as good as `released` on the left; `gsr_fit` about 2 m off on the far touch line keypoints, with the signed error pointing beyond the line.

- [x] Step 4 definitions and bound set (owner, 2026-11-26, as proposed)
- [x] Step 4 on 117093, numbers written here (2026-11-26, eval stamped 897908b; `outputs/eval/st2_calib_117093__897908be2b45.parquet`)
- [x] Step 4 on the train and val matches, the bound read (2026-11-28: met, 0.80 m; results below, after "Step 4 on the train and val matches, as built")

Step 4 on 117093, the result (240 MOT frames, 22 of 22 tracks tied, 5,280 feet; no detector; the fit took 1 s, the run a few minutes, most of it reading GSR). One match only, so the bound line is informative, not the step's result.

MOT feet against the tied GSR positions:

| | `released` | `keypoints` | `refit` | `refit_tps` |
|---|---|---|---|---|
| within 3 m, all | 0.792 | **0.797** | 0.783 | 0.743 |
| within 3 m, thirds left to right | 0.399, 0.986, **0.879** | **0.978**, 0.823, 0.665 | 0.764, **0.997**, 0.622 | 0.870, 0.807, 0.614 |
| error median, thirds left to right | 3.58, 0.80, **1.61** m | **1.12**, 2.01, 2.41 m | 1.38, 0.81, 2.15 m | 1.42, 2.01, 2.60 m |
| signed error in y, median, thirds left to right | +3.01, +0.08, +0.67 m | +0.23, +1.77, +1.50 m | +0.64, +0.09, +1.22 m | +0.80, +1.85, +1.44 m |
| bound line: worst third within 3 m | | | 0.622 | 0.614 |

On the keypoints (in sample for the three keypoint arms, leave-one-out next to it; `released` and `gsr_fit` out of sample):

| median distance, m | `released` | `gsr_fit` | `keypoints` (leave-one-out) | `refit` (leave-one-out) | `refit_tps` (leave-one-out) |
|---|---|---|---|---|---|
| all 65 | 1.79 | 1.39 | 0.00 (0.42) | 2.73 (3.15) | 0.00 (0.46) |
| far touch line | 2.87 | 1.81 | (0.32) | 1.93 (2.00) | (0.28) |
| near touch line | 0.42 | 1.08 | (0.41) | 3.76 (3.83) | (0.71) |
| left goal | 8.06 | 1.89 | (0.90) | 5.61 (6.61) | (0.74) |
| right goal | 0.99 | 0.77 | (0.44) | 6.74 (6.81) | (0.91) |
| middle (3 points on the halfway line) | 1.97 | 2.13 | (0.14) | 1.17 (1.45) | (0.24) |

- **`refit` does not help.** Its reprojection error is the released one's (6.4 px median both): one fisheye model and one homography cannot get under about 6 px on this stitched panorama, and the released values were already at that floor. The robust fit only moves the error around: better in the middle third, worse on the right, and 3.15 m off on held-out keypoints. A global camera model of this form is the wrong model for this picture.
- **The flexible arms fit the keypoints and miss GSR.** `keypoints` and `refit_tps` predict held-out keypoints to 0.42 and 0.46 m, and put 98% and 87% of the left third within 3 m, but in the middle and the right third their feet lie 1.5 to 1.9 m nearer the camera than GSR (signed y), and fewer than 82% and 67% are within 3 m.
- **The disagreement, measured:** the arm fitted on GSR (`gsr_fit`) misses the keypoints by 1.39 m median, 2.13 m on the three halfway-line points (signed y -2.12 m: towards the far side) and 1.81 m on the far touch line (signed y +0.80 m: into the pitch, not beyond it as expected). Read after the run with a script outside the repo: an affine map from the keypoints to where `gsr_fit` puts them takes the median only from 1.39 to 1.26 m, so the two do not differ by a pitch model (scale or shift), which would be one fix; the rest is local. Part of it is `gsr_fit` extrapolating to lines and corners where few players stand; the halfway-line points are where players do stand.
- **Reading:** on 117093, no calibration from the keypoints alone reaches the bound against GSR, and with the keypoints and GSR about 1.5 to 2 m apart in the middle and on the right, none is likely to: a mapping that follows the keypoints is scored as wrong where GSR differs. Which of the two is right there, this step cannot say. That matters for every number scored against GSR, the bound of this step included.

**Next, proposed, not decided:**
- **An arbiter first:** the owner clicks a handful of pitch marks by hand on one frame of 117093 (centre spot, both penalty spots, the halfway line's ends, the penalty area corners), and the clicks are compared with the released keypoints. If they agree, the keypoints are right in the image and GSR carries the 1.5 to 2 m; the bound would then have to be read against something else than GSR in the middle. If they do not, the keypoints are the problem. Minutes of clicking, no new code beyond reading the clicks.
- **Then step 4 on the train and val matches** once fetched, as fixed, to see whether the disagreement is this match's or the dataset's.
- **`refit` is dropped** from later runs only by an owner decision; as fixed it stays in the train and val run.

**The arbiter, confirmed by the owner on 2026-11-26 ("dann Klickwerkzeug einrichten"); as built, fixed before the clicks** (config `st2_marks_117093`, `bfcv click st2_marks_117093 117093` to click, `bfcv eval st2_marks_117093` to compare; `bfcv/soccertrack_marks.py`; details the assistant's under the owner's go):

- **Marks:** 19 pitch marks the owner can see, each with its pitch point: the centre spot, the halfway line's ends and its two crossings with the centre circle, the four corners, the four penalty area corners on the pitch, the four goal area corners on the pitch, and both penalty spots. The penalty spots are not among the released keypoints: they test the arms on points no arm was fitted on.
- **Clicking:** on frames 15,000, 30,000 and 45,000 of the 1st half (the rig is fixed, so a mark is the same pixel on every frame; another frame helps only where a player hides it). Frames are read by seeking, which can land a few frames off; for a fixed rig that does not move a mark. The whole frame is shown scaled, a click opens a magnified window around it, a click there places the mark to the pixel. **The released keypoints are not drawn**, so the clicks are independent of them. A mark the owner cannot see is skipped. The clicks go to `data/clicks/soccertrack_117093_marks.csv` (the owner's hand labels, gitignored, as the ball clicks).
- **Compared:** for each mark among the keypoints, the pixel distance from the click to the released keypoint. For every mark, where each arm puts the click on the pitch against the mark's pitch point (distance and signed x and y): `released`, `keypoints`, `refit_tps` (as fitted in step 4) and `gsr_fit` (rebuilt from step 4's tables). Medians over all marks and by group (as in step 4, the penalty spots their own group).
- **How it is read, fixed before the clicks:** if the clicks lie within a few pixels of the keypoints and `keypoints` puts the clicks within about 0.5 m, the keypoints are right in the image; `gsr_fit`'s distance on the clicks is then the disagreement of GSR with the picture, measured without the dataset's keypoints. If the clicks are far from the keypoints, the keypoints are the problem and step 4 is read again with the clicks in their place. No bound: this is a reading.

- [x] The marks clicked (owner, 2026-11-26: 19 of 19, all on frame 15,000)
- [x] The comparison, numbers written here (2026-11-26, eval stamped 0141f6f; `outputs/eval/st2_marks_117093__0141f6f2a70f.parquet`)

The arbiter, the result:

| Median distance of the clicks on the pitch, m (signed y) | `released` | `gsr_fit` | `keypoints` | `refit_tps` |
|---|---|---|---|---|
| all 19 marks | 2.46 | 2.35 (-1.30) | 0.84 | **0.78** |
| middle (centre spot, both circle crossings) | 2.46 | 2.47 (**-2.47**) | **0.47** | **0.47** |
| near touch line | 0.89 | 2.26 | 0.20 | **0.13** |
| far touch line | 3.37 | **1.37** | 1.56 | 1.51 |
| left goal | 5.30 | 1.97 | **0.77** | 0.79 |
| right goal | 1.06 | 1.95 | 0.95 | **0.93** |
| penalty spots (no arm fitted on them) | 3.25 | 3.01 (-2.16) | 1.50 | **1.14** |

- **The clicks agree with the keypoints.** 18 of the 18 marks that are keypoints lie within 7.3 px of them (median 2.6 px over the 19). The 19th, the left goal area's far corner, is 71 px off. Read after the comparison: a spline through the other 18 clicks puts that mark 7.7 px from the keypoint and 64 px from the click, so the click is the likely slip, not the keypoint. It is left in the numbers above as clicked; it counts in the left goal group and in "all" only.
- **By the reading fixed before the clicks:** the clicks lie within a few pixels of the keypoints. `keypoints` puts them within about 0.5 m in the middle (0.47 m) and at the near touch line (0.20 m), where the disagreement was. It does not do so at the far touch line and at the goals (0.8 to 1.6 m), where one pixel is worth up to a metre. **So in the middle the keypoints are right in the image.**
- **GSR is off there.** The arm fitted on GSR puts the owner's centre spot and circle crossings 2.47 m towards the far touch line (signed y), and the penalty spots 2.16 m. Two references made independently in the image (the owner's clicks and the dataset's keypoints, 2.6 px apart) agree, and GSR differs from both by about 2.5 m in y in the middle.
  - That is about 12 px in the picture there (the centre circle's 18.3 m along the halfway line span 87 px), far more than the about 3 px by which the detector's boxes and the MOT boxes differ (step 1). So it is not the MOT feet the arm was fitted on.
  - Most likely it is GSR's own positions: the tracking provider's data converted to the pitch, not made in this picture.
- **What it means:**
  - **Step 4's bound measures GSR as much as the calibration.** Measured on the clicks, a calibration from the keypoints alone (`refit_tps`) is good to about 0.8 m over the pitch, 0.5 m in the middle and 1.1 m on the penalty spots it was not fitted on. Against GSR it looked 1.5 to 2 m off in the middle and on the right.
  - **Steps 2b and 3 hold as agreement with GSR, not with the picture.** `gsr_fit`'s 94.5% within 3 m and Pitch Control's 0.03 with GSR teams measure that agreement.
  - **GSR's positions are not a metre-level ground truth in the middle of 117093.** Whether that holds on the other matches is open.

**Next, proposed, not decided:**
- **The left goal area's far corner clicked again** (owner, one mark, `bfcv click st2_marks_117093 117093`; the other 18 are kept).
- **Step 4's bound against the clicks, not GSR:** the owner clicks the 19 marks on each train and val match once fetched (minutes per match). The bound is then read on marks held out of the fit, the penalty spots and each keypoint mark left out in turn, with a value the owner sets. The GSR numbers stay reported next to it. That changes a bound set before the run, so it is the owner's decision, and it would be written here before the train and val run.
- **GSR used with its tolerance:** any later check scored against GSR positions (M4, Pitch Control) states the about 2.5 m disagreement in the middle of 117093 next to its numbers, until the other matches show whether it is general.

**Owner decision, 2026-11-26 ("Vorschlag 2 wie vorgeschlagen"; value 1.0 m chosen the same day): step 4's bound is read against the owner's clicks, not GSR.** It replaces the bound set before the run of 2026-11-26 (90% of MOT feet within 3 m of GSR in every third), because the arbiter showed GSR about 2.5 m off the picture in the middle of 117093. The value was set before any held-out click distance was computed.

- **The bound:** `keypoints` or `refit_tps` has a median distance of at most 1.0 m over the held-out clicked marks of a match, on the median train and val match.
- **Held out:** a mark that is a keypoint is scored with the arm fitted on the other 64 keypoints, the arm's spline smoothing as chosen on all 65 (a detail of the assistant's); a mark that is not a keypoint (the penalty spots) with the arm fitted on all 65.
- **Clicks per match:** the owner clicks the 19 marks on each train and val match once fetched (a `st2_marks_<match>` config each), and each match of the step 4 config names its clicks file.
- **Reported next to it, not judged:** the GSR numbers of step 4 as before, the old bound line among them, and per mark group the held-out distances of every arm.
- **Configs:** `st2_calib_117093` stays as run, with its GSR bound. The new bound comes in `st2_calib_clicks_117093` now (informative, one match) and in the train and val config later.
- **117093's slip:** the left goal area's far corner is scored as clicked unless the owner clicks it again before the run.

- [x] Bound against clicks, value 1.0 m (owner, 2026-11-26)
- [x] `st2_calib_clicks_117093` run, numbers written here (2026-11-26, eval stamped ec73a9b; `outputs/eval/st2_calib_clicks_117093__ec73a9bf843d.parquet`)

`st2_calib_clicks_117093`, the result (one match, so informative; the 19 clicks as clicked, the slip included; 17 of the 19 marks are keypoints and held out, the penalty spots never fitted):

| Median distance of the held-out clicked marks, m | `released` | `gsr_fit` | `keypoints` | `refit_tps` | `refit` |
|---|---|---|---|---|---|
| all 19 (the bound: at most 1.0) | 2.46 | 2.35 | **1.02** | 1.10 | 2.26 |
| middle | 2.46 | 2.47 | 0.60 | **0.57** | 2.17 |
| far touch line | 3.37 | 1.37 | 0.94 | **0.82** | 1.17 |
| near touch line | 0.89 | 2.26 | **0.66** | 1.10 | 20.18 |
| left goal | 5.30 | 1.97 | 2.30 | **1.51** | 5.94 |
| right goal | **1.07** | 1.95 | 1.30 | 1.52 | 4.41 |
| penalty spots | 3.25 | 3.01 | 1.50 | **1.14** | 1.25 |

- **The bound line, informative:** `keypoints` 1.02 m, `refit_tps` 1.10 m against at most 1.0 m. Not met on 117093, by 2 cm. The train and val matches decide.
- **Where it is lost, read after the run:**
  - **The left goal area's far corner** (the likely slip) is 4.6 m off for `keypoints` and 4.9 m for `refit_tps`.
  - **The left penalty area's far corner** is 3.3 m off for `keypoints`. Near the left goal `released` is 5 m off, so the spline carries large corrections there, and one keypoint less moves it a lot.
  - **The middle is good** (0.6 m), and so is the far touch line (0.8 to 0.9 m), where step 4 against GSR looked 1.5 to 2 m off.
- **`refit` held out is unstable** (20 m at the near touch line without its corner keypoint). That confirms step 4: the global camera model is the wrong one here.
- **GSR against the clicks:** 2.35 m, unchanged (`gsr_fit` is not fitted on keypoints, so nothing is held out).
- The 1.02 m stands as this run's number. Clicking the slip again changes one of the 19 values before the train and val run, not this result.

**Step 0 for the ten matches (2026-11-27).** The nine other matches were fetched by the owner on 2026-11-27 (labelling plan, phase 0) from the authors' Google Drive, release v1.2, MD5 verified, into `$VIDEO_LOCAL_DIR/soccertrack_v2/<match>/` in 117093's layout. Read with scripts outside the repo (they import `bfcv.soccertrack` and `bfcv.soccertrack_positions` for the MOT reader, the released calibration, `gsr_positions` and `tie_tracks`); no detector, nothing written under `data/` or `outputs/`, nothing from the footage committed. 117093 was read again with the same scripts as the check of the method.

- **The MOT boxes index their own clip.** Per `mot/README.md` (the copy's notes), each `mot/<match>.txt` indexes the frames of the 4-minute clip `mot/<match>.mp4` (0-based), not the half videos; where each clip lies in the match is not documented. Clip frame counts equal the MOT frame counts in all ten (5,958 to 6,000).
- **Where each clip lies, by image comparison.** Both videos decoded in order from their first frame (as `iter_frames` does), every frame of both halves compared at 512 px wide in gray with clip frames 0, 250, ..., and the last (mean squared difference, summed over the references for each start), then checked at full resolution with OpenCV on clip frames 0, 500, ..., and the last, at the start found and 3 frames either side. **All ten clips are bit-exact cuts of one half video:** a difference of exactly 0 at every reference, a clearly larger one a frame either side, so the offset is constant and no frame is dropped. The other half has no match anywhere. Trap found on the way: `ffmpeg` writing raw frames without `-fps_mode passthrough` pads about 24 duplicate frames at the start (the streams start at about 1 s), which shifts every index; OpenCV's in-order read does not.
- **The boxes lie on their own clip frames.** No detector: on every 25th clip frame, the horizontal centroid of the foreground (difference to the per-pixel median of those frames above 25 grey levels) inside each MOT box, widened by half its width each side, against the box centre, regressed on the box's horizontal speed, with the boxes of MOT frame *m* + *s* laid on clip frame *m* for *s* from -3 to 3. In all ten the slope crosses zero at *s* = 0 (0.05 to 0.15 frames there, about 0.7 per frame of shift, so attenuated as expected) and the spread of the gap is least at *s* = 0 (1.3 to 1.7 px, against 1.9 to 2.8 px one frame off). For 118578 this also confirms the copy's conversion of its MOT file from 1-based to 0-based.

| Match | Split | MOT half | *d* (video frame = MOT frame *m* + 1 + *d*) | Clip starts at | GSR best shift, frames | MOT feet against GSR, median (left / middle / right third), m | GSR image boxes against MOT feet, median / 90th pct, px | Kits (field; goalkeepers) |
|---|---|---|---|---|---|---|---|---|
| 117092 | train | 1st | 9,000 | 6:00 | +2 (flat) | **4.66** (13.2 / 2.8 / 4.2) | 23.7 / **105.6** | blue, white; yellow, dark. Evening light, dark and blurred |
| 117093 | train | 1st | **0** | 0:00 | 0 | 1.43 (3.6 / 0.8 / 1.6) | 15.1 / 29.3 | blue, white; yellow, red |
| 118575 | train | 1st | 6,000 | 4:00 | -2 | 1.26 (3.6 / 1.0 / 1.3) | 12.5 / 23.2 | beige with black shorts, light blue; red, yellow |
| 118576 | train | **2nd** | 9,000 | 6:00 | **-3** | 1.37 (1.9 / 0.8 / 1.5) | 11.8 / 26.1 | blue, white; red, yellow |
| 118577 | train | 1st | 9,000 | 6:00 | 0 | 1.07 (4.5 / 0.8 / 1.4) | 13.8 / 27.7 | red, beige with black shorts; dark green, yellow and red |
| 118578 | val | **2nd** | 9,000 | 6:00 | +2 (noisy) | **2.51** (0.9 / 1.1 / 6.3) | 22.9 / 38.2 | blue, white; red, yellow |
| 128057 | test | 1st | 0 | 0:00 | +1 | 1.35 (1.5 / 0.9 / 4.5) | 14.7 / 30.6 | blue (striped), white; orange, black |
| 128058 | train | 1st | 5,950 | 3:58 | 0 | 1.50 (4.6 / 0.7 / 1.1) | 16.1 / 26.3 | white, blue; red, yellow |
| 132831 | test | 1st | 0 | 0:00 | -1 | 1.49 (1.8 / 1.1 / 2.2) | 15.3 / 30.7 | pale yellow, blue and white; green, red. Pale turf, washed out |
| 132877 | train | 1st | 9,000 | 6:00 | -2 | 1.52 (1.3 / 1.6 / 1.8) | 12.3 / 25.9 | white with black shorts, blue; pink, yellow |

- **GSR against the video, on each clip's half.** MOT feet (bottom centre) of every 25th MOT frame taken to the pitch by `released`, tied to GSR tracks by `tie_tracks`, and the median distance of the tied pairs of moving players (GSR speed over 10 frames above 0.05 m per frame) for GSR frame *v* + *s*, *s* from -6 to 6. The minima are shallow (the calibration error dominates the distance), so the shift is good to about 1 to 2 frames. It agrees with the release notes (`CHANGES_v1_2.md`: annotation and video within 1 frame in 16 halves, 118576 2nd 3 frames off, 117092 not measurable): GSR frame *k* is video frame *k* within about 2 frames, 118576 2nd about 3 frames late. Step 2's slope method was tried as well and is not used: with `released` 3 to 13 m off in one third, the gap along the velocity mixes calibration error into the timing (118578: -8.5 frames against the scan's +2).
- **The ties hold in all ten.** 22 of 22 MOT tracks tied per match, every tied GSR track with one role and one side over the 4 minutes, 20 players and 2 goalkeepers. Checked independently by motion: tracks tied again by Hungarian on the median difference of their displacements over 1 s (a static calibration bias cancels), which gives the same 22 ties in every match, 117092 and 118578 included; tied displacements differ by 0.5 to 0.8 m per second (median). So GSR roles and sides carry over to the MOT boxes (labelling plan, phase 1) on every match.
- **Where `released` and GSR disagree.** Read, not scored: the distance of tied pairs is the calibration's error and GSR's together, and step 4's clicks on 117093 put GSR itself about 2.5 m off in the middle. Large on the camera side's far thirds: 3.5 to 4.6 m in the left third of 117093, 118575, 118577 and 128058, 4.5 m right in 128057, 6.3 m right in 118578. 117092 (3,840 by 1,906, calibration RMS 30.6 px) is worst everywhere, 13 m in the left third, and its GSR image boxes are up to 106 px from the players (90th percentile), so its image-side GSR is not usable there.
- **132831's GSR image boxes are not off.** 15 px median from the MOT feet, as in the other matches. The release regenerated its calibration in v1.2 (fisheye RMS 1,261 to 18 px, two swapped keypoint labels fixed). The note under the inventory above ("its released maps are broken and its GSR labels were made through them") and the reading under the split decision are outdated as of v1.2.
- **Frame counts.** Video frames per half (decoded) equal the release's game-state frames in all 20 halves (67,375 to 73,425), except the last video frame of 117092 2nd, which has no GSR (as the release says). 132877's 1st half has 10 unlabelled leading frames (`is_labeled` false), as documented. GSR has 22 objects per frame almost everywhere; 118577 1st half has 21 on 4,649 frames.
- **The ball's `status`.** 0 to 3 in eight matches (undocumented), only 4 in 132831 and 132877 (with -1 where the provider has no value), so those two are coded differently. Every ball array has one row per frame.
- **Events.** BAS with 12 classes in every match (1,932 to 2,440 events), free kick 5 to 22 per match, no corner class. 132831 and 132877 bring an extra 8-class file (`raw/<match>_8_class_events.json`) with `CORNER KICK` (10 and 9) and `GOAL KICK`, which phase 3's corner rule can be checked against.
- **Clubs, from the tracker XML:** mostly teams of the University of Tsukuba (B, B1, B2, C1, C3, the football society, the medical soccer club) against each other; 128057 Sakushin Gakuin University against TSC, 132831 Chuo Gakuin University against Tsukuba C1, 132877 Matsudo City FC against Tsukuba B2. Blue against white in six of ten matches.

**Owner decision, 2026-11-27 ("ja, d = 0 wie empfohlen"): 117093's offset is *d* = 0**, not step 1b's *d* = 1, as step 1b's own reading after its run suspected. The runs made at *d* = 1 (steps 2b, 3 to 3e, teams from GSR, step 4 and its clicks run; eight `st2_*` configs) stand as run: one frame is at most about 0.35 m of player movement (a sprint at 25 fps), below every bound there. New configs take *d* and the half from the table above.

- [x] Step 0 for the ten matches, written here (2026-11-27)

**Step 4 on the train and val matches, as built** (2026-11-27, configs only, nothing run; the step's definitions and bound as the owner set them on 2026-11-26):

- **`st2_calib_trainval`:** step 4 as fixed, on 117093, 118575, 118576, 118577, 128058, 132877 (train) and 118578 (val), each with the half and *d* of step 0 for the ten matches (117093 at *d* = 0, owner decision 2026-11-27), `gsr_fit` on 117093 only as before, and the bound against the clicks (held-out marks, median at most 1.0 m on the median match) read over these seven. The test matches are left out.
- **`st2_calib_117092`:** the same on 117092 alone, so it is reported apart as decided (another camera geometry, a floodlit night match stitched from two cameras) and does not enter the median match.
- **`st2_marks_<match>`** for the seven matches not clicked yet (117092, 118575, 118576, 118577, 128058, 132877, 118578): the 19 marks of `st2_marks_117093` (every match has the same 65 keypoints on a 105 by 68 m pitch), clicked on frames 15,000, 30,000 and 45,000 of the MOT half's video, into `data/clicks/soccertrack_<match>_marks.csv`. 117093 keeps its clicks; clicking its slip (`goal_area_left_far`) again with `st2_marks_117093` updates the file `st2_calib_trainval` reads.
- **Order:** the owner clicks each match (`bfcv click st2_marks_<match> <match>`), then `bfcv run` and `bfcv eval` of `st2_calib_trainval` and `st2_calib_117092`; a match listed with clicks but without any stops the run. Then `bfcv eval st2_marks_<match>` for the per-mark comparison.

**Step 4 on the train and val matches, the result** (2026-11-28; the owner clicked the 19 marks on the seven other matches that morning, a few minutes each; runs and evals on 591338a, `outputs/eval/st2_calib_trainval__591338afe0e2.parquet` and `st2_calib_117092__591338afe0e2.parquet`, per match `st2_marks_<match>__591338afe0e2.parquet`):

- **The clicks:** 19 of 19 marks on every match. Against the dataset's keypoints 1.7 to 2.7 px (median per match) on the six matches of the common geometry, as on 117093 (2.6 px); the largest single gap 16.6 px (132877, far right corner), so no slip like 117093's 71 px. 117092 lies 12.2 px off in the median, 17 to 33 px at five goal marks: read as the dataset's keypoints being off on that match (its calibration error is the worst of the ten), not as slips; not checked further.
- **The bound is met:** the median over the seven matches of the held-out clicked marks' median error is **0.80 m** for `keypoints` and 0.89 m for `refit_tps` (bound: at most 1.0 m on either). 238 of 266 arm-mark rows held out. Per match, `keypoints` on all marks: 0.50 (118575) to 1.32 m (132877); `released`, the dataset's own calibration, 1.76 to 2.72 m.
- **But the error sits where set pieces happen.** The median of every mark is small because the middle and the lines are close; the goal marks and penalty spots are not. `keypoints` per match: left goal marks 0.90 to 2.29 m, right goal marks 0.36 to 1.67 m, penalty spots 0.80 to 3.76 m (118575 3.19, 118576 3.76). For Pitch Control in and around the box, that is the error that counts. A reading, no rule: the bound as set is met, and a bound on the goal and penalty marks alone would not be.
- **GSR bound, reported:** 90% of tied feet within 3 m in every third, median match: `refit` 0.640, `refit_tps` 0.614, not met; GSR itself sits about 2.5 m off in the middle (the arbiter of 2026-11-26), so this says as much about GSR as about the arms.
- **117092 apart, informative only:** `keypoints` 2.92 m, `refit_tps` 3.75 m on its held-out clicks; the GSR bound 0.033 and 0.296. The night match stitched from two cameras is not served by one fisheye model and a homography.

**Step 5: the first product detector, trained on SoccerTrack v2 labels (round R3, drafted 2026-11-27; the values marked *(proposed)* confirmed by the owner on 2026-11-27 as proposed: "passt so"; from here on nothing is changed without a written decision).** The panorama chain detects with S2 of A6 today: research only (Soccana pseudo-labels, Wyscout frames), trained on broadcast, and blind to goalkeepers (step 3d). The labelling plan's phase 2 has labelled 500 train frames and the val match by hand (`docs/plans/labelling-plan-soccertrack.md`, "Labelled anyway, the same day"). The question: does RF-DETR Medium fine-tuned from its COCO weights on these frames alone detect on the panorama at least as well as S2, and find the goalkeepers?

- **Why it matters:** its training data is SoccerTrack v2 (CC BY 4.0, consent scope UNVERIFIED) and the COCO start weights, nothing from SoccerNet, Soccana, Wyscout or the streams. It would be the first detector on the product path; its licence verdict stays UNVERIFIED through COCO's images, as for every RF-DETR checkpoint. It must start from the COCO checkpoint, never from S2's weights, which would carry Soccana and Wyscout.
- **Data, built by a new run kind `soccertrack_dataset`** (`bfcv/soccertrack_dataset.py`, config `st2_dataset`): the corrected CVAT exports of `st2_labels` (pilots `pilot`, `pilot_tracks` and the five `ref_<match>` as train, `val_118578` as valid), with the two cleaning rules of the labelling plan applied to both splits (overlapping `referee` boxes merged, a `referee` box more than half inside a player or goalkeeper box dropped). Classes player, goalkeeper, referee, ball: goalkeepers stay their own class this time. Each 4096 by 1080 frame is cut into the 1080 px tiles the detector runs on (overlap 0.12, 5 tiles, as step 1), and a box goes to a tile with its clipped part if at least 40% of its area lies inside *(set while building)*; every player is whole in at least one tile, since the overlap (at least 130 px) is wider than any player box. Train: 2,500 tiles. Valid is written twice: as tiles for the training run's early stopping, and as full frames with the `ignore` regions in `ignore/valid.json` for scoring. The manifest pins a checksum over both, as in A6. Test (128057, 132831) is not in it: not labelled yet.
- **Training** (config `st2_train_rfdetr_medium`, the `train:` kind as it is): start `rf-detr-medium.pth` (COCO, sha256 pinned as in `st2_seeds`), 1120 px *(proposed: the tiles are 1080 px, so the ball keeps its 5 to 9 px; 576 px would halve it)*, the other values of `a6_train_rfdetr_medium_1120` (batch 1 with accumulation 4; written as "batch 4" in the draft, a misreading by the assistant corrected 2026-11-27 after batch 4 ran out of memory at the first step; lr 1e-4 and 1.5e-4, cap 50 epochs, early stopping on the valid tiles' mAP 50:95 with patience 10, `checkpoint_best_total.pth` taken). Time, from A6's 18.7 min per epoch for 1,510 images at 1120 px: about 31 min per epoch, about 12 hours if it stops near epoch 25. `mps`, not bit-reproducible; the run card says so.
- **Systems, all on the same tiles (1080 px, overlap 0.12, merge at IoU 0.7 per class as step 1), on the 120 full val frames:**
  - **T0:** RF-DETR Medium, COCO weights, `person` and `sports ball` (the detector seeds came from it). No goalkeeper or referee class: those lines "n/a".
  - **T1:** S2 of A6 at 1120 px (`l1_rfdetr_medium_a6`'s weights), the detector of steps 1 to 3e. Research only.
  - **T2:** the checkpoint of this training.
- **Metrics,** R2's code and definitions (`bfcv/eval/detection.py`), detector only, frame by frame: AP50 on `person` (player, goalkeeper, referee merged); player recall (player and goalkeeper boxes taken by any person-type box at IoU 0.5) at the operating threshold, precision next to it; goalkeeper recall with the class judged (a `goalkeeper` box of the system at IoU 0.5); referee AP50; ball recall at the operating threshold by R2's centre rule (centre within one ball diameter), by R2's size bins, and AP50 of the ball. Ignore regions as in R2 (an unmatched box at least half inside a region is left out). AP50:95 and per class AP reported. Operating thresholds: each system's best F1 on the val frames, persons and ball apart, as in R2.
- **What the val numbers are and are not:** T2's checkpoint and every system's thresholds are chosen on the same match the round scores, so T2's numbers read optimistic, more than T0's and T1's. They decide what is used next; no number of this round leaves the repo. The number that may leave comes from the two test matches, labelled after this round and scored once with everything fixed (the labelling plan's open checkbox). One match, one camera rig: the 117092 night match is in train only.
- **Pass rule, T2 against T1, met only if every line is met** *(proposed; set by the owner on 2026-11-27 as proposed)*:

| Line | Bound *(proposed)* |
|---|---|
| Player recall at the operating threshold | not more than 1.0 point under T1 |
| AP50 on `person` | not more than 1.0 point under T1 |
| Goalkeeper recall, class judged | at least 0.80 (T1 has 0.00: no goalkeeper ever came back in step 3d) |
| Referee AP50 | not more than 3.0 points under T1 |
| Ball recall over all sizes | not more than 3.0 points under T1 |

- **Then:** met, T2 replaces S2 in the panorama configs (new configs, steps 1 to 3e rerun as their own entries), and the test matches are labelled, seeded by T2. Not met, the line that fails says where: the 1,178 unlabelled train frames are seeded by T2 and labelled where it is weakest, and the round runs once more under its own entry. Neither way changes S2 or A6.
- [x] Step 5: values set by the owner, `st2_dataset` built and its checksum pinned, `st2_train_rfdetr_medium` trained, R3 scored on val and written here (2026-11-28: **met**, results below the scoring as built)

Step 5, the dataset as built (2026-11-27, `bfcv run st2_dataset`, 26 s; details the assistant's under the owner's go):

- **Two matches have other frame sizes:** 132877 is 4096 by 1084 and 117092 3,840 by 1,906. 132877's second tile row would start 4 px below the first and count the match twice, so a tile row or column adding under 10% of a tile is left out (`tiles.min_new` 0.1). 117092 keeps its 4 by 2 tiles (the second row starts at 826 px). Train: 2,740 tiles (not the 2,500 drafted), 16,939 boxes; valid: 600 tiles, 4,317 boxes; tiles at JPEG quality 100.
- **Cleaning, as counted:** referee boxes merged 0, 0, 0, 2, 0, 1, 9 and dropped as inside a player 0, 1, 1, 6, 0, 0, 2 (`pilot`, `pilot_tracks`, `ref_117092`, `ref_118576`, `ref_118577`, `ref_128058`, `ref_132877`); val 1 and 1. The same numbers as the check by hand before the build.
- **Checksum** `a872e5e5be5a6b408c45fa7f0c9de9ca3f948ae84be58a8ca6e0cd28c8843421`, split frozen, pinned in `st2_train_rfdetr_medium` the same day. Drawn tiles of 132877 and 117092 checked by eye: the boxes sit on the people; substitutes and staff off the pitch stay unlabelled, as the label rules say.
- **Time, read again:** 2,740 tiles at about 0.74 s each (A6 at 1120 px) is about 34 min per epoch, about 14 hours if it stops near epoch 25.

Step 5, the scoring as built (2026-11-27, config `st2_r3`, run kind `panorama_round`, `bfcv/eval/panorama_round.py`; nothing run yet; details the assistant's under the owner's go):

- **Boxes:** each system runs on the 120 whole val frames through `TiledDetector` (1080 px, overlap 0.12, merge per class at IoU 0.7), a person line and a ball line from one loaded checkpoint, every box from score 0.01 up (R2's floor), at 1120 px input; T1 and T2 merge person boxes of different classes at IoU 0.7 within a tile, as `l1_rfdetr_medium_a6`. A card per system (weights checksum, resolution, classes, floor, tiles, device, commit) stops boxes made under other settings from being scored. T2's checksum is pinned from its run card before its boxes are made, and its class ids are checked on val frames first, as A6 did.
- **Scored** with R2's functions (`bfcv/eval/detection.py`, ignore regions at a share of 0.5): AP50 and AP50:95 on `person`, player recall (class-blind), person recall and precision, per class AP50, recall and precision with the class judged (NaN for a class the system lacks), ball recall by the centre rule, by size bin and at IoU 0.5, ball AP50. Thresholds per line at the best F1 on the same frames, the lowest of a tie. The pass rule rows as set; a number that is missing (NaN) is not met.

Step 5, the training (2026-11-27 19:26 to 2026-11-28 10:49 on afd8713, clean tree, `mps`, dataset `a872e5e5…`): early stop after 16 epochs (0 to 15), best epoch 5, EMA model: validation mAP 50:95 **0.539**, mAP 50 0.811, mAP 75 0.632 on the valid tiles (no ignore regions there). The curve was flat from epoch 1 (0.524 to 0.539). Epochs took about 72 min overnight, when the machine slept on battery, and about 40 min once it was kept awake on power. `checkpoint_best_total.pth` sha256 `9f6bd180d2effe5f1ffaf7f7079f0b48696b4dfd16fa177e3d3fd607b2a44154` (run card), copied under `RFDETR_WEIGHTS_DIR` as `st2_train_rfdetr_medium.pth` and pinned in `st2_r3`; its class ids checked on 25 valid tiles (player 0: 121 of 121, goalkeeper 1: 24 of 25, referee 2: 23 of 23, ball 3: 5 of 5). Backed up on the SSD.

**R3, the result** (2026-11-28; boxes on 221545b, about 6 min per system on `mps`; eval on 9c9ea7a, `outputs/eval/st2_r3__9c9ea7a24169.parquet`). 120 val frames of 118578: 2,400 players, 240 goalkeepers, 331 referees, 110 balls (87 of them under 8 px). The numbers are on the val match the checkpoint and every threshold were chosen on: optimistic, not for outside the repo.

| Line | T0 (COCO) | T1 (S2, A6) | T2 (new) | Bound, T2 against T1 | Met |
|---|---|---|---|---|---|
| Player recall (operating threshold) | 0.814 | 0.939 | **0.983** | not more than 1.0 point under | yes (+4.4) |
| AP50 on `person` | 0.897 | 0.937 | **0.980** | not more than 1.0 point under | yes (+4.2) |
| Goalkeeper recall, class judged | n/a | 0.000 | **0.992** | at least 0.80 | yes |
| Referee AP50 | n/a | 0.288 | **0.946** | not more than 3.0 points under | yes (+65.7) |
| Ball recall, centre rule | 0.091 | 0.400 | **0.500** | not more than 3.0 points under | yes (+10.0) |

**R3 is met.** Reported, not judged: person precision 0.861, 0.910, **0.964**; AP50:95 on `person` 0.599, 0.419, **0.677**; player AP50 0.863 (T1) and **0.981**, player precision 0.774 and **0.967**; referee recall 0.239 and **0.921**, precision 0.798 and **0.919**; goalkeeper precision **0.992**. Ball recall by size, T1 and T2: under 8 px 0.276 and **0.379** (87 balls), 8 to 11 px 0.812 and **0.938** (16), 12 to 19 px 1.000 and 1.000 (7); ball precision 0.161 and **0.775**; ball AP50 0.023 and **0.312**. Operating thresholds: person 0.61, 0.37, 0.55; ball 0.69, 0.29, 0.38.

What it says, and what not:

- **The detector trained on 500 SoccerTrack v2 frames beats the broadcast-trained S2 on this camera on every line**, most on what S2 never learned: goalkeepers (0.99 against 0.00) and referees (AP50 0.95 against 0.29). Players are found at 98% with 97% precision.
- **The ball is the weak line:** half the balls are found, under 8 px (four in five of them) only 38%. Its precision went from 0.16 to 0.78, so what it finds is mostly right. For a resting ball at a set piece that is not yet enough on its own.
- **Why the person numbers are this high, partly:** the val players and goalkeepers are the dataset's MOT boxes (2 of 2,640 moved by the owner), and the train labels are the same MOT boxes, so T2 learned the very box style it is scored on. A box style other labellers would draw differently costs at strict IoU; R3 is judged at IoU 0.5.
- **Limits:** one val match, one camera system (the eight 4096 px matches; 117092 is in train only), thresholds and checkpoint chosen on it. The test matches 128057 (same geometry) and 132831 (3,840 by 1,504, another geometry) are what may leave the repo.
- **Licence:** T2 is trained on SoccerTrack v2 (CC BY 4.0, consent UNVERIFIED) from the COCO weights (UNVERIFIED); nothing from SoccerNet, Soccana, Wyscout or the streams. The first detector of the product path, its verdict UNVERIFIED through COCO (D1, owner decision 2026-11-28).
- **Next, as the round set it:** T2 replaces S2 in the panorama configs (new configs, steps 1 to 3e rerun as their own entries), and the test matches are labelled with T2's boxes as seeds.


## A6: detector fine-tune on event clips (2026-11-16)

Goal: a player, goalkeeper, referee and ball detector under Apache 2.0, fine-tuned on the Wyscout event clips of the owner decision of 2026-11-16 (L1), behind the existing `Detector` protocol, and measured against the current Soccana chain in one disclosed round (R2). Nothing changes for existing configs or goldens. This is option (b) of "Detection" in L1; `docs/plans/l1-detector-tracker-task.md` holds tasks T1 to T4 of the adapter.

**Closed by the owner on 2026-11-23** after R2 (round not met, PR 6 below): L1 detector decision (b), RF-DETR; the round stands as run; no further round in A6.

Not in scope: line segmenter, pose, touch models, changes to the behaviour of `pipeline.run_clip`, goldens, pinned core dependencies.

Footage: event-aligned broadcast clips exported from Wyscout, 1920 by 1080, 25 fps, 4 players, 12 matches, three per player (Eliteserien, EFL Championship, League One; the first version of this section said 9, the export holds 12 and the owner took all of them on 2026-11-16, below), one folder per match under `$VIDEO_LOCAL_DIR/wyscout/<match>/`, placed by the owner. 493 files, 3.8 GB. Each file mixes camera shots (main camera, close-ups, replays, behind-goal), the dead ball is not at frame 1, and one match has snow on the lines. Handling as in L1: nothing from it is committed or shown.

A second source was allowed on the same day: free full-match streams (L1, second owner decision of 2026-11-16), as training data. It is part of A6 since the third set of decisions of that day (below): train only. The files are six windows of 60 s per match, 1920 by 1080, video only, at 30, 29.97, 58 or 60 fps, one folder per match under `$VIDEO_LOCAL_DIR/streams/<match>/`. They were fetched by the assistant with a tool outside the repo; the script, the list of matches and the source URLs lie next to the files (`streams/fetch.sh`, `picks.txt`, `sources.csv`), not in the repo.

Decided by the owner on 2026-11-16, with the plan:

- Annotation tool: CVAT, self-hosted ([cvat-ai/cvat](https://github.com/cvat-ai/cvat), MIT). Its licence row comes with PR 3.
- Frames: 200 per match, 1800 in total, the same cap for every match. (2400 with all 12 matches, below.)
- Split by match, never by frame or clip: 5 train, 1 val, 3 test (8 train with all 12 matches, below). Test holds the snow match, one Eliteserien match without snow and one EFL match, so both countries are tested under normal conditions and snow is reported on its own. The matches are named in PR 3 and frozen in the config before any training.
- Main-camera flag: green share and player box heights are computed per shot on the footage first; signal and thresholds are chosen from that table. The TVCalib loss is left out as a candidate (about 3 s per frame on CPU, the SoccerNet-trained segmenter, and a poor flag in H1b to H1d).

Decided by the owner on 2026-11-16, later that day, on three proposals ("do what you would recommend"):

- The stream matches go into **train only**, 50 frames each. Valid and test stay Wyscout matches, as the decision on the streams names training and not evaluation. One match per channel, 19 channels, so 950 frames on top of the 1800, about 16 more hours of correction at a minute per frame; train then holds 1000 Wyscout frames and 950 stream frames.
- The stride between two candidate frames is a time, not a frame count: the Wyscout clips run at 25 fps, the streams at 30 to 60. 1 s is the starting value, which is the 25 frames of before on the Wyscout clips.
- No more matches for now: one per channel, YouTube rows of the sheet only. The disk of the machine is the limit (13 GB free on 2026-11-16), which is also why windows were fetched and not whole matches. The DAZN rows are behind DRM and are not fetched; the other sites of the sheet were not tried.

Decided by the owner on 2026-11-16, in the evening, after the stack was merged:

- The label rules of PR 3, as proposed ("1 passt").
- Round R2 as proposed ("3 passt auch so"), with two answers of its own: the operating thresholds of S1 and S2 are the best F1 on the val match, and the frames of **valid and test get `ignore` regions** for the bench and the crowd. The section "R2: definitions and pass rule" holds what that fixes.
- Training runs locally on `mps`, and since the measurement below on **the owner's new machine** (MacBook Pro, M5 Pro, 64 GB, expected 2026-11-27), not on the current one. Resolution and epochs are left to the assistant ("mache was am besten funktioniert"); how they are chosen is written at PR 5.
- **All 12 matches** of the export are used ("alle 12"), not 9: it holds three matches for each of the four players. The three more go to train, as proposed with the question: **8 train, 1 val, 3 test**, 2400 Wyscout frames. Test and val are as decided before (test: the snow match, one Eliteserien match without snow, one EFL match). Train then holds 1600 Wyscout frames and 950 stream frames, 3350 frames in all to correct, 600 more than before.

Decided by the owner on 2026-11-20, on the new machine, before any dataset was sampled. It replaces the full manual correction of 2026-11-16 for the train split; the earlier entries above stay as the record:

- **Train is not corrected by hand.** Its labels are pseudo-labels from teachers (PR 8): Soccana for player and referee at the pipeline's predict settings, Soccana on tiles for the ball (the corner stage, 640 px), RF-DETR Medium with the COCO weights as a second opinion on people. No manual pass over train. Reason: the pass rule of R2 asks S2 not to fall behind S0 by more than its margins, not to beat it; a distillation of the current chain into the Apache 2.0 model on the new footage is what that rule needs, and the 2550 train frames were about 42 of the about 56 hours of correction.
- **Valid and test stay fully hand-corrected in CVAT**, with `ignore` regions, as decided on 2026-11-16. They are what R2 measures; labels from a model there would measure agreement with that model, not quality.
- **100 frames per match in valid and test**, not 200: 100 in valid, 300 in test, 400 to correct, about 7 hours at a minute per frame. Frames within a match are strongly correlated; the limit of the test is its three matches, as stated in R2. The Wyscout train matches keep 200 frames each, the streams 50, since train frames now cost no correction.
- **Proposed, for the owner to confirm before PR 8 runs** (starting values, none measured on the footage). Replaced on 2026-11-21 by the box rule of PR 8 after the first teacher run kept 296 of 2550 frames; kept here as the record:
  - A person box of Soccana is kept from score 0.5. A frame is dropped from train when it holds a Soccana person box between 0.25 and 0.5, or a box of either teacher from 0.5 up that the other does not match at IoU 0.5. The values are set from the score distributions on the train frames, reported per match with the share of frames kept, before any training.
  - The ball: at most one, the best tiled Soccana box from 0.5; a frame with its best ball between 0.25 and 0.5 is dropped.
  - Goalkeepers: Soccana has no goalkeeper class, so train labels merge them into `player` for the first run. S2 then has player, referee and ball; its goalkeeper line in R2 is "n/a" (reported, not judged, so the pass rule is unchanged). Valid and test keep the `goalkeeper` label, scored with `player` in the merged line as for S0.
- **What it changes in the stated limits:** S2 learns Soccana's misses with its boxes, the ball most of all; S2 is expected to reach S0 rather than clearly pass it. Dropping uncertain frames biases train towards easy balls. The pre-label bias towards S0 grows, since train and test both start from Soccana; R2 stays judged at IoU 0.5. A better ball than Soccana's needs hand-labelled ball frames, a later and targeted round, not a full correction.
- **Licence record:** the train labels are now Soccana's output, not corrections of it. The row of the fine-tuned weights in `docs/licensing.md` records that. The owner treats licences as no blocker for now and evaluates them thoroughly at the end (2026-11-20).

Known before any of it is built:

- **The licence state of the footage is UNVERIFIED** (`docs/licensing.md`, Table 3), and so is the training data of the fine-tuned weights. Code and base weights are Apache 2.0; that does not clear the data.
- **Pre-labels come from Soccana**, which has no licence and SoccerNet in its training data. The corrected boxes are the owner's work, seeded by its output. The pre-label detector sits behind `Detector`, so RF-DETR with COCO weights can take its place by config once PR 4 is in. Soccana has no goalkeeper class (0 player, 1 ball, 2 referee): goalkeepers arrive as players and are relabelled by hand.
- **Pre-label bias in R2:** test labels corrected from Soccana boxes sit close to Soccana's box edges, which favours Soccana at strict IoU. R2 is judged at IoU 0.5; AP50:95 is reported, not judged.
- **Input size is the main technical risk.** RF-DETR's default input sizes are far below Soccana's 1280, and the ball is 8 to 30 px wide at 1920 px. Training resolution, and whether the ball runs through `TiledDetector`, are fixed in the configs of PR 5 and PR 6 before any run.
- **Licences read on 2026-11-16:** the `rfdetr` package is Apache 2.0, and so are the detection sizes Nano, Small, Medium and Large; Atto, Femto, Pico, XL and 2XL are under Roboflow's PML 1.0 and are not used ([roboflow/rf-detr](https://github.com/roboflow/rf-detr)). ByteTrack comes from [roboflow/trackers](https://github.com/roboflow/trackers) (Apache 2.0, installable and pinnable); [ifzhang/ByteTrack](https://github.com/ifzhang/ByteTrack) is MIT but source only. What the COCO checkpoints were pretrained on is checked in PR 4; the rows go into `docs/licensing.md` there.
- **A split by match still shares teams.** With 4 followed players over 12 matches, kits and home stadiums recur between train and test. The split table shows the overlap per match; where the country and snow constraints allow, test takes matches whose followed team is not in train.
- **No snow in train:** the one snow match is in test.
- **The streams are in no test set.** R2 measures on Wyscout matches and on the SoccerNet cohort; what the stream frames add shows only through those. Whether the detector holds on the stream leagues themselves is not measured.
- **The stream windows are not chosen by content.** They sit at fixed fractions of the stream length (0.20, 0.29, 0.38, 0.62, 0.71, 0.80), so a window can fall into the build-up before kick-off or into the break. The main-camera rule has to drop those shots; a frame that slips through is corrected to a frame without boxes.
- **Shot settings count frames, not time.** `min_shot_frames` 12 and the window of 12 pairs are 0.48 s at 25 fps and 0.2 s at 60 fps. Left as it is until the shot tables of both sources show a problem.
- **A rented GPU means copying frames to a third-party machine.** The owner does that; the code uploads nothing.
- **R1** (T5 of the L1 task file) is contained in R2: RF-DETR with COCO weights against the current chain on the 33 clips.
- The numbers of set 2 of R2 are measured on SoccerNet frames and describe the research pipeline, not a product.

Tasks, one PR each, a feature branch per PR into `main`. After each: tests without `slow`, both golden commands, ruff check and format check, then the checkbox with the result. A golden command that skips for lack of `data/golden/` is written down as skipped, not as passed.

Goldens, run 2026-11-16 on `main` at `ba8bbc2`, after PRs 2 to 7 were merged without them: `-m "golden and not slow"` 55 passed; the slow one on SNGS-066 and SNGS-067 2 passed (3 min 54 s on CPU). `data/` on that machine is a copy of the backup on the external disk, all eleven files with the checksums of `tests/golden/MANIFEST.sha256`. The run covers every PR of A6 up to here; the merge came first, which is not the order this plan asks for.

- [x] **PR 2: shot segmentation.** `src/bfcv/shots.py`, own code on OpenCV and NumPy. Code and tests built 2026-11-16; thresholds chosen on the footage and frozen 2026-11-21. Stride and near-duplicate threshold of the sampling were starting values until the frames were sampled (PR 7); decided 2026-11-21 on the sample (PR 3, sampling item)
  - [x] Cut detection on frame differences; shots as 1-based inclusive frame ranges of the file; a main-camera flag per shot; every threshold in the config (2026-11-16). A cut is a pair of neighbouring frames whose HSV histograms (frame scaled to `cut.width_px`) lie at least `cut.threshold` apart in Bhattacharyya distance and at least `cut.ratio` times the median of the `cut.window` pairs before, so a pan is no cut. A shot under `cut.min_shot_frames` stays its own shot and is never main camera. Per shot, on `main_camera.sample_frames` frames: the share of pitch-green pixels, and from the current detector the median player box height as a share of the frame height and the number of boxes. Main camera = long enough and every criterion that is set; the detector is passed in as a callback, `shots.py` imports none. Shots and signals are cached per file, so new thresholds need no new scan
  - [x] `videos:` entries can yield several shots (`videos.shots`), and a clip can name a dead-ball anchor frame (`anchor_frame`) in place of the fixed frame 1 (2026-11-16). With `videos.shots` an entry gives one clip per main-camera shot, named `<clip_id>-s<number of the shot in the file>`. `anchor_frame` is a 1-based frame of the file and becomes `img1/000001.jpg`; the clip runs to the end of the anchor's shot, or of the file without `videos.shots`, and an anchor in a shot that is not main camera is reported and skipped. `run_clip` is untouched: it still sees a clip that starts on frame 1. Without the new keys every config reads as before (`a5_pixabay` and `a5_roundtrip` checked in the tests)
  - [x] Tests on synthetic clips with known cuts (2026-11-16): hard cuts at the exact frame, a moving camera as one shot, a 5-frame flash as a short shot that is not main camera, the rule on given signals, the cache, the anchor on frame 1, and the two run commands with stand-ins for calibration and the pipeline
  - [x] Per-shot table and contact sheet on the footage (under `outputs/`); the owner chooses signal and thresholds, which are then frozen in the config. Built as its own run kind, a config with a top-level `shots:` section: `bfcv run a6_shots` walks `$VIDEO_LOCAL_DIR/wyscout/*/*.mp4` and writes `outputs/a6_shots/shots.parquet` (one row per shot: frames, green share, box height, boxes, flag) and one contact sheet per file. Not run yet: the footage is not on the machine this was built on. In `configs/a6_shots.yaml` every criterion is null and the cut values are starting values (threshold 0.3, ratio 3, 12 frames), none of them measured on real footage
    - Run 2026-11-21 on `main` at `3183c24`, on the M5 Pro, with the configs unchanged (criteria null, cut 0.3, 3, 12 pairs, 12 frames). `a6_shots`: 493 files, 585 shots, 165250 frames, no failed file, 15 min on CPU. `a6_shots_streams`: 114 files, 738 shots, 301671 frames, no failed file, 22 min on `mps`. Tables under `outputs/a6_shots/` and `outputs/a6_shots_streams/`, a contact sheet per file under `sheets/`. Extra evidence under `outputs/a6_shots/evidence/` (frame pairs around cut-score peaks, shots near the thresholds labelled with their signals, frames spread over long shots), made by scratch scripts that are kept there and are not part of the package. Nothing is frozen: the values below are proposals for the owner
    - Shots per file. Wyscout: 441 of 493 files are one shot (the event clips are 11 s at 25 fps), 52 have 2 to 9. 30 one-shot files drawn at random, one frame per second: all main camera from start to end, no missed cut. Streams: 1 to 56 shots per window, median 4; three channels (`japan_jfl`, `npl_vic`, `serbia2`) have no cut at all, one main camera per window
    - Green share does not separate main camera from the rest. On Wyscout, clear main-camera shots under floodlights on olive pitches score 0.03 to 0.3 (outside the hue band 35 to 85), and close-ups of a player on grass score up to 0.95. `green_share_min` 0.5 alone keeps 88.6 % of the Wyscout frames and lets 337 stream shots through, close-ups among them
    - Median player box height separates them. Wyscout: main-camera shots 0.055 to 0.172 of the frame height, then a gap, close-ups and low angles from 0.223 up (311 shots in 0.05 to 0.10, 189 in 0.10 to 0.15, 6 in 0.15 to 0.20, 76 over 0.20). Streams: lower-tier broadcasts zoom in further, so main camera with a tighter zoom runs to about 0.25 and overlaps with medium shots from 0.17 on. Box count: the smallest count of a clear main-camera shot is 6 on both sources; fog shots, drone and stadium shots, logo animations and wipes have 0 to 3
    - Cut detection. Raw scores of every neighbouring pair (Wyscout 164757 pairs, median 0.045; streams 301557, median 0.031). Wyscout peaks 0.15 to 0.3 that pass the ratio: 44, on inspection pans and exposure changes inside one main-camera shot, not cuts. Wyscout peaks from 0.3 up that the ratio rejects: 22, all inside a flickering slow-motion replay or a wipe, not cuts. Streams peaks 0.15 to 0.3 that pass the ratio: 326, mostly logo animations, wipes and dissolves. A dissolve spreads the change over many pairs, so no pair reaches 0.3 and the shots on both sides stay one shot; 1 of 24 long kept stream shots inspected ends on such a dissolve into a tournament logo. Lowering the threshold would cut pans on Wyscout and would not catch dissolves either
    - Proposed, for the owner: cut values unchanged (threshold 0.3, ratio 3, window 12, `min_shot_frames` 12; the frame count is 0.2 s at 60 fps, but shots under 12 frames are 210 stream fragments of animations and none is main camera). Main camera: `green_share_min` null, `box_height_lo` 0.04, `box_height_hi` 0.20, `min_boxes` 6. Result: Wyscout 504 of 585 shots, 97.8 % of the frames, at least 273 s of main camera per match (median 513), against 200 frames at the 1 s stride; streams 212 of 738 shots, 76.7 % of the frames, at least 147 s per match (median 258), against 50. Rejected on Wyscout: 13 short, 65 under 6 boxes, 3 over 0.20; on streams: 210 short, 289 under 6 boxes, 25 over 0.20, 2 under 0.04. `box_height_lo` changes nothing on Wyscout (minimum 0.055); on streams it drops 2 long shots whose middle frame is a close view with a picture in picture, so the shot is mixed. `box_height_hi` 0.25 adds 1 Wyscout shot (a close-up with 6 boxes at 0.223) and 5 stream shots of zoomed main camera; 0.20 keeps Wyscout clean, which is the source R2 measures on. `min_boxes` 5 changes nothing on either source
    - **Decided by the owner on 2026-11-21:** the proposal as written, with `box_height_hi` 0.20 ("Take 0.20"). Frozen in `configs/a6_shots.yaml`, `configs/a6_shots_streams.yaml` and the `shots` section of `configs/a6_dataset.yaml`; a test holds the three equal. Cut values unchanged, now confirmed. Both shot configs rerun from the cache with the rule (45 s and 2.5 min, no rescan): Wyscout 504 of 585 shots main camera, 161574 of 165250 frames; streams 212 of 738 shots, 231341 of 301671 frames, as proposed. Checks on the branch, 2026-11-21 on the M5 Pro: tests without `slow` 909 passed (clean checkout), ruff check and format check clean, `-m "golden and not slow"` 55 passed, the slow golden on SNGS-066 and SNGS-067 2 passed (1 min 43 s)
    - Known after the run: dissolves are not cut, so a few replay or logo frames can sit at the end of a kept stream shot and reach train, where since 2026-11-20 nothing is corrected by hand; the pseudo-label drop rules of PR 8 are the next filter. Not measured here: the stride and the near-duplicate threshold of the dataset sampling (they need the sampled frames); the supply above is in seconds of main camera, before the near-duplicate filter
- [x] **PR 3: dataset builder.** Run kind `dataset:` (`src/bfcv/dataset.py`), config `a6_dataset`. Code and tests built 2026-11-16; open until the split is named and the labels are corrected (done 2026-11-22, below)
  - [x] Frames from main-camera shots only: a fixed stride (a time since PR 7) plus a near-duplicate filter, then an even, seeded cut to 200 per match (2026-11-16). Candidates sit a stride apart and start half a stride into the shot; a candidate is dropped when its mean absolute grey difference to the last kept frame of the same shot is under `sampling.min_diff`; the cut is evenly spaced over the match's candidates in file order, so every file contributes by its share. A match with fewer candidates gives what it has and the shortfall is printed. Starting values stride 25 frames and a grey difference of 6 levels at 64 by 36 px, not yet confirmed on the footage at the time. The frame list (`frames.parquet`, a sha256 per image) is frozen once written: a run under other sampling settings or another split is refused and needs another `out_dir`
    - Sampled 2026-11-21 on `main` at `896fba4`, on the M5 Pro, with stride 1 s and a grey difference of 6: 2950 frames (train 2550, valid 100, test 300), no match short. Fewest candidates against the count asked: Stansfield vs Wrexham 249 for 200 (train), Kone vs Northampton 219 for 100 (test), the streams `venezuela` 110 and `georgia` 135 for 50; the Wyscout matches otherwise 360 to 767 for 200 and 447 to 654 for 100, the streams 145 to 325 for 50. The frame list (`outputs/a6_dataset/frames.parquet`) is frozen from this run
    - **Decided 2026-11-21:** stride 1 s and a grey difference of 6, as proposed by the assistant, left to it by the owner ("machen wir so wie es am besten ist"). Reasons: every match reaches its count; a stride of 2 s would leave Wrexham at about 125 candidates for 200; valid and test take 100 of at least 219 candidates, so their frames are spread over the match; and the frame list is already sampled with these values, while any other value would need a new `out_dir` and a new sample for no measured gain. Not measured: how many candidates the near-duplicate filter dropped (the run prints the candidates after it)
  - [x] The split table by match name, approved by the owner and frozen in the config before any training. `configs/a6_dataset.yaml` shipped with `matches: []` and `split_frozen: false` and did not run until the 12 folders were named; a run also refuses a folder under `wyscout/` that the config does not list
    - **Decided by the owner on 2026-11-21: option A** ("A6 split: option A"). Frozen the same day in `configs/a6_dataset.yaml` with `split_frozen: true`: the 12 Wyscout folders with competition, followed team, snow and split as in column A below, together with the 19 stream folders (PR 7) and the frame counts of PR 8 (Wyscout train 200, valid and test 100, streams 50), 31 matches and 2950 frames: train 1600 Wyscout and 950 stream frames, valid 100, test 300. The listed folders equal the folders under `wyscout/` and `streams/` on the M5 Pro. A test holds the table (`test_the_dataset_config_of_the_repo_holds_the_frozen_split`). Not sampled yet: `bfcv run a6_dataset` writes the frame list, which is then frozen for good. The followed teams (Middlesbrough, Birmingham City, Wycombe Wanderers, Rosenborg) were confirmed by the owner the same day ("ja teams stimmen"); they are descriptive and change no frame
    - **Proposed 2026-11-21, for the owner (not in the config at the time).** `bfcv run a6_dataset` does not check `split_frozen`, so a filled-in config would sample and freeze the frame list; the matches go into the config only after approval. The snow match is Nypan vs Sarpsborg: every snowy shot in the edge grids of the shot table (`outputs/a6_shots/evidence/wyscout_edge/`) comes from it; the main-camera samples of HamKam and Kristiansund show none. Followed teams from the kits and the 2024-25 season, to be confirmed: Doak at Middlesbrough (Championship), Stansfield at Birmingham City, Kone at Wycombe Wanderers (both League One), Nypan at Rosenborg (Eliteserien). Main camera per match in seconds under the frozen rule, against 200 frames for train and 100 for valid and test at the 1 s stride:

      | Match folder (`wyscout/`) | Team | Competition | Snow | Main camera (s) | Option A (recommended) | Option B |
      |---|---|---|---|---|---|---|
      | Ben Doak vs Portsmouth 18_01_2025 | Middlesbrough | Championship | no | 519 | train | train |
      | Ben Doak vs Preston North End 25_01_2025 | Middlesbrough | Championship | no | 588 | train | train |
      | Ben Doak vs West Brom 21_01_2025 | Middlesbrough | Championship | no | 400 | train | train |
      | Jay Stansfield vs Huddersfield 28_01_2025 | Birmingham City | League One | no | 507 | train | train |
      | Jay Stansfield vs Rotherham United 01_02_2025 | Birmingham City | League One | no | 436 | train | train |
      | Jay Stansfield vs Wrexham 23_01_2025 | Birmingham City | League One | no | 287 | train | train |
      | Richard Kone vs Barnsley 28_01_2025 | Wycombe Wanderers | League One | no | 766 | train | valid |
      | Richard Kone vs Mansfield Town 18_01_2025 | Wycombe Wanderers | League One | no | 936 | train | train |
      | Richard Kone vs Northampton Town 25_01_2025 | Wycombe Wanderers | League One | no | 273 | test | test |
      | Sverre Nypan vs HamKam 10_11_2024 | Rosenborg | Eliteserien | no | 466 | valid | train |
      | Sverre Nypan vs Kristiansund 01_12_2024 | Rosenborg | Eliteserien | no | 688 | test | test |
      | Sverre Nypan vs Sarpsborg 23_11_2024 | Rosenborg | Eliteserien | yes | 595 | test (snow) | test (snow) |

      Test is fixed by the decisions of 2026-11-16: Sarpsborg (snow), an Eliteserien match without snow, which only Nypan has, so Rosenborg is in test twice, and one EFL match. Northampton is the EFL test match because it has the least main camera (273 s), which is enough for 100 test frames but tight for 200 train frames after the near-duplicate filter. Team overlap between train and test: in A, Rosenborg is not in train (its third match is valid) and Wycombe has 2 train matches; in B, Rosenborg and Wycombe each have 1 train match. A follows the rule above (test takes teams not in train where the constraints allow). Its cost: Wyscout train holds no Eliteserien match and no Rosenborg kit, the streams hold no Norwegian league, and the checkpoint and thresholds are chosen on a league train has not seen. Two of three test matches then measure transfer to an unseen team and league, which is closer to customer footage and harder for S2 than for S0, whose training data is not this footage. B gives S2 one Rosenborg match in train and chooses on an EFL match. Either way kits and stadiums of the opponents do not recur: no opponent appears twice
  - [x] Pre-labels from the current detector in COCO format (player, goalkeeper, referee, ball); an importer for the corrected file that checks it against the frozen frame list (2026-11-16). `bfcv run a6_dataset` writes `prelabels/<split>.json` (players and referees at the pipeline settings, the ball on tiles; no goalkeeper class in Soccana). `bfcv eval a6_dataset` reads `corrected/<split>.json`, matches categories by name and images by file name, refuses an image outside the frame list, a missing image, an unknown category or another image size, clips boxes to the image, flags frames with more than one ball, and checks every image file against its sha256. It writes `<split>/_annotations.coco.json` next to the images (the layout a training run reads), `labels.parquet`, a results table (boxes per class; kept, moved, reclassified, added and removed against the pre-labels, paired at IoU 0.5, kept from 0.9) and one dataset checksum over the frame list and the three label files, which the training config pins
  - [x] Label rules, proposed 2026-11-16 and confirmed by the owner the same day, unchanged:
    - `player`: every outfield player taking part in the match, on the pitch or just off it for a throw-in or a corner. Partly hidden players are boxed on what is visible
    - `goalkeeper`: both goalkeepers, told by the kit
    - `referee`: the referee and the assistant referees. The fourth official is not labelled
    - `ball`: the match ball only, also in the air or partly hidden. No box when it is fully hidden. Spare balls are not labelled
    - Added 2026-11-21 by the owner ("Ballregel ja"), from a question during the audit correction: at most one ball box per frame. The match ball keeps its box out of play too (rolling out, in the thrower's hands, on the corner spot); balls with ball kids, on the boards, behind the goal or in a rack are spare balls. A ball handed in for a throw-in is the match ball once it is in the thrower's hands. When several balls are in view and none is clearly the one in play, no ball is boxed. Applies to the audit, valid and test
    - Not labelled: coaches and staff, substitutes warming up, ball kids, stewards, spectators, anyone in a replay inset or on a screen
    - Boxes are tight around the visible body, limbs included; a hidden part is not guessed
    - `ignore`, in valid and test only (R2, owner decision of 2026-11-16): one or two coarse boxes per frame over the bench, the technical area and the crowd, wherever people stand that the rules above leave out. It may cover a labelled player; a labelled box always counts. No `ignore` box in train
  - [x] The `ignore` label in the dataset (2026-11-16). `dataset.ignore` names the label and its splits (`ignore`, valid and test in `a6_dataset`). The label is among the categories of every pre-label file, so one set of five labels serves all splits in CVAT. `bfcv eval a6_dataset` takes its boxes out of the labels: `<split>/_annotations.coco.json` keeps the four classes and is what it was, the regions go to `ignore/<split>.json`, `labels.parquet` holds both. An `ignore` box in train stops the eval; a valid or test file without any is a note. The dataset checksum now covers the region files too, so a training config and R2 pin the same value; without `dataset.ignore` the checksum is the one of before. A config without the key reads as before
  - [x] CVAT row in `docs/licensing.md` (2026-11-16, MIT, external tool, imported by no code). Everything is written under `outputs/`, never under `data/`; a config that points there is refused
  - [x] Valid and test corrected by hand in CVAT (project `a6_dataset`, tasks `a6_valid` and `a6_test`, one job per test match, images at quality 100, Soccana pre-labels imported), under the label rules above with the ball rule and `ignore` regions, 2026-11-21 and 2026-11-22. Before each export the assistant compared the CVAT state per frame with the pre-labels (frames left as pre-labelled, more than one ball, more than three referees, duplicates); the owner fixed what it listed. `bfcv eval a6_dataset` on `main` at `56316c8`, 2026-11-22: all three splits checked, no note. Valid 100 frames: 1446 player, 37 goalkeeper, 137 referee, 92 ball, 19 `ignore`; against the 2030 pre-labels 1604 kept, 37 moved, 39 reclassified, 32 added, 350 removed. Test 300 frames: 4755 player, 154 goalkeeper, 474 referee, 280 ball, 299 `ignore`; against the 6377 pre-labels 5045 kept, 262 moved, 222 reclassified, 134 added, 848 removed. Train as written by PR 8 (1510 frames). Dataset checksum `bedd170e48807fdb6f1ba21967336043fe82ef31de53e905ad3e27d7462ed1f7`, split frozen; pinned the same day in `a6_train_rfdetr_medium`, `a6_train_rfdetr_medium_1120` and `a6_r2`, held by their tests. The kept counts measure how close Soccana's boxes came to the corrections, not detector quality: that is R2
- [x] **PR 4: RF-DETR adapter and standalone ByteTrack.** T1 to T4 of `docs/plans/l1-detector-tracker-task.md` as written. Built 2026-11-16 with a fake model; the real checkpoint was downloaded, pinned and run once the same day, and the goldens ran (above). Nothing was measured with it
  - [x] T1 `RFDetrDetector` in `src/bfcv/detection_rfdetr.py`, dependency group `rfdetr`, weights from a local path with a checksum, no network call in code (2026-11-16). `rfdetr` 1.12.1 is imported only there and only when a model is loaded. The checkpoint lies under `RFDETR_WEIGHTS_DIR` and is pinned by sha256 in the config; a missing file, a file with another checksum and a config without a checksum all stop the run, the last one with the checksum of the file found, to pin. Read in the source of 1.12.1: given an existing local file, `rfdetr` downloads neither weights nor the DINOv2 backbone. The model's class ids go through a config map to the pipeline's (COCO: 1 person to the player class, 37 sports ball to the ball class; the COCO weights give no referee). The model takes RGB; the adapter turns the BGR frame
  - [x] T2 `ByteTrackTracker` in `src/bfcv/tracking.py` over any `Detector` (2026-11-16), on `trackers` 2.7.0 (Apache 2.0, the pinnable one of the two sources). Two differences to the Ultralytics path, both by the package: the boxes that come back are the detector's, not the Kalman states, and a new track has no id on its first frame. The second would leave frame 1 of every clip, the rest frame, without ids and so without teams; the adapter therefore runs the first frame of a clip through the tracker twice (`prime_first_frame`, a config value). A box under `track_activation_threshold` never starts a track, so that value is set to the detector threshold, not the package default 0.7. `reset()` gives a fresh tracker, ids restart
  - [x] T3 optional backend selection in `PipelineConfig`; the default is the current Ultralytics path (2026-11-16). A top-level `detector:` section (`backend: rfdetr`, weights, class map, tracker); classes and thresholds stay in `player_tracker` and `ball_detector`, whose Ultralytics-only keys go. `build_stages` picks the backend; `run_clip` is untouched. `configs/l1_rfdetr_medium.yaml` is `a2_team_colour` with the detector sections replaced, value for value otherwise (a test holds that). Medium is a proposal; the size or sizes of R2 are the owner's choice
  - [x] T4 tests with a fake model, contract tests for both adapters (2026-11-16): `tests/fake_rfdetr.py`; both adapters against `Detector` and `Tracker`; class map, RGB, checksum cases; a clip through the backend end to end with the real ByteTrack; the adapter modules import without the optional packages (run in a fresh interpreter); and the suite passes without the group, as in CI (23 passed, 5 skipped there). One slow test loads the real checkpoint with sockets blocked; it skips until the checkpoint is pinned
  - [x] Licence rows in the same PR; `uv.lock` only gains packages, no core version moves (2026-11-16). 12 packages added, none removed or moved. The Medium COCO checkpoint is Apache 2.0 by Roboflow's statement, verdict UNVERIFIED on its training data: whether Objects365 is in the pretraining of the released checkpoints is not stated where it was looked for
  - [x] By the owner: download `rf-detr-medium.pth` once by hand (URL in the config), set `RFDETR_WEIGHTS_DIR`, pin the sha256 the first run prints, run the slow test. Done 2026-11-16: the owner downloaded the file (405 MB, md5 `7223f764a87b863f02eb8d52bf0ce2ee`, the one `rfdetr` 1.12.1 lists), it lies under `weights/rfdetr/`, and its sha256 `749ff607…68c8` is pinned in `l1_rfdetr_medium`, `a6_train_rfdetr_medium` and `a6_r2` (S1). With the group installed: the slow test loads the model and detects with sockets blocked (passed, 9 s), and the training dry run of PR 5 passes with the Medium checkpoint as start weights. Nothing was measured with the real model yet: the thresholds in `l1_rfdetr_medium` are starting values, and the input size (576, with the ball 8 to 30 px wide at 1920) is the open risk named above
- [x] **PR 5: training entry point.** Run kind `train:` in the `rfdetr` group. Built 2026-11-16 and dry-run; both real runs done 2026-11-22 and 2026-11-23, the 1120 px run taken (below)
  - [x] Config-driven, fixed seeds, device selectable (`mps` locally, `cuda` on a rented GPU) (2026-11-16). `bfcv run a6_train_rfdetr_medium` (`src/bfcv/training.py`). The run is refused unless every split of the dataset is checked, `dataset.split_frozen` is set, and the dataset checksum and the start weights are pinned in the config; a config that pins none is told the checksum to pin. A dirty working tree is refused unless `train.allow_dirty`. Every logger that reports to a service is off. The group carries `rfdetr[train]`; by owner decision of 2026-11-16 a uv override keeps `opencv-python-headless` out, which that extra would bring through the `roboflow` package, so the pinned cv2 stays the only one. `uv.lock` gained 25 packages against PR 4, none removed or moved
  - [x] Checkpoints under `weights/`, with the config, the commit hash and the checksum of the dataset manifest next to them (2026-11-16). An `out_dir` outside `weights/` is refused. `config.yaml` is the config as read; `run.json` holds commit and dirty flag, dataset checksum, start weights with their checksum, seed, device, package versions, the training arguments, and after the run the sha256 of every checkpoint. It is written before training starts and marked finished after, so a failed run leaves a card that says so; a finished run is not trained over. The card states that training on `mps` or `cuda` is not bit-reproducible
  - [x] A dry run on a 20-frame synthetic set as a slow test; no real training in CI (2026-11-16). Run here with the real stack and the Nano COCO checkpoint (md5 as rfdetr lists it), one epoch on CPU at 192 px, sockets blocked: passed in 15 s. The dataset of that test is written by `bfcv.dataset.coco_dict`, so the layout of PR 3 is what the training stack reads. The fine-tuned checkpoint loads from its file through `RFDetrDetector` and answers in the dataset's category ids (1 player, 2 goalkeeper, 3 referee, 4 ball), so the class map of the fine-tuned system is `{1: 0, 2: 0, 3: 2, 4: 1}`. **Wrong, corrected 2026-11-22 before any run of R2:** rfdetr remaps the category ids of this layout to label indices 0 to 3 in category order (`CocoDetection.cat2label`, `{1: 0, 2: 1, 3: 2, 4: 3}` on the real train split, goalkeeper included though train holds none), and the checkpoint answers in those. Read on the 576 px checkpoint on valid frames: hand-labelled players came back as 0, referees as 2, the ball as 3. The toy test's check could not see it, since a one-epoch model answers with random ids from all five outputs; it now takes the map from the package. The class map is `{0: 0, 1: 0, 2: 2, 3: 1}`. The same toy run on `mps` trains too (33 s). The test skips without the group or a checkpoint under `RFDETR_WEIGHTS_DIR`, and CI has neither. A toy run says the path works, nothing about quality
  - [x] Licence row for the fine-tuned weights (2026-11-16): UNVERIFIED on its training data, as the footage row. Rows for the training packages too; two of them (`faster-coco-eval`, `torch-hungarian`) carry no licence in their metadata and are UNVERIFIED, training time only
  - [x] Timed on the machine at hand (2026-11-16): an Apple M3 with 8 GB cannot train this model. RF-DETR Medium from the pinned checkpoint, synthetic 1920 by 1080 frames with 24 boxes, one epoch, through `TrainRunConfig.train_kwargs` as the real run calls it. At 576 px, batch 2, two loader workers, 24 frames: no epoch after 16 minutes, swap at 9.5 of 10 GB, stopped by hand. At 576 px, batch 1, no workers, 8 frames: 43 s for the 8 training steps (about 5 s a frame, the first steps included), 6.3 GB allocated by the MPS driver, and the package trains at 736 px in that setting (its multi-scale default). At that rate one epoch over the 2550 training frames is three to four hours. A timing, not a measurement of quality; nothing above 576 px was tried
  - [x] Resolution and epochs, left to the assistant by the owner on 2026-11-16, chosen on the new machine and written into the config before the real run (decided and written 2026-11-21, below):
    - First the same timing there, at 576 px and at the largest sizes divisible by 32 that fit (the package asks for `patch_size * num_windows`, 16 by 2 for Medium), so the choice is made on measured hours per epoch and memory, not on a guess
      - **Timed 2026-11-21 on the M5 Pro (64 GB)**, with CVAT running and 8 to 22 GB of the system in use before each run. RF-DETR Medium from the pinned checkpoint, one epoch on 160 synthetic 1920 by 1080 frames with 24 boxes (20 player, 1 goalkeeper, 2 referee, 1 ball of 16 px) and 20 val frames, through `TrainRunConfig.train_kwargs` and `load_rfdetr` as the real run calls them, two loader workers, sockets blocked. Time per frame from the training steps after the first three; validation and the checkpoint save timed apart. A timing, not a measurement of quality
      - The package trains multi-scale per batch by default (rfdetr 1.12.1, `compute_multi_scale_scales` with `expanded_scales`): a nominal size R draws one size from R minus 160 to R plus 160 in steps of 32 for each optimizer step and is evaluated at R. So `resolution: 576` trains at 416 to 736 px (the "736 px" of the timing of 2026-11-16 is the top of that range), and the memory of a size is set by R plus 160
      - Without a memory cap, 576 px at batch 4 fitted (27.6 GB allocated by the MPS driver, no swap); 768 px at batch 4 reached 63.5 GB and grew swap by 14 GB, and the series stopped there. Then capped at `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6` (31.1 GB), so a size that does not fit fails instead of swapping:

        | Nominal size | Batch × accumulation | s per training frame | Peak MPS driver GB | Result |
        |---|---|---|---|---|
        | 576 | 4 × 1 | 0.33 | 27.0 | fits |
        | 768 | 2 × 2 | 0.49 | 26.5 | fits |
        | 960 | 2 × 2 | | 30.3 | out of memory at step 38 |
        | 960 | 1 × 4 | 0.71 | 26.4 | fits |
        | 1120 | 1 × 4 | 0.88 | 30.1 | fits, 1 GB under the cap |
        | 1280 | 1 × 4 | | 29.9 | out of memory at step 40 |

      - Hours per epoch over the 1510 kept train frames, with validation on the 100 valid frames and the checkpoint save (about 21 s): 576 px 0.15 h, 768 px 0.22 h, 960 px 0.32 h, 1120 px 0.39 h. No run grew swap under the cap
    - Epochs: not a fixed number. Early stopping on the validation mAP of the val match (`early_stopping`, already in the config), with a cap; the checkpoint is the one with the best validation mAP, as R2 says
    - Resolution: 576 px and one larger size, both trained, the one with the better validation mAP on the val match taken; if the larger one does not fit the time the timing gives, 576 px alone. The val match decides, the test matches are not looked at
    - The values are proposed in this plan with the timing, and go into `configs/a6_train_rfdetr_medium.yaml` only then
    - **Proposed 2026-11-21 by the assistant; accepted unchanged by the owner the same day ("PR 116 passt so") and written into `configs/a6_train_rfdetr_medium.yaml` (576 px, batch 4) and the new `configs/a6_train_rfdetr_medium_1120.yaml` (1120 px, batch 1, accumulation 4), both with `epochs: 50`, `early_stopping: true`, patience 10. A test holds the values and that the two configs differ only in size, batch and `out_dir` (`test_the_train_configs_of_the_repo_hold_the_owner_decision_of_pr5`). The memory cap of the 1120 px run is a comment in its config, not a key:**
      - Two runs. 576 px at batch 4, and 1120 px at batch 1 with gradient accumulation 4, the largest size that fitted, so both take optimizer steps over 4 frames. At 1120 px the ball of 8 to 30 px at 1920 is 5 to 18 px at the input, against 2 to 9 px at 576. 1280 px does not fit
      - The 1120 px run has 1 GB to spare under the cap of the timing, so it runs with CVAT stopped and the cap at 0.7 (36 GB), set in the environment of the run (the run card does not record it). If it still runs out of memory, 960 px at batch 1 takes its place (4.7 GB to spare at 0.6)
      - Epochs: cap 50, `early_stopping: true`, patience 10 as in the config, the package's minimum gain of 0.001, on the validation mAP 50:95 (the package's `best_model_metric: map`); the checkpoint taken is `checkpoint_best_total.pth`, the best validation mAP. At the cap, 576 px takes 7.4 h and 1120 px 19.4 h, about 27 h for both, likely less with early stopping
      - Learning rates and everything else stay the values of the config (the package defaults). The larger run gets its own config and `out_dir`, the val match decides between them as written above
      - Follows from R2 ("the same size, input resolution and tracker settings for S1 and S2"): if 1120 px is taken, S1 runs at 1120 px too, not at the 576 px of `l1_rfdetr_medium`. That is set in `a6_r2` at PR 6
  - Runs on the M5 Pro, from main at b96a26b with a clean tree, dataset `bedd170e…` (the numbers are validation mAP on the one val match of this footage, the research dataset, not R2 and not a product measurement; `checkpoint_best_total.pth` is chosen by it, so it reads optimistic):
    - **576 px** (`a6_train_rfdetr_medium`), 2026-11-22 13:21 to 17:56, 4.6 h, CVAT running: early stop after 34 epochs, about 8.1 min each (the timing said 0.15 h). Best epoch 24 (index 23), EMA model: mAP 50:95 **0.513**, mAP 50 0.635, mAP 75 0.576, mAR 0.566; the last epoch 0.507. `checkpoint_best_total.pth` sha256 `092c5adcf70e43979d2a9e332b958127732a7a62ae6d29ca226f95e17104a4a5` (the package logs it as taken from the EMA model, regular 0.0000), every checksum in its run card
    - **1120 px** (`a6_train_rfdetr_medium_1120`), started 17:58 the same day with OrbStack and CVAT closed, cap 0.7 and low watermark 0.6 in the environment: ended 2026-11-23 02:27, 8.5 h: early stop after 27 epochs, about 18.7 min each after the first. Best epoch 20 (index 19), EMA model: mAP 50:95 **0.560**, mAP 50 0.662, mAP 75 0.630, mAR 0.615; the last epoch 0.559. The plateau came from epoch 11 (0.557). Swap flat at 1.1 GB throughout. `checkpoint_best_total.pth` sha256 `b2cac9dde995d35d28eec432bf0e826b4b64886fb298af30c1a6be3281f9937b`, every checksum in its run card (commit b96a26b, clean). The main checkout was pulled to the merge of #117 during the run; that touched configs, tests and the plan, nothing under `src/`, and the card is written from what the run read at its start
    - Which one is taken: the better validation mAP 50:95 of the two `checkpoint_best_total.pth`, as written above. No margin is set, so the higher value wins; a tie is not provided for
    - **Taken: 1120 px** (0.560 against 0.513), applied by the assistant on 2026-11-23 under that rule. Its `checkpoint_best_total.pth` is copied under `RFDETR_WEIGHTS_DIR` as `a6_train_rfdetr_medium_1120.pth` (sha256 checked against the run card) and answers in the same 0-based ids as the 576 px one (checked on valid frames). Seen there: hand-labelled goalkeepers come back as `player`; train holds no goalkeeper (the merge of PR 8), so S2's goalkeeper AP in set 1 is expected near zero. That line is reported, not judged; the judged person and player lines merge goalkeepers into players
  - [x] By the owner, on the new machine: the checkout, `data/`, `.env`, `weights/rfdetr/` and the dataset directory `outputs/a6_dataset/` with the corrected labels have to be there (the dataset checksum must come out the same); then pin the dataset checksum and run it. The dataset is on the M5 Pro and its checksum pinned in both training configs (2026-11-22, at the owner's request by the assistant); both runs done 2026-11-22 and 2026-11-23 (above)
- [x] **PR 7: the streams in the dataset.** Added 2026-11-16 after the third set of decisions. Code and tests built that day; the matches listed in `configs/a6_dataset.yaml` with the Wyscout ones on 2026-11-21
  - [x] Stride as a time (2026-11-16): `sampling.stride_s`, turned into frames at the frame rate of each file (`dataset.stride_frames`, at least 1 frame). 1.0 s in `a6_dataset`
  - [x] A frame count per match (2026-11-16): a match entry can carry `frames`; without it `sampling.per_match` holds. The count is part of the settings that fix the frame list
  - [x] Matches from several source directories in one dataset (2026-11-16): `dataset.root` is `VIDEO_LOCAL_DIR` itself and a match folder is `wyscout/<match>` or `streams/<match>`. Every folder of a source directory that holds a listed match has to be listed; other directories under `VIDEO_LOCAL_DIR` are not looked at
  - [x] Shot table for the stream windows (2026-11-16): `bfcv run a6_shots_streams`, the settings of `a6_shots` on `streams/`
  - [x] The stream matches listed in `configs/a6_dataset.yaml` (`split: train`, `frames: 50`), together with the 12 Wyscout folders. The frame list is frozen once written, so the dataset is sampled when both sources are in place (2026-11-21). The 19 folders of `streams/picks.txt`, one per channel. `competition` is taken from the title of the source video in `streams/sources.csv`; the Belarus stream names no league (`Belarus (league not named)`), and the Macedonian one is a cup match. `snow: false` on every stream is not checked on the footage; the flag only describes the match, and the streams are in no test set. The streams follow no team, so `team` is empty
- [x] **PR 8: pseudo-labels for train.** Added 2026-11-20 by the owner decision of that day. Code and tests built 2026-11-21 (`src/bfcv/pseudo_labels.py`, the `pseudo_labels` section of `configs/a6_dataset.yaml`); the frame rule replaced by the box rule and the audit added the same day after the first teacher run (owner, "ja machen wir so, mit audit"); values frozen by the owner on 2026-11-21 after the audit ("Option 1", person precision not met by one box); `corrected/train.json` written the same day
  - [x] Teacher run on the frozen train frames (run by the owner on 2026-11-21, commit 7a56534; Soccana 74883 boxes, the second opinion 298043, both from 0.01 up): Soccana persons, Soccana ball on tiles, RF-DETR Medium COCO persons, every box from a score floor up, cached per system like the predictions of R2. Code built 2026-11-21, not run: `uv run --group rfdetr bfcv run a6_dataset` keeps the frame list and the pre-labels and then runs the two teachers on the train frames (`outputs/a6_dataset/pseudo/soccana.parquet` and `second_opinion.parquet`, each with a card of frames checksum, floor, device and settings; a cache made under other settings is refused). Soccana runs at the `prelabel` settings with `conf` at the floor, so its boxes from 0.25 up are the pre-labels' boxes; the second opinion is S1 of `a6_r2` on the same checkpoint
    - Set while building, for the owner to confirm with the values: score floor 0.01, the floor of R2. (Frame rule, superseded on 2026-11-21:) The second opinion's boxes count from its own `keep_from` (0.5) and match kept Soccana boxes one to one (Hungarian on IoU) at `agree_iou`; the proposal of 2026-11-20 did not say from which score a box of the other teacher counts as a partner, and this reads it symmetrically. The second opinion drops a frame through that match only, never by its score. A frame can hold several reasons; each is counted, so the report shows which rule costs the most frames
    - Expected risk, to be read on the distributions: COCO `person` has no notion of who takes part in the match, so the second opinion finds the crowd, the bench, coaches and ball boys, which the label rules leave out. `second_unmatched` may then drop most frames with a stand in view. The report gives it per match apart from the other reasons
  - [x] Score distributions and the share of frames kept per match at the proposed values, written here (2026-11-21). Numbers on the train frames of this footage, the research dataset, not a product measurement
    - **The frame rule of 2026-11-20 kept 296 of 2550 frames (11.6%)**: Wyscout 189 of 1600, streams 107 of 950, per match 0 to 34%. Frames per reason (a frame can have several): `person_uncertain` 1462, `person_unconfirmed` 1822, `second_unmatched` 658, `ball_uncertain` 357. Boxes from 0.5 up: Soccana 36490 players and 3526 referees, the second opinion 36353 people; Soccana balls from 0.5 up 1713, in 0.25 to 0.5 931
    - Why, read on the cached boxes by the assistant. `person_unconfirmed`: 4683 of the 40016 kept Soccana boxes had no partner, and 4274 of them did have a second-opinion box at IoU 0.5 or more, only scored under 0.5 (2914 of them between 0.25 and 0.5); they are small, median 78 px high against 101 px for all kept boxes. `person_uncertain`: 3018 Soccana boxes between 0.25 and 0.5, in 1462 frames, 1842 of them at least half covered by a kept box. `second_unmatched`: 1019 confident second-opinion boxes without a kept partner, 522 of them with no Soccana box near them at all
    - What the boxes are, from contact sheets of 24 to 30 random boxes per group, looked at by the assistant (an impression, not a measurement; the audit below measures): Soccana uncertain and the second opinion from 0.5: nearly all players in duels or partly hidden. Soccana uncertain and the second opinion under 0.1: mostly a scoreboard, blur or a fragment at the edge, about a quarter hidden players or a goalkeeper on the ground. Only the second opinion sure: nearly all coaches, stewards, ball kids and spectators, whom the label rules leave out, so `second_unmatched` dropped frames for people that are right to have no box (the risk named above). Soccana from 0.5 with a weak second opinion: small or fog-hidden players, and stewards and touchline staff that Soccana labels as players
    - The frame rule thinned out the hard frames: two kept Soccana players overlap (IoU 0.1 or more) in 67% of all train frames and in 39% of the kept ones
    - **Box rule, decided by the owner on 2026-11-21** ("ja machen wir so, mit audit"), replacing the frame rule: Soccana person boxes from `keep_from` 0.5 are labels without asking the second opinion. A Soccana box from `uncertain_from` 0.25 to 0.5 is settled by its second-opinion score: from `promote_from` 0.5 it is a label, under `background_under` 0.1 it gets no box, in between the frame is dropped (`person_ambiguous`). Each second-opinion box speaks for the one Soccana box it overlaps most, at IoU `agree_iou` 0.5 or more (set while building: a weak Soccana box doubling a kept one must not borrow that player's box, and in a duel each player's box goes to its own Soccana box). People only the second opinion sees drop nothing. The ball is unchanged. The values are proposals read off this run, not audited; `second_opinion.keep_from` is gone and the config refuses it
    - On the same cached boxes, the box rule at those values keeps **1510 of 2550 frames (59.2%)**: Wyscout 900 of 1600 (56%), streams 610 of 950 (64%), per match 45.5% (Richard Kone vs Barnsley) to 86%. Frames dropped: `person_ambiguous` 798, `ball_uncertain` 357. Promoted boxes 292, boxes left without a label 1638 (all frames). The kept frames hold 22971 person and 1004 ball labels. Two kept players overlap in 62% of the kept frames (67% of all)
    - Known noise the rule keeps: hidden players among the boxes left without a label; stewards and touchline staff among Soccana's boxes from 0.5, which neither teacher tells apart from players. The audit measures both
  - [x] Box rule in code (2026-11-21): `second_scores`, `decide_frame`, `rule_labels` (labels of every frame, dropped ones included, for the audit) in `src/bfcv/pseudo_labels.py`; the reasons are `person_ambiguous` and `ball_uncertain`, the decision table and the per-match report count promoted and boxless boxes. The teacher caches stay valid: their cards do not hold the rule
  - [x] **Audit of the pseudo-labels** (owner decision of 2026-11-21; done 2026-11-21, result "not met", values frozen by the owner, below; box ticked 2026-11-22). Definitions fixed here before any frame is corrected; the pass rule values are the owner's
    - Sample: 2 frames per train match, 27 matches, 54 frames, drawn from all train frames whether the rule keeps them or not (`even_cut` in frame list order per match, seed 20261121), so the sample does not depend on the rule's values. Frozen in `outputs/a6_dataset/audit/frames.json`; another draw is refused. Under the proposed values 33 of the 54 are kept
    - `bfcv run a6_dataset` writes the 54 images to `audit/images/` and their Soccana pre-labels (the pre-label settings, as for valid and test) to `audit/prelabels.json`. Corrected in CVAT under the label rules of valid and test, without `ignore` regions, exported as COCO to `audit/corrected.json`. A region in that file stops the run
    - Metrics, on the kept audit frames, both sources pooled: person precision and recall (every class but the ball, class not judged, matched at IoU 0.5 as in R2's `count_matches`); player and referee precision and recall (class judged, hand-labelled goalkeepers counted as players); ball precision and recall by R2's centre rule at one diameter. The same on all 54 frames and per source, reported, not judged. Written to `outputs/a6_dataset/pseudo/audit.parquet` and printed by the run
    - Pass rule, proposed 2026-11-21 and **set by the owner the same day** ("pass rule passt so"), before any audit frame was corrected: person precision at least 0.95, person recall at least 0.90, ball precision at least 0.90, on the kept audit frames, both sources pooled. In `configs/a6_dataset.yaml` under `pseudo_labels.audit.pass_rule`. The run scores nothing while no value is set, so the rule is fixed before the audit is read
    - Limits: 33 kept frames hold about 500 people but only about 20 balls, so the ball line is coarse. The correction starts from Soccana's pre-labels, as do the labels, so boxes Soccana places slightly off can survive in both; the audit is optimistic there. If the values change after the audit, the changed rule is read on the same 54 frames, chosen on them, and is optimistic too; it is said so with the numbers. The audit frames stay in train with their pseudo-labels; their hand labels train nothing. No valid or test frame sets the rule
    - Not met: nothing changes by itself; the values or the rule are reconsidered by a written decision, and the result is written here either way
  - [x] The owner sets the pass rule (done 2026-11-21) and corrects the 54 audit frames; the run scores them; result written here; the owner confirms or changes the values and sets `frozen: true` (2026-11-21)
    - **Result: not met.** On the 33 audit frames the rule keeps (of 54), both sources pooled, after the last correction: person precision **0.949** (443 of 467, bound 0.95, **not met**), person recall 0.987 (bound 0.90, met), ball precision 0.913 (21 of 23, bound 0.90, met). Reported, not judged: player precision 0.948, recall 0.983; referee precision 0.780, recall 0.842; ball recall 0.700 (21 of 30). Per source on the kept frames, person precision: streams 0.944 (25 frames), Wyscout 0.965 (8 frames). On all 54 frames: person precision 0.941, recall 0.975; ball precision 0.848, recall 0.560. Numbers on train frames of this footage, the research dataset, not a product measurement
    - Scored three times on 2026-11-21. Between the scorings the owner revised the hand labels by the label rules only: assistant referees checked, spare balls removed under the ball rule added the same day, single wrong boxes fixed. The person result stayed the same at every scoring (precision 0.949, the same 24 false boxes; recall 0.984, 0.984, 0.987); ball precision went from 0.957 to 0.913 as spare balls left the hand labels, ball recall from 0.647 to 0.700. Before the first scoring, an export with three `ignore` boxes on stewards was refused by the run and the boxes were deleted in CVAT instead, as the label rules say
    - The 24 false person boxes, looked at one by one by the assistant on the first scoring: 14 people off the pitch (stewards in high-visibility vests, ball kids, camera operators on the running track, people behind the goal; 6 of them Soccana `referee` boxes, 5 in the Azerbaijan stream), 9 boxes in duels that miss the hand box at IoU 0.5 or double a player, 1 unclear person at the image edge. This is the noise named before the audit: neither teacher tells a steward from a player. With 467 boxes the binomial 95% interval of 0.949 is about 0.93 to 0.97, wider in truth since boxes of one frame are not independent
    - Explored on the same frames, not adopted: a grass share at the foot point (the main-camera green range) does not separate them; most false boxes stand on grass, and every cut removes more correct boxes than false ones (under 0.2: 3 false, 13 correct)
    - **Owner decision, 2026-11-21 ("Option 1"):** the "not met" stands as the result; the values are frozen unchanged and `pseudo_labels.frozen` is set to true. This was decided after the result was read, so it is no pass: the bound was missed by one box, the error that remains is off-pitch people no rule on these teachers can see, and a rule tuned on these 54 frames could only be checked on a second audit. The noise passes to S2; R2 measures on the hand-corrected test whether it costs S2 against S0. Rejected: a changed rule checked on a new audit sample (option 2), and a changed rule read on the same frames (option 3)
    - Observed: the audit frame `streams_venezuela_SKFKw65sr-k__venezuela_SKFKw65sr-k_06168__000031.jpg` is a close-up of the fourth official with the substitution board, not a main-camera view; it passed the shot filter. No box in the hand labels or from the rule. The frame list is frozen, nothing is removed
  - [x] The frozen run writes `corrected/train.json` and `corrected/train.dropped.json` (`uv run --group rfdetr bfcv run a6_dataset` on main after the merge); frames and boxes written here (2026-11-21, main at 9dd0c69): 1510 of 2550 train frames with 23975 labels (20906 player, 2065 referee, 1004 ball, no goalkeeper by the merge); 1040 frames dropped (`person_ambiguous` 798, `ball_uncertain` 357, both 115), listed with their reasons in `corrected/train.dropped.json`; `pseudo/written.json` holds the rule values and the teacher cards. A second run kept the file unchanged. Train is checked by `bfcv eval a6_dataset` together with valid and test once those are corrected
  - [x] The kept frames and boxes written as `corrected/train.json` in the five-label layout (goalkeepers as `player`, no `ignore`), so `bfcv eval a6_dataset`, the dataset checksum and the training refusals work unchanged; dropped frames are listed and taken out of the train layout, the frame list itself is not resampled (2026-11-21). Written only once `pseudo_labels.frozen` is true, with `corrected/train.dropped.json` (the dropped frames and their reasons) and `pseudo/written.json` (rule values and teacher cards). A `corrected/train.json` not written by these teachers under these values is never overwritten. `bfcv eval` leaves the listed frames out of the train layout, refuses such a list for any other split and a listed frame the file still holds, reports `frames_dropped`, and copies `written.json` into the manifest as `pseudo_labels`. The frame list and its checksum are unchanged; the dataset checksum covers the shorter label file. The pseudo split can never be one with ignore regions
  - [x] `a6_dataset.yaml`: valid and test matches with `frames: 100`, Wyscout train matches 200, streams 50, before the first sample (2026-11-21, with the split)
  - [x] Tests on a synthetic dataset with scripted teachers: keep, drop and merge rules, the one-ball rule, the written file passing the existing importer (2026-11-21): `tests/test_pseudo_labels.py` (16, the rule on scripted boxes) and 5 more in `tests/test_cli_dataset.py` (the run on the synthetic dataset, the cache, the freeze, the eval with dropped frames, the refusals, and the repo config: proposal values, the S1 checkpoint, and the section outside the settings that fix the frame list). Nothing was run on real frames. Box rule and audit (2026-11-21): `tests/test_pseudo_labels.py` now 26 (promote, background and ambiguous at the edges of the band, the weak double, the duel, people only the second opinion sees, the audit sample and scores), and one more CLI test (the audit drawn once, not scored without a pass rule, scored with one, frozen, no regions)
  - [x] Licence row of the fine-tuned weights updated in `docs/licensing.md` in the same PR (labels: Soccana pseudo-labels) (2026-11-21): the row of the fine-tuned weights names the streams in train and the role of the COCO model (it chooses frames, it gives no box); the SoccerNet row of the fine-tune names the pseudo-labels
- [x] **PR 6: disclosed round R2.** Soccana (current), RF-DETR with COCO weights, RF-DETR fine-tuned (run 2026-11-23, round not met; A6 closed)
  - [x] Definitions and pass rule written below and into the configs before the run; the bound values are the owner's. Fixed below on 2026-11-16 by the owner's answers to the five open points, and written into `configs/a6_r2.yaml`. Nothing open. Done 2026-11-23: the S2 weights checksum and resolution 1120 pinned in `a6_r2` and `l1_rfdetr_medium_a6`, S1 at 1120 px in `a6_r2` and as `l1_rfdetr_medium_1120` for set 2. Done 2026-11-22: the values set while building confirmed by the owner, the dataset checksum pinned in `a6_r2`, the S2 pipeline config of set 2 written as `configs/l1_rfdetr_medium_a6.yaml`, its `agnostic_nms_iou` 0.7 (owner)
  - Prepared 2026-11-22 by the assistant while the 1120 px run trains; nothing of the round has run:
    - **S2 class ids corrected** in `a6_r2`: `class_names: {0: player, 1: goalkeeper, 2: referee, 3: ball}` in place of 1 to 4 (PR 5, the dry run). Under the old map the round would have dropped every S2 player box and scored referees as goalkeepers and the ball as referee
    - `configs/l1_rfdetr_medium_a6.yaml`, the S2 config of set 2: `l1_rfdetr_medium` value for value, but for the weights (`a6_train_rfdetr_medium.pth` under `RFDETR_WEIGHTS_DIR`, sha256 not pinned), the class map `{0: 0, 1: 0, 2: 2, 3: 1}`, the resolution and `agnostic_nms_iou` (both null), and its outputs. A test holds that it differs from S1 only there (`test_the_s2_config_of_set_2_is_s1_with_the_fine_tuned_weights`); without the checksum it does not run
    - **Decided by the owner on 2026-11-22 ("ich denke das passt so"), as proposed:** `agnostic_nms_iou` of S2 is 0.7, written into `a6_r2` and `l1_rfdetr_medium_a6`, and the values set while building are confirmed unchanged. The proposal was: `agnostic_nms_iou` of S2, the same value in `a6_r2` and in `l1_rfdetr_medium_a6`, **0.7**, the IoU of the class-agnostic NMS S0 runs its person line with (the Ultralytics default; `a2_team_colour` sets no other). A player and a goalkeeper box of one person from one query lie near IoU 1, so any value from 0.5 up merges them; at 0.7 two players in a duel stay apart more often than at 0.5. And the values set while building (end of the R2 section): `ignore_min_share` 0.5, `score_floor` 0.01, the threshold grid 0.05 to 0.95 by 0.01 with the lowest of a tie, the tile line's own threshold
    - Done 2026-11-23 with the 1120 px run: once the run is taken (PR 5): copy its `checkpoint_best_total.pth` under `RFDETR_WEIGHTS_DIR`, pin its sha256 and its training resolution in S2 of `a6_r2` and in `l1_rfdetr_medium_a6`. If 1120 px is taken: S1 runs at 1120 px too, `resolution: 1120` in S1 of `a6_r2` and a set 2 config `l1_rfdetr_medium_1120` (S1 at 1120 px, `l1_rfdetr_medium` stays as it is), and the path in the licence row of the fine-tuned weights
  - [x] Metric functions for set 1 (2026-11-16, `src/bfcv/eval/detection.py`, own code on NumPy): COCO average precision, counts at an operating threshold, ball recall by size with the centre rule, merged classes. The AP agrees with pycocotools on random boxes at all ten IoU levels
  - [x] Run kind of the round (2026-11-16): a config with a top-level `detector_round:` section, `src/bfcv/eval/detector_round.py`, config `a6_r2`. `bfcv run a6_r2` writes the boxes of each system on the val and the test split to `outputs/a6_r2/predictions/<system>.parquet`, three lines per system (its person classes, the ball on the full frame, the ball on tiles), every box from the score floor up, with a card of what they were made with; a system that has its table is not run again, and boxes made on another dataset or under other settings are refused. `bfcv eval a6_r2` chooses the thresholds on the val match, scores the test matches pooled and per match, writes the results table and prints the pass rule line by line. It refuses to score while a system has no boxes, so the test split is scored with all three at once. Both refuse a dataset that is not checked, frozen and the one pinned in the config, and a frame or label file that differs from the manifest. Tests on a synthetic dataset with scripted detectors (21); nothing was run on real frames
  - [x] Set 1, the held-out matches of this footage with the corrected labels: AP per class, player recall, ball recall by ball size in pixels (run 2026-11-23, results below)
  - [x] Set 2, the 33-clip SoccerNet cohort through the existing six checks (run 2026-11-23, results below)
  - [x] Results, "not met" included, written back here, the two sets apart (2026-11-23, below); then the L1 detector decision (T6): (b), RF-DETR, decided by the owner on 2026-11-23 (below)
  - **Run 2026-11-23** on the M5 Pro, `num_threads` 8, CPU, all from main at ca70702 with a clean tree. Set 1: `bfcv run a6_r2` (S0 7 min, S1 35 min, S2 37 min; 15901, 106913 and 95778 boxes from the score floor up), then `bfcv eval a6_r2`. Set 2: run and eval of `a2_team_colour`, `l1_rfdetr_medium_1120` and `l1_rfdetr_medium_a6`, the tables named in `set2.results` at 48db57c, then `bfcv eval a6_r2` again: set 1 came out identical, and the round table is `outputs/eval/a6_r2__48db57c316d8.parquet`. The S1 and S2 pipeline runs printed RuntimeWarnings from the Kalman filter of the `trackers` package (divide by zero, overflow and invalid value in matmul, about once per clip); every clip ran and gave detections, the cause is not looked into
  - **Result: round NOT met.** Set 1 not met, on player recall; set 2 not met, on the clip MAE of `pc_at_ball`. Every other judged line is met
  - **Set 1**, test split, three Wyscout matches pooled. Operating thresholds chosen on valid by best F1: S1 person 0.47, ball 0.57, tiles 0.55; S2 person 0.74, ball 0.22, tiles 0.38; S0 fixed at 0.25. Research dataset, not a product measurement:

    | Line | S0 Soccana | S1 COCO | S2 fine-tuned | S2 against S0 | Bound | |
    |---|---|---|---|---|---|---|
    | Player recall | 0.994 | 0.941 | 0.962 | −3.16 points | −1 | **not met** |
    | Person AP50 | 0.988 | 0.970 | 0.989 | +0.04 | −1 | met |
    | Ball recall | 0.546 | 0.479 | 0.646 | +10.0 | −3 | met |

    - Reported: person precision 0.925, 0.972, 0.996; person AP50:95 0.964, 0.556, 0.824 (the test labels are corrections of Soccana boxes, so S0 sits on their edges); referee AP50 0.856 (S0), 0.903 (S2); player and goalkeeper AP50 0.987, 0.988; S2 goalkeeper AP50 0.000 (train holds no goalkeeper); ball AP50 0.543, 0.545, 0.661; ball recall by size, 12 to 19 px 0.564, 0.462, 0.692 (117 balls), 20 px and over 0.532, 0.494, 0.614 (158), 8 to 11 px 5 balls only, none under 8 px; tiles ball recall 0.654, 0.521, 0.646
    - Per match the judged lines go the same way: S2's player recall 2.4 to 3.6 points under S0's, its ball recall 7 to 15 points over it, person AP50 level
    - Read, not tested: S2's person AP50 equals S0's while its recall at the operating point does not, and its precision there is 0.996 against 0.925. The F1 rule put S2's person threshold at 0.74, and the recall line is judged at that threshold. Nothing is changed on that reading: the rule was fixed before the run
  - **Set 2**, the 33-clip SoccerNet cohort, the six checks. Set 2 is home ground for S0 (Soccana has SoccerNet among its training sources) and SoccerNet frames describe the research pipeline, not a product:

    | Line | S0 | S1 | S2 | S2 against S0 | Bound | |
    |---|---|---|---|---|---|---|
    | Clip MAE `pc_mean` | 0.089 | 0.116 | 0.082 | −0.007 | +0.02 | met |
    | Clip MAE `pc_at_ball` | 0.131 | 0.254 | 0.174 | +0.043 | +0.02 | **not met** |
    | Clip MAE `pc_in_box` | 0.157 | 0.159 | 0.138 | −0.019 | +0.02 | met |
    | Clip MAE `pc_in_third` | 0.088 | 0.117 | 0.064 | −0.024 | +0.02 | met |
    | Clip MAE `pc_area_gt_0p5` | 0.092 | 0.123 | 0.086 | −0.007 | +0.02 | met |
    | `pc_in_box` bias, absolute | 0.087 | 0.067 | 0.073 | −0.014 | +0.02 | met |
    | Clips with an autonomous ball | 28 | 28 | 29 | +1 | −2 | met |

    - Reported: matched players over GT players 0.975, 0.648, 0.896, over pipeline players 0.855, 0.912, 0.966; median match distance 0.77, 0.67, 0.76 m; resting ball median error 0.94, 0.90, 0.93 m, none off by 5 m; ball track frame coverage 0.824, 0.845, 0.787; Spearman of `pc_in_third` 0.393, 0.237, 0.544
    - S1 and S2 ran set 2 at the `conf` 0.25 of their pipeline configs, not at the thresholds set 1 chose on valid. Their configs call 0.25 a starting value "fixed on the val match before R2", the R2 definitions name no threshold for set 2; this was not settled before the run and is open for the owner (below)
  - **Owner decisions of 2026-11-23**, after the result was read ("gehen wir mit RF-DETR … Punkt 2 lassen wir so stehen … zu Punkt 3 schließen wir A6 ab"):
    - L1 detector decision (T6): **option (b), RF-DETR**, also as the path to develop for a commercial product. Taken on R2 as a whole: (b) did not meet the round, but missed it on two lines, by 2.2 points of player recall over the bound and 0.023 of `pc_at_ball` MAE over it, while it beat S0 on the ball by 10 points and on four of five clip MAEs on S0's home ground; the order of L1 takes (a) only if (b) clearly underperforms. The decision is on the detector family and the path, not on S2's weights: S2 learnt from Soccana pseudo-labels (no licence, SoccerNet among its sources) on footage of UNVERIFIED terms and stays research only. Product weights are trained on owned or licensed footage with labels not derived from Soccana (licence rules, L1)
    - The thresholds of set 2: the round stands as run, with S1 and S2 at `conf` 0.25 in set 2. No rerun, no correction of the result
    - No further round in A6 (an R3 with a recall-weighted threshold rule, new test matches or better train labels was offered and not taken). A6 is closed

Decisions that are the owner's, and when they fall due:

| When | Decision |
|---|---|
| PR 2, after the per-shot table | main-camera signal and thresholds, cut thresholds (decided 2026-11-21); stride and near-duplicate threshold (decided 2026-11-21 on the sample: 1 s, 6) |
| PR 3, after the folder list | the split table by match name (decided 2026-11-21: option A) |
| PR 4 | RF-DETR size or sizes for R2 |
| PR 5 | resolution, epochs (decided 2026-11-21: 576 and 1120 px, cap 50 epochs, early stopping, patience 10); where it trains: `mps` locally (2026-11-16) |
| PR 8, after the score distributions | box rule instead of the frame rule, with an audit (decided 2026-11-21); the audit pass rule (set 2026-11-21: person precision 0.95, recall 0.90, ball precision 0.90); the rule's values and the goalkeeper merge: frozen unchanged 2026-11-21 after the audit (person precision 0.949, not met; owner decision "Option 1"); the ball rule added to the label rules the same day |
| PR 6, before the run | definitions, margins, the ball match rule, `ignore` regions: all decided 2026-11-16, see R2. The share of a box that puts it in a region (0.5, set while building) and the other values set while building: confirmed 2026-11-22; `agnostic_nms_iou` of S2: 0.7, decided 2026-11-22 |
| PR 6, after the round | the L1 detector decision (T6): (b), RF-DETR, decided 2026-11-23; set 2 thresholds left as run; A6 closed without a further round (2026-11-23) |

### R2: definitions and pass rule

**Fixed 2026-11-16 by the owner. Nothing has run.** The bounds and the five open points are decided (end of this section). The values go into the configs of the round with its run kind, and only then the round runs. From here on nothing is changed without a written decision.

Systems, the same size, input resolution and tracker settings for S1 and S2:

- **S0:** Soccana with the Ultralytics ByteTrack, the chain of `a2_team_colour`.
- **S1:** RF-DETR Medium with the COCO weights and the standalone ByteTrack (`l1_rfdetr_medium`). It knows a person and a sports ball, no goalkeeper and no referee.
- **S2:** the same with the weights fine-tuned in PR 5.

Set 1, the three test matches of the footage with the corrected labels. Detector only, frame by frame, no tracker:

| Question | Metric |
|---|---|
| Does it find people? | AP50 on `person` (player, goalkeeper and referee merged), all three systems. **Judged.** AP50:95 next to it, reported only: the test labels are corrections of Soccana boxes and sit near its box edges |
| Does it tell them apart? | AP50 per class: player, goalkeeper, referee. S2 has all three; S0 has player and referee, its player boxes scored against player and goalkeeper together; S1 has none of them, "n/a". Reported |
| Are the players found at the threshold the pipeline runs on? | Player recall: ground-truth player and goalkeeper boxes taken by a person-type box of the system at IoU 0.5, at the operating threshold. **Judged.** Precision on `person` at the same threshold, reported |
| Is the ball found, and at which size? | Ball recall at the operating threshold by the longer side of the ground-truth box: under 8, 8 to 11, 12 to 19, 20 px and over. A ball counts as found when a ball box has its centre within one ball diameter of its centre. Over all sizes: **judged.** Per bin, and by IoU 0.5 in place of the centre rule, reported. AP50 of the ball, reported |

- AP as COCO defines it (101 recall levels), from own code (`bfcv/eval/detection.py`), which agrees with pycocotools on random boxes at all ten IoU levels to 1e-9.
- Operating thresholds: S0 runs at the pipeline's 0.25 for players and for the ball. For S1 and S2 the two thresholds are the ones with the best F1 on the val match, fixed before the test matches are run (owner, 2026-11-16).
- Ignore regions (owner, 2026-11-16): the frames of valid and test carry coarse `ignore` boxes over the bench and the crowd. A box of a system that matches no labelled box and lies in such a region is left out, neither true nor false; this holds for every class and every line of set 1, and for the F1 the thresholds are chosen by. A box that matches a labelled box counts wherever it lies, and a labelled box nobody finds stays a miss. "Lies in" means at least half of the box's own area inside one region (`Ignore.min_share` 0.5: set while building, the owner confirms it before the run). Train has no regions, so the validation mAP the training run reports, and the checkpoint is chosen by, does not know them.
- The ball is detected on the full frame, the same for all three. On tiles (640 px, the corner stage of the pipeline) as a second line, reported.
- Pooled over the three matches, and per match; the snow match stands on its own line in every table.

Set 2, the 33-clip SoccerNet cohort: `bfcv run` and `bfcv eval` for `a2_team_colour` (S0), `l1_rfdetr_medium` (S1; at 1120 px as `l1_rfdetr_medium_1120` since the 1120 px run was taken on 2026-11-23) and the same config on the fine-tuned weights (S2, `l1_rfdetr_medium_a6`, class map `{0: 0, 1: 0, 2: 2, 3: 1}`; written as `{1: 0, 2: 0, 3: 2, 4: 1}` until 2026-11-22, a wrong reading of the package's ids, see PR 5, corrected before any run). The existing six checks, nothing new.

Pass rule, S2 against S0. Met only if every line is met; S1 is reported and not judged. The bounds are the proposed ones, confirmed by the owner on 2026-11-16:

| Set | Line | Bound |
|---|---|---|
| 1 | Player recall, pooled | not more than 1.0 point under S0 |
| 1 | AP50 on `person`, pooled | not more than 1.0 point under S0 |
| 1 | Ball recall over all sizes, pooled | not more than 3.0 points under S0 |
| 2 | Clip MAE, each pitch control metric | not more than 0.02 over S0 |
| 2 | `pc_in_box` bias, absolute | not more than 0.02 over S0 |
| 2 | Clips with an autonomous ball | not more than 2 fewer than S0 |

Reported and not judged in set 2: Spearman, the ranking sets and the GT substitution (31 clips; H1g found differences of that size within chance).

Fixed before the test matches are run, in this order: the training resolution, the checkpoint (best validation mAP of the run), the two operating thresholds (val match). The test matches run once.

One machine, one thread count, one commit (owner decision of 2026-11-21, Step 0): every system of the round, in both sets, runs on the same machine, at the fixed `num_threads` of `a6_r2` (8), from one commit. Machine and thread count are on the card of each system's boxes and in the results table. `bfcv eval a6_r2` refuses boxes made under another card (machine and thread count are part of it), cards from more than one commit, and a set-2 results table whose commit, machine or thread count differs from the boxes of set 1. A table from before the columns existed is refused too. The set-2 configs `a2_team_colour` and `l1_rfdetr_medium` pin the same 8.

Stated before the run:

- Set 1 is home ground for S2 (same competitions and broadcast style, other matches) and foreign for S0; set 2 is the reverse, since Soccana has SoccerNet among its training sources. Neither set alone says which detector is better.
- The pre-label bias, towards S0, on anything stricter than IoU 0.5.
- No snow in train; the snow match is a shift test for S2 as much as for S0.
- Teams recur between train and test (4 followed players); the split table shows where.
- People off the pitch are unlabelled. The ignore regions keep a detector that finds coaches and substitutes from losing precision for it, as far as the regions reach: they are coarse, one or two per frame, and a person outside them still counts as a false box. Without them S0 and S1 would have paid for those people and S2, trained on labels that leave them out, would not.
- Set 2 is measured on SoccerNet frames and describes the research pipeline, not a product.
- Three test matches: a difference of a point or two between systems is inside what three matches can give. The per-match lines are there to show it.

Decided by the owner on 2026-11-16, the five points that were open:

1. The six bounds: as proposed ("3 passt auch so").
2. The ball match rule: one diameter. The owner's answer was to the proposal as a whole; one diameter is what it said.
3. `ignore` regions: yes, on valid and on test (asked on its own, since the proposal held only the question). It adds one or two boxes on 800 frames to the correction.
4. The ball is judged on the full frame; the tile line is reported. Read from the same answer as point 2.
5. The operating thresholds of S1 and S2: best F1 on the val match.

Built so far (2026-11-16): the metric functions in `src/bfcv/eval/detection.py` with tests, among them the ignore rule (`Ignore`, in `average_precision`, `count_matches` and `ball_counts`) and the counts of the ball by the centre rule, which the F1 of the ball threshold needs. The run kind, its config `a6_r2` and the met or not met printout are built (PR 6 above).

Set while building the run kind, on 2026-11-16. None of it was among the five points; each is in `configs/a6_r2.yaml` and the owner confirms or changes it before the run. **Confirmed unchanged by the owner on 2026-11-22:**

- `ignore_min_share` 0.5: the share of a box inside one region from which the box is left out.
- `score_floor` 0.01: no system keeps a box under it, so every AP misses the part of the curve below. The same for all three.
- The grid of thresholds tried on the val match: 0.05 to 0.95 in steps of 0.01; of several with the same F1 the lowest. The F1 of the person threshold is on `person` at IoU 0.5, the F1 of the ball threshold by the centre rule; both with the ignore rule.
- The tile line of the ball gets its own threshold by the same rule (0.25 for S0).
- Val and test are predicted in one run. The thresholds are a function of the val boxes alone and no value is set by hand, so nothing of the test split can reach them; "fixed before the test matches are run" is kept by the rule, not by the order of two runs.
- S0's boxes are made with the pipeline's predict settings (1280 px, test-time augmentation and class-agnostic NMS for the person line) from the score floor up, then cut at 0.25.
- Per class: S2 has an AP50 for player, goalkeeper and referee. Every system with a player class also has one for its player and goalkeeper boxes against players and goalkeepers together, which is the line S0 and S2 share. S1 has none.
- Set 2 is judged from the results tables of the three pipeline evals, named in `set2.results` once they exist. Until then the eval prints set 1 and "round: open".

Not set, and needed before the run: the three checksums (dataset, both checkpoints), the training resolution, `agnostic_nms_iou` of S2 (one person can come back as a player and as a goalkeeper; the value belongs to the S2 pipeline config as well), and that pipeline config itself. Since 2026-11-22: the dataset checksum is pinned, `agnostic_nms_iou` is 0.7 (owner), and the pipeline config is `l1_rfdetr_medium_a6`. Since 2026-11-23: the S2 checksum and the resolution, 1120 px, are pinned, S1 runs at 1120 px too (`a6_r2`, and `l1_rfdetr_medium_1120` for set 2); the S1 checksum was pinned 2026-11-16. Everything the round needs is set.

## H1: Held-out test on the labelled GSR clips (2026-10-12)

Goal: every number so far comes from the 33 set-piece clips the pipeline was developed on. The dataset has 164 labelled clips. Measure detection, position error, calibration and team assignment on all 164 and report the 33 and the other 131 apart. Definitions, expectation and limits below were written before any run on the 131.

Clips, counted on the SSD on 2026-10-12 (200 GSR clips, 164 with labels: train 57, valid 58, test 49; challenge 36 without):

- **Standard, 33:** Corner 17, Direct free-kick 16. The cohort of A1 to A5.
- **Held-out, 131:** Clearance 18, Shots off target 17, Foul 16, Kick-off 15, Shots on target 15, Goal 15, Yellow card 14, Offside 12, Substitution 8, Penalty 1. Never run, looked at or tuned on.
- Four clips have no ground-truth player in frames 1 to 31: SNGS-125 (Corner), SNGS-077 (Foul), SNGS-190 (Shots off target), SNGS-194 (Clearance). They are run and count in the calibration valid rate only. 17 more clips have ground truth in 12 to 30 of the 31 frames; they count with the frames they have.

Run, config `h1_heldout`:

- `a2_attack_fallback`, value for value, with two changes: a `heldout` section names the ten other action classes next to `cohort.actions` (the standard group), and the homographies come from the config's own live TVCalib run (`outputs/h1_heldout/homographies.parquet`, settings of `a5_roundtrip`: frames 1 to 31, 2000 steps, CPU). Nothing is written under `data/`.
- All 164 clips are calibrated live, the 33 too, so both groups are on the same calibration path (live TVCalib is not bit-identical to the cache, see A5 part 1). The stored `a2_attack_fallback` run on the cache stands next to it as the reference for the 33.
- Window: frames 1 to 31, as the cohort. The tracker runs over 250 frames (`windows.fitting_window`), but `run_clip` keeps a frame for the rows and for the team clusters only if it has a valid homography, and calibration covers frames 1 to 31. So the team clusters are fitted on at most 31 frames, not 250; that is also what the cohort got, since the cache holds frames 1 to 31 only (the config comment "frames tracked and used to fit team clusters" names the upper bound). For the held-out clips these are simply the first frames of the clip, open play or a stoppage, not a dead ball.
- One clip at a time, calibration then pipeline: `bfcv run h1_heldout` calls `run_clip` per clip and writes the clip's tables to `outputs/h1_heldout/parts/<clip_id>/`; a finished clip is not run again, and the cohort tables are put together at the end as `run_pipeline` builds them (`run_pipeline` itself is untouched). The seeds are set before every clip, not once per run, so a resumed run gives what an unbroken one gives. A clip that fails is reported and retried on the next start; tables are written only when every clip is through.
- A ball stage exists only for Corner and Direct free-kick. The 131 run without one: players, teams and positions, no resting ball, no pitch control. Pitch control error is not part of this round.

Ground truth: built from the label files into `outputs/h1_heldout/gt_detections.parquet`, players and goalkeepers, position `bbox_pitch` bottom middle moved to the corner origin, rows on the pitch only, team `left` or `right`. Checked on 2026-10-12 against `data/reference/detections_gt_full.parquet`: the same rule gives its 18539 rows on the 32 clips with exactly the same positions and sides (the 136 label rows it lacks are off the pitch). The build repeats this check with exact equality before anything is scored.

Correction, 2026-10-13, after the run and before any score was computed: the build's check stopped the first eval. "On the pitch only" gave 18112 rows on the 32 clips, 427 fewer than the reference. The check of 2026-10-12 had compared positions and sides without applying the pitch filter and read the 136 missing rows as "off the pitch". The thesis table keeps players up to 2 m outside the lines (the 427 rows; the 136 are further out). The rule is now `heldout.gt_margin_m: 2.0`, with which the built table equals the reference row for row, and the GT table is written only once it does. No metric, threshold or pipeline output changed.

Metrics, each for standard and held-out, pooled over the rows of the group and as the median and the worst tenth (p10 or p90) over clips; by action class and by split as a second table:

| Question | Metric |
|---|---|
| Are the players found? | GT players matched: GT rows with a pipeline player within `match_gate_m` (5 m, Hungarian per frame, `match_players`) over GT rows in frames that have pipeline players. The same over all GT rows of frames 1 to 31, so a frame lost to calibration counts as missed |
| Is what it finds real? | Pipeline players matched: matched pipeline player rows over all of them (referees left out). Unmatched rows are false detections, players the labels lack, or players projected more than 5 m off |
| Where does it put them? | Position error: distance of the matched pairs in metres, median and p90 |
| Does calibration work? | Valid rate: frames with a usable homography over 31 per clip, all 164 clips; clips with no valid frame are listed. Calibration error: the bottom middle of every GT box projected through the pipeline homography against its GT pitch position, median and p90 in metres. This leaves the detector out |
| Are the teams split right? | Team purity per clip: over matched players with a GT side, each pipeline cluster counts for its majority side; correct rows over all rows. 0.5 is chance. A clip counts only with at least 100 matched player rows that have a GT side (`heldout.purity_min_matched`; a full clip has 400 to 600); clips below it are reported as excluded. Median over clips and the number of clips under 0.7 |

Expectation, written before the run. Not a pass rule, no decision hangs on it; the numbers are reported whatever they are:

- Standard on live TVCalib lands where the cache has it: GT players matched 97.5%, pipeline players matched 85.5%, position error median 0.77 m (`a2_attack_fallback`), team purity median 0.86 (31 clips), all frames valid.
- Held-out is expected a little worse. It counts as "holds" with GT players matched at 95% or more, position error median at 1.0 m or less, valid frames at 95% or more, calibration error median at 1.0 m or less and team purity median at 0.80 or more. All pooled over the group except purity; "GT players matched" is the first of the two rates, over frames that have pipeline players, the one the 97.5% is.
- And relative to the 33 on the same calibration path (the standard group of this run, not the cached reference): GT players matched at most 3 points lower, position error median at most 0.2 m higher.
- The seven lines are in `configs/h1_heldout.yaml` (`heldout.expect`) and `bfcv eval h1_heldout` prints each as met or not met.
- Calibration is the stage expected to give first: set pieces show the penalty area with many lines, open play in midfield shows few. Kick-off (15 clips, centre circle and halfway line only) is the border case and is looked at on its own.

Limits, known before the run:

- Same broadcasts, same cameras, same pitches as the 33. This is a test of "not tuned on these clips", not of other footage; the domain-shift test of A5 stays open.
- Held-out for this pipeline's choices (A1 to A5), not for the weights: Soccana and the TVCalib line segmenter were trained on SoccerNet data that may contain these clips. The table by split is the only handle on that.
- Unmatched pipeline players mix false detections with players the labels do not have, so "pipeline players matched" is a lower bound on precision.
- Expected run time about 8 hours on CPU (calibration 164 times 91 s, pipeline 164 times about 1.3 min), started with `caffeinate -i`.

- [x] Definition and expectation in this doc and in `configs/h1_heldout.yaml` before the run (2026-10-12)
- [x] `bfcv run h1_heldout`: all labelled clips, live calibration per clip, unchanged pipeline, per-clip parts (`bfcv.heldout`, `cli._run_heldout`)
- [x] `bfcv eval h1_heldout`: ground truth from the labels, the five metrics, per group, class and split (`bfcv.eval.heldout`, `cli._eval_heldout`); results in `outputs/eval/`, per-clip numbers in `outputs/h1_heldout/clips.parquet`
- [x] Night run, numbers and what they mean written back here, "not met" included (2026-10-13, below)

### Result (run 2026-10-12 19:43 to 2026-10-13 02:20, eval on commit `5124f75`)

All 164 clips ran, none failed, none skipped; 6 h 37 min on CPU, 2.4 minutes per clip. `outputs/eval/h1_heldout__5124f7508eaa.parquet`, per clip `outputs/h1_heldout/clips.parquet`.

| | Standard, cached (`a2_attack_fallback`) | Standard, live | Held-out, live |
|---|---|---|---|
| Clips, with GT in frames 1 to 31 | 33, 32 | 33, 32 | 131, 128 |
| GT players matched | 97.5% | 97.6% | 95.7% |
| GT players matched, over all GT rows | 97.5% | 97.6% | 95.6% |
| Pipeline players matched | 85.5% | 85.5% | 90.5% |
| Position error, median, p90 | 0.77 m, 1.72 m | 0.78 m, 1.72 m | 0.83 m, 2.07 m |
| Frames with a usable homography | 100% | 100% | 100% |
| Calibration error, median, p90 | 0.56 m, 1.21 m | 0.58 m, 1.22 m | 0.68 m, 1.93 m |
| Team purity, median over clips | 0.87 | 0.88 | 0.93 |
| Clips in purity, excluded, under 0.7 | 32, 0, 3 | 32, 0, 3 | 125, 3, 16 |
| Per clip, median and worst tenth: GT matched | 99.1%, 92.8% | 99.1%, 92.8% | 98.4%, 92.3% |
| Per clip: position error median | 0.76 m, 1.18 m | 0.77 m, 1.21 m | 0.81 m, 1.66 m |
| Per clip: calibration error median | 0.55 m, 0.95 m | 0.57 m, 0.97 m | 0.66 m, 1.67 m |
| Per clip: purity | 0.87, 0.72 | 0.88, 0.72 | 0.93, 0.67 |

Expectation, all seven lines met: GT players matched 95.7% (95% or more), position error median 0.83 m (1.0 m or less), valid frames 100% (95% or more), calibration error median 0.68 m (1.0 m or less), purity median 0.93 (0.80 or more); against the 33 on the same path 1.9 points behind (3 allowed) and 0.04 m behind (0.2 m allowed).

By action class (held-out classes and the two standard ones) and by split:

| | Clips | GT matched | Pipeline matched | Position error median | Calibration error median, p90 | Purity median | Purity under 0.7 |
|---|---|---|---|---|---|---|---|
| Corner | 17 | 96.5% | 84.4% | 0.86 m | 0.60 m, 1.26 m | 0.87 | 3 |
| Direct free-kick | 16 | 98.7% | 86.6% | 0.71 m | 0.57 m, 1.18 m | 0.89 | 0 |
| Clearance | 18 | 96.7% | 83.6% | 0.83 m | 0.69 m, 2.97 m | 0.88 | 3 |
| Shots off target | 17 | 95.8% | 88.3% | 0.97 m | 0.81 m, 2.81 m | 0.95 | 0 |
| Foul | 16 | 94.0% | 84.7% | 0.80 m | 0.67 m, 2.06 m | 0.95 | 1 |
| Kick-off | 15 | 96.6% | 94.9% | 0.91 m | 0.70 m, 1.89 m | 0.95 | 1 |
| Shots on target | 15 | 96.9% | 93.8% | 0.69 m | 0.58 m, 1.20 m | 0.92 | 4 |
| Goal | 15 | 96.5% | 95.2% | 0.95 m | 0.74 m, 1.94 m | 0.92 | 2 |
| Yellow card | 14 | 93.1% | 91.0% | 0.74 m | 0.58 m, 2.05 m | 0.90 | 2 |
| Offside | 12 | 92.9% | 92.0% | 0.89 m | 0.77 m, 2.04 m | 0.90 | 2 |
| Substitution | 8 | 99.0% | 90.4% | 0.60 m | 0.57 m, 1.32 m | 0.97 | 1 |
| Penalty | 1 | 97.3% | 96.2% | 1.27 m | 0.93 m, 1.41 m | 0.80 | 0 |
| train | 57 | 97.8% | 89.5% | 0.90 m | 0.71 m, 1.72 m | 0.90 | 7 |
| valid | 58 | 95.6% | 91.9% | 0.78 m | 0.64 m, 1.89 m | 0.89 | 7 |
| test | 49 | 94.6% | 85.2% | 0.76 m | 0.60 m, 1.47 m | 0.93 | 5 |

- **The pipeline holds on clips it was not tuned on.** Detection, positions and teams of the 131 are within a few points and centimetres of the 33; the typical clip is the same. The numbers of A1 to A5 are not an artefact of tuning on 33 clips.
- **Live TVCalib equals the cache on the 33** for these metrics (97.6% against 97.5%, 0.78 m against 0.77 m, purity 0.88 against 0.87), so the comparison of the two groups does not hang on the calibration path.
- **The valid rate measured nothing.** TVCalib returns a finite matrix for every one of the 5084 frames, also when it is wrong, so "valid" is 100% in both groups and the 95% line was met without saying anything. The calibration error is the measure that works, and it shows the difference: the median is close (0.68 m against 0.58 m), the tail is not (p90 1.93 m against 1.22 m; worst tenth of clips 1.67 m against 0.97 m). 8 of the 131 held-out clips have a calibration error median over 2 m, none of the 33. Three are plain failures: SNGS-143 (Offside, 74 m, 3% of GT players matched), SNGS-138 (Foul, 14.9 m, 46%), SNGS-089 (Yellow card, 8.7 m, 51%). The others are Clearance (051, 147, 098, 024) and one Shots off target (028), 2 to 4 m off. The pipeline has no way to notice any of them; `loss_ndc_total` is the candidate signal and was not looked at here.
- **Calibration gives first, as expected, but not where expected.** Kick-off, the named border case, is ordinary (calibration error 0.70 m, GT matched 96.6%, purity 0.95; three of its clips are at 1.7 m). The weak classes are Clearance and Shots off target in the tail (p90 2.97 m and 2.81 m) and Foul, Yellow card and Offside in detection (93 to 94% matched), the latter driven by the three failed clips.
- **Team assignment is not worse on the held-out clips,** it is better in the median (0.93 against 0.88; set pieces crowd the box). The share of clips it gets wrong is about the same: 16 of 125 under 0.7 (13%) against 3 of 32 (9%), down to 0.54. Three clips are excluded for fewer than 100 matched rows: SNGS-137 (31 rows, one labelled player), SNGS-143 (11, the failed calibration), SNGS-147 (62).
- **Pipeline players matched is higher on the held-out clips** (90.5% against 85.5%). Not followed up; unmatched rows mix false detections with people the labels lack, and set pieces may simply have more of both.
- **By split nothing stands out.** Test has the lowest match rate (94.6%) and holds two of the three failed clips; train, which the weights are most likely to have seen, is not ahead on position or purity. The table cannot settle what the weights saw.
- Limits as stated before the run: same broadcasts, no pitch control on the 131, and 4 clips without GT in the window. One correction to the GT rule was needed before scoring (above, "Correction").
- Open, not started: a check that flags a wrong homography (the three failures are found by GT only), and the team diagnosis on the 19 clips under 0.7 across both groups.


### H1b: can the TVCalib loss flag a wrong homography? (2026-10-13)

H1 found that TVCalib returns a matrix for every frame and that a few are far off, which only ground truth shows. TVCalib also returns its own fit loss per frame (`loss_ndc_total`, in the homography table, unused by the pipeline so far). Question: does that loss tell the wrong homographies from the right ones, so the pipeline could drop them without ground truth? A diagnosis on the tables of the H1 run, no new run, no pipeline change. Written before the loss was set against the error; only its overall spread is known (median 0.0115, maximum 0.75 over the 5084 frames).

- Unit: a frame of the H1 run with at least 4 GT boxes (the minimum a homography fit needs). Its calibration error is the median over its GT boxes of the H1 calibration error.
- A frame is **wrong** with a calibration error over 2 m (the line used in the H1 result) and **failed** over 5 m (the match gate: beyond it no player is matched).
- Score: the loss as a detector of wrong frames. ROC AUC, and the share of wrong and of failed frames caught at the loss threshold that drops 1% of the frames that are not wrong.
- The threshold is chosen on the clips of train and valid and scored on the clips of test, so it is not picked on the frames it is judged on. The same numbers on all 164 clips are reported next to it. Test holds 3 of the 8 clips H1 named, valid 4, train 1: few clips, so per-clip counts are given too (a clip counts as caught when at least half of its wrong frames are).
- Read as **separates** if, on test with the threshold from train and valid, at least 80% of the wrong frames and every failed frame are caught while at most 1% of the other frames are dropped. Otherwise **does not separate**, and the loss is not built into the pipeline.
- Whatever the result: a threshold in the pipeline is a new config and its own plan step, not part of this diagnosis. Other signals (a homography that jumps between neighbouring frames, players projected outside the pitch) are not looked at here.

- [x] Definition in this doc before the loss is set against the error (2026-10-13, commit `fa9edc3`)
- [x] Diagnosis and result written back here (2026-10-13)

Result. 4887 frames of 158 clips have at least 4 GT boxes; 293 are wrong (over 2 m, in 28 clips), 96 of them failed (over 5 m, in 9 clips). Frame table: `outputs/h1_heldout/h1b_frames.parquet`.

| Threshold from, scored on | Threshold | Frames, wrong, failed | AUC wrong, failed | Other frames dropped | Wrong caught | Failed caught | Clips with wrong frames, caught |
|---|---|---|---|---|---|---|---|
| train and valid, test | 0.0246 | 1364, 76, 71 | 0.99, 1.00 | 0.8% | 94.7% | 100% | 7, 5 |
| train and valid, train and valid | 0.0246 | 3523, 217, 25 | 0.56, 0.84 | 1.0% | 5.1% | 24.0% | 21, 4 |
| all, all | 0.0236 | 4887, 293, 96 | 0.67, 0.96 | 1.0% | 28.3% | 80.2% | 28, 9 |

- **By the rule as written: separates.** On test, with the threshold from train and valid, 94.7% of the wrong frames and every failed frame are caught and 0.8% of the other frames dropped.
- **The rule was badly chosen, and the other two rows say what is true.** Almost all wrong frames of test are gross failures (71 of 76 over 5 m), and those the loss finds. On train and valid most wrong frames are 2 to 4 m off, and there the loss is blind: 5% caught, AUC 0.56. Over all clips the loss catches 28% of the wrong frames and 80% of the failed ones. The split decided the verdict, not the signal.
- **What the loss does: it finds a fit that did not converge.** Failed frames have a median loss of 0.25 against 0.011 for the rest; SNGS-143, 138, 146, 191, 133 and 115 are caught on every failed frame.
- **What it does not: a fit that converged to the wrong place.** SNGS-089 is 15 m off on 18 frames with a loss of 0.014, an ordinary value; 17 of the 19 failed frames the threshold misses are this clip. Not a mirrored pitch: no flip along the length, the width or both brings any of the 96 failed frames under 2 m.
- **Nor a moderately wrong one.** The 197 frames between 2 and 5 m off have a median loss of 0.0115, the same as correct frames; 6 are caught. These are the Clearance and Shots off target clips of the H1 tail (098, 024, 051, 028, 155, 091) and they are whole clips, 12 to 31 frames each, not single frames.
- On the 33 standard clips the threshold drops 2 of 992 frames, so it would not move the cohort numbers.
- Correlation of loss and error over all frames: Spearman 0.12. The loss is not a measure of calibration quality; it is an alarm for one kind of failure.
- H1 named 8 clips by their median error. Per frame there are more: 28 clips have at least one frame over 2 m, 9 at least one over 5 m (SNGS-146, 191, 133 and 115 fail on some frames only).

What follows from it, not decided: a loss threshold near 0.024 would be a cheap guard that takes out the collapsed fits (77 of 96 failed frames, at 1% of good frames lost) and leaves the two other kinds, SNGS-089 and the 2 to 4 m clips, untouched. Those need a signal that looks at the scene instead of the fit, as listed above. Building the guard is a new config and its own step.

### H1c: loss guard, a TVCalib loss threshold in the pipeline (2026-10-13)

H1b showed that `loss_ndc_total` finds a fit that did not converge and nothing else. This step builds that as a guard and measures what it does to the pipeline's output. Written before the guard was run; the frame counts below are arithmetic on the H1 tables, not results.

Definition:

- A frame whose `loss_ndc_total` is over the threshold has no usable homography: `TVCalibCache` marks it `valid=False`, exactly as a non-finite matrix. `run_clip` is not changed; it already leaves such a frame out of the rows and of the team fit, and skips a clip with no frame left.
- Off by default. A config turns it on with `calibration_guard.max_loss_ndc`; without the key nothing changes, so `thesis_baseline` and every config on the golden cache give what they gave.
- Threshold 0.0236, the value of H1b over all 164 clips (99th percentile of the loss of frames under 2 m). **It was picked on the frames it is now judged on.** The value from train and valid alone was 0.0246. No held-out clips are left to pick it on, so the numbers below say what the guard does on these clips, not what the threshold would do on other footage.
- Config `h1c_loss_guard`: `h1_heldout`, value for value, plus the guard. It reads the homographies of the H1 run (`outputs/h1_heldout/homographies.parquet`), no new calibration, and writes its own tables under `outputs/h1c_loss_guard/`.

Known before the run, from the H1 homography table and the H1b frame table:

- 209 of 5084 frames are over the threshold: 207 of 4061 held-out (5.1%), 2 of 1023 standard (SNGS-079 and SNGS-199, one frame each). 26 clips lose at least one frame, 138 lose none.
- Two clips lose all 31 frames and are skipped: SNGS-143 (the 74 m failure) and SNGS-147 (Clearance, 3.5 m). Five more keep fewer than 15: SNGS-190 (4), SNGS-074 (6), SNGS-077 (9), SNGS-138 (12), SNGS-146 (13).
- Of the 209, 129 are frames with at least 4 GT boxes: 77 failed (over 5 m), 6 wrong (2 to 5 m), 46 not wrong. The other 80 have too few GT boxes to judge (SNGS-190 and SNGS-077 have no GT at all).
- 19 failed frames stay, 17 of them SNGS-089. The 2 to 4 m clips stay. The guard is not expected to touch either.
- So the valid rate of the held-out group becomes 94.9%, and the H1 line "95% or more" reads not met. The seven H1 lines stay in the config unchanged and are printed, not judged here.
- Positions of the frames that stay cannot change: the tracker sees every frame as before and each frame is projected with its own matrix. What can change is the team fit of the 26 clips (fewer frames) and, on the two standard clips, the ball and pitch control. That is what the run adds to the arithmetic.

Run: the 138 clips that lose no frame give bit-identical tables (same frames, per-clip seeds), so their parts are copied from `outputs/h1_heldout/parts/` and the 26 others are run. Three of the 138, one per split, are run as well and compared to their H1 part with exact equality; if one differs, all 164 are run.

Eval, `bfcv eval h1c_loss_guard`: the H1 metrics on the guarded run, next to H1, plus three numbers for the guard itself. A frame's calibration error is taken through the unguarded matrix (H1b: median over its GT boxes, at least 4 boxes; failed over 5 m, wrong over 2 m).

- **Bad rows out:** pipeline player rows in failed frames, in H1 and in this run.
- **Price:** GT players matched over all GT rows (a dropped frame counts as missed), both groups.
- **Frames dropped** by kind: failed, wrong, not wrong, not judged.

Pass rule, fixed before the run. The guard is **worth keeping** if both hold:

1. At least 75% of the pipeline player rows in failed frames are gone.
2. GT players matched over all GT rows falls by at most 1.5 points on the held-out group (95.6% in H1) and by at most 0.3 points on the standard group (97.6%).

Reported without a rule: position error median and p90, calibration error median and p90 (the p90 of 1.93 m is expected lower, the median unchanged), pipeline players matched, team purity median and clips under 0.7, and per clip the purity of the 26 before and after (too few clips for a rule; the clips with 4 to 13 frames are the ones to look at). All of it for all clips; no split rule, after H1b.

What follows: if worth keeping, the guard is the setting for configs on live TVCalib from here on (video files, A5). If not, the config stays as a measured variant. Neither moves the cohort configs on the golden cache. A minimum number of frames per clip and a second signal from the scene are not part of this step.

- [x] Definition and pass rule in this doc before the run (2026-10-13, approved by the analyst the same day)
- [x] `calibration_guard.max_loss_ndc` in `TVCalibCache` and `PipelineConfig`, off by default; goldens unchanged
- [x] `configs/h1c_loss_guard.yaml`, run on the 26 clips plus 3 checks
- [x] Guard numbers in `bfcv eval` (`eval.heldout.guard_frames`, `guard_rows`), results written back here (2026-10-13, below)

Result (run and eval 2026-10-13, commit `18b0e35`). `outputs/eval/h1c_loss_guard__18b0e35bb243.parquet`, per frame `outputs/h1c_loss_guard/guard_frames.parquet`, per clip `outputs/h1c_loss_guard/clips.parquet`. The three check clips (SNGS-021, SNGS-060, SNGS-116 with its ball and pitch control tables) equal their H1 parts exactly, so the 135 copied parts stand. The eval's frame table reproduces H1b: 4887 judged frames, 293 over 2 m, 96 failed.

**By the rule: not worth keeping.** Two of the three lines are not met.

| Pass rule line | Rule | Measured | |
|---|---|---|---|
| Pipeline player rows in failed frames gone, all clips | at least 75% | 63.2% (1009 to 371) | not met |
| GT matched over all GT rows, held-out | at most 1.5 points lower | 1.9 points (95.6% to 93.7%) | not met |
| GT matched over all GT rows, standard | at most 0.3 points lower | 0.2 points (97.6% to 97.4%) | met |

| | Held-out, H1 | Held-out, guard | Standard, H1 | Standard, guard |
|---|---|---|---|---|
| Frames with a usable homography | 100% | 94.9% | 100% | 99.8% |
| Clips without rows | 0 | 2 | 0 | 0 |
| GT players matched (frames with pipeline players) | 95.7% | 96.9% | 97.6% | 97.6% |
| GT players matched, over all GT rows | 95.6% | 93.7% | 97.6% | 97.4% |
| Pipeline players matched | 90.5% | 92.8% | 85.5% | 85.5% |
| Position error, median, p90 | 0.83 m, 2.07 m | 0.83 m, 2.05 m | 0.78 m, 1.72 m | 0.78 m, 1.72 m |
| Calibration error, median, p90 | 0.68 m, 1.93 m | 0.67 m, 1.78 m | 0.58 m, 1.22 m | 0.58 m, 1.22 m |
| Per clip, worst tenth: calibration error median | 1.67 m | 1.39 m | 0.97 m | 0.97 m |
| Team purity, median over clips | 0.93 | 0.92 | 0.88 | 0.88 |
| Clips in purity, excluded, under 0.7 | 125, 3, 16 | 125, 3, 16 | 32, 0, 3 | 32, 0, 4 |

Frames dropped, as counted before the run: 209 (77 failed, 6 wrong, 46 not wrong, 80 not judged); 19 failed frames stay.

- **The frames went as predicted, the rows did not follow them.** 80% of the failed frames are dropped but only 63% of the player rows in them. A collapsed fit throws most players off the pitch, so its frames carry few rows (SNGS-143: 135 rows in 31 frames). SNGS-089, the fit that converged to the wrong place, keeps a full set of players per frame: 354 of the 371 bad rows left are this one clip. The 75% line was set from the frame count and did not take that into account.
- **The price is one clip.** Of the 1058 matched GT rows the held-out group loses, 499 are SNGS-074 (Clearance): 25 of its 31 frames are over the threshold and every one of them is correct (calibration error median 0.45 m). Without that clip the drop is 1.0 points and the line would hold; with it the guard throws away a good clip to remove bad ones. H1b counted these 25 among the "1% of good frames lost" without saying that they sit in one clip.
- **What it does take out.** SNGS-143 is gone entirely (was 74 m off, 3% matched). SNGS-138 falls from 14.9 m to 0.56 m calibration error on the 12 frames left, and its purity rises from 0.59 to 0.69. SNGS-146, 191 and 115 lose their failed frames. The tail of the calibration error moves (p90 1.93 m to 1.78 m, worst tenth of clips 1.67 m to 1.39 m), the median does not.
- **What it does not,** as stated before: SNGS-089 (8.5 m) and the 2 to 4 m clips are where they were. SNGS-147 (3.5 m off) is dropped whole, but on 31 frames without enough GT boxes to judge.
- **Not judged:** 80 dropped frames in SNGS-147, 190 and 077. SNGS-190 and 077 keep 4 and 9 frames and have no ground truth, so nothing here says whether their rows got better.
- **Team fit, few frames.** No clip with few frames left got worse: SNGS-074 on 6 frames has purity 0.98 (0.94 before), SNGS-138 on 12 has 0.69 (0.59), SNGS-146 on 13 has 0.94 (0.94). The moves are elsewhere and both ways, on clips that lost a single frame: SNGS-022 0.95 to 0.87, SNGS-051 0.95 to 0.89, SNGS-165 0.78 to 0.86, SNGS-081 0.80 to 0.87. One frame out of 31 changes the clusters by up to 0.08; that is the noise of the team fit, not an effect of the guard.
- **Standard group.** Two frames dropped. SNGS-199 is unchanged apart from the frame. SNGS-079 loses one frame and its purity goes from 0.77 to 0.69 (the fourth clip under 0.7), its attacker and defender counts move by up to 3 and `pc_in_box` by up to 0.024 on the frames that stay. Ball positions are identical for all 33.
- The 138 clips without a dropped frame have the same per-clip numbers as in H1.

What follows, by the rule fixed before the run: the guard is not made the setting for live TVCalib configs. `h1c_loss_guard` stays as a measured variant and `calibration_guard.max_loss_ndc` stays in the code, off by default. Not decided and not tried here: why SNGS-074 has a high loss on a correct fit (not looked at), and the second signal from the scene named in H1b, which SNGS-089 needs in any case.

### H1d: can a signal from the scene flag a wrong homography? (2026-10-13)

H1c closed with two things the loss cannot do: it drops SNGS-074, a correct clip, and it does not see SNGS-089, a fit that converged to the wrong place. H1b named signals that look at the scene instead of the fit. This is the diagnosis of those, on the tables of the H1 run: no new run, no pipeline change, no code in the package. Written before any of the signals was computed.

Frames, error and kinds as in H1b and H1c (`outputs/h1c_loss_guard/guard_frames.parquet`): 4887 judged frames, 293 wrong (over 2 m), 96 of them failed (over 5 m). Signals, one value per frame, all without ground truth, each oriented so that higher is more suspicious:

- **Jump.** Nine image points (a 3 by 3 grid at 25%, 50% and 75% of the width and 60%, 75% and 90% of the height, the part of a broadcast frame that shows grass) are projected to the pitch through the homography of the frame and of its neighbour. The jump to a neighbour is the median distance over the nine points in metres; the frame's value is the larger of its jumps to the previous and the next frame. A camera moves little in 1/25 s.
- **Scale.** The distance in metres between the projections of the two image points at 25% and 75% of the width, 60% of the height: how much pitch half the frame width shows. The signal is the absolute log ratio to the median of that distance over all 5084 frames. A fit in the wrong place often has the wrong zoom.
- **Rows.** The pipeline player rows of the frame over the largest such count of any frame of the clip, as one minus that share. A bad fit throws players off the pitch (H1c).
- The loss (`loss_ndc_total`) stands next to them as the reference.

Score per signal, as H1b: ROC AUC for wrong and for failed frames, and what is caught at the threshold that drops 1% of the frames that are not wrong. All clips, no split rule (H1b); the threshold is picked on the frames it is judged on. Reported with it: how many of the 19 failed frames the loss misses are caught (17 are SNGS-089), how many of the 197 frames between 2 and 5 m, and the clips whose judged frames are all not wrong that lose more than half of them (what SNGS-074 is for the loss).

Read as **adds to the loss** if a signal catches at least 10 of the 19 failed frames the loss misses at its 1% threshold. Otherwise it does not. Nothing is built either way; a guard from a signal that adds would be its own step with its own rule.

Expected, before looking: the jump finds what the loss finds, single frames and parts of clips that broke, and is blind to a clip that is wrong on every frame in the same way (SNGS-089, the 2 to 4 m clips). Rows should find the collapsed fits and not SNGS-089, which keeps its players. Scale is the only one of the three with a chance on SNGS-089; close-up clips (Yellow card, Substitution) may cost it good frames.

Second question, description only, no rule: why SNGS-074 has a high loss on a correct fit. Looked at: its loss per frame against its error, the six frames that stay against the 25 that go, and the frames themselves.

- [x] Definition in this doc before any signal is computed (2026-10-13)
- [x] Diagnosis and result written back here (2026-10-13)

Result. Frame table with the signals: `outputs/h1_heldout/h1d_frames.parquet`. All frames are 1920 by 1080; the median width of the scale signal is 14.9 m.

| Signal | Threshold | AUC wrong, failed | Other frames dropped | Wrong caught (of 293) | Failed caught (of 96) | 2 to 5 m caught (of 197) | Of the 19 the loss misses | Good clips losing over half |
|---|---|---|---|---|---|---|---|---|
| Loss | 0.0236 | 0.67, 0.96 | 1.0% | 83 | 77 | 6 | 0 | SNGS-074 |
| Jump | 2.72 m | 0.71, 0.88 | 1.0% | 82 | 75 | 7 | 1 | none |
| Scale | 0.58 | 0.74, 0.87 | 1.0% | 49 | 40 | 9 | 0 | SNGS-043 |
| Rows | 0.37 | 0.51, 0.66 | 1.0% | 26 | 26 | 0 | 0 | SNGS-058, SNGS-083 |

- **By the rule: no signal adds to the loss.** The best catches 1 of the 19 failed frames the loss misses; 10 were asked for. No frame of SNGS-089 is caught by any of them.
- **SNGS-089 looks ordinary from every side.** Jump median 0.35 m (all frames: 0.39 m), scale 22 m of pitch across half the frame (the middle half of all frames is 13 to 18 m, 5% are over 24 m), rows as any clip. The fit is smooth, plausibly zoomed, keeps the players on the pitch, and is 10 m off. Nothing that looks at one clip's homographies alone separates it. The same holds for the 2 to 5 m clips: at most 9 of 197 frames caught.
- **The jump finds what the loss finds, as expected, and without the cost.** 74 failed frames are caught by both, 3 by the loss only, 1 by the jump only; together 78 of 96. The jump drops no frame of SNGS-074 (its jumps are 0.1 to 0.6 m) and no correct clip loses more than half its frames. Its not-wrong frames dropped are mostly the neighbours of failed frames in the clips that break (SNGS-146 11, SNGS-115 9, SNGS-138 8, SNGS-191 8), since a frame next to a broken one has a large jump too. It misses 2 failed frames of SNGS-138, where the fit stays broken from one frame to the next. Not a rule result and not built: as a replacement for the loss it would have to go through its own round.
- **Scale and rows are weaker than the loss** and each costs a correct clip. Rows finds only SNGS-143-like frames; a clip with a few players in view moves it as much as a bad fit does.
- Of the 197 frames without enough GT to judge, the jump flags 28 (SNGS-077 and SNGS-190, 14 each); the loss dropped 80 there. Which is right cannot be said.

SNGS-074, description. The loss is 0.011 to 0.018 on frames 1 to 3 and 9 to 11 and 0.027 to 0.035 on the other 25, a plateau just over the threshold, far from the collapsed fits (median 0.25). Error, jump and scale do not move with it: the error is 0.2 to 0.7 m throughout, the jump 0.1 to 0.6 m, the width 22.8 to 24.2 m. The frames show a wide view of the centre circle and one penalty area in a slow pan, lines clearly visible, nothing unusual to the eye. Of the 45 frames with a loss between the threshold and 0.04, 25 are this clip and 1 is a failed frame. Why the loss sits higher on these frames was not found; TVCalib's per-segment losses were not kept by the run.

What follows, not decided: a wrong fit of the SNGS-089 kind is not found from the homographies of its own clip. What is left is a reference outside the clip (a second calibration method, or the analyst's look at a rendered overlay), which is a different kind of step. For the collapsed fits the jump is the better candidate than the loss; whether that is worth a round is open, given that it would remove the same 80% of failed frames and SNGS-089 would stay.

### H1e: what goes wrong in the clips with a low team purity? (2026-10-13)

H1 left this open: 19 of the 157 clips with a purity have one under 0.7 (16 of 125 held-out, 3 of 32 standard, down to 0.54), and nothing is known about why. A diagnosis on the tables of the H1 run (`h1_heldout`, unguarded): no new run, no pipeline change, no package code. Written before anything but the per-clip purity was looked at.

Unit as in the purity of H1: a pipeline player row matched to a GT player that has a side. Per clip:

- **Track ceiling.** Teams are assigned per track. Each pipeline track counts for the GT side most of its rows are matched to; the ceiling is the rows on their track's majority side over all rows. No assignment of whole tracks can score higher. A low ceiling means the tracker joins players of both sides in one track, or the matching does.
- **Cluster sizes.** The share of the rows in the smaller of the two clusters, and whether both clusters have the same majority side.
- **Goalkeepers.** The share of the smaller cluster's rows that are matched to a GT goalkeeper (`role`). Goalkeepers wear a third and fourth kit and belong to a side in the labels.
- **Lift.** Purity minus the share of the larger GT side: what the clusters add over putting every player in one team. Reported for all 157 clips, since a clip that shows mostly one team has a high purity whatever the clusters do.
- Context per clip: tracks, rows, action class.

Each of the 19 clips gets one class, the first that applies:

1. **Tracks:** track ceiling under 0.85.
2. **Goalkeeper cluster:** at least half of the smaller cluster's rows are goalkeepers.
3. **One cluster:** the smaller cluster has under 15% of the rows, or both clusters have the same majority side.
4. **Mixed:** the rest. Two clusters of real size with different majorities, both impure: the embedding separates the players by something other than the team.

Read as: a class is **the main cause** if it holds at least 10 of the 19 clips. Otherwise there is no single cause. The same four numbers are given for the 138 other clips, so a class that is as common among the good clips is seen as such. Nothing is built; a fix would be its own step.

Expected, before looking: mostly mixed, a few goalkeeper clusters, tracks rare (ByteTrack on 31 frames has little time to swap ids). A guess, there is no earlier number behind it.

- [x] Definition in this doc before looking (2026-10-13)
- [x] Diagnosis and result written back here (2026-10-13)

Result. Per-clip table: `outputs/h1_heldout/h1e_clips.parquet`; its purity equals the H1 purity on all 157 clips.

| Class | Low clips (19) | Other clips (138) |
|---|---|---|
| Tracks | 0 | 1 |
| Goalkeeper cluster | 1 (SNGS-024) | 3 |
| One cluster | 7 | 3 |
| Mixed | 11 | 131 |

| Median, 10th to 90th percentile over clips | Low clips | Other clips |
|---|---|---|
| Track ceiling | 1.00, 0.94 to 1.00 | 0.99, 0.94 to 1.00 |
| Share of the smaller cluster | 0.40, 0.21 to 0.48 | 0.45, 0.34 to 0.49 |
| Share of the larger GT side | 0.57, 0.54 to 0.62 | 0.57, 0.51 to 0.66 |
| Lift | 0.01, 0.00 to 0.11 | 0.35, 0.15 to 0.47 |
| Tracks in the count | 17, 10 to 27 | 19, 11 to 30 |

- **By the rule: mixed is the main cause, 11 of 19.** The class says little by itself: it is the rest class and any clip with two working clusters is in it too (131 of the 138 others). What the numbers behind it say is below.
- **The clusters of the low clips carry no team information at all.** Lift is 0.01 in the median: 9 of the 19 clips score exactly what putting every player in one team scores, and none is more than 0.13 above it. A purity of 0.55 to 0.70 here is the share of the larger side, not a half-working split.
- **Not the tracks.** The ceiling is 1.00 in the median and never under 0.86 in a low clip; the tracks are as clean as in the good clips. The expectation held.
- **Not the goalkeepers.** One clip (SNGS-024, 5 tracks, the smaller cluster is the goalkeeper alone). Fewer than expected.
- **"One cluster" is not one cluster.** All 7 are in the class because both clusters have the same majority side, not because one is small (the smaller holds 13% to 48%, six of the seven over 29%). They are the same picture as the mixed ones: two groups of real size, cut across the teams. The class boundary between the two was not useful; together they are 18 of 19.
- **Purity overstates.** 24 of the 157 clips have a lift under 0.1 and 9 of them pass the 0.7 line, because the frame shows mostly one team. The count of clips where the team split does not work is nearer 24 (15%) than 19 (12%).
- No action class stands out: Shots on target 4, Clearance 3, Corner 3, two each of Goal, Yellow card and Offside, one each of Kick-off, Foul and Substitution.

Looked at after the result, not part of the definition: what the two clusters follow instead. Per clip, how well a single track feature separates the tracks of the two clusters (ROC AUC folded at 0.5, so 0.5 is no relation and 1.0 a clean cut).

| Track feature, median AUC | Low clips | Other clips |
|---|---|---|
| Mean detector confidence | 0.85 | 0.64 |
| Mean box height in pixels | 0.82 | 0.59 |
| Rows in the track | 0.77 | 0.60 |
| Pitch `y_m` (depth from the camera side) | 0.77 | 0.60 |
| Pitch `x_m` | 0.70 | 0.63 |

In the low clips the clusters follow how large and how well detected a player is: near players against far players, not one team against the other. 16 of the 19 have at least one of the five features at 0.8 or more, against 39 of the 138 others. Read with care: the features were chosen after seeing the result, the best of five is reported, and an AUC over 10 to 28 tracks is noisy (the fold lifts both columns). It is a lead, not a finding: the DINOv2 embedding of a small or blurred torso crop seems to say more about the crop than about the shirt.

What follows, not decided: the tracker and the goalkeepers are ruled out, so a fix belongs in the embedding or the crop (crop size normalisation, crops taken only from frames where the box is large enough, or a colour feature next to the embedding). Each would be a new config with its own round, and the lift should be reported next to the purity from here on.

### H1f: track only the frames that are used (2026-10-13)

A side finding of H1: `windows.fitting_window` is 250, so the tracker runs over 250 frames per clip, but `run_clip` keeps a frame only if it has a homography, and homographies exist for frames 1 to 31. The other 219 frames are detected, tracked and thrown away. ByteTrack is online: what it gives on frames 1 to 31 does not depend on later frames. So `fitting_window: 31` should give the same tables in a fraction of the time. Written before the run.

- Config `a2_fit31`: `a2_attack_fallback`, value for value, with `windows.fitting_window: 31` and its own output paths. Nothing else changes; no code change.
- Run on the 33 cohort clips on the cached homographies and compare the four tables (detections, ball positions, pitch control, ball track) to the stored `outputs/a2_attack_fallback/` tables with exact equality, every column. If they differ, `a2_attack_fallback` is rerun first to tell a change of the window from a run that no longer reproduces.
- **Adopted** if all four tables are equal: configs from here on (the 164-clip runs first) use 31. Any differing cell: the diff is reported and 250 stays.
- Reported: run time of both, from the same machine.
- Not touched: `thesis_baseline` and every existing config keep 250; the goldens are not rerun on 31. The thesis ball stage (`ball_tracker`) reads `fitting_window` as its own `max_frame`, so this holds only for configs on `ball_detector` (A2), which has its own `max_frame`.

- [x] Definition in this doc before the run (2026-10-13)
- [x] `configs/a2_fit31.yaml`, run, exact comparison, result written back here (2026-10-13)

Result: **adopted.** All four tables of `a2_fit31` equal the stored `a2_attack_fallback` tables (written 2026-10-10) cell for cell: detections 22186 rows, ball positions 33, pitch control 1023, ball track 1023. No rerun of `a2_attack_fallback` was needed.

- Run time: 33 clips in 19 min 6 s, 35 s per clip including the model load. At 250 frames there is no timing of the same 33 clips from today; the three standard clips that ran this morning in the H1c run (SNGS-079, SNGS-116, SNGS-199, same machine, 250 frames) took 87 to 96 s each. So about 2.5 times faster on set-piece clips, not the 8 times the frame count suggests: the ball stage with its tiles, the test-time augmentation on 31 frames and the team embeddings do not shrink.
- Held-out clips (no ball stage) took a median 52 s at 250 frames in the H1c run; at 31 they were not timed.
- From here on new configs use `fitting_window: 31`. Existing configs and `thesis_baseline` stay at 250.

### H1g: a team split that does not follow player size (2026-10-13)

H1e: in 24 of 157 clips the two team clusters carry no team information (lift under 0.1), and in the low clips they follow box height and detector confidence instead, a lead found after the fact. The team stage embeds the torso band of 8 crops per track, evenly spaced over the track, with DINOv2; for a far player that band is a few pixels wide and is scaled up to the encoder's input. This round tries four changes aimed at that and runs the best one through the pipeline. Variants, selection and pass rule approved by the analyst and written before anything was computed.

Variants, each a single change to the team stage of `h1_heldout`; everything after the track feature (per-clip UMAP to 3-d from 6 tracks on, KMeans k=2, same seeds) stays as it is:

1. **Largest crops.** Per track the 8 rows with the tallest boxes instead of 8 evenly spaced ones.
2. **Colour.** In place of the embedding, a colour histogram of the same torso band: Lab `a` and `b` in 8 by 8 bins, pixels that are grass left out (OpenCV HSV hue 35 to 85 with saturation and value over 40; if nothing is left, all pixels), L1-normalised, square root taken, so unit length. Does not depend on the crop size by construction.
3. **Embedding and colour.** Both unit-length features of a track side by side, divided by the square root of 2.
4. **Size removed.** Per clip, each embedding dimension is regressed on the log of the track's mean box height (over its sampled crops) and the residual is kept, then normalised again. Takes out what the embedding says about size. Risk named beforehand: where the teams stand at different depths, size is team information and goes with it.

Screening, outside the pipeline: on the stored tables of the H1 run (boxes, tracks and frames of `outputs/h1_heldout/detections.parquet`, frames from the SSD), the team stage alone is recomputed per variant and scored with the purity and lift of H1e. An approximation: the table holds only the rows that passed the pitch filter, the pipeline clusters every tracked player. So the baseline is recomputed the same way and stands next to the pipeline's own numbers; a variant is compared to that baseline, not to H1.

Selection: on the clips of train and valid (115 of the 164), the variant with the fewest clips with a lift under 0.1; a tie goes to the higher median lift. It is selected only if it has fewer such clips than the screening baseline. The numbers on test (49) and on all clips are reported next to it, since the best of four on the clips it was picked on is flattered. If no variant beats the baseline the round ends here.

Pipeline run of the selected variant: a new config, `h1_heldout` with the variant and `windows.fitting_window: 31` (H1f), on the H1 homographies, all 164 clips. `bfcv eval` reports the lift next to the purity (new: lift median, clips with a lift under 0.1).

Pass rule, on the pipeline run, all 157 clips with a purity:

1. Clips with a lift under 0.1: at most 12 (24 in H1).
2. Purity median at most 0.01 below H1 in each group (0.93 held-out, 0.88 standard).

If both hold the variant becomes the team setting for new configs. If not, the config stays as a measured variant.

- [x] Definition in this doc before anything is computed (2026-10-13, approved by the analyst)
- [x] Screening of the four variants, selection (2026-10-13, below)

Screening result, written before the pipeline run. Features of all 79513 player rows: `outputs/h1g_screen/`. The screening baseline gives the pipeline's purity exactly on 114 of the 157 clips (the others differ through the rows the table lacks, by up to 0.33 on a clip); it has 22 clips with a lift under 0.1 where the pipeline has 24.

| Clips with a lift under 0.1; lift median; purity median; clips under 0.7 | Train and valid (114) | Test (43) | All (157) |
|---|---|---|---|
| Baseline | 18; 0.32; 0.90; 14 | 4; 0.33; 0.92; 3 | 22; 0.32; 0.91; 17 |
| 1 Largest crops | 22; 0.28; 0.88; 17 | 7; 0.32; 0.90; 7 | 29; 0.29; 0.88; 24 |
| 2 Colour | 7; 0.36; 0.93; 1 | 3; 0.37; 0.94; 1 | 10; 0.36; 0.94; 2 |
| 3 Embedding and colour | 7; 0.38; 0.95; 2 | 3; 0.38; 0.95; 2 | 10; 0.38; 0.95; 4 |
| 4 Size removed | 11; 0.36; 0.93; 5 | 3; 0.34; 0.92; 2 | 14; 0.36; 0.93; 7 |

- **Selected: 3, embedding and colour.** On train and valid it ties with colour alone at 7 clips and has the higher median lift (0.38 against 0.36), which is the tie rule. On test the two are level as well (3 clips each).
- Colour alone is as good on the count and better on the clips under 0.7 (2 against 4 on all clips). The rule picks 3; colour alone is the closest alternative and was not run through the pipeline.
- Largest crops is worse than the baseline on every number. Taking the tallest boxes of a track does not help; the cause is not that single crops are small but that some players are small throughout.
- Size removed helps (18 to 11) but less than colour, so the size direction is part of what goes wrong and not all of it.
- Both groups move the same way: on the standard clips 3 to 1 clips with a low lift, on the held-out ones 19 to 9.
- [x] Selected variant in the package and as a config, lift in `bfcv eval` (`ColourHistEmbedder`, `team.colour`, `configs/h1g_team_colour.yaml`, `eval.heldout.team_rows`)
- [x] Pipeline run, eval, result written back here (2026-10-13, below)

Result of the pipeline run (164 clips, 44 minutes, 16 s per clip; eval on commit `fb28cd3`). `outputs/eval/h1g_team_colour__fb28cd3332fb.parquet`, per clip `outputs/h1g_team_colour/clips.parquet`. Every column of the detections table but the team label equals the H1 table, so the run differs from H1 in the teams only (and confirms H1f on all 164 clips).

**By the rule: passed, all three lines.**

| Pass rule line | Rule | Measured | |
|---|---|---|---|
| Clips with a lift under 0.1, all 157 | at most 12 | 11 (24 in H1) | met |
| Purity median, held-out | at least 0.919 | 0.972 (0.929 in H1) | met |
| Purity median, standard | at least 0.866 | 0.889 (0.876 in H1) | met |

| | Held-out, H1 | Held-out, colour | Standard, H1 | Standard, colour |
|---|---|---|---|---|
| Purity, median over clips | 0.93 | 0.97 | 0.88 | 0.89 |
| Purity, worst tenth of clips | 0.67 | 0.84 | 0.72 | 0.83 |
| Clips under a purity of 0.7 | 16 of 125 | 4 of 125 | 3 of 32 | 0 of 32 |
| Lift, median | 0.35 | 0.39 | 0.30 | 0.31 |
| Clips with a lift under 0.1 | 21 | 10 | 3 | 1 |

- **The bad clips are mostly repaired, the good ones mostly untouched.** Of the 24 clips with a low lift 16 are fixed and 8 stay; 78 of the 157 clips change their lift by 0.02 or less. The clips under a purity of 0.7 fall from 19 to 4.
- **It is not free.** 3 clips are new under a lift of 0.1 (SNGS-170 0.12 to 0.00, SNGS-192 0.13 to 0.00, SNGS-122 0.18 to 0.09), and 5 clips lose more than 0.1 of lift, among them three that were near perfect (SNGS-059 purity 0.99 to 0.77, SNGS-132 1.00 to 0.85, SNGS-196 1.00 to 0.89). 31 clips gain more than 0.1. Why the five get worse was not looked at; kits of a similar colour are the obvious candidate.
- **What stays:** five of the eleven have a lift of 0.00 before and after with a high purity (SNGS-033, 099, 153, 051 at 0.80 to 0.95; SNGS-024 at 0.60). Their frames show mostly one team, so the clusters have little to find and the purity says little; SNGS-024 is the goalkeeper clip of H1e.
- **The screening held.** It gave 10 clips with a low lift for this variant, the pipeline gives 11; the purity is the same on 135 of 157 clips.
- **The limit named before the run applies:** the variant was the best of four on train and valid, and the pass rule is scored on all clips, which include those. On test alone the screening had 4 clips with a low lift for the baseline and 3 for the variant, too few to say anything by themselves.
- Detection, position and calibration numbers are those of H1, as they have to be.

What follows: `team.colour` is the team setting for new configs. What it does to pitch control is not known from this run (no ground truth for it on the 131, and the 33 here run on live TVCalib): on the 33 standard clips `pc_in_box` changes in 27 and by more than 0.1 on some frame in 20. Measured next, as its own config on the golden cache with the six checks (below).

Pitch control check, defined before its run (2026-10-13): config `a2_team_colour`, which is `a2_fit31` (equal to `a2_attack_fallback`, H1f) plus `team.colour`, on the 33 cohort clips and the golden cache, scored with `bfcv eval` like every pipeline config. Reported next to `a2_attack_fallback`: team purity against GT sides, `pc_in_box` bias and the clip MAE and Spearman of the pitch control metrics, and the A4 ranking test. No pass rule: the team setting was decided above on the team numbers; this says what the change is worth downstream, whichever way it comes out.

- [x] `configs/a2_team_colour.yaml`, run, eval, numbers written back here (2026-10-13)

Pitch control result, 31 clips with GT, both evals on commit `0d14b96` (`outputs/eval/a2_attack_fallback__0d14b96f6dc6.parquet`, `outputs/eval/a2_team_colour__0d14b96f6dc6.parquet`). Detections, ball positions and the ball track are the same tables; only the teams differ.

| | `a2_attack_fallback` | `a2_team_colour` |
|---|---|---|
| `pc_in_box` bias | +0.137 | +0.091 |
| Clip MAE `pc_mean` | 0.105 | 0.086 |
| Clip MAE `pc_in_box` | 0.162 | 0.156 |
| Clip MAE `pc_in_third` | 0.117 | 0.085 |
| Clip MAE `pc_area_gt_0p5` | 0.113 | 0.091 |
| Clip MAE `pc_at_ball` | 0.104 | 0.117 |
| Spearman `pc_mean` | 0.67 | 0.54 |
| Spearman `pc_in_box` | 0.31 | 0.30 |
| Spearman `pc_in_third` | 0.37 | 0.48 |
| Spearman `pc_area_gt_0p5` | 0.70 | 0.65 |
| Spearman `pc_at_ball` | 0.05 | -0.04 |
| A4 ranking, `pc_in_box`: median rho, top-3 overlap, passed | 0.29, 1.25, no | 0.29, 1.19, no |

- **The errors get smaller, the ranking does not get better.** The `pc_in_box` bias falls by a third and four of the five clip MAEs fall (`pc_mean` and `pc_in_third` by a fifth to a quarter); `pc_at_ball` gets a little worse. The rank correlations move both ways: `pc_in_third` up, `pc_mean` and `pc_area_gt_0p5` down, `pc_in_box` unchanged.
- The A4 ranking test is where it was, not passed, median rho 0.29. Better teams do not move it, which fits A1: with GT teams the bias is near zero (+0.012 and -0.014 in the two runs), yet the ranking of `pc_in_box` hangs on more than the teams.
- 31 clips: a Spearman of 0.67 against 0.54 is within what 31 points give by chance, so the falls are not a finding either. The MAE and bias moves are in one direction on four metrics, which is the firmer part.
- So downstream the change is a modest gain in level and neutral in ranking. It does not change the decision above, and it does not make the team stage the lever for A4.


## L1: Commercial licensing (gate before any customer work)

Licensing homework, not a build phase. Nothing here is decided or collected yet, with two exceptions, both owner decisions of 2026-11-16 (below): the Wyscout event clips and the free full-match streams. The rest has to be resolved before any customer work starts. Not legal advice: a lawyer reads the final picture before the first contract.

### Inventory of the product path (2026-10-16)

The product path is the chain that runs on footage without labels: detection and tracking, teams, calibration, camera motion, pose, the touch detector with the kick and the attribution, Pitch Control and the applications (NC). Checked against the upstream licence files on 2026-10-16.

| Component | What runs now | Licence | Status |
|---|---|---|---|
| Player and ball detector, weights | Soccana (hf.co/Adit-jain/soccana) | none declared; fine-tuned partly on SoccerNet-derived data | **blocker** |
| Detector and tracker code | Ultralytics 8.3.107 (YOLO11, ByteTrack wrapper) | AGPL-3.0; per Ultralytics it applies to SaaS and APIs too, and to models trained from scratch ([licence page](https://www.ultralytics.com/license), [request page](https://www.ultralytics.com/request-license)) | **blocker** unless an Enterprise licence (price on request) |
| Tracking algorithm | ByteTrack | MIT ([ifzhang/ByteTrack](https://github.com/ifzhang/ByteTrack)); an Apache 2.0 implementation in [roboflow/trackers](https://github.com/roboflow/trackers) | clean outside Ultralytics |
| Team embedding | DINOv2 small and the colour histogram | DINOv2 code and weights Apache 2.0 ([facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)); the histogram is own code | clean |
| Calibration optimiser | TVCalib | MIT ([MM4SPA/tvcalib](https://github.com/MM4SPA/tvcalib)) | clean |
| Calibration line segmenter | `train_59.pt` (DeepLabV3-ResNet101) from the TVCalib submodule | submodule declares no licence; trained on SoccerNet-Calibration | **blocker** |
| Pose | RTMPose-m Body7 through rtmlib | rtmlib Apache 2.0; no licence stated for the weights; Body7 is AI Challenger, COCO, CrowdPose, MPII, sub-JHMDB, Halpe, PoseTrack18 ([mmpose RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)); Halpe declares no terms and takes its train images from HICO-DET ([Halpe-FullBody](https://github.com/Fang-Haoshu/Halpe-FullBody)). Terms read 2026-11-23: MPII forbids commercial use (`docs/licensing.md`, Table 4) | **blocker** (was "unclear" until 2026-11-23) |
| Touch detector, kick, attribution | scikit-learn trees | the models are trained on our labels of SoccerNet frames, so they derive from data under the SoccerNet NDA | **blocker**: retrain on own data |
| Camera motion, Pitch Control, applications, eval | own code on OpenCV, NumPy, SciPy, pandas | own copyright (thesis code MIT, own), dependencies Apache 2.0 or BSD | clean |
| SoccerNet GSR video and labels | eval and development data | NDA for the video ([SoccerNet DevKit](https://github.com/SilvioGiancola/SoccerNetv2-DevKit)); commercial use not granted | eval only; whether evaluating a commercial model on it is allowed is not checked |

Not on the product path: Depth Anything V2 (B4, not adopted), SigLIP (A1 alternative), Streamlit (Apache 2.0, demo only).

Two things hold for any pretrained model: weights pretrained on COCO carry COCO's terms, CC BY 4.0 for the annotations and the Flickr terms of each photographer for the images, which the COCO Consortium does not own ([COCO terms of use](https://cocodataset.org/#termsofuse)); and Objects365 checkpoints are named by D-FINE itself as not commercially cleared. COCO-pretrained detectors are used commercially in industry, but the image side is a residual risk, not a cleared one.

### The SoccerNet NDA and the SoccerNet team's answers, read 2026-10-16

The NDA with KAUST that gave access to the SoccerNet video, signed 2026-04-26 for the MSc thesis, read by section, together with the written answers of the SoccerNet team (Silvio Giancola, 2026-06-01 and 2026-07-19) to the analyst's request about publishing the thesis. A reading, not legal advice.

The NDA:

- **Use is bound to the Purposes (section 3 b, Exhibit A):** for the data disclosed by KAUST, "use only for non-commercial research purposes and do not distribute to tiers" (read: third parties).
- **No disclosure to third parties (section 3 c), no licence (section 8), return on request (section 6).**
- **Term (section 10):** the obligations end two years after the Effective Date, so on 2026-04-26 plus two years, 2028-04-26. Written permission or a written amendment is the route to a wider use (sections 10 and 12). Saudi law applies (section 11).

What the SoccerNet team said in writing:

- **KAUST holds no copyright in the videos; the leagues do.** The NDA only lets KAUST distribute the data while protecting itself. Using the video for a purpose of one's own is a question for the leagues. Their rule of thumb: non-commercial use is fair use; redistribution is not allowed either way.
- **The GSR annotations are theirs and open** ("you can do whatever you want with them"; `Labels-GameState.json` is downloadable without the NDA and is not Confidential Information under section 2 a). Tables derived only from the labels may be published.
- **Content derived from the video "theoretically holds the same copyright"** as the video: detections, homographies and, by the same reasoning, models trained on the frames.
- **Short annotated clips** (5 to 10 seconds, with the pipeline's overlay, a caption naming SoccerNet as research data) are fine for academic dissemination on GitHub or LinkedIn; raw frames and general social media reposts are not.
- One line of the 2026-06-01 answer reads "as long as you are using the data for commercial use, and not making any profit"; from its context it means non-commercial use. Not to be relied on either way.

What follows for this plan:

- **The blocker is the leagues' copyright, not the NDA.** It does not end in 2028: product models trained on SoccerNet frames, and an evaluation of the product on them, are commercial use of the leagues' video and need their permission, which is not realistic per league. The product's models and its evaluation set come from owned or licensed footage. The numbers measured in this repo describe the research pipeline, not the product.
- **The GSR labels are usable**, for example as the definition of the pitch model, reference tables and published benchmark numbers. They do not replace frames for training: a line segmenter or a detector still needs images.
- **Showing the work:** short annotated clips with academic framing, as the SoccerNet team allows; not in commercial material, a sales deck or a customer demo. The Streamlit demo stays internal.
- **The touch labels made in this repo** (`data/labels/`) are frame numbers, ids and clicks on the video; whether they count as derived content is open. Kept private until a lawyer has read it.
- Before any commercial use of anything made in this repo: a lawyer's reading of the NDA and of these answers.

### Options per blocker

**Detection.** An Ultralytics Enterprise licence alone does not solve it: the Soccana weights stay out, so new weights are needed in every option.

- (a) Ultralytics Enterprise plus own weights trained on owned footage. Keeps the code and the goldens' detector family; price on request; AGPL obligations end only with the contract.
- (b) An Apache 2.0 detector behind `Detector`, fine-tuned on owned footage for players, goalkeepers, referees and the ball, with ByteTrack from an Apache or MIT implementation behind `Tracker`. Candidates: RF-DETR, whose package and the Nano to Large detection weights are Apache 2.0 while XL, 2XL and the smallest sizes are under Roboflow's PML 1.0 ([roboflow/rf-detr](https://github.com/roboflow/rf-detr)); D-FINE, Apache 2.0, COCO checkpoints only ([Peterande/D-FINE](https://github.com/Peterande/D-FINE)). Both start from COCO pretraining.
- (c) Train from scratch on owned footage only. Cleanest, needs the most labelled data.

**Calibration.** Keep the MIT optimiser of TVCalib and replace the segmenter: a line segmentation model trained on owned frames with drawn pitch lines, plus synthetic frames. Google Research Football is Apache 2.0 ([google-research/football](https://github.com/google-research/football)) and has served as a synthetic renderer for pitch keypoints in published work ([Golovkin et al., CVPRW 2025](https://arxiv.org/abs/2504.06357)); a simpler own renderer from the pitch template is the other way. Checked and ruled out: PnLCalib and No Bells Just Whistles are GPL-2.0 and their weights are trained on SoccerNet ([mguti97/PnLCalib](https://github.com/mguti97/PnLCalib)). Commercial calibration vendors were not looked at.

**Pose.** (a) Read the terms of the seven Body7 datasets and decide; (b) a COCO-only or AIC plus COCO model (mmpose lists AIC plus COCO RTMPose weights as `.pth` only, so it would need an ONNX export, and AI Challenger's terms are unknown too); (c) measure the touch detector without the pose features: if the loss is small, pose leaves the product path and the question goes away; (d) train pose on owned data, the most expensive.

**Learned touch models.** Retrain the trees on touches labelled by hand on owned footage, with the B1 annotator. The method and the code are ours; only the training data has to change. The 391 touches of the cohort are the reference for how many labels a working model needs.

**Footage.** Customer footage comes with the customer's rights to it; broadcast footage belongs to the rights holders. The contract has to grant the processing. Owned or licensed footage is also the training data of every replacement above, so one labelling effort (boxes, pitch lines, touches) serves detection, calibration and the touch models together. This is the same footage A5 waits for.

### Recommended order

1. Now, no footage needed: the Body7 dataset terms; a lawyer's reading of the NDA and the SoccerNet team's answers (read 2026-10-16, see above). Owned or licensed footage is the product's evaluation set too, not only its training data.
2. Now, on the stored tables: one disclosed round, the touch detector without the pose features on the chain without ground truth, so that the pose question is decided by a number.
3. On the footage in hand (owner decision 2026-11-24, below; owned footage before that): one labelling plan that covers boxes, pitch lines and touches. For the product on SoccerTrack v2 since the owner decision of 2026-11-25 (below).
4. Detector option (b) with RF-DETR or D-FINE behind `Detector`, measured against the current chain; (a) only if (b) clearly underperforms.
5. Segmenter retrain behind the TVCalib optimiser, measured as NC2 was.

- [x] Detector: decision between (a), (b), (c); recommendation (b). **Decided (b), RF-DETR, by the owner on 2026-11-23** on round R2 of A6 (not met, missed on player recall and `pc_at_ball`, ahead on the ball); also the path for a commercial product. Product weights still need labels not derived from Soccana, made on the footage in hand (owner decision 2026-11-24, below); the A6 weights stay research only. Since 2026-11-25 the product's labels are made on SoccerTrack v2 (owner decision, below)
- [ ] Calibration: segmenter replacement trained on owned and synthetic frames
  - [x] Own line segmenter on synthetic frames from an own renderer, first (owner, 2026-11-24); a disclosed round drafted below, "L1 calibration round", values marked (owner) set unchanged the same day. **Run 2026-11-25: not met.** Over the 164 clips the candidate's median frame error is 5.00 m against the reference's 0.66 m (bound +0.2 m) and it fails 50.0% of frames against 1.9% (bound +2 points). Synthetic frames alone do not carry; `train_59.pt` and `sn_segmentation` stay blockers
  - [ ] Next arm: real frames with pitch lines drawn on the footage in hand, a new disclosed round set by the owner (reading of the round below: views near the goal first, stands and boards as negatives). For the product on SoccerTrack v2 since 2026-11-25 (owner decision, below)
- [x] Pose: Body7 terms read, or pose dropped after a measured round (2026-11-24: replaced by RF-DETR Keypoint Preview after L1 pose round 2; verdict UNVERIFIED, the COCO image risk of the detector)
  - [x] Body7 terms read on 2026-11-23, per dataset in `docs/licensing.md`, Table 4. MPII forbids commercial use in writing ("Commercial use is not allowed due to the fact that the authors do not have the copyright for the images themselves"); AI Challenger, CrowdPose, sub-JHMDB, Halpe and PoseTrack18 state no terms that could be read (three of the sites are unreachable); COCO leaves its images to the photographers. The weights state no licence of their own, and the rtmlib maintainer defers to the datasets. **Option (a) ends with the weights a blocker**; the pose question is left to option (c), the measured round, and failing that to (b) or (d)
  - [x] Option (c): the touch chain without the pose features, a disclosed round in the Project 2 plan ("L1 pose round", definitions and bounds of 2 points F1 and 2 points right player set 2026-11-23). **Run 2026-11-23: not met.** Without pose the touch F1 on the pipeline ball falls by 3.9 points (74.2 to 70.3; bound 2), the right player does not fall (77.5% to 79.3%). Pose is needed by the touch detector, not by the attribution, so it stays on the product path and the RTMPose weights stay a blocker. Open: option (b) or (d), its own decision; what it has to deliver is foot and head points of the two players nearest the ball
  - [x] Option (b) chosen by the owner on 2026-11-24; licence read of the candidates the same day, `docs/licensing.md`, Table 5. Not blocked: MediaPipe BlazePose GHUM 3D (No: Apache 2.0, Google's own consented images; heel and toe, no head top; its card puts several people per image and people beyond 4 m out of scope) and RF-DETR Keypoint Preview in rfdetr 1.12.1 (UNVERIFIED: Apache 2.0 code and weights, COCO Keypoints, the COCO image risk of L1; COCO 17 points, skeleton configurable for own labels). Blocked: ViTPose (MAE init under CC BY-NC 4.0), ViTPose+ (MPII, COCO-WholeBody), everything trained on COCO-WholeBody (non-commercial). UNVERIFIED: RTMPose COCO, whose backbone starts from an AI Challenger plus COCO checkpoint. Next: a disclosed round on the stored chain, its definitions (which candidates, the mapping of COCO 17 points to the foot and head segments, the reference arm) and bounds set by the owner before the run. Drafted 2026-11-24 in the Project 2 plan, "L1 pose round 2"
  - [x] L1 pose round 2 run 2026-11-24 (Project 2 plan): **RF-DETR Keypoint Preview passes, MediaPipe does not.** Pipeline ball after the whole chain: Body7 F1 74.2 and right player 77.5%; RF-DETR 72.6 (-1.6) and 78.3% (+0.8); MediaPipe 71.3 (-2.9, bound 2) and 79.5%. As fixed beforehand, the product chain takes the RF-DETR adapter and the Body7 weights leave the product path. The verdict stays UNVERIFIED (COCO Keypoints images), the same risk the detector carries; it is cleared only by weights trained on owned or licensed footage (option (d)). RF-DETR costs about 23 times Body7's CPU time per posed player
- [ ] Touch models retrained on touches labelled by hand on the footage in hand (owner decision 2026-11-24, below); on SoccerTrack v2 since 2026-11-25 (owner decision, below)
- [x] SoccerNet NDA and the SoccerNet team's answers read (2026-10-16): research only, the video's copyright is the leagues', the GSR labels are open, the NDA ends 2028-04-26 but the copyright does not
- [ ] A lawyer's reading of the NDA and the answers before any commercial use
- [ ] Training data: one labelling plan for all models (boxes, pitch lines, touches) on the footage in hand, usable for every model by the owner decision of 2026-11-24 (below). Sources beyond it still need their own dated decision. Since 2026-11-25: on SoccerTrack v2; Wyscout and the streams are research only (owner decision, below). Since 2026-11-26 it also covers teams and goalkeepers (A5, SoccerTrack v2, owner decision after step 3e). Written 2026-11-26 in `docs/plans/labelling-plan-soccertrack.md` and decided by the owner the same day; its checkboxes are ticked there.

### L1 calibration round: own line segmenter on synthetic frames (drafted 2026-11-24)

**Status: run 2026-11-25, not met (results at the end of this section).** Definitions set by the owner on 2026-11-24 ("all proposals as written, go ahead"). The owner chose this route the same day ("draft the calibration plan, own renderer first"). Every value marked *(owner)* below was proposed by the assistant and confirmed unchanged by the owner before anything was built or run.

Why: the line segmenter is the last product-path blocker of the inventory that is neither cleared nor UNVERIFIED. `train_59.pt` is trained on SoccerNet-Calibration and states no licence, and the `sn_segmentation` code that runs it and turns its masks into line points declares no licence either (`docs/licensing.md`, Tables 1 and 2: both Block). TVCalib's optimiser is MIT and stays. This round asks whether a segmenter trained only on frames rendered by our own code can take `train_59.pt`'s place in live calibration. Numbers are measured on SoccerNet frames and describe the research pipeline, not a product.

What TVCalib needs from the segmenter (read in `$TVCALIB_DIR`, `run_inference.py` and `tvcalib/inference.py`, 2026-11-24): one class per pixel over the 28 line classes of `SoccerPitch.lines_classes` (the SoccerNet package, MIT) plus background, from a DeepLabV3-ResNet101 on the frame resized to a short side of 256 px. Line points per class are then taken from the mask by `sn_segmentation` (`generate_class_synthesis`, radius 4; `get_line_extremities`, max distance 30, 4 points per line and 8 per circle) and handed to the optimiser. So two pieces leave the product path together: the weights and the point extraction.

Definitions:

- **Own code, three parts, under a new `src/bfcv/lines/`:**
  - `render.py`, the renderer: the 28 line classes as 3D segments and arcs on the 105 by 68 pitch (goal posts and crossbars at their height), drawn through a sampled camera into an RGB frame and its class mask. NumPy and OpenCV only, no new dependency.
  - `extract.py`, mask to line points: own code with the same output and the same settings as `sn_segmentation` (radius 4, max distance 30, 4 and 8 points), written from the description above, not copied.
  - `segmenter.py`, the segmenter behind a new `LineSegmenter` protocol (`bfcv/interfaces.py`): frame in, class mask out.
  - TVCalib's optimiser keeps running in its own environment. bfcv writes the line points per frame, and a script in the TVCalib checkout runs the optimiser alone on them (phase 2 of `run_inference.py`). The format of the points file is fixed at the build.
- **Cameras:** pan, tilt, roll, angle of view and position drawn uniformly from the ranges of TVCalib's own main-camera prior (`tvcalib/cam_distr/tv_main_center.py`, MIT): pan ±45°, tilt 45° to 90°, roll ±10°, angle of view 8.2° to 90°, camera position in TVCalib's centred pitch coordinates x ±12 m, y 40 to 110 m, height 5 to 40 m *(owner)*. Frames that show fewer than **3 line classes** are drawn again *(owner)*. Nothing about the cameras is fitted to SoccerNet.
- **Appearance, randomised per frame** *(owner, the list; its ranges are fixed at the build and written here before the first training run)*:
  - grass with a random hue and mowing stripes along either axis;
  - lines 12 cm wide in pitch metres, so their pixel width follows the perspective, with random brightness, wear and blur;
  - stands above the far touchline as random texture;
  - occluders standing on the pitch, scaled by the camera, as stand-ins for players, which take their pixels out of the mask;
  - scoreboard-like boxes; a lighting gradient and shadows; noise; JPEG compression.
- **Masks** are drawn at the segmenter's input size with a line width fixed at the build, as the classes TVCalib reads.
- **Model:** DeepLabV3-ResNet101 from torchvision (BSD-3 code), with the input size and 29 outputs of `train_59.pt`, so the two segmenters differ in their training data only.
- **Initialisation:** the **ImageNet backbone** (`IMAGENET1K_V1`, UNVERIFIED in Table 1, the same risk `train_59.pt` carries) *(owner)*. The other choice is random initialisation (verdict No), expected to carry less from synthetic to real frames. Choosing between them by a second run on SoccerNet would be tuning on the evaluation set; if wanted, both go in as two arms now.
- **Training set:** **20,000** rendered frames for training and a frozen set of **2,000** for validation, seeds fixed *(owner)*. The checkpoint is chosen on the synthetic validation set only, by mean IoU over the 28 classes. No SoccerNet frame is used for training, selection or tuning the renderer. The renderer is judged by eye on its own frames and the Pixabay corner of A5, not on SoccerNet.
- **Frozen before the evaluation:** the renderer, its ranges and the checkpoint, each pinned by a checksum in the round's config. The evaluation runs once. A second try with other settings is a new disclosed round.
- **Build check, before training:** own extraction on `train_59.pt`'s masks against `sn_segmentation`'s extraction, on the 33 cohort clips, frames 1 to 31. It passes with a median frame error at most **0.05 m** above `sn_segmentation`'s and failed frames at most **0.5 points** above *(owner)*. Otherwise the extraction is fixed before anything is trained. This separates the extraction from the segmenter. The blocked code runs only here and in the reference arm, as a reference.

Measured as H1 and H1b (the measure H1 found to work: a frame's calibration error is the median over its ground-truth boxes of the distance between the bottom centre projected by the pipeline homography and its ground-truth pitch position; frames with at least 4 boxes; **wrong** over 2 m, **failed** over 5 m):

- **Frames:** all **164 labelled GSR clips, frames 1 to 31**, live TVCalib with the settings of `h1_heldout`, reported as the 33 and the other 131 *(owner; the 131 hold the tail H1 found)*.
- **Arms, both run live on one commit on one machine:**
  - **Reference:** `train_59.pt` with the `sn_segmentation` extraction. It is run again because the H1 tables are no longer in `outputs/`.
  - **Candidate:** the own segmenter with the own extraction.
- **Bias, stated beforehand:** `train_59.pt` was trained on SoccerNet-Calibration, which may hold these matches (H1 said the same of the weights), so the reference plays at home. The candidate has seen no real frame.

Pass rule, pooled over all frames of the 164 clips that have at least 4 boxes *(owner, proposed)*: the candidate can replace `train_59.pt` if its **median frame error is at most 0.2 m** above the reference's (the relative line of H1) **and its share of failed frames at most 2 points** above it. Both hold, or it does not pass.

What the outcomes mean, fixed beforehand:

- **Passes:** live calibration on the product path takes the own segmenter and extraction. `train_59.pt` and `sn_segmentation` leave it, and the Calibration item above is ticked with the verdict of the initialisation (UNVERIFIED with the ImageNet backbone, No with random weights). The cohort cache and the goldens stay on `train_59.pt` as research references, unchanged.
- **Not met:** synthetic frames alone do not carry. The next arm adds real frames with drawn pitch lines. That needed a footage decision first (the decisions of 2026-11-16 cover the detector only); the owner decision of 2026-11-24 (below, after the definitions were set) makes the footage in hand usable for pitch-line labels too. It is a new round. The by-class report below says which views the real frames must cover. A reading fixed now, not a decision.

Reported, not gated:

- median, p90, wrong and failed per group (33, 131, by action class);
- per clip median and the worst tenth of clips;
- the per-class IoU of both segmenters' masks against each other (no ground-truth masks exist);
- the build check;
- render, training and calibration time.

Downstream numbers (Pitch Control, the NC applications) are left to a later step if the candidate passes.

Expected, written before the run: not known, and likely not met in the tail. Published synthetic-only line segmenters lose to real-data ones on broadcast frames. The median may hold, because the optimiser forgives noisy points. The failed frames are where synthetic training usually shows: close-ups, unusual angles, the goal area.

Dependencies: none new. torch, torchvision, OpenCV and NumPy are core pins. Training goes in its own config kind, with checkpoints under `weights/` and a run card as A6 has. The TVCalib script is outside this repo, in its own checkout.

Compute, not measured: rendering minutes. Training on MPS (not bit-exact across devices; seeds fixed) is timed on 500 frames before the full run and reported here; if the full run needs more than a night, the owner decides. Live TVCalib takes about 91 s per clip, so about 4 hours per arm over 164 clips, two arms overnight.

- [x] Definitions, ranges marked *(owner)*, build check and pass rule set by the owner (2026-11-24)
- [x] Licence rows: none expected; checked again at the build (the ImageNet row of Table 1 covers the initialisation). None needed (2026-11-25): no new dependency, the backbone file is the ImageNet weights of Table 1, the renderer and the extraction are own code
- [x] `bfcv/lines/`: renderer, extraction, segmenter behind `LineSegmenter`, configs, tests (synthetic only, no real inference outside `slow`); the TVCalib optimiser script (2026-11-24, `aca5f81` and `d06cdbe`)
- [x] Build check: own extraction against `sn_segmentation` on `train_59.pt`'s masks, written here (2026-11-24, met)

Fixed at the build, before any training or round run (2026-11-24):

- **Where the optimiser script lives:** `tools/tvcalib_optim.py` in this repository, so it is versioned, run with the TVCalib checkout's interpreter, the checkout as working directory and on `PYTHONPATH` (the definitions said "in the TVCalib checkout"). It is phase 2 of `run_inference.py`, with the points read from a file.
- **The own arms segment in bfcv's environment** (torch 2.12, frames decoded by OpenCV), not in TVCalib's. So the build check covers the whole own path (decoding, resizing, segmenter run, extraction), not the extraction alone.
- **The own extraction** keeps TVCalib's output and settings but is written anew: a disk without enough support is dropped at once, and the start pixel of each disk comes from a generator seeded per mask, so a mask always gives the same points (TVCalib's draws from Python's unseeded `random`).
- **A frame without a usable homography counts as failed** (infinite error), so an arm cannot leave out the frames it gets wrong. TVCalib returned a matrix for every frame of the build check.
- **Camera check:** `bfcv.lines.pitch.Camera` gives TVCalib's `SNProjectiveCamera` projection to within 0.001 px on three test cameras (`tests/test_lines.py`).
- **Backbone file:** `resnet101-63fe2227.pth` copied by hand from the torch hub cache into `weights/torchvision/`, sha256 `63fe2227b86e…a0a` (the prefix in torchvision's file name), pinned in the training config.

Build check, run 2026-11-24 17:07 to 17:57 on `aca5f81`, scored on `d06cdbe` (no change to the run code in between; `configs/l1_lines_check.yaml`, `outputs/eval/l1_lines_check__d06cdbe49d0e.parquet`, logs in `outputs/l1_lines_check/`). The 33 cohort clips, frames 1 to 31: 1023 frames per arm, 992 of them with at least 4 boxes (32 clips; SNGS-125 has none).

| Arm | Median | p90 | Wrong (over 2 m) | Failed (over 5 m) | Clip median: median, p90 |
|---|---|---|---|---|---|
| Reference: TVCalib's run (`train_59.pt`, `sn_segmentation`) | 0.57 m | 1.04 m | 0.1% | 0.1% | 0.60 m, 0.81 m |
| `train_59.pt` in bfcv with the own extraction | 0.57 m | 1.05 m | 0.0% | 0.0% | 0.58 m, 0.86 m |

**Met:** median -0.001 m (bound 0.05 m), failed frames -0.10 points (bound 0.5). The own extraction and segmenter path reproduce TVCalib's run, so a difference in the round is the segmenter's weights. The reference repeats H1's number for these clips (median 0.58 m pooled over boxes then, 0.57 m over frames now).
- [x] Appearance ranges written here; training timed on 500 frames, written here (2026-11-24)

Appearance and training, fixed 2026-11-24 before the training run (`configs/l1_lines_train.yaml`, renderer checksum `885969e6…fbd86` over the settings and the source of `bfcv/lines/render.py` and `pitch.py`). Judged by eye on the renderer's own frames only; the first version's stands (saturated colour blocks) were replaced by a muted crowd texture before anything was trained. Each range is drawn uniformly per frame:

| | Range |
|---|---|
| Frame, mask | rendered at 960 by 540, resized by the segmenter's own preprocessing to 455 by 256; mask at 455 by 256, lines 5 px wide as TVCalib's training masks |
| Visible classes | at least 3, a class counting with 20 mask pixels or more; a new camera otherwise (one or two tries per frame) |
| Grass | OpenCV hue 30 to 80, saturation 60 to 200, value 50 to 170; brightness noise up to 10%, smooth and per pixel; grass 2 to 8 m beyond the lines |
| Mowing stripes | along x or y, 4 to 8 m wide, contrast up to 15% |
| Stands | everything that is not grass: blocks of muted random colours (saturation up to 140, value 20 to 170) |
| Lines | 12 cm on the ground (goal frame 12 cm thick), value 170 to 255, opacity 0.5 to 1.0, wear up to 50% |
| Players | 0 to 22, 1.70 to 1.95 m tall, two team colours (one in ten another colour), out of the mask |
| Overlays | 0 to 2 boxes, mostly at the top, out of the mask |
| Light | gradient up to ±40%, 0 to 2 shadows darkening to 0.5 to 0.85 |
| Camera noise | Gaussian blur up to 1.5 px, noise up to 8 grey levels, JPEG quality 30 to 95 |

Training: DeepLabV3-ResNet101 from the ImageNet backbone, batch 8, SGD (learning rate 0.01, momentum 0.9, weight decay 1e-4) with a polynomial decay of power 0.9, auxiliary head weighted 0.5 (torchvision's segmentation reference, as `sn_segmentation`'s `train.py`); no flip, which would swap the left and right classes. Training seeds 0 to 19,999, validation seeds 1,000,000 to 1,001,999, rendered on the fly; the checkpoint with the best validation mean IoU over the line classes is kept.

Timing, 2026-11-24 on `d06cdbe` (`configs/l1_lines_train_timing.yaml`, M5 Pro, MPS, 8 render workers): one epoch of 500 frames 76 s, 0.15 s per frame, validation of 100 frames 9 s. So one epoch of 20,000 frames with its validation takes about 54 minutes. **12 epochs** (about 11 hours) fit one night, as the compute line asks; the epochs were not among the owner's values and are set here, before the run. `sn_segmentation`'s default of 30 epochs would take about 27 hours.
- [x] Training, checkpoint frozen by checksum (2026-11-25)

Training, run 2026-11-24 about 18:00 to 2026-11-25 03:07 (`configs/l1_lines_train.yaml`, M5 Pro, MPS; run card and history in `weights/lines/l1_lines_train/`). Started on `56712e7`; the run card says `d0f1da3` because the `train.py` of that start read the commit at the end of the run (fixed in `65d0814`). Between the two commits only that line and the plan changed, and the renderer checksum of the run matches the pinned one. 12 epochs of 2725 s (45 minutes, below the timed 54), 9.1 hours in all.

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Validation mean IoU | 0.500 | 0.618 | 0.665 | 0.685 | 0.691 | 0.709 | 0.709 | 0.715 | 0.724 | 0.725 | 0.726 | **0.727** |

The last epoch is the best, still rising by under 0.001 per epoch. `best.pth` sha256 `0994e959…cdc895`, validation set checksum `d23116f5…0e3e`, pinned in `configs/l1_lines_round.yaml` (`edf112d`) before the round ran.

- [x] Both arms run and scored, numbers and the rule written back here (2026-11-25, **not met**)

Round, run 2026-11-25 03:12 to 08:07 on `edf112d`, scored once on the same commit (`configs/l1_lines_round.yaml`, `outputs/eval/l1_lines_round__edf112dea5e8.parquet`, logs in `outputs/l1_lines_round/`). All 164 clips ran in every arm, none failed. Each arm calibrated all 5084 frames, so no frame was left out; 4887 frames of 158 clips have at least 4 boxes. Time: reference 70 s per clip (3.2 hours), candidate 27 s per clip (75 minutes), `train_59.pt` masks for the agreement 26 minutes. Numbers on SoccerNet frames describe the research pipeline, not a product.

| Arm | Group | Frames / clips | Median | p90 | Wrong (over 2 m) | Failed (over 5 m) | Clip median: median, p90 |
|---|---|---|---|---|---|---|---|
| Reference (`train_59.pt`, `sn_segmentation`) | all | 4887 / 158 | 0.66 m | 1.64 m | 5.8% | 1.9% | 0.64 m, 1.37 m |
| | the 33 | 992 / 32 | 0.58 m | 1.04 m | 0.1% | 0.0% | 0.58 m, 0.81 m |
| | the 131 | 3895 / 126 | 0.69 m | 1.79 m | 7.2% | 2.4% | 0.66 m, 1.67 m |
| Candidate (own segmenter, own extraction) | all | 4887 / 158 | 5.00 m | 94.5 m | 62.0% | 50.0% | 5.39 m, 50.1 m |
| | the 33 | 992 / 32 | 1.88 m | 153.8 m | 48.2% | 39.3% | 1.76 m, 49.7 m |
| | the 131 | 3895 / 126 | 5.76 m | 85.8 m | 65.5% | 52.7% | 7.00 m, 49.1 m |

**Pass rule: not met.** Median +4.33 m (bound 0.2 m), failed frames +48.1 points (bound 2). The expectation written before the run ("the median may hold") was wrong too: the candidate fails half of all frames, and 100 of 158 clips have a clip median over 2 m (reference 7). The reference repeats the build check on the 33 (0.58 m against 0.57 m) and H1's tail on the 131.

By action class, median and failed frames (reference; candidate):

| Class | Clips | Reference | Candidate |
|---|---|---|---|
| Kick-off | 15 | 0.60 m, 0.0% | 1.37 m, 25.6% |
| Substitution | 8 | 0.57 m, 0.0% | 1.56 m, 33.5% |
| Direct free-kick | 16 | 0.56 m, 0.0% | 1.80 m, 36.3% |
| Corner | 16 | 0.59 m, 0.0% | 2.02 m, 42.3% |
| Offside | 12 | 0.82 m, 10.5% | 3.82 m, 42.3% |
| Goal | 15 | 0.75 m, 0.0% | 5.65 m, 52.9% |
| Yellow card | 14 | 0.55 m, 4.4% | 7.02 m, 53.4% |
| Shots off target | 16 | 0.83 m, 3.0% | 8.21 m, 58.7% |
| Clearance | 15 | 0.88 m, 0.4% | 8.72 m, 59.1% |
| Foul | 15 | 0.67 m, 4.3% | 12.00 m, 67.3% |
| Shots on target | 15 | 0.59 m, 0.0% | 14.03 m, 69.6% |
| Penalty | 1 | 0.89 m, 0.0% | 36.97 m, 64.5% |

The candidate does least badly on the wide, central main-camera views (kick-off, substitution, set pieces from midfield) and worst where the camera looks at one goal area (shots, fouls, clearances, the penalty).

Per-class agreement of the two segmenters' masks (IoU, 5084 frames): central circle 0.81, big box left bottom 0.73, middle line 0.67, side line bottom 0.66, big box mains 0.60 and 0.65; the far side line 0.33, the small box tops 0.24 and 0.25, the goal frame 0.14 to 0.41 (right goal 0.14 to 0.19).

Why, read afterwards from the stored masks (post hoc, not gated, nothing rerun; `train_59.pt`'s masks stand in for the missing ground-truth masks):

- **Lines where there are none.** The candidate marks 19% more line pixels than `train_59.pt`. 30% of its line pixels are background in `train_59.pt`'s mask, and 40% of those lie in the top third of the frame, where only 23% of `train_59.pt`'s line pixels are: stands, advertising boards and the far edge of the pitch. The share of failed frames rises with it, from 31% in the quarter of frames with the fewest such pixels to 74% in the quarter with the most. Part of the base share (26% even in frames that calibrate) may be line width, not error.
- **Neighbouring classes swapped.** Of `train_59.pt`'s line pixels the candidate gives 73% the same class, 17% background and 9% another class: the big box main lines go to the penalty arc (7 to 8%), the side lines to the box corners (4 to 6%). Wrong classes hand the optimiser wrong correspondences, which it does not forgive as it forgives noise.

What it means, as fixed beforehand: synthetic frames alone do not carry. `train_59.pt` and `sn_segmentation` stay blockers and the Calibration item stays open. The next arm adds real frames with pitch lines drawn on the footage in hand (owner decision of 2026-11-24, below), as a new disclosed round. Its frames must cover the views near the goal first, and the stands and boards above the pitch as negatives. A reading, not a decision: the owner sets that round.

### Owner decision, 2026-11-16: Wyscout event clips as detector training and evaluation data

Decided by the repo owner on 2026-11-16. Recorded here, not reopened. Extended to every model by the owner decision of 2026-11-24 below.

- **Source:** event-aligned broadcast clips exported from Wyscout, 1920 by 1080, 25 fps: 4 players, 12 matches (Eliteserien, EFL Championship, League One; 9 in the first version of this entry, the export holds three per player and the owner took all 12 the same day), one folder per match under `$VIDEO_LOCAL_DIR/wyscout/<match>/`. The owner places the files; the code downloads, moves and copies no footage.
- **Use:** training and evaluation data for the detector of option (b) above (players, goalkeepers, referees, ball). The work is A6.
- **What it lifts:** the line "Do not start collecting for this yet", for this source only. Any other source needs its own dated decision here and its own row in `docs/licensing.md` first.
- **What it does not settle:** Wyscout's terms and the competitions' rights in the footage were not read in this repo. The row in `docs/licensing.md` (Table 3) therefore carries the decision and the verdict UNVERIFIED, and weights fine-tuned on the clips inherit that row for their training data. A licence basis, once there is one to cite, changes the row.
- **Handling:** the clips, the frames cut from them, the labels made on them and every table derived from them stay under `VIDEO_LOCAL_DIR`, `outputs/` and `weights/`. They are never committed and never go into the README, a landing page, a deck, sales material or a customer demo.

### Owner decision, 2026-11-16: free full-match streams as detector training data

Decided by the repo owner on 2026-11-16, after the decision on the Wyscout clips. Recorded here, not reopened. Extended to every model, training and evaluation, by the owner decision of 2026-11-24 below.

- **Source:** the competitions of the sheet "Free streaming for ALL GAMES in football leagues" ([Google Sheet](https://docs.google.com/spreadsheets/d/18QxXLSGo_gqU0lKApfkQOkW9Z-O0sj0AfFNECAbCUOk)), 72 rows when read on 2026-11-16: league and federation YouTube channels (most rows), free competitions on DAZN, and league or broadcaster sites (K League TV, vidio.com, SAFF+, MediaKlikk, TVP Sport, VK Video, streamer.com.au, NWSL+). The owner's words: "you can use all those for training. you have my permission."
- **Use:** training data for the detector of option (b) above (A6). Evaluation was not named: the held-out matches of A6 stay the Wyscout ones unless that is decided.
- **Fetching:** the owner allowed the assistant working in this repo to download the files ("you can download by yourself", 2026-11-16). That is done by hand with a tool outside the repo. The code of this repo still downloads nothing and reads local files, one folder per match under `$VIDEO_LOCAL_DIR/streams/<match>/`. A source behind a login, a paywall or DRM is not fetched.
- **What it lifts:** the line "Do not start collecting for this yet", for these sources only, and for them the part of the A5 sentence that keeps footage from video platforms out of a product's training set. No screenshot and nothing in the repo still holds.
- **What it does not settle:** the terms of YouTube, DAZN and the other platforms, and the rights of the leagues, federations and broadcasters in the footage, were not read in this repo. The row in `docs/licensing.md` (Table 3) carries the decision and the verdict UNVERIFIED, and weights trained on this footage inherit that row for their training data. Not settled either: which matches are taken, how many frames each gives, and how they enter the split by match of A6. Those are decisions for A6, proposed there and taken by the owner.
- **Handling:** as for the Wyscout clips above.

### Owner decision, 2026-11-24: the footage in hand is usable, not a blocker for now

Decided by the repo owner on 2026-11-24: "i can use the footage I have now. this is not a blocker for now." Recorded here, not reopened.

- **Source:** the footage under `VIDEO_LOCAL_DIR` on 2026-11-24: the Wyscout event clips (`wyscout/`, 12 matches) and the free full-match streams (`streams/`), as the two decisions of 2026-11-16 above describe them.
- **Use:** training and evaluation data for every model of the product path: the detector, the line segmenter (pitch lines drawn on its frames), pose and the touch models, and the evaluation of the pipeline on footage outside SoccerNet (A5). This extends the two decisions of 2026-11-16, which named the detector only and the streams for training only.
- **What it lifts:** the rights to this footage as a blocker of the product path, for now. Work that waited for "owned or licensed footage" can start on it: one labelling plan for boxes, pitch lines and touches, retraining on own labels, and the measured error profile of A5.
- **What it does not settle:** the rights in the footage were still not read. Its rows in `docs/licensing.md` (Table 3) keep the verdict UNVERIFIED, as the licence rules require without a primary source, and carry this decision next to it. It does not clean labels: anything derived from Soccana or SoccerNet (the A6 train pseudo-labels, the pre-labels the A6 corrections started from, the touch models trained on the SoccerNet touch labels) stays research only, so product weights need labels made on this footage. Footage from any other source still needs its own dated decision; customer footage still needs a written agreement; the lawyer's reading stays open.
- **Handling:** as for the Wyscout clips above: nothing from it goes into the repository, the README, a landing page, a deck, sales material or a customer demo.
- **Narrowed on 2026-11-25** for the product: Wyscout and the streams are research only, SoccerTrack v2 is the product's footage (owner decision, below).
- **Read on 2026-11-25, a note and not a change of the decision:** Hudl, which owns Wyscout, forbids training machine learning models on its content without its written permission (User Terms 3.2.8, Organization Terms 2.3(a)); Wyscout is not named there and its own terms were not read. The Wyscout row of `docs/licensing.md` now reads "UNVERIFIED, likely Blocks" for training. S2, trained on these clips, inherits that for its training data. The owner's decision above stands; what it would take for the product is Hudl's written permission or weights trained without these clips.

### Owner decision, 2026-11-25: SoccerTrack v2 for the A5 feasibility check

Decided by the repo owner on 2026-11-25, on finding the dataset ("I found soccertrack v2 which license allows commercial use ... I am downloading now one game to test") and choosing the feasibility check of A5 ("ja, mach (b)"). Recorded here, not reopened.

- **Source:** SoccerTrack v2 ([repo](https://github.com/AtomScott/SoccerTrack-v2), arXiv:2508.01802): 10 full university-level amateur matches, recorded by the authors with fixed panoramic 4K cameras, with per-frame game state (pitch coordinates in metres, role, team side, jersey number), ball actions and, for some matches, MOT boxes. Fetched by the owner by hand, one folder per match under `$VIDEO_LOCAL_DIR/soccertrack_v2/<match>/`; the code downloads nothing.
- **Licence, read at the primary source on 2026-11-25:** the dataset is CC BY 4.0 ("for any purpose, even commercially"), the code MIT. Attribution is required. The row in `docs/licensing.md` (Table 3) carries it.
- **Use:** match 117093 for the A5 feasibility check below. Training on it, and the other matches, are not decided.
- **What it does not settle:** whether the players' informed consent covers commercial use by third parties (not stated); the access terms of the Hugging Face and Google Drive copies (not read). The footage is panoramic, not broadcast, so it does not serve E1 as E1 is defined.
- **Handling:** for now as the other footage: nothing from it is committed. CC BY would allow showing it with attribution; whether to use that is a later decision.

### Owner decision, 2026-11-25: SoccerTrack v2 is the product's footage; Wyscout and streams research only

Decided by the repo owner on 2026-11-25, after the Hudl note above and a reading of YouTube's terms the same day: "ja Wyscout und Streams bleibt research. Wir fokusiieren uns auf soccertrack v2. eigenes material lassen wir fürs erste aus." Recorded here, not reopened. It narrows the decision of 2026-11-24 for the product; the research use of the footage in hand stays as it was.

- **Read before the decision, 2026-11-25:** Wyscout's own terms could not be read; every terms URL of Wyscout redirects to Hudl, whose terms forbid training, fine-tuning or developing models on its content without written permission (above). YouTube's Terms of Service (dated 2023-11-29, [terms](https://www.youtube.com/t/terms)) allow viewing "for your personal, non-commercial use" and forbid downloading Content except where the Service offers it, with prior written permission of YouTube and the rights holders, or as applicable law permits; YouTube's third-party training setting is off by default and is the rights holder's choice per channel ([help page](https://support.google.com/youtube/answer/15509945)). Whether a statutory text and data mining exception (§ 44b UrhG) would cover a download made against those terms was not looked into; that is the lawyer's reading, not this plan's.
- **Wyscout event clips and free full-match streams:** research only. Not used to train or to evaluate any model of the product path. They stay usable for research as before (A6, ND, E1 as a research run). What follows: the A6 weights (S2) were research only already; the A6 val and test splits, all Wyscout, are no measure of a product model.
- **SoccerTrack v2** (the 10 matches with their panoramic videos and annotations, row in `docs/licensing.md`, Table 3): the footage the product's models are trained and evaluated on, with attribution as CC BY 4.0 asks. This widens the decision above (one match for the A5 check) to every match and every model. The split by match is proposed by the task that first trains on it and set by the owner.
- **Own footage:** left out for now.
- **What it does not settle:** the players' consent scope (UNVERIFIED, as in the row); the follow-cam clips (their row; use still not decided); the COCO image risk of every COCO-pretrained start point (above); the lawyer's reading. The decision names no target camera. By it, the product's models learn the fixed panoramic camera of SoccerTrack v2, not broadcast: a product for broadcast footage has no training source after this decision, and E1, a broadcast match, stays a research run.
- **What it means for the open items, a reading and not a decision:** the one labelling plan (Training data item above) is written for SoccerTrack v2. Step 0 found on match 117093 per-frame positions, teams and pitch lines (GSR), person boxes on 5,976 frames (MOT), the ball in pitch coordinates, ball events (BAS, no corner class) and a fixed camera calibration; the other nine matches are not inventoried. So part of the labels exists, and what is missing (ball boxes in the image, person boxes outside the MOT frames, touches by frame and player) is for the labelling plan to count. A fixed rig is calibrated once per match, so the live line segmenter may matter less on this camera; that is for the Calibration item to measure, not assumed here.
- **Handling:** as for the footage above, nothing is committed; showing it with attribution stays a later decision.

## D1: demo on SoccerTrack v2, Pitch Control from the ground truth (proposed 2026-11-27)

**Status: decided by the owner on 2026-11-27 ("D1 wie vorgeschlagen, bau die Vorführung"), built and run ("As built" below).** The owner asked on 2026-11-27 how far a first MVP for a test pilot is, and then: "ja, schreib die Vorführung in den Plan". Every value marked *(proposed)* was taken as written; for the numbers, offered as two options, the assistant took the first (shown, marked "not validated"; `numbers: false` drops them). The demand check's values (who, how many, the questions, the signal) are still the owner's to set.

**Why:** to check demand before the labelling hours go in (phase 2 of the labelling plan about 20 to 37 hours by the first pilot, phase 3 not measured), and before the open value questions (A4 ranking not passed, first contact below its baseline) are settled. The demo shows prospective users what the output looks like on set pieces and asks what they would use it for. It is not a measurement of the pipeline and makes no product claim.

**What it is, and is not:**

- Positions and teams are the dataset's ground truth (GSR), not our detection, calibration or team stage. Pitch Control is our own model (`bfcv.pitch_control`, the settings of `l1_rfdetr_medium_a6` as in A5 step 3: grid 60 by 40, 5 m/s, reaction 0.7 s, sigma 0.45 s, players at rest) on those positions. Every page and video says so in plain words: "positions and teams from the SoccerTrack v2 annotations, not from our detection".
- No detection, tracking, touches or ranking. A4's ranking is not passed and corners rank on no metric, so no set piece is called good or bad *(proposed)*.
- A fixed panoramic camera over university-level amateur matches: what a club with a fixed camera could get, not broadcast. Broadcast has no training source (L1, owner decision 2026-11-25).

**Input** *(proposed)*: match 132877, 1st half (train split, 4096 by 1084; step 0 read its offset, GSR timing and ties). Its extra 8-class file has 9 `CORNER KICK` events, which spares the corner rule of phase 3; free kicks from BAS. A train match, so the test matches 128057 and 132831 stay unseen. The 2nd half only after its GSR timing is checked as in step 0.

**Per set piece** *(proposed)*: the window from the kick's frame (the event's frame) to 10 seconds later, as phase 3's windows.

1. A top view of the pitch: the GSR players of both sides with their direction of travel, the ball from the dataset's ball file, and Pitch Control for the side taking the set piece (from the event's team, else by hand), every frame of the window.
2. The panorama cut to the half of the set piece, with GSR's image boxes drawn, checked by eye on each window (132877's are not flagged in step 0; 117092's are off).
3. One short video per set piece with both side by side, and one page listing the set pieces.
4. Numbers shown: the share of the penalty box each side controls at the kick and its course over the window, described and marked "not validated", or no numbers at all *(owner decision)*.

**How it is built** *(proposed)*: a run kind `panorama_demo` (`bfcv/soccertrack_demo.py`, own code on OpenCV, NumPy and the existing Pitch Control; drawing from `bfcv/demo/draw.py` where it fits) that writes the videos and the page under `outputs/<config>/`. No new dependency. The Streamlit demo stays as it is: it shows SoccerNet frames and is internal only (`docs/licensing.md`, streamlit row). Tests on synthetic data, as for the other SoccerTrack run kinds. Effort, an estimate: about a day of the assistant's work, no labelling by the owner.

**Licence, and showing it outside** *(owner decisions)*:

- CC BY 4.0: attribution on every video and page (dataset, authors, link, licence, and the note "modified: Pitch Control and boxes drawn").
- The players' consent covers recording for research; whether showing their images to prospective customers is covered is not stated (consent scope UNVERIFIED, `docs/licensing.md`). Options: (a) top view only in anything sent, no video frames, so no person is shown *(proposed)*; (b) panorama frames only shown live, never handed out; (c) ask the authors first (the labelling plan's decision 8 said not for now).
- No SoccerNet material anywhere (licence rules).

**The demand check** *(owner)*: who is shown it (for example coaches or analysts of clubs with a fixed camera), how many conversations, the questions (would you use this on set pieces, what is missing, which camera do you have, what would it be worth), and what counts as a signal to go on with the labelling. The values are the owner's; the result, including "no signal", is written here.

**The demand check, decided** (2026-11-27; the owner named the groups, "eventuell Video-Analysten von 2. Bundesliga oder Frauenteams und Akademie", asked for a proposal, and set it the same day before any conversation: "Nachfrage-Check wie vorgeschlagen". Every value below is fixed; a change needs a written decision before the conversation it applies to):

- **The groups, and how well each fits the product path:**
  - *Academies (NLZ):* the best fit. Many film with a fixed camera (Veo, Pixellot, Spiideo and the like) and have no positional data, which is the footage the product may be trained on (SoccerTrack v2, a fixed panorama).
  - *Women's teams:* in between. Whether the Frauen-Bundesliga has positional data is not known here and is one of the first questions; without it and with a fixed camera they fit as an academy does.
  - *2. Bundesliga:* a reference, unlikely a customer. Their clubs are understood to receive positional data for every match from the league (to be confirmed in the conversation), from which Pitch Control is computed without video, and their footage is broadcast or a tactical camera, which has no training source (L1). They know what such a view is worth and what is missing.
- **How many:** about 8 conversations: 4 academies, 2 to 3 women's teams, 1 to 2 from the 2. Bundesliga.
- **How:** a video call of 20 to 30 minutes. Questions about their work first, then the demo, so the answers are not about the demo alone. `live.html` by screen share, with the framing said out loud: positions and teams from the dataset's annotations, not from our detection. Nothing is sent but `index.html`, if asked for.
- **Questions before the demo:** which footage do you work with (camera, broadcast or fixed); do you have positional data; how do you analyse set pieces today, with which tool, and how long does it take per match; what costs the most time or annoys most.
- **Questions after the demo:** what would you use this for, and how often; what is missing for it to be useful; who decides on such a tool, and is there a budget.
- **The signal to go on with the labelling:** at least 3 of the 8 meet all three of: they have fixed-camera footage; they would use it regularly for set pieces; they offer, unasked, footage for a test pilot. The third counts most: praise costs nothing, an offer of footage does. Fewer than 3: the labelling waits, and what was missing is written here.
- **Footage offered in a conversation:** processed only under a written agreement, and training on it needs separate, explicit rights (licence rules for the product path). An offer in a call is not one.
- **Written here after the conversations:** per conversation the group, the answers in short, and whether it meets the three points; no names of persons or clubs in the repo.

**As built** (2026-11-27; config `st2_demo`, run kind `panorama_demo`, `bfcv/soccertrack_demo.py`; the details are the assistant's):

- **Set pieces:** the `FREE KICK` events of the half in the 12-class file (frame and team as given), and the `CORNER KICK` events of the half in the 8-class file. The 8-class file has no team and its own clock: in 132877's 1st half all ten free kicks both files hold lie exactly 1,200 ms later in the 8-class file, so a corner's frame is its time less 1,200 ms, and its team is that of the 12-class event within 2 frames (both corners: a `CROSS` on that frame). The run checks the offset on the free kicks again and refuses if one has no partner. Read with it: of the file's 9 corners only 2 fall in the 1st half; 2 fall in the 2nd half (its clock there is the match clock from 45:00, not checked), and 5 lie beyond the end of the released 2nd half video. So the demo shows 10 free kicks and 2 corners.
- **Per frame of a window** (the kick and 250 frames, 10 s at 25 fps): GSR's players and goalkeepers (`bbox_pitch` bottom middle, `bbox_image`), the direction of travel from 12 frames before to 12 after, the ball from the ball file, and the control of the taking side against the other (60 by 40 grid, 5 m/s, 0.7 s, 0.45 s). Which goal a side defends: the median x of its goalkeeper over the windows. The number: the taking side's mean control over the grid points of the box it attacks, at the kick and as smallest, largest and last value over the window.
- **The number only in the attacking third** (changed after the first run, before the owner saw anything): eight of the ten free kicks are taken from deep, where the box share is near 0 and says nothing. The number is shown only where the ball at the kick lies within 35 m (a third of the length) of the attacked goal line; elsewhere the header says "no box number: ball not in the attacking third". The shading is drawn at 0.75 instead of 0.55, as red on turf read as brown.
- **Written** under `outputs/st2_demo/`: `topview/<set piece>.mp4` and `.png` (the top view with a header and the attribution, no person shown), `index.html` over the top views only, `live/<set piece>.mp4` (the panorama cut to the attacked half with GSR's boxes, above the same top view) with a note to show them live only, `live.html` over the live videos (owner 2026-11-27: "als Demozweck ist das ok zum zeigen. wäre gut beides auf einer Seite zu haben"; the page says at the top that it is for showing live only, not for sending; `index.html` stays the page to send), `set_pieces.csv`, `control.parquet`, `run.json` (commit, defended goals). H.264 through OpenCV where it has it. Every header says "Positions and teams: SoccerTrack v2 annotations, not our detection."

**The run** (2026-11-27 on 1b40f96, 4 minutes 50 on CPU, 37 MB under `outputs/st2_demo/`, nothing committed): 12 set pieces of 251 frames each, every one written as top view (video and still) and live video. The clock check held on 10 of 10 free kicks. Which goal each side defends, by the goalkeepers: left defends x = 0. Looked at, not measured: on the two corners and free kick 11 the ball sits at the flag or the free kick spot, the taker beside it, the players in and around the box; in the live video GSR's boxes sit on the players and the panorama cut shows the attacked half.

| Set piece | Time | Taken by | Ball x at the kick (m) | Box number | Box control at the kick, smallest to largest over 10 s |
|---|---|---|---|---|---|
| 03, corner | 12:36 | right | 0.0 | shown | 44%, 11 to 58% |
| 09, corner | 35:26 | right | 0.0 | shown | 49%, 26 to 54% |
| 11, free kick | 40:14 | left | 80.9 | shown | 56%, 40 to 62% |
| 01, 02, 04 to 08, 10, 12, free kicks | | | 7.4 to 64.1 | none, from deep | |

**What the run says about the demo, a reading and no result:** one half of 132877 gives three set pieces near a box, two of them corners. That is thin for a conversation about set pieces. More would come from the 2nd half (2 corners, its 8-class clock is the match clock and not checked) and from the other train matches (free kicks from BAS only, no corner events; corners would need phase 3's rule). Whether that is needed is the owner's call after looking at the page.

**Tasks:**

- [x] D1: owner decisions (match and half, numbers shown, form, showing outside, the demand check): decided 2026-11-27 as proposed, the demand check's values still open
- [ ] D1: built and run on the decided match (done 2026-11-27, results above), looked at by the owner
- [x] D1: the demand check's values set by the owner (2026-11-27, as proposed)
- [ ] D1: conversations held, the result written here

**Owner decision, 2026-11-28: the next demo only on a chain that is fully ours.** Asked whether a new demo page should be built now or after the R3 training, and told that a second page on GSR would show nothing new and a page on the R3 detector would still take its calibration and teams from GSR, the owner wrote: "lets make the demo when the product is fully ours we can use for commercial use". So no demo between D1 and that point; D1 stays the page for the demand check. What "fully ours" needs, part by part, as the plans stand on 2026-11-28 (the assistant's reading):

| Part | Today | Needed for the demo |
|---|---|---|
| Detection: players, goalkeepers, referees, ball | S2 (research only); R3 training a detector on SoccerTrack v2 labels from the COCO weights | R3 met. Its verdict stays UNVERIFIED through COCO's images, as for every RF-DETR checkpoint: see below |
| Tracking | standalone ByteTrack (`trackers`, Apache 2.0, algorithm MIT) | nothing; already clean |
| Calibration (pitch positions) | own code from clicked marks (step 4); clicks only on 117093 | the owner's clicks on the train and val matches, step 4's bound met |
| Teams | GSR's sides (owner, 2026-11-26) | the team or kit classifier of the labelling plan, its own round; its labels come from GSR's sides on SoccerTrack v2 (CC BY 4.0) |
| Pitch Control | own code (Shaw model) | nothing |
| Set pieces | the dataset's event files | the analyst's times (E1's `setpieces.csv`) or own detection; for a demo on SoccerTrack v2 its CC BY event files are usable input |
| Footage shown | SoccerTrack v2, CC BY 4.0, consent scope UNVERIFIED | the top view (no person shown) is fine with attribution; the panorama with players stays live only until consent is cleared |

**Where "fully ours" cannot be reached as it stands:** every RF-DETR checkpoint, and so the R3 detector, starts from weights trained on COCO, whose images carry no licence for commercial training (`docs/licensing.md`, verdict UNVERIFIED). Removing that means a detector trained without COCO, from scratch or from another base with clean terms, which is far more data and compute than 500 frames. Whether the UNVERIFIED COCO start is acceptable for a commercial product is a licence decision for the owner (L1), best with legal advice; the demo waits on it as much as on the rounds.

**D1 revision 2: layout and the set piece at the kick** (owner, 2026-11-28, before any conversation of the demand check). The owner found the ball too small and the page dated, and asked whether the analysis is useful. The assistant proposed a redesign and four additions, and wrote that a percentage of box control is abstract for coaches, who think in counts and marking. The owner approved the design as proposed ("approved"). This revises D1 for the demand check; it is not the new demo the decision above defers. Still no detection, no ranking, and no set piece is called good or bad. The way it is built: videos rendered by the run as before, with every text, number and curve moved into the page (approach 1). A top view drawn in the browser from position data (approach 2) was held back for the product page, once the chain is fully ours.

*Definitions, fixed before the run.* Pitch metres, the set piece's kick frame, GSR's positions; "attackers" are the taking side, "defenders" the other side.

- **Box counts:** attackers and defenders whose position lies in the penalty box (16.5 m deep, 40.32 m wide, centred on y = 34) and in the six-yard box (5.5 by 18.32 m) of the attacked goal, edges included. Goalkeepers are not counted (role `goalkeeper`).
- **Defensive line:** the distance in metres from the attacked goal line to the second-to-last defender, goalkeeper included (the offside line). No value with fewer than two defenders.
- **Marking:** for each attacker in the box, the distance to the nearest defender who is not a goalkeeper; "marked" within `marked_within_m` metres, 2.0 in `st2_demo` *(proposed by the assistant, approved with the design; the owner's to change)*. Shown: marked of all attackers in the box, and the median distance.
- Shown only for set pieces in the attacking third, as the box number. They describe the dataset's positions; nothing is validated or rated.

*Shown.*

- **Top view:** a larger ball (white, dark edge) with a trail of its last second, a cross on the ball's position at the kick, goalkeepers as squares in their side's colour (no yellow ring that reads as the ball), a slim bar with the set piece and the clock, and one line at the bottom with the framing and the CC BY 4.0 attribution (a video may be passed on without the page). In the panorama, the ball ring is thicker.
- **Page** (`index.html` and `live.html`): dark, one card per set piece. The set pieces in the attacking third come first; the others fold under one toggle. Each card has the video, a panel with the counts and the box number, and the box control over the window as a curve whose marker follows the video. The framing and "not validated" stay on the page.
- `set_pieces.csv` gains `attackers_box, defenders_box, attackers_six, defenders_six, line_height_m, attackers_marked, nearest_median_m`.

*Tasks* (feature branch `feat/d1-demo-redesign`, no new dependency, tests on synthetic data):

- [x] R2.1: `kick_shape` (box and six-yard counts, defensive line, marking) with tests; the new columns written by the run; `marked_within_m` in the config
- [x] R2.2: top view and panorama drawing (ball, trail, kick cross, goalkeeper squares, slim bars) with tests
- [x] R2.3: the page (cards, attacking third first, the panel, the curve following the video) for both pages, with tests
- [x] R2.4: `st2_demo` run again, looked at, the counts of the three set pieces written here

*The run* (2026-11-28 on the branch, 4 minutes 17 on CPU, nothing committed): the same 12 set pieces and box numbers as the first run. Looked at, not measured: the ball, its trail and the kick cross read clearly on a corner frame; the page lists the three set pieces near a box first.

| Set piece | Box control at the kick | Attackers, defenders in the box | Six-yard box | Defensive line | Marked within 2 m | Nearest defender, median |
|---|---|---|---|---|---|---|
| 03, corner, 12:36, red | 44% | 6, 8 | 1 v 3 | 2.1 m | 6 of 6 | 1.05 m |
| 09, corner, 35:26, red | 49% | 6, 8 | 1 v 3 | 2.1 m | 4 of 6 | 1.25 m |
| 11, free kick, 40:14, blue | 56% | 5, 10 | 0 v 0 | 13.65 m | 0 of 5 | 3.4 m |

**A finding for the owner, from this run:** GSR's pitch positions of 132877 lie on a grid of 1.05 m in x and 0.68 m in y (105 and 100 steps over the pitch). So distances take coarse steps: two players one cell apart along x are 1.05 m apart, two cells 2.1 m. With `marked_within_m: 2.0` a defender two cells behind an attacker counts as not marked, one diagonal cell (1.25 m) as marked. The counts at the box edges move by up to a cell too. The 2.0 m stays as approved; whether to change it (for example to 2.1 m, two cells along x) is the owner's call.

## Milestones

- [x] **M1:** Step 0, Eval, A1. Penalty box fixed and measured. Reached with a limit: Step 0 and Eval done (thesis-grade statistics deferred by design), A1 built and measured, but its "done when" is not met (`pc_in_box` bias +0.21 against the GT-teams bound +0.097); the rest sits on the ball / attack direction side
- [x] **M2:** A2, A3. Ball tracker and velocity stable. **Project 2 can start**. Reached: A2 at 28/33 autonomous with 0 off 5 m, the other 5 with one click; A3 velocity estimator built, velocity in time-to-intercept dropped after the diagnosis (zero velocity kept)
- [x] **M3:** A4. Ranking test result. Reached, result not passed: `pc_in_box` median Spearman 0.22, top-3 overlap 0.99 of 3 (chance 0.9)
- [ ] **M4:** A5. Pipeline confirmed to run on non-SoccerNet footage, with a measured error profile. Runs after Project 2, not blocking it. Open: Part 1 and the Pixabay smoke test done (runs end to end, calibration wrong, no Pitch Control); labelled ground truth, domain-shift test and error profile can run on the footage in hand (owner decision 2026-11-24) and wait for its labels. The first measurement on footage outside SoccerNet, a hand check on one full match, is E1 (`docs/plans/product-e1-match-plan.md`, drafted 2026-11-25)

## Handover to Project 2

At M2, stable in `src/<pkg>`: interfaces, ball tracker with velocity and acceleration, player velocity, eval command with room for new metrics. Project 2 lives in the same repo as `src/<pkg>/touch/`.
