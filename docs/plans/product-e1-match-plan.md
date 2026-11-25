# E1: one full match in, one row per set piece out

Drafted 2026-11-23, updated 2026-11-25. **Status: draft.** Values marked *(proposed)* are the owner's to set before the run. E1 measures with an expectation and no pass rule, as NB and NC did.

## Goal

A full broadcast match file goes in. For every corner and direct free kick in it, one row of results comes out, with no label anywhere in the input. The row holds:

- the resting ball and the taker;
- the first contact: player, side and spot;
- Pitch Control at the kick;
- the passes after the kick;
- the pressure at the first reception.

This is the first run of the whole chain on a full match from outside SoccerNet. It is also the first measurement of A5 and milestone M4 (Project 1 plan) on such footage: a hand check, not yet the labelled error profile M4 asks for.

Not in scope: finding the set pieces automatically (E2), the report layout (E3), new metrics, accuracy rounds.

## What the result is, and is not

Every trained part of the chain is research only or UNVERIFIED today, so E1 proves that the pipeline runs end to end. It does not prove a product:

| Part | In E1 | Verdict | Why |
|---|---|---|---|
| Player detector | RF-DETR, A6's S2 weights (named by ND step B, 2026-11-25) | research only | trained on Soccana pseudo-labels |
| Ball detector | Soccana on tiles, the B3 ball box cache's detector (named by ND step B: the full-frame RF-DETR ball track missed the resting ball at most corners) | Blocks, research only | no licence, AGPL base, SoccerNet in training (`docs/licensing.md`) |
| Line segmenter in live calibration | TVCalib's `train_59.pt` with `sn_segmentation` | Blocks, research only | the L1 calibration round (2026-11-25) was **not met**, so no own segmenter replaces it yet |
| Pose | RF-DETR Keypoint Preview (L1 pose round 2) | UNVERIFIED | COCO Keypoints images |
| Touch classifier and attribution ranker | fitted on the 33 SoccerNet clips | research only | derived from SoccerNet video |

Product weights follow from labels made on SoccerTrack v2 (Project 1 plan, the Training data item and the owner decision of 2026-11-25), a panoramic camera, not broadcast.

**The footage:** the owner decided on 2026-11-24 that the footage in hand is usable for every model, and narrowed that on 2026-11-25: the Wyscout clips and the streams are research only, so E1 on a match from them is a research run. So nothing E1 writes (tables, frames, renderings) is committed, and none of it goes into the README, a landing page, a deck, sales material or a customer demo.

## Input

- **The match** *(owner decision before the run)*. The match must not be in A6's dataset, so the detector has never seen it. The footage in hand holds no full match:
  - the Wyscout files are event clips;
  - the streams under `$VIDEO_LOCAL_DIR/streams/` are six windows of 60 s per match.
  
  So the proposal is one full match from the same free-stream source, of a match not under `streams/`, placed by hand under `$VIDEO_LOCAL_DIR/matches/<match>/`.
  - Whether the 2026-11-24 decision covers a newly fetched match from that source, or it needs its own dated decision in L1, is the owner's call.
  - The code downloads nothing.
- **The set pieces:** `setpieces.csv` next to the file, written by hand (about 10 minutes per match), with these columns:
  - `time_s`: the dead-ball moment;
  - `action_class`: `Corner` or `Direct free-kick`.

  Seconds appear in this file only. They are turned into frames at the clip's frame rate on reading, as `stride_s` is in A6.

## Gaps in the code today, one task each

Checked against `main` on 2026-11-25.

1. **Frame rate.** Every frame-based setting assumes 25 fps (README, Limits), and `bfcv.video` cuts frames at the file's own rate. The streams run at 30, 29.97, 58 or 60 fps.
   - *(Proposed:)* the extraction resamples to 25 fps (nearest frame) and records it on the clip's card.
   - The alternative, scaling every frame setting by the rate, touches dozens of configs and is easy to get wrong.
2. **Windows without labels.** Every run kind of the chain takes its windows from `touch_labels.windows` (`data/labels/touch_windows.csv`: `split, clip_id, start_frame, end_frame`). E1 writes the same file per match from `setpieces.csv`, under `outputs/`:
   - Start: the dead-ball frame, which is frame 1 of the clip through `anchor_frame` (A6).
   - End: the start plus the window length, cut at the end of the main-camera shot that holds the kick (the shot table of `bfcv.shots`).
   - Window length *(proposed)*: **520 frames** (20.8 s), the mean of the 33 label windows.
   - Where a run kind reads `touches.csv` outside `bfcv eval`, the file becomes optional for `run` and stays required for `eval`.
3. **Trained models to apply.** The stacked touch classifier (B5) and the attribution ranker are only scored out of fold on labelled clips. Nothing saves a model or applies one to a clip without labels.
   - New: fit them on all 33 labelled clips, with the features of the chain E1 runs, and save them under `weights/touch/` with a card (config, commit, training clips, feature columns). That chain was `nb_rfkp_*` when this was drafted; since ND's fourth arm it is `ndt_rfkp_*` (RF-DETR players, Soccana tile ball, RF-DETR Keypoint pose).
   - The touch and attribution configs get a `trained_model:` section (`save` or `apply`; `model:` is taken by the model settings) that loads the saved model and scores clips without labels.
   - Checked 2026-11-25: the kick from the rest has no trained part (rule settings only, `RestKickConfig`).
4. **Ball and player boxes on new frames.** The ball track reads cached boxes. E1 makes the player boxes with the detection pass of ND step A (Project 2 plan) and the ball boxes with the B3 ball box pass (Soccana on tiles, run kind `ball_box_cache`), both over the E1 windows. By ND step B, confirmed by its fourth arm (2026-11-25: F1 74.4, right player 82.2%, corner kicks 12 of 17 on Body7; 72.3, 81.0% and 12 of 17 on RF-DETR Keypoint, the combination E1 runs).
5. **Calibration.** Live TVCalib on the key frames of each window, every 25th frame carried by the camera motion, as in NC2. It already runs over windows and gets the E1 windows through item 2. `bfcv click` stays the fallback for a set piece whose resting ball is not found. This uses `train_59.pt` (table above) until a later L1 calibration round passes.
6. **One command.** A `match:` run kind runs the stages in the order of the chain. Each stage writes under `outputs/<config>/<stage>/`. The run can be resumed, and when it stops it names the stage that failed. At the end it writes `outputs/<config>/setpieces.parquet`.

## Output

`setpieces.parquet`, one row per set piece:

- `match`, `setpiece_id`, `time_s`, `action_class`
- `ball_source`: `auto`, `click` or `none`
- `attacking_side`
- `taker_track_id`, `kick_frame`
- `first_contact_frame`, `first_contact_side`, `first_contact_x_m`, `first_contact_y_m`
- `pc_in_box`, `pc_mean`, at the kick
- `n_passes` in the window
- `pressure_m` at the first reception
- `runtime_s`

The demo reads the table in a new variant, `match`. It is local only, for the owner, for the reason in "The footage" above.

## Measured on the match

There is no ground truth on the match, so there is no rule. What is measured:

- **Coverage:** for each output column, the share of set pieces where it was produced.
- **Run time:** per set piece and per stage, on the device ND picks.
- **Hand check by the owner:** about one minute per set piece on the video. Three yes-or-no answers go into `checks.csv` next to the match:
  - taker right;
  - first contact side right;
  - first contact player right.

  This gives the first numbers on footage outside SoccerNet, for A5 and M4.

Expectation, no rule:

- Every set piece runs through without a crash.
- The resting ball is found in every set piece, automatically or with one click.
- On the hand check, the first contact side is right more often than "always the defending side" would be.

## Owner decisions before the run

- Which match, and whether fetching it falls under the 2026-11-24 footage decision
- Resampling to 25 fps *(proposed)*
- Window length of 520 frames *(proposed)*
- The device, from the ND timing (ND ran on `cpu`, owner 2026-11-25)
- The detector stages, from the ND result: by the rule fixed before ND step B, RF-DETR for the players and the Soccana tiles for the ball (2026-11-25), confirmed by the fourth arm of ND the same day
- ~~Whether ND measures the RF-DETR detector with RF-DETR Keypoint pose first~~: measured as the third arm of ND step B (2026-11-25), F1 73.4 and right player 82.6% on the pipeline ball, so E1 runs on it

## Tasks

- [x] Resampling to 25 fps at extraction, with tests on synthetic video (2026-11-25: `videos.fps` in a video config; nearest frame of the file, the first frame of the range stays frame 1, `source.json` records `fps_out`; without the key nothing changes. Found on the way: the `source.json` check compared only the keys of the new card, so a clip cut at another rate counted as done; it now compares the whole card)
- [x] Windows file written from `setpieces.csv` and the shot table; `touches.csv` optional for `run` (2026-11-25: `bfcv/match.py`; set pieces numbered by time as `<match>-sp01`, the dead-ball second becomes the anchor frame at the file's rate, the clip runs from it to the end of its main-camera shot through `plan_clips`, the window from frame 1 for the set length, cut at the end of the clip. `touches.csv` was already optional for `run`: a missing file reads as no touch)
- [x] Fit, save and apply for the touch classifier and the ranker, with tests on synthetic clips (2026-11-25: `trained_model.save` and `.apply`, `bfcv/touch/saved_model.py`; the classifier's threshold is picked on inner folds over all groups, as a held-out group gets it; a model fitted with other features or settings is refused; configs `e1_fit_touch` and `e1_fit_attr`, fit below)

Fit, 2026-11-25, CPU, M5 Pro (`weights/touch/e1_fit_touch/`, `weights/touch/e1_fit_attr/`, each with its card; logs in `outputs/e1_fit/`). The held-out run before the fit gives `ndt_rfkp_*` of ND's fourth arm exactly: the same frame scores and touches (detector alone F1 71.5 at ±5) and the same attribution (right player 213 of 263). Saving changes nothing in the run. The classifier is fitted on 17,234 window frames of 33 clips from 9 matches; its threshold, picked on 4 inner folds by match over all 9, is **0.75**. The ranker is fitted on 7,501 candidate rows from the 31 clips that give any (the card lists them). Both cards name commit `193c776`, clean tree. Both are fitted on SoccerNet clips and their labels: research only.

Found while building tasks 1 to 3, for task 5 (not built here):

- **Every run kind of the chain takes its clips from the SoccerNet cohort** (task 4 gave three of them the clip table; task 5 part 1, 2026-11-25, gave it to the rest of E1's chain: camera motion, ball track, pose, touch classifier and ranker, kick from the rest, teams and calibration over the windows, first contact, pass reception, pressure. On a clip table a config that reads the labels is refused with what it reads: the ground-truth ball or boxes, the label homographies, a classifier or ranker without `trained_model.apply`. Every label reader of a run gets an empty label file, so the teams have no ground-truth side and the ball track is written without its score. Tested per run kind on synthetic match clips with SoccerNet and the label reader set to fail; the ball track and the teams also by a run. The `match:` run kind, part 2, is still open) (`_contact_clips`, `discover_setpiece_clips` under `SOCCERNET_LOCAL_DIR`) and several read the clip's `Labels-GameState.json` in `run`: the ball box pass, the ball track (it scores itself against the ground-truth ball as it runs), the pose, the kick from the rest, the teams over the window, the first contact and the pressure. A clip cut from a match file has neither. `trained_model.apply` already reads a clip without a label file; the clip source and the other run kinds are the larger part of task 5 and were not in the gap list above.
- **A dead ball in a close-up.** The clip of a set piece is cut from the main-camera shot that holds its anchor frame. Broadcasts often show the taker in a close-up before a corner; a `time_s` written there gives no clip (`plan_clips` skips it with a message). Either the analyst writes the time on the main camera, or the clip starts at the next main-camera shot. That is a definition for the owner before the run.
- [x] Player boxes from the ND detection pass and ball boxes from the B3 ball box pass over the E1 windows (2026-11-25: a clip table in the `cohort` section, `clips` and `frames_dir`, written by `bfcv.match.write_clip_table` next to the windows, takes the place of the SoccerNet cohort for `detection_cache`, `player_boxes` and `ball_box_cache`. Their clips are then the rows of the table that have a window, their frames those on disk, and no label file is read. Without the keys every config runs as before. Tested on synthetic clips cut from a match, with SoccerNet and the label reader set to fail. The E1 instances of the three configs are written per match by task 5; ball variant `tiles2x`, the one `b3_ball_track_stab` reads. Cost by the earlier runs: the detection pass about 0.37 s per frame on CPU; the B3 tile pass took about 7 hours for both variants over the 33 windows)
- [ ] `match:` run kind, resumable, writing `setpieces.parquet`
- [ ] Run on one match; coverage, run time and the hand check written here
- [ ] Demo variant `match`, local only

Order: tasks 1 to 3 do not depend on each other or on ND. They can be built side by side and tested on synthetic clips. Task 4 follows ND step A. Then the run.

Done when: `setpieces.parquet` exists for one full match, its coverage, run time and hand check are written here, and the demo shows it locally.
