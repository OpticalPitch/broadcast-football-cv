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

Product weights follow from labels made on the footage in hand (Project 1 plan, the Training data item and the owner decision of 2026-11-24).

**The footage:** the owner decided on 2026-11-24 that the footage in hand is usable for every model. Its rights are not read, and its licence rows stay UNVERIFIED. So nothing E1 writes (tables, frames, renderings) is committed, and none of it goes into the README, a landing page, a deck, sales material or a customer demo.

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
   - New: fit them on all 33 labelled clips, with the RF-DETR Keypoint pose features of the `nb_rfkp_*` chain, and save them under `weights/touch/` with a card (config, commit, training clips, feature columns).
   - The touch and attribution configs get a `model:` key that loads the saved model and scores clips without labels.
   - To check: whether the kick from the rest has a trained part.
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

- [ ] Resampling to 25 fps at extraction, with tests on synthetic video
- [ ] Windows file written from `setpieces.csv` and the shot table; `touches.csv` optional for `run`
- [ ] Fit, save and apply for the touch classifier and the ranker, with tests on synthetic clips
- [ ] Player boxes from the ND detection pass and ball boxes from the B3 ball box pass over the E1 windows
- [ ] `match:` run kind, resumable, writing `setpieces.parquet`
- [ ] Run on one match; coverage, run time and the hand check written here
- [ ] Demo variant `match`, local only

Order: tasks 1 to 3 do not depend on each other or on ND. They can be built side by side and tested on synthetic clips. Task 4 follows ND step A. Then the run.

Done when: `setpieces.parquet` exists for one full match, its coverage, run time and hand check are written here, and the demo shows it locally.
