# SoccerTrack v2: panoramic footage with ground truth

Part of A5 (video-agnostic pipeline) and milestone M4 of the [Project 1 plan](project1-pitch-control-plan.md). Drafted 2026-11-25 as a section of A5 there; moved here verbatim on 2026-11-28 when it had grown into its own line of work. References elsewhere to "Project 1 plan, A5, SoccerTrack v2, step N" mean the steps below. The labels it trains on are planned in [labelling-plan-soccertrack.md](labelling-plan-soccertrack.md); the hand work in CVAT is in [../runbooks/soccertrack-labelling.md](../runbooks/soccertrack-labelling.md).

**Status, 2026-11-28:** steps 0 to 3e, teams from GSR, step 4 (calibration from the keypoints and the owner's clicks; bound met on the train and val matches, 0.80 m) and step 5 (round R3, **met**: T2, the first detector of the product path) done. Next, as R3 set it: T2 replaces S2 in the panorama configs (steps 1 to 3e rerun as their own entries), and the test matches 128057 and 132831 are labelled, seeded by T2.

The status line as first written, kept for the record:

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

**Step 4: a calibration from the keypoints alone (drafted 2026-11-26; every value marked *(proposed)* is the owner's to set before it runs).** Decision 6 of the labelling plan (`docs/archive/plans/labelling-plan-soccertrack.md`, owner 2026-11-26): the calibration is measured before any line labels. A fixed rig is calibrated once per installation, so what the product needs is a mapping from points an installer can click, not a live line segmenter. The only such points in the dataset are the 65 keypoints per match. The question: does an own camera model fitted on them alone place players as well as the arm fitted on GSR (step 2b), which the product cannot use?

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

**Step 5: the first product detector, trained on SoccerTrack v2 labels (round R3, drafted 2026-11-27; the values marked *(proposed)* confirmed by the owner on 2026-11-27 as proposed: "passt so"; from here on nothing is changed without a written decision).** The panorama chain detects with S2 of A6 today: research only (Soccana pseudo-labels, Wyscout frames), trained on broadcast, and blind to goalkeepers (step 3d). The labelling plan's phase 2 has labelled 500 train frames and the val match by hand (`docs/archive/plans/labelling-plan-soccertrack.md`, "Labelled anyway, the same day"). The question: does RF-DETR Medium fine-tuned from its COCO weights on these frames alone detect on the panorama at least as well as S2, and find the goalkeepers?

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


**Step 5b: R3 on the test matches (drafted 2026-11-28; every value marked *(proposed)* set by the owner on 2026-11-28 as proposed: "passt so"; from here on nothing is changed without a written decision).** R3 judged T2 on the val match its checkpoint and thresholds were chosen on. The test matches 128057 and 132831 are now labelled (labelling plan, "Test tasks seeded by T2"): this step scores the three systems on them once, with everything fixed, and gives the numbers that may leave the repo.

- **Data** *(proposed)*: a dataset of its own, config `st2_testset` (run kind `soccertrack_dataset` taught a `test` list), from the corrected exports of `test_128057` and `test_132831`: the 240 frames whole, `ignore/test.json`, the two cleaning rules of the labelling plan as on val. No tiles for training, and `st2_dataset` (checksum `a872e5e5…`, pinned by the training) stays as it is. Its own checksum is pinned in the round's config.
- **Systems** *(proposed)*: T0, T1 and T2 exactly as in `st2_r3` (weights pinned by sha256, 1120 px, 1080 px tiles at overlap 0.12, per-class merge at 0.7, T1 and T2 merging person classes across at 0.7, boxes from 0.01).
- **Thresholds fixed, not chosen** *(proposed)*: each system's operating thresholds of R3 on val, written into the config before the run: T0 person 0.61, ball 0.69; T1 0.37, 0.29; T2 0.55, 0.38. No threshold is searched on the test frames (the run kind takes a `thresholds.fixed` table in place of the grid).
- **Metrics:** R3's, with R2's code and rules: AP50 and AP50:95 on `person`, player recall and precision at the operating threshold, goalkeeper recall with the class judged, referee AP50 and recall, ball recall by the centre rule by size bin, ball precision and AP50, ignore regions at a share of 0.5. Per match and both matches pooled *(proposed)*.
- **Pass rule** *(proposed)*: R3's bounds unchanged, T2 against T1 on the two matches pooled (player recall and person AP50 at most 1.0 point under, goalkeeper recall at least 0.80, referee AP50 at most 3.0 points under, ball recall at most 3.0 points under). Per match reported, not judged.
- **The seed tilt, reported with the numbers** *(proposed)*: 78% of the referee labels and 72 of the 201 ball labels are T2's seeds kept unchanged. Next to the referee and ball lines: T2's recall on the labels drawn by hand alone (referees T2 did not propose, balls not kept from a seed), which the tilt cannot raise.
- **Once:** `bfcv run` and `bfcv eval` once, on one commit, the numbers written here whatever they are. Nothing about the systems, thresholds or rules changes after the run without a written decision; a second test read would need new test frames.
- **What the numbers are and are not:** two matches, one of them (132831, 3,840 by 1,504) of a geometry no system was trained on; players and goalkeepers in the MOT box style T2 was trained on, so person numbers at IoU 0.5 read kind to T2; the research systems T0 and T1 are there as references, T1 research only. SoccerTrack v2 is CC BY 4.0, consent scope UNVERIFIED: numbers may be cited, frames and drawings are not shown outside without the attribution and that caveat.
- [x] Step 5b: values set by the owner (2026-11-28, as proposed)
Step 5b as built (2026-11-28, details the assistant's under the owner's go):

- **`st2_testset`:** `soccertrack_dataset` takes a `test` list; a test set writes the whole frames, their labels and `ignore/test.json`, no tiles, its own checksum. The referee cleaning reads each pilot's own seeds (T2's for the test tasks; for every other pilot the same rows as before). Checked: `st2_dataset` rebuilt with the changed code into another folder gives `a872e5e5…` again. Built: 240 frames, 6,171 boxes, 485 `ignore` regions; referee boxes merged 4 (128057) and **20** (132831, a box drawn over a T2 seed that was kept beside it; the rule keeps the drawn one), none dropped as inside a player. Checksum `673f2294b92c78b92577476a50b5fe211cfbecee67a313c7c487d450483805e6`, pinned in `st2_r3_test`.
- **`st2_r3_test`:** `panorama_round` with `split: test`, `thresholds.fixed` (a test split refuses the grid), `by_match` (rows `r3_match`, variant `<system>@<match>`), and `hand_drawn` (labels within 0.5 px of a seed of their frame and class count as kept seeds). The pass rule reads the pooled numbers only. A test checks systems, tiles, floor, match rules and pass rule against `st2_r3`; the thresholds were read off `st2_r3__9c9ea7a24169`.
- [x] Step 5b: the round run once and written here (2026-11-28: **not met**, goalkeeper recall 0.71 against 0.80; results below)

**Step 5b, the result** (2026-11-28; boxes on d603428, clean tree, `mps`, about 15 min per system; eval once on d603428, `outputs/eval/st2_r3_test__d6034280fba8.parquet`). 240 test frames, 120 of 128057 and 120 of 132831: 4,799 players, 480 goalkeepers, 691 referees, 201 balls (131 of them under 8 px). Thresholds fixed from val, as set. These are the numbers that may leave the repo, with the limits below.

| Line, both matches pooled | T0 (COCO) | T1 (S2, A6) | T2 | Bound, T2 against T1 | Met |
|---|---|---|---|---|---|
| Player recall (operating threshold) | 0.832 | 0.928 | **0.970** | not more than 1.0 point under | yes (+4.2) |
| AP50 on `person` | 0.818 | 0.931 | **0.966** | not more than 1.0 point under | yes (+3.5) |
| Goalkeeper recall, class judged | n/a | 0.000 | **0.712** | at least 0.80 | **no** |
| Referee AP50 | n/a | 0.231 | **0.745** | not more than 3.0 points under | yes (+51.3) |
| Ball recall, centre rule | 0.199 | 0.398 | **0.502** | not more than 3.0 points under | yes (+10.4) |

**R3 on the test matches is not met**, by the goalkeeper line alone. Per match, T2 (reported, not judged): player recall 0.966 and 0.974; goalkeeper recall **0.508** (128057) and 0.917 (132831), goalkeeper precision 1.000 and 0.580; referee AP50 0.792 and 0.718; ball recall 0.511 and 0.495. Also reported: AP50:95 on `person` T0 0.626, T1 0.488, **T2 0.762**; person precision 0.794, 0.867, **0.891**; ball precision 0.440, 0.519, **0.815**; ball AP50 0.277, 0.155, **0.485**; T2's ball recall under 8 px 0.313, 8 to 11 px 0.814, 12 to 19 px 0.920.

What it says, and what not:

- **The goalkeeper line fails on one goalkeeper of 128057.** Diagnosis after the run, nothing changed by it: on 128057 T2 calls the right goalkeeper `referee` in 114 of 120 frames and finds the left one as `goalkeeper` in 113. The right goalkeeper wears black, as the referee does; the left one orange. It reads as T2 telling the two classes apart by kit, which no train match showed it in this pairing. On 132831 T2 finds both goalkeepers (0.917), but only 58% of its `goalkeeper` boxes there are goalkeepers (not looked into), and it calls the left goalkeeper `player` in 23 of 120 frames. A goalkeeper class from 500 frames of seven matches does not carry to a kit it has not seen; position on the pitch, which GSR's roles use, is not in the detector.
- **Everything else holds on new matches**, 132831 with a geometry no system was trained on included: players at 97% (T1 93%), the person AP50 3.5 points over T1, the ball 10 points over T1 with 82% precision. Against val (R3) T2 lost 1.3 points of player recall and about 0 of ball recall, so the val numbers were not much optimistic there.
- **T2's referee and ball recall on test cannot be read from these labels.** The referee seeds were T2's referee boxes at its operating threshold 0.55, and the owner kept almost all of them: so the labels T2 finds are about the labels that came from it (referee recall 0.786 against 78% of referee labels from T2's seeds), and the hand-drawn referees are by construction the ones T2 did not find at that threshold (recall on them 0.075). The hand-drawn recall planned here cannot be raised by the seeds, as written, but it is pushed down by them the same way: neither number estimates T2's referee recall on unseen labels. The referee line of the pass rule (T2 51 points over T1) holds by too wide a margin for that to turn it; the absolute referee numbers of T2 on test are not reported outside. The ball is less affected (72 of 201 labels kept seeds; T2 finds 25% of the hand-drawn balls). The goalkeeper, player and person lines use the MOT boxes and GSR's roles and carry no seed tilt. The assistant's mistake in the draft: seeding at the operating threshold makes the tilt total for recall; seeds from a lower threshold, or from another system, would have left a measurable part.
- **A label to check:** on 128057 a person in a pink numbered bib with a ball at the near touch line is labelled `referee` (a T2 seed kept); likely a substitute or ball person, which the label rules leave out. It touches the referee lines only, not the result.
- **Limits:** two matches; players and goalkeepers in the MOT box style T2 was trained on, so person numbers at IoU 0.5 read kind to T2; T0 and T1 are references, T1 research only. SoccerTrack v2 is CC BY 4.0, consent scope UNVERIFIED.
- **Then:** nothing follows by rule; the step set no consequence for "not met". Proposed, for the owner: (a) more goalkeeper variety in train (the 1,178 unlabelled train frames hold the same seven matches and kits, so they would not help; frames with dark-kit goalkeepers would), (b) the goalkeeper decided after the detector, by position and team as GSR does, with the detector's `goalkeeper` and `referee` merged into one candidate class for that step, or (c) T2 used as it is for players, referees and the ball, the goalkeeper taken from (b). Any of these is a new entry with its own round; the test matches are now used and a second read on them would need new test frames.

**Step 6: T2 in the panorama chain, the goalkeeper by a rule (drafted 2026-11-28; owner's choice (c) after step 5b; every value marked *(proposed)* set by the owner on 2026-11-28 as proposed, "passt so"; 6b built and run after 6a).** T2 replaces S2 for players, referees and the ball; the goalkeeper class T2 gets wrong on a goalkeeper in the referee's colour is taken by a rule. Two parts, because they do not depend on each other today: the pipeline merges goalkeepers into players (`class_map` 1 to 0), and the chain's teams come from GSR (`teams.stage: gsr`, owner decision 2026-11-26), so the goalkeeper class changes nothing in positions or Pitch Control until the chain has its own team stage.

*Step 6a: the chain end to end on the test matches with T2 (M4).* The test matches were kept out of every choice of the chain for this (step 4, "Matches"); their labelled frames were used by step 5b, their other frames by nothing.

- **Pipeline** *(proposed)*: config `st2_pipeline_t2`, `l1_rfdetr_medium_a6` with T2's weights (`st2_train_rfdetr_medium.pth`, sha256 `9f6bd180…`), 1120 px, `class_map` {0: 0, 1: 0, 2: 2, 3: 1} (goalkeepers as players, as now), the player merge at 0.7, its tracker, ball stage and Pitch Control unchanged; detection on 1080 px tiles as steps 1 to 3.
- **Calibration** *(proposed)*: the `keypoints` arm, step 4's choice (0.80 m on the train and val matches), from each match's released keypoints; `released` reported beside it. No `gsr_fit` (it fits on GSR, which a product does not have).
- **Teams:** GSR's sides, as decided on 2026-11-26 (a stand-in: the product has no team stage yet).
- **Frames and truth** *(proposed)*: 128057 and 132831, every 1000th frame of both halves as step 2 (about 130 per match), scored against GSR's positions and sides as steps 2 and 3: players matched within 3 m (recall, precision, median error, per pitch third), team purity, Pitch Control against GSR's own over the grid and over each penalty box. S2 (`l1_rfdetr_medium_a6`) on the same frames as the reference arm.
- **Expectation, no pass rule** *(proposed)*: this is M4's measured error profile, as steps 1 to 3 had none. Read: recall within 3 m and Pitch Control on the two test matches, T2 against S2; 132831 (other geometry) apart.
- **Code:** `panorama_positions` takes a list of matches or one config per match *(the assistant's, while building)*; `teams.stage: gsr` is scored on the run's own tables. Run time about 1 h per match per arm on `mps` *(estimate)*.

*Step 6b: the goalkeeper by a rule on T2's boxes.* Not step 3e again: 3e picked the goalkeeper among all about 22 player boxes by position and found 47% of them (amateur goalkeepers leave the box; the side flipped). Here the candidates are T2's `goalkeeper` and `referee` boxes only (3 to 5 a frame), and the rule acts only where T2 finds no goalkeeper.

- **Rule** *(proposed)*: per frame and per half of the pitch (feet through the `keypoints` arm): a T2 `goalkeeper` box at 0.55 or more with its foot in that half is that half's goalkeeper; if there is none, the T2 `referee` box at 0.55 or more whose foot lies in that half's penalty area (16.5 m deep, 40.32 m wide, up to 2 m behind the goal line) and nearest the goal line becomes it; otherwise none. Known risk: at a corner the referee stands in the area; the rule picks him only where T2 also missed the goalkeeper, and then the one nearer the goal line.
- **Truth** *(proposed)*: the MOT boxes with GSR's roles on every labelled frame of `st2_labels` (`derived.parquet`, all ten matches, 2,398 frames), goalkeeper boxes matched at IoU 0.5 with the class judged. T2 run once as R3 runs it on all those frames (about 2.5 h on `mps`).
- **Metrics:** goalkeeper recall and precision, class judged, with and without the rule, per match; how often the rule fires and how often it turns a real referee into a goalkeeper.
- **Bound** *(proposed)*: with the rule, goalkeeper recall at least 0.80 and precision at least 0.90 on each of 118578, 128057 and 132831; the seven train matches reported apart (T2 trained on 500 of their frames). Disclosed: the clash was seen on 128057 before the rule was written, so 128057 reads kind to the rule; no other match shows a goalkeeper in the referee's colour.
- **Why now and not later:** it decides whether T2's goalkeeper class can be trusted once a team stage puts goalkeepers to their side; until then it changes no number of the chain.

- [x] Step 6: values set by the owner (2026-11-28, as proposed; 6b after 6a)
Step 6a as built (2026-11-28, details the assistant's under the owner's go):

- **`st2_pipeline_t2`:** `l1_rfdetr_medium_a6` value for value but for T2's weights, the Pitch Control track name and the output paths (a test checks it). Both arms detect at the pipeline's player threshold 0.25, as steps 1 to 3 did, not at R3's operating thresholds.
- **One config per match and arm:** `st2_chain_t2_<match>` and `st2_chain_s2_<match>` for 128057 and 132831, the same but for the pipeline config and `out_dir` (a test checks it). `panorama_positions` with `teams.stage: gsr` now runs, writing positions without a team stage, but only into an empty `out_dir`; on a folder with tables it stays scored only (`st2_teams_gsr` on step 3d's).
- [x] Step 6a: the runs on the two test matches, numbers written here (2026-11-28, results below)

**Step 6a, the result** (2026-11-28; runs and evals on 9b4d2ec, `mps`, 7 to 8 min per run; `outputs/eval/st2_chain_{t2,s2}_{128057,132831}__9b4d2ec2f26d.parquet`). Both halves, every 1000th frame: 137 frames of 128057 (3,014 GSR players), 135 of 132831 (2,970). GSR timing within 1.3 frames on every run. Teams from GSR, so team errors are not in these numbers.

| | 128057, `keypoints` | 128057, `released` | 132831, `keypoints` | 132831, `released` |
|---|---|---|---|---|
| Players within 3 m, S2 / **T2** | 0.821 / **0.869** | 0.717 / **0.750** | 0.522 / **0.594** | 0.823 / **0.878** |
| Precision (on the pitch, not matched within 3 m), S2 / **T2** | 0.705 / **0.861** | 0.616 / **0.744** | 0.393 / **0.465** | 0.621 / **0.674** |
| Median position error, T2 | 1.07 m | 0.92 m | 1.71 m | 1.15 m |
| Worst third within 3 m, T2 | 0.738 (x 70 m and over) | **0.287** (x 70 m and over) | **0.512** (middle) | 0.736 (x under 35 m) |
| Pitch Control over the grid against GSR's, median, S2 / **T2** | 0.088 / **0.086** | 0.141 / **0.131** | 0.250 / **0.179** | 0.098 / **0.073** |
| over the left box, median, T2 (p90) | 0.001 (0.293) | 0.002 (0.312) | 0.008 (0.173) | 0.001 (0.434) |
| over the right box, median, T2 (p90) | 0.066 (0.478) | 0.311 (0.728) | 0.018 (0.556) | 0.003 (0.291) |

What it says, and what not:

- **T2 is the better detector in the chain on both test matches and both calibrations:** 3 to 7 points more players within 3 m, 5 to 16 points more precision, and Pitch Control as close to GSR's or closer (most on 132831 with `keypoints`, 0.250 to 0.179). Nothing in the chain gets worse by the swap.
- **The calibration decides the error, not the detector, and no arm is right on both matches.** On 128057 `keypoints` (step 4's choice) holds every third (worst 0.74) and `released` fails on the right (0.29 within 3 m); on 132831, the other geometry, `keypoints` is the worse arm (middle third 0.51, median 1.71 m) and `released` holds (worst 0.74). Pitch Control follows the positions: 0.086 against 0.179 over the grid for `keypoints`.
- **GSR is the reference here, and it has its own error.** On 117093 the owner's clicks agreed with the keypoints and put GSR about 2.5 m off in the middle (step 4). So on 132831 a `keypoints` arm far from GSR in the middle may be GSR's error as much as the arm's; without clicked marks on the test matches this cannot be told apart. The numbers bound the chain against GSR, not against the pitch.
- **M4:** the chain runs end to end on footage outside SoccerNet with a measured error profile for detection, positions and Pitch Control, but with GSR's teams, so M4's "done when" stays open until the chain has its own team stage.
- **Proposed next, for the owner:** (a) the 19 marks clicked on 128057 and 132831 (a few minutes each, `st2_marks_<match>` as for train and val), to measure the calibration of the test matches against the pitch, not against GSR; a measurement only, the choice of `keypoints` stays as fixed. (b) Step 6b as set (goalkeeper rule). (c) The team stage on T2's boxes, the one piece of the chain still taken from GSR.
Step 6b as built (2026-11-29, details the assistant's under the owner's go):

- **Boxes:** `st2_gk_t2`, a `soccertrack_seeds` run of T2 exactly as `st2_seeds_t2` (as R3) on all 2,398 labelled frames of the ten matches, from 0.1.
- **Rule and score:** new run kind `goalkeeper_rule` (`bfcv/goalkeeper_rule.py`, config `st2_gk_rule`), scored only: per match the `keypoints` arm from the released files and the keypoints, the rule on the boxes at 0.55, and goalkeeper recall and precision (class judged, IoU 0.5) with and without it against the MOT goalkeeper boxes of `derived.parquet`; the rule's picks, on a goalkeeper or not; the bound on 118578, 128057 and 132831. Every value as set; a test checks the config against them and the boxes' settings against R3's T2.
- [x] Step 6b: the rule, T2 on the labelled frames, numbers written here (2026-11-29: **not met**, 132831's precision 0.592; results below)

**Step 6b, the result** (2026-11-29; T2's boxes on 47edab4, `mps`, 2 h 22 min for 2,398 frames; their counts on 128057 and 132831 equal `st2_seeds_t2`'s; eval once on 47edab4, `outputs/eval/st2_gk_rule__47edab498eb3.parquet`). 478 to 480 MOT goalkeeper boxes per match.

| Goalkeeper, class judged, IoU 0.5 | 118578 (val) | 128057 (test) | 132831 (test) | the seven train matches |
|---|---|---|---|---|
| Recall without / **with** the rule | 0.992 / **0.992** | 0.515 / **0.810** | 0.885 / **0.885** | 0.944 to 1.000, unchanged but 118577 (0.944 to 0.946) |
| Precision without / **with** the rule | 0.983 / **0.983** | 0.992 / **0.965** | 0.592 / **0.592** | 0.948 to 0.994 |
| Rule picks (on a goalkeeper) | 0 | 154 (142) | 0 | 5 on 118577 (1), none elsewhere |
| Bound (recall 0.80, precision 0.90) | met | met | **not met** | reported |

**Step 6b is not met**, on 132831's precision, which the rule cannot touch. What it says, and what not:

- **The rule does what it was written for:** on 128057 it gives back 142 of the goalkeepers T2 called referees, recall 0.515 to 0.810, at 12 wrong picks (precision 0.992 to 0.965). It fires nowhere else but 5 times on 118577 (4 wrong). 128057 reads kind to the rule, as disclosed.
- **132831 fails the other way round.** Diagnosis after the run, nothing changed by it: of T2's 718 `goalkeeper` boxes there at 0.55, 427 lie on the two goalkeepers (green and red) and **262 on field players of the left team, who play in yellow**; 29 on no MOT box. A field kit that looks like a goalkeeper's is called goalkeeper, as on 128057 a goalkeeper in the referee's black is called referee. T2's goalkeeper class reads the kit, in both directions, on kits outside its seven train matches.
- **Consequence:** T2's `goalkeeper` class is not a goalkeeper detector on unseen kits, with or without the rule. Its person boxes are (player recall 0.97 on test, class-blind). The chain does not use the class (goalkeepers are merged into players), so step 6a's numbers stand.
- **Proposed next, for the owner:** take the goalkeeper role out of the detector: `player` and `goalkeeper` as one class, and the role decided where the teams are (the team stage the chain still takes from GSR), from position and team over a track, not from one box's kit. That is the team stage's entry, which M4 needs anyway. A detector trained on more kits is the other way, and needs labels from footage outside the ten matches, which there is none of now.

**Step 7: a team stage on T2's boxes, the goalkeeper decided there (drafted 2026-11-29; owner's go to draft it after step 6b; every value marked *(proposed)* set by the owner on 2026-11-29 as proposed; from here on nothing is changed without a written decision).** The last piece of the chain still taken from GSR. Step 6b showed that T2's `goalkeeper` class reads kits; steps 3 to 3e showed what colour alone does with S2's boxes. This step joins the two things that held up: colour per track for the field players (step 3d, 0.906 with k = 2), and the goalkeeper as the player whose kit is neither team's (Law 4 of the Laws of the Game: goalkeepers wear colours that tell them from the other players and the officials), standing in front of a goal.

- **What is new against steps 3 to 3e:** T2 finds the referees (S2 hardly did: its referees went into the clusters and into Pitch Control as players); T2's referee boxes are left out of the clusters and out of Pitch Control. The goalkeeper is picked per track by kit and position together, not per box by position alone (3e) and not by T2's class (6b).
- **Boxes and tracks** *(proposed)*: T2 through `st2_pipeline_t2` on 1080 px tiles at the pipeline's 0.25, as step 6a; `goalkeeper` merged into players (the class is not used); step 3c's windows (frames *f* - 50 to *f* + 50 in steps of 5) and its ByteTrack settings, a fresh tracker per window.
- **Field teams** *(proposed)*: step 3d's: torso HSV per box (the thesis band), the mean per track, KMeans with k = 2 per half; fitted once more without the goalkeeper tracks once they are picked.
- **Goalkeepers** *(proposed)*: per window and per goal, among the tracks whose mean foot lies in that goal's third (x under 35 m or from 70 m), the track whose mean colour lies farthest from both team centres becomes that goal's goalkeeper, if that distance exceeds the 95th percentile of the field tracks' distances to their own centre in that half; else none.
- **Which team defends which goal** *(proposed)*: per half, in every window frame, the outfield box nearest each goal line votes for its cluster as that goal's defender; the majority over the half decides. A goalkeeper takes the defending side of its goal. (Step 3e read it from the clusters' mean x, which lay 3 m apart and flipped; the deepest outfield player is a defender far more often.)
- **Where it is developed and where judged** *(proposed)*: run on 117093 (train, steps 3 to 3e's match, so the numbers compare) and 118578 (val) first, with every value above fixed; nothing is tuned there; if it fails there, the step stops and a written decision says what changes. Then judged once on the test matches 128057 and 132831, every 1000th frame of both halves as step 6a, `keypoints` and `released` as there.
- **Metrics:** team purity of field players and of goalkeepers (GSR roles and sides, matched within 3 m as before); goalkeepers picked, right and wrong; the defender vote per half, right or not; Pitch Control against GSR's over the grid and each box, next to step 6a's numbers with GSR's teams (what right teams give on the same boxes).
- **Pass rule on each test match, `keypoints` arm** *(proposed)*: field player purity at least 0.90; goalkeeper purity at least 0.85; Pitch Control over the grid, median, at most 0.05 above step 6a's with GSR's teams.
- **Cost:** about 21 detector frames per scored frame, as step 3c (1.5 h on CPU for 131 frames); on `mps` about 30 min per match *(estimate)*, 2 h for the four matches.
- **If it fails:** the next way is learned, not one more rule: an embedding of torso crops trained on SoccerTrack v2's boxes with GSR's sides as pairs (same team or not within a frame), clustered per match, so it does not learn the kits themselves. Its own entry.
- [x] Step 7: values set by the owner (2026-11-29, as proposed)
Step 7 as built (2026-11-29, details the assistant's under the owner's go):

- **Configs** `st2_teams_t2_<match>` for 117093, 118578, 128057 and 132831: step 6a's frames, T2 boxes and arms, step 3d's team section with `goalkeepers.by_kit` in place of `model_class` (tests check both).
- **In the run** (`_panorama_track_teams`, `soccertrack_positions.kit_keepers`, `defending_clusters`): the tracks' feet go to the pitch by the `keypoints` arm (also for scoring `released`: the goalkeeper and the vote are chosen once, on step 4's arm); the colour threshold is the 95th percentile over every track of the half with a cluster, the goalkeeper candidates included (a few among hundreds). If both goals' votes name the same cluster, the goal with the clearer majority keeps it and the other takes the other cluster; `teams_card.json` records the threshold, the windows with a goalkeeper per goal, the votes and whether they agreed.
- **In the eval:** goalkeepers picked and their precision and recall against GSR's roles (step 3e's rows); `defender_right_<half>`, the voted defender of the goal at x = 0 against the side whose GSR goalkeeper stands nearer it; Pitch Control from the same boxes with GSR's teams as variant `<arm>_gsr_teams`, the reference of the pass rule; the pass rule rows on `keypoints`.
- **Run time, corrected:** the draft's 30 min per match was wrong: 21 detector frames per scored frame at about 3 s each on `mps` (step 6a: 137 frames in 415 s) is about 2.4 h per match, about 5 h for the two development matches and 5 h for the test.
- [x] Step 7: built; run on 117093 and 118578, numbers written here (2026-11-29: **fails on both development matches; stopped before the test matches**, results below)

**Step 7 on the development matches, the result** (2026-11-29; runs on 769d223, `mps`, 72 min per match, not the corrected 2.4 h; evals on 10b86c3, `outputs/eval/st2_teams_t2_{117093,118578}__10b86c334a39.parquet`; the first eval of 117093 on 769d223 wrote its table and then failed printing it, step 7's pass rule rows sharing metric names with the teams rows, fixed in 10b86c3, numbers unchanged). 137 and 140 frames.

| `keypoints` arm (`released`) | 117093 (train) | 118578 (val) | Bound |
|---|---|---|---|
| Field players right | 0.838 (0.901) | **0.907** (0.911) | at least 0.90 |
| Goalkeepers right | 0.335 (0.449) | 0.435 (0.512) | at least 0.85 |
| Goalkeepers picked: precision, recall | 0.954, 0.288 | 0.879, 0.238 | |
| Defender vote right, 1st / 2nd half | 1 / 0 | 1 / 0 | |
| Pitch Control over the grid, median | 0.375 | 0.268 | |
| the same boxes with GSR's teams | 0.097 | 0.108 | |
| above GSR's teams | 0.278 | 0.159 | at most 0.05 |
| over the left / right box, median | 0.706 / 0.285 | 0.171 / 0.461 | |

**Step 7 fails on both development matches**, so by the rule set it stops here: the test matches were not run and stay unused by it.

- **The goalkeeper by kit is precise but rare:** 88 to 95% of the picks are goalkeepers, but they cover 24 to 29% of the goalkeeper frames; per half a goal gets a pick in 13 to 25 of about 70 windows on one side and 48 to 59 on the other. The goalkeepers' torso colour lies within the spread of the field tracks often enough that the 95th percentile keeps them out.
- **The defender vote fails because of that,** right in every first half and wrong in every second half on both matches, and the two goals' votes never agreed (in all four halves both goals voted the same cluster; the tie rule decided). Read after the run on the scored frames: the deepest box at a goal that the rule did not pick is a GSR goalkeeper in 30% to 90% of the frames (per goal and half) and otherwise often a person matched to no player (off the pitch, an official). So the vote mostly measured which kit the unpicked goalkeepers resemble, the failure of step 3e moved into the vote.
- **Field players are where step 3d had them:** 0.84 to 0.91, T2 leaving the referees out moved little. Colour of torso crops per track holds about 0.9 on this rig and no more.
- **What it says:** rules on colour clusters do not give the teams or the goalkeepers on this camera, with S2's boxes (steps 3 to 3e) or with T2's (step 7). The chain's teams stay GSR's.
- **Proposed next, for the owner, as the step had set for this case:** a learned team signal: an embedding of torso crops trained on the seven train matches with GSR's sides as pairs (same team or not within a frame), clustered per match, so it learns to separate kits rather than the kits themselves; the goalkeeper then as the track far from both clusters in that embedding, and the vote taken only after the goalkeepers are out. Its own entry, values the owner's; developed on train and val, judged once on the test matches, which are still unused for teams.
- [ ] Step 7: judged once on 128057 and 132831 (not run: stopped on the development matches)

**Step 8: a learned team embedding, the goalkeeper decided in it (drafted 2026-11-29; owner's go of 2026-11-29 to draft it as step 7 had set for its failure; every value marked *(proposed)* set by the owner on 2026-11-29 as proposed, "passt alles so"; from here on nothing is changed without a written decision).** Steps 3b to 3e and 7 put rules on colour features and stopped at about 0.9 for field players and under 0.66 for goalkeepers; step 3's DINOv2 embedding did not split the teams at all on boxes this small (labelled boxes are 46 by 20 px at the median, 34 px high at the 10th percentile). This step learns the feature: a small network trained so that, within one frame of one match, crops of the same kit lie close together and crops of different kits far apart. It is never told which kit is which, so what it can learn is to tell kits apart, which is what a new match needs; the split per match stays unsupervised (KMeans with k = 2, as step 3d). The goalkeeper is the track far from both team clusters in that feature, and step 7's defender vote is taken only once the goalkeepers are out of it.

- **What it learns from** *(proposed)*: the labelled frames of the seven train matches (117092, 117093, 118575, 118576, 118577, 128058, 132877): 1,678 frames, 33,560 player and 3,356 goalkeeper boxes, the MOT boxes with GSR's roles and sides (`outputs/st2_labels/derived.parquet`), plus the referees of the 500 hand-labelled train frames (phase 2, about 3 a frame). Five groups per match: field `left`, field `right`, goalkeeper `left`, goalkeeper `right`, referee. A match's labelled frames all lie in one half (step 0: every MOT clip is a cut of one half), so a side is one kit throughout.
- **Why goalkeepers are their own group, not their side's:** a goalkeeper's kit differs from its team's by Law 4. Putting them together would ask the feature to learn which kits belong to one club, which nothing in the appearance shows. Which team a goalkeeper plays for is decided by the goal it stands in (below).
- **The loss** *(proposed)*: supervised contrastive loss (SupCon, Khosla et al. 2020, temperature 0.1) with the groups as labels and positives and negatives only within one match: a batch is 8 frames of one match (about 190 crops). Two matches are never compared, so two clubs in white are not pushed apart, and no kit is learnt as a team.
- **Augmentation** *(proposed)*: per batch, one random hue rotation (full circle) and one saturation and one value scale (0.6 to 1.4 each) for every crop of the batch, so the relations within the frame stay and the seven matches' kits stand for many more pairs; per crop, a horizontal flip, the box shifted and scaled by up to 10%, a slight blur. Seed 42.
- **Model and input** *(proposed)*: own small CNN trained from scratch (4 conv blocks of 32, 64, 128 and 128 channels, global average pooling, 64-d output, unit norm; about 0.3 M parameters) on the whole box resized to 64 by 32 px: shirt, shorts and socks, of which the torso band of steps 3b to 7 is a part. No pretrained weights, so the only data in the weights is SoccerTrack v2 (CC BY 4.0, consent scope UNVERIFIED). Not chosen: a head on frozen DINOv2-small (step 3: its features at this size did not split kits about two standard deviations apart in Lab L, and a head cannot add what is not there); a re-identification model (it learns persons, not teams, and the usual weights come from Market-1501 and similar sets, Blocks or UNVERIFIED).
- **Training** *(proposed)*: AdamW, learning rate 1e-3 with a cosine schedule, weight decay 1e-4, 40 epochs, `mps`; no model is selected on a number: the last epoch is the model. About 10 min per model *(estimate)*.
- **Stage A, the feature alone, on MOT boxes, no detector** *(proposed)*: leave one match out over the seven train matches (seven models), each scored on its held-out match's labelled frames. A track there is one MOT track over 5 consecutive labelled frames (4 s, about step 3c's window), its feature the unit-norm mean of its crops'. Read per held-out match: field player purity of KMeans k = 2 over the tracks; the goalkeepers against field players on the outlier score (cosine distance to the nearer team centre), as ROC AUC; both also for step 3d's torso HSV mean on the same tracks, the reference. The goalkeeper threshold τ is fixed here and only here: the outlier score that gives the highest mean goalkeeper F1 over the seven held-out matches, picking per window and goal as in the chain below. Then the model trained on all seven is scored the same way once on 118578, reported.
- **Gate after stage A** *(proposed)*: the learned feature goes into the chain only if, averaged over the seven held-out matches, its field purity and its goalkeeper AUC are both above the HSV reference's. Otherwise the step stops there and a written decision says what changes.
- **In the chain** *(proposed)*: step 7 value for value (T2 through `st2_pipeline_t2` at 0.25 on 1080 px tiles, `goalkeeper` merged into players, T2's referees left out, step 3c's windows and ByteTrack, KMeans k = 2 per half, every 1000th frame of both halves, the `keypoints` arm for picks and vote, `released` scored beside it, step 7's metrics and its `<arm>_gsr_teams` reference), but each track's colour replaced by its mean feature, and the goalkeeper decided in three passes per half:
  1. per window and goal, among the tracks whose mean foot lies in that goal's third (x under 35 m or from 70 m), the one with the largest outlier score is that goal's goalkeeper if the score is at least τ;
  2. per goal, the mean feature of those picks is its goalkeeper's kit; in each window without a pick, the track in that goal's third nearest to that kit becomes the goalkeeper if it lies nearer to it than to both team centres. A goalkeeper keeps its kit for a half, and step 7's picks were precise and rare (88% to 95% right, 24% to 29% of the goalkeeper frames);
  3. the team centres fitted again without the goalkeeper tracks; then step 7's defender vote, the outfield box nearest each goal line, now with the goalkeepers out of it; a goalkeeper takes the side that defends its goal.
- **Matches and order** *(proposed)*: stage A; then the chain on 118578 (val, the one development match the feature has not seen) and 117093 (train: its kits trained the feature, so reported only, next to steps 3 to 7 on the same match). If 118578 misses any of the pass rule's three values, the step stops before the test matches and a written decision says what changes. Then 128057 and 132831, once.
- **Pass rule on each test match, `keypoints` arm** *(proposed)*: step 7's, unchanged, so the two steps answer the same question: field player purity at least 0.90, goalkeeper purity at least 0.85, Pitch Control over the grid, median, at most 0.05 above the same boxes with GSR's teams. Those values were set before step 7 ran.
- **Disclosed:** 118578 is not clean for this design. Pass 2 and the vote after the goalkeepers were written after step 7's numbers on 117093 and 118578; nothing in it is fitted on them. The test matches have been used for teams by no step; their labelled frames were seen by steps 5b and 6b (detector and goalkeeper class), not by a team choice. Training crops come from the JPEGs of `st2_labels`, the chain's from the decoded video: a small shift in compression, not measured.
- **Code** *(the assistant's, while building)*: a run kind for the feature (crops from the `st2_labels` images into a crop table with its checksum, the seven leave-one-out models and the final one, weights under `weights/teams/` with a card holding commit, crop checksum and sha256; its eval is stage A and writes τ into the card, from where the chain configs pin it). `panorama_positions` gets `teams.stage: learned` with the weights pinned by sha256 and `goalkeepers.by_embedding`. torch is a core dependency and the network is own code, so no new group; a row for the trained weights in `docs/licensing.md` in the build PR. The chain runs write T2's window boxes and tracks to their `out_dir`, so a later variant needs no detector run.
- **Cost** *(estimate)*: stage A eight models, about 1.5 h on `mps`; the chain 72 min per match as step 7, about 2.5 h for 118578 and 117093 and 2.5 h for the test matches, started detached.

- [x] Step 8: values set by the owner (2026-11-29, as proposed)
Step 8, stage A as built (2026-11-29, details the assistant's under the owner's go):

- **Config and code:** `st2_team_feature`, run kind `team_feature` (`bfcv/team_feature.py`); a test checks the config against the values above. `bfcv run` cuts every box once (1.25 times the box, so the shift and scale of the augmentation stay inside the crop; the network sees the box itself at 64 by 32), trains the seven leave-one-out models and the final one on `mps`, and writes the held-out matches' features; it resumes over finished models. The referees are the pilots' corrected exports cleaned by R3's two rules (`st2_dataset`), as in R3's dataset. The final model goes to `weights/teams/st2_team_feature.pt` with a card (commit, crop checksum, sha256, settings); a licence row is in `docs/licensing.md`.
- **Stage A in the eval:** feet through the `keypoints` arm of each match for the goal's third. Field purity is read on the first KMeans fit over all tracks for both features (the gate's number, the same setting for both) and, for the learned feature, also after refitting without the picks (reported). The AUC uses the outlier score of the first fit. HSV distances are Euclidean in OpenCV HSV, as step 7; the learned ones cosine. τ is tried from 0.01 to 1.00 in steps of 0.01, the smallest on a tie; the folds' τ is applied to the final model and written into its card, from where the chain configs will pin it.
- **Known limit of τ:** in stage A every window holds both goalkeepers' MOT tracks and no other persons, so a low τ costs little there; in the chain a window may lack the goalkeeper (not detected) or hold a person T2 did not call a referee. Pass 1 then picks the farthest track all the same if τ is low. This is how the step was set; it is read on 118578 before the test matches.
- **Smoke check of the code, not a result:** before the run the run kind was tried once on two train matches and 118578 at 1 epoch (outputs deleted). Nothing was changed after it but a contiguous input tensor (an `mps` error) and the silencing of NumPy's false floating point warnings under Apple's Accelerate.
- [x] Step 8: stage A built and run, τ fixed, numbers written here (2026-11-29: **gate not met**, on 117092 alone; results below)

**Step 8, stage A, the result** (2026-11-29; run on ae331fb, clean tree, `mps`, 27 s for the crops, about 3 min per model, 24 min for the eight; eval on ae331fb, `outputs/eval/st2_team_feature__ae331fb08d6b.parquet`; final model `weights/teams/st2_team_feature.pt`, its card holds τ). 43,585 boxes of 1,918 frames (the seven train matches and 118578; referees on the 500 hand-labelled train frames). Per match 1,056 tracks of 5 labelled frames, 96 of them goalkeepers. The train matches each scored by the model that did not see them; 118578 by the final model.

| | 117092 | 117093 | 118575 | 118576 | 118577 | 128058 | 132877 | mean of the seven | 118578 (val) |
|---|---|---|---|---|---|---|---|---|---|
| Field purity, HSV / **learned** | 0.880 / **0.694** | 0.916 / **0.933** | 0.997 / **0.998** | 0.964 / **0.982** | 0.985 / **0.985** | 0.996 / **1.000** | 0.976 / **0.979** | 0.959 / **0.939** | 0.984 / **0.999** |
| Goalkeeper AUC, HSV / **learned** | 0.997 / **0.894** | 0.867 / **1.000** | 0.989 / **0.999** | 0.984 / **1.000** | 0.886 / **0.980** | 0.966 / **1.000** | 0.934 / **0.998** | 0.946 / **0.982** | 0.914 / **1.000** |
| Goalkeeper picks at τ: precision, recall | 0.688, 0.688 | 1.000, 0.990 | 0.990, 0.990 | 1.000, 0.885 | 0.865, 0.865 | 1.000, 1.000 | 1.000, 0.958 | | 1.000, 1.000 |

- **τ = 0.01**, the lowest value of the grid (mean goalkeeper F1 over the folds 0.922): on MOT boxes the farthest track in a goal's third is nearly always its goalkeeper, so pass 1 picks in every window. The known limit written above applies: in the chain this τ never declines a pick.
- **The gate is not met**, on field purity: 0.939 against HSV's 0.959. The goalkeeper half holds (0.982 against 0.946). Both are carried by one match: on 117092 the learned feature falls to 0.694 (HSV 0.880) and its goalkeeper AUC to 0.894 (HSV 0.997). On each of the other six held-out matches the learned feature is at least HSV's on field purity (0.933 to 1.000 against 0.916 to 0.997) and above it on the goalkeepers (0.980 to 1.000 against 0.867 to 0.989); on 118578 it gives 0.999 and 1.000.
- **Read after the run, nothing changed by it:** 117092 is the match reported apart since step 0 (3840 by 1906, a floodlit night match stitched from two cameras, calibration error three times 117093's). Its boxes are the smallest (41 px median against 44 to 51 px) and its kits are dark and pale with little colour (torso saturation 49 and 19 against 63 to 158 on the others, value 93 and 146). The six matches the model learned from have none of that; HSV separates the two kits by brightness. So the held-out estimate says the feature does not carry to a camera and light it has not seen. That bears on 132831, the other test match of another geometry (3840 by 1504).
- **By the rule set, the step stops here:** the chain was not run; 118578 and the test matches stay unused by it. A written decision says what changes.

**Decision (b), owner 2026-11-29 ("b"), written before the rerun:** one change, then stage A again on all seven held-out train matches with the same gate, τ fixed the same way; everything else as set. Config `st2_team_feature_b` (`st2_team_feature` stays as run, the record of the failed gate):

- **The change:** the augmentation covers a darker camera with paler kits and smaller boxes. Per batch, saturation scaled from 0.2 (was 0.6) to 1.4 and value from 0.4 (was 0.6) to 1.4; per crop, with probability 0.5, the box shrunk by a factor from 0.6 to 1 and grown back to 64 by 32 (a box of about 28 to 46 px where the train boxes are 44 to 51 px at the median). A test checks that the config differs from `st2_team_feature` in nothing else.
- **Disclosed:** written after 117092's numbers were seen, so its fold reads kind now; the six other folds and 118578 less so (the change was not chosen on them). The test matches stay unused for teams. If the gate holds, the chain runs as set, with the τ of this run.
- **If it fails again:** the step stops, and the next written decision is between the learned feature next to HSV (option (c)) and leaving the learned team stage.

- [x] Step 8, decision (b): stage A again, numbers written here (2026-11-29: **gate not met again**, field purity; results below)

**Step 8, decision (b), the result** (2026-11-29; run on ac5e6e1, clean tree, `mps`, about 3 min per model; the crops identical to the first run, checksum `6e79f6aa0422`; eval on ac5e6e1, `outputs/eval/st2_team_feature_b__ac5e6e169a93.parquet`; final model `weights/teams/st2_team_feature_b.pt`). HSV's numbers are the first run's (same tracks).

| learned, first run / **(b)** (HSV) | 117092 | 117093 | 118575 | 118576 | 118577 | 128058 | 132877 | mean of the seven | 118578 (val) |
|---|---|---|---|---|---|---|---|---|---|
| Field purity | 0.694 / **0.743** (0.880) | 0.933 / **0.907** (0.916) | 0.998 / **0.999** (0.997) | 0.982 / **0.948** (0.964) | 0.985 / **0.985** (0.985) | 1.000 / **0.999** (0.996) | 0.979 / **0.979** (0.976) | 0.939 / **0.937** (0.959) | 0.999 / **0.995** (0.984) |
| Goalkeeper AUC | 0.894 / **0.958** (0.997) | 1.000 / **1.000** (0.867) | 0.999 / **1.000** (0.989) | 1.000 / **1.000** (0.984) | 0.980 / **0.979** (0.886) | 1.000 / **1.000** (0.966) | 0.998 / **1.000** (0.934) | 0.982 / **0.991** (0.946) | 1.000 / **1.000** (0.914) |
| Goalkeeper F1 at τ | 0.688 / **0.904** | 0.995 / **0.995** | 0.990 / **0.995** | 0.939 / **0.939** | 0.865 / **0.859** | 1.000 / **1.000** | 0.979 / **0.962** | 0.922 / **0.951** | 1.000 / **1.000** |

- **τ = 0.16** (mean goalkeeper F1 over the folds 0.951), no longer the grid's lowest value.
- **The gate is not met again**, on field purity: 0.937 against HSV's 0.959. The change helped 117092 (0.694 to 0.743, still far under HSV's 0.880) and cost 117093 (0.933 to 0.907) and 118576 (0.982 to 0.948), both now under HSV.
- **The goalkeeper half got better and holds everywhere but on 117092's AUC:** mean AUC 0.991 against HSV's 0.946, F1 at τ 0.86 to 1.00 on every held-out match (117092 0.69 to 0.90), 1.000 on 118578.
- **What it says:** on MOT boxes, track colour already splits the two field teams about as well as anything here (HSV 0.88 to 1.00); the learned feature does not beat it there across cameras. Where the learned feature is clearly better is the goalkeeper, the very part step 7 failed on (its picks found 24% to 29% of the goalkeepers).
- **By the rule set, the step stops here.** The next written decision is between the learned feature next to HSV (option (c)) and leaving the learned team stage, as set for this case.

**Decision (c), owner 2026-11-29 ("ja"), written before anything of it is built or run:** the learned feature next to HSV, each where stage A showed it holds. Written after both stage A runs were seen; the chain's development and test matches are unused by it.

- **Field teams:** HSV per track, step 7 value for value (torso HSV mean per track, KMeans k = 2 per half, step 3c's windows and ByteTrack, T2's boxes at 0.25, T2's referees left out).
- **Goalkeepers:** the learned feature of decision (b) (`weights/teams/st2_team_feature_b.pt`, sha256 `43f079b5f287…`, pinned in the configs), each track's feature the unit-norm mean over its boxes in the window; KMeans k = 2 on the half's track features for the team centres of this feature; passes 1 and 2 as set above with τ = 0.16 (decision (b)'s, pinned) and the goal thirds of step 7.
- **Then as set:** the HSV clusters fitted again without the goalkeeper tracks; step 7's defender vote with the goalkeepers out; a goalkeeper takes the side that defends its goal.
- **Matches, order, pass rule:** as set for step 8: 118578 gates (any of the three values missed there stops the step before the test matches), 117093 reported, then 128057 and 132831 once; step 7's pass rule on the `keypoints` arm (field players at least 0.90, goalkeepers at least 0.85, Pitch Control over the grid at most 0.05 above GSR's teams). Configs `st2_teams_feat_<match>`, step 7's `st2_teams_t2_<match>` but for `goalkeepers.by_feature` and `out_dir`.
- **Known risk, disclosed:** step 7's HSV field purity in the chain was 0.84 on 117093 and 0.91 on 118578; right goalkeepers do not lift that by much, so the 0.90 can fail even if the goalkeepers hold.

Step 8, decision (c) as built (2026-11-29, details the assistant's under the owner's go):

- **Configs** `st2_teams_feat_<match>` for 117093, 118578, 128057 and 132831: step 7's `st2_teams_t2_<match>` with `goalkeepers.by_feature` (the `team_feature` config, the model's sha256 and τ pinned) in place of `by_kit`, and their own `out_dir`; a test checks that nothing else differs. The run refuses a model whose sha256 or card τ is not the pinned one.
- **In the run** (`_panorama_track_teams`, `team_feature.window_keepers`): every player box of a window is cut and embedded as in stage A, a track's feature is the unit-norm mean over its boxes in its window; the goalkeeper picks use the `keypoints` arm's feet, as step 7. `teams_card.json` records τ in place of step 7's colour threshold. The eval is step 7's unchanged.
- **Not built:** the cache of T2's window boxes named in the draft's code note; the detector runs again per match (about 72 min, as step 7).

- [x] Step 8, decision (c): built; the chain on 118578, numbers written here (2026-11-29: **118578 misses the gate**, goalkeepers 0.62 and Pitch Control +0.086; 117093 still running when this was written)

**Step 8, decision (c) on 118578, the result** (2026-11-29; run on d81e2b9, clean tree, `mps`, about 2 h, the embedding of every window box included; eval on d81e2b9, `outputs/eval/st2_teams_feat_118578__d81e2b944913.parquet`). 140 frames, as step 7.

| `keypoints` arm (`released`) | step 7, by kit | **step 8 (c), by the learned feature** | Bound |
|---|---|---|---|
| Field players right | 0.907 | **0.907** (0.912) | at least 0.90: met |
| Goalkeepers right | 0.435 | **0.621** (0.529) | at least 0.85: **not met** |
| Goalkeepers picked: precision, recall | 0.879, 0.238 | **0.990, 0.453** | |
| Defender vote right, 1st / 2nd half | 1 / 0 | **1 / 1** | |
| Pitch Control over the grid, median | 0.268 | **0.194** | |
| the same boxes with GSR's teams | 0.108 | 0.108 | |
| above GSR's teams | 0.159 | **0.086** | at most 0.05: **not met** |

- **118578 misses two of the three values, so by the rule set the step stops before the test matches**; 128057 and 132831 stay unused for teams.
- **What got better against step 7, on the same boxes:** the picks are nearly always right (precision 0.99) and twice as many (recall 0.45 against 0.24); the defender vote is right in both halves now (step 7 failed every second half); Pitch Control comes from 0.27 to 0.19 above nothing, from +0.16 to +0.09 above GSR's teams.
- **What still fails:** one goal per half. The goal at x = 0 gets a pick in 42 of 70 windows in the 1st half and 16 of 70 in the 2nd, the other goal in 66 of 70 both times. Read after the run: GSR's goalkeeper stands in that goal's third in 99% and 84% of the frames, so position does not explain the gap; the learned feature or T2's boxes of that goalkeeper do. An unpicked goalkeeper takes a team cluster by colour, which is wrong about half the time, hence 0.62.
**Step 8, decision (c) on 117093, reported** (2026-11-29; run on d81e2b9, eval on b1d9ead, docs-only commits between, `outputs/eval/st2_teams_feat_117093__b1d9ead10ae9.parquet`; 137 frames). `keypoints` arm: field players 0.839 (step 7: 0.838), goalkeepers **0.177** (step 7: 0.335), picks precision 1.000, recall 0.386 (step 7: 0.954, 0.288), defender vote right 1st half, wrong 2nd half (both votes named the same cluster in both halves), Pitch Control over the grid 0.440 against 0.097 with GSR's teams (step 7: 0.375). Worse than step 7 on this match.

**Diagnosis after both runs, read only, nothing changed by it** (scripts outside the repo, on 118578):

- **Per box on the scored frames the feature works:** where T2 has a box within 3 m of GSR's goalkeeper, that box is the farthest from both team centres among the boxes in its goal's third in 81% to 86% of the frames at the left goal, with a score above τ (median 0.39 to 0.54).
- **Per track in the chain it does not:** the run's tracks (ByteTrack on T2's boxes, every 5th frame over 4 s) are fragmented and switch identities; 12 windows gave about 58 tracks each for about 25 persons, and a picked track's mean x lies up to 25 m from where its box stands at the scored frame. The pick then falls on a fragment or a mixed track, often one with no box at the scored frame. Stage A had clean MOT tracks, so it never saw this. The card counting one goal's picks and the scored frames marking the other's (seen in both first halves) comes from that, not from a fault in the pick code.
- **At the right goal of 118578 the box itself is often missing or misplaced:** a T2 box within 3 m of the goalkeeper in 49% (1st half) and 71% (2nd half) of the frames, in the third where the `keypoints` arm places all players worst on this match (66% within 3 m). No team stage mends that.
- **118578 is no longer a clean gate:** stage A twice, decision (c) and this diagnosis were all read on it. Any further variant can be judged only on the test matches.

- [ ] Step 8, decision (c): judged once on 128057 and 132831 (not run: the gate failed on 118578; step 8 closed)

**Step 8 closed (owner, 2026-11-29: "ja mach das", after the diagnosis; option (2)).** No learned team stage goes into the chain. The chain's teams stay GSR's for research and the demo; that is a stand-in, not a product function, since customer footage has no GSR. What step 8 leaves: a kit feature that finds the goalkeeper per box (stage A, and the diagnosis on 118578), and the finding that the chain's tracks (fragments, identity switches) and the calibration at the goals, not the team feature, limit an automatic team stage on this camera. M4 stays open. Next: step 9, teams with a human in the loop.

**Step 9: teams checked by a person, per set piece (drafted 2026-11-29; owner's go of 2026-11-29 to draft it; every value marked *(proposed)* set by the owner on 2026-11-29 as proposed, "passt so"; from here on nothing is changed without a written decision).** The product needs teams where it reports, at the set pieces (E1: one row per set piece; D1: Pitch Control at set pieces), not on every frame. An analyst who checks the teams on one frame per set piece, from pre-labels that are about 0.9 right, fixes a few boxes in seconds. The question: how long does that take per set piece and per match, and is Pitch Control from the corrected teams as close to GSR's as with GSR's own teams on the same boxes?

- **Frames** *(proposed)*: every set piece of both halves of the test matches 128057 and 132831: the free kicks of the 12-class events, and the corners of the 8-class file where a match has one (132831), at the event frame, as D1 reads them. About 10 to 30 frames per match. The test matches are still unused for teams by any choice; GSR is not shown in the tool.
- **Pre-labels** *(proposed)*: T2 through `st2_pipeline_t2` on 1080 px tiles at 0.25, as steps 6a to 8. Field teams by HSV per track over the event frame plus and minus 50 frames, in steps of 5 (step 7's track stage), KMeans k = 2 per half over that half's set pieces. Goalkeepers per box on the event frame by the learned feature of step 8 (`st2_team_feature_b`): per goal third the box farthest from both team centres, if at least τ = 0.16 (the per-box use the diagnosis found to work). T2's referees shown apart.
- **The tool** *(proposed)*: `bfcv teams <config> <match>`, an OpenCV window like `bfcv click`: the event frame with every box coloured by its label (team A, team B, goalkeeper A, goalkeeper B, referee or other). A click on a box cycles its label; one key per half says which colour is the home team; one key confirms the frame and moves on. The tool logs the seconds per frame and every change. It does not add missing boxes: a person T2 did not find stays missing and is reported.
- **Who labels** *(proposed)*: the owner, on both test matches, as one sitting per match, without looking at GSR.
- **Metrics:** seconds per frame (median and total per match); changes per frame by kind; team purity of field players and goalkeepers against GSR (matched within 3 m, `keypoints` arm) before and after the check; Pitch Control over the grid and each box against GSR's own, with the checked teams and with GSR's teams on the same boxes (the reference: what is left is boxes and positions, not teams); GSR players with no box within 3 m.
- **Pass rule, on each test match** *(proposed)*: median at most 20 s per set-piece frame; after the check, purity at least 0.98 for field players and for goalkeepers; Pitch Control over the grid, median, at most 0.01 above the same boxes with GSR's teams.
- **Why this is the next step:** it makes the chain run on footage without GSR, with a measured cost in an analyst's minutes, which is what M4 lacks. Whether clubs accept a few minutes of checking per match is for the owner's conversations of D1 to answer; this step gives the number to put to them.
- **Code** *(the assistant's, while building)*: a run kind that writes the pre-labels per set-piece frame (about 30 detector frames per set piece, about 15 to 30 min per match on `mps` *(estimate)*), the window in `bfcv/` next to `click.py` (OpenCV, no new dependency), the checked labels under `data/clicks/` as the marks are, and an eval that scores them. No new model, no licence row.
- **Cost for the owner** *(estimate)*: 10 to 15 min per match, about 30 min for both.

- [x] Step 9: values set by the owner (2026-11-29, as proposed: "passt so")
Step 9 as built (2026-11-29, details the assistant's under the owner's go):

- **Configs** `st2_review_128057` and `st2_review_132831`, run kind `team_review` (`bfcv/team_review.py`); tests check the values as set. 128057 has no 8-class file, so free kicks only (22); 132831 has 9 free kicks and 6 corners. The 8-class clock of 132831 runs 1,080 ms behind the 12-class one in the 1st half and 2,701,280 ms in the 2nd (its 2nd half counted from the match's start), read on the free kicks both files hold (within 33 ms); the run checks it again with D1's code.
- **`bfcv run`:** per set piece one tracker window of 21 frames around the event frame (as step 7), HSV clusters per half over all windows; on the event frame each player and referee box gets its foot through the `keypoints` arm, the learned feature, and a label. Goalkeeper per frame and goal third: the box farthest from both learned team centres, at least τ; a goalkeeper takes the side the defender vote (step 7, goalkeepers out) gives its goal. Boxes with the foot more than 2 m off the pitch are `other` and no candidates. Writes `prelabels.parquet`, the event frames as JPEGs under `frames/`, and `run.json`; it refuses to write the pre-labels twice.
- **`bfcv teams <config>`:** the event frame as two stacked parts (left and right, 64 px overlap, cut to the boxes' rows), each 1800 px wide; a click on a box cycles A, B, GK_A, GK_B, referee, other; Enter or space confirms and moves on, b goes back, h sets which colour is the home team for the half, q saves and quits (resumable), w writes. Seconds count while a frame is on screen. Checked labels go to `data/clicks/st2_review_<match>.json`, saved after every confirmed frame.
- **`bfcv eval`:** only once every frame is confirmed. Pre-labels and checked labels scored the same way (players matched to GSR within 3 m on the `keypoints` arm, clusters named per half by the better of the two namings, purity per role, Pitch Control against GSR's own over the grid and each box), the same boxes with GSR's teams as the reference, GSR players without a box within 3 m, seconds and net changes per kind, the pass rule.

- [x] Step 9: built; pre-labels written for 128057 and 132831 (2026-11-29, on 47d5e81, clean tree, about 15 min per match on `mps`: 128057 22 free kicks, 618 boxes; 132831 15 set pieces (9 free kicks, 6 corners), 608 boxes; the corner clock check held)
- [x] Step 9: checked by the owner, scored, numbers written here (2026-11-29: **not met on either match**; results below)

**Step 9, the result** (2026-11-29; the owner checked both matches the same afternoon; evals on fb2a8ad, `outputs/eval/st2_review_{128057,132831}__fb2a8ad66583.parquet`). Players matched to GSR within 3 m on the `keypoints` arm, as set.

| | 128057 (22 free kicks) | 132831 (9 free kicks, 6 corners) | Bound |
|---|---|---|---|
| Seconds per set-piece frame, median (total) | **19.3** (11.4 min) | 29.8 (7.7 min) | at most 20 |
| Boxes changed (net) | 67: 32 referee to other, 19 referee to goalkeeper, 12 goalkeeper side | 64: 43 to other, 9 to goalkeeper, 8 to referee | |
| Field players right, pre-labels / **checked** | 0.931 / **0.931** | 0.767 / **0.761** | at least 0.98 |
| Goalkeepers right, pre-labels / **checked** | 0.957 / **0.538** | 0.789 / **0.842** | at least 0.98 |
| Pitch Control over the grid, median: checked / same boxes with GSR's teams | 0.254 / 0.065 (+0.189) | 0.081 / 0.134 (-0.053) | at most +0.01 |
| GSR players with no box within 3 m | 41 of 484 | 102 of 330 | |

**Step 9 is not met on either match.** Only 128057's time holds. What it says, and what not, read after the eval (scripts outside the repo, nothing changed):

- **The goalkeeper column measures an instruction I left out, not the check.** The tool and the run-through never said that GK_A means the goalkeeper of team A. The owner marked the goalkeeper at the left goal GK_A and the one at the right goal GK_B in every frame of 128057 (39 of 39). The side of every goalkeeper is then right in one half and wrong in the other, hence 0.54; and on 128057 the goalkeeper on the wrong side is why Pitch Control after the check is worse than before (0.254 against 0.096). As a role, the check worked: goalkeepers marked as goalkeepers rose from 50% to 89% (128057) and from 56% to 85% (132831), at a precision of 0.96 to 1.00 (matched in image pixels to GSR's boxes).
- **The field players were hardly changed, and stay at 0.93 and 0.76 against GSR.** One or two A and B swaps per match. Matched in image pixels instead of on the pitch (GSR's image boxes, foot to foot, within 25 px) they read 0.92 and 0.85, so the pitch matching costs part of 132831's number (its `keypoints` arm is the worse one, step 6a) but not all of it. Crops of the disagreements (label against GSR's side, matched within 10 px: 18 of 144 on 128057, 11 of 63 on 132831) show both kinds by eye: a few look like labels left wrong, others like a box matched to a neighbour in a crowd. Whether the check missed errors or GSR's sides disagree with what is visible was not settled.
- **Much of the gap is not teams at all:** on 132831 31% of GSR's players have no box within 3 m (crowded corners, the worse calibration). The step has no lever on that, by design.
- **What holds:** an analyst's check of one frame per set piece takes about 20 to 30 seconds, 8 to 11 minutes for a match's set pieces with these pre-labels; it removes the referee and bystander boxes and finds the goalkeepers. That is the number for the D1 conversations.

**Step 9b: the check again, with a clearer tool, on two other matches (drafted 2026-11-29; owner's choice of option 3 after step 9, "3"; every value marked *(proposed)* set by the owner on 2026-11-29 as proposed, "passt so"; from here on nothing is changed without a written decision).** Step 9 stands as run. What changes is what made it fail for reasons other than the analyst: a goalkeeper label that mixed role and team, a run-through that did not explain it, and a scoring of label errors that also counted calibration errors.

- **Labels** *(proposed)*: A, B, GK, referee, other. A goalkeeper is marked as a role only; its team is the team that defends the goal it stands nearer to. Which team defends the left goal is one setting per half: pre-set by step 7's defender vote, shown at the top of the window ("A defends the left goal"), switched with one key. The analyst no longer decides a goalkeeper's team box by box.
- **The tool** *(proposed)*: the help line names every label and key; a legend says "A and B: the two teams as the pre-labels split them; GK: a goalkeeper of either team; other: anyone not playing". The first frame of each match is a test frame: the owner confirms it and quits, the assistant checks the file, then the owner goes on (its time counts as any frame's).
- **Matches** *(proposed)*: 118578 (val, 20 free kicks) and 118577 (train, 16 free kicks), both of the common geometry, neither checked by the owner before nor shown in D1. Not the test matches again: the owner has seen their set pieces and labels, so a second check there would read memory. Both are development matches for every step so far (T2 trained on 80 frames of 118577; 118578 chose T2's thresholds and gated step 8), which bears on detection and pre-labels, not on how long a check takes or how right it ends.
- **Scoring** *(proposed)*: the labels against GSR matched in image pixels (GSR's image boxes, foot to foot, one to one, within 25 px), so a label is judged against the person it is drawn on; field purity, goalkeeper role (precision and recall) and goalkeeper team. Pitch Control as in step 9, on the `keypoints` arm, against the same boxes with GSR's teams. The pitch-matched numbers of step 9 reported beside them.
- **Pass rule, on each match** *(proposed)*: step 9's values: median at most 20 s per set-piece frame; after the check field purity and goalkeeper team at least 0.98 and goalkeeper role recall and precision at least 0.98; Pitch Control over the grid, median, at most 0.01 above the same boxes with GSR's teams.
- **Cost for the owner** *(estimate)*: 36 frames, about 15 min in all, plus the two test frames.
- **Code** *(the assistant's, while building)*: `team_review` gets the label set, the per-half side setting and the image-space scoring as options of its config, so step 9's configs and their results stay as they are; new configs `st2_review_118578` and `st2_review_118577`.

- [x] Step 9b: values set by the owner (2026-11-29, as proposed: "passt so")
Step 9b as built (2026-11-29, details the assistant's under the owner's go):

- **Configs** `st2_review_118578` and `st2_review_118577`: step 9's `st2_review_128057` value for value but for the match, `labels: role` and `score.match: image` (`image_max_px: 25`); a test checks it. Both free kicks only (no 8-class file).
- **Run:** a goalkeeper pick is pre-labelled `GK`; `sides.json` holds per half which team the defender vote puts in the left goal, the window's pre-set.
- **Window:** a third status line names every label ("A, B: the two teams as the pre-labels split them", "GK: a goalkeeper of either team (its team: the one defending that goal)", "referee: a match official", "other: anyone not playing"); the top line says which team defends the left goal in the half, `l` switches it. Step 9's configs keep their labels and the `h` key.
- **Eval:** a `GK` takes the team that defends the goal it stands nearer to (x under 52.5 m: the left one, by the box's `keypoints` foot). Labels are matched to GSR's image boxes (foot to foot, one to one, within 25 px) for field purity (teams named per half by the better of the two namings over the field players), goalkeeper role recall and precision and goalkeeper team; Pitch Control and step 9's pitch-matched rows stay beside them. Step 9's eval rerun after the change gives its table unchanged (every row, difference 0).

- [x] Step 9b: built; pre-labels written for 118578 and 118577 (2026-11-29, on da0e916, clean tree, about 15 min per match: 20 and 16 free kicks)
- [x] Step 9b: checked by the owner, scored, numbers written here (2026-11-29: **not met on either match**, on field purity and goalkeeper precision; results below)

**Step 9b, the result** (2026-11-29; the owner did the test frame of 118578, the assistant checked the file, then both matches; evals on da0e916 with the tree clean, `outputs/eval/st2_review_{118578,118577}__da0e916a0456.parquet`; an editor settings file was set aside for the evals). Labels matched to GSR's image boxes within 25 px, as set.

| Checked labels | 118578 (20 free kicks, night) | 118577 (16 free kicks) | Bound |
|---|---|---|---|
| Seconds per set-piece frame, median (total) | **14.6** (7.6 min) | **13.3** (3.9 min) | at most 20: met |
| Boxes changed (net) | 20 (9 referee to other, 4 to GK, 2 B to A, ...) | 15 (8 B to other, 5 B to GK, 2 referee to other) | |
| Field purity, pre-labels / **checked** | 0.949 / **0.956** | 0.955 / **0.958** | at least 0.98: **not met** |
| Goalkeeper team | **1.000** | **1.000** | at least 0.98: met |
| Goalkeeper role: recall, precision | **1.000**, 0.947 | 0.864, 0.950 | at least 0.98: **not met** |
| Pitch Control over the grid, median: checked / same boxes with GSR's teams | 0.050 / 0.104 | 0.046 / 0.063 | at most +0.01: met |
| GSR players with no box within 3 m | 94 of 440 | 41 of 352 | |

**Step 9b is not met on either match**: field purity is about 0.96 against 0.98 on both, goalkeeper precision 0.95 on both (one wrong GK label per match), and on 118577 three of 22 GSR goalkeepers were not marked (recall 0.86). What it says, and what not, read after the eval (scripts outside the repo, nothing changed):

- **The fix of step 9 worked.** With the goalkeeper as a role and its team from the side setting, every goalkeeper marked as one has the right team (1.000 on both matches, against 0.54 in step 9), and Pitch Control from the checked teams is as close to GSR's as with GSR's own teams on the same boxes, closer in fact, since the reference drops boxes GSR does not match.
- **The check is fast:** 13 to 15 s per set piece, 4 to 8 min per match, net 15 to 20 boxes changed, mostly bystanders and officials set to `other` and goalkeepers marked.
- **The last 4% of field purity are partly the reference.** GSR's image boxes are projected from its tracking positions, which have their own error (step 4: about 2.5 m in the middle of 117093). Tightening the match does not raise purity (118578: 0.959 at 5 px, 0.941 at 10 px, 0.956 at 25 px). Crops of the field players labelled against GSR's side within 10 px: on 118578 all 7 look labelled right by kit, with GSR's projected foot of an opponent landing on them; on 118577 at least 2 of 8 look like labels left wrong (a red player marked with the beige team's letter, one the other way), the rest like the 118578 cases. So the check leaves a few errors, and GSR at crowded set pieces is not a reference good to 0.98.
- **What it does not say:** whether the checked teams are right to 0.98; the reference cannot tell. A reference for that would be the owner's labels checked a second time by another person, which is not in hand.

**Decision after step 9b (owner, 2026-11-29: "fürs erste lassen wir mal 1"):** step 9b stays not met as scored, and its outcome is recorded as usable for now. Teams on footage without GSR come from the pre-labels checked by an analyst at each set piece: about 14 s per set piece, 4 to 8 min per match, goalkeeper team right on every marked goalkeeper, field teams about 0.96 against GSR (part of it GSR's own error at crowded set pieces, part labels left wrong), Pitch Control as close to GSR's as with GSR's own teams on the same boxes. That is the chain's measured team error profile for M4, with an analyst in the loop; whether M4 counts as done is not decided here. Open, not chosen now: a second person's check as a reference good to 0.98.
- [ ] Step 8: the chain on 118578 and 117093 (as first set; now decision (c)'s boxes above)
- [ ] Step 8: judged once on 128057 and 132831 (as first set; now decision (c)'s boxes above)
