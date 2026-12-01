# Project 2: Ball-Touch Detection

Detect the frame a player touches the ball and attribute it to player and body part. Lives in the same repo as Project 1 (`src/<pkg>/touch/`) and reuses its ball tracker, velocity and eval command. Differentiator: measured accuracy, not a clip reel.

## Start condition

Project 1 at M2 (ball tracker with velocity and acceleration stable).

## Constraints

- Same rules as Project 1.
- Pose and depth models must be permissively licensed (rtmlib/RTMPose, Depth Anything V2 Small, both Apache 2.0). That holds for the code; the RTMPose Body7 weights are a blocker on the product path since 2026-11-23, as MPII in their training data forbids commercial use (`docs/licensing.md`, Table 4).

## Eval additions

| Question | Metric |
|---|---|
| Does it find the touch? | Precision and recall at ±2 and ±5 frames |
| Does it pick the right player? | Attribution accuracy |
| Is the error from contact logic or tracking? | Same run on GT positions vs pipeline positions |

## B1: Labels

- [x] Annotate touch frame, player ID and body part on the 33 GSR clips with a simple clip annotator
- [x] Request SoccerNet Ball Action Spotting labels for comparison with published results (optional, later) **Closed 2026-11-24 by the owner, not done:** optional, never needed for a decision; SoccerNet comparisons are research only.

Decided 2026-10-03:

- **Window:** each clip is labelled exhaustively inside a frame window (set-piece kick until the ball is dead, out of view or the clip ends). Eval scores only inside the window, so a detection there without a label is a false positive. A window without touches is a labelled clip; a clip without a window is not labelled yet.
- **Player ID:** the GSR ground-truth `track_id`, picked by clicking the ground-truth box drawn on the frame. The click pixel is stored too; `track_id` is empty where the click hits no box (e.g. a referee).
- **Body part:** `foot`, `head` or `other` per touch, labelled now so B6 needs no second pass.
- **Files:** `data/labels/touch_windows.csv` (`split, clip_id, start_frame, end_frame`, inclusive) and `data/labels/touches.csv` (`split, clip_id, frame_idx, track_id, x_px, y_px, body_part`). Gitignored like the ball clicks; checksums go into `tests/golden/MANIFEST.sha256` once the 33 clips are labelled.
- **Tool:** `bfcv annotate b1_touch_labels <clip_id>` (`src/bfcv/touch/`, config `configs/b1_touch_labels.yaml`). Keys: `a`/`d` one frame, `z`/`c` ten frames, space play or pause, `[` and `]` window start and end, click selects a player, `f`/`h`/`o` stores the touch with its body part, `x` deletes the touches on the frame, `n`/`p` next or previous touch, `s` save, `q` quit.

Labelling convention:

- A touch is any contact that changes the ball's motion, including the set-piece kick itself, deflections and goalkeeper saves or catches. Each dribble touch is its own label.
- The touch frame is the first frame the ball is in contact; if the contact is hidden, the first frame the trajectory visibly changes.
- A catch or carry is one touch at first contact. Hands, chest and thigh are `other`.

Result 2026-10-03, 33 of 33 clips labelled by one annotator, all labels valid (no touch outside its window, no duplicate):

| | Clips | Touches | Window frames |
|---|---|---|---|
| Corner | 17 | 233 | 10,053 |
| Direct free-kick | 16 | 158 | 7,181 |
| All | 33 | 391 | 17,234 |

- Touches per clip: min 1, median 12, max 23. No clip without a touch.
- Body part: foot 315, head 46, other 30.
- `track_id` empty in 18 of 391 touches (4.6%, the click hit no ground-truth box). Attribution accuracy is scored on the other 373.
- Windows: min 44, median 608, max 630 frames. The first touch (the set-piece kick) sits at frame 152 to 176, median 164, so most windows run from the kick to near the end of the clip.
- Consequence for B3: touches start after frame 151, the ball tracker of Project 1 only sees frames 1 to 31. B3 needs ball detection over the windows, 17,234 frames in total.
- Checksums of both files are in `tests/golden/MANIFEST.sha256`.

## B3 pre-work: ball detection over the label windows

Diagnosis 2026-10-04, no package code (script in the session scratchpad, raw boxes cached there). Question: does the Project 1 ball detector find the ball inside the touch windows, at what cost, and is B2 or a ball tracker the next step.

Setup:

- Pilot on 4 clips (corners SNGS-050 and 086, direct free kicks SNGS-042 and 093), then all 33 windows: 17,234 window frames, 391 touches. The numbers below are the 33 clips.
- Two variants on every clip, settings from `a2_ball_fallback`: `full1280` (full frame, imgsz 1280) and `tiles2x` (640 px tiles upscaled 2x, 8 tiles). No corner gate and no pitch gate: after the kick the ball leaves the corner and a ball in flight projects wrongly. CPU.
- Ground truth: the raw GSR labels carry ball boxes (`category_id` 4, `bbox_image`) far past frame 31. In frames 150 and later 93% of corner frames and 91% of free-kick frames of the 33 clips have one (weakest clips SNGS-156 54%, 131 61%, 075 67%, 199 72%). `gt_ball_positions.parquet` (frames 1 to 31, metres) is not used.
- A box is a hit if its centre is within one ball diameter (`max(w, h)` of the ground-truth box) of the ground-truth centre. Top hit: the best-scored box of the frame is a hit. Any hit: some box of the frame is.
- Detection also ran 5 frames beyond each window edge, so the kick at the window start can have a box before it. Window numbers count window frames only.

Result at score >= 0.25, window frames pooled per action (33 clips):

| Variant | Action | Frames with a box | Top hit | Any hit | Only wrong boxes | Median error of the top box | Frames in gaps > 5 |
|---|---|---|---|---|---|---|---|
| `full1280` | Corner | 51.1% | 45.5% | 46.6% | 6.3% | 3.0 px | 39.7% |
| `full1280` | Direct free-kick | 55.3% | 50.3% | 51.1% | 7.3% | 3.0 px | 33.6% |
| `tiles2x` | Corner | 82.3% | 62.6% | 66.3% | 17.8% | 3.9 px | 7.7% |
| `tiles2x` | Direct free-kick | 84.5% | 63.1% | 67.3% | 20.0% | 4.2 px | 4.5% |

Around the touch frames (233 corner touches, 158 free-kick touches), score >= 0.25:

| Variant | Action | Frames with a box, ±2 | ±5 | Touches with a box before and after, ±2 | ±5 | Same with hits only, ±2 | ±5 |
|---|---|---|---|---|---|---|---|
| `full1280` | Corner | 37.2% | 45.1% | 37.3% | 55.4% | 28.8% | 45.5% |
| `full1280` | Direct free-kick | 46.8% | 55.5% | 42.4% | 70.9% | 31.6% | 52.5% |
| `tiles2x` | Corner | 79.6% | 80.5% | 81.5% | 92.3% | 53.6% | 72.1% |
| `tiles2x` | Direct free-kick | 85.5% | 87.5% | 85.4% | 94.3% | 56.3% | 75.9% |

- The 4-clip pilot was too optimistic: it gave 70.2% and 72.3% top hit on `tiles2x`, the 33 clips give 62.6% and 63.1%.
- The spread between clips is wide. `tiles2x` top hit runs from 21.0% (SNGS-193, 62 frames), 36.1% (066), 36.7% (116), 37.9% (071) and 40.7% (040) up to 85.6% (122) and 87.1% (025).
- Three clips lock onto a wrong object: the median error of the top box is 453 px (SNGS-193), 27 px (066) and 25 px (071), with only wrong boxes in 71%, 42% and 37% of their frames; SNGS-040 has 34%. What the detector picks there has not been looked at.
- SNGS-116 has a box in only 46.5% of its frames even on tiles (43.6% of the window in gaps > 5), SNGS-110 in 64.1%.
- Any hit is about 4 points above top hit (66.3% and 67.3%): choosing a better box per frame gains little, and in a third of the frames with a ground-truth ball no box is on the ball.
- Tiles are needed on both actions: `full1280` leaves 34 to 40% of the window in gaps longer than the Kalman `max_gap` of 5, `tiles2x` 5 to 8%. The price is wrong boxes: 18 to 20% of frames have only wrong boxes (6 to 7% on `full1280`).
- Score >= 0.15 adds 5 to 6 points of frames with a box, about 1 point of top hits and 3 points of wrong-only frames on `tiles2x`, so the threshold is not the lever.
- With hits only, both sides of the touch within ±2 are covered for 53.6% (corners) and 56.3% (free kicks) of touches on `tiles2x`, within ±5 for 72.1% and 75.9%. This bounds touch timing from the raw boxes before any contact logic.
- Runtime on CPU: `full1280` 0.088 s per frame, `tiles2x` 1.411 s per frame (16x; each tile is a square 1280 input, the full frame is 1280 x 736). All 17,234 window frames: `full1280` 0.54 h, `tiles2x` 7.09 h. The raw boxes of both variants from score 0.05 are cached locally, outside the repo. (Moved on 2026-11-23 to `data/cache/b3_ball_boxes/`, frozen and gitignored, after the copy under `~` was lost on a machine move and recovered from a backup; the pre-work script is ported as `bfcv run b3_ball_box_cache`, which writes to `outputs/` only. Checked on SNGS-199, full frame: same 539 frames and 686 boxes as the cache, coordinates within 0.0004 px and scores within 1e-6 on another machine. The ball track and camera motion read from the new place are identical to the tables read from `~`.)

Decision rule, fixed before the pilot (score >= 0.25, better variant per action): B2 first if the top hit rate is >= 70% in both actions and >= 80% of touches have a box before and after within ±5; otherwise the ball tracker first.

- Pilot outcome (4 clips): met, narrowly (70.2% and 72.3%). B2 was built on that and is done.
- Outcome on the 33 clips: not met. Top hit is 62.6% and 63.1%; the touch condition holds (92.3% and 94.3%).
- Consequence: B3 starts with the ball track over the windows, not with the contact rule. It has to reject the wrong boxes (a fifth of the frames), bridge the frames without a hit, and work for a ball in flight, where the pitch-plane projection of the Project 1 tracker does not hold. The cached tile boxes are its input, so the 7 h pass does not run again.

## B2: Pose

- [x] rtmlib (RTMPose via ONNX Runtime), only for the 2 to 3 players nearest the ball
- [x] Keypoint-based player height instead of bounding box height

Decided 2026-10-04:

- **Ground truth first:** B2 runs on the GSR ground-truth player boxes and ball box inside the label windows, so it waits neither for the tile pass nor for a player tracker past frame 250. Pipeline players and ball replace them at B3.
- **Nearest players:** the players with the smallest distance from the ball centre to their box in the image (0 inside the box, ties by `track_id`), `bfcv.touch.pose.nearest_players`.
- **`nearest_k` = 2**, by a rule set before the check: the smallest k of 2 or 3 that puts the touching player among the nearest k in at least 95% of touches on both actions.

Selection check at the labelled touch frames (363 of 391 touches scored; 18 have no `track_id`, 10 no ground-truth ball on the touch frame):

| | Touches scored | k = 1 | k = 2 | k = 3 | Ball centre inside the toucher's box |
|---|---|---|---|---|---|
| Corner | 220 | 90.5% | 98.6% | 99.5% | 40.9% |
| Direct free-kick | 143 | 88.1% | 100.0% | 100.0% | 58.7% |
| All | 363 | 89.5% | 99.2% | 99.7% | 47.9% |

- With k = 2 three corner touches fall outside the selection; the nearest player alone misses about one touch in ten, so attribution cannot be "nearest box".
- Breaking ties by the distance to the box centre instead of `track_id` is no better (k = 2: 98.9% against 99.2%), so the simpler rule stays.

Pose stage (`bfcv.touch.pose`, `bfcv.touch.run`, config `b2_pose_gt`):

- **Model:** RTMPose-m with the Halpe26 skeleton (17 body keypoints plus head, neck, mid hip and big toe, small toe and heel per foot), 256 x 192 input, through rtmlib 0.0.16 on ONNX Runtime, CPU. URL and sha256 are pinned in the config. Behind `PoseEstimator`; rtmlib is imported only by `RtmlibPoseEstimator`.
- **Height:** `keypoint_height_px` sums the segment lengths head, neck, mid hip and hip, knee, ankle, heel, averaged over the legs whose keypoints all score at least `min_keypoint_score` (0.3). One scored leg is enough; without a scored trunk or leg the height is NaN and the box height stored next to it is the explicit fallback.
- **Run:** `bfcv run b2_pose_gt` poses the 2 players nearest the ground-truth ball on every window frame and writes `outputs/b2_pose_gt/pose.parquet` (one row per player and frame: `track_id`, `ball_rank`, `ball_dist_px`, `bbox_height_px`, `keypoint_height_px`, 26 keypoints with score).
- **Dependency:** rtmlib lists `opencv-contrib-python` next to `opencv-python`; a uv override keeps the contrib wheel out, and the installed `cv2` binary is byte-identical before and after.

Result 2026-10-04, all 33 windows:

| | Window frames | Without a ball box | Poses | Both feet scored | At least one foot | Keypoint height | Median keypoint / box height |
|---|---|---|---|---|---|---|---|
| Corner | 10,053 | 425 (4.2%) | 19,221 | 89.6% | 97.0% | 94.7% | 0.93 |
| Direct free-kick | 7,181 | 466 (6.5%) | 13,430 | 91.2% | 98.4% | 97.4% | 0.92 |
| All | 17,234 | 891 (5.2%) | 32,651 | 90.2% | 97.6% | 95.8% | 0.93 |

- A foot counts as scored when its heel and big toe are at 0.3 or more. No pose accuracy is measured: there is no ground-truth pose, so pose quality shows only through the B3 touch eval.
- Frames without a ground-truth ball box get no pose. Every frame with a ball box has a player box; a few have only one.
- 20 ms per pose on CPU, about 11 min of pose time for all windows.
- Known limit: for a player cut off by the frame edge or mostly hidden, the model still returns a full skeleton, so the keypoint height can exceed the box height several times over (seen: 24 px box, 81 px keypoint height). B3 needs a bound on the ratio before it normalises by this height.
- Licence: rtmlib is Apache 2.0, ONNX Runtime MIT. The weights are trained on AI Challenger, MS COCO, CrowdPose, MPII, sub-JHMDB, Halpe and PoseTrack18 (https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose); the terms of these datasets were not checked then, so the weights counted as unclear for commercial use. Read 2026-11-23: MPII forbids commercial use, so the weights are a blocker for the product (`docs/licensing.md`, Table 4).

## B3 step 1: ball track over the label windows

- [x] Cached box loader, scorer against the ground-truth ball boxes, `bfcv run b3_ball_track` with the raw-box baseline
- [x] Baseline run on the label windows matches the pre-work table
- [x] Tracker (tracklets, global chain, smoothing and bridging) in image pixels
- [x] Numbers on the 33 clips against the baseline, pass rule outcome

Decided 2026-10-04, before any tracker code:

- **Frame:** raw image pixels. The pitch-plane projection is wrong for a ball in flight, and the ground-truth ball boxes and the foot-to-ball distance of the contact rule are pixels too. No camera compensation in this step; it comes only if the numbers show losses driven by camera pans.
- **Algorithm:** Kalman tracklets (Singer model, as the Project 1 tracker, in pixels) for every ball-like object in parallel, then a dynamic program picks the best chain of tracklets over the window (links must be feasible at the top ball speed), then RTS smoothing. Gaps of up to 10 frames inside a chain are bridged, longer ones stay lost. A greedy gated filter was ruled out: a wrong start or one distractor locks the whole clip (SNGS-193, 066, 071).
- **Parameters:** from physics, in ball diameters where possible (35 m/s at 25 fps is about 6.4 diameters per frame), and from synthetic image-plane trajectories. Not tuned on the cohort ground truth. All 33 clips are reported.
- **Input:** the cached `tiles2x` boxes from score 0.05, `ball_boxes.dir` in the config. No detection run.
- **Hit:** the position is within one ball diameter (longer side of the ground-truth box) of the ground-truth centre, as in the pre-work.
- **Pass rule, per action, fixed before the first tracker run:** hit rate of at least 75% of the ground-truth frames, at least 85% of the touches with a hit both before and after the touch frame within ±5, and at most 10% of the ground-truth frames with an estimate off the ball. A failed rule is reported as failed; the thresholds do not move.

Check on the cached boxes while planning (windows approximated by the padded detector frames, no labels read):

| | Corner | Direct free-kick |
|---|---|---|
| Some box on the ball, score >= 0.05 | 73.1% | 73.4% |
| Oracle box choice plus linear bridging, gaps <= 5 | 80.7% | 81.6% |
| Same, gaps <= 10 (bridged frames on the ball) | 85.3% (81%) | 85.2% (83%) |
| Same, gaps <= 25 (bridged frames on the ball) | 88.1% (71%) | 87.5% (75%) |
| Ground-truth ball speed, px per frame, p50 / p95 / p99 | 6 / 34 / 55 | 6 / 37 / 62 |
| Camera motion (median shift of the player boxes), px per frame, p50 / p95 | 4 / 20 | 4 / 19 |
| Wrong boxes at 0.25 in or within 5 px of a player box | 32% | 43% |

- The ceiling for any tracker on these boxes is about 85%; bridging past 10 frames puts a quarter of the bridged frames off the ball, hence the bound of 10.
- Wrong boxes are not fixed image spots (1 to 2% recur at the same pixel), so there is no overlay to mask. A player-box mask would remove real hits: the ball is inside the toucher's box at 48% of the touches. Motion consistency is the cue.
- Camera motion is of the same order as ball motion in pixels, so the filter has to absorb it as velocity.
What the detector picks where the wrong box is the top box (12 crops per clip of SNGS-193, 066, 071 and 040, looked at before any tracker run):

- SNGS-193: one white object lying on the pitch beside the goal, in every frame at score 0.7, 25 px against a 15 px ball. It does not move.
- SNGS-040: a round club crest on the stand (60 px, score 0.8) before and around the kick, later a yellow boot and line ends.
- SNGS-066 and 071: boots, a bandaged head, a glove, letters and logos on boards and banners, single spectators. Short-lived, at changing places.
- Two of the 24 crops are not wrong: the box is on the ball and the ground-truth box sits 27 px beside it (SNGS-066, fast ball). The labels lag on a fast ball, so the measured hit rate has a ceiling below the true one. Not corrected.

Tracklet weight, fixed on this before the 33-clip run:

- A tracklet weighs the sum of its box scores. If its path stays within 3 ball diameters (about 0.66 m) over its whole life, the weight is multiplied by 0.2: an object that never moves loses against any overlapping tracklet that does, but still wins where nothing else is.
- A jump between tracklets that cannot be linked (more than 10 frames apart, or further apart than the top ball speed allows) costs 2.0 score units, so the chain does not collect short distractor tracklets while the ball is unseen.
- Known limit: with the camera panning, a static object moves in the image and counts as moving. That is the case camera compensation would fix; it stays out of this step.
- No size rule and no player-box rule. The wrong objects are larger than the ball on these four clips, but a size bound would be read off the cohort ground truth.

Scorer (`bfcv.touch.ball_track_eval`, config `b3_ball_track`): one position per frame, counts per clip pooled per action. The raw-box baseline is the best box per frame at score >= 0.25 run through the same scorer. Its touch columns use that top box, so "hit on both sides" is below the pre-work's 72.1% and 75.9%, which counted any box of the frame.

Tracker (`bfcv.touch.ball_track.ChainBallTracker` behind `ImageBallTracker`, output `BallTrackPx`). Result 2026-10-04, `bfcv run b3_ball_track` on the 33 label windows (17,234 frames, 16,343 with a ground-truth ball, 391 touches):

| | Action | Frames tracked | Hit | Off the ball | Median error | Hit, measured | Hit, bridged | Bridged share | Frames in lost runs > 5 |
|---|---|---|---|---|---|---|---|---|---|
| Raw top box | Corner | 82.3% | 62.6% | 21.6% | 3.9 px | 74.3% | | | 7.7% |
| Raw top box | Direct free-kick | 84.5% | 63.1% | 24.3% | 4.2 px | 72.2% | | | 4.5% |
| Track | Corner | 90.2% | 62.0% | 29.8% | 5.6 px | 76.5% | 34.6% | 19.7% | 9.5% |
| Track | Direct free-kick | 91.5% | 60.8% | 32.4% | 5.9 px | 74.5% | 34.9% | 21.9% | 8.3% |

Around the touch frames (233 corner touches, 158 free-kick touches):

| | Action | Frames tracked, ±2 | ±5 | Touches tracked before and after, ±2 | ±5 | Same with hits only, ±2 | ±5 |
|---|---|---|---|---|---|---|---|
| Raw top box | Corner | 79.6% | 80.5% | 81.5% | 92.3% | 44.6% | 64.4% |
| Raw top box | Direct free-kick | 85.5% | 87.5% | 85.4% | 94.3% | 49.4% | 69.6% |
| Track | Corner | 92.4% | 92.1% | 90.1% | 90.1% | 48.9% | 56.2% |
| Track | Direct free-kick | 91.6% | 92.2% | 89.9% | 89.9% | 53.2% | 59.5% |

| Pass rule | Bound | Corner | Direct free-kick |
|---|---|---|---|
| Hit rate | >= 75% | 62.0%, no | 60.8%, no |
| Touches with a hit before and after, ±5 | >= 85% | 56.2%, no | 59.5%, no |
| Ground-truth frames off the ball | <= 10% | 29.8%, no | 32.4%, no |

- The raw-box rows reproduce the pre-work table (hit 62.6% and 63.1%, frames with a box 82.3% and 84.5%, touch coverage to the decimal), so the scorer is checked. Its hits-only touch columns are lower than the pre-work's 72.1% and 75.9% because they use the top box, not any box of the frame.
- The track covers more frames (90 to 92% against 82 to 85%) and more of the frames around a touch (92% against 80 to 88%), but the extra frames are mostly off the ball. Within ±2 of a touch it has a hit on both sides slightly more often (48.9% and 53.2% against 44.6% and 49.4%), within ±5 less often.
- Per clip the track gains where the raw boxes are sparse (SNGS-100 59.4% to 75.2%, 167 49.8% to 66.1%, 110 46.5% to 59.7%, 187 59.4% to 73.9%) and loses where it locks onto another object (SNGS-156 60.7% to 12.1%, 042 56.8% to 0.0%, 199 56.1% to 27.5%, 198 61.1% to 38.0%, 193 21.0% to 0.0%).
- Before this run the same code gave, on windows approximated by the padded detector frames, 54.6% and 56.7% hit with the first parameters and 62.1% and 61.0% after the gate fix below.
- The pass rule is not met and the tracker does not beat the raw boxes. The thresholds stay.
- One change was made after the first run, and it is the only one. With `jerk_std_pxps3` 2.0e+5 the gate reached 117 px after one missed frame and 356 px after three, so tracklets hopped between objects (steps up to 32 ball diameters per frame, seen without ground truth). The step to a tracklet's next box is now capped at the top ball speed, the process noise is 3.0e+4, and each tracklet is smoothed on its own with straight bridges between linked tracklets. The trigger was the ground-truth run, so this is not a blind result.
- Where the ball is lost, over 16,259 ground-truth frames: a box on the ball exists in 73.3%, it is inside some tracklet in 71.9%, the chain's box is on the ball in 54.3%. The tracklet step keeps nearly every hit; the chain step loses 18 points.
- Of 3,241 tracklets 622 are mostly on the ball. They carry 7,949 of 14,392 weight units, yet 23% of the boxes in the chain come from other tracklets (2,839 of 12,138).
- Bridged positions are on the ball in 35% of their frames, against 81 to 83% in the oracle check: a bridge is only as good as the tracklets at both ends.
- SNGS-193 and 042 are off the ball in every frame, SNGS-156 in 88%. The static rule does not remove the object in 193.
- The breakdown numbers in the three lines above come from the approximated windows (16,259 ground-truth frames).
- No further change without a decision: any new rule for the chain would now be chosen on the cohort ground truth.

### Round 2: the chain step

- [x] Step A: chain over boxes instead of whole tracklets, numbers
- [x] Step B: static test on the pitch plane, numbers (built, not measurable: no homographies inside the windows) **Closed 2026-11-24 by the owner, not done:** not measurable without homographies inside the windows; NC2 later measured the homographies over the windows directly.

Decided 2026-10-04 after the round 1 numbers, so this round is designed with the cohort result known. The pass rule and its thresholds stay. Both rules below are written down before their run; no parameter changes after a run.

Diagnosis of the chain step (approximated windows, share of ground-truth frames):

| | |
|---|---|
| A box on the ball is in some tracklet | 71.9% |
| Best chain that uses only ball tracklets (oracle) | 59.7% |
| Chain as built in round 1 | 54.3% |

- Cause A, 12 points: the chain takes whole tracklets and they must not overlap in time. Of the 622 ball tracklets 311 pairs overlap (parallel tracklets on the same ball, tails that claim a late low-score box), so even the oracle cannot use them.
- Cause B, 5 points and the lock-on clips: long distractor tracklets win by score mass. The twelve heaviest wrong tracklets in the chain have 54 to 188 boxes at score 0.4 to 0.7; their image path spans 3 to 77 ball diameters because the camera pans, so the pixel static rule does not fire. SNGS-042, 156 and 193: oracle 75%, 78%, 26%, chain 0%, 12%, 0%.

Step A, chain over boxes:

- The dynamic program runs over the boxes of all tracklets in frame order, at most one box per frame. A box is worth its score, times 0.2 if its tracklet is static (rule of round 1).
- The step to the next box of the same tracklet is free. The step to a box of another tracklet on a later frame, under the link rule of round 1 (at most 10 frames between, within the top ball speed), costs 0.25: one box at the start score, so the chain does not flip between two parallel tracklets frame by frame. Any other jump costs 2.0 as before and leaves the frames between as lost.
- Consecutive chosen boxes of one tracklet form a piece. Pieces are smoothed one by one with straight bridges between linked pieces, as the tracklets were.
- Tracklet step, its parameters and the smoother are unchanged.

Step B, static test on the pitch plane:

- For a camera that rotates and zooms, the image-to-pitch homography maps a point fixed in the world to a fixed pitch position, on the ground or not. A static object is therefore static after projection even while the camera pans; a ball in flight projects to the wrong place but still moves.
- Per tracklet: the box centres are projected with the cached TVCalib homographies (never recomputed). Net ground speed is the distance between the median position of the first third and of the last third of the boxes over the time between them. Below 1.0 m/s the tracklet is static (weight times 0.2).
- A long distractor averages the calibration noise (about 1 m per frame, A2) far below that bound; a tracklet of a few boxes comes out as moving and keeps its small weight. With fewer than 6 projected boxes the pixel rule of round 1 applies.
- The track itself stays in image pixels.
- Each step is its own config, so both are measured on the same code: `b3_ball_track` (step A, no homographies) and `b3_ball_track_pitch` (step A plus step B).

Not in this round: bridging rule, tracklet gates, score thresholds, size rules, player boxes, any detection run.

Result of round 2, 2026-10-05, 33 label windows:

| | Action | Frames tracked | Hit | Off the ball | Median error | Hit, measured | Hit, bridged | Bridged share | Frames in lost runs > 5 |
|---|---|---|---|---|---|---|---|---|---|
| Raw top box | Corner | 82.3% | 62.6% | 21.6% | 3.9 px | 74.3% | | | 7.7% |
| Raw top box | Direct free-kick | 84.5% | 63.1% | 24.3% | 4.2 px | 72.2% | | | 4.5% |
| Round 1 | Corner | 90.2% | 62.0% | 29.8% | 5.6 px | 76.5% | 34.6% | 19.7% | 9.5% |
| Round 1 | Direct free-kick | 91.5% | 60.8% | 32.4% | 5.9 px | 74.5% | 34.9% | 21.9% | 8.3% |
| Step A | Corner | 94.9% | 69.8% | 26.1% | 4.5 px | 78.6% | 37.7% | 13.6% | 5.0% |
| Step A | Direct free-kick | 97.8% | 68.2% | 31.0% | 5.1 px | 74.6% | 33.5% | 14.1% | 2.1% |

| | Action | Frames tracked, ±2 | ±5 | Touches tracked before and after, ±2 | ±5 | Same with hits only, ±2 | ±5 |
|---|---|---|---|---|---|---|---|
| Raw top box | Corner | 79.6% | 80.5% | 81.5% | 92.3% | 44.6% | 64.4% |
| Raw top box | Direct free-kick | 85.5% | 87.5% | 85.4% | 94.3% | 49.4% | 69.6% |
| Step A | Corner | 98.3% | 98.4% | 97.4% | 97.4% | 57.9% | 67.0% |
| Step A | Direct free-kick | 98.1% | 98.3% | 97.5% | 97.5% | 62.7% | 69.0% |

| Pass rule | Bound | Corner | Direct free-kick |
|---|---|---|---|
| Hit rate | >= 75% | 69.8%, no | 68.2%, no |
| Touches with a hit before and after, ±5 | >= 85% | 67.0%, no | 69.0%, no |
| Ground-truth frames off the ball | <= 10% | 26.1%, no | 31.0%, no |

- The pass rule is still not met. Step A is the first version above the raw boxes on the hit rate: plus 7.2 points on corners, plus 5.1 on free kicks. Within ±2 of a touch it has a hit on both sides for 57.9% and 62.7% of the touches against 44.6% and 49.4%.
- It is still off the ball more often than the raw boxes (26.1% and 31.0% against 21.6% and 24.3%): it now covers 95 to 98% of the window, and what it adds beyond the hits is wrong. Bridged positions are on the ball in only a third of their frames.
- Per clip: large gains on SNGS-122 (85.6% to 98.5%), 086 (79.4% to 92.3%), 050 (60.9% to 73.5%), 187 (59.4% to 78.8%), 030 (45.2% to 67.1%). Still locked onto another object: SNGS-042 and 193 (0%), 156 (39.3% against 60.7% raw), 198 (51.6% against 61.1%).
- Step B could not be measured. The run prints that 0.0% of the track's boxes sit on a frame with a valid cached homography: the TVCalib cache does not reach into the label windows (first touch at frame 152 or later). The pitch-plane test therefore fell back to the pixel rule on every tracklet, and `b3_ball_track_pitch` gives the same track as `b3_ball_track`. The code is tested on synthetic pans only.
- Both configs give the same track table to the decimal (`b3_ball_track` rerun 2026-10-05), as they must with no valid homography. An earlier `b3_ball_track` output in the same sitting still showed round 1 and came from the code before step A.
- Open decision: a camera motion source inside the windows. Either TVCalib over the windows (a calibration run, which the project rules allow only on an explicit task) or frame-to-frame motion from the images.

### Round 3: camera motion from the images

- [x] Camera motion stage (`bfcv run b3_camera_motion`)
- [x] Static test on stabilised positions (`b3_ball_track_stab`), numbers

Decided 2026-10-05, again with the cohort numbers known. The pass rule and its thresholds stay. The rule below is written down before its run.

Premise check without ground truth (frame-to-frame homography from sparse optical flow; the tracklets the step A chain uses most on the four locked clips):

| Clip | Tracklet (boxes) | Path extent in the image, diameters | After stabilisation |
|---|---|---|---|
| SNGS-193 | 72 | 6.9 | 0.6 |
| SNGS-042 | 54 | 3.1 | 0.1 |
| SNGS-156 | 55, 29 | 11.2, 4.9 | 0.9, 0.8 |
| SNGS-198 | 65, 67 | 1.3, 25.8 | 0.3, 0.9 |
| SNGS-198 | 178 | 30.0 | 3.3 |

- The locked objects do not move once the camera motion is taken out. One 178-box tracklet lands at 3.3 diameters, just outside the bound of 3; the bound is not moved for it.
- The motion estimate costs 4 to 5 ms per frame plus the frame load, finds a homography on every frame pair of the four clips, median inlier share 0.93 to 0.99.
- Expectation before the run: the locked clips recover and fewer frames are off the ball. Bridging is untouched, so the 75% hit bound stays unlikely.

Rule:

- Camera motion per frame pair: grey frames at half size, 800 corners (quality 0.01, at least 8 px apart), pyramidal Lucas-Kanade (21 px window, 3 levels), RANSAC homography at 2 px, valid from 20 inliers. Usual values, not tuned. Stored once per clip and frame like the box cache.
- A tracklet's box centres are mapped into the pixels of its first frame by composing the inverse motions. It is static if that stabilised path stays within 3 ball diameters: the round 1 rule and bound, on stabilised positions. Where a frame pair inside the tracklet's span has no valid motion, the image path is used as before.
- Nothing else changes: tracklet step, chain costs, smoother and bridging are those of step A, and the track stays in raw image pixels.
- The pitch-plane test of step B is removed from the code (no effect on real data; this rule does the same job without calibration).

Result of round 3, 2026-10-05, 33 label windows.

Camera motion (`bfcv run b3_camera_motion`): 17,465 frames, a homography on all 17,432 frame pairs, median 749 inliers (corners 755, free kicks 741).

Track (`bfcv run b3_ball_track_stab`): all 3,330 tracklets stabilised, 1,578 static.

| | Action | Frames tracked | Hit | Off the ball | Median error | Hit, measured | Hit, bridged | Bridged share | Frames in lost runs > 5 |
|---|---|---|---|---|---|---|---|---|---|
| Raw top box | Corner | 82.3% | 62.6% | 21.6% | 3.9 px | 74.3% | | | 7.7% |
| Raw top box | Direct free-kick | 84.5% | 63.1% | 24.3% | 4.2 px | 72.2% | | | 4.5% |
| Step A | Corner | 94.9% | 69.8% | 26.1% | 4.5 px | 78.6% | 37.7% | 13.6% | 5.0% |
| Step A | Direct free-kick | 97.8% | 68.2% | 31.0% | 5.1 px | 74.6% | 33.5% | 14.1% | 2.1% |
| Round 3 | Corner | 94.8% | 72.9% | 23.0% | 4.1 px | 83.1% | 39.0% | 15.2% | 5.1% |
| Round 3 | Direct free-kick | 97.9% | 70.3% | 28.9% | 4.7 px | 78.3% | 32.1% | 16.0% | 2.1% |

| | Action | Frames tracked, ±2 | ±5 | Touches tracked before and after, ±2 | ±5 | Same with hits only, ±2 | ±5 |
|---|---|---|---|---|---|---|---|
| Raw top box | Corner | 79.6% | 80.5% | 81.5% | 92.3% | 44.6% | 64.4% |
| Raw top box | Direct free-kick | 85.5% | 87.5% | 85.4% | 94.3% | 49.4% | 69.6% |
| Step A | Corner | 98.3% | 98.4% | 97.4% | 97.4% | 57.9% | 67.0% |
| Step A | Direct free-kick | 98.1% | 98.3% | 97.5% | 97.5% | 62.7% | 69.0% |
| Round 3 | Corner | 98.1% | 98.1% | 97.4% | 97.4% | 61.8% | 71.7% |
| Round 3 | Direct free-kick | 98.2% | 98.3% | 97.5% | 97.5% | 63.3% | 69.6% |

| Pass rule | Bound | Corner | Direct free-kick |
|---|---|---|---|
| Hit rate | >= 75% | 72.9%, no | 70.3%, no |
| Touches with a hit before and after, ±5 | >= 85% | 71.7%, no | 69.6%, no |
| Ground-truth frames off the ball | <= 10% | 23.0%, no | 28.9%, no |

- The pass rule is still not met. Against step A the hit rate gains 3.1 points on corners and 2.1 on free kicks; against the raw boxes it is now 10.3 and 7.2 points up. The measured positions are on the ball in 83.1% and 78.3% of their frames (raw top box 74.3% and 72.2%).
- Off the ball drops to 23.0% and 28.9% but stays above the raw boxes (21.6% and 24.3%). Bridged positions are unchanged at a third on the ball and make up 15 to 16% of the ground-truth frames: 9 to 11 points of the off-ball share.
- Of the four locked clips two recover: SNGS-156 39.3% to 86.9%, SNGS-042 0% to 75.0%. SNGS-198 barely moves (51.6% to 54.4%) and SNGS-193 stays at 0%, although its 72-box tracklet is static once stabilised (checked before the run): being down-weighted to a fifth, the object still outweighs what the detector gives for the ball there (raw top hit 21%). The expectation written down before the run held for half of these clips.
- Other gains over step A: SNGS-140 68.8% to 82.3%, 131 81.6% to 89.2%, 167 57.6% to 64.7%, 154 76.6% to 83.4%, 075 63.2% to 69.5%. Losses: SNGS-050 73.5% to 67.9% and 057 71.0% to 67.8%; no other clip loses more than a point.
- Nothing was changed after the run.

Decision 2026-10-05: the ball track stops here. The pass rule is recorded as not met (hit 72.9% and 70.3%, touches with a hit on both sides within ±5 71.7% and 69.6%, off the ball 23.0% and 28.9%). The contact rule starts from the round 3 track (`b3_ball_track_stab`, `outputs/b3_ball_track_stab/ball_track.parquet`) in its own plan. Known limits it inherits: bridged positions are on the ball in a third of their frames (column `observed` tells them apart), SNGS-193 follows a static object, SNGS-050 and 057 lost 3 to 6 points to the static rule, and the ground-truth ball box lags on a fast ball.

## B3: Rule-based contact v1

- [x] Foot-to-ball distance normalised by player height (image)
- [x] Ground-plane distance via homography (not built, see the decision of 2026-10-06 at the end of this section) **Closed 2026-11-24 by the owner, not done:** not built, per the decision of 2026-10-06 at the end of this section.
- [x] Ball trajectory change (direction and speed) from the Project 1 ball tracker
- [x] Touch = peak of trajectory change while a foot is within threshold; attribute to nearest player and foot
- [x] First numbers through eval

Decided 2026-10-05, before any contact code ran on the cohort:

- **Players:** ground-truth player boxes in both variants. The pipeline variant gets its own pose run on the 2 players nearest the track ball (the B2 table picks them by the ground-truth ball), so only the ball differs between the variants.
- **Body points:** both feet (segment heel to big toe) and the head (segment head to neck). Feet alone would cap recall near 81%: 315 of the 391 labels are `foot`, 46 `head`, 30 `other`. The 30 `other` touches have no body point in v1.
- **Thresholds:** from physics and synthetic trajectories, written down here before the first run and not moved after it. A sweep around them is printed as a diagnostic only.
- **Ground plane:** measured on the ground-truth variant only, with the homographies fitted from the labels (`bfcv.eval.gt_homography`), as a reported feature and not as a gate. There is no calibration inside the windows for the pipeline variant; this shows whether the feature is worth a calibration run.
- **Pass bounds:** set after the baseline numbers below exist and before the first run of the rule. The ball track's 85% touch bound was set above what the raw boxes could reach; that is not repeated.
- **Order:** baseline (trajectory change only, no pose), pass bounds, pose around the track ball, the rule, ground plane. One PR each.

Ball positions (`bfcv.touch.ball_series`): both sources are brought into one form, a position per frame with an `observed` flag, so the same code runs on both.

- Ground truth: centre and longer side of the ball box, over the window padded by 5 frames. Runs of up to 10 frames without a box are interpolated and not observed.
- Pipeline: the round 3 track (`outputs/b3_ball_track_stab/ball_track.parquet`). Its bridged positions are not observed.

Trajectory change (`bfcv.touch.contact.trajectory_change`), per frame t:

- A straight-line velocity is fitted to the observed positions in [t - 5, t] and to those in [t, t + 5], at least 3 on each side. The change is the length of the difference of the two velocities, in ball diameters per frame (median observed diameter of the window). Direction and speed are one number.
- The positions of a window are first mapped into the pixels of its first frame with the round 3 camera motion (`stabilise`), so a pan is not a change. Without valid motion over the window the image positions are used.
- Only observed positions enter the fits: a bridge is a straight line and would put a kink at each of its ends.
- A candidate is a frame at `min_change` or more with no larger value within 2 frames; a run of frames sharing the peak value counts as its middle frame.
- This is not the track's acceleration column, as the checkbox says: the tracker ends a tracklet at a kick and smooths each piece on its own, and the ground truth has no such column.

Thresholds, fixed 2026-10-05:

| Setting | Value | Reason |
|---|---|---|
| `half_window` | 5 frames | 0.2 s on each side at 25 fps |
| `min_samples` | 3 | see below |
| `min_change` | 0.7 diameters per frame | 0.15 m per frame, 3.9 m/s |
| `nms_radius` | 2 frames | the tighter eval radius |
| `max_dist` (rule, next step) | 0.20 player heights | 0.36 m at 1.80 m: ball radius 0.11 m, half a foot width 0.05 m, twice about 0.1 m of keypoint and ball error |
| Pose height bound (rule, next step) | keypoint height over the longer box side within 0.6 to 1.6 | B2: median 0.93, a cut-off player gives several times the box |

- `min_change`: gravity alone gives up to 0.35 between the two fits (0.07 diameters per frame each frame for a side-on camera, fit centres 5 frames apart), position noise of 4 px on a 16 px ball about 0.09 (1 sigma). Touches that change the ball's velocity by less than 3.9 m/s are missed by design.
- Synthetic check (60 frames, 400 seeds, 16 px ball): no candidate on a straight flight or on a parabola under gravity with 1 px of noise; a kink of 1.0 or 2.0 diameters per frame gives one candidate within 2 frames in every run, also with 4 px of noise; a kink of exactly 0.7 is found in about 60% of the runs; with 30% of the frames missing a kink of 2.0 is found in 96%.
- `min_samples` was 2 in the approved plan and is 3: with 4 px of noise a straight flight gave 0.34 false candidates per 60 frames with 2 and 0.01 with 3 (a velocity from two neighbouring positions is too noisy). Changed on the synthetic check, before any run on the cohort.

Baseline (`rule: kink`, configs `b3_kink_gt` and `b3_kink_track`): every candidate is a touch of the player whose ground-truth box is nearest the ball on that frame (k = 1, right in 89.5% of the labelled touches, B2). No pose. `bfcv run <config>` writes `outputs/<config>/touches.parquet`.

Eval (`bfcv.touch.contact_eval`, `bfcv eval <config>`): detections and labels of a clip are matched one to one by ascending frame distance within 2 and within 5 frames. Precision is matched over detections, recall matched over labels, attribution accuracy the share of matched labels with a `track_id` whose detection names that player. A detection inside the window without a label is a false positive; one up to the radius outside the window counts only if it matches a label at the window's edge. Counts are pooled per action before any ratio. The results table carries config and commit like the Project 1 eval. Each eval also scores the labels against themselves, which must be perfect.

Known limits, written down before the run:

- A bounce next to a player is a touch for the rule. Depth is not checked (B4).
- Two touches less than 3 frames apart give one candidate.
- The pipeline ball is off the ball in 23.0% and 28.9% of the ground-truth frames, SNGS-193 follows a static object, and the ground-truth ball box lags on a fast ball.

Baseline result 2026-10-06 (`bfcv eval b3_kink_gt` and `b3_kink_track`, commit 127853f, 33 windows, 391 labels; the labels scored against themselves are perfect in both runs):

| Ball | Action | Labels | Detections | Precision ±2 | Recall ±2 | Attribution ±2 | Precision ±5 | Recall ±5 | Attribution ±5 |
|---|---|---|---|---|---|---|---|---|---|
| Ground truth | Corner | 233 | 239 | 59.8% | 61.4% | 92.2% | 62.3% | 63.9% | 91.8% |
| Ground truth | Direct free-kick | 158 | 152 | 56.6% | 54.4% | 89.5% | 59.2% | 57.0% | 87.5% |
| Ground truth | All | 391 | 391 | 58.6% | 58.6% | 91.2% | 61.1% | 61.1% | 90.3% |
| Track | Corner | 233 | 347 | 30.8% | 45.9% | 71.4% | 34.9% | 51.9% | 67.2% |
| Track | Direct free-kick | 158 | 276 | 26.4% | 46.2% | 68.8% | 29.7% | 51.9% | 66.7% |
| Track | All | 391 | 623 | 28.9% | 46.0% | 70.4% | 32.6% | 51.9% | 67.0% |

Recall within ±5 per labelled body part:

| Ball | Foot (315) | Head (46) | Other (30) |
|---|---|---|---|
| Ground truth | 56.2% | 95.7% | 60.0% |
| Track | 46.7% | 76.1% | 70.0% |

- With a perfect ball the trajectory change alone finds 61% of the touches, and 61% of its candidates are touches. This is the ceiling of rule v1 on recall: the proximity test only removes candidates.
- Headers are found (96%), foot touches are the loss (56%). The clips with many short foot touches are the weakest: SNGS-109 26.1% (23 labels, 6 detections), 100 20.0%, 198 25.0%, 122 41.2%, 050 40.0%. Consistent with the stated limit of `min_change` (touches below 3.9 m/s) and of two touches inside one fit window; not looked at per touch.
- Timing is not the problem: ±2 and ±5 differ by 2.5 points on the ground-truth ball. A candidate is either on the touch or not near one.
- The pipeline ball costs 9 points of recall (51.9% against 61.1%) and half of the precision (32.6% against 61.1%): 623 candidates against 391, the extra ones come from the track (jumps between objects, piece ends). SNGS-103 has 47 candidates for 13 labels, 071 41 for 8, 135 32 for 11.
- Nearest-box attribution is right in 90% of the matched touches on the ground-truth ball, as B2 measured at the label frames (89.5%), and in 67% on the track.
- Nothing was changed after the run.

Pass rule of the contact rule, fixed 2026-10-06 after the baseline and before the rule's first run. Per variant and action, within ±5 frames, against the kink baseline of the same variant and action: precision at least 15 points higher, recall at most 5 points lower, attribution at least 90% on the ground-truth ball and 80% on the track. All three hold or the rule is not met; the bounds do not move.

| Ball | Action | Precision ±5 | Recall ±5 | Attribution ±5 |
|---|---|---|---|---|
| Ground truth | Corner | >= 77.3% | >= 58.9% | >= 90% |
| Ground truth | Direct free-kick | >= 74.2% | >= 52.0% | >= 90% |
| Track | Corner | >= 49.9% | >= 46.9% | >= 80% |
| Track | Direct free-kick | >= 44.7% | >= 46.9% | >= 80% |

- The rule is judged on precision and attribution: it cannot raise recall above the baseline, and the recall bound only limits what the proximity test may cost.
- Raising recall (a lower `min_change`, another kink test) would now be chosen on the cohort numbers. It is not part of rule v1; if wanted, it is its own disclosed round after the rule's numbers.

Pose around the track ball (`bfcv run b3_pose_track`, config `b3_pose_track`): the pose stage of B2 with the players picked by the round 3 track instead of the ground-truth ball, same model and `nearest_k` 2, ground-truth player boxes. Lost runs of the track up to 10 frames are interpolated as in the contact rule, so a pose exists wherever the rule reads the ball. `b2_pose_gt` is unchanged (the ball positions are now an argument of `pose_clip`). 
Pose run on the track ball, 2026-10-06, all 33 windows:

| | Window frames | Without a ball position | Poses | Both feet scored | At least one foot | Keypoint height | Median keypoint / box height |
|---|---|---|---|---|---|---|---|
| Corner | 10,053 | 521 (5.2%) | 19,029 | 90.3% | 97.4% | 95.5% | 0.93 |
| Direct free-kick | 7,181 | 154 (2.1%) | 14,054 | 91.0% | 98.3% | 97.3% | 0.92 |
| All | 17,234 | 675 (3.9%) | 33,083 | 90.6% | 97.8% | 96.3% | 0.93 |

- Pose quality is the same as on the ground-truth ball (B2: both feet 90.2%, keypoint height 95.8%, ratio 0.93). 17 ms per pose.

Rule (`rule: contact`, configs `b3_contact_gt` and `b3_contact_track`, `bfcv.touch.contact.contact_candidates` and `select_touches`):

- The candidates are those of the baseline: same trajectory change settings, same ball.
- For a candidate on frame t the distance from the ball centre to each posed player's body points is taken on t - 1, t and t + 1, each with the ball position and the poses of that frame, in that player's keypoint heights. Body points: segment heel to big toe of each foot, segment head to neck; both keypoints at score 0.3 or more. A pose whose keypoint height over the longer side of the player box is outside 0.6 to 1.6 is not used.
- The candidate is a touch if the smallest distance is at most `max_dist` 0.20. It goes to that player and body point (`left_foot`, `right_foot`, `head`).
- Ground-truth variant: ball boxes and `outputs/b2_pose_gt/pose.parquet`. Pipeline variant: round 3 track and `outputs/b3_pose_track/pose.parquet`.
- `bfcv run` also writes `candidates.parquet`: every peak from 0.5 diameters per frame with its nearest body point. `bfcv eval` prints the pass rule per action and a sweep over `min_change` 0.5, 0.7, 1.0 and `max_dist` 0.15, 0.20, 0.30 from that table. The sweep is a diagnostic; the rule's values are 0.7 and 0.20.
- Further limit: the B2 pose table has no pose on frames without a ground-truth ball box (5.2% of the window frames), so a candidate inside such a gap has no pose on the ground-truth variant.

Rule result 2026-10-06 (`bfcv eval b3_contact_gt` and `b3_contact_track`, run on commit 61a09d1, the same code as 1fde816 after the rebase; 33 windows, 391 labels, self-check perfect in both runs):

| Ball | Action | Detections | Precision ±2 | Recall ±2 | Attribution ±2 | Precision ±5 | Recall ±5 | Attribution ±5 |
|---|---|---|---|---|---|---|---|---|
| Ground truth | Corner | 126 | 82.5% | 44.6% | 92.3% | 86.5% | 46.8% | 91.7% |
| Ground truth | Direct free-kick | 81 | 84.0% | 43.0% | 95.1% | 87.7% | 44.9% | 93.8% |
| Ground truth | All | 207 | 83.1% | 44.0% | 93.3% | 87.0% | 46.0% | 92.5% |
| Track | Corner | 160 | 48.8% | 33.5% | 86.8% | 55.6% | 38.2% | 82.8% |
| Track | Direct free-kick | 149 | 38.9% | 36.7% | 75.0% | 43.6% | 41.1% | 71.9% |
| Track | All | 309 | 44.0% | 34.8% | 82.0% | 49.8% | 39.4% | 78.5% |

Recall within ±5 per labelled body part, baseline to rule:

| Ball | Foot (315) | Head (46) | Other (30) |
|---|---|---|---|
| Ground truth | 56.2% to 45.1% | 95.7% to 65.2% | 60.0% to 26.7% |
| Track | 46.7% to 37.1% | 76.1% to 58.7% | 70.0% to 33.3% |

| Pass rule, ±5 | Precision | Recall | Attribution | |
|---|---|---|---|---|
| Ground truth, corner | 86.5% (>= 77.3%), yes | 46.8% (>= 58.9%), no | 91.7% (>= 90%), yes | not met |
| Ground truth, direct free-kick | 87.7% (>= 74.2%), yes | 44.9% (>= 52.0%), no | 93.8% (>= 90%), yes | not met |
| Track, corner | 55.6% (>= 49.9%), yes | 38.2% (>= 46.9%), no | 82.8% (>= 80%), yes | not met |
| Track, direct free-kick | 43.6% (>= 44.7%), no | 41.1% (>= 46.9%), no | 71.9% (>= 80%), no | not met |

- The pass rule is not met in any of the four cases, each time on recall. The thresholds and the bounds stay.
- The proximity test does what it was built for on precision and attribution. On the ground-truth ball it removes 125 of the baseline's 152 false candidates (precision 61.1% to 87.0%) and attribution rises from 90.3% to 92.5%. On the track it removes 265 of 420 (precision 32.6% to 49.8%) and attribution rises from 67.0% to 78.5%.
- It costs a quarter of the true touches: 59 of 239 matched labels on the ground-truth ball, 49 of 203 on the track. Allowed were 5 points of recall; the loss is 15 and 12.5 points.
- Headers lose most among the body points the rule has: 44 of 46 found by the trajectory change, 30 left on the ground-truth ball. `other` drops from 18 to 8 of 30, as expected without a body point for hand, chest and thigh. Foot touches drop from 177 to 142 of 315.
- Missing poses are not the cause: 5 of 391 candidates have no usable pose on the ground-truth ball, 1 of 623 on the track. The dropped touches have a pose and a distance above 0.20 heights. Why (the peak a frame or two off a fast ball, depth, keypoint error) has not been looked at per touch.
- Free kicks on the track are the weakest case and fail all three bounds. SNGS-071 keeps 29 detections for 8 labels, SNGS-135 14 for 11 with 2 matched, SNGS-198 9 for 12 with 1 matched.
- Sweep (diagnostic, all clips, ±5, precision / recall / attribution). Ground-truth ball:

| `min_change` | `max_dist` 0.15 | 0.20 | 0.30 |
|---|---|---|---|
| 0.5 | 84.6% / 49.1% / 93.9% | 82.5% / 55.5% / 91.7% | 77.6% / 63.7% / 91.5% |
| 0.7 | 87.8% / 40.7% / 94.1% | **87.0% / 46.0% / 92.5%** | 84.5% / 52.9% / 92.9% |
| 1.0 | 90.5% / 31.7% / 93.2% | 91.1% / 36.8% / 91.2% | 89.7% / 42.5% / 91.7% |

Track:

| `min_change` | `max_dist` 0.15 | 0.20 | 0.30 |
|---|---|---|---|
| 0.5 | 51.6% / 40.9% / 77.5% | 51.4% / 45.5% / 79.8% | 48.4% / 48.8% / 80.0% |
| 0.7 | 49.8% / 35.0% / 75.8% | **49.8% / 39.4% / 78.5%** | 47.4% / 42.7% / 78.8% |
| 1.0 | 46.2% / 27.9% / 71.3% | 45.6% / 30.7% / 75.0% | 44.0% / 34.0% / 75.8% |

- On the ground-truth ball both thresholds trade recall for precision as expected, and 0.5 with 0.30 would beat the kink baseline on both (77.6% and 63.7% against 61.1% and 61.1%). On the track precision hardly moves with either threshold (44% to 52%): the false detections there are not weak kinks far from a player, they are track errors next to players. The ball track, not the contact logic, bounds the pipeline variant.
- The values in the sweep are read off the cohort. Taking any of them would be a disclosed second round, not rule v1.
- Nothing was changed after the run.

Diagnosis of the dropped touches, 2026-10-06 (script in the session scratchpad, aggregates only, nothing changed). Question: why does the proximity test drop a quarter of the touches the trajectory change finds. Taken over the kink candidates matched to a label within ±5: 239 on the ground-truth ball (179 kept, 60 dropped), 203 on the track (149 kept, 54 dropped).

| | Ground-truth ball | Track |
|---|---|---|
| Dropped: foot / head / other | 36 / 14 / 10 | 34 / 8 / 12 |
| Share dropped: foot / head / other | 20.3% / 31.8% / 55.6% | 23.1% / 22.9% / 57.1% |
| Distance of the dropped, p25 / p50 / p75 (bound 0.20) | 0.24 / 0.31 / 0.42 | 0.31 / 0.40 / 0.84 |
| Dropped within 0.25 / within 0.30 | 19 / 27 of 60 | 8 / 13 of 54 |
| Dropped beyond 0.50 | 10 | 23 |
| Candidate within 1 frame of the label: kept / dropped | 84.9% / 71.7% | 77.2% / 53.7% |
| Labelled player has no pose at the candidate ±1 | 0 | 17 (31.5%) |
| Pose of the labelled player not usable (height) | 6 (10.0%) | 0 |
| Nearest body point is the labelled player's | 78.2% | 45.1% |
| Ball measured on the candidate frame: kept / dropped | 99.4% / 96.7% | 71.8% / 70.4% |
| Ball step at the label, diameters per frame, median: kept / dropped | 1.00 / 0.83 | 0.87 / 1.02 |

What a wider frame radius or bound would let through (share with a body point inside the bound; the rule is radius 1, bound 0.20):

| Ball | Group | Bound | r = 1 | r = 2 | r = 3 | r = 5 |
|---|---|---|---|---|---|---|
| Ground truth | Dropped touches (60) | 0.20 | 0.0% | 11.7% | 26.7% | 35.0% |
| Ground truth | False candidates (152) | 0.20 | 18.4% | 22.4% | 24.3% | 38.8% |
| Ground truth | Dropped touches (60) | 0.30 | 45.0% | 56.7% | 63.3% | 71.7% |
| Ground truth | False candidates (152) | 0.30 | 25.7% | 30.9% | 35.5% | 48.7% |
| Track | Dropped touches (54) | 0.20 | 0.0% | 16.7% | 42.6% | 59.3% |
| Track | False candidates (420) | 0.20 | 38.1% | 47.1% | 55.7% | 69.0% |
| Track | Dropped touches (54) | 0.30 | 24.1% | 51.9% | 74.1% | 79.6% |
| Track | False candidates (420) | 0.30 | 45.2% | 52.9% | 62.6% | 75.7% |

- Ground-truth ball: the dropped touches are near misses, not far misses. Half lie within 0.31 heights, a third within 0.25; only 10 of 60 are beyond 0.50. The bound of 0.20 is tight rather than the idea wrong.
- The guess that the peak sits a frame or two off a fast ball explains little. Timing is somewhat worse for the dropped (71.7% within a frame against 84.9%), but a radius of 2 at the same bound brings back 7 of 60 and the ball is not faster at the dropped touches (0.83 against 1.00 diameters per frame).
- Headers are dropped at 0.22 to 0.42 (median 0.26). The bound was derived for a foot. For a header the ball centre is a ball radius (0.11 m) plus about a head radius (0.10 m) from the head-to-neck segment before any error, 0.12 heights, which leaves 0.08 for keypoint and ball error where the foot has 0.11. This reasoning comes after the numbers.
- `other` loses 10 of 18, as designed: no body point for hand, chest and thigh.
- Pose is a small part: 6 of 60 have no usable pose of the labelled player, and for 12 of 55 the nearest body point belongs to another player.
- On the ground-truth ball the best the two knobs give is about 84% precision at 53% recall (bound 0.30, radius 1, the sweep's cell). The corner recall bound of 58.9% is 2.5 points under what the kink alone finds (61.4% of 233 would be the ceiling of the rule there), so no setting of the proximity test meets the pass rule without giving the precision back.
- Track: the loss is the ball, not the bound. For 17 of 54 dropped touches the toucher was never posed because the track sat elsewhere, 23 are beyond 0.50, and the nearest body point is the toucher's in 45%. Of the 420 false candidates 38% have a body point within 0.20 already: the track's wrong boxes are boots, heads and gloves (seen in the crops of B3 step 1), so a false kink next to a body part passes a proximity test by construction. Every widening lets through more false candidates than touches (radius 3 at 0.20: 23 touches against 74 false candidates).
- Where the touches are lost, of 391 labels within ±5: the trajectory change finds 61.1% on the ground-truth ball and the proximity test keeps 46.0%; on the track 51.9% and 39.4%. The largest single loss is the candidate step (39 points), before any proximity test.
- Consequence: no second round on `max_dist` or the frame radius. On the ground-truth ball it would buy about 7 points of recall for 3 of precision and still miss the pass rule; on the track it loses. The levers are the candidate step (why the trajectory change misses 39% of the touches, mostly foot touches) and the ball track.

Diagnosis of the missed touches, 2026-10-06 (script in the session scratchpad, aggregates only, nothing changed). Question: which labels does the trajectory change miss, and can the candidate step be fixed by its bound or its window. Labels not matched by a candidate within ±5: 152 of 391 on the ground-truth ball, 188 on the track.

| | Ground-truth ball | Track |
|---|---|---|
| Missed: foot / head / other | 138 / 2 / 12 | 168 / 11 / 9 |
| Share missed: foot / head / other | 43.8% / 4.3% / 40.0% | 53.3% / 23.9% / 30.0% |
| Set-piece kick (first label of the clip) missed | 3 of 33 | 14 of 33 |
| Why: change below the bound | 139 (91.4%) | 141 (75.0%) |
| Why: ball not measured around the label | 7 (4.6%) | 39 (20.7%) |
| Why: candidate nearby taken by another label, or no peak | 6 (3.9%) | 8 (4.3%) |
| Largest change within ±2, median: found / missed (bound 0.70) | 1.62 / 0.31 | 1.72 / 0.26 |
| Missed with a change of 0.50 to 0.70 / below 0.35 | 41 / 79 | 25 / 92 |
| Ball speed before / after, median, found | 0.47 / 0.97 | 0.47 / 0.79 |
| Ball speed before / after, median, missed | 0.24 / 0.30 | 0.19 / 0.26 |
| Missed with speed before plus after below 0.70 | 86 of 141 | 99 of 125 |
| Same player as the label before: found / missed | 26.8% / 54.6% | 28.6% / 47.3% |
| Another label within 5 frames: found / missed | 3.0% / 5.9% | 3.5% / 4.8% |

Speeds and changes in ball diameters per frame (1.0 is 5.5 m/s).

Trajectory change alone at other bounds (diagnostic; detections, precision, recall within ±5):

| Ball | `half_window` | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 1.0 |
|---|---|---|---|---|---|---|---|---|
| Ground truth | 5 | 1631, 21.5%, 89.5% | 1263, 25.7%, 82.9% | 834, 36.3%, 77.5% | 595, 47.9%, 72.9% | 476, 55.3%, 67.3% | **391, 61.1%, 61.1%** | 271, 70.8%, 49.1% |
| Ground truth | 3 | 2141, 16.8%, 91.8% | 1550, 21.2%, 83.9% | 1114, 27.1%, 77.2% | 813, 34.8%, 72.4% | 613, 42.6%, 66.8% | 484, 50.0%, 61.9% | 286, 64.7%, 47.3% |
| Track | 5 | 1253, 23.1%, 74.2% | 906, 29.8%, 69.1% | 765, 32.8%, 64.2% | 700, 32.7%, 58.6% | 657, 33.2%, 55.8% | **623, 32.6%, 51.9%** | 534, 31.3%, 42.7% |
| Track | 3 | 714, 32.2%, 58.8% | 503, 39.8%, 51.2% | 423, 40.9%, 44.2% | 389, 41.1%, 40.9% | 365, 41.6%, 38.9% | 339, 40.1%, 34.8% | 287, 38.0%, 27.9% |

- The missed touches are slow-ball foot touches. On the ground-truth ball 138 of 152 are `foot`, the ball moves at a median 0.24 diameters per frame before and 0.30 after (1.3 and 1.7 m/s), and for 86 of 141 the speeds before and after add up to less than the bound, so the change cannot reach it whatever the fit. Over half follow a touch of the same player: dribbling and carrying.
- Fast-ball touches are found: 44 of 46 headers and 30 of 33 set-piece kicks on the ground-truth ball.
- Crowded labels are not the cause (6% of the missed have another label within 5 frames), nor is the peak rule (6 of 152).
- The bound is not the lever. On a perfect ball, lowering it from 0.7 to 0.5 buys 12 points of recall for 13 of precision, to 0.3 another 10 for 22. Below about 0.5 the change of a slow touch is not separable from the noise of the fits. A shorter window is worse at every bound.
- On the track precision does not move with the bound at all (31% to 33% from 0.3 to 1.0): the false candidates are large jumps of the track, not weak kinks.
- New on the track: the set-piece kick is missed in 14 of 33 clips (3 on the ground-truth ball), and for 39 missed labels the ball is not measured around the touch. Not looked at further; the resting ball before the kick is a candidate cause (the static rule of the ball track down-weights an object that does not move).
- Consequence: the trajectory change has plateaued as a detector of all touches. It finds the touches that redirect a moving ball and cannot find the soft ones; no setting of rule v1 changes that. This is the condition the plan sets for B5 ("only if rules plateau"). What remains open is whether the soft touches matter for the applications, which are about first contact after a set piece.

Eval by event type, added 2026-10-06 after both diagnoses (`bfcv.touch.contact_eval.EVENTS`, printed and stored by `bfcv eval` for every contact config):

- A label's event type comes from its place among the clip's labels in frame order: `kick` is the first (the set-piece kick), `first_contact` the second (the first touch after it), `later` every other one. It is fixed by the labels alone, not by what was detected.
- Per event type: labels, recall and attribution accuracy within ±2 and ±5. No precision: a detection without a label has no event type.
- This split is post-hoc. It was chosen after the rule's numbers and the diagnoses showed that the fast-ball touches are found and the slow ones are not; it does not change the pass rule, which stays not met. Its purpose is to say whether rule v1 serves the applications, which ask who wins the first contact after a set piece.

Result by event type, 2026-10-06 (`bfcv eval` on the stored touches of the four configs, commit 7b79dce, the branch tip that became 172a79a on main; overall tables unchanged, self-check perfect). Recall and attribution within ±5, all clips; 33 kicks, 31 first contacts (two clips have one label), 327 later touches:

| Config | Kick recall | Kick attribution | First contact recall | First contact attribution | Later recall | Later attribution |
|---|---|---|---|---|---|---|
| Kink, ground-truth ball | 90.9% | 96.4% | 83.9% | 78.3% | 56.0% | 90.9% |
| Rule, ground-truth ball | 66.7% | 100.0% | 64.5% | 77.8% | 42.2% | 93.3% |
| Kink, track | 57.6% | 82.4% | 74.2% | 50.0% | 49.2% | 67.5% |
| Rule, track | 39.4% | 90.9% | 61.3% | 50.0% | 37.3% | 81.2% |

Per action, recall within ±5:

| Config | Kick, corner (17) | Kick, free kick (16) | First contact, corner (17) | First contact, free kick (14) |
|---|---|---|---|---|
| Kink, ground-truth ball | 82.4% | 100.0% | 88.2% | 78.6% |
| Rule, ground-truth ball | 47.1% | 87.5% | 64.7% | 64.3% |
| Kink, track | 41.2% | 75.0% | 70.6% | 78.6% |
| Rule, track | 17.6% | 62.5% | 58.8% | 64.3% |

- The trajectory change finds the two events the applications need on a perfect ball: 30 of 33 kicks and 26 of 31 first contacts, against 56% of the later touches. That part of the expectation holds.
- The rule does not serve them. The proximity test takes the kick from 90.9% to 66.7% and the first contact from 83.9% to 64.5%, a larger loss than on the later touches. On corners it keeps 8 of 17 kicks: the taker stands at the edge of the pitch or of the image. Not looked at per clip.
- Who wins the first contact is the hard attribution case. On the ground-truth ball 78% of the found first contacts go to the right player (18 of 23 with a player id), against 91 to 93% of the later touches, and the pose brings nothing over the nearest box there (77.8% against 78.3%). On the track it is 50%.
- On the track the kick is the weak event, 41.2% of the corner kicks even before the proximity test. The resting ball in the corner is not in the track.
- One first contact is 3.2 points of recall. These numbers order the cases; they do not carry a second digit.
- Verdict: rule v1 is not fit for the first-contact application either. On a perfect ball it finds two of three first contacts and names the right player for about three of four of those; on the pipeline ball three of five and one of two. For these two events the kink baseline with the nearest box is the better detector (recall 84% and 91% at the same attribution), at 61% precision overall.
- Nothing was changed after the run.

Decision 2026-10-06: B3 closes here. P2-M1 (B1 to B3, first measured numbers) is reached.

- Rule v1 is built and measured on the ground-truth ball and on the pipeline ball. Its pass rule is recorded as not met in all four cases, each time on recall, and it is not fit for the first-contact application either. No threshold or bound was moved after a run.
- What the numbers say: the trajectory change finds the touches that redirect a moving ball and misses soft foot touches (61% of all touches on a perfect ball); the proximity test as a gate buys precision (61% to 87%) and costs a quarter of the true touches; the pipeline variant is bound by the ball track, not by the contact logic.
- The ground-plane distance is not built. It was planned as a reported feature on the ground-truth variant; the losses are recall and attribution, not precision, so it would not address them. It can come back as a feature of B5.
- For the same reason B4 (depth check, a precision tool) is not the next step. Next is B5, planned in its own session: the plan's condition "only if rules plateau" is met and documented above. Starting points: proximity as a feature instead of a gate, the trajectory change at every frame instead of only at its peaks, and an evaluation that holds out whole clips (391 labels on 33 clips).
- Open beside B5, small and independent: the ball track misses the resting ball before the kick (41% of the corner kicks found on the track).

## B4: Depth check

```python
BALL_DIAMETER_M = 0.22


def depth_consistency(ball_diam_px: float, player_height_px: float, player_height_m: float = 1.80) -> float:
    """Near 1.0: ball and player at similar camera depth.

    Below 1.0: ball further from camera. Above 1.0: ball closer to camera.
    Noisy for small balls (1 px is about 10% at 10 px diameter).
    """
    expected = BALL_DIAMETER_M / player_height_m
    observed = ball_diam_px / player_height_px
    return observed / expected
```

- [x] Compare: rules only / + size ratio / + Depth Anything. Keep only what improves eval **Closed 2026-11-24 by the owner, not done:** superseded by the learned touch classifier (B5), which chose its features in its own measured rounds.

B4 was taken up after B5, on 2026-10-06, for the attribution and not for the touch detector. The reason is the diagnosis of the wrong first contacts at the end of B5: in most wrong attributions another player's foot or head is nearer the ball in the image, the size ratio above is the same for the right and the wrong player, and the dataset holds no further set pieces to label. Depth is the one cue of this plan not yet tried against that cause.

Depth stage (`bfcv.touch.depth`, `DepthEstimator` in `bfcv.interfaces`, configs `b4_depth_gt` and `b4_depth_track`), settings fixed before the first run on the cohort:

| Setting | Value | Reason |
|---|---|---|
| Model | Depth Anything V2 Small through `transformers`, revision pinned ([model card](https://hf.co/depth-anything/Depth-Anything-V2-Small-hf)) | Apache 2.0; the Base and Large weights are non-commercial. `transformers` is already a dependency |
| Output | relative inverse depth, larger is nearer | scale and offset differ per image, so only players of one frame are compared |
| Frames | the frames of the stored touches (`b5_touch_gt`, `b5_touch_track_kick`) and each label frame with the 2 before and after it | the frames the attribution ranks and trains on |
| Crop | a square around the ball, side twice the reach of the 5 candidate boxes, 518 to 1080 px, shifted into the frame at the border, resized to 518 px | on the whole frame a 10 px ball is under 3 px at the model's resolution |
| Player depth | median over the middle 40% of the box width and 20% to 60% of its height | the torso, little background |
| Ball depth | median over a square of the ball's diameter; the ring one diameter around it is stored beside it | the ring shows whether the ball stands out from what it is seen against |
| Depth gap of a candidate | absolute difference of ball depth and player depth | the quantity the premise is about |

Built differently from the approved plan in one point: the ball is read over a square of its diameter on both balls, not over the ground-truth box on one and a square on the other.

Premise, fixed before the run, on the step 1 attributions (`b5_attr_gt`, `b5_attr_track`), matched touches at ±5 frames:

1. Of the wrong ones where the labelled and the picked player are both candidates with a depth: the labelled player has the smaller depth gap.
2. Of the right ones: the picked player has a smaller depth gap than the candidate with the second highest score.

Depth goes into the ranker only if both shares are at least two thirds on both balls; chance is one half. Reported beside it and not gated: the same for first contact alone, how far the ball's depth is from its ring, and how often the smallest depth gap is the nearest box. If the premise fails, the numbers are recorded here and depth is not built into the ranker.

If it holds, the ranker gets the depth as an optional feature group and is kept by the rule of attribution step 2: more touches right overall and not fewer at first contact, on both balls, against step 1.

Known before the run:

- The same 33 clips the diagnosis was made on.
- A check of the stage on 43 frames of four clips, picked by frame number without labels or touches: 242 ms per frame on CPU; 96% of the candidates have a depth (a torso can lie outside the crop); the ball differs from its ring by 2.5% of the spread of the candidates' depths (median). The model hardly separates a ball of 8 to 19 px from what is behind it. At a touch that is the player the ball is in front of in the image, so the depth gap may only repeat the image distance. The premise check measures whether it does.

Depth runs and premise, 2026-10-06 (commit of the stage: #55; nothing was changed after the run):

| | Ground-truth ball | Track |
|---|---|---|
| Frames asked for, run | 2054, 2034 | 2163, 2120 |
| Candidates, with a player depth | 10,074, 94.2% | 10,500, 94.8% |
| Median crop side, median ball diameter | 690 px, 16.0 px | 688 px, 22.0 px |
| Time per frame on CPU | 362 ms | 403 ms |
| Matched touches with a player id: right, wrong (step 1 attribution) | 289, 27 | 234, 35 |
| **1. Wrong: labelled player has the smaller depth gap than the picked one** | **10 of 26 (38%)** | **14 of 26 (54%)** |
| **2. Right: picked player has the smaller depth gap than the runner-up** | **212 of 266 (80%)** | **151 of 206 (73%)** |
| Premise (both at least 67%) | does not hold | does not hold |
| First contact alone: 1. / 2. | 0 of 4 / 14 of 19 | 2 of 6 / 8 of 13 |
| Smallest depth gap of the candidates is the labelled player (the stored attribution on the same touches) | 192 of 316, 61% (91%) | 134 of 244, 55% (86%) |
| Smallest depth gap is the nearest box | 62% | 57% |
| Ball against its ring, over the spread of the candidates' depths, median | 0.017 | 0.013 |

- **The premise does not hold on either ball. Depth is not built into the ranker.** Where the attribution is wrong, the depth gap points to the labelled player in 38% and 54% of the cases, at or below chance. It says nothing the ranker does not have where the ranker fails.
- Where the attribution is right the depth gap agrees with it in 73 to 80%. So the map is not noise; it mostly repeats what the image distance already gives, and it is weaker: as a rule on its own it names the labelled player in 61% and 55%, against 86.7% and 83.6% for the nearest box.
- At first contact it is worst: 0 of 4 and 2 of 6, and the labelled player is fourth or fifth by depth gap in all four wrong cases on the ground-truth ball.
- The ball is not resolved. Its depth differs from the ring around it by under 2% of the spread of the candidates' depths. The value read at the ball is the depth of what the ball is seen against.
- What was not tested: depth as a feature inside the ranker (stopped by the premise rule), the larger Depth Anything weights (non-commercial), a metric depth model, and a player-only depth order without the ball.
- Time per frame was 362 and 403 ms, above the 242 ms of the check on 43 frames.

Outcome for the comparison this section asks for, on the matched touches at ±5 frames: nearest box 86.7% and 83.6%; the ranker with the size ratio among its features 91.5% and 87.0% (the ranker without the size ratio was not run on its own); Depth Anything stopped at the premise. The checkbox above stays open for the user to close. The depth stage and its configs stay in the repository as the record.

## B5: Learned classifier (only if rules plateau)

- [x] Gradient-boosted trees (scikit-learn) on windowed rule features
- [x] Small temporal model (1D CNN or GRU) if the trees plateau (built and measured 2026-10-09 without a shown plateau, by the user's order of work; pass rule not met, not adopted; the trees on 15-frame rows did better, see "Touch precision")

The condition is met: B3 closed with the trajectory change at its plateau (61% of the touches on a perfect ball) and the proximity test costing a quarter of the true touches as a gate.

Decided 2026-10-06, before any classifier code ran on the cohort:

- **What is scored:** every frame of a label window (17,234), not only the peaks of the trajectory change. A touch is a peak of the model's score. Attribution stays the nearest player box, as in the kink baseline; a learned attribution is decided after these numbers.
- **Model:** `HistGradientBoostingClassifier` of the pinned scikit-learn 1.8.0 (BSD-3) instead of LightGBM, which this section named before. Same family of model, no new dependency, `uv.lock` unchanged next to the bit-exact goldens. It sits behind `FrameClassifier` (`bfcv.interfaces`); scikit-learn is used only by the adapter `HistGbFrameClassifier`.
- **Both balls**, as in B3: `b5_touch_gt` (ground-truth ball boxes, `b2_pose_gt` poses) and `b5_touch_track` (round 3 track, `b3_pose_track` poses). Ground-truth player boxes in both.
- **Pass rule**, per ball over all clips at ±5 frames, out of fold: F1 at least 5 points above the better of the two B3 baselines, and precision and recall each not below the kink baseline. All three hold or the rule is not met; the bounds do not move.

| Ball | Kink (precision / recall / F1) | Rule v1 | F1 | Precision | Recall |
|---|---|---|---|---|---|
| Ground truth | 61.1% / 61.1% / 61.1 | 87.0% / 46.0% / 60.2 | >= 66.1% | >= 61.1% | >= 61.1% |
| Track | 32.6% / 51.9% / 40.0 | 49.8% / 39.4% / 44.0 | >= 49.0% | >= 32.6% | >= 51.9% |

- Per action, body part and event type are reported and not gated: 31 first contacts, one is 3 points.
- Nothing is known yet about what a model can reach, so unlike the B3 bounds these are not checked against a ceiling. The precision and recall bounds are the kink's own numbers and therefore reachable.

Protocol (`bfcv.touch.classifier.held_out_scores`), fixed 2026-10-06 and written into both configs:

| Setting | Value | Reason |
|---|---|---|
| Held out | one match at a time, 9 folds | the 33 clips come from 9 matches; every stored touch comes from a model that did not see its match |
| Target | frame within 2 frames of a label | the tighter eval radius; about 5 positive frames per touch |
| Threshold | per fold, grid 0.05 to 0.95 in steps of 0.05, best F1 at ±5 on out-of-fold scores of the clips of the 8 training matches (4 folds by match), of equal ones the lowest | the held-out match never enters it |
| Peak | score at the threshold or more, no larger value within 2 frames | the B3 peak rule (`candidate_frames`) |
| Model | `max_iter` 200, `learning_rate` 0.05, `max_leaf_nodes` 8, `min_samples_leaf` 20, `l2_regularization` 1.0, `class_weight` balanced, no early stopping, `random_state` 0 | small and regularised for about 2,000 positive frames; no search over these values |

Features (`bfcv.touch.features.frame_features`, 39 columns, NaN where a value cannot be measured; the trees take NaN as it is):

- Trajectory group (25), in ball diameters per frame with the camera motion taken out: the trajectory change with half windows 5 and 3, at the frame and 1, 2 and 3 frames before and after, and its height over the largest value within 2 frames; speed before and after, their balance (after minus before over their sum), the angle between the two velocities; observed positions in each fit, ball observed, frames to the nearest observed position, ball diameter in pixels.
- Proximity group (14), in player keypoint heights with the B3 pose bound of 0.6 to 1.6: the smallest foot and head distance over the posed players at the frame, over ±1 and ±2 frames, and for the second nearest posed player; foot distance 3 frames before and after against the frame; distance to the nearest and second nearest player box in box heights, ball height inside the nearest box; a usable pose exists.
- Not a feature: frame index, place in the window, clip, match, action class. The kick sits at frame 152 to 176 in every clip, a position feature would learn that.
- One difference to the approved plan: it listed the ratio of the two speeds. Built is the balance, because the plain ratio has no value for a resting ball before the kick.

Found while building, before any run: the 33 clips come from 9 matches (3 or 4 clips each, `game_id` of the GSR labels). Leave one clip out, as first approved, would train on other clips of the same match: same teams, stadium and camera. Decided by the user on 2026-10-06, before the first run: whole matches are held out (`classifier.fold_by: match`), and the pass rule is judged on that run. The bounds are unchanged; the baselines they come from are rules without training, so the protocol does not touch them.

Diagnostics printed by `bfcv run`, not stored and not part of the pass rule:

- Trajectory group alone, matches held out: what the distance to the players adds as a feature.
- Both groups, one clip held out (33 folds): what sharing a match is worth.

Known limits, written down before the run:

- The label radius of 2 and the eval radius of 5 differ: the model is trained to be within 2 frames and judged within 5.
- The threshold maximises F1; a use that needs recall (first contact) may want a lower one. `frame_scores.parquet` keeps every frame's score, so other thresholds can be read off without a new run. Doing so on the cohort is a diagnostic, not a result.
- Attribution is the nearest box and cannot be better than it was for the kink (90% on the ground-truth ball, 67% on the track; 78% and 50% at first contact).
- On the track the ball bounds the result as in B3: wrong boxes are boots, heads and gloves, so a false kink next to a body part looks like a touch to any model on these features.

`bfcv run b5_touch_gt` writes `outputs/b5_touch_gt/touches.parquet` and `frame_scores.parquet`; `bfcv eval b5_touch_gt` scores the touches like a B3 config, adds F1 to the results table and prints the pass rule. Same for `b5_touch_track`.

Result 2026-10-06 (`bfcv run` and `bfcv eval` on `b5_touch_gt` and `b5_touch_track`, commit 160c0d1, the branch tip with the same code as 691abd1 on main; 33 windows, 17,234 frames, 1,933 positive frames, 391 labels, 9 matches held out in turn; self-check perfect in both runs). First run of each config, nothing changed before or after it.

| Ball | Action | Labels | Detections | Precision ±2 | Recall ±2 | Attribution ±2 | Precision ±5 | Recall ±5 | Attribution ±5 |
|---|---|---|---|---|---|---|---|---|---|
| Ground truth | Corner | 233 | 258 | 71.7% | 79.4% | 87.7% | 77.1% | 85.4% | 85.5% |
| Ground truth | Direct free-kick | 158 | 182 | 70.3% | 81.0% | 90.6% | 73.6% | 84.8% | 88.6% |
| Ground truth | All | 391 | 440 | 71.1% | 80.1% | 88.9% | 75.7% | 85.2% | 86.7% |
| Track | Corner | 233 | 264 | 55.3% | 62.7% | 84.4% | 61.4% | 69.5% | 83.4% |
| Track | Direct free-kick | 158 | 215 | 47.0% | 63.9% | 86.3% | 51.6% | 70.3% | 82.5% |
| Track | All | 391 | 479 | 51.6% | 63.2% | 85.2% | 57.0% | 69.8% | 83.1% |

| Pass rule, all clips, ±5 | F1 | Precision | Recall | |
|---|---|---|---|---|
| Ground truth | 80.1% (>= 66.1%), yes | 75.7% (>= 61.1%), yes | 85.2% (>= 61.1%), yes | met |
| Track | 62.8% (>= 49.0%), yes | 57.0% (>= 32.6%), yes | 69.8% (>= 51.9%), yes | met |

Against the B3 detectors, all clips, ±5 (precision / recall / F1):

| Ball | Kink | Rule v1 | Classifier |
|---|---|---|---|
| Ground truth | 61.1% / 61.1% / 61.1 | 87.0% / 46.0% / 60.2 | 75.7% / 85.2% / 80.1 |
| Track | 32.6% / 51.9% / 40.0 | 49.8% / 39.4% / 44.0 | 57.0% / 69.8% / 62.8 |

Recall within ±5 per labelled body part, kink baseline to classifier:

| Ball | Foot (315) | Head (46) | Other (30) |
|---|---|---|---|
| Ground truth | 56.2% to 86.3% | 95.7% to 93.5% | 60.0% to 60.0% |
| Track | 46.7% to 71.7% | 76.1% to 76.1% | 70.0% to 40.0% |

By event type, recall and attribution within ±5, all clips (33 kicks, 31 first contacts, 327 later touches):

| Config | Kick recall | Kick attribution | First contact recall | First contact attribution | Later recall | Later attribution |
|---|---|---|---|---|---|---|
| Kink, ground-truth ball | 90.9% | 96.4% | 83.9% | 78.3% | 56.0% | 90.9% |
| Classifier, ground-truth ball | 90.9% | 96.4% | 87.1% | 66.7% | 84.4% | 87.5% |
| Kink, track | 57.6% | 82.4% | 74.2% | 50.0% | 49.2% | 67.5% |
| Classifier, track | 54.5% | 100.0% | 77.4% | 61.9% | 70.6% | 83.8% |

Per action, recall within ±5:

| Config | Kick, corner (17) | Kick, free kick (16) | First contact, corner (17) | First contact, free kick (14) |
|---|---|---|---|---|
| Classifier, ground-truth ball | 82.4% | 100.0% | 88.2% | 85.7% |
| Classifier, track | 23.5% | 87.5% | 82.4% | 71.4% |

Diagnostics printed by the same runs (not stored, not part of the pass rule), all clips, ±5:

| Ball | Pass | Detections | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Ground truth | both groups, match held out (the stored run) | 440 | 75.7% | 85.2% | 80.1 |
| Ground truth | trajectory group only, match held out | 389 | 68.6% | 68.3% | 68.5 |
| Ground truth | both groups, clip held out | 440 | 76.1% | 85.7% | 80.6 |
| Track | both groups, match held out (the stored run) | 479 | 57.0% | 69.8% | 62.8 |
| Track | trajectory group only, match held out | 485 | 48.9% | 60.6% | 54.1 |
| Track | both groups, clip held out | 452 | 60.0% | 69.3% | 64.3 |

- The pass rule is met on both balls, with every bound cleared by more than 13 points. F1 rises by 19 points over the better B3 detector on the ground-truth ball and by 19 on the track.
- The gain is where B3 lost: foot touches go from 56% to 86% on the ground-truth ball and from 47% to 72% on the track, the later touches from 56% to 84% and from 49% to 71%. Headers were found before and still are.
- Proximity as a feature does what it could not do as a gate. It adds 12 points of F1 on the ground-truth ball and 9 on the track over the trajectory group alone, raising precision and recall together, where the gate bought 26 points of precision for 15 of recall.
- The trajectory group alone already beats the kink (F1 68.5 against 61.1, 54.1 against 40.0): the change at every frame and at two windows carries more than its peak over one bound.
- Sharing a match is worth little: with one clip held out F1 is 80.6 against 80.1 and 64.3 against 62.8. The stored numbers are the stricter ones.
- Timing: ±2 costs 5.1 points of recall on the ground-truth ball (80.1% against 85.2%) and 6.6 on the track; for the kink it was 2.5 and 5.9. On the ground-truth ball the score peak is less sharp in time than the trajectory change peak.
- The thresholds picked per held-out match lie at 0.75 to 0.85 on both balls, so the choice inside the training matches is stable.
- Attribution did not improve and on the ground-truth ball it is lower: 86.7% against 90.3% for the kink with the same nearest-box rule. A likely reason, not checked: the touches it finds beyond the kink are the soft ones in a crowd, where the nearest box is less often the toucher. On the track it is 83.1% against 67.0%; why has not been looked at.
- First contact: recall 87.1% on the ground-truth ball (27 of 31) and 77.4% on the track (24 of 31), a little above the kink. Who wins it stays the weak point: 66.7% right on the ground-truth ball and 61.9% on the track. One touch is 3 to 5 points here; the order of the cases holds, the digits do not.
- Not improved, on the track: the corner kick is found in 4 of 17 clips (kink 7 of 17). The resting ball in the corner is not in the track, as noted in B3, and the classifier cannot find a touch of a ball it does not have. Touches labelled `other` drop from 70.0% to 40.0% (21 to 12 of 30); not looked at.
- Weak clips. Ground-truth ball: SNGS-100 recall 46.7%, 050 50.0%, 040 66.7%; 100 and 050 were among the kink's weakest too. Track: SNGS-071 36 detections for 8 labels, 066 33 for 12, 103 32 for 13; 071 and 103 had the most false candidates in B3 as well. SNGS-193 has none (the track follows a static object).
- Limits of these numbers: 391 labels by one annotator on 33 clips from 9 matches; ground-truth player boxes in both variants, so the track variant is not yet the pipeline; model settings fixed in advance and not searched, so the result is not tuned and also not the best these features can give.
- Nothing was changed after the run.

Where B5 stands: the first checkbox is done and its pass rule met. The temporal model of the second checkbox is tied to the trees reaching a plateau, which these numbers do not show. Open, each its own decision: the resting ball before the kick in the ball track (corner kicks on the track 23.5%), a learned attribution for first contact (67% and 62%), and the applications, which need both.

### After B5: why the track misses the set-piece kick

Diagnosis 2026-10-06 (script in the session scratchpad, counts only, nothing changed). Question: the classifier on the track finds the kick in 4 of 17 corners and 14 of 16 free kicks; which step loses it. Four causes were written down before the run, with the fix each would need: (a) no box on the ball, (b) boxes but no tracklet, (c) a tracklet but the chain is elsewhere, (d) too few frames before the kick. Per kick (the first label of the clip) the script looks at the cached boxes, the tracklets and the chain of round 3 from the start of the box cache to the kick frame ("before") and in the 10 frames after it ("after"). On the ball means within one diameter of the ground-truth ball. A side counts with at least 3 such frames, what the trajectory features need.

Check of the script: its found counts are those of the evals (classifier 4 of 17 and 14 of 16 on the track, 14 of 17 and 16 of 16 on the ground-truth ball; kink 7 of 17 and 12 of 16 on the track).

| Kicks with at least 3 frames on the ball | Corner, missed (13) | Corner, found (4) | Free kick, found (14) | Free kick, missed (2) |
|---|---|---|---|---|
| A box before the kick (score >= 0.05) | 10 | 4 | 14 | 2 |
| A box after the kick | 5 | 4 | 13 | 1 |
| A tracklet box before | 10 | 4 | 14 | 2 |
| A tracklet box after | 4 | 4 | 13 | 1 |
| The chain before | 4 | 4 | 14 | 1 |
| The chain after | 4 | 4 | 13 | 1 |
| Frames in the cache before the kick, median (min to max) | 39 (10 to 64) | 38 (19 to 45) | 32.5 (15 to 66) | 25 (24 to 26) |
| Resting ball in a tracklet, of those static | 10, 10 | 4, 1 | 14, 14 | 2, 2 |

First cause per missed corner kick, in the order d, a, b, c (the plan said a to d; d has to come first or it shows up as a):

| Cause | Kicks | Clips |
|---|---|---|
| a, no box after the kick | 6 | SNGS-067, 103, 110, 167, 040, 050 |
| a, no box before and after | 2 | SNGS-125, 199 |
| a, no box before | 1 | SNGS-116 |
| b, no tracklet after | 1 | SNGS-154 |
| c, chain elsewhere before | 2 | SNGS-075, 145 |
| on the ball on both sides, missed anyway | 1 | SNGS-079 |
| d, too few frames before | 0 | |

- It is not the padding of the box cache: the windows start 10 to 66 frames before the kick, so the resting ball is in the cache. Cause d does not occur.
- The main loss is the detector, after the kick. In 8 of the 13 missed corners the ball leaving the corner has a box in fewer than 3 of the next 10 frames, in 7 of them in none. With the 3 clips without a box on the resting ball that is 9 of 13 with cause a. No rule of the tracker can put the track on a ball that has no box.
- The suspected static rule is real, but second. The resting ball is in a tracklet in 10 of the 13 missed corners and that tracklet is static in all 10; the chain is on it in 4 and on another tracklet in the other 6 (SNGS-067, 075, 103, 040, 050, 145). In the 4 found corners the ball's tracklet is static in 1. At free kicks the resting ball is static in all 16 and the chain is on it in 15: the down-weighting only costs where something else is there to take the chain, which is the corner.
- Fixing the static rule alone would reach few kicks: of the 6 clips where the chain is off the resting ball, 4 have no box after the kick either (067, 103, 040, 050). It would help SNGS-075 and 145, where the ball is seen after the kick.
- What the boxes do hold at corners is the rest, right up to the kick: SNGS-103 has a box on the ball in 55 of 56 frames before the kick, 110 in 46 of 48, 167 in 63 of 64, 154 in 37 of 39, 040 in 34 of 39, 079 in 33 of 36, and then nothing. The kick is visible in these boxes as the end of the rest, not as a change of a trajectory.
- Free kicks: one missed kick is SNGS-193 (the track follows a static object, as before), the other SNGS-027 has the chain on the ball on both sides and is missed by the classifier.
- Not measured here: whether the ball has boxes again later than 10 frames after the kick, and how many frames lie between the last box on the resting ball and the kick label.

Consequence, as written down before the run for the outcome "mostly a": this is not a tracker fix, and the next step is a new decision. Nothing was changed.

Decision 2026-10-06 (user): detect the kick as the end of the ball's rest, since that is what the boxes hold. Learned attribution comes after it.

Premise check 1, 2026-10-06 (script in the session scratchpad, nothing changed). Question: does the end of the rest time the kick, and can the resting ball be found without ground truth. Definitions, set before the run: a tracklet rests while its boxes stay within 1 ball diameter of the median of its first 5 boxes, camera motion taken out; the rest end is the frame of the last such box; a candidate rests for at least 10 boxes. The ball's own resting tracklet is picked with the ground truth (at least 3 boxes on the ball up to the kick), so the first table is a ceiling.

| Rest end against the kick label | Corner (17) | Free kick (16) |
|---|---|---|
| Clips with a resting tracklet on the ball | 14 | 16 |
| Within 2 frames | 12 | 12 |
| Within 5 frames | 12 | 14 |
| Within 10 frames | 13 | 15 |
| Median rest end minus label | -1 | -1 |
| Classifier on the track today, within 5 | 4 | 14 |

| Pick without ground truth, among the candidates | Corner: is the ball | Corner: within 5 | Free kick: is the ball | Free kick: within 5 |
|---|---|---|---|---|
| Longest rest | 4 | 5 | 2 | 2 |
| Highest score sum | 4 | 4 | 10 | 8 |
| Highest mean score | 4 | 4 | 14 | 12 |
| Earliest start | 7 | 7 | 15 | 14 |
| First to end | 6 | 5 | 12 | 11 |

- The premise holds for timing. The rest ends one frame before the labelled contact, and for 12 of 17 corner kicks it lies within 2 frames of the label, against 4 of 17 found today.
- The misses of the ceiling: three corners without a box on the resting ball (SNGS-116, 125, 199), and rests that end early (SNGS-145 and 057 by 19 frames, 100 by 10) or late (140 by 7).
- Finding the resting ball is the open part. A corner clip has a median 14 candidates (free kick 8), and no simple pick finds the ball in more than 7 of 17 corners. The ball's resting tracklet is a candidate in 12 of 17 corners and 16 of 16 free kicks; SNGS-067 and 145 rest for 3 boxes only.
- Next, premise check 2: the resting position the Project 1 ball locator gives for every clip (frames 1 to 5), carried to the window by camera motion, as the pick. Whether the carry over 100 to 160 frames is accurate enough is not known.

Premise check 2, 2026-10-06 (script in the session scratchpad, nothing changed). Question: does the resting position of the Project 1 ball locator, carried to the window, pick the resting ball. Seed: `x_pitch`, `y_pitch` of `outputs/a2_ball_fallback/ball_positions.parquet` mapped to pixels with the cached TVCalib homography of frame 1 (28 clips), or the analyst's click (5 clips). Carry: frame-to-frame homographies from the images (`LkCameraMotion`, the settings of `b3_camera_motion`) from the seed frame to the window, then the stored window motion. Pick: the candidate whose rest position is nearest the carried seed. The script reprints the ceiling of check 1 (12 of 14 and 12 of 16 within 2 frames), so it is checked.

| The carry | Corner (17) | Free kick (16) |
|---|---|---|
| Frames from the seed to the window, median (max) | 121 (146) | 129.5 (148) |
| Clips with a frame pair without motion on the way | 0 | 0 |
| Carried seed to the ground-truth ball, diameters, median (quartiles, max) | 0.9 (0.4 / 2.5, 6.4) | 0.9 (0.4 / 2.2, 3.1) |
| The same in pixels, median (max) | 8.9 (63.5) | 16.9 (70.1) |
| Within 2 / within 5 diameters | 11 / 16 | 11 / 16 |
| Seed to the ball's resting tracklet, diameters, median (max) | 0.8 (3.9) | 0.8 (2.3) |
| Seed to the nearest other candidate, median (quartiles) | 13.2 (6.4 / 21.4) | 25.2 (11.4 / 42.5) |

| Pick within a distance bound, kick = rest end + 1 | Corner: picks | the ball | another object | kick within 2 | within 5 | Free kick: picks | the ball | another object | kick within 2 | within 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 diameters | 9 | 9 | 0 | 9 | 9 | 13 | 13 | 0 | 13 | 13 |
| 5 diameters | 14 | 12 | 2 | 11 | 11 | 16 | 16 | 0 | 13 | 14 |
| 10 diameters | 15 | 12 | 3 | 11 | 11 | 16 | 16 | 0 | 13 | 14 |
| No bound | 17 | 12 | 5 | 11 | 11 | 16 | 16 | 0 | 13 | 14 |
| For comparison, no seed: a player box at the ball when the rest ends | 13 | 10 | 3 | 10 | 10 | 12 | 11 | 1 | 10 | 10 |

- The carry works. Over 90 to 148 frames no clip loses the chain, and the carried seed lies a median 0.9 ball diameters (9 to 17 px) from the ground-truth ball, within 5 diameters in 32 of 33 clips.
- The pick is well separated. Where the ball has a resting tracklet among the candidates (28 clips) it is the nearest one in all 28, at 2.3 diameters or less in 27 and at 3.9 in SNGS-140. The nearest other candidate is a median 13 and 25 diameters away. The closest wrong picks are the corners without a resting ball among the candidates: SNGS-145 at 3.7, 116 at 3.8, 125 at 6.2.
- A bound between 2.3 and 3.7 diameters would keep every ball but SNGS-140 and no other object: 11 picks at corners, all within 2 frames of the label, and 16 at free kicks, 13 within 2 and 14 within 5 (SNGS-100 ends 9 frames early, 057 18). This gap is read off these 33 clips; a bound placed in it is a value chosen on the cohort.
- Against today: the classifier on the track finds 4 of 17 corner kicks and 14 of 16 free-kick kicks within 5 frames.
- The seed beats the pick by a player box (10 and 10 within 5) and needs no rule about players.
- Left out by any bound: SNGS-116, 125 and 199 (no box on the resting ball), 067 and 145 (a rest of 3 boxes).

Kick from the rest (`bfcv.touch.rest_kick`, config `b5_touch_track_kick`), fixed 2026-10-06 after the two premise checks and before its first run:

- Seed: the resting position of the Project 1 ball locator mapped to pixels with the cached homography of the first valid frame of 1 to 5, or the analyst's click where the locator found no ball.
- Carry: the seed is moved frame by frame through the camera motion, the lead-in table (`bfcv run b5_camera_motion_leadin`, frame 1 to the first frame of the box cache, same estimator settings as `b3_camera_motion`) joined to the window table.
- Candidates: the tracklets of the round 3 tracker that rest for at least 10 boxes (rest: within 1 ball diameter of the median of the first 5 boxes, camera motion taken out).
- Pick: the candidate whose rest position is nearest the carried seed, if within 3 ball diameters. The kick is the frame after its rest ends and goes to the player whose box is nearest the resting ball.
- Merge: the kick is put into the `b5_touch_track` touches; classifier touches within 5 frames of it are the same event and are replaced. Without a pick the classifier touches stand as they are.
- Ball track, classifier and their outputs are unchanged.

| Setting | Value | Where it comes from |
|---|---|---|
| `rest_diam`, `seed_boxes`, `min_rest_boxes` | 1.0, 5, 10 | set before premise check 1 |
| `max_seed_dist_diam` | 3.0 | read off the cohort in premise check 2 (ball at 2.3 or less in 27 of 28 clips, closest other pick at 3.7), chosen by the user; also the scale of the static rule |
| `replace_radius` | 5 | the eval radius |

Pass rule, fixed by the user on 2026-10-06 before the first run, at ±5 frames against `b5_touch_track` scored in the same eval: corner kicks found at least 10 of 17, free-kick kicks at least 14 of 16 (the classifier alone: 4 and 14), F1 over all clips not below the classifier alone. Expected from premise check 2: 12 and 16, with two extra false detections where the rest ends early (SNGS-100, 057).

- The bound of 3 diameters and the expectation come from the same 33 clips the rule is scored on. The pass rule therefore checks that the built rule does what the premise check measured, not that it holds on new clips. No value of the rule is fitted beyond that bound.
- `bfcv eval` also prints, as a diagnostic outside the rule: the merged touches without those before the kick (a set piece has no touch before its kick).

Result 2026-10-06 (`bfcv run b5_camera_motion_leadin`, then `bfcv run` and `bfcv eval` on `b5_touch_track_kick`, commit 8acd241, the branch tip with the same code as e8ea294 on main; 33 windows, 391 labels, self-check perfect). First run, nothing changed before or after it.

Lead-in camera motion: 4,248 frames, a homography on all 4,215 frame pairs, median 797 inliers.

Pick: 27 of 33 clips, 11 of 17 corners and 16 of 16 free kicks. Beyond the bound of 3 diameters: SNGS-067 (13.2), 116 (3.8), 125 (6.2), 140 (3.9), 145 (3.7), 199 (30.7), the six clips premise check 2 named.

| Pipeline ball, ±5 frames | Classifier alone | With the kick from the rest |
|---|---|---|
| Corner kicks found | 4 of 17 | 12 of 17 |
| Free-kick kicks found | 14 of 16 | 16 of 16 |
| Kicks found within ±2, all | 16 of 33 | 26 of 33 |
| Kick attribution | 100.0% | 100.0% |
| Detections | 479 | 489 |
| Precision / recall / F1, all touches | 57.0% / 69.8% / 62.8 | 57.9% / 72.4% / 64.3 |
| Precision / recall / F1 at ±2 | 51.6% / 63.2% / 56.8 | 52.6% / 65.7% / 58.4 |
| First contact recall, attribution | 77.4%, 61.9% | 77.4%, 61.9% |
| Later touches recall, attribution | 70.6%, 83.8% | 70.6%, 83.8% |

| Pass rule, ±5 | Bound | Result | |
|---|---|---|---|
| Corner kicks | >= 10 of 17 | 12 of 17 | yes |
| Free-kick kicks | >= 14 of 16 | 16 of 16 | yes |
| F1, all clips | >= 62.8% (classifier alone) | 64.3% | yes |

- The pass rule is met, with the counts premise check 2 gave: 12 corner kicks and 16 free-kick kicks. As written down before the run, this confirms the build against the check on the same 33 clips; it is not a test on new clips.
- The kick is now found in 28 of 33 clips on the pipeline ball (ground-truth ball: 30 of 33), every found kick with the right player.
- Ten more labels are matched for ten more detections. Nothing else moves: first contact and later touches are the classifier's, to the decimal.
- The five corner kicks still missed are clips without a pick: SNGS-116, 125 and 199 have no box on the resting ball, 067 and 145 a rest of 3 boxes. Of the six clips without a pick the classifier finds the kick in one, SNGS-140.
- Dropping the touches before the kick (diagnostic, not in the rule) removes 2 detections: F1 64.5 against 64.3. There is little before the kick to remove.
- Not better: who wins the first contact, 61.9% on the pipeline ball. That is the next step.
- Nothing was changed after the run.

### After B5: where the nearest-box attribution goes wrong

Diagnosis 2026-10-06 (script in the session scratchpad, counts only, nothing changed). Question: for the touches the classifier finds, why is the player whose box is nearest the ball the wrong one, and what could a better choice reach. Taken over the labels with a player id that are matched within ±5: 316 on the ground-truth ball (`b5_touch_gt`), 269 on the pipeline ball (`b5_touch_track_kick`). The script reproduces the eval: 86.7% and 66.7% at first contact on the ground-truth ball, 83.6% and 61.9% on the track.

| | Ground-truth ball | Track |
|---|---|---|
| Matched labels with a player id, wrong player | 316, 42 | 269, 44 |
| Labelled player is the 2nd nearest box / 3rd / 4th or further / no box | 29 / 7 / 6 / 0 | 29 / 4 / 9 / 2 |
| Ceiling of a choice among the nearest 2 / nearest 3 | 95.9% / 98.1% | 94.4% / 95.9% |
| Nearest box on the label frame would be right, of the wrong (and wrong, of the right) | 16 (5) | 13 (13) |
| Detection 3 or more frames off the label: wrong / right | 21.4% / 4.0% | 20.5% / 6.7% |
| Ball inside 2 or more boxes: wrong / right | 9.5% / 0.7% | 13.6% / 1.3% |
| Labelled player's box from the ball, box heights, median (quartiles), wrong | 0.21 (0.09 / 0.37) | 0.27 (0.13 / 0.57) |
| Nearest foot or head names the labelled player: of the wrong / of the right | 17 of 40 / 264 of 274 | 17 of 44 / 210 of 225 |
| Labelled player has a pose, of the wrong | 34 of 42 | 34 of 44 |

By event type, wrong of matched, and where the labelled player stands among the boxes:

| | Kick | First contact | Later |
|---|---|---|---|
| Ground-truth ball, wrong of matched | 1 of 28 | 8 of 24 | 33 of 264 |
| 2nd / 3rd / 4th or further | 1 / 0 / 0 | 1 / 3 / 4 | 27 / 4 / 2 |
| Ceiling among the nearest 2 / nearest 3 | 100% / 100% | 70.8% / 83.3% | 97.7% / 99.2% |
| Labelled player has a pose, of the wrong | 1 of 1 | 3 of 8 | 30 of 33 |
| Track, wrong of matched | 0 of 26 | 8 of 21 | 36 of 222 |
| 2nd / 3rd / 4th or further / no box | | 2 / 2 / 4 / 0 | 27 / 2 / 5 / 2 |
| Ceiling among the nearest 2 / nearest 3 | | 71.4% / 81.0% | 95.9% / 96.8% |
| Labelled player has a pose, of the wrong | | 3 of 8 | 31 of 36 |

- There are two different problems. At the later touches the right player is close: the second nearest box in 27 of 33 wrong cases on the ground-truth ball and 27 of 36 on the track, and a choice among the nearest two would reach 96 to 98%. That is a ranking problem with a high ceiling.
- At first contact the right player is not close in the image: third or further in 7 of 8 wrong cases on the ground-truth ball and 6 of 8 on the track. A choice among the nearest two tops out at 71%, among three at 81 to 83%. The ball arrives in a crowd and at head height, where the box nearest in the image is often a player in front of or behind the one who heads it.
- The pose does not reach those players: it was run for the two boxes nearest the ball, so the labelled player has a pose in 3 of 8 wrong first contacts, against 30 of 33 at the later touches.
- The pose as a rule (the player with the nearest foot or head) is a small gain on its own: it is right for 17 of the wrong and wrong for 10 of the right on the ground-truth ball (88.9% against 86.7%), and 17 against 15 on the track (84.4% against 83.6%).
- Timing is part of it, not most of it. A detection three or more frames off is three to five times as frequent among the wrong, but the nearest box on the label frame, which is not known at run time, would only bring 16 for 5 on the ground-truth ball and nothing on the track.
- First contact stays a small sample: 24 and 21 matched touches with a player id, 8 wrong on each ball. One touch is 4 to 5 points.

Learned attribution (`bfcv.touch.attribution`, configs `b5_attr_gt` and `b5_attr_track`), decided 2026-10-06 after the diagnosis and before any attribution code ran on the cohort:

- **Scope (user):** step 1, a ranker over the 5 boxes nearest the ball with the poses that exist (nearest 2); step 2, pose for the nearest 5 and the ranker again, measured against step 1. Only what improves the eval is kept.
- **What is ranked:** every stored touch of `b5_touch_gt` and of `b5_touch_track_kick`. The frames stay, only `track_id` is rewritten, so precision and recall cannot change. A kick taken from the rest keeps its player: the resting ball is not in the track there, and those kicks are 100% right.
- **Pass rule (user)**, per ball at ±5 frames, against the input touches scored in the same eval: attribution at least 3 points higher (86.7% and 83.6% today), and the first contacts with the right player not fewer (16 of 24 and 13 of 21). The rate at first contact is reported, not gated: one touch is 4 to 5 points.

Fixed with it, before the first run:

| Setting | Value | Reason |
|---|---|---|
| Candidates | the 5 boxes nearest the ball on the touch frame | the labelled player is among the nearest 3 in 96 to 98% of the matched touches, at first contact in 81 to 83% |
| Training rows | each label with a player id on its own frame and 1 and 2 frames before and after it, one row per candidate, positive for the labelled player | a detection is rarely exactly on the label; a shifted frame whose candidates do not hold the labelled player gives no rows |
| Held out | one match at a time, 9 folds | as the touch classifier |
| Model | the B5 trees and settings (200 iterations, learning rate 0.05, 8 leaves, 20 samples per leaf, L2 1.0, balanced classes, seed 0) | no search |
| Choice | the candidate with the highest score, of equal scores the nearer box | no threshold |

Features per candidate (18, NaN where a value cannot be measured), all relative; no frame index, clip, player id or team:

- Box (11): distance from the ball to the box in box heights and its rank; the smallest and the mean distance and the share of frames as nearest box of all over ±2 frames; distance minus the nearest candidate's; ball inside the box; ball height in the box; distance 3 frames before and after against the frame; number of candidates within half a box height.
- Size (1): ball diameter over box height against 0.22 m over 1.80 m, the size ratio of B4 as a feature. No depth model.
- Motion (1): cosine between the ball's velocity after the frame and the direction from the box centre to the ball.
- Pose (5): foot and head distance in keypoint heights on the frame and the smallest over ±2 frames; has a pose. Empty for the candidates beyond the two posed players.

Printed by `bfcv run` as diagnostics, not stored and not gated: the plain pose rule (the candidate with the nearest foot or head, else the nearest box) and the ranker without the pose features.

Known limits, written down before the run:

- 373 labels with a player id from 33 clips and 9 matches; about 40 wrong attributions per ball to learn from.
- At first contact the right player mostly has no pose in step 1, so the model has box geometry, size and motion there.
- The ground-truth player boxes are used in both variants, as everywhere in Project 2.

Step 1 numbers, 2026-10-06 (commit 70eef7c, matches held out, right player of the matched touches at ±5 frames; nothing was changed after the run):

| | All | Kick | First contact | Later |
|---|---|---|---|---|
| **Ground-truth ball** | | | | |
| Input touches (nearest box) | 274 of 316 (86.7%) | 27 of 28 | 16 of 24 (66.7%) | 231 of 264 (87.5%) |
| Ranker | 289 of 316 (91.5%) | 28 of 28 | 19 of 24 (79.2%) | 242 of 264 (91.7%) |
| Plain pose rule (diagnostic) | 286 of 316 (90.5%) | 28 of 28 | 18 of 24 | 240 of 264 |
| Ranker without the pose features (diagnostic) | 287 of 316 (90.8%) | 28 of 28 | 17 of 24 | 242 of 264 |
| **Track** | | | | |
| Input touches (nearest box) | 225 of 269 (83.6%) | 26 of 26 | 13 of 21 (61.9%) | 186 of 222 (83.8%) |
| Ranker | 234 of 269 (87.0%) | 26 of 26 | 13 of 21 (61.9%) | 195 of 222 (87.8%) |
| Plain pose rule (diagnostic) | 236 of 269 (87.7%) | 26 of 26 | 13 of 21 | 197 of 222 |
| Ranker without the pose features (diagnostic) | 229 of 269 (85.1%) | 26 of 26 | 12 of 21 | 191 of 222 |

| | Ground-truth ball | Track |
|---|---|---|
| Touches, of them ranked | 440, 440 | 489, 456 |
| Kept as they were: kicks from the rest / no ball position or no box | 0 / 0 | 27 / 6 |
| Player changed | 36 | 45 |
| Training rows, of the labelled player | 9112, 1840 | 8046, 1628 |
| Precision and recall at ±5 (unchanged, checked by the eval) | 75.7% / 85.2% | 57.9% / 72.4% |

- **Pass rule: met on both balls.** Ground-truth ball 91.5% against the bound 89.7%, first contacts right 19 against 16. Track 87.0% against 86.6%, first contacts right 13 against 13.
- On the track it is met by the smallest margin there is: 234 right is the lowest count above the bound, and the first contacts are equal, not more. On the ground-truth ball the margin is 5 touches.
- The ranker is not shown to be better than the plain pose rule. It is 3 touches ahead on the ground-truth ball and 2 behind on the track. Differences of this size are within what one touch more or less in a fold does; no test of significance was run.
- The pose features carry the gain over the box features on the track (229 without them, 234 with them) and little on the ground-truth ball (287 and 289).
- First contact on the track did not move (13 of 21). This is the case the diagnosis named: the right player is mostly outside the nearest 2 and has no pose. Step 2 is aimed at it.
- The plain pose rule scores higher here than in the diagnosis (90.5% and 87.7% against 88.9% and 84.4%). The two are not the same rule: here it chooses among the 5 candidates over ±2 frames and falls back to the nearest box, there it took any posed player within ±1 frame.
- The numbers confirm the build on the 33 clips the diagnosis was made on. Matches are held out, but the features and the candidate count were chosen after looking at these clips.

Step 2, pose for the 5 nearest players (configs `b5_pose_gt_k5`, `b5_pose_track_k5`, `b5_attr_gt_k5`, `b5_attr_track_k5`), written down 2026-10-06 before the run:

- The pose configs are `b2_pose_gt` and `b3_pose_track` with `nearest_k` 5 and their own output. No code changes. The touch detector keeps its pose tables, so the input touches are the same as in step 1.
- The attribution configs are the step 1 configs with the new pose table and their own outputs. Candidates, training rows, features, model and pass rule are unchanged.
- Kept only if it improves the eval against step 1 on the same touches: more touches with the right player overall and not fewer at first contact, on both balls. Otherwise it is recorded here and step 1 stays the default. With differences of a few touches the result is reported as counts, not as a ranking of the two.
- Pose run time by estimate, not measured: 2.5 times the poses of the existing runs at 17 to 20 ms each, about 25 to 30 minutes per ball.

Step 2 numbers, 2026-10-06 (commit 3299ac7, same touches, same protocol; nothing was changed after the run):

| | All | Kick | First contact | Later |
|---|---|---|---|---|
| **Ground-truth ball** | | | | |
| Step 1 ranker (pose for the nearest 2) | 289 of 316 (91.5%) | 28 of 28 | 19 of 24 | 242 of 264 |
| Step 2 ranker (pose for the nearest 5) | 290 of 316 (91.8%) | 28 of 28 | 18 of 24 | 244 of 264 |
| Plain pose rule, step 2 (diagnostic) | 285 of 316 (90.2%) | 28 of 28 | 18 of 24 | 239 of 264 |
| **Track** | | | | |
| Step 1 ranker (pose for the nearest 2) | 234 of 269 (87.0%) | 26 of 26 | 13 of 21 | 195 of 222 |
| Step 2 ranker (pose for the nearest 5) | 234 of 269 (87.0%) | 26 of 26 | 13 of 21 | 195 of 222 |
| Plain pose rule, step 2 (diagnostic) | 237 of 269 (88.1%) | 26 of 26 | 14 of 21 | 197 of 222 |

- **Step 2 is not kept; step 1 (`b5_attr_gt`, `b5_attr_track`) stays the default.** The rule written down before the run asked for more touches right overall and not fewer at first contact on both balls. On the ground-truth ball it is one more overall and one fewer at first contact; on the track the counts are the same.
- The pass rule against the nearest box is met by step 2 as well (91.8% against 89.7% with 18 against 16; 87.0% against 86.6% with 13 against 13). That was not the question of step 2.
- The same counts on the track are not the same attributions: single clips moved in both directions (SNGS-100 down, SNGS-057 up).
- More poses did not help at first contact, the case step 2 was aimed at. The ranker names the right player in 18 of 24 on the ground-truth ball and 13 of 21 on the track. Why is not measured: how often the labelled player now has a pose was not counted, and whether the missing first contacts are outside the 5 candidates, posed badly in the crowd, or a ball that is at head height of several players in the image cannot be told from these tables.
- The ranker and the plain pose rule remain within a few touches of each other: 290 against 285 on the ground-truth ball, 234 against 237 on the track.
- Pose runs: 80,829 and 81,880 poses at 19 ms each, about 26 minutes per ball. Pose quality as in the runs for the nearest 2 (both feet 90.7% and 90.6%, keypoint height 95.9% and 96.0%, median keypoint to box height 0.93).
- The step 2 configs stay in the repository as the record of the run.

Diagnosis of the wrong first contacts, 2026-10-06 (scratchpad script on the stored touches and candidate tables of the four runs, counts only, nothing changed). Each wrong first contact gets one cause, the first that applies, on the detection frame:

| Cause | GT ball, step 1 | GT ball, step 2 | Track, step 1 | Track, step 2 |
|---|---|---|---|---|
| Wrong first contacts, of matched | 5 of 24 | 6 of 24 | 8 of 21 | 8 of 21 |
| Touch not ranked, or labelled player without a box | 0 | 0 | 0 | 0 |
| Labelled player not among the 5 candidates | 1 | 1 | 2 | 2 |
| Candidate without a usable pose | 2 | 0 | 3 | 0 |
| Pose names him (nearest foot or head of the candidates), ranker chose another | 0 | 1 | 0 | 1 |
| Another candidate's foot or head is nearer the ball in the image | 2 | 4 | 3 | 5 |

Around it:

| | GT ball, step 1 | Track, step 1 |
|---|---|---|
| First contact labels, with a player id, matched at ±5, right player | 31, 28, 24, 19 | 31, 28, 21, 13 |
| Body distance in keypoint heights, median: labelled player when wrong / picked player when wrong / labelled player when right | 0.26 / 0.13 / 0.08 | 0.24 / 0.06 / 0.07 |
| Labelled player's rank by score, wrong | 2nd 1, 3rd 2, 4th 1 | 4th 4, 5th 2 |
| Size ratio, median: labelled player when wrong / picked player when wrong | 1.35 / 1.35 | 1.83 / 2.05 |
| Detection 3 or more frames off the label: wrong / right | 1 of 5 / 0 of 19 | 4 of 8 / 2 of 13 |
| Detection minus label, frames, the wrong ones | 2, −1, −3, 1, −2 | 0, −5, −3, −1, −2, −1, −4, −3 |
| Labelled player is the nearest box on the label frame, of the wrong | 1 of 5 | 4 of 8 |
| Ball position measured, not bridged, on the detection frame: wrong / right | 4 of 5 / 19 of 19 | 5 of 8 / 12 of 13 |

- **Missing poses were not the cause.** Every wrong first contact whose labelled player had no pose in step 1 turned, with a pose in step 2, into a case where another candidate's foot or head is nearer the ball. That is why step 2 did not help.
- **Most wrong first contacts are not near misses the model could turn.** The player the ranker picks has a body point as near the ball as the right player has in the right cases (0.13 and 0.06 against 0.08 and 0.07 keypoint heights), and the labelled player is 2 to 4 times further. In the image the wrong player looks like the one who touches. In step 1 there is no case where the pose names the labelled player and the ranker overrules it.
- **The size ratio does not tell the two apart.** It is the same for the labelled and the picked player (1.35 and 1.35 on the ground-truth ball). As built it carries no depth here.
- **The candidates are not the limit, the frame is.** Where the labelled player is not among the 5 he is the 7th or 8th box on the detection frame and the 1st to 3rd on the label frame; the detection is 2 to 4 frames early, on a bridged ball position in 2 of the 3 cases.
- **On the track, timing and the ball are a second cause.** All eight wrong detections are on or before the label frame, half by 3 frames or more, and three sit on a bridged position. On the label frame the labelled player would be the nearest box in 4 of 8. The label frame is not known at run time.
- **Mostly the same clips.** Four clips are wrong in all four runs (SNGS-075, SNGS-086, SNGS-116, SNGS-156); ten clips hold every wrong first contact.
- **End to end**, the number the first-contact application depends on: of 28 first contacts with a player id the touch is found and given to the right player in 19 on the ground-truth ball and 13 on the track. On the track as many are lost to detection (7 not matched) as to attribution (8 wrong).

What this does and does not show:

- It is consistent with a ceiling for attribution from one broadcast image at first contact: in a crowd the body point nearest the ball in the image is often not the toucher's. It does not prove one. Not examined: the players' own motion (the jump), the frames after the touch, and whether a detection nearer the label frame would change the cause.
- 5 and 8 cases from ten clips. Any feature built to fix them would be fitted to those clips by name. No further attribution round on this cohort without more labelled first contacts.
- More labelled first contacts cannot come from this dataset. Count over the label files of SoccerNet GSR, 2026-10-06: 164 labelled clips in train, valid and test, of them 17 corners and 16 direct free kicks from 9 matches, and those are the 33 clips of the cohort. The 36 challenge clips have no label file, so no player boxes. The other action classes (clearance 18, shots off target 17, foul 16, goal 15, shots on target 15, kick-off 15, yellow card 14, offside 12, substitution 8, penalty 1) hold touches but no set-piece first contact.

### Touch precision: the false touches of the tree classifier

Why now, 2026-10-09: all three applications are limited by the touch detector, the pass list most (precision 47.2% and 24.2%), so the user moved the second B5 checkbox forward. The plateau of the trees that the checkbox asks for is not shown. Decided by the user: a diagnosis of the false touches first, then the temporal model, with a pass rule fixed after the diagnosis and before the model's first run.

Diagnosis 2026-10-09 (scratchpad script on the stored tables of `b5_touch_gt` and `b5_touch_track`, no model run, aggregates only; within 5 frames).

One threshold for all clips instead of the one picked per held-out match (a diagnostic on out-of-fold scores, not a result):

| Threshold | GT ball: detections | Precision | Recall | F1 | Track: detections | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| 0.70 | 542 | 67.0% | 92.8% | 77.8 | 674 | 47.8% | 82.4% | 60.5 |
| 0.75 | 504 | 69.8% | 90.0% | 78.7 | 558 | 53.6% | 76.5% | 63.0 |
| 0.80 | 469 | 72.9% | 87.5% | 79.5 | 417 | 62.6% | 66.8% | 64.6 |
| 0.85 | 410 | 78.3% | 82.1% | 80.1 | 308 | 70.5% | 55.5% | 62.1 |
| 0.90 | 328 | 85.1% | 71.4% | 77.6 | 194 | 83.0% | 41.2% | 55.0 |
| 0.95 | 232 | 89.7% | 53.2% | 66.8 | 63 | 93.7% | 15.1% | 26.0 |
| Stored run (per fold, 0.75 to 0.85) | 440 | 75.7% | 85.2% | 80.1 | 479 | 57.0% | 69.8% | 62.8 |

- **The threshold only trades.** F1 is flat at 78 to 80 from 0.75 to 0.90 on the ground-truth ball and at 62 to 65 from 0.75 to 0.85 on the track. Ten points of precision cost 14 points of recall on the ground-truth ball (0.85 to 0.90: 78.3% to 85.1%, 82.1% to 71.4%) and more on the track.
- At the low end nearly every label has a score peak near it (recall 99.2% and 98.7% at 0.05): the model sees the touches, it does not separate them from the rest.

What the false touches are (stored touches inside the window with no label within 5 frames; first cause that applies):

| Cause | GT ball | Track |
|---|---|---|
| False touches | 107 | 206 |
| Second detection of a label that is found, within 10 frames of it | 49 | 62 |
| 6 to 10 frames from a label that is missed | 1 | 11 |
| Between two labelled touches of the same player, given to him | 16 | 9 |
| Ball not observed on the frame | 1 | 29 |
| Other | 40 | 95 |
| Score less than 0.05 / 0.05 to 0.15 / more than 0.15 above the fold threshold | 35 / 53 / 19 | 86 / 98 / 22 |
| In the five clips with the most | 31 | 98 |

- **On the ground-truth ball nearly half of the false touches are a touch counted twice** (49 of 107): a second score peak 6 to 10 frames from a label that another detection already has. The peak rule only suppresses within 2 frames. Without them, and with nothing else changed, precision would be 333 of 391, 85.2%, at the same recall. That is a ceiling for this cause, not a result: a wider suppression also removes real touches that follow each other within its radius, and how many labels do so was not counted.
- On the track it is 62 of 206 (ceiling 273 of 417, 65.5%). There the larger part is elsewhere: 95 false touches with none of the causes, 29 on a bridged ball position, and 98 of the 206 in five clips (SNGS-071 28, 066 22, 103 22, 110 14, 057 12), the clips with the most false candidates since B3. That part is the ball track, not the classifier.
- A further 16 and 9 lie inside a dribble of the same player and may be touches the labels do not hold; not looked at.
- Most false touches are not marginal: 72 of 107 and 120 of 206 score 0.05 or more above their threshold.
- Missed labels: 58 and 118. The highest score within 2 frames of them has a median of 0.72 and 0.64; 39 and 87 reach 0.5, 23 and 41 are within 0.1 under their threshold. Most misses are near misses of the threshold.

What this says for the next step:

- The cause a temporal model can address is the double count: a model that sees 15 frames can learn that one event gives one peak. The same cause may fall to a plain change of the peak rule (suppression over more frames) with no new model. Any gain of a temporal model has to be shown against that, or it is credited with what a wider suppression gives.
- On the track a temporal model on the same features has less to work with: the ball positions bound it as in B3 and B5.

Peak suppression on the stored scores, 2026-10-09 (second scratchpad script, decided by the user before any model: the baseline a temporal model has to beat). Same scores and the stored thresholds per held-out match; only the radius of the peak rule changes (a touch is a score peak with no larger value within that many frames). Radius 2 reproduces the stored runs. Within 5 frames, all clips:

| Peak radius | GT ball: detections | Precision | Recall | F1 | Track: detections | Precision | Recall | F1 | Labels at most that many frames after the previous one |
|---|---|---|---|---|---|---|---|---|---|
| 2 (stored) | 440 | 75.7% | 85.2% | 80.1 | 479 | 57.0% | 69.8% | 62.8 | 4 |
| 3 | 416 | 79.8% | 84.9% | 82.3 | 447 | 60.9% | 69.6% | 64.9 | 6 |
| 4 | 407 | 81.1% | 84.4% | 82.7 | 432 | 63.0% | 69.6% | 66.1 | 7 |
| 5 | 396 | 82.8% | 83.9% | 83.4 | 422 | 64.2% | 69.3% | 66.7 | 8 |
| 6 | 390 | 83.6% | 83.4% | 83.5 | 405 | 66.4% | 68.8% | 67.6 | 10 |
| 8 | 378 | 85.2% | 82.4% | 83.7 | 376 | 70.2% | 67.5% | 68.8 | 15 |
| 10 | 372 | 86.0% | 81.8% | 83.9 | 360 | 72.5% | 66.8% | 69.5 | 19 |
| 12 | 358 | 86.6% | 79.3% | 82.8 | 349 | 73.4% | 65.5% | 69.2 | 28 |

- **A wider peak rule alone gives most of what the double counts cost.** At radius 5 precision rises by 7.1 points on the ground-truth ball and 7.2 on the track for 1.3 and 0.5 points of recall; at radius 10 by 10.3 and 15.5 points for 3.4 and 3.0. F1 goes from 80.1 to 83.4 to 83.9 and from 62.8 to 66.7 to 69.5. No model is trained for this.
- The cost is as counted from the labels: 8 of 391 labels follow the previous label within 5 frames (1 by the same player), 19 within 10 (9 by the same player). The gap between consecutive labels has a median of 35 frames, a tenth are within 14.
- Within 2 frames the gain is smaller (F1 75.3 to 77.3 to 77.6 on the ground-truth ball, 56.8 to 59.0 to 61.5 on the track): the wider rule keeps one of two peaks, not always the one nearer the label.
- Per action the picture is the same; free kicks on the track gain most (precision 51.6% to 59.0% at radius 5, 69.1% at radius 10).
- These rows are a diagnostic on the cohort: the thresholds were picked with radius 2, and a radius read off this table would be tuned on the labels. A radius has to be argued from outside the table and then run through `bfcv run`, where the threshold is picked with it.

Decided by the user 2026-10-09 after the sweep:

- **Peak radius 5 for the trees, as a disclosed round** (configs `b5_touch_gt_nms5`, `b5_touch_track_nms5`, the radius-2 configs with `nms_radius` 5 and their own outputs; no code change). The argument from outside the table: 5 frames is the eval radius, two detections within it are one event at the eval's resolution. The choice was made with the sweep on the table, so the run is not a blind result. Bounds written into the configs before the run (Claude's wording), at 5 frames against the stored radius-2 run: F1 and precision not lower, recall at most 2 points lower.
- **The temporal model is built after it** and judged against this run, with the same peak radius: at 5 frames, matches held out, on both balls F1 at least 3 points above the trees of the radius-5 run and precision not below theirs. The numbers are entered once the radius-5 run exists and before the temporal model's first run. Expectation written down now: with the double counts gone, what is left on the ground-truth ball is mostly the 40 false touches without a named cause, so the gain may be small.

Result of the peak radius 5 round, 2026-10-09 (`bfcv run` and `bfcv eval` of `b5_touch_gt_nms5` and `b5_touch_track_nms5`, commit b9ddbcf, matches held out, self-check perfect in both runs; nothing was changed after the run). All clips:

| Ball | Run | Detections | Precision ±2 | Recall ±2 | F1 ±2 | Precision ±5 | Recall ±5 | F1 ±5 | Attribution ±5 |
|---|---|---|---|---|---|---|---|---|---|
| Ground truth | Radius 2 (stored) | 440 | 71.1% | 80.1% | 75.3 | 75.7% | 85.2% | 80.1 | 86.7% |
| Ground truth | Radius 5 | 424 | 74.5% | 80.8% | 77.5 | 80.4% | 87.2% | 83.7 | 87.7% |
| Track | Radius 2 (stored) | 479 | 51.6% | 63.2% | 56.8 | 57.0% | 69.8% | 62.8 | 83.1% |
| Track | Radius 5 | 495 | 51.1% | 64.7% | 57.1 | 58.8% | 74.4% | 65.7 | 81.7% |

| Bounds, ±5 | F1 | Precision | Recall | |
|---|---|---|---|---|
| Ground truth | 83.7% (>= 80.1%), yes | 80.4% (>= 75.7%), yes | 87.2% (>= 83.2%), yes | met |
| Track | 65.7% (>= 62.8%), yes | 58.8% (>= 57.0%), yes | 74.4% (>= 67.8%), yes | met |

- **The bounds are met on both balls; F1 rises by 3.6 and 2.9 points.**
- **The run is not the sweep.** The sweep kept the thresholds picked with radius 2 and gave 82.8% / 83.9% and 64.2% / 69.3%. In the run the threshold is picked with radius 5 for the best F1, and it comes out lower (0.65 to 0.85 against 0.75 to 0.85 on the ground-truth ball, 0.60 to 0.80 against 0.75 to 0.80 on the track): with the double counts suppressed, a lower threshold costs fewer false touches, and the choice takes the room as recall. On the ground-truth ball both rise (precision +4.7, recall +2.0). On the track nearly all of it goes to recall (+4.6) and precision gains 1.8 points, with more detections than before (495 against 479).
- For the pass list the precision is what counts, so on the track this round does little for it. The threshold rule optimises F1; a rule that asks for precision would be its own decision.
- Within 2 frames the track does not gain (F1 56.8 to 57.1).
- By event type at 5 frames: first contact recall 96.8% on the ground-truth ball (30 of 31) and 80.6% on the track; kick on the track 57.6% (this config has no kick from the rest). Attribution is the nearest box, as in the radius-2 run.
- Diagnostics of the same runs: trajectory group alone F1 69.9 and 56.5; one clip held out 81.5 and 66.4.
- Weak clips are the known ones: SNGS-071 39 detections for 8 labels, 066 34 for 12 on the track; SNGS-100 and 050 at 60% recall on the ground-truth ball.

Pass rule of the temporal model with these numbers, as fixed before (F1 at least 3 points above, precision not below; at 5 frames, all clips, matches held out): ground-truth ball F1 >= 86.7% and precision >= 80.4%; track F1 >= 68.7% and precision >= 58.8%. No bound on recall.

Temporal model, built 2026-10-09 and fixed before any run on the cohort (`bfcv.touch.temporal`, configs `b5_touch_gt_temporal` and `b5_touch_track_temporal`):

- **Input:** the 39 frame features as they are, each frame's row carrying the rows of the 7 frames before and after it (`stack_window`, 15 frames, 0.6 s; empty where the window leaves the clip). The model stays behind `FrameClassifier`, so folds, threshold choice and peak rule are those of the trees (`held_out_scores` unchanged), with the peak radius 5 of the new tree run.
- **Model:** two 1D convolutions over the 15 frames (kernel 3, 32 channels) and a linear layer over all 15 positions, dropout 0.2. A missing feature enters as 0 after standardising, with a second set of channels that marks it; mean and spread come from the training rows of each fit. 30 epochs of Adam (learning rate 0.001, weight decay 0.0001, batches of 256), positives weighted as the trees' balanced weights, seed 0, CPU. No early stopping, no search over these values.
- **Control,** printed and not stored: the trees with their settings on the same 15-frame rows. It separates what the frames around a frame add from what the kind of model adds.
- One change against the approved plan, made before any run: the plan named global max pooling after the convolutions. That discards where in the window a pattern sits, so a touch 7 frames away would score like one on the frame and the score could not peak. The linear layer over all positions keeps the place.
- The two diagnostics of the tree configs (trajectory only, clip held out) are not repeated here.
- Cost: 45 fits per config at about 24 s each on the CPU, about 20 minutes, plus the control.
- Tests are synthetic: the model learns a rule that depends on the value two frames earlier, which the trees on single frames cannot; two fits give the same scores.

Result of the temporal model, 2026-10-09 (`bfcv run` and `bfcv eval` of `b5_touch_gt_temporal` and `b5_touch_track_temporal`, commit 557335f, the same tree as 79fd91c after the rebase; matches held out, self-check perfect in both runs; first run of each config, nothing changed before or after it). All clips:

| Ball | Model | Detections | Precision ±2 | Recall ±2 | F1 ±2 | Precision ±5 | Recall ±5 | F1 ±5 |
|---|---|---|---|---|---|---|---|---|
| Ground truth | Trees, one frame (`b5_touch_gt_nms5`) | 424 | 74.5% | 80.8% | 77.5 | 80.4% | 87.2% | 83.7 |
| Ground truth | 1D convolution, 15 frames (stored run) | 370 | 78.6% | 74.4% | 76.5 | 85.1% | 80.6% | 82.8 |
| Ground truth | Trees, 15 frames (control, printed only) | 387 | 82.7% | 81.8% | 82.3 | 86.6% | 85.7% | 86.1 |
| Track | Trees, one frame (`b5_touch_track_nms5`) | 495 | 51.1% | 64.7% | 57.1 | 58.8% | 74.4% | 65.7 |
| Track | 1D convolution, 15 frames (stored run) | 436 | 56.9% | 63.4% | 60.0 | 64.2% | 71.6% | 67.7 |
| Track | Trees, 15 frames (control, printed only) | 389 | 67.4% | 67.0% | 67.2 | 74.8% | 74.4% | 74.6 |

| Pass rule, ±5 | F1 | Precision | |
|---|---|---|---|
| Ground truth | 82.8% (>= 86.7%), no | 85.1% (>= 80.4%), yes | not met |
| Track | 67.7% (>= 68.7%), no | 64.2% (>= 58.8%), yes | not met |

- **The pass rule is not met on either ball.** The convolutional model is more precise than the trees on one frame (plus 4.7 and 5.4 points) and finds fewer touches (recall minus 6.6 and 2.8), so F1 is 0.9 points lower on the ground-truth ball and 2.0 higher on the track, where 3 were asked. The bounds stay; the model is not adopted.
- **The frames around a frame help, the kind of model does not.** The control, the same trees on the same 15-frame rows, is the best of the three on both balls: F1 86.1 and 74.6 at 5 frames, against 83.7 and 65.7 for the trees on one frame. On the track that is 16 points of precision at the same recall (74.8% against 58.8%, 74.4% both), with 389 detections instead of 495. Within 2 frames the gain is 4.8 and 10.1 points of F1.
- The control is a printed diagnostic: it stored no touches, it is not what the pass rule was written for, and it would have met that rule on the track (74.6 against 68.7) and missed it by 0.6 on the ground-truth ball (86.1 against 86.7). Taking it as the detector is a choice made after seeing its numbers and has to be marked as such.
- Where the convolutional model loses: recall of foot touches 80.6% against 87.9% on the ground-truth ball, first contact recall 80.6% against 96.8% (25 against 30 of 31) and 54.8% against 80.6% on the track. Single clips collapse: SNGS-100 6 of 15 labels, SNGS-109 12 of 23. Not looked at per touch. Its settings were fixed in advance and not searched, so this is not the best such a model can do; 1,933 positive frames from 9 matches are also little for it.
- The thresholds picked for it spread more than for the trees (0.55 to 0.85 on the track), a sign that its scores are less stable between folds.
- Run time as estimated: about 20 minutes per ball.

Decided by the user 2026-10-09 after these numbers: the trees on 15-frame rows become the touch detector (configs `b5_touch_gt_stacked`, `b5_touch_track_stacked`: the `_nms5` configs with `window_radius` 7, no code). The run stores what the control printed, so it has no pass rule of its own and is marked as chosen after its result: expected 387 detections at 86.6% / 85.7% / F1 86.1 on the ground-truth ball and 389 at 74.8% / 74.4% / F1 74.6 on the track. Running the kick from the rest, the attribution and the applications on these touches is a separate decision.

### The chain on the stacked-tree touches

Run 2026-10-09 at commit `ecb3b36`: the stored run of the chosen detector, then the kick from the rest, the attribution and the three applications on its touches. The configs are the originals with only the input and output paths moved (`*_stacked`, checked by `tests/test_stacked_chain_configs.py`); no rule, bound or threshold changed. Before is the chain as measured earlier, on the trees on one frame with peak radius 2.

The stored detector reproduces the control: 387 detections at 86.6% / 85.7% / F1 86.1 on the ground-truth ball, 389 at 74.8% / 74.4% / F1 74.6 on the track (±5).

| ±5, all clips | Ground truth, before | after | Track, before | after |
|---|---|---|---|---|
| Touches after the chain: detections | 440 | 387 | 489 | 395 |
| Precision | 75.7% | 86.6% | 57.9% | 74.7% |
| Recall | 85.2% | 85.7% | 72.4% | 75.4% |
| Right player (learned attribution) | 91.5% | 93.4% | 87.0% | 88.9% |
| Kick recall | 90.9% | 90.9% | 84.8% | 84.8% |
| First contact recall (second label) | 87.1% | 83.9% | 77.4% | 58.1% |
| First contact: both frames found, of 27 | 19 | 19 | 13 | 13 |
| First contact: side right, any frame | 20 | 23 | 16 | 15 |
| Passes found (94 labelled) | 127 | 115 | 132 | 114 |
| Pass precision | 47.2% | 52.2% | 24.2% | 32.5% |
| Pass recall | 63.8% | 63.8% | 34.0% | 39.4% |
| Pressure: same nearest opponent | 54 of 55 | 51 of 54 | 27 of 27 | 31 of 31 |

- **Touches:** 11 and 17 points of precision at the same or better recall, and the right player more often. The pass rules of the kick from the rest and of the attribution are met on these touches too.
- **Passes:** better on both balls and still far from the bounds fixed before the first run (70% and 50% precision): not met. A pass needs two right touches and two right players, and the pair rule itself counts turnovers and dribbles that the labels do not; the detector was half of the gap, the rest is the rule.
- **First contact:** not better. The side is right in 23 of 27 clips on the ground-truth ball (19 for "always defending") and in 15 on the track. The detector finds the second label of a clip less often than before, on the track 18 of 31 against 24; the touch right after the kick is where the 15-frame rows and the wider peak radius cost recall. Not looked at per clip.
- **Pressure:** unchanged in kind: right wherever the pass is right.

Follow-up diagnosis 2026-10-10 on the first contact of the pipeline ball, from the stored scores, no model run:

- The 13 missed first contacts are not eaten by the peak radius (no other detection within 10 frames in 11 of them). The 15-frame trees score them lower than the trees on one frame did: highest score within 5 frames below the fold threshold in all 13 (a median 0.48 against 0.82 before), with the ball observed.
- Averaging the two models' scores or taking their maximum gives no better trade than the 15-frame trees alone (best F1 at 5 frames, one global threshold: 73.2 and 71.5 against 74.8); first contact recall only rises as precision falls.
- Taking the first score peak after the kick at a lower threshold as the first contact does not help either: kick and contact both within 5 frames in 11 to 13 clips at thresholds 0.3 to 0.7, against 13 for the stored touches. Lower peaks before the real contact are taken first.
- Left as it is: the first contact on the pipeline ball is limited by what the scores see of a ball in flight, not by a rule on top of them.

Verdict: the stacked trees stay the detector. The applications are limited by the pair rule (passes) and by the touch after the kick on the pipeline ball (first contact), no longer by false touches in general. The round on the pair rule and a calibration run over the windows stay parked; next is the demo.

## B6: Body part

- [ ] Foot / head / other from keypoint proximity (kept open by the owner on 2026-11-24 as future work: the body part at first contact, header or foot, is wanted for a set-piece report)

## Applications

- [x] First contact at corners and free kicks: who wins it, where, with what Pitch Control (built and measured 2026-10-09; side right in 20 and 16 of 27 clips against 19 for "always defending", see below)
- [x] Pitch Control at pass reception (built and measured 2026-10-09; pass rule not met on precision, 47.2% on the ground-truth ball and 24.2% on the pipeline ball, see below)
- [x] Pressure at receipt: nearest opponent distance and closing speed (built and measured 2026-10-09; right where the pass is right, limited by the pass list, see below)
- [x] Streamlit demo with pitch-view output (built 2026-10-09, see "Demo" below)

### First contact: definitions and the homography inside the windows

Decided 2026-10-09, before any application code:

- **First contact:** the second touch of a clip inside its window; the first is the set-piece kick. Same rule as the event type `first_contact` of the eval (second label).
- **Who:** the touch's `track_id`. The team comes from the GSR label (`attributes.team`, `left` or `right`); the attacking side is the team of the kick's player. Ground-truth player boxes and teams in both variants, as everywhere in Project 2.
- **Where:** the bottom centre of the toucher's box, projected to the pitch. Not the ball: a ball in the air projects to the wrong place.
- **Pitch Control:** the attacking side's control at that spot, once on the kick frame (before the delivery) and once on the contact frame. The zero-velocity model and settings of Project 1 (`control_surface`), unchanged.
- **Reference:** the labelled first contact (label frame, labelled player) with the pitch positions of the labels (`bbox_pitch_raw`).
- **Homography of the pipeline variant:** the TVCalib cache ends at frame 31. Its last homography is carried to a later frame t by the camera motion from the images, `H(t) = H(31) · M(31→t)^-1`, with the lead-in and window motion tables joined (`join_motion`). No calibration run. Checked before it is built, below.
- **Judged by counts, no pass rule:** 28 first contacts carry a player id, one is 3 to 4 points.
- Only this application. Pass reception, pressure at receipt and the demo stay open.

Premise check of the carried homography, 2026-10-09 (scratchpad script, aggregates only, no package code). On each frame the bottom centre of every ground-truth player box is projected and compared with the label's `bbox_pitch_raw`. Frame 31 is the TVCalib homography itself; the kick and first contact frames are the labelled ones.

| Action | Frame | Player boxes | Median error | p90 | Over 2 m | Over 5 m |
|---|---|---|---|---|---|---|
| Corner | 31 (TVCalib itself) | 300 | 0.63 m | 1.37 m | 5.3% | 1.3% |
| Corner | Kick | 300 | 0.97 m | 1.65 m | 5.3% | 1.0% |
| Corner | First contact | 287 | 1.00 m | 1.79 m | 4.9% | 0.7% |
| Direct free-kick | 31 (TVCalib itself) | 304 | 0.66 m | 1.78 m | 7.9% | 0.0% |
| Direct free-kick | Kick | 308 | 0.99 m | 2.38 m | 12.7% | 1.0% |
| Direct free-kick | First contact | 252 | 1.53 m | 2.47 m | 19.4% | 0.8% |

| | Corner | Direct free-kick |
|---|---|---|
| Frames carried to the first contact, median / max | 174 / 186 | 170 / 187 |
| Clips scored on the first contact frame | 16 of 17 | 14 of 16 |
| Per-clip median error on the first contact frame, median / max over clips | 0.91 m / 1.84 m | 1.30 m / 3.67 m |
| Clips with a median over 2 m: frame 31 / kick / first contact | 1 / 0 / 0 | 1 / 1 / 1 |
| Labelled first-contact player alone, n, median, p90 | 16, 0.86 m, 1.65 m | 11, 1.55 m, 1.90 m |
| Pitch Control at the contact spot, carried against labels, kick frame: n, median, p90, over 0.2 | 16, 0.077, 0.139, 1 | 11, 0.093, 0.139, 1 |
| Same on the contact frame | 16, 0.081, 0.185, 2 | 11, 0.061, 0.134, 0 |

- The carry never breaks: all 33 clips have a valid homography on frame 31 and valid motion on every frame pair up to the first contact, 170 to 190 frames later.
- Carrying costs about 0.35 m at corners (median 0.63 m to 1.00 m) and about 0.9 m at free kicks (0.66 m to 1.53 m). At corners the error does not grow between the kick and the first contact; at free kicks it does (0.99 m to 1.53 m, a fifth of the boxes over 2 m).
- No clip drifts away: the largest per-clip median on the first contact frame is 3.67 m (SNGS-131, 4.40 m on its kick frame, 0.83 m on frame 31). Every other clip stays under 2 m. Boxes over 5 m are about 1% on every frame, as in TVCalib itself.
- The spot of the first contact is off by a median of 0.86 m (corners) and 1.55 m (free kicks), none over 5 m.
- Pitch Control at the spot differs from the label reference by a median of 0.06 to 0.09 and by 0.13 to 0.19 at p90, on a scale of 0 to 1; 4 of 54 values differ by more than 0.2. This is the calibration share alone, with the labelled frames and player: the touch detector's error comes on top.
- Not scored: SNGS-125 (no label boxes on any of the three frames), SNGS-042 and 193 (one label, no first contact), and three free kicks whose taker or toucher has no box, so Pitch Control has 27 clips.
- The numbers are from the 33 clips of the cohort and one seed frame (31); earlier seed frames were not tried.

Decision 2026-10-09 after the premise check: the pipeline variant is built on the carried homography.

Build (`bfcv.touch.first_contact`, configs `app_first_contact_gt` and `app_first_contact_track`), written down before the first run:

- `bfcv run <config>` reads a touch table and writes `outputs/<config>/first_contacts.parquet`, one row per clip: `status`, `kick_frame`, `contact_frame`, `track_id`, `side` (`attacking` or `defending`), `x_m`, `y_m`, `pc_kick`, `pc_contact`. A clip without a first contact keeps its row with the reason: fewer than 2 touches, the taker without a team (no box of his on the kick frame), the toucher without a box, no homography.
- `app_first_contact_gt`: the touches of `b5_attr_gt`, homographies fitted from the label boxes of the frame. `app_first_contact_track`: the touches of `b5_attr_track`, the cached TVCalib homography of frame 31 carried by the camera motion (`carry_homography`, `max_seed_frame` 31). Both use the ground-truth player boxes and teams.
- Pitch Control: every player box with a team on the frame, projected by its bottom centre; the attacking team is the kick taker's, the other team defends; the value is read at the grid point nearest the spot (60 by 40 grid, 5.0 m/s, 0.7 s, 0.45 s, as `a2_ball_fallback`). On the kick frame the spot is the same, the players are those of the kick frame.
- `bfcv eval <config>` builds the same table from the hand labels (label frames, labelled players, label homographies) and compares, per action and over all clips, as counts: clips with a reference, clips with a picked first contact, kick and first contact within 5 frames of the labelled ones; of the found first contacts the player right, the side right, the median spot error and the number over 5 m, the median absolute Pitch Control difference on both frames. The side is also counted over every clip where both tables have a first contact, whatever the frame. It prints how often the attacking side wins and the median Pitch Control of the won and the lost first contacts, for the labels and for the run. The labels scored against themselves must be perfect.
- One change against the approved plan: the label homographies are fitted from the label boxes of the two frames a clip needs (`label_homography`), not read from `data/reference/gt_homographies_labels.parquet`. Same fit, no cache file.

Known limits, written down before the run:

- The run takes the second touch of the clip. A false touch between the kick and the first contact, or a missed kick, makes another touch the first contact; the touch eval of B5 matched labels to any detection. So the first contacts found here are not expected to equal B5's 19 and 13 of 28 found and right; the number here is the end-to-end one.
- Teams and player boxes are ground truth. The pipeline's own teams and players do not reach into the label windows.
- The reference has no first contact for SNGS-042 and 193 (one label), for labels without a player id, and where the labelled taker or toucher has no box on his frame.
- A header's spot is where the player's feet were last seen under his box, a jump shifts the box bottom up the image and the spot away from the camera.
- 33 clips from 9 matches. Whether Pitch Control on the kick frame tells who wins the first contact is described by counts and medians, not tested.

Result 2026-10-09 (`bfcv run` and `bfcv eval` of both configs, commit 8d5cf0b, 33 clips; the labels scored against themselves are perfect in both runs; nothing was changed after the run).

What the labels say (reference, 27 of 33 clips have a first contact with a side and a spot):

| | Clips with a first contact | Attacking side wins | Defending side wins | Median PC at the spot on the kick frame, attacking wins / defending wins | Same on the contact frame |
|---|---|---|---|---|---|
| Corner | 16 of 17 | 6 | 10 | 0.46 / 0.41 | 0.93 / 0.19 |
| Direct free-kick | 11 of 16 | 2 | 9 | 0.36 / 0.25 | 0.70 / 0.13 |
| All | 27 of 33 | 8 | 19 | 0.41 / 0.29 | 0.83 / 0.17 |

- Six clips have no reference: SNGS-042 and 193 (one label), two whose labelled taker has no box with a team on the kick frame, one whose labelled toucher has no box, SNGS-125 (no label boxes on the contact frame).
- The defending side wins 19 of 27 first contacts.
- On the kick frame the attacking side's control at the later contact spot is a little higher where it goes on to win (0.41 against 0.29, 8 against 19 clips). With these counts that is a description, not a finding.
- On the contact frame the value mostly restates who is there (0.83 against 0.17): the player on the ball controls the spot.

The runs against the reference, counts over the 27 clips:

| | Ground-truth ball, label homography | Pipeline ball, carried homography |
|---|---|---|
| Clips with a picked first contact, all / with a reference | 30 / 27 | 31 / 27 |
| Kick within 5 frames of the labelled one | 24 | 20 |
| First contact within 5 frames (found) | 19 | 13 |
| Found, player right | 15 | 9 |
| Found, side right | 15 | 8 |
| Side right on any frame, of 27 | 20 | 16 |
| Spot error of the found, median | 0.21 m | 1.35 m |
| Spot error over 5 m | 2 | 0 |
| Pitch Control difference of the found, median, kick frame / contact frame | 0.023 / 0.018 | 0.118 / 0.132 |
| Attacking side wins, by the run's own table | 14 of 30 | 14 of 31 |

Per action, found / player right / side right / side right on any frame:

| | Ground-truth ball | Pipeline ball |
|---|---|---|
| Corner (16 with a reference) | 12 / 9 / 9 / 11 | 10 / 7 / 6 / 9 |
| Direct free-kick (11 with a reference) | 7 / 6 / 6 / 9 | 3 / 2 / 2 / 7 |

- **The application does not answer who wins the first contact.** The side is right in 20 of 27 clips on the ground-truth ball and in 16 of 27 on the pipeline ball. Saying "defending" for every clip is right in 19 of 27.
- **It overstates the attacking side.** Both runs give 14 first contacts to the attacking side; the labels have 8 of 27.
- **End to end the first contact is found with the right player in 15 of 27 clips on the ground-truth ball and in 9 of 27 on the pipeline ball.** As expected this is below B5's 19 and 13 of 28, which matched the label to any detection: here the second touch of the clip has to be the first contact.
- **Where the first contact is found, the loss is the player.** On the ground-truth ball every found first contact with the wrong player also has the wrong side (15 and 15 of 19): the player it goes to is an opponent in the duel, the case the first contact diagnosis of B5 described. On the pipeline ball one more side is wrong with the right player (8 against 9), so the taker's team is wrong there.
- **Free kicks on the pipeline ball are lost at the pick:** 9 of 11 kicks found, 3 first contacts. Single clips take a touch far from the first contact as the second one (SNGS-135 frame 470, 131 frame 313, 167 frame 311, 187 frame 255 against labels at 178, 206, 207, 179).
- **Calibration is not the limit.** With a found first contact the spot is off by a median of 1.35 m and Pitch Control by 0.12 to 0.13 on the carried homography, as the premise check gave for the calibration alone (0.86 m and 1.55 m, 0.06 to 0.09), and no spot is over 5 m. On the ground-truth ball the two spots over 5 m are found first contacts given to another player.
- Counts from 27 clips of 9 matches; one clip is 4 points.

Verdict: the application is built and measured, and on this cohort it is not usable for "who wins it" on either ball. Where and with what Pitch Control hold only for the first contacts that are found with the right player, 15 and 9 of 27. The limit is the touch side (the pick of the second touch and the attribution in the duel), not the homography. No change was made after the run; any rule for picking the first contact differently would now be chosen on these numbers and needs its own decision.

### Pass reception: definitions and premise

Decided 2026-10-09, before any application code:

- **Pass:** two consecutive touches of a clip by two players of the same team; the second touch is the reception. The set piece counts (kick to a team-mate). A next touch by an opponent is a turnover and only counted; the same player again is no pair.
- **Team of a touch:** the team of the player's ground-truth box on the touch frame. A touch without a player id or without such a box breaks the chain: its pairs are `unknown`, neither pass nor turnover.
- No bound on the frames between the two touches; the gap is reported.
- **Where:** the bottom centre of the receiver's box on the reception frame, on the pitch.
- **Pitch Control:** the passing team's control at that spot, once with the players of the pass frame and once with those of the reception frame. Model and settings as for the first contact.
- **Reference:** the same rule on the hand labels with the label homographies.
- **Judged by a pass rule,** bounds proposed after the premise numbers below and fixed by the user before the first run.
- Ground-truth player boxes and teams in both variants. Pressure at receipt and the demo stay open.

Premise check, 2026-10-09 (scratchpad script, aggregates only, no package code).

Label pairs (391 labels, 358 consecutive pairs):

| | Pairs | Pass | Turnover | Same player | Unknown |
|---|---|---|---|---|---|
| Corner | 216 | 56 | 57 | 92 | 11 |
| Direct free-kick | 142 | 38 | 36 | 55 | 13 |
| All | 358 | 94 | 93 | 147 | 24 |

- 94 labelled passes, 9 of them from the kick. Per clip 0 to 7, median 3; three free-kick clips have none.
- Frames between pass and reception: median 42, p90 90, largest 167. Reception by foot 76, head 11, other 7.
- As many pairs change the team as stay in it (93 against 94): after a set piece the ball is contested.

Carried homography over the whole window (TVCalib of frame 31 carried by the camera motion; all labelled players on the pass and reception frames, against the label homography of the frame, by frames carried):

| Frames carried | Player boxes | Median error | p90 | Over 2 m | Over 5 m | Receptions | Receiver alone, median |
|---|---|---|---|---|---|---|---|
| Up to 200 | 477 | 1.14 m | 2.36 m | 12.8% | 1.9% | 9 | 1.21 m |
| 200 to 300 | 456 | 2.09 m | 5.17 m | 52.2% | 10.7% | 13 | 2.97 m |
| 300 to 450 | 676 | 8.12 m | 20.93 m | 89.9% | 73.7% | 27 | 8.44 m |
| Over 450 | 871 | 8.52 m | 23.36 m | 96.8% | 74.7% | 39 | 9.32 m |

- **The carried homography does not hold past about 200 frames.** Up to there it is as in the first contact check (1.1 m). Between 200 and 300 frames the error doubles, beyond 300 the median is 8 m and three quarters of the boxes are over 5 m. Free kicks beyond 450 frames: median 11.65 m.
- 66 of the 88 receptions scored lie more than 300 frames after the seed, 9 within 200. The carry never breaks, it drifts: every frame pair has a motion, and the error of each adds up.
- Pitch Control at the reception spot moves less than the positions (median difference 0.01 to 0.09 in every bucket), since a drift shifts all players together. The tail is not small: 6 of 26 values over 0.2 on the pass frame at 300 to 450 frames, p90 0.44.
- The reference is the label homography of the frame (it reproduces the raw label points with a median residual of 0.000 m), not `bbox_pitch_raw` read directly. Ten frames have no label homography and are left out.

What the stored touches can give at most, of the 94 labelled passes at 5 frames:

| | Both touches found | Both players right | Right, and no detection between the two |
|---|---|---|---|
| Ground-truth ball (`b5_attr_gt`), corner / free kick | 44 / 33 | 38 / 30 | 32 / 25 |
| Ground-truth ball, all | 77 | 68 | 57 |
| Pipeline ball (`b5_attr_track`), corner / free kick | 35 / 22 | 26 / 13 | 22 / 10 |
| Pipeline ball, all | 57 | 39 | 32 |

- The ceiling for passes found with both players right is 68 of 94 on the ground-truth ball and 39 of 94 on the pipeline ball. A pass needs two touches found and two players right, so the losses of B5 multiply.
- The last column is close to what the pair rule itself will find (57 and 32 of 94, 61% and 34%). It was added to the check against the plan, so that the bounds are reachable; the recall of the run is therefore nearly known before the bounds are fixed. What is not known is how many of the passes the rule lists are real.

Decided by the user 2026-10-09 after these numbers, before any run of the rule:

- **Homography:** the label homography in both variants. The carried homography is not used: most receptions lie where it has drifted by metres. The variants differ in the ball and the touches only, so spot and Pitch Control say nothing about the pipeline's calibration. A pipeline homography inside the windows needs a calibration run over them, which is its own task and not part of this application.
- **Pass rule,** over all clips, at 5 frames, a found pass counting as right when both its frames are within 5 frames of a labelled pass and both players are the labelled ones: ground-truth ball precision >= 70% and recall >= 55%; pipeline ball precision >= 50% and recall >= 30%. Both hold or the rule is not met; the bounds do not move.
- The recall bounds sit just under what the premise already shows (about 61% and 34%), so they are not a test. The test is the precision, which no number above tells.

Build (`bfcv.touch.pass_reception`, configs `app_pass_reception_gt` and `app_pass_reception_track`), written down before the first run:

- `bfcv run <config>` reads a touch table (`b5_attr_gt` or `b5_attr_track`) and writes `outputs/<config>/passes.parquet`, one row per pass: `pass_frame`, `reception_frame`, `passer_id`, `receiver_id`, `team`, `x_m`, `y_m`, `pc_pass`, `pc_reception`, and a `status` (`ok`, or `no homography` where the reception frame has no label homography). It prints the pairs of every clip by kind.
- `bfcv eval <config>` builds the passes of the hand labels with the same code and matches the found passes to them one to one inside a clip: two passes can pair if both their frames are within 5 frames, nearest first. A matched pass is right if passer and receiver are the labelled ones. Precision is right over found, recall right over labelled; spot error and Pitch Control difference are taken on the right ones. Per action and over all clips, the pass rule over all clips. The labels scored against themselves must be perfect.
- Against the approved plan: no `homography` column and no carried variant in the code (label homography only, as decided), and the homography setup of the first contact run was left where it is.

Known limits, written down before the run:

- A false touch between the two touches of a pass splits it into two pairs, and a missed touch joins two pairs into one; either loses the pass and can add a false one.
- With the label homography in both variants and a reception found within 5 frames, the spot error of a right pass is only the receiver's movement over those frames. It does not measure calibration.
- A turnover is a pair of two teams, whatever happened in between: a tackle, a deflection, a clearance to an opponent.
- Teams and player boxes are ground truth. 94 labelled passes from 33 clips of 9 matches.

Result 2026-10-09 (`bfcv run` and `bfcv eval` of both configs, commit 74ed9ff, 33 clips; the labels scored against themselves are perfect in both runs; nothing was changed after the run).

Pairs of consecutive touches:

| | Touch pairs | Pass | Turnover | Same player | Unknown |
|---|---|---|---|---|---|
| Labels | 358 | 94 | 93 | 147 | 24 |
| Ground-truth ball (`b5_attr_gt`) | 407 | 127 | 103 | 177 | 0 |
| Pipeline ball (`b5_attr_track`) | 456 | 132 | 133 | 183 | 8 |

Found passes against the labelled ones, at 5 frames:

| Ball | Action | Labelled | Found | Both frames matched | Both players right | Precision | Recall |
|---|---|---|---|---|---|---|---|
| Ground truth | Corner | 56 | 76 | 35 | 34 | 44.7% | 60.7% |
| Ground truth | Direct free-kick | 38 | 51 | 26 | 26 | 51.0% | 68.4% |
| Ground truth | All | 94 | 127 | 61 | 60 | 47.2% | 63.8% |
| Pipeline | Corner | 56 | 76 | 23 | 22 | 28.9% | 39.3% |
| Pipeline | Direct free-kick | 38 | 56 | 11 | 10 | 17.9% | 26.3% |
| Pipeline | All | 94 | 132 | 34 | 32 | 24.2% | 34.0% |

| Pass rule, all clips | Precision | Recall | |
|---|---|---|---|
| Ground-truth ball | 47.2% (>= 70%), no | 63.8% (>= 55%), yes | not met |
| Pipeline ball | 24.2% (>= 50%), no | 34.0% (>= 30%), yes | not met |

- **The pass rule is not met on either ball, each time on precision.** The bounds stay. Of the passes the rule lists, fewer than half are labelled passes on the ground-truth ball and a quarter on the pipeline ball.
- **The false passes are a matter of the touches, not of the players.** Where both frames of a found pass match a labelled pass, both players are right in 60 of 61 and 32 of 34. The other 66 and 98 found passes have no labelled pass at their two frames: a false touch or a missed one changes which touches are neighbours. The touch detector lists 440 and 489 touches for 391 labels at a precision of 76% and 58% (B5); a pass needs two right neighbours, so its losses compound. Which of the two (false touch, missed touch) costs more was not counted.
- **Recall is as the premise said:** 60 and 32 of 94, against 57 and 32 from the count of right pairs with no detection between (the pass matching pairs a few more on the ground-truth ball).
- Free kicks on the pipeline ball are weakest: 10 of 38 passes found, 10 of 56 listed passes real.
- Spot and Pitch Control of the right passes agree with the reference (median spot error 0.11 m and 0.10 m, Pitch Control difference 0.000), as they must on the same homography within 5 frames. One right free-kick pass on the ground-truth ball has a spot more than 5 m off; not looked at.
- On the labels the passing team controls the reception spot already on the pass frame (median 0.88, reception frame 0.97). Whether that separates passes from turnovers was not computed: the turnover spots are not in the table.
- 94 labelled passes from 33 clips of 9 matches; one pass is about 1 point of recall.

Verdict: built and measured, not usable as a pass list on this cohort. A pass found with the right players has the right spot and Pitch Control, but the list holds more false passes than real ones. The limit is again the touch side, here the precision of the touch detector, which the pair rule squares. No change was made after the run; a rule that filters the pairs (gap, ball travel between the touches) would now be chosen on these numbers and needs its own decision.

### Pressure at receipt

Decided 2026-10-09, before any code. Order for the work after the pass reception result, set by the user: pressure at receipt, then the touch detector's precision (the temporal model of B5), a disclosed round on the pair rule, a calibration run over the windows, the demo, A5; each with its own plan.

- **Events:** the receptions of the passes in the pass tables (`outputs/app_pass_reception_gt/passes.parquet`, `outputs/app_pass_reception_track/passes.parquet`). No new event detector.
- **Opponent:** a player box on the reception frame with a team other than the passing team's.
- **Distance:** between the bottom centres of the receiver's and the nearest opponent's box on the pitch, metres, label homography of the frame.
- **Closing speed:** for the opponent nearest on the reception frame t, the distance on frame t - 10 minus the distance on t, over 0.4 s (10 frames at 25 fps); positive when he comes nearer. Both positions on t - 10 with that frame's homography; empty where one of the two boxes or the homography is missing there. Only frames before the reception.
- **Judged by counts and medians, no pass rule:** the pass list is scored by the pass reception eval. `bfcv eval` compares, on the passes found with both players right, the nearest opponent, the distance and the closing speed with the same values from the hand labels, and prints the distribution for the labels and for the run.
- `bfcv.touch.pressure`, configs `app_pressure_gt` and `app_pressure_track`, output `outputs/<config>/pressure.parquet`: one row per pass with `opponent_id`, `opp_dist_m`, `closing_mps`.

Known limits, written down before the run:

- It inherits the pass list: the values hold for the passes found with the right players, 60 and 32 of 94; the lists hold more false passes than real ones.
- Ground-truth boxes and teams and the label homography in both variants. The comparison measures how much a reception up to 5 frames off moves the values, not calibration or tracking.
- The position is the box bottom: 0.1 m of error at one end is 0.25 m/s of closing speed, and a jumping player's box bottom leaves the ground.
- The lookback of 10 frames is a choice, not checked against anything.

Result 2026-10-09 (`bfcv run` and `bfcv eval` of both configs, commit 3242f29, 33 clips; the labels scored against themselves are perfect in both runs; nothing was changed after the run).

What the tables say:

| | Passes | With a nearest opponent | Median distance | Opponent within 2 m | With a closing speed | Median closing speed | Closing in |
|---|---|---|---|---|---|---|---|
| Labels, corner | 56 | 52 | 5.32 m | 6 | 50 | 2.98 m/s | 42 |
| Labels, direct free-kick | 38 | 36 | 4.87 m | 9 | 35 | 1.83 m/s | 29 |
| Labels, all | 94 | 88 | 5.19 m | 15 | 85 | 2.73 m/s | 71 |
| Ground-truth ball, all found passes | 127 | 120 | 4.22 m | 25 | 115 | 1.88 m/s | 83 |
| Pipeline ball, all found passes | 132 | 127 | 4.36 m | 33 | 122 | 1.07 m/s | 80 |

The passes found with both players right against the labels:

| | Right passes | Compared | Same nearest opponent | Distance difference, median | Over 1 m | Closing speed difference, median (n) |
|---|---|---|---|---|---|---|
| Ground-truth ball, corner / free kick | 34 / 26 | 31 / 24 | 30 / 24 | 0.02 m / 0.06 m | 0 / 0 | 0.14 m/s (29) / 0.17 m/s (23) |
| Ground-truth ball, all | 60 | 55 | 54 | 0.04 m | 0 | 0.16 m/s (52) |
| Pipeline ball, corner / free kick | 22 / 10 | 19 / 8 | 19 / 8 | 0.02 m / 0.01 m | 0 / 0 | 0.09 m/s (18) / 0.03 m/s (8) |
| Pipeline ball, all | 32 | 27 | 27 | 0.02 m | 0 | 0.07 m/s (26) |

- **Where the pass is right, the pressure is right.** The nearest opponent is the same in 54 of 55 and 27 of 27 passes, the distance differs by a few centimetres and never by more than 1 m, the closing speed by 0.07 to 0.16 m/s. A reception up to 5 frames off does not move the values.
- **The run's own list misstates the pressure.** Over all found passes the nearest opponent is nearer than in the labels (4.2 m and 4.4 m against 5.2 m), within 2 m twice as often on the pipeline ball (33 of 127 against 15 of 88), and closes more slowly (1.9 and 1.1 m/s against 2.7 m/s). The false passes of the list sit in tighter play than the real ones. Read as a distribution, the output of the run is not the labels' distribution.
- On the labels: the nearest opponent is a median of 5.2 m from the receiver and closes in on 71 of 85 receptions at a median of 2.7 m/s; corners 3.0 m/s, free kicks 1.8 m/s. A description of 94 passes, not a finding.
- Six labelled passes have no nearest opponent on the reception frame (88 of 94); the reason per pass (no label homography, no opponent box) was not listed. Five and five of the right passes are not compared for the same reason on either side.

Verdict: built and measured. The pressure values are sound wherever the pass is, and they inherit the pass list: 60 and 32 of 94 passes, in lists where more than half of the entries are not passes. The limit is the touch detector's precision, the next step in the order above.

### Demo

Built 2026-10-09, `bfcv.demo` and `configs/demo.yaml`; start with `uv run --group demo streamlit run src/bfcv/demo/app.py`.

- One clip per page, ground-truth ball or pipeline ball: the video frame with the label boxes, the ball and the touching player; the pitch view with the players, the attacking side's Pitch Control for that frame, the first contact and the passes under way; the classifier score over the label window with the touches found and labelled; cards for the first contact, the passes with the pressure at receipt, and the touch counts.
- It reads the tables of the chain on the stacked-tree touches and the labels. The only thing computed live is the Pitch Control surface of the frame on screen, with the package function and the settings of the applications. No new number, no new rule.
- Label homographies in both variants for the players on the pitch. The first contact spot of the pipeline ball comes from its table and so from the carried homography.
- Not shown: the ball on the pitch (a ball in the air lands in the wrong place through a ground homography), playback, export, other footage (A5).
- The clip list comes from the first contact table; walking the dataset for it took 70 s from the external disk.
- Checked on the cohort: all 33 clips load on both balls without an error (Streamlit's `AppTest`), the cards of two clips match the stored rows.
- Streamlit (Apache 2.0, https://github.com/streamlit/streamlit) is its own dependency group; the pinned packages of the pipeline did not move in the lock file. The server is bound to localhost, since the page shows SoccerNet frames.

Added 2026-10-16 after NC, chosen by the analyst: a third variant, **Pipeline only, no labels**, shown first. It reads the tables of the chain without ground truth (`nb_attr_track`, `nb_touch_track`, `nc_first_contact`, `nc_pass_reception`, `nc_pressure`) and draws the tracker's boxes with the team clusters of NC1 (the two clusters in the two side colours) on the key frame homographies of NC2. With the hand labels on, the labelled player is marked on the pipeline box paired with him. No new number and no new rule. Checked with Streamlit's `AppTest`: all 33 clips load on all three variants and step to the next touch without an error.

Changed 2026-11-28: the app shows only the variants whose tables all exist and names the others in the sidebar, instead of refusing to start. On this machine only the label-free variant has its tables; the `b5_*_stacked` and `app_*_stacked` chains of the two other variants are not in `outputs/` any more, nor their pose inputs (`b2_pose_gt`, `b3_pose_track`).

## NB: the chain without ground-truth boxes (2026-10-13)

Every touch number so far uses the GSR ground-truth player boxes, also in the "pipeline ball" variant: the pose is taken on them, the distances to the ball are measured to them, and the touching player is one of them. On other footage there are none. This step replaces them with the pipeline's own tracked player boxes and measures what the chain loses. Scope, order and pass rule approved by the analyst and written before any run.

Scope: touch detection and attribution (pose, features, stacked-tree detector, kick from the rest, learned attribution). These need boxes only, no teams and no homography inside the windows. The applications (first contact, pass reception, pressure) also need teams and positions, which today come from the label teams and the label homographies; they are not part of this step and get their own plan.

### Step A: pipeline player boxes over the label windows

- Config `nb_player_boxes`: the player tracker of `a2_attack_fallback` (Soccana, ByteTrack, same settings) on the frames of each label window, padded by `pad_frames` on both sides as the other window runs are. One table, `outputs/nb_player_boxes/player_boxes.parquet`: clip, frame, pipeline track id, box, confidence. Player class only; referees are dropped, as the ground-truth boxes hold players and goalkeepers only. One clip at a time into parts, resumable.
- Scored against the ground-truth boxes on the window frames (unpadded) that have at least one, `bfcv eval nb_player_boxes`:
  - Pairs: per frame, Hungarian on IoU, a pair counts from IoU 0.5.
  - **Ground-truth boxes found:** paired ground-truth boxes over all of them. **Pipeline boxes right:** paired pipeline boxes over all of them (a lower bound: the labels may lack people).
  - **Toucher covered:** of the 373 labelled touches with a player id, those whose player has a paired pipeline box on the touch frame. This is the ceiling of "right player" for everything after. Also given at IoU 0.3.
  - **Identity:** per ground-truth player, the share of its paired frames that are on its most frequent pipeline track, and the number of pipeline tracks it has; per pipeline track, the share of its paired frames on its most frequent ground-truth player. Medians, and the worst tenth.
- Expectation, no rule: toucher covered at 90% or more. The attribution on ground-truth boxes is right in 88.9% (pipeline ball) and 93.4% (ground-truth ball) of the touches, so a coverage under 90% would decide step B before it runs. The touches happen where players stand close together, so the coverage is expected below the overall share of boxes found.
- Run time by estimate: about 17,000 frames at about 0.4 s, two hours.

- [x] Definition in this doc before the run (2026-10-13)
- [x] `nb_player_boxes`: run kind, config, eval (`bfcv.touch.player_boxes`); run and numbers written back here (2026-10-13)

Result (run 2026-10-13, 60 minutes for 33 clips, 0.2 s per frame; eval on commit `0634259`). `outputs/eval/nb_player_boxes__06342591a0b1.parquet`, pairs in `outputs/nb_player_boxes/pairs.parquet`.

| | All | Corner | Direct free-kick |
|---|---|---|---|
| Window frames with ground-truth boxes | 17,234 | 10,053 | 7,181 |
| Ground-truth boxes, pipeline boxes | 263,642, 266,044 | 152,639, 153,360 | 111,003, 112,684 |
| Ground-truth boxes found (IoU 0.5) | 91.0% | 90.4% | 91.8% |
| Pipeline boxes right | 90.2% | 90.0% | 90.4% |
| Toucher covered, of 373 | 89.3% | 87.7% | 91.8% |
| Toucher covered at IoU 0.3 | 92.8% | 92.5% | 93.2% |
| Per ground-truth player: share of its frames on its main track, median and worst tenth | 0.56, 0.33 | 0.55, 0.33 | 0.58, 0.33 |
| Per ground-truth player: pipeline tracks, median and 90th percentile | 7, 17 | 7, 17 | 6, 16 |
| Per pipeline track: share on its main player, median and worst tenth | 1.00, 0.60 | 1.00, 0.64 | 1.00, 0.58 |

- **Expectation narrowly not met: 89.3% of the touching players have a box, 90% was the line.** 40 of the 373 labelled touches cannot be given to the right player whatever the chain does, so the ceiling of "right player" is 89.3%, at the level the chain reaches on ground-truth boxes with the pipeline ball (88.9%) and under what it reaches with the ground-truth ball (93.4%). Step B is run as planned; the pass rule on the right player (at most 5 points lower) is within reach only if nearly every covered touch is attributed right.
- **Where the 40 are:** 15 have no pipeline box near the player at all (best IoU under 0.1), 17 have one that overlaps too little (3 between 0.1 and 0.3, 14 between 0.3 and 0.5), and for 8 the overlapping box was paired with another ground-truth player, which is two players in one box.
- **The kick and the first contact are hit hardest.** The taker has no box at 9 of 31 kicks (29%) and the player of the second touch at 8 of 28 (29%), against 23 of 314 for all later touches (7%). The taker stands at the edge of the frame or the pitch, the first contact is in the crowd. These are the two touches the applications are built on.
- **Boxes are found about as often as they are right** (91.0% and 90.2%), and the pipeline has about as many boxes as the labels. No box is without a track id.
- **Identity does not hold over a window.** A track is clean while it lasts (a median track is on one player for all of its frames; the worst tenth 60%), but a ground-truth player is spread over a median 7 tracks, with only 56% of its frames on the longest. Over 31 frames this did not show (H1e). The touch chain reads ids frame by frame and is not hurt by this; anything that follows a player through a window (passes between the same two players, a player's team from his track) will be.
- Run time half the estimate: no test-time cost beyond the tracker itself, 0.2 s per frame.

### Step B: the chain on the pipeline boxes

- A touch config reads its player boxes from the table named in its `pipeline_boxes` section when it has one and from the labels when it has not. Nothing else changes in any stage; every existing config gives what it gave. (Written as `paths.player_boxes` at first; a section of its own holds the IoU of the label bridge too. Changed before any run.)
- Configs `nb_*`, the chain on the stacked-tree touches with the boxes swapped, on both balls: pose, detector, kick from the rest (pipeline ball), learned attribution. Each is its original with the paths moved and the box source added, checked by `tests/test_nb_chain_configs.py`: `nb_pose_gt` and `nb_pose_track` (from `b2_pose_gt` and `b3_pose_track`, the 2 nearest players, which is what the stacked chain reads; "the 5 nearest" in the first draft of this section was wrong), `nb_touch_gt`, `nb_touch_track`, `nb_touch_track_kick`, `nb_attr_gt`, `nb_attr_track`. The ground-truth ball with pipeline boxes separates what the boxes cost from what the ball costs; the pipeline ball with pipeline boxes is the chain without any ground truth in its input.
- Touches are scored as before, against `data/labels/touches.csv` at ±2 and ±5 frames.
- **Right player** needs a bridge, since the labels name ground-truth track ids and the chain now names pipeline track ids: the labelled player's ground-truth box on the frame is paired with a pipeline box as in step A (IoU 0.5), and the attributed box is right if it is that one. A labelled player without a paired pipeline box counts as wrong and is counted separately. The same bridge gives the attribution model its training target.
- Pass rule, per ball, against the chain on ground-truth boxes on the same ball (the stacked chain: pipeline ball precision 74.7%, recall 75.4%, right player 88.9%; ground-truth ball 86.6%, 85.7%, 93.4%): **holds without ground-truth boxes** if the touch F1 at ±5 is at most 5 points lower and the share of right players is at most 5 points lower. Read on the pipeline ball; the ground-truth ball is reported next to it.

- [x] Box source switch (`pipeline_boxes` section, `cli._player_boxes`, `cli._touch_labels`, `player_boxes.bridge_labels`), `nb_*` configs
- [x] Runs on both balls, numbers written back here (2026-10-13)

Result (runs 2026-10-13, 51 minutes for the seven configs; all eight evals, the originals too, on commit `6ff99fd`, `outputs/eval/nb_*__6ff99fdbd7e4.parquet`). ±5 frames, all 33 clips, after the whole chain (the attribution configs). The label bridge finds a pipeline box for 333 of the 373 labelled players, as step A.

| | Ground-truth ball, ground-truth boxes | Ground-truth ball, pipeline boxes | Pipeline ball, ground-truth boxes | Pipeline ball, pipeline boxes |
|---|---|---|---|---|
| Detections | 387 | 404 | 395 | 417 |
| Precision | 86.6% | 84.2% | 74.7% | 71.0% |
| Recall | 85.7% | 87.0% | 75.4% | 75.7% |
| F1 | 86.1 | 85.5 | 75.1 | 73.3 |
| Right player | 93.4% (298 of 319) | 80.6% (261 of 324) | 88.9% (249 of 280) | 78.8% (223 of 283) |
| Right player: kick | 100% (28 of 28) | 70.0% (21 of 30) | 100% (26 of 26) | 65.4% (17 of 26) |
| Right player: first contact | 73.9% (17 of 23) | 48.0% (12 of 25) | 68.8% (11 of 16) | 62.5% (10 of 16) |
| Right player: later touches | 94.4% | 84.8% | 89.1% | 81.3% |
| Kick recall | 90.9% | 97.0% | 84.8% | 84.8% |
| First contact recall | 83.9% | 90.3% | 58.1% | 58.1% |

**By the rule, read on the pipeline ball: does not hold without ground-truth boxes.** The touch F1 is 1.8 points lower (5 allowed), the share of right players 10.1 points lower (5 allowed). On the ground-truth ball the same picture: F1 0.6 points lower, right player 12.8 points lower.

- **Finding the touches does not need the labels' boxes.** F1 moves by 0.6 and 1.8 points, recall is the same or higher, precision 2 to 4 points lower with 17 and 22 more detections. The detector reads the distance from the ball to the nearest bodies, and a pipeline box is as good for that as a labelled one. The detector alone, before the kick and the attribution: F1 85.5 against 86.1 and 72.7 against 74.6.
- **Naming the player does, and most of the loss is the box that is not there.** Of the touches found with a labelled player, 32 of 324 (ground-truth ball) and 25 of 283 (pipeline ball) are of a player without a pipeline box and count as wrong by definition: 9.9 and 8.8 points. Where the player has a box the chain is right in 89.4% and 86.4%, which is 4.0 and 2.5 points under the chain on ground-truth boxes. So most of the gap, three quarters of it or more, is detection and pairing (step A); the rest is the attribution picking wrong among the boxes it has.
- **The kick loses most.** With ground-truth boxes the kick from the rest names the taker every time; with pipeline boxes in 70% and 65%. Step A: the taker has no box at 9 of 31 kicks. The first contact on the ground-truth ball falls from 17 of 23 to 12 of 25.
- **The learned attribution adds almost nothing on pipeline boxes:** 80.6% against 79.9% for the nearest box on the ground-truth ball, 78.8% against 77.4% on the pipeline ball (3.7 and 3.2 points on ground-truth boxes). Without its pose features it is as good or better (81.5% and 79.2%). The original configs' own pass rule (the ranker against the nearest box) is not met by either `nb_attr_*`. The ranker was not tuned again and the round does not say whether it could be.
- The bridge is strict in one way: it pairs on the label frame, and a touch found up to 5 frames off is attributed on its own frame. A track that changes id in between counts as wrong. Not counted; with a median 7 tracks per player and window it is the smaller effect.

What follows, not decided: the touch detector can run on the pipeline's own boxes as it is. For the player, the lever is the box, not the ranker: players the detector misses at the edge of the frame (the taker) and players merged into one box in a crowd. Candidates, each its own round: a lower detector confidence or tiles around the ball for the boxes near it, and a pairing bound under IoU 0.5 (step A: 92.8% covered at 0.3), which would show how much is a loose box and how much a missing one. The applications without ground truth stay a separate plan; step A adds to it that a player's identity does not hold over a window.

### Step C: a looser label bridge (2026-10-13)

Step B counts a labelled player as having no pipeline box unless one overlaps its ground-truth box with an IoU of 0.5. Question: how much of the lost "right player" is a box that is there but loose, and how much a box that is missing? An evaluation, no new box run and no change to the detector: the two attribution configs again with `pipeline_boxes.label_min_iou: 0.3` (`nb_attr_gt_iou03`, `nb_attr_track_iou03`; inputs, settings and touches are those of `nb_attr_*`). The attribution is run again and not only re-scored, since the bridge also gives the ranker its training target. Written before the runs.

Already known from step A, so not a result of this step: at IoU 0.3 the toucher is covered in 92.8% of the 373 touches instead of 89.3%. Of the 40 uncovered at 0.5, 14 have a box between 0.3 and 0.5, 3 between 0.1 and 0.3, 15 none over 0.1, and for 8 the box went to another ground-truth player. So the looser bridge can give back about 3.5 points and no more. The rule of step B needs 5.1 on the pipeline ball (83.9% against 78.8%): it is not expected to be reached, and step B's verdict stands whatever comes out; it was fixed with the bridge at 0.5.

What the step adds: the share of right players with the bridge at 0.3, and whether the 14 loose boxes are attributed right once they count. Check on the bridge itself: a box that overlaps a ground-truth box by a third may be the neighbour's. For the labelled players paired only at the looser bound, the analyst's click on the player (stored with each label) is tested against the paired pipeline box; reported as clicks inside the box.

Read: if the share of right players rises by 2.5 points or more on both balls, loose boxes are a real part of the gap and a tighter box is worth a round; under that, the gap is missing boxes and merged players, and the lever is the detector near the ball.

- [x] Definition in this doc before the runs (2026-10-13)
- [x] Two configs, runs, numbers written back here (2026-10-13)

Result (runs and evals on commit `33cbe7b`, `outputs/eval/nb_attr_*_iou03__33cbe7b4ca7a.parquet`). Detections, precision, recall and F1 are those of step B, as they have to be; only the player changes.

| Right player, ±5 | Bridge at IoU 0.5 | Bridge at IoU 0.3 | Change |
|---|---|---|---|
| Ground-truth ball | 80.6% (261 of 324) | 83.0% (269 of 324) | +2.4 |
| Pipeline ball | 78.8% (223 of 283) | 81.6% (231 of 283) | +2.8 |
| Found touches of a player without a box, ground-truth ball | 32 | 20 | |
| Found touches of a player without a box, pipeline ball | 25 | 14 | |

- **By the line as written: not reached.** 2.5 points on both balls were asked for; it is 2.8 on one and 2.4 on the other. A borderline case, and read as one: loose boxes are a part of the gap, about a quarter of it, not the main part.
- **The loose boxes are mostly the right player's box.** 13 labelled players are paired at 0.3 and not at 0.5 (346 against 333 of 373; one fewer than the 14 with a best IoU in that range, since the pairing is one to one). The analyst's click lies inside the paired box for 11 of the 13. No label changes its pair between the two bounds.
- **Once they count, the chain names them right in about two of three:** 8 of the 12 found on the ground-truth ball, 7 of the 11 on the pipeline ball, against 89% and 86% for a player with a box at 0.5. A loose box is a worse candidate than a tight one.
- **What is left is missing and merged boxes:** 20 and 14 found touches of a player with no box at either bound. Step B's verdict stands: 81.6% on the pipeline ball against the 83.9% the rule needs.
- The bound stays at 0.5 in the `nb_*` configs. 0.3 is recorded as a reading, not adopted.

What follows: the lever is the detector near the ball, as read beforehand. Next is a diagnosis of what the raw detector sees of the touching player on the labelled touch frames, before anything is built.

### Step D1: what the raw detector sees of the touching player (2026-10-13)

Steps A to C: the touching player has no pipeline box in 40 of 373 labelled touches (IoU 0.5), and that is most of the lost "right player". Before anything is built: is the player missing from the detector, or lost after it? A diagnosis on the 373 labelled touch frames, one image each, no tracker and no chain. Written before the run.

The pipeline box is what ByteTrack returns of the detector's boxes at confidence 0.25, player class only. Four readings of the raw detector (`UltralyticsDetector`, the weights and the settings of `nb_player_boxes`: classes player and referee, image size 1280, test-time augmentation, class-agnostic NMS), each scored as step A: one-to-one pairs with the ground-truth boxes of the frame, the touching player covered with a pair at IoU 0.5.

| Reading | Frame | Confidence from |
|---|---|---|
| Full, 0.25 | whole frame | 0.25, as the pipeline |
| Full, 0.05 | whole frame | 0.05 |
| Tile, 0.25 | a 640 by 640 tile around the ball, at image size 1280 (twice the scale) | 0.25 |
| Tile, 0.05 | the same tile | 0.05 |

The tile is centred on the ground-truth ball of the frame (on the analyst's click where the frame has no ball box) and moved inside the frame. That is the best case for a tile; a tile around the pipeline ball can only be worse. Touches whose player's box does not lie fully inside the tile are counted and reported apart.

Reported per reading: touching players covered of 373; of the 40 the pipeline lacks, how many are covered; the class of the covering box (player or referee) and its confidence. And the other way: touches the pipeline covers that a reading does not.

What each outcome would mean, fixed beforehand:

- Full, 0.25 covers clearly more than the pipeline's 333: the tracker drops boxes the detector has. Fix in the tracker output (keep unconfirmed boxes).
- The covering boxes are of the referee class: the player class filter drops them. Fix: both classes as touch candidates.
- Full, 0.05 covers clearly more than Full, 0.25: a lower confidence bound.
- Only the tile covers them: tiles around the ball.
- None does: the detector does not see these players, and the gap stays without other weights.

"Clearly more" is 10 or more of the 40. Several can hold at once; the build is planned from the table, with its own rule.

- [x] Definition in this doc before the run (2026-10-13)
- [x] Diagnosis and result written back here (2026-10-13)

Result. Per touch frame: `outputs/nb_chain/d1_touch_frames.parquet`. All 373 touching players have a ground-truth box and all lie fully inside the tile. The pipeline covers 333 and lacks 40.

| Reading | Covered of 373 | Of the 40 the pipeline lacks | Class of those boxes | Their confidence, median | Pipeline has it, reading does not |
|---|---|---|---|---|---|
| Full, 0.25 | 340 | 15 | 9 player, 6 referee | 0.53 | 8 |
| Full, 0.05 | 351 | 23 | 16 player, 7 referee | 0.27 | 5 |
| Tile, 0.25 | 352 | 26 | 26 player | 0.64 | 7 |
| Tile, 0.05 | 357 | 30 | 30 player | 0.56 | 6 |

Pipeline together with a reading: 348 with Full 0.25, 356 with Full 0.05, 359 with Tile 0.25 (96.2%), 363 with Tile 0.05 (97.3%). 9 of the 40 are covered by no reading; 8 of those have a box with an IoU of 0.25 to 0.49, the loose boxes of step C.

By the outcomes fixed beforehand ("clearly more" is 10 or more of the 40):

- **The tracker and the class filter drop boxes the detector has: holds.** At the pipeline's own confidence the detector covers 15 of the 40. 9 are player boxes that ByteTrack did not return (a track that is not confirmed yet, or a box it did not associate), 6 are boxes of the referee class on a player.
- **The referee class alone: does not hold as its own cause** (6 or 7 boxes, under 10), but it is a third of what the full frame gives back. On the tile no covering box is of the referee class: at twice the scale the detector does not take these players for referees.
- **A lower confidence on the full frame: does not hold** (8 more than at 0.25, under 10). The boxes it adds have a median confidence of 0.27 and come with every other box under 0.25 of the frame.
- **The tile: holds, and it is the strongest reading.** 26 of the 40 at confidence 0.25, 11 more than the full frame at the same bound, all of the player class and with a higher confidence than the full-frame boxes (0.64 against 0.53). At 0.05 four more.
- **Not seen at all: 9, of which 1 has no box anywhere near.** The detector is not blind to these players; it boxes them loosely.
- By touch: of the 9 takers without a box the tile covers 6, of the 8 second touches 6 or 7, of the 23 later touches 14 to 17.
- The other way round, each reading lacks 5 to 8 touching players the pipeline has: the tracker carries a box through frames where the detector gives none. So a reading does not replace the tracker; it has to be added to it.

What follows: boxes from a tile around the ball, added to the tracker's boxes, would lift the coverage from 89.3% to at most 96.2% at the pipeline's confidence. "At most" twice over: the tile here sits on the ground-truth ball, and the count is of single frames, where a chain needs the added boxes to carry an id. The build is its own step with its own rule.

### Step D2: boxes from a tile around the ball, added to the tracker's (2026-10-13)

D1: a tile around the ball finds 26 of the 40 touching players the pipeline has no box for, and each reading lacks a few the tracker has. So the tile's boxes are added to the tracker's. Plan, confidence and pass rule approved by the analyst on 2026-10-13, written before anything was built or run.

- Per frame of the padded label windows, one 640 by 640 tile centred on the ball of the variant (the ground-truth ball, or the pipeline ball track of `b3_ball_track_stab` with its bridged frames; a frame without a ball position gets no tile), moved inside the frame, detected at image size 1280 with the settings of `nb_player_boxes`. Confidence 0.25, as the pipeline; 0.05 was the alternative and is not used.
- Both detector classes count as a player on the tile (D1: 6 of the 15 full-frame boxes on a touching player were of the referee class; on the tile none).
- A tile box is added to a frame if it overlaps no box of `nb_player_boxes` on that frame with an IoU of 0.5 or more.
- Added boxes need an id that holds over neighbouring frames, since the attribution reads the same player up to 3 frames before and after a touch: an added box takes the id of the added box of the previous frame it overlaps most (IoU bound in the config), else a new id from a range the tracker does not use.
- Two box tables, one per ball, since the tile follows the ball. The chain configs are the `nb_*` ones with the box table and the paths moved; nothing else changes.
- Scored as step A (boxes found, toucher covered, identity) and as step B (the chain on both balls).

Pass rule, read on the pipeline ball, ±5: the share of right players is at least 83.9% (the rule of step B: at most 5 points under the chain on ground-truth boxes, 88.9%), and the touch F1 is at most 1 point under the `nb` chain (73.3), so that more boxes do not buy more false touches. The ground-truth ball is reported next to it.

Expected, before building: a clear gain on the ground-truth ball, where the tile sits as in D1 (ceiling 96.2% covered). Less on the pipeline ball, where the tile follows a ball that is not there on every frame and not always right. Whether 83.9% is reached is open. Compute by estimate: an hour of tile detection per ball, 50 minutes for the chain.

Fixed at the build, before the first run (2026-10-13); the values the definition left to the config:

- Run kind `tile_boxes`, configs `nb_tile_boxes_gt` and `nb_tile_boxes_track` (`bfcv.touch.tile_boxes`). Each reads the table of `nb_player_boxes`, keeps its rows as they are and writes them with the added boxes to `outputs/<config>/player_boxes.parquet`. `bfcv eval` on them is the eval of step A, unchanged.
- The ball. Ground-truth ball: the labelled ball box of the frame, no interpolation, as `nb_pose_gt` takes it. Pipeline ball: the track with its own bridged frames, and lost runs of up to 10 frames interpolated (`ball_max_bridge: 10`), as `nb_pose_track` takes it, so that a tile exists wherever the pose is read.
- Ids. IoU bound of the link: 0.3 (`link_min_iou`). Pairs with the previous frame's added boxes are one to one, largest IoU first, so two boxes never share an id on a frame. Only the frame directly before counts: after a frame without an added box of that player (no tile, or the tracker had the player there) the id is new. Added ids start at 100000 per clip (`first_id`; the tracker's end at 1345).
- A tile box is compared with every tracker box of the frame (`overlap_iou: 0.5`). Boxes cut by the tile edge are not treated apart; the definition has no rule for them.
- Chain configs `nb_tile_*` (`nb_tile_pose_gt`, `nb_tile_touch_gt`, `nb_tile_attr_gt`, `nb_tile_pose_track`, `nb_tile_touch_track`, `nb_tile_touch_track_kick`, `nb_tile_attr_track`): the `nb_*` ones with the box table and the output paths moved, checked by `tests/test_nb_chain_configs.py`.

- [x] Definition and pass rule in this doc before anything is built (2026-10-13)
- [x] Tile boxes, merge and ids; two box tables; step A numbers (2026-10-13)
- [x] Chain on both balls, numbers written back here (2026-10-13)

Result (box runs, chain and all six evals on commit `3d5f588`, 2026-10-13; `outputs/eval/nb_tile_*__3d5f588bae32.parquet`, logs in `outputs/nb_tile_chain/`). Run time: 3 hours for the two box runs side by side, against the hour per ball of the estimate (a 640 px tile at image size 1280 is 1280 by 1280, 1.8 times the pixels of the full frame, and two runs shared the CPU); 49 minutes for the chain, 9 for the evals.

The boxes, scored as step A:

| | Tracker only (step A) | Tile on the ground-truth ball | Tile on the pipeline ball |
|---|---|---|---|
| Added boxes over the padded windows | | 22,941 on 11,126 of 17,465 frames | 22,550 on 11,108 frames |
| Ground-truth boxes found (IoU 0.5) | 91.0% | 91.8% | 91.8% |
| Pipeline boxes right | 90.2% | 83.8% | 83.9% |
| Toucher covered, of 373 | 89.3% (333) | 94.4% (352) | 94.1% (351) |
| Toucher covered at IoU 0.3 | 92.8% | 98.4% | 97.6% |
| Per ground-truth player: pipeline tracks, median and 90th percentile | 7, 17 | 8, 20 | 8, 21 |
| Per pipeline track: share on its main player, median and worst tenth | 1.00, 0.60 | 1.00, 0.67 | 1.00, 0.67 |
| Added ids; frames per id, median, mean, 90th percentile | | 7,694; 1, 3.0, 5 | 8,518; 1, 2.7, 4 |

The chain, ±5 frames, all 33 clips, after the attribution:

| | Ground-truth ball, tracker boxes (`nb`) | Ground-truth ball, with tile boxes | Pipeline ball, tracker boxes (`nb`) | Pipeline ball, with tile boxes |
|---|---|---|---|---|
| Detections | 404 | 396 | 417 | 387 |
| Precision | 84.2% | 84.6% | 71.0% | 76.7% |
| Recall | 87.0% | 85.7% | 75.7% | 76.0% |
| F1 | 85.5 | 85.1 | 73.3 | 76.3 |
| Right player | 80.6% (261 of 324) | 80.9% (258 of 319) | 78.8% (223 of 283) | 78.7% (222 of 282) |
| Right player: kick | 70.0% (21 of 30) | 82.1% (23 of 28) | 65.4% (17 of 26) | 73.1% (19 of 26) |
| Right player: first contact | 48.0% (12 of 25) | 41.7% (10 of 24) | 62.5% (10 of 16) | 58.8% (10 of 17) |
| Right player: later touches | 84.8% | 84.3% | 81.3% | 80.8% |
| Kick recall | 97.0% | 90.9% | 84.8% | 84.8% |
| First contact recall | 90.3% | 87.1% | 58.1% | 61.3% |

**By the rule, read on the pipeline ball: not met.** The share of right players is 78.7%, 83.9% was asked for; it does not move (78.8% before). The second half holds: the touch F1 is 76.3, 3.0 points over the `nb` chain where 1 point under was allowed. On the ground-truth ball the same: right player 80.9% against 80.6%, F1 85.1 against 85.5.

- **The tile does what D1 said for the boxes.** The touching player has a box in 94.4% and 94.1% of the 373 touches instead of 89.3%, 19 and 18 players more; D1 gave 26 as the most on single frames. The tile on the pipeline ball is as good as the one on the ground-truth ball here, against the expectation.
- **The gain does not reach the right player.** Of the found touches with a labelled player (a reading next to the eval, same matching, the totals are the eval's):

| Labelled player on the touch frame | Ground-truth ball, `nb` | with tile | Pipeline ball, `nb` | with tile |
|---|---|---|---|---|
| has no box (wrong by definition) | 32 | 17 | 25 | 15 |
| has an added box: right of found | | 10 of 17 | | 9 of 14 |
| has a tracker box: right of found | 261 of 292 (89.4%) | 248 of 285 (87.0%) | 223 of 258 (86.4%) | 213 of 253 (84.2%) |

  The players the tile gives a box are named right in about two of three (10 of 17, 9 of 14), which is 10 and 9 touches won. The players the tracker already had are named right 13 and 10 times less. The two cancel.
- **An added box is a weak candidate, as the loose box of step C was.** Its id does not hold: more than half of the added ids last one frame (59% and 63%), the mean is 3 frames, and the attribution reads a player over 3 frames before and after the touch. The link only looks at the added boxes of the frame before, so a player who is in the tracker on one frame and in the tile on the next changes id each time.
- **Why the players with a tracker box lose is not shown by this round.** Few touches go to an added box at all (18 on the ground-truth ball, 10 right; 11 on the pipeline ball, 9 right), so the added boxes do not take the touches away directly. What changes is upstream: with 8.5% more boxes the pose is taken on other players, and the detector gives another set of touches (387 against 417 on the pipeline ball). Counted by the box instead of the id (the attributed box on the touch's own frame against the labelled player's ground-truth box there, IoU 0.5) the tile does not gain either: 274 of 319 against 278 of 324, and 226 of 282 against 229 of 283.
- **The kick gains, the first contact does not.** The taker is named right in 23 of 28 and 19 of 26 found kicks, against 21 of 30 and 17 of 26. The first contact stays at 10 right on both balls.
- **Precision on the pipeline ball rises by 5.7 points** with the same number of right touches (297 against 296) and 30 detections fewer. Not what the step was built for, and not explained here; the detector alone moves from F1 72.7 to 75.7 on the pipeline ball and from 85.5 to 85.1 on the ground-truth ball.
- "Pipeline boxes right" falls from 90.2% to 83.8%, and by more than expected: on the scored frames the 22,618 added boxes bring 2,068 more pairs with a ground-truth box, so about nine of ten pair with none at IoU 0.5 (a second box on a player the tracker has loosely, a box cut by the tile edge, a person the labels lack; not counted apart). Most of what the tile adds is not a new player.

Not adopted: the `nb_*` configs stay on the tracker's boxes for the right player. What follows, not decided, each its own round with its own rule: (1) ids for the added boxes that hold, by linking a tile box to the tracker's track of the frames around it and not only to the added box of the frame before; (2) the tile boxes only where they are needed, at the kick, where they gain on both balls; (3) why precision rises on the pipeline ball, since that part of the result is a gain the rule did not ask for.

### Step D3: ids for the tile boxes from the tracker's tracks (2026-10-13)

D2: the tile gives the touching player a box in 94% of the touches instead of 89%, and the share of right players does not move. One measured weakness: an added box takes its id only from the added box of the frame before, and more than half of the added ids last a single frame, while the attribution reads a player over 3 frames before and after a touch. Follow-up (1) of D2, chosen by the analyst on 2026-10-13. Definition and rule written before anything is built or run.

No detection is run again. The step reads the two box tables of D2 (the tracker's rows and the added boxes) and gives the added boxes new ids; boxes, frames and confidences stay as they are.

- Frame by frame in order, per clip. An added box on frame f takes the id of a tracker track T if T has no box on f and has a box on a frame within 3 frames before or after f (`track_frames: 3`, the reach of the attribution) that overlaps the added box with an IoU of 0.3 or more (`track_min_iou: 0.3`, the bound of the D2 link). Per track the nearest such frame counts, the earlier one at equal distance. Pairs of a frame are one to one: nearest frame first, then largest IoU, so a track id is on a frame once.
- An added box without a track takes the id of an added box of the frame before as in D2 (`link_min_iou: 0.3`, one to one, largest IoU first), which can now be a tracker's id carried on; an id that is already on frame f is not carried. Else a new id from 100000 on.
- A tracker box is never changed or dropped. An added box next to a loose tracker box of the same player on the same frame (IoU under 0.5) cannot take that track's id and stays a second box; the step does not touch that case.
- Run kind `tile_relink`, configs `nb_tilelink_boxes_gt` and `nb_tilelink_boxes_track`, tables `outputs/<config>/player_boxes.parquet`; `bfcv eval` on them is the eval of step A. Chain configs `nb_tilelink_*`: the `nb_*` ones with the box table and the paths moved, as in D2.
- Reported next to the evals: the share of added boxes that take a tracker's id, and the frames per id of the added boxes as in D2.

Pass rule, the one of D2, read on the pipeline ball, ±5: the share of right players is at least 83.9%, and the touch F1 is at most 1 point under the `nb` chain (73.3). The ground-truth ball is reported next to it.

Expected, before building: the boxes found and the toucher covered are those of D2, as they have to be (the bridge reads boxes, not ids). The identity numbers of step A get better. For the right player a gain of a few points at most: D2 lost as much among the players with a tracker box as it won through the added ones, and this step only works on the second part and on players who flicker between tracker and tile. 83.9% is not expected to be reached. Compute: seconds for the ids, 50 minutes for the chain.

- [x] Definition and pass rule in this doc before anything is built (2026-10-13)
- [x] Ids from the tracks, two box tables, step A numbers (2026-10-13)
- [x] Chain on both balls, numbers written back here (2026-10-13)

Result (tables, chain and all six evals on commit `ef259f1`, 2026-10-13; `outputs/eval/nb_tilelink_*__ef259f1034a0.parquet`, log in `outputs/nb_tilelink_chain/run.log`). The ids take seconds; chain and evals 70 minutes. The first chain run ended with the session after the first pose config and was started again from the second; the table of the first was kept.

The ids:

| | Tile on the ground-truth ball, D2 | D3 | Tile on the pipeline ball, D2 | D3 |
|---|---|---|---|---|
| Added boxes that take a tracker's id | | 4,279 of 22,941 (18.7%) | | 4,307 of 22,550 (19.1%) |
| Ids on added boxes | 7,694 | 7,506 | 8,518 | 8,329 |
| Frames per id on added boxes: median, mean, 90th percentile | 1, 3.0, 5 | 1, 3.1, 5 | 1, 2.7, 4 | 1, 2.7, 5 |
| Ids on one frame only | 59% | 58.4% | 63% | 62.1% |
| Per ground-truth player: pipeline tracks, median and 90th percentile | 8, 20 | 8, 19 | 8, 21 | 8, 19 |
| Per pipeline track: share on its main player, worst tenth | 0.67 | 0.63 | 0.67 | 0.64 |

Boxes found, pipeline boxes right and toucher covered are those of D2 to the digit (91.8%, 83.8% and 83.9%, 94.4% and 94.1%), as they have to be.

The chain, ±5 frames, all 33 clips, after the attribution:

| | Ground-truth ball, `nb` | D2 | D3 | Pipeline ball, `nb` | D2 | D3 |
|---|---|---|---|---|---|---|
| Detections | 404 | 396 | 414 | 417 | 387 | 389 |
| Precision | 84.2% | 84.6% | 82.9% | 71.0% | 76.7% | 76.6% |
| Recall | 87.0% | 85.7% | 87.7% | 75.7% | 76.0% | 76.2% |
| F1 | 85.5 | 85.1 | 85.2 | 73.3 | 76.3 | 76.4 |
| Right player | 80.6% (261 of 324) | 80.9% (258 of 319) | 82.3% (269 of 327) | 78.8% (223 of 283) | 78.7% (222 of 282) | 79.5% (225 of 283) |
| Right player: kick | 21 of 30 | 23 of 28 | 22 of 28 | 17 of 26 | 19 of 26 | 20 of 26 |
| Right player: first contact | 12 of 25 | 10 of 24 | 11 of 25 | 10 of 16 | 10 of 17 | 6 of 15 |
| Right player: later touches | 84.8% | 84.3% | 86.1% | 81.3% | 80.8% | 82.2% |
| Found touches of a player without a box | 32 | 17 | 17 | 25 | 15 | 14 |
| Right player where the player has a box | 89.4% | 85.4% | 86.8% (269 of 310) | 86.4% | 83.1% | 83.6% (225 of 269) |

**By the rule, read on the pipeline ball: not met.** The share of right players is 79.5%, 83.9% was asked for. The second half holds, as in D2: touch F1 76.4 against 73.3. On the ground-truth ball 82.3%.

- **As expected: a small gain, not the missing five points.** 0.8 points over D2 on the pipeline ball and 1.4 on the ground-truth ball; over the chain on the tracker's boxes alone 0.7 and 1.7. With the tile and the ids the chain is for the first time not worse on the right player than without the tile, and has the better F1 on the pipeline ball.
- **Most added boxes are not a player the tracker has lost for a moment.** One in five takes a tracker's id; the ids on one frame only stay at 58% and 62%. The premise of the step, a player who flickers between tracker and tile, holds for a small part of the added boxes. The rest have no track near them within 3 frames: together with D2 (nine of ten pair with no ground-truth box) they are mostly boxes that are not a player of the labels at all.
- **A box is still a weaker candidate once it is there.** Where the labelled player has a box, the chain names him in 86.8% and 83.6%, against 89.4% and 86.4% on the tracker's boxes alone. The 15 and 11 players won by the tile cost about as much among the others as they bring.
- **The first contact on the pipeline ball falls to 6 of 15** (10 of 17 in D2, 10 of 16 on the tracker's boxes), with a recall of 54.8% against 61.3% and 58.1%. Small numbers; the kick holds its gain (20 of 26).
- The identity numbers move little, and not all for the better: a ground-truth player is on one track less at the 90th percentile, and the worst tenth of the tracks is a little less clean (0.63 against 0.67), since a track that takes tile boxes also takes some of another player.
- The touches change with the ids alone (414 detections against 396 on the ground-truth ball, same boxes): some stage before the attribution reads the ids and not only the boxes. Which one was not looked into in this round.

Not adopted: the `nb_*` configs stay on the tracker's boxes. Read together, D2 and D3 say that more boxes near the ball are not the lever for the right player: the box is there in 94% and the chain names it in 79.5%. What is left of the D2 list, not decided: the tile only at the kick, and why the precision rises on the pipeline ball (it holds in D3). A candidate the two rounds add: the 9 of 10 added boxes that are no labelled player, which a bound on what is added (the tile box must not lie inside a tracker box, or must not be cut by the tile edge) would remove before the chain sees them.

### Step D4: why the touch precision rises with the tile boxes on the pipeline ball (2026-10-13)

D2 and D3: with the tile boxes the touch precision on the pipeline ball is 76.7% and 76.6% against 71.0%, with the same number of right touches and about 30 detections fewer; on the ground-truth ball nothing of the kind (84.6% and 82.9% against 84.2%). The rule did not ask for it and the rounds did not explain it. Follow-up (2) of D2, chosen by the analyst on 2026-10-13. A diagnosis on tables that exist: nothing is detected, trained or run again, and nothing is adopted by it. Written before the numbers are read.

The gain is already there after the detector alone (`nb_touch_track` F1 72.7, `nb_tile_touch_track` 75.7, `nb_tilelink_touch_track` 75.8, before the kick and the attribution), so the readings are on the detector's stored frame scores (`frame_scores.parquet`: the out-of-fold score of every window frame and the threshold of its fold) of three runs per ball: tracker boxes (`nb`), with tile boxes (D2), with tile boxes and track ids (D3). Touches are scored as always, ±5 frames against `data/labels/touches.csv`.

1. **The operating point.** The thresholds the nine folds chose, per run.
2. **The scores without the threshold.** One threshold for all clips, each value of the config's grid (0.05 to 0.95), the same peak picking (`score_peaks`, radius 5): detections, precision, recall, F1 per run. Read: the best F1 over the grid, and the precision at the grid value where the recall is nearest to that of `nb` at its own best.
3. **Which detections go.** The detections of `nb` and of D2 at their own thresholds, paired one to one within 5 frames per clip: in both, only in `nb`, only in D2, each split into right and false. Per clip: in how many clips the false detections fall, stay, rise.
4. **Whether an added box is at the ball where a false detection goes.** For the false detections only `nb` has: on how many of them one of the 2 players nearest the ball in the pose table of D2 is an added box (id from 100000 on), against the same share over all window frames with a pose.
5. **What the ids change (D3 against D2).** The boxes are the same and the touches are not (414 against 396 detections on the ground-truth ball). Checked: whether the two pose tables are the same apart from the ids, and where in the code a stage before the attribution reads an id.

What each outcome would mean, fixed beforehand:

- **Operating point:** the best F1 over the grid of D2 is less than 1 point over that of `nb`. The scores are as good as before and the folds picked another threshold; the gain is not one to build on.
- **Better scores:** the best F1 over the grid of D2 is 2 points or more over that of `nb`, and at the recall of `nb` the precision is 3 points or more higher. The tile boxes carry information for the detector. Supported further if reading 4 shows the added box at the ball clearly more often on the false detections that go than on all frames (twice the share or more), and if the false detections fall in clearly more clips than they rise (reading 3).
- **Between the two:** reported as mixed, no claim.
- The ground-truth ball is the control: the same readings, where no gain was measured.

- [x] Definition in this doc before the numbers are read (2026-10-13)
- [x] Diagnosis and result written back here (2026-10-13)

Result (tables of the runs on commits `3d5f588` and `ef259f1`; the sweep is in `outputs/nb_tile_chain/d4_threshold_sweep.parquet`). The detections recomputed from the stored scores at the folds' own thresholds are those of the evals (410, 380, 382 on the pipeline ball; 404, 396, 414 on the ground-truth ball).

| Pipeline ball, detector alone, ±5 | `nb` | D2 | D3 |
|---|---|---|---|
| Threshold of the nine folds, mean (each 0.70 or 0.75) | 0.717 | 0.739 | 0.744 |
| At the folds' thresholds: detections, precision, recall, F1 | 410, 71.0%, 74.4%, 72.7 | 380, 76.8%, 74.7%, 75.7 | 382, 76.7%, 74.9%, 75.8 |
| One threshold 0.70: detections, precision, recall, F1 | 420, 70.2%, 75.4%, 72.7 | 431, 71.2%, 78.5%, 74.7 | 433, 70.7%, 78.3%, 74.3 |
| One threshold 0.75 (the best of the grid for all three) | 364, 76.1%, 70.8%, 73.4 | 368, 78.3%, 73.7%, 75.9 | 366, 78.7%, 73.7%, 76.1 |
| One threshold 0.80 | 311, 82.0%, 65.2%, 72.6 | 313, 83.1%, 66.5%, 73.9 | 310, 83.2%, 66.0%, 73.6 |
| Frame-level average precision of the scores | 0.666 | 0.672 | 0.670 |

| Ground-truth ball, the control | `nb` | D2 | D3 |
|---|---|---|---|
| Threshold of the nine folds, mean (0.65 to 0.85) | 0.756 | 0.778 | 0.744 |
| At the folds' thresholds: detections, F1 | 404, 85.5 | 396, 85.1 | 414, 85.2 |
| Best F1 over the grid (0.80 for all three) | 86.1 | 86.2 | 85.9 |

By the outcomes fixed beforehand: **between the two, so no claim by the rule, and nearer to "better scores" than to "operating point".**

- **Not the operating point alone.** The best F1 over the grid is 2.5 points higher with the tile boxes (75.9 against 73.4; 2 were asked for), and D2 is above `nb` at every grid value up to 0.80. At one threshold for all clips the tile runs do not have fewer detections than `nb`, they have more right ones: at 0.70, 307 right of 431 against 295 of 420. The folds then pick 0.75 more often (7 and 8 of 9 folds against 3), which turns the better scores into the precision that was measured.
- **The second line is not met:** at the grid value with the recall nearest to that of `nb` at its best, the precision is 2.2 points higher (78.3% against 76.1%; 3 were asked for), though at a recall 2.9 points higher. The grid is too coarse to read a precision at an equal recall.
- **The ground-truth ball shows nothing**, as measured before: best F1 86.1, 86.2, 85.9. What there is on both balls is a gain of about 2 points of F1 at the low thresholds (0.05 to 0.50), where no run operates.
- **The false detections that go are not where the tile put a box.** Of the 35 false detections only `nb` has, 2 (5.7%) have an added box among the 2 players nearest the ball in D2; over all frames with a pose it is 16.6%, on the labelled touch frames 13.8%. The supporting reading was to be twice the share; it is a third of it. So the detector does not drop a false touch because the tile shows a player at the ball there. The frames of these detections look the same to it in both runs; what differs is the model, trained on the other matches with the added boxes in a sixth of their frames.
- **Which detections go** (own thresholds, pipeline ball): 276 right and 81 false in both, 3 false in `nb` that are right in D2; only in `nb` 35 false and 15 right; only in D2 7 false and 13 right. The false detections fall in 15 clips, stay in 14 and rise in 4. On the ground-truth ball: only in `nb` 14 false and 15 right, only in D2 13 false and 8 right; fall in 11 clips, rise in 9.
- **What the ids change, and what that says about the noise.** The pose stage reads the id in one place: `nearest_players` orders the boxes by their distance to the ball and, at equal distances (the ball inside several boxes, distance 0), by the track id. The pose tables of D2 and D3 are the same apart from the ids in 33,015 of 33,078 rows on the pipeline ball (32,607 of 32,646 on the ground-truth ball); the 63 other rows, on 35 frames, are another box of the tied ones. That is enough to change the score of every one of the 17,234 frames (by up to 0.18 and 0.26), the thresholds of several folds and 18 detections on the ground-truth ball (396 against 414). The F1 moves by 0.1 to 0.3 with it. So a difference of that size between two runs of this detector means nothing, and counts of detections at the folds' thresholds are a loose reading. The 2.5 points on the pipeline ball are in both tile runs and about ten times that.

Read together: the gain on the pipeline ball is more than the threshold and more than the noise between two near-identical runs, it is not there on the ground-truth ball, and it does not come from an added box at the ball on the frames where a false touch goes. What in the added boxes helps the model on the pipeline ball is not shown; the diagnosis rules out the two simple answers. Nothing is adopted.

Two things the round leaves, neither decided: the tie-break by track id in `nearest_players` makes the pose, and with it every score, depend on the numbering of the tracks, which a tie-break on the box (its size or its position) would end; and a round that wants to use the gain would have to be its own disclosed step, with the tile boxes for the detector only and the tracker's boxes for the player.

### Step D5: the tile boxes for the detector, the tracker's boxes for the player (2026-10-13)

D2 to D4: with the tile boxes the detector finds the touches better on the pipeline ball (F1 76.3 against 73.3, more than the noise between two runs), and the player is not named better, since an added box is a weak candidate. So each stage gets the boxes it works best on. Chosen by the analyst on 2026-10-13. Definition and rule written before the runs. This step closes NB; it is not another try at the 83.9%.

- No detection, no pose and no detector run again. The touches are those of the D2 detector (`nb_tile_touch_gt`, `nb_tile_touch_track`; D2 and not D3, the tables are the first ones and the ids do not matter to the detector beyond a tie-break). The kick from the rest and the attribution run on the tracker's boxes and their poses, as in step B.
- Configs: `nb_mix_touch_track_kick` (`nb_touch_track_kick` with the classifier touches of `nb_tile_touch_track`), `nb_mix_attr_track` and `nb_mix_attr_gt` (`nb_attr_*` with these touches as input). Outputs moved, nothing else changes; checked by `tests/test_nb_chain_configs.py`.
- Scored as step B, ±5 frames, both balls.

Rule, read on the pipeline ball, ±5: **adopted as the chain without ground-truth boxes** if the touch F1 is 2 points or more over the `nb` chain (73.3; D4: 0.3 points is noise) and the share of right players is not more than 1 point under it (78.8%). The line of step B for the right player (83.9%) is reported next to it and is not expected to be met: the player is named on the same boxes as in step B.

Expected: F1 near 76, right player near 79%. On the ground-truth ball no gain (D4).

- [x] Definition and rule in this doc before the runs (2026-10-13)
- [x] Three configs, runs, numbers written back here (2026-10-13)

Result (runs and evals on commit `3603b27`, 9 minutes; `outputs/eval/nb_mix_attr_*__3603b27d2110.parquet`, log in `outputs/nb_mix_chain/run.log`). ±5 frames, all 33 clips.

| | Pipeline ball: `nb` | D2 | D3 | D5 | Ground-truth ball: `nb` | D5 |
|---|---|---|---|---|---|---|
| Detections | 417 | 387 | 389 | 387 | 404 | 396 |
| F1 | 73.3 | 76.3 | 76.4 | 76.3 | 85.5 | 85.1 |
| Right player | 78.8% (223 of 283) | 78.7% (222 of 282) | 79.5% (225 of 283) | 76.2% (215 of 282) | 80.6% (261 of 324) | 79.3% (253 of 319) |
| Right player: kick | 17 of 26 | 19 of 26 | 20 of 26 | 17 of 26 | 21 of 30 | 20 of 28 |
| Right player: first contact | 10 of 16 | 10 of 17 | 6 of 15 | 11 of 17 | 12 of 25 | 11 of 24 |
| Right player: later touches | 81.3% | 80.8% | 82.2% | 78.2% | 84.8% | 83.1% |

**By the rule: not adopted.** The touch F1 is 3.0 points over the `nb` chain (2 asked for), and the share of right players is 2.6 points under it (1 allowed): 76.2% against 78.8%. The expectation of 79% was wrong.

- The touches are those of D2, as they have to be, and their player is named worse on the tracker's boxes than on the boxes the detector saw (76.2% against 78.7%). The detector on the tile boxes finds touches of players the tracker has no box for; on the tracker's boxes these cannot be named right. Splitting the stages does not keep both gains, it keeps the detector's and gives up the 10 players the tile had won.
- The kick falls back to the 17 of 26 of step B, where the tile had 19 and 20: the taker without a tracker box is the case the tile was good for.

**NB closed (2026-10-13).** What the steps A to D5 say together, on the pipeline ball at ±5:

- **Finding the touches does not need ground-truth boxes.** F1 73.3 on the tracker's boxes and 76.3 to 76.4 with the tile boxes, against 75.1 for the chain on ground-truth boxes.
- **Naming the player loses about 10 points and no step gets them back.** 88.9% on ground-truth boxes; 78.8% on the tracker's boxes, 78.7% and 79.5% with the tile boxes, 76.2% with the stages split. The rule of step B (83.9%) is met by none. A box for the touching player is there in 94% with the tile; a box that is there is not yet a player named right.
- Nothing is adopted by a rule, so the `nb_*` configs stay the chain without ground-truth boxes. D3 (`nb_tilelink_*`) has the best numbers on both counts; its lead on the right player (0.7 points, 2 touches) is within the noise D4 found.
- Left open and not planned: the tie-break by track id in `nearest_players`, the tile only at the kick, a bound on which tile boxes are added.
- Next, as its own plan: the applications without ground truth (first contact, pass reception, pressure), which need teams over the windows, homographies without labels and an identity that holds over a window (step A: a median of 7 tracks per player).

## NC: the applications without ground truth (2026-10-16)

NB took the ground-truth boxes out of the touch chain. The applications (first contact, pass reception, pressure at receipt) still take three things from the labels: the team of a player (`attributes.team`), the homography inside the windows (fitted to the label boxes) and, through the touch table, the player ids. On other footage there are none. This step replaces all three with the pipeline's own and measures what the applications lose. Pipeline ball only: it is the product case, and the ground-truth ball has its numbers from NB. Decided with the analyst on 2026-10-16: the ground-truth ball stays out; since NC1 and NC2 do not depend on the ball, it can be added later as three configs, as its own decision (for example if the pipeline ball lands near a bound). Written before anything is built or run; the bounds of the rule are the analyst's to fix.

What each application reads, and where it comes from now and in NC:

| Input | Now (`app_*_track_stacked`) | NC |
|---|---|---|
| Touches and their player | `b5_attr_track_stacked`, ground-truth boxes | `nb_attr_track`, the tracker's boxes (NB step B) |
| Player boxes on a frame | label boxes | `nb_player_boxes` |
| Team of a box | label side | a team clustering over the window (NC1) |
| Homography on a frame | fitted to the label boxes; carried from frame 31 for the first contact | TVCalib on key frames of the window, carried between them (NC2) |
| Identity over the window | label ids | the tracker's ids, unchanged (see below) |

### Premise: identity over the window (counted 2026-10-16, no build)

Step A found a ground-truth player spread over a median 7 tracks per window. What that costs the applications was counted on the step A pairs (IoU 0.5) and the labelled touches:

- **Pairs of consecutive labelled touches by the same player** (a dribble, 147 pairs; the pass rule must not take them for a pass): both players have a pipeline box in 133; the two boxes carry the same pipeline id in 112, two ids in 21 (median gap 25 frames). So up to 21 same-player pairs can turn into a pass or a turnover, against 94 labelled passes.
- **Pairs by two players** with a box on both frames: 146, of which 2 have the same pipeline id on both.
- **Pressure lookback:** a ground-truth player paired on frame t and on t - 10 is on the same pipeline id in 91.4% of 217,776 cases, so the closing speed is empty for about one opponent in eleven.

Identity costs a few passes and a few closing speeds, not the applications. No track stitching is built in NC; the cost shows in the runs below (counted, not removed).

### NC1: teams over the windows

- Run kind `window_teams`, config `nc_window_teams` (`bfcv.touch.window_teams`). Per clip, the team assigner of `a2_team_colour` (DINOv2 small with the colour histogram, UMAP, KMeans with 2 clusters, 8 crops per track), value for value, fitted on all tracks of the padded label window of `nb_player_boxes` and nothing else. The assigner is the package one, unchanged; the window is its clip.
- One table, `outputs/nc_window_teams/player_teams.parquet`: the rows of `nb_player_boxes` with `team` (the cluster, `0` or `1`, per clip) and `gt_side` (the side of the ground-truth box paired at IoU 0.5 in the step A pairs, empty without a pair). The second column is for the eval and for the ladder in NC3, never for the pipeline variant.
- `bfcv eval nc_window_teams`, over the paired boxes of the window frames (unpadded), box-weighted: per clip the clusters are mapped to sides by majority; **purity** (boxes whose cluster maps to their side) and **lift** (purity minus the share of the larger side), as H1. And on the labelled touches: of the touching players with a paired box, the share whose box has the right team; the same for the kick taker.
- Expectation, no rule: purity median 0.90 or more and lift under 0.1 in at most 4 of 33 clips (H1g on 31 frames: purity median 0.97, 11 of 164 clips under 0.1). The window is 20 times longer, with goalkeepers and short tracks in it.
- Compute by estimate: under half an hour (about 4,500 tracks, 8 crops each).

Result (run 2026-10-16 on the code of `d1b9b86`, about 35 minutes for 33 clips while NC2 ran beside it; eval on `22e11d8`, which holds the same NC1 code; `outputs/eval/nc_window_teams__22e11d8e6488.parquet`). Every one of the 270,412 boxes of the padded windows has a track and so a team. Scored over the 239,862 boxes paired with a ground-truth box on the window frames.

| | All | Corner | Direct free-kick |
|---|---|---|---|
| Purity, median over clips | 0.924 | 0.930 | 0.918 |
| Purity, lowest clip | 0.789 | 0.789 | 0.823 |
| Lift, median | 0.370 | 0.362 | 0.379 |
| Clips with a lift under 0.1 | 0 of 33 | 0 | 0 |
| Touching player with a paired box | 333 of 373 | 199 of 227 | 134 of 146 |
| Of those, box in the right team | 90.4% | 86.9% | 95.5% |
| Kick taker with a paired box, right team | 20 of 22 | 6 of 8 | 14 of 14 |

- **Expectation met:** purity median 0.92 (0.90 asked), no clip under a lift of 0.1 (at most 4 allowed). Over a window of 600 frames the clusters are less pure than over 31 frames in H1g (0.97), as expected, but no clip loses the teams.
- The touching player is put in the wrong team about one time in ten, at corners one time in eight. The 40 touches without a paired box are those of NB step A.

### NC2: homographies over the windows

The TVCalib cache ends at frame 31; carried by the camera motion it holds to about 200 frames and drifts by 8 m beyond 300 (pass reception premise). Live TVCalib on every window frame would take about 14 hours (2.9 s per frame, 17,465 padded frames).

- Run kind `window_calib`, config `nc_window_calib` (`bfcv.calibration` and `bfcv.touch.window_calib`). TVCalib (the settings of `h1_heldout`) on key frames: the first padded frame of each window and every 25th frame after it, about 730 frames in all. Every other frame takes the homography of the key frame before it, carried by the camera motion of `b3_camera_motion` (`carry_homography`); at most 24 frames carried, where the first contact premise showed no measurable loss. Where the motion breaks between the key frame and the frame, the frame has no homography until the next key frame. No check on the key frame's own result (H1c was not adopted).
- `calibrate` takes the list of frames to stage; with none given it stages `1..max_frame` as now, so the video configs and the goldens do not move.
- One table, `outputs/nc_window_calib/homographies.parquet`, the columns of the cache plus `key_frame` and `frames_carried`. One clip at a time into parts, resumable. Nothing is written under `data/`.
- `bfcv eval nc_window_calib`, as the premise checks of the applications: on every window frame with a label homography, the bottom centre of every ground-truth player box projected by both; median, p90, over 2 m, over 5 m, all frames and by frames carried (0, 1 to 12, 13 to 24); per clip median, and clips over 2 m.
- Expectation, no rule: median 1.2 m or less and under 5% of the boxes over 5 m, no clip median over 2 m (TVCalib cached on frame 31: 0.63 m; live TVCalib differs from the cache by a median 0.16 to 0.21 m; none of the 33 was in the H1 tail).
- Compute by estimate: 35 minutes of TVCalib. Licence as A5: TVCalib is MIT, its segmenter is trained on SoccerNet (L1).

Fixed at the build, before the run (2026-10-16): the table holds the key frames only, in the cache format (`TVCalibCache` reads it), not one row per frame with `key_frame` and `frames_carried`. The homography of every other frame is carried on reading (`bfcv.touch.window_calib.window_homography`), and the eval writes the key frame and the frames carried next to each error (`outputs/nc_window_calib/errors.parquet`). Same homographies, a smaller table.

Result (run 2026-10-16 on the code of `48a49c2`, 59 minutes for 33 clips, of which the first 35 beside NC1; alone about 1.5 minutes per clip; eval on `22e11d8`, same NC2 code; `outputs/eval/nc_window_calib__22e11d8e6488.parquet`). 714 key frames. Scored on the 16,365 window frames with a label homography, all ground-truth player boxes.

| | All | Corner | Direct free-kick |
|---|---|---|---|
| Frames without a homography | 0 | 0 | 0 |
| Player boxes | 253,672 | 145,942 | 107,730 |
| Median error | 0.72 m | 0.71 m | 0.74 m |
| p90 | 1.73 m | 1.71 m | 1.75 m |
| Over 2 m | 7.0% | 7.0% | 7.1% |
| Over 5 m | 1.0% | 1.2% | 0.8% |
| Per clip median: median, largest | 0.71 m, 0.93 m | 0.71 m, 0.93 m | 0.71 m, 0.93 m |
| Clips with a median over 2 m | 0 | 0 | 0 |

| Frames carried | Boxes | Median | p90 | Over 2 m | Over 5 m |
|---|---|---|---|---|---|
| 0 (the key frame) | 9,932 | 0.57 m | 1.37 m | 4.2% | 0.9% |
| 1 to 12 | 122,207 | 0.64 m | 1.50 m | 5.1% | 0.9% |
| 13 to 24 | 121,533 | 0.83 m | 1.94 m | 9.3% | 1.2% |

- **Expectation met:** median 0.72 m (1.2 m or less asked), 1.0% over 5 m (under 5%), no clip median over 2 m (largest 0.93 m, SNGS-167).
- The key frame itself is as good as TVCalib on frame 31 of the cache (0.57 m against 0.63 m). Carrying costs about 0.25 m over 24 frames; a key frame every 25 frames holds the whole window where the carry from frame 31 drifted by 8 m.
- The motion never breaks inside a key frame interval: every scored frame has a homography.

NC1 and NC2 are independent and can run side by side.

### NC3: the applications on the pipeline's inputs

- The three applications read their player boxes and teams from a table when the config has a `pipeline_boxes` section (`table`, `team_column`: `team` or `gt_side`) and the labels otherwise, as the touch chain does since NB step B; and the homography from `window` (NC2) as a third choice next to `labels` and `carried`. No rule of an application changes: first contact is the second touch, a pass two consecutive touches by two ids of one team, the pressure as built.
- Two levels per application, so that the cost of NC1 and NC2 is read apart from the cost of the boxes, which NB measured and accepted:

| Level | Touches and boxes | Teams | Homography | Configs |
|---|---|---|---|---|
| L0 (exists) | ground truth | labels | labels (first contact: carried) | `app_*_track_stacked` |
| L1 | `nb_attr_track`, `nb_player_boxes` | labels, through the pairs (`gt_side`) | labels (first contact: carried) | `nc_first_contact_l1`, `nc_pass_reception_l1`, `nc_pressure_l1` |
| L2 | the same | NC1 (`team`) | NC2 | `nc_first_contact`, `nc_pass_reception`, `nc_pressure` |

- L2 has no ground truth in its input. A box without a pair has no team in L1; that is part of what L1 costs.
- Scored by the existing evals, against the same reference from the labels. The player of a found first contact or pass is right if the label bridge of NB step B (IoU 0.5 on the frame) maps it to the labelled player. Read next to the evals: found passes whose two ids bridge to the same labelled player (the identity cost of the premise).
- The pass list depends on the touches and the teams only, the homography on nothing of it; spot, Pitch Control and the pressure distance depend on the homography. So L2 against L1 on the pass list is the cost of NC1, and the spot error of the right passes and first contacts in L2 is the cost of NC2.

Rule, pipeline ball, all clips, ±5, L2 against L1 (bounds proposed by Claude and fixed by the analyst on 2026-10-16, before anything was built): **the applications hold without ground truth** if the pass precision and the pass recall of L2 are each at most 5 points under L1, and the median spot error of the right passes in L2 is 2 m or less. First contact (one clip is 4 points) and pressure are reported as counts beside it. L1 against L0 is reported, not judged.

What the outcomes mean, fixed beforehand:

- **Holds:** the applications run as built on footage without labels; A5 uses the NC configs once footage is there. NC is closed.
- **Not met on the pass list:** the teams over a window are the limit; the NC1 numbers say which clips. **Not met on the spot:** the key frame calibration is; the NC2 numbers say which frames. Either way the numbers are written back and NC is closed; a further round is a new decision, not part of NC.

Expected, before building: L1 loses against L0 what NB lost on the player (a pass needs two right players: recall from 39.4% towards 31%). L2 against L1: a team purity of 0.95 gets the team of a pair wrong about one time in ten, so a few points of pass precision and recall; the spot error of the right passes from about 0.1 m (labels) to about 1 m.

Compute: NC1 and NC2 under an hour side by side, NC3 minutes per config. One PR per step: NC1, NC2, NC3.

Result (runs and evals 2026-10-16 on `22e11d8`, minutes per config; `outputs/eval/nc_*__22e11d8e6488.parquet`, logs in `outputs/nc_l1_chain/` and `outputs/nc_l2_chain/`; the labels scored against themselves are perfect in every eval; nothing was changed after the runs). The hashes `22e11d8` (NC1 to NC3 code) and `48a49c2` (NC2 code) are the branch tips before the result commits were rebased in; the code is the same. Pipeline ball, ±5, all 33 clips.

| | L0 (`app_*_track_stacked`) | L1 (pipeline boxes, label teams) | L2 (nothing from the labels) |
|---|---|---|---|
| Pass: found | 114 | 124 | 144 |
| Pass: both frames matched / both players right | 40 / 37 | 35 / 33 | 36 / 31 |
| Pass: precision | 32.5% | 26.6% | 21.5% |
| Pass: recall | 39.4% | 35.1% | 33.0% |
| Pass: spot error of the right ones, median (over 5 m) | 0.14 m (0) | 0.51 m (0) | 1.06 m (1) |
| First contact: picked, of 27 with a reference | 27 | 22 | 25 |
| First contact: kick / first contact within 5 frames | 21 / 13 | 15 / 10 | 17 / 10 |
| First contact: found with the right player / side | 9 / 10 | 8 / 6 | 8 / 8 |
| First contact: side right on any frame | 15 of 27 | 12 of 22 | 15 of 25 |
| First contact: spot error of the found, median | 1.66 m | 1.68 m | 0.83 m |
| Pressure: right passes compared, same nearest opponent | 31, 31 | 29, 29 | 26, 23 |
| Pressure: distance / closing speed difference, median | 0.04 m / 0.08 m/s | 0.31 m / 0.98 m/s | 0.40 m / 0.86 m/s |
| Pressure over all found passes: nearest opponent, median (labels 5.19 m) | 4.37 m | 4.77 m | 5.05 m |

| NC rule, L2 against L1 | L1 | L2 | Change | Bound | |
|---|---|---|---|---|---|
| Pass precision | 26.6% | 21.5% | -5.1 points | at most 5 under | no |
| Pass recall | 35.1% | 33.0% | -2.1 points | at most 5 under | yes |
| Spot error of the right passes, median | | 1.06 m | | 2 m or less | yes |

**By the rule: not met, on the pass precision, by 0.1 point.** Recall and spot hold. As fixed beforehand, NC is closed with this result.

- **What the precision loss is.** L2 lists 20 passes more than L1 (144 against 124). In L1 a pipeline box without a paired ground-truth box has no team, so it can be in no pass; in L2 every box has its cluster. 23 of the 144 passes in L2 have a passer or receiver on such a box, and by the bridge none of them can be right. Without them L2 has 31 right of 121 (25.6%), a point under L1. So most of what the rule measured is passes through boxes the labels cannot name (people the labels lack, a second box on a player, a player the pairing missed at IoU 0.5), and the team errors of NC1 cost about one point. A reading next to the rule, it does not change the outcome. The outcome fixed beforehand said "the teams are the limit"; the reading says this is only a small part of it.
- **Identity, as the premise said:** 16 of the 124 passes in L1 and 12 of the 144 in L2 have the same labelled player at both ends, one player on two ids. That is a tenth of the list and costs both levels about the same.
- **Calibration is not a limit.** The spot of a right pass is off by a median of 1.06 m in L2, the error of NC2 plus the reception up to 5 frames off. For the first contact the key frames are better than the carried homography of L0 and L1 (0.83 m against 1.66 m and 1.68 m).
- **First contact without ground truth is where it was.** 8 found with the right player in L1 and L2 against 9 in L0; side right on any frame 15 of 25. L1 lost 6 clips to a taker without a team (no paired box, so no label side); in L2 the taker's box has a cluster, and 3 clips are lost (taker without a box).
- **Pressure** keeps the same nearest opponent in 23 of 26 right passes, the distance within 0.40 m. The closing speed is off by a median of 0.9 m/s on pipeline boxes (L1 and L2) against 0.08 m/s on label boxes; the opponent's box 10 frames earlier is another or a shifted box more often. Not looked into further. Over all found passes the distance distribution of L2 (median 5.05 m) is nearer the labels' (5.19 m) than L0 is (4.37 m); with 144 passes, of which a fifth are right, a description and not a finding.
- The ground-truth ball stays out, as decided. The result lies 0.1 point from the bound, the case named for a check on the ground-truth ball; that check is its own decision.

Verdict: the applications run end to end on broadcast clips without any label in the input. The pipeline's own calibration and teams hold (NC1 and NC2 met their expectations), and the loss against L1 is mostly passes through boxes the labels cannot score. The lists remain limited by the touch side, as on ground truth: under a third of the listed passes are real. NC is closed; next is A5 when foreign footage is there.

- [x] Definition and rule in this doc, bounds fixed by the analyst (2026-10-16)
- [x] NC1: teams over the windows, numbers written back here (2026-10-16)
- [x] NC2: homographies over the windows, numbers written back here (2026-10-16)
- [x] NC3: six application configs, runs, rule, numbers written back here (2026-10-16; rule not met on the pass precision by 0.1 point, NC closed)

## L1 pose round: the chain without pose (2026-11-23)

Why: L1 of the Project 1 plan. The terms of the seven Body7 datasets were read on 2026-11-23 (`docs/licensing.md`, Table 4): MPII forbids commercial use, so the RTMPose weights are a blocker on the product path and option (a) is closed. This round is option (c): the touch chain without ground truth, run once with and once without the pose features, so that the pose question is decided by a number. Definitions, bounds and pass rule written before any run; the bounds were set by the owner on 2026-11-23.

Definitions:

- **Without pose:** the touch detector sees the trajectory group and the three box columns of the proximity group (`box_dist`, `box_dist_2`, `ball_height_in_box`); the eleven pose columns (foot and head distances at the frame, over ±1 and ±2 frames and for the second player, `foot_approach`, `foot_depart`, `pose_usable`) are left out. The attribution ranker sees its groups box, size and motion, not pose. No pose table is read (`paths.pose` absent), so the chain runs without a pose model. The kick from the rest reads no pose and is unchanged. The trajectory-only diagnostic of B5 is not this ablation: it dropped the box columns too.
- **New feature groups**, membership only: `pose` and `box` are the two parts of `proximity`, and the table keeps its columns and their order, so every existing config gives what it gave. The attribution takes its groups from `attribution.feature_groups` (default all four).
- **Arms**, both run on one commit on one machine (the tables of October are not on this machine, and the tree models are bit-exact only on one machine): **with pose**, the `nb_*` chain as it is (`nb_touch_track`, `nb_touch_track_kick`, `nb_attr_track`; `nb_touch_gt`, `nb_attr_gt`); **without pose**, the `nb_nopose_*` configs, each its `nb_*` original with `paths.pose` removed, the feature groups set and the outputs moved (`tests/test_nb_chain_configs.py`). Upstream tables (camera motion, ball track from the cached B3 boxes, resting ball, lead-in motion, pipeline player boxes, poses) are rebuilt once with the unchanged configs and serve both arms.
- Scored as NB step B: ±5 frames, all 33 clips, the label bridge at IoU 0.5.

Pass rule, pipeline ball, after the whole chain (`nb_nopose_attr_track` against `nb_attr_track`): **pose leaves the product path** if the touch F1 without pose is at most **2 points** under the arm with pose and the share of right players at most **2 points** under it. Both hold or the rule is not met. Bounds set by the owner on 2026-11-23 (proposed against a run-to-run noise of 0.1 to 0.3 points of F1, NB step D4, and about 0.35 points of right player per touch).

What the outcomes mean, fixed beforehand:

- **Met:** the product chain takes the `nb_nopose_*` configs; the pose stage stays a research stage and the RTMPose weights leave the product path. The L1 pose checkbox of the Project 1 plan is ticked.
- **Not met:** pose is needed for the product. The next step is L1 option (b) (a pose model on COCO plus AI Challenger, whose terms are open too) or (d) (pose trained on owned data), its own decision.

Reported, not gated: the detector alone (F1 before the kick and the attribution); kick and first contact counts; the ground-truth ball with pipeline boxes; and whether the arm with pose reproduces NB step B (pipeline ball F1 73.3 and right player 78.8%, ground-truth ball 85.5 and 80.6%). A deviation is reported and does not stop the round: the rule compares the two arms of this run.

Expected, written before the run: the attribution loses nothing (the NB diagnostic "ranker without the pose features" gave 79.2% against 78.8% on the pipeline ball); the detector loses 0 to 3 points of F1, not known, since no earlier run dropped the pose columns alone. The applications (NC) are out of scope: pose reaches them only through the touches and their players, which the rule measures.

Compute: upstream 2 to 3 hours (player boxes about an hour, poses about 10 minutes per ball), each arm minutes per config.

- [x] Definitions and pass rule in this doc, bounds set by the owner (2026-11-23)
- [x] Feature groups `pose` and `box`, `attribution.feature_groups`, pose path optional, `nb_nopose_*` configs (2026-11-23)
- [x] Upstream rebuilt, both arms run and scored, numbers and the rule written back here (2026-11-23; rule not met on the touch F1)

Result (upstream rebuilt 19:56 to 21:15 on 2026-11-23 from the unchanged configs on `f4d12d6`, both arms run and scored 21:15 to 21:35 on commit `2e0e34c`, clean tree, M5 Pro, High Power; `outputs/eval/nb_*__2e0e34ccec51.parquet`, logs in `outputs/l1_pose_round/`; self-check perfect in every eval; nothing was changed after the run). ±5 frames, all 33 clips, after the whole chain unless marked otherwise.

| | Pipeline ball, with pose | without pose | change | Ground-truth ball, with pose | without pose | change |
|---|---|---|---|---|---|---|
| Detections | 409 | 397 | -12 | 401 | 390 | -11 |
| Precision | 72.6% | 69.8% | -2.9 | 85.0% | 82.1% | -3.0 |
| Recall | 76.0% | 70.8% | -5.1 | 87.2% | 81.8% | -5.4 |
| **F1** | **74.2** | **70.3** | **-3.9** | 86.1 | 81.9 | -4.2 |
| Detector alone, F1 (before kick and attribution) | 73.6 | 69.2 | -4.4 | 86.1 | 81.9 | -4.2 |
| **Right player** | **77.5% (220 of 284)** | **79.3% (207 of 261)** | **+1.8** | 78.8% (256 of 325) | 79.9% (243 of 304) | +1.2 |
| Right player: kick | 17 of 26 | 17 of 27 | | 20 of 30 | 20 of 30 | |
| Right player: first contact | 10 of 14 | 8 of 14 | | 11 of 26 | 11 of 24 | |
| Kick recall, corner / free kick | 12 of 17 / 16 of 16 | 13 of 17 / 16 of 16 | | | | |
| First contact recall | 51.6% | 51.6% | | 93.5% | 87.1% | |

| Rule, pipeline ball | With pose | Without pose | Change | Bound | |
|---|---|---|---|---|---|
| Touch F1 | 74.2 | 70.3 | -3.9 points | at most 2 under | no |
| Right player | 77.5% | 79.3% | +1.8 points | at most 2 under | yes |

**By the rule: not met, on the touch F1.** Without the pose features the chain finds touches 3.9 points of F1 worse on the pipeline ball (4.2 on the ground-truth ball); the bound was 2. As fixed beforehand: pose is needed for the product, and the RTMPose weights stay on the product path as a blocker. The next step is L1 option (b) or (d), its own decision.

- **The pose works in the detector, not in the attribution.** The detector alone loses 4.4 and 4.2 points of F1, precision and recall both, recall more (5.1 and 5.4 points). The ranker without its pose group names the player as often or more often (+1.8 and +1.2 points), as the NB diagnostic had shown (79.2% against 78.8%) and as the diagnostic line of this run repeats (`nb_attr_track`: 77.8% without the pose features against 77.5% with them). The share of right players without pose is over fewer touches (261 against 284 with a labelled player found), so it is not a gain in named touches (207 against 220).
- **What a replacement has to deliver**, read from the groups: foot and head positions of the two players nearest the ball, in their keypoint height, on the frames of a window. Not the full skeleton, not for every player, not for the attribution. That bounds option (b) or (d); it is a reading, not a decision.
- **Reproduction of NB step B:** not exact. Pipeline ball with pose F1 74.2 against 73.3 and right player 77.5% against 78.8% (409 against 417 detections); ground-truth ball 86.1 against 85.5 and 78.8% against 80.6%. The ball track and the label bridge are as in October (round 3 hit 72.9% and 70.3%; 333 of 373 labelled players with a pipeline box). Where the difference comes from was not looked into: the player boxes and the poses were made again on another machine, and the October tables are not there to compare (the pose statistics of October were taken on the ground-truth boxes, median keypoint to box height 0.93; on the pipeline boxes now 0.89, which is not the same measurement). The rule compares the two arms of this run on the same tables, so it does not depend on this.
- The attribution's own pass rule (the ranker at least 3 points over the nearest box) is not met by either arm, as in NB; it is not part of this round.

## L1 pose round 2: option (b) candidates against Body7 (2026-11-24)

**Status: definitions set by the owner on 2026-11-24 ("all proposals as written, go ahead").** Every value marked *(owner)* below was proposed by the assistant and confirmed unchanged by the owner the same day, before anything was built or run.

Why: the first L1 pose round was not met (touch F1 on the pipeline ball 74.2 with pose, 70.3 without; bound 2), so pose stays on the product path and the Body7 RTMPose weights stay a blocker. The owner chose L1 option (b) on 2026-11-24. The licence read of the same day (`docs/licensing.md`, Table 5) leaves two candidates that are not blocked: **MediaPipe BlazePose GHUM 3D** (verdict No) and **RF-DETR Keypoint Preview** (verdict UNVERIFIED, the COCO image risk the L1 detector carries too). This round asks whether either can take Body7's place in the touch chain without ground truth. Numbers are measured on SoccerNet frames and describe the research pipeline, not a product.

What the chain reads from a pose (Halpe26 indices, `src/bfcv/touch/pose.py`): heel (24, 25) and big toe (20, 21) for the foot segments, head top (17) and neck (18) for the head segment, and head, neck, mid hip (19), hip, knee, ankle and heel for the keypoint height that normalises every distance. Neither candidate gives the head top; RF-DETR gives no foot point below the ankle.

Definitions:

- **One pose table schema for every arm.** Each candidate runs behind `PoseEstimator` (`bfcv/interfaces.py`) in its own adapter and returns the 26 Halpe26 slots, filled by a fixed mapping. The pose table, the features, the classifier and the ranker are unchanged code. A slot no feature reads and no candidate gives (small toes 22, 23) takes the big toe's position with score 0.
- **Mapping, COCO 17 to Halpe26** (RF-DETR, and the diagnostic arm below): slots 0 to 16 are the same points in the same order. Neck (18) is the midpoint of the shoulders (5, 6), mid hip (19) the midpoint of the hips (11, 12), each scored the lower of its two sources. **Head (17) is the nose (0)** *(owner)*. **Heel and big toe of a foot are its ankle** (15 or 16) *(owner)*, so the foot segment shrinks to the ankle point and the leg chain of the height ends at the ankle. No offset is invented to reach the toe: any such factor would be a value with nothing to fix it on but the cohort.
- **Mapping, MediaPipe 33 to Halpe26:** nose 0 to 0; eyes 2, 5 to 1, 2; ears 7, 8 to 3, 4; shoulders 11, 12 to 5, 6; elbows 13, 14 to 7, 8; wrists 15, 16 to 9, 10; hips 23, 24 to 11, 12; knees 25, 26 to 13, 14; ankles 27, 28 to 15, 16; **heels 29, 30 to 24, 25; foot index 31, 32 (the toe tip) to big toe 20, 21**. Head, neck and mid hip as in the COCO mapping. The score of a point is MediaPipe's visibility. Left and right do not matter to the features: they take the nearer foot.
- **What the head and height mapping changes,** stated beforehand: nose to neck is shorter than head top to neck, so the keypoint height of the mapped arms is smaller and every normalised distance larger by a near constant factor. The touch classifier and the ranker are trained per arm (matches held out, as in NB), so a constant scale is learnt, not a bias.
- **MediaPipe input:** Pose Landmarker **heavy** *(owner)*, `num_poses` 1, image mode, CPU. One crop per posed player: a square around the box, side 1.25 times its longer edge (the card's 25 % margin), padded black where it leaves the frame. No person found in the crop: no pose for that player (as an unusable Body7 pose today).
- **RF-DETR input:** `RFDETRKeypointPreview` of rfdetr 1.12.1 (already in the group `rfdetr`), CPU. The model detects people itself and sees 576 px, so one crop per frame instead of per player: the smallest square holding the posed players' boxes with the same 25 % margin, **at least 576 px of the frame** *(owner)* so players keep their native scale (median posed box 107 px high), resized to 576. People from a detection score of **0.1** *(owner)* are matched to the posed boxes by IoU (Hungarian), **from IoU 0.5** *(owner, the label bridge's value)*; a box without a match gets no pose. Keypoint score: the model's `keypoint_confidence`.
- **`min_keypoint_score` stays 0.3** for every arm *(owner)*. Scores of the three models are not on one scale, but tuning the threshold per candidate on the cohort would choose a value on the data the rule judges. The share of usable poses per arm is reported instead.
- **Weights pinned, downloaded by hand:** the MediaPipe `.task` file from `storage.googleapis.com/mediapipe-models` and `rf-detr-keypoint-preview-xlarge.pth` from `repo.roboflow.com`, each by sha256 in the config, as the RF-DETR detector is (`RFDETR_WEIGHTS_DIR`). The code downloads nothing.
- **Arms**, all on one commit on one machine, upstream tables (camera motion, ball track, resting ball, lead-in motion, pipeline player boxes) reused from the first pose round:
  - **Body7**, the reference: the `nb_*` chain run again on the round's commit from its existing pose tables (minutes). Whether it reproduces the first round (74.2, 77.5 %) is reported.
  - **MediaPipe** (`nb_mppose_*`) and **RF-DETR** (`nb_rfkp_*`): new pose tables on both balls (`nb_*pose_track`, `nb_*pose_gt`), then the five downstream configs of the chain (`touch_track`, `touch_track_kick`, `attr_track`, `touch_gt`, `attr_gt`), each its `nb_*` original with the pose path and outputs moved and nothing else changed (tested as `nb_nopose_*` is).
  - **Diagnostic, not gated: Body7 reduced to COCO 17** (`nb_b7coco_*`) *(owner)*: the Body7 pose tables passed through the COCO 17 mapping above, no new inference. It separates the two causes a candidate can lose by: the missing points (this arm against Body7) and the model on small broadcast players (RF-DETR against this arm).
- Scored as NB step B and the first pose round: ±5 frames, all 33 clips, label bridge at IoU 0.5.

Pass rule, pipeline ball, after the whole chain (`nb_*_attr_track` of a candidate against `nb_attr_track` of the Body7 arm): **a candidate can replace Body7** if its touch F1 is at most **2 points** under the Body7 arm and its share of right players at most **2 points** under it *(owner; the bounds of the first pose round, against a run-to-run noise of 0.1 to 0.3 points of F1)*. Both hold or the candidate does not pass. **If both candidates pass, MediaPipe is taken** *(owner)*: its verdict is No, RF-DETR's UNVERIFIED, and the rule already says both are close enough to Body7.

What the outcomes mean, fixed beforehand:

- **A candidate passes:** the product chain takes its adapter and configs; the Body7 weights leave the product path; the L1 pose checkbox of the Project 1 plan is ticked with the candidate's licence verdict. With RF-DETR that verdict stays UNVERIFIED, as for the detector.
- **Neither passes:** option (d), pose trained on owned footage, needs that footage (A5) first. The diagnostic arm says what (d) has to label: if Body7 reduced to COCO 17 loses about as much as the candidates, the foot points carry the loss and heel and toe go into the labelling plan; if it stays near Body7, the loss is the model on small players, and fine-tuning RF-DETR Keypoint (configurable skeleton) on owned frames is the first thing to try. A reading fixed now, not a decision.

Reported, not gated: the detector alone (F1 before the kick and the attribution); kick and first contact counts; the ground-truth ball; per arm the share of posed players with a usable height and with at least one scored foot; pose time per ball.

Expected, written before the run: not known. BlazePose works outside its card (several people near each crop, small players), and the COCO 17 arms lose the foot points the features were designed on; RF-DETR sees players near the scale COCO trains on. A candidate between the arm without pose (70.3) and the bound (72.2 if Body7 repeats 74.2) helps the chain and still does not pass.

Dependencies, before any code: `mediapipe` goes into its own optional group with a licence row per new package in `docs/licensing.md`, in the same PR. The core pins (numpy 2.1.1, opencv-python 4.13.0.92, the contrib wheel overridden away) must stay; if `mediapipe` cannot be resolved next to them, its adapter runs in a separate environment that writes the pose table, as TVCalib runs beside the pipeline. RF-DETR needs nothing new.

Compute, not measured: Body7 posed about 33 000 players per ball in about 10 minutes. MediaPipe heavy per crop and RF-DETR per frame on CPU are timed on one clip before the run and reported here; if the RF-DETR arm needs more than a night on CPU, running it on MPS is an owner decision (not bit-exact across devices).

- [x] Definitions, mappings and pass rule set by the owner; values marked *(owner)* confirmed unchanged (2026-11-24)
- [x] `mediapipe` group: licence rows, resolution next to the core pins (or a separate environment) (2026-11-24: `mediapipe` 1.2.3 resolves next to the core pins in the group `mediapipe`; rows in `docs/licensing.md`, Tables 1 and 2)
- [x] Adapters behind `PoseEstimator`, the skeleton mappings, the reduced Body7 tables, the configs and their tests (fake models, no inference outside `slow`) (2026-11-24, `281dbe8`)
- [x] Timing on one clip per candidate, written here (2026-11-24)

Timing, 2026-11-24, commit `281dbe8`, M5 Pro, CPU: SNGS-066 on the track ball, 608 window frames, 1216 posed players, through `pose_clip` with the real adapters (not the measurement; no feature, touch or score was computed).

| | Model time | Per pose | Usable keypoint height | At least one foot scored | Any score above 0 |
|---|---|---|---|---|---|
| Body7 (`nb_pose_track`) | 10 s | 8 ms | 95.4% | 97.3% | 100% |
| MediaPipe (`nb_mppose_pose_track`) | 11 s | 9 ms | 18.4% | 18.3% | 24.0% |
| RF-DETR (`nb_rfkp_pose_track`) | 225 s | 185 ms | 51.3% | 95.0% | 95.7% |

Over the cohort (about 33 000 posed players per ball): MediaPipe about 5 minutes per ball, RF-DETR about 1.7 hours, so the RF-DETR arm runs on CPU as fixed. Two things seen before the run, neither a change to the definitions:

- **MediaPipe finds a person in a quarter of the crops.** Its first stage finds the person by the face on a 224 px input; a 107 px player is outside its card (an API probe on 300 random posed crops before the build: 108 found). As fixed, a crop without a person gives an unusable pose.
- **RF-DETR scores the hidden points low**, unlike RTMPose, which scores even the nose of a player seen from behind high (Body7 reduced to COCO 17 keeps a usable height for 97.4% of the players, its nose scored 0.3 or more for 99.3%). With the one floor of 0.3 the trunk of the height fails for about half the RF-DETR poses. The definitions foresaw scores on different scales and kept one floor rather than tuning it per model on the cohort; the shares are reported per arm.
- [x] Upstream pose tables built, all arms run and scored, numbers and the rule written back here (2026-11-24; RF-DETR passes, MediaPipe does not)

Result (pose tables 11:29 to 15:11 on 2026-11-24, on `281dbe8` for `nb_mppose_pose_track` and `44deaba` for the other five, which differ from `281dbe8` in this doc only; the Body7 reference and the three arms run and scored 15:11 to 15:55 on commit `df9bdd2`, clean tree, M5 Pro, CPU; `outputs/eval/nb_*__df9bdd228a4c.parquet`, logs in `outputs/l1_pose_round2/`; self-check perfect in every eval; nothing was changed after the run). ±5 frames, all 33 clips, after the whole chain unless marked otherwise. Numbers on SoccerNet frames, research pipeline, not a product.

| Pipeline ball | Body7 | MediaPipe | RF-DETR | Body7 as COCO 17 (diagnostic) |
|---|---|---|---|---|
| Detections | 409 | 369 | 397 | 392 |
| Precision | 72.6% | 73.4% | 72.0% | 73.7% |
| Recall | 76.0% | 69.3% | 73.1% | 73.9% |
| **F1** | **74.2** | **71.3** | **72.6** | **73.8** |
| Detector alone, F1 (before kick and attribution) | 73.6 | 70.4 | 71.7 | 73.0 |
| **Right player** | **77.5% (220 of 284)** | **79.5% (202 of 254)** | **78.3% (213 of 272)** | **78.5% (215 of 274)** |
| Right player: kick | 17 of 26 | 17 of 26 | 17 of 26 | 17 of 26 |
| Right player: first contact | 10 of 14 | 8 of 13 | 10 of 15 | 10 of 16 |
| Kick recall, corner / free kick | 12 of 17 / 16 of 16 | 12 of 17 / 16 of 16 | 12 of 17 / 16 of 16 | 12 of 17 / 16 of 16 |
| First contact recall | 51.6% | 51.6% | 51.6% | 61.3% |
| Usable keypoint height | 96.6% | 36.3% | 61.8% | 97.4% |
| At least one foot scored | 97.8% | 36.1% | 97.1% | 98.6% |
| Pose time per posed player | 8 ms (timing table) | 11 ms | 187 ms | none (no inference) |

| Ground-truth ball | Body7 | MediaPipe | RF-DETR | Body7 as COCO 17 |
|---|---|---|---|---|
| Detections | 401 | 411 | 398 | 402 |
| Precision | 85.0% | 81.0% | 81.9% | 83.6% |
| Recall | 87.2% | 85.2% | 83.4% | 85.9% |
| F1 | 86.1 | 83.0 | 82.6 | 84.7 |
| Right player | 78.8% (256 of 325) | 79.5% (252 of 317) | 79.6% (246 of 309) | 79.7% (255 of 320) |
| Right player: kick / first contact | 20 of 30 / 11 of 26 | 19 of 30 / 11 of 27 | 21 of 30 / 12 of 24 | 20 of 30 / 13 of 26 |
| Usable keypoint height | 96.5% | 37.2% | 61.2% | 97.1% |
| At least one foot scored | 97.7% | 37.0% | 97.0% | 98.5% |
| Pose time per posed player | 8 ms | 11 ms | 183 ms | none |

| Rule, pipeline ball, against Body7 | MediaPipe | RF-DETR | Bound |
|---|---|---|---|
| Touch F1 | 71.3, -2.9 points: no | 72.6, -1.6 points: yes | at most 2 under |
| Right player | 79.5%, +2.0 points: yes | 78.3%, +0.8 points: yes | at most 2 under |
| Candidate passes | **no** | **yes** | both |

**By the rule: RF-DETR Keypoint Preview can replace Body7; MediaPipe cannot** (touch F1 2.9 points under, bound 2). Only one candidate passes, so the tie rule does not apply. As fixed beforehand: the product chain takes the RF-DETR adapter (`bfcv/touch/pose_rfdetr.py`) and the `nb_rfkp_*` configs, the Body7 weights leave the product path, and the L1 pose item of the Project 1 plan is ticked with the verdict UNVERIFIED (COCO images, as for the detector).

- **Body7 reproduces the first pose round exactly:** 409 detections, F1 74.2, right player 220 of 284 (77.5%) on the pipeline ball; 86.1 and 256 of 325 (78.8%) on the ground-truth ball. Same pose tables, same machine, another commit.
- **RF-DETR passes, and it is not free.** It is 1.6 points of F1 under Body7, inside the bound but well over the run-to-run noise of 0.1 to 0.3 points; the loss is recall (73.1% against 76.0%), as in the first round. Its right-player share is over fewer touches (272 against 284 with a labelled player found), so it names 213 touches right against 220. On the ground-truth ball it loses 3.5 points of F1 (gated only on the pipeline ball). On CPU it costs 187 ms per posed player against 8 ms, about 1.7 hours per ball over the cohort.
- **MediaPipe loses on recall** (69.3% against 76.0%): it finds a person in about 37% of the crops, so most posed players have no usable pose. That is the card's scope (people near the camera), not a mapping problem: of the poses it does find, 95% keep the trunk of the height and 87% a full leg.
- **Where RF-DETR loses its height:** the head point alone. Over the cohort 37% of the matched RF-DETR poses have the nose under 0.3 (neck, hip and legs each scored 0.3 or more for about 97% of the poses, 2.3% of the boxes without a matched person). The timing note above ("about half") was one clip; over the cohort 61.8% of the RF-DETR poses keep a usable height.
- **The diagnostic arm,** read as fixed beforehand although a candidate passed: Body7 reduced to COCO 17 loses 0.4 points of F1 and 0.6 of the detector alone, so the missing foot and head points cost little; RF-DETR loses 1.2 points more than that arm, so most of its loss is the model on small broadcast players (or its low head scores at the one floor), not the skeleton. For option (d) later: fine-tuning RF-DETR Keypoint on owned frames is the first thing to try, heel and toe are not the priority.
- The NB attribution pass rule printed by each eval (ranker against the nearest box) is not part of this round.

## ND: the chain on the RF-DETR detector (drafted 2026-11-23, updated 2026-11-25)

**Status: done (2026-11-25). Step A, step B and the fourth arm run; E1 takes RF-DETR S2 for the players and the Soccana tiles for the ball, confirmed by the fourth arm.** ND measures with an expectation and no pass rule, as NB and NC did.

NB and NC took every label out of the chain's input, with the Soccana detector. L1 chose RF-DETR on 2026-11-23 (A6, Project 1 plan). ND runs the same chain with RF-DETR for the players and the ball and measures what changes. Pipeline ball only, as in NC.

What it can and cannot say: the RF-DETR weights of ND are A6's S2, fine-tuned on Soccana pseudo-labels, so they are **research only** (`docs/licensing.md`). ND measures what the RF-DETR detector does to the chain on SoccerNet frames, not product weights. Product weights need labels made on the footage in hand (owner decision of 2026-11-24, Project 1 plan). Numbers on SoccerNet frames describe the research pipeline, not a product.

Pose: ND keeps **Body7** (owner decision), so that only the detector changes against the reference. The product pose is RF-DETR Keypoint since L1 pose round 2 (above); E1 runs on it (`docs/archive/plans/product-e1-match-plan.md`).

Why now: the chain is limited by two things a detector changes.

- **Missing boxes.** NB lost about 10 points of right player against ground-truth boxes. In NB step A the toucher is covered in 89.3% of touches, the kick taker has no box at 9 of 31 kicks, and the first contact happens in the crowd.
- **The ball.** On the Body7 chain the touch F1 is 74.2 on the pipeline ball against 86.1 on the ground-truth ball (L1 pose round 2). In R2 set 1, S2 found 10 points more of the balls than S0 on the full frame (0.646 against 0.546), about level with the Soccana tiles (0.654) of today's ball cache.

Not in scope: new features, retuning the classifier or the ranker, changes to any application rule, the ground-truth ball variant, the goldens.

### Step A: one detection pass over the windows

- **Detector:** the one of `l1_rfdetr_medium_a6`, value for value: S2 weights pinned by sha256, 1120 px, its class map and its merge of a player and a goalkeeper box of one person.
- **Frames:** every frame of the label windows, padded by 5 frames as in NB.
- **One pass:** writes every box of every class from a score floor of 0.01 up, cached per clip under `outputs/nd_detections/parts/` with a card (weights sha256, resolution, device, threads, commit). Players and ball both read this cache, so the detector runs once over about 17,500 frames.
- **Players:** a `CachedDetector` behind the `Detector` protocol hands the cached boxes of a frame to the standalone `ByteTrackTracker`, unchanged, with the tracker settings of `l1_rfdetr_medium_a6`. It writes `outputs/nd_player_boxes/player_boxes.parquet` in `PLAYER_BOX_COLUMNS`. The `player_boxes` run kind builds an `UltralyticsTracker` only today (`cli._run_player_boxes`); it gets the cache as a second source, and Ultralytics stays the default.
  - Player threshold *(proposed)*: **0.25**, the same for `conf` and `track_activation_threshold`, as in set 2 of R2. In R2 the threshold picked by best F1 (0.74) bought precision with recall, and the chain needs the toucher's box more than a clean frame.
- **Ball:** the cached ball boxes are written in the format of the B3 ball box cache (`<clip_id>__<variant>.npz`, keys as read by `bfcv.touch.ball_boxes`), variant `rfdetr1120`, full frame, no tiles, under `outputs/` (the frozen copy in `data/cache/b3_ball_boxes/` is not touched). `nd_ball_track` is `b3_ball_track_stab` with `ball_boxes.dir` and `variant` changed and nothing else.
- **Device:** one clip timed on `cpu` and on `mps` first, the seconds per frame written here, then the owner picks. R2 took 37 minutes for S2 on 400 frames, tiles included; the full-frame cost alone is not on record. The goldens are not touched, so the run is not bound to bit reproducibility.

Scored by the evals that exist, unchanged:

- `bfcv eval nd_player_boxes`, the eval of NB step A: ground-truth boxes found, toucher covered, kick taker covered, identity over the window.
- `bfcv run nd_ball_track`, which scores the track as it writes it (the B3 ball track run has no separate eval), against `b3_ball_track_stab`'s numbers above.

Expectation, no rule: the toucher covered in 89.3% or more (NB step A); the kick taker without a box at fewer than 9 of 31 kicks; ball track frame coverage at least that of `b3_ball_track_stab`.

### Step B: the chain on the new inputs

Each ND config is its NB or NC original with the input tables moved, held by a config test as `tests/test_nb_chain_configs.py` holds the NB chain:

| Stage | Original | ND |
|---|---|---|
| Camera motion | `b3_camera_motion` | reused, no boxes in it |
| Ball track | `b3_ball_track_stab` | `nd_ball_track` |
| Pose (Body7) | `nb_pose_track` | `nd_pose_track` |
| Touch detector | `nb_touch_track` | `nd_touch_track` |
| Kick from the rest | `nb_touch_track_kick` | `nd_touch_track_kick` |
| Attribution | `nb_attr_track` | `nd_attr_track` |
| Teams over the window | `nc_window_teams` | `nd_window_teams` |
| Homographies | `nc_window_calib` | reused, no boxes in it |
| Applications | `nc_first_contact`, `nc_pass_reception`, `nc_pressure` | `nd_first_contact`, `nd_pass_reception`, `nd_pressure` |

The classifier and the ranker are trained out of fold on the ND features, as in NB. Scored as NB step B and NC3: ±5 frames, pipeline ball, all 33 clips.

**Reference, run again on ND's commit:** the `nb_*` and `nc_*` chain from its stored tables, as L1 pose round 2 did for Body7 (that run reproduced the first pose round exactly; NB step B itself was not reproduced exactly, 74.2 against 73.3). The numbers below are the last runs and are what the rerun should give.

Expectation, no rule:

| Line | Reference (Soccana, Body7) | ND, expected |
|---|---|---|
| Touch F1 | 74.2 (L1 pose round 2) | 74.2 or more |
| Right player | 77.5% (220 of 284) | 77.5% or more |
| Right player at the kick | 17 of 26 | more than 17 |
| Right player at the first contact | 10 of 14 | 10 or more |
| First contact found with the right player / side (NC3, L2) | 8 / 8 | 8 or more |
| Pass precision / recall (NC3, L2) | 21.5% / 33.0% | level or higher |

What follows, fixed beforehand:

- **Level or better:** the ND detector is the detector of E1 and of the demo's `pipeline` variant.
- **Worse:** the stage tables say where, and E1 takes RF-DETR only for the stage where it is better (players or ball).

Not covered by ND and flagged for the owner: E1 runs the ND detector with RF-DETR Keypoint pose, a combination no round measures. An optional third arm of step B, `nd_rfkp_*` with the pose of `nb_rfkp_*`, would measure it; its pose costs what the RF-DETR arm of L1 pose round 2 cost, about 23 times Body7's CPU time per posed player. **Added by the owner on 2026-11-25.**

Fixed before the step B run (2026-11-25):

- **Three arms and a 2 by 2, pipeline ball only, all on one commit:**

  | | Body7 | RF-DETR Keypoint |
  |---|---|---|
  | Soccana (reference) | `nb_*`, `nc_*` | `nb_rfkp_*` (touch chain only) |
  | RF-DETR S2 | `nd_*` | `nd_rfkp_*` |

  The reference runs again from its stored pose tables (`nb_pose_track`, `nb_rfkp_pose_track`); the ND arms pose the players of `nd_player_boxes` anew. The applications run for `nc_*`, `nd_*` and `nd_rfkp_*`; `nb_rfkp_*` has none, as in L1 pose round 2.
- **The third arm is reported, not gated.** It decides only whether E1 runs on that combination; it clears nothing for the product. Differences under about 0.5 points are read as noise (L1 pose round 2 measured 0.1 to 0.3 between two runs).
- **Resting ball:** the kick from the rest takes the resting ball of `l1_rfdetr_medium_a6` (the A2 ball stage on the RF-DETR detector, the same click fallback) in place of `a2_ball_fallback`'s. The two lie a median 0.07 m apart over the 33 clips, at most 1.44 m; 29 and 28 clips are found without a click.
- **The kick reads its box cache through `ball_track_config`,** so it points to `configs/nd_ball_track.yaml`; the frames of the ND ball cache equal those of the B3 cache on all 33 clips, so the lead-in camera motion (`b5_camera_motion_leadin`) is reused as it is.
- **The NC tables are gone** from `outputs/` (the folders are empty), so `nc_window_calib` (live TVCalib on the key frames, about an hour) and `nc_window_teams` run again as part of the reference. `nc_window_calib` has no boxes in it and serves all arms; whether it reproduces NC2's numbers is reported.
- Every ND config is its original with the paths moved and nothing else, held by `tests/test_nd_chain_configs.py` (the moves in `tests/nd_chain.py`).

### Tasks

- [x] `CachedDetector` and the detection pass (run kind and config `nd_detections`), with tests on `tests/fake_rfdetr.py` (2026-11-25: `bfcv/detection_cache.py`, run kind `detection_cache`, `tests/test_detection_cache.py`; the cache is read back at the live detector's threshold and merge and gives the live detector's boxes on the fake, whose boxes over a threshold do not depend on the threshold, as DETR's top-k)
- [x] `player_boxes` run kind reads the cache as a second source; Ultralytics stays the default, so `nb_player_boxes` gives what it gave (2026-11-25: `player_boxes.detections`, config `nd_player_boxes`; its tracker and merge are those of `l1_rfdetr_medium_a6`, held by a test, and the threshold 0.25 stays proposed)
- [x] Ball boxes from the cache in the B3 cache format, under `outputs/` (2026-11-25: written by the same run, from score 0.05, the B3 cache's floor; `nd_ball_track` differs from `b3_ball_track_stab` in the box directory, the variant and the output path only, held by a test)
- [x] Timing on one clip, `cpu` and `mps`, written here; device decided by the owner. Timed 2026-11-25 on `065a89a`, M5 Pro, 8 threads, SNGS-066 (613 frames, the median window): see below. **Owner, 2026-11-25: `cpu`** (reproducible on one machine at 8 threads, about 30 minutes more), and the player threshold **0.25** as proposed

Timing, 2026-11-25 (`nd_detections_timing_cpu`, `nd_detections_timing_mps`; cards in `outputs/nd_detections_timing_*/`):

| Device | Seconds per frame | 17,564 frames | Boxes from the floor |
|---|---|---|---|
| `cpu` | 0.39 | about 1.9 hours | 148,037 |
| `mps` | 0.28 | about 1.4 hours | 148,048 |

- **The cache gives the live detector's boxes on the real model.** On 10 frames of the CPU cache spread over the clip, read at the thresholds and merge of `l1_rfdetr_medium_a6`, players (205 boxes) and ball (9 boxes) are the live detector's exactly: the same boxes, classes and scores. So RF-DETR's boxes over a threshold do not depend on the threshold it is called with, as the design assumed (a scratch check, not a test: real inference stays out of the tests).
- **The devices agree to within float noise.** At the live thresholds the CPU cache has 12,291 player boxes and the MPS cache 12,290, the same count on 612 of 613 frames; every CPU box has an MPS box at IoU over 0.9, scores differ by a median of 1e-7 (largest 0.01). Ball: 485 boxes on both, the same count on every frame.
- Not bit-identical across devices; on CPU at a fixed thread count the run is reproducible on one machine, the rule of the research core (Project 1 plan, Step 0).
- [x] Step A run, both evals, numbers written here (2026-11-25; expectations: toucher met, kick taker and ball coverage not met)

Step A, run 2026-11-25 09:54 to 11:57 on `fd9cffc` (clean tree), CPU, 8 threads, M5 Pro. `nd_detections`: 33 clips, 17,465 frames, 0.37 s per frame, 3,555,159 boxes from the floor; the run stopped once with the session after 16 clips and was resumed on the same commit (the card names one commit, one device, one machine). Then `nd_player_boxes`, `nd_ball_track` and `bfcv eval nd_player_boxes` (`outputs/eval/nd_player_boxes__fd9cffc3ffa2.parquet`). NB step A was scored again on the same commit to rebuild its pairs table (`outputs/eval/nb_player_boxes__fd9cffc3ffa2.parquet`) and gives its numbers of 2026-10-13 exactly. Numbers on SoccerNet frames describe the research pipeline, not a product; the S2 weights are research only.

Player boxes, against NB step A (Soccana through the Ultralytics ByteTrack):

| | NB (Soccana) | ND (RF-DETR S2) |
|---|---|---|
| Ground-truth boxes found (IoU 0.5) | 91.0% | **92.0%** |
| Pipeline boxes right | 90.2% | **94.4%** |
| Pipeline boxes (ground truth 263,642) | 266,044 | 256,975 |
| Boxes without a track id | none | 15,232 (5.9%) |
| **Toucher covered, of 373** | 89.3% | **91.4%** (Corner 88.5%, free kick 95.9%) |
| Toucher covered at IoU 0.3 | 92.8% | 95.7% |
| **Kick taker without a box, of 31** | 9 | **10** |
| Player of the second touch without a box, of 28 | 8 | 8 |
| Later touches without a box, of 314 | 23 | **14** |
| Per ground-truth player: share on its main track, median and worst tenth | 0.56, 0.33 | **0.65, 0.39** |
| Per ground-truth player: pipeline tracks, median and 90th percentile | 7, 17 | **4, 7** |
| Per pipeline track: share on its main player, median and worst tenth | 1.00, 0.60 | 1.00, 0.59 |

Ball track, against `b3_ball_track_stab` (round 3 above; Soccana tiles), Corner and free kick:

| | `b3_ball_track_stab` | `nd_ball_track` |
|---|---|---|
| Frames tracked | 94.8%, 97.9% | **90.0%, 90.4%** |
| Hit | 72.9%, 70.3% | 72.5%, **75.4%** |
| Off the ball | 23.0%, 28.9% | **19.4%, 18.0%** |
| Median error | 4.1 px, 4.7 px | 4.0 px, 3.8 px |
| Hit, measured / bridged | 83.1% / 39.0%, 78.3% / 32.1% | 86.2% / 38.9%, 87.8% / 39.1% |
| Frames in lost runs over 5 | 5.1%, 2.1% | **9.8%, 9.5%** |
| Touches tracked before and after, ±5 | 97.4%, 97.5% | 93.1%, 95.6% |
| Same with hits only, ±5 | 71.7%, 69.6% | **73.0%, 81.0%** |

(1,206 tracklets, all stabilised, 416 static. The B3 pass rule, printed by the run, is not met for either action, as it was not for round 3; it is not ND's.)

Against the expectation written before the run:

- **Toucher covered: met,** 91.4% against 89.3%, and 95.7% at IoU 0.3. The gain is in the later touches (14 without a box against 23). Identity over the window holds much better: a ground-truth player is spread over a median of 4 tracks instead of 7.
- **Kick taker: not met,** 10 of 31 without a box against 9. Read from the cache afterwards (post hoc, nothing rerun): in 5 of the 10, all corners (SNGS-103, 125, 145, 154, 167), the detector finds the taker at a score of 0.34 to 0.79 but as a **referee**, and `nd_player_boxes` keeps the player class only; in two of them (145, 167) a player box of the same person was there and the merge kept the referee box, which scored higher. A person at the corner flag reads as an assistant referee to S2. In SNGS-075 the taker's box has no track id; in the other 4 the detector's best box over the taker scores under 0.25.
- **Ball track coverage: not met,** 90.0% and 90.4% of frames tracked against 94.8% and 97.9%, with twice the frames in long lost runs (most in SNGS-030, 071, 116 and 131). Where it tracks, it is on the ball more often: off the ball 19.4% and 18.0% against 23.0% and 28.9%, and the touches with a hit on both sides within ±5 rise to 73.0% and 81.0% from 71.7% and 69.6%. One detection per frame on the full frame finds a ball less often than the tiles did, and more of the balls it finds are right.

What it means for step B, a reading and not a decision: the chain gets more of the touchers and cleaner tracks, a cleaner ball where there is one, and loses on the kick, which the kick from the rest and the first contact are built on. The referee confusion at the corner flag is a class question, not a threshold one; why S2 makes it was not looked into. It is for the labels of the product detector, and step B runs as defined.
- [x] ND configs and their config test (2026-11-25: 15 configs, `nd_*` and `nd_rfkp_*`, `tests/test_nd_chain_configs.py`)
- [x] Reference rerun on ND's commit, step B run, evals, numbers written here next to the reference (2026-11-25; touch F1, right player and passes met, the kick and the first contact not)

Step B, run 2026-11-25 13:27 to 15:43 on `db34b84` (clean tree), CPU, M5 Pro: the reference (`nc_window_calib`, `nc_window_teams`, the `nb_*` and `nb_rfkp_*` touch chains from their stored pose tables), the poses of `nd_pose_track` and `nd_rfkp_pose_track` on `nd_player_boxes`, then every touch chain, every application and every eval on the same commit (`outputs/eval/*__db34b8422b72.parquet`, logs and `steps.log` in `outputs/nd_step_b/`). Self-check perfect in every eval that has one; nothing was changed after the run. Pipeline ball, ±5 frames, all 33 clips. Numbers on SoccerNet frames describe the research pipeline, not a product; the S2 weights are research only.

**The reference reproduces.** `nb_*` gives L1 pose round 2's Body7 numbers exactly (409 detections, F1 74.2, right player 220 of 284), and `nb_rfkp_*` its RF-DETR Keypoint numbers exactly (397, 72.6, 213 of 272). `nc_window_calib` gives NC2 to within a few centimetres, not bit for bit (table below). `nc_window_teams` does not reproduce NC1: two corners lose their teams (lift 0 in SNGS-140 and SNGS-199), where NC1 had none; its input `nb_player_boxes` was rebuilt on another machine on 2026-11-23 (L1 pose round), and the cause was not looked into. So the NC applications of this run are the reference, and October's are shown beside them.

The touch chain, the 2 by 2:

| Pipeline ball | Soccana, Body7 (reference) | Soccana, RF-DETR Keypoint | **RF-DETR S2, Body7 (ND)** | RF-DETR S2, RF-DETR Keypoint |
|---|---|---|---|---|
| Labelled players with a pipeline box, of 373 | 333 | 333 | 341 | 341 |
| Detections | 409 | 397 | 393 | 413 |
| Precision | 72.6% | 72.0% | 76.8% | 71.4% |
| Recall | 76.0% | 73.1% | 77.2% | 75.4% |
| **F1** | **74.2** | 72.6 | **77.0** | 73.4 |
| Detector alone, F1 (before kick and attribution) | 73.6 | 71.7 | 76.9 | 73.4 |
| **Right player** | **77.5% (220 of 284)** | 78.3% (213 of 272) | **83.0% (239 of 288)** | 82.6% (233 of 282) |
| Right player, nearest box (the ranker's input) | 75.7% | 77.2% | 79.5% | 80.9% |
| Right player: kick | 17 of 26 | 17 of 26 | 16 of 20 | 15 of 18 |
| Right player: first contact | 10 of 14 | 10 of 15 | 8 of 15 | 8 of 17 |
| Kick recall, corner / free kick | 12 of 17 / 16 of 16 | 12 of 17 / 16 of 16 | **6 of 17** / 16 of 16 | **4 of 17** / 16 of 16 |
| Kick from the rest, corners: picked / beyond bound / no candidate | 11 / 6 / 0 | 11 / 6 / 0 | **3 / 13 / 1** | 3 / 13 / 1 |
| First contact recall | 51.6% | 51.6% | 51.6% | 58.1% |

Teams and calibration over the windows (NC1 and NC2, rerun; `nd_window_teams` clusters the tracks of `nd_player_boxes` with the same assigner):

| | NC1/NC2, 2026-10-16 | `nc_*` rerun | `nd_window_teams` |
|---|---|---|---|
| Team purity, median / lowest clip | 0.924 / 0.789 | 0.921 / 0.534 | 0.901 / 0.823 |
| Clips with a lift under 0.1 | 0 | 2 (SNGS-140, 199) | 0 |
| Touching player with a paired box / right team | 333 / 90.4% | 333 / 85.9% | 341 / 88.0% |
| Kick taker with a paired box, right team | 20 of 22 | 19 of 22 | 21 of 21 |
| Calibration: median / p90 / over 5 m | 0.72 m / 1.73 m / 1.0% | 0.72 m / 1.73 m / 1.0% | (the same table) |
| Calibration: key frame median; largest clip median | 0.57 m; 0.93 m | 0.56 m; 0.99 m (both SNGS-167) | |

The applications (NC3 level L2, nothing from the labels in the input):

| | NC3 L2, 2026-10-16 | `nc_*` rerun (reference) | **`nd_*`** | `nd_rfkp_*` |
|---|---|---|---|---|
| Pass: found | 144 | 149 | 126 | 132 |
| Pass: both frames matched / both players right | 36 / 31 | 38 / 30 | 40 / 34 | 37 / 30 |
| **Pass: precision / recall** | 21.5% / 33.0% | 20.1% / 31.9% | **27.0% / 36.2%** | 22.7% / 31.9% |
| Pass: spot error of the right ones, median (over 5 m) | 1.06 m (1) | 1.22 m (1) | 1.02 m (2) | 1.02 m (2) |
| First contact: picked, of 27 with a reference | 25 | 24 | 21 | 23 |
| First contact: kick / first contact within 5 frames | 17 / 10 | 16 / 9 | **8 / 6** | 8 / 6 |
| **First contact: found with the right player / side** | 8 / 8 | 8 / 8 | **4 / 3** | 3 / 5 |
| First contact: side right on any frame | 15 of 25 | 16 of 24 | 9 of 21 | 12 of 23 |
| Pressure: right passes compared, same nearest opponent | 26, 23 | 25, 20 | 28, 20 | 24, 16 |
| Pressure: distance / closing speed difference, median | 0.40 m / 0.86 m/s | 0.28 m / 0.86 m/s | 0.42 m / 1.42 m/s | 0.44 m / 2.02 m/s |

Against the expectation written before the run (ND against the reference of this run):

| Line | Reference | ND | Expected | |
|---|---|---|---|---|
| Touch F1 | 74.2 | 77.0 | 74.2 or more | met |
| Right player | 77.5% (220 of 284) | 83.0% (239 of 288) | 77.5% or more | met |
| Right player at the kick | 17 of 26 | 16 of 20 | more than 17 | not met |
| Right player at the first contact | 10 of 14 | 8 of 15 | 10 or more | not met |
| First contact found with the right player / side | 8 / 8 | 4 / 3 | 8 or more | not met |
| Pass precision / recall | 20.1% / 31.9% | 27.0% / 36.2% | level or higher | met |

- **The chain gains everywhere but the kick.** Touch F1 +2.8 points, all of it in the detector (76.9 alone against 73.6), precision more than recall; the right player +5.5 points over more touches (239 named right against 220), and the nearest box is already 3.8 points better, so most of it is the boxes. The pass list is shorter and more of it is real (precision +6.9, recall +4.3 points). The free kicks lose nothing.
- **The corner kick is lost on the ball.** The kick from the rest picks a resting ball in 3 of 17 corners against 11: in 13 the nearest ball tracklet at rest lies far from the seed (median 33 ball diameters against 1.8 on the Soccana tiles), one has no candidate. The seed is the resting ball of `l1_rfdetr_medium_a6`, at most 1.44 m from the reference's, so it is not the seed: the full-frame RF-DETR ball track has no ball resting at the corner flag, which the tiles had. Why the detector misses it there was not looked into; step A's lower frame coverage points the same way. The taker read as a referee (step A) costs the kick's player on top. The first contact follows the kick: it is the second touch, so in corners it goes with it (1 of 12 picked corners with the kick within 5 frames).
- **Third arm, reported:** RF-DETR Keypoint on the RF-DETR boxes costs 3.6 points of F1 against Body7 on the same boxes (1.6 on the Soccana boxes), recall and precision both; the right player is level (82.6% against 83.0%, -0.4 points, under the 0.5 read as noise). Against the Soccana and Body7 reference it is 0.8 points of F1 under and 5.1 points of right player over.
- Printed by the evals and not part of ND: the kick stage's own pass rule is not met for `nd_*` and `nd_rfkp_*` (corner kicks), and the NB attribution rule (ranker 3 points over the nearest box) is met by `nd_attr_track` alone (83.0% against 82.5%).

**What follows, by the rule fixed beforehand.** ND is not level or better on every line, so the second outcome applies: the stage tables say where, and E1 takes RF-DETR for the stage where it is better. The players are better (step A: toucher covered, identity; step B: right player, passes); the ball is worse where the kick needs it (step A: frame coverage; step B: the corner kick). So **E1's detector is RF-DETR S2 for the players and the Soccana tiles for the ball** (B3 ball box cache), on RF-DETR Keypoint pose as planned: the third arm shows that pose runs on the RF-DETR boxes at about the reference's level. That combination, RF-DETR players with the Soccana ball, has not been run; how much of the F1 gain it keeps is not known, since step B changed both inputs at once. The owner added a fourth arm to measure it (below): met, the combination stands. Both detectors are research only, as E1 is.
- [x] README Limits: add the ND numbers next to NB and NC (2026-11-25)

### Fourth arm: RF-DETR players with the Soccana ball (added by the owner, 2026-11-25)

Step B changed the players and the ball at once, so it does not say how much of the gain the combination named for E1 keeps. The fourth arm measures it. Written before the run.

- **Configs:** `ndt_*` (Body7) and `ndt_rfkp_*` (RF-DETR Keypoint, owner 2026-11-25), each its `nd_*` or `nd_rfkp_*` config with `nd_ball_track` moved back to `b3_ball_track_stab` (the ball track, and the box cache the kick reads through `ball_track_config`) and its own outputs, nothing else. They are held by `tests/test_nd_chain_configs.py` (moves in `tests/nd_chain.py`, `FOURTH`).
- **Kept from ND:** the players of `nd_player_boxes`, the teams of `nd_window_teams`, the resting ball of `l1_rfdetr_medium_a6` and the homographies of `nc_window_calib`. The reference read the same `b3_ball_track_stab` table in step B.
- **Run again:** the poses, since they pose the two players nearest the ball (`nearest_k: 2`), so they follow the ball track. Body7 takes minutes and RF-DETR Keypoint about 1.7 hours. Then touch, kick and attribution, the three applications, and every eval, on one commit.
- Scored as step B: pipeline ball, ±5 frames, all 33 clips, on the same six expectation lines, next to the reference, `nd_*` and `nd_rfkp_*` of step B.

What follows for E1, fixed by the owner on 2026-11-25, read on the Body7 arm (`ndt_*`, the same pose as the reference and as `nd_*`):

- **E1 keeps RF-DETR players with the Soccana ball** if `ndt_*` holds the lines ND met: touch F1 74.2 or more, right player 77.5% or more, and pass precision and recall at or above the reference (20.1% and 31.9%). It must also find more corner kicks than ND (more than 6 of 17).
- **Otherwise E1 takes RF-DETR for both,** as `nd_*`, and the corner kick stays a known gap.
- `ndt_rfkp_*` is reported against `nd_rfkp_*`, as the third arm was, and is not gated.

- [x] Fourth arm: configs and test, run, evals, numbers and the outcome for E1 written here (2026-11-25; rule met, E1 keeps RF-DETR players with the Soccana ball)

Result, run 2026-11-25 16:21 to 18:13 on `a403f43` (clean tree), CPU, M5 Pro, both arms side by side (`outputs/eval/ndt_*__a403f431e194.parquet`, logs and `steps.log` in `outputs/nd_fourth/`). Self-check perfect in every eval; nothing was changed after the run. The eval of `ndt_pressure` first ran while the working tree was checked out to `main` for a minute and was stamped `daf278d`. It was run again on `a403f43`, which is the one reported; the code is the same. Pipeline ball, ±5 frames, all 33 clips; reference, `nd_*` and `nd_rfkp_*` from step B. Numbers on SoccerNet frames, research pipeline, not a product.

| Pipeline ball | Reference | `nd_*` | **`ndt_*`** | `nd_rfkp_*` | `ndt_rfkp_*` |
|---|---|---|---|---|---|
| Players / ball | Soccana / Soccana tiles | RF-DETR / RF-DETR | **RF-DETR / Soccana tiles** | RF-DETR / RF-DETR | RF-DETR / Soccana tiles |
| Pose | Body7 | Body7 | Body7 | RF-DETR Keypoint | RF-DETR Keypoint |
| Detections | 409 | 393 | 386 | 413 | 375 |
| Precision / recall | 72.6% / 76.0% | 76.8% / 77.2% | 74.9% / 73.9% | 71.4% / 75.4% | 73.9% / 70.8% |
| **F1** | 74.2 | 77.0 | **74.4** | 73.4 | 72.3 |
| Detector alone, F1 | 73.6 | 76.9 | 73.4 | 73.4 | 71.5 |
| **Right player** | 77.5% (220 of 284) | 83.0% (239 of 288) | **82.2% (227 of 276)** | 82.6% (233 of 282) | 81.0% (213 of 263) |
| Right player, nearest box | 75.7% | 79.5% | 77.9% | 80.9% | 79.5% |
| Right player: kick / first contact | 17 of 26 / 10 of 14 | 16 of 20 / 8 of 15 | 16 of 26 / 7 of 13 | 15 of 18 / 8 of 17 | 16 of 26 / 6 of 13 |
| **Kick recall, corner** / free kick | 12 of 17 / 16 of 16 | 6 of 17 / 16 of 16 | **12 of 17** / 16 of 16 | 4 of 17 / 16 of 16 | 12 of 17 / 16 of 16 |
| First contact recall | 51.6% | 51.6% | 48.4% | 58.1% | 45.2% |
| **Pass precision / recall** | 20.1% / 31.9% | 27.0% / 36.2% | **26.4% / 36.2%** | 22.7% / 31.9% | 22.0% / 28.7% |
| Pass: found, both players right | 149, 30 | 126, 34 | 129, 34 | 132, 30 | 123, 27 |
| Pass: spot error of the right ones, median | 1.22 m | 1.02 m | 1.14 m | 1.02 m | 1.09 m |
| First contact: picked; kick / first contact within 5 frames | 24; 16 / 9 | 21; 8 / 6 | 25; 18 / 9 | 23; 8 / 6 | 26; 20 / 9 |
| First contact: right player / side | 8 / 8 | 4 / 3 | 6 / 6 | 3 / 5 | 5 / 5 |
| Pressure: compared, same nearest opponent | 25, 20 | 28, 20 | 28, 21 | 24, 16 | 22, 16 |

| Rule, `ndt_*` | Value | Bound | |
|---|---|---|---|
| Touch F1 | 74.4 | 74.2 or more | yes |
| Right player | 82.2% | 77.5% or more | yes |
| Pass precision / recall | 26.4% / 36.2% | 20.1% / 31.9% or more | yes |
| Corner kicks found | 12 of 17 | more than 6 | yes |

**By the rule: met. E1 keeps RF-DETR S2 for the players and the Soccana tiles for the ball,** on RF-DETR Keypoint pose.

- **The two detectors give different things.** The RF-DETR players give the right player (+4.7 points against the reference, through the nearest box already) and the cleaner pass list (precision +6.3 points). The Soccana tiles give back the corner kick (12 of 17, as the reference). The F1 gain of ND came from the RF-DETR ball: with the tiles the F1 falls from 77.0 to 74.4, the reference's level. So a full-frame ball detector that finds the ball resting at the corner flag would keep both; that is a question for the product detector's labels, not for E1.
- **The F1 passes by 0.2 points,** under the 0.5 read as noise between runs. The rule has no noise margin and is met as written; read it as "level with the reference", not as a gain.
- **First contact** stays under the reference (6 right of 25 picked against 8 of 24), with the kick found as often (18 against 16 within 5 frames). It was not part of the rule.
- **E1's own combination, `ndt_rfkp_*`, reported:** F1 72.3 and right player 81.0%, pass recall 28.7% under the reference's 31.9%. RF-DETR Keypoint costs 2.1 points of F1 against Body7 on these inputs (1.6 on the Soccana boxes, 3.6 on the RF-DETR boxes with the RF-DETR ball). The corner kicks are found as in the Body7 arm (12 of 17). This is what E1 can expect on SoccerNet frames, research pipeline.

Done when: the ND numbers stand next to the reference in this doc, and the detector of E1 is named.

## Milestones

- [x] **P2-M1:** B1 to B3, first measured numbers. Reached 2026-10-06 (end of B3)
- [x] **P2-M2:** B4, depth comparison. Reached 2026-10-06: measured, premise does not hold on either ball, depth not built into the ranker (the B4 compare checkbox stays open for the user to close)
- [x] **P2-M3:** Applications and demo; B5 and B6 only if needed. Reached 2026-10-09: first contact, pass reception (pass rule not met on precision), pressure at receipt, Streamlit demo; B5 built, B6 not needed
