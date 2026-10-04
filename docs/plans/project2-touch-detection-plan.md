# Project 2: Ball-Touch Detection

Detect the frame a player touches the ball and attribute it to player and body part. Lives in the same repo as Project 1 (`src/<pkg>/touch/`) and reuses its ball tracker, velocity and eval command. Differentiator: measured accuracy, not a clip reel.

## Start condition

Project 1 at M2 (ball tracker with velocity and acceleration stable).

## Constraints

- Same rules as Project 1.
- Pose and depth models must be permissively licensed (rtmlib/RTMPose, Depth Anything V2 Small, both Apache 2.0).

## Eval additions

| Question | Metric |
|---|---|
| Does it find the touch? | Precision and recall at ±2 and ±5 frames |
| Does it pick the right player? | Attribution accuracy |
| Is the error from contact logic or tracking? | Same run on GT positions vs pipeline positions |

## B1: Labels

- [x] Annotate touch frame, player ID and body part on the 33 GSR clips with a simple clip annotator
- [ ] Request SoccerNet Ball Action Spotting labels for comparison with published results (optional, later)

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

- 4 clips, a small and a typical ball per action: corners SNGS-050 (ball 9 px wide) and SNGS-086 (15 px), direct free kicks SNGS-042 (11 px) and SNGS-093 (15 px). 1,889 window frames, 47 touches. SNGS-042 has the shortest window of the cohort (44 frames, 1 touch), so the free-kick numbers are in effect SNGS-093.
- Two variants on all four clips, settings from `a2_ball_fallback`: `full1280` (full frame, imgsz 1280) and `tiles2x` (640 px tiles upscaled 2x, 8 tiles). No corner gate and no pitch gate: after the kick the ball leaves the corner and a ball in flight projects wrongly. CPU.
- Ground truth: the raw GSR labels carry ball boxes (`category_id` 4, `bbox_image`) far past frame 31. In frames 150 and later 93% of corner frames and 91% of free-kick frames of the 33 clips have one (weakest clips SNGS-156 54%, 131 61%, 075 67%, 199 72%). `gt_ball_positions.parquet` (frames 1 to 31, metres) is not used.
- A box is a hit if its centre is within one ball diameter (`max(w, h)` of the ground-truth box) of the ground-truth centre. Top hit: the best-scored box of the frame is a hit. Any hit: some box of the frame is.
- Detection also ran 5 frames beyond each window edge, so the kick at the window start can have a box before it. Window numbers count window frames only.

Result at score >= 0.25, window frames pooled per action:

| Variant | Action | Frames with a box | Top hit | Any hit | Only wrong boxes | Median error of the top box | Frames in gaps > 5 |
|---|---|---|---|---|---|---|---|
| `full1280` | Corner | 60.4% | 53.7% | 54.2% | 6.6% | 3.0 px | 30.2% |
| `full1280` | Direct free-kick | 71.7% | 67.4% | 67.4% | 4.3% | 1.8 px | 21.4% |
| `tiles2x` | Corner | 88.4% | 70.2% | 72.4% | 16.5% | 3.4 px | 3.8% |
| `tiles2x` | Direct free-kick | 89.7% | 72.3% | 75.9% | 13.8% | 2.3 px | 4.3% |

Around the touch frames (37 corner touches, 10 free-kick touches), score >= 0.25:

| Variant | Action | Frames with a box, ±2 | ±5 | Touches with a box before and after, ±2 | ±5 | Same with hits only, ±2 | ±5 |
|---|---|---|---|---|---|---|---|
| `full1280` | Corner | 35.7% | 46.4% | 37.8% | 67.6% | 24.3% | 54.1% |
| `full1280` | Direct free-kick | 48.0% | 56.1% | 50.0% | 90.0% | 30.0% | 70.0% |
| `tiles2x` | Corner | 80.5% | 82.8% | 81.1% | 97.3% | 54.1% | 73.0% |
| `tiles2x` | Direct free-kick | 92.0% | 92.5% | 90.0% | 90.0% | 70.0% | 80.0% |

- Per clip, `tiles2x` top hit: SNGS-050 60.9%, 086 79.4%, 042 56.8% (44 frames), 093 73.4%.
- Score >= 0.15 adds 2 to 5 points of boxes and 1 to 2 points of top hits on `tiles2x`, so the threshold is not the lever.
- Tiles help free kicks as much as corners once the ball is in play: `full1280` leaves 21 to 30% of the window in gaps longer than the Kalman `max_gap` of 5, `tiles2x` about 4%.
- Tiles also add wrong boxes: 14 to 17% of frames have only wrong boxes (4 to 7% on `full1280`). Any hit is only 2 to 4 points above top hit, so picking a better box per frame gains little; in about a quarter of the frames no box is on the ball.
- Coverage is thinner at the touch than in the window on `full1280` (36 to 48% of frames within ±2), and with hits only, both sides of the touch within ±2 are covered for 54% (corners) and 70% (free kicks) of touches on `tiles2x`. This bounds touch timing at ±2 before any contact logic.
- Runtime on CPU: `full1280` 0.079 s per frame, `tiles2x` 1.518 s per frame (19x; each tile is a square 1280 input, the full frame is 1280 x 736), frame loading 0.10 to 0.11 s. All 17,234 window frames: `full1280` 0.88 h, `tiles2x` 7.80 h (corners 4.55 h, free kicks 3.25 h).

Decision rule, fixed before the run (score >= 0.25, better variant per action):

- B2 first if the top hit rate is >= 70% in both actions and >= 80% of touches have a box before and after within ±5. Otherwise the ball tracker first.
- A run on all 33 clips only if the two clips of an action are more than 20 points apart and the projected runtime is under about 3 h.

Outcome by the rule: B2 first, no full run. `tiles2x` gives 70.2% and 72.3% top hit and 97.3% and 90.0% of touches with a box on both sides; the clips of an action are 18.5 (corners) and 16.6 (free kicks) points apart and the full `tiles2x` run would take 7.8 h. The pass is narrow: corners clear the 70% line by 0.2 points on two clips, and counting hits only, corners have 73.0% of touches covered on both sides. Consequences for B3: the ball pass over the windows runs on tiles for both actions (about 8 h once, raw boxes cached), and the tracker has to reject wrong boxes and bridge the frames without a hit.

Decided 2026-10-04: B2 is next. The tile pass over all 33 windows is still to run once before B3 starts (same measurement, about 8 h on CPU); its 33-clip numbers then replace the 4-clip numbers here.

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
- Licence: rtmlib is Apache 2.0, ONNX Runtime MIT. The weights are trained on AI Challenger, MS COCO, CrowdPose, MPII, sub-JHMDB, Halpe and PoseTrack18 (https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose); the terms of these datasets are not checked yet, so the weights count as unclear for commercial use.

## B3: Rule-based contact v1

- [ ] Foot-to-ball distance normalised by player height (image)
- [ ] Ground-plane distance via homography
- [ ] Ball trajectory change (direction and speed) from the Project 1 ball tracker
- [ ] Touch = peak of trajectory change while a foot is within threshold; attribute to nearest player and foot
- [ ] First numbers through eval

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

- [ ] Compare: rules only / + size ratio / + Depth Anything. Keep only what improves eval

## B5: Learned classifier (only if rules plateau)

- [ ] LightGBM on windowed rule features
- [ ] Small temporal model (1D CNN or GRU) if LightGBM plateaus

## B6: Body part

- [ ] Foot / head / other from keypoint proximity

## Applications

- [ ] First contact at corners and free kicks: who wins it, where, with what Pitch Control
- [ ] Pitch Control at pass reception
- [ ] Pressure at receipt: nearest opponent distance and closing speed
- [ ] Streamlit demo with pitch-view output

## Milestones

- **P2-M1:** B1 to B3, first measured numbers
- **P2-M2:** B4, depth comparison
- **P2-M3:** Applications and demo; B5 and B6 only if needed
