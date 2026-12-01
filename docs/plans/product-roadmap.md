# Product roadmap

The one plan of this repo since 2026-12-01. It holds the product, the scorecard every change is judged on, and the backlog in order. Earlier plans are in `docs/archive/plans/` (read-only record).

## The product

**OpticalPitch: set-piece reports for clubs that film with a camera that sees the whole pitch** (fixed or panoramic). For video analysts and coaches in academies, women's football and the lower leagues.

- **In:** one match video; the venue's calibration (pitch marks clicked once per camera position); the kick times of the set pieces (from the analyst or an event file).
- **Out, per corner and free kick:** the clip; a top view at the kick and over the following seconds; box control (who reaches which space in the box first); box shape (attackers and defenders in the box and six-yard box, height of the defensive line, marking); teams and goalkeepers checked by an analyst in about 15 s per set piece.
- **The pilot report:** one match, a PDF and the clips.
- **Not the product now:** broadcast footage (no footage the product may be trained on; planned), touches, first contact and passes (frozen research line), automatic set-piece detection (planned).

## Owner decisions of 2026-12-01

The owner asked for a product repo, not a research repo ("Es soll kein Forschungsrepo sein sondern ein produktreifes und nützliches Repo, womit man Fußballklubs und Analysten ihre Arbeit erleichtert"), and chose, from options the assistant laid out:

1. **The research line is frozen and archived.** The SoccerNet broadcast pipeline (P1, A1 to A6, H1), touch detection (P2, B1 to B6, NB to ND), E1 and thesis parity stay in the code and run, at tag `research-freeze-2026-12-01` exactly as measured. Their plans are in `docs/archive/plans/`; their rules (goldens must hold, plan mode for ported stages, pinned core dependencies) no longer bind product work.
2. **A fixed scorecard replaces measuring rounds** (below). The owner sets the targets once; a change is taken when it improves the scorecard and makes nothing worse. No approval per change.
3. **Two licence points are accepted as residual risk:** the COCO pretraining under Apache-licensed weights (RF-DETR, and T2 fine-tuned from it), and the unstated consent scope of the SoccerTrack v2 players. Free pilots may use them; a legal review comes before the first paid contract; panorama video showing players stays out of public material.

What stays, because it decides whether the product can be sold at all: nothing trained on SoccerNet or under AGPL in the product path; customer footage only under a written agreement, training on it only with separate consent; no SoccerNet material in anything public (`docs/licensing.md`).

## Where the chain stands

On SoccerTrack v2 (CC BY 4.0, ten university matches, one fixed fisheye panorama per match). Numbers against the dataset's own annotations (GSR positions and teams, MOT boxes), which carry their own error (0.8 to 2.5 m in places).

| Stage | Built | Last number | Gap |
|---|---|---|---|
| Set-piece windows | from event files (`panorama_demo`); `bfcv.match` for a times CSV (E1, broadcast) | | no analyst kick-time input for a fixed-camera match (B5) |
| Detection | T2: RF-DETR Medium fine-tuned on 500 SoccerTrack v2 frames, 1080 px tiles | players 0.98 (val), 0.97 (test); goalkeeper class 0.71 on test | goalkeepers come from the analyst check |
| Tracking | ByteTrack (`trackers`, Apache) | tracks fragment in the crowded box | B2 |
| Calibration | fisheye camera fitted on the owner's clicked marks, per match | median 0.80 m over the pitch; 1 to 4 m at goal marks and penalty spots | B1 |
| Teams | pre-labels (kit colour, goalkeeper by a learned feature) checked by an analyst (`bfcv teams`) | 13 to 15 s per set piece; field purity 0.96 against GSR; goalkeeper team 1.00 | |
| Players located at set pieces | detection plus calibration | about a fifth of GSR's players have no own position within 3 m (val, 9b) | B1, B2 |
| Ball | T2 ball class | recall 0.50 | B4 |
| Box control and shape | own model (`pitch_control`, `soccertrack_demo.kick_shape`) | on GSR positions; on own positions not yet scored | scorecard (B0) |
| Report | D1 pages, the website still | | pilot report generator (B5) |

## The scorecard

**Data.** SoccerTrack v2, the dataset's split: train 117092, 117093, 118575, 118576, 118577, 128058, 132877 (fitting); val 118578 (choosing); test 128057, 132831 (read once per release, never to choose). **Unit:** the set-piece windows of a match (kick and the 10 s after it; free kicks from the 12-class events, corners where the 8-class file has them).

| | Metric | Proposed target |
|---|---|---|
| S1 | Person recall at set-piece frames (IoU 0.5 against MOT boxes) | at least 0.95 |
| S2 | GSR players in the attacked box at the kick with an own position within 2 m | at least 0.90 |
| S3 | Median position error of matched players in the attacked box | at most 1.0 m |
| S4 | Own tracks per GSR player over a set-piece window (1.0 is perfect) | at most 1.3 |
| S5 | Field purity of the checked teams; analyst seconds per set piece | at least 0.97; at most 20 s |
| S6 | Ball at the kick within 2 m of the reference | at least 0.90 |
| S7 | Set pieces with the box counts exact; with marking within one | at least 0.70; at least 0.80 |
| S8 | Box control, mean absolute difference to the control from GSR's positions and teams | at most 0.05 |

The targets are the assistant's proposal; the owner sets them once, and then they hold until the owner changes them.

**The reference (owner, 2026-12-01: "Referenz wie vorgeschlagen").** B2 showed that GSR's positions sit about 1.2 to 1.6 m off the chain's in a consistent direction (median signed offsets per zone, val 118578), as step 4 found GSR about 2.5 m off the picture in the middle. Against GSR, a 2 m radius measures GSR's offset as much as the chain. Decided: S2 and S3 against the owner's clicked marks and points clicked along the lines (calibration) and, where a hand-labelled MOT clip covers set pieces, S1 and S4 in the image against the MOT boxes; GSR stays the reference for teams (S5) and box counts (S7) only, with a radius of 3 m.

**The rule.** A change is taken when, on val, at least one metric gets better and none gets worse by more than 0.01 (rates, control) or 0.1 m (distances). The test matches are read for a release, and the numbers go into the log below. Results tables stay as they are (`outputs/eval/<config>__<commit>.parquet`). Every number on SoccerTrack v2 describes university matches from one camera type; say so when a number leaves this repo.

## Backlog, in order

- [ ] **B1. Calibration in the box.** First result 2026-12-01 in the log: not taken; the next step needs an independent reference in the box.
- [x] **B2. Offline tracklet association at set pieces.** Built and taken 2026-12-01 (log): a small gain; tracking is not the main gap, positions are.
- [x] **B3. Pre-labelling with SAM 2.** Tried 2026-12-01 and dropped in this form (log): too slow on the panorama and it loses players in the crowd. Labels keep coming from T2 seeds, with B2's linking for tracks.
- [ ] **B0. Scorecard command.** `bfcv scorecard <config>`: S1 to S8 for one match from the chain's outputs, one table. Until it stands, each item reports the metrics it moves.
- [x] **B5. The pilot report, end to end.** Version 1 built 2026-12-01 (log): kick times and clicked marks in, the analyst's check, a PDF and a clip per set piece out. Box control over the seconds after the kick added the same day (log); a match with corners checked (132877, log): zoom in the team check, duplicate filter capped at 10 field players, the after-kick curve for free kicks only. Next: more marks per venue, a marks-click tool without a dataset config, the check opening zoomed on the box at corners.
- [ ] **B7. Tracking through the crowd at corners.** At corners most tracks break within 1 to 3 s and B2's linking does not rejoin them, so the after-kick curve is off GSR's at 2 of 4 corners of 132877 (log). Candidates: a re-identification feature from the team CNN for linking, tracking at the full 25 fps in the box. Measured as S4 in the box and the curve against GSR's at corners. Until then the curve stays on free kicks.
- [ ] **B4. Ball.** A heatmap tracker over several frames after WASB (MIT, BMVC 2023) or TrackNetV3 (MIT), trained on SoccerTrack v2's ball positions. S6.
- [ ] **B6. Demand check** (owner): about eight conversations (academies, women's football, lower leagues), the LinkedIn post as the opener. Result per conversation into the log, no names.

Later, each needing its own owner decision: broadcast footage (needs footage the product may train on), touches on own labels, automatic set-piece detection.

## Log

- 2026-12-01: reorientation (decisions above). Research line frozen at `research-freeze-2026-12-01`. The website still of D1 corner 03 built.
- 2026-12-01, B1 (`st2_calib_marks`, commit 50918e3, `outputs/eval/st2_calib_marks__50918e369aee.parquet`): the `marks` arm fits the fisheye camera on every mark in hand (65 dataset keypoints and the owner's 19 clicked marks) from another match's calibration, as at a new venue, then a spline smoothed at 1000 (chosen on the train matches). What it shows:
  - **A new venue can be calibrated from marks alone:** the fit lands in the same place whichever camera it starts from (checked with the match's own and another match's calibration as start).
  - **At the held-out clicked marks in the box it is better:** val 118578 median 0.86 m against 1.03 m for the chain's `keypoints` arm, worst mark 1.96 m against 5.23 m; train 1.18 against 1.29 m. Outside the box the medians are level (val 0.32 against 0.34 m), the mean worse (0.58 against 0.37 m).
  - **Against GSR's positions of the MOT feet in the box it is worse:** val 2.33 m against 1.15 m, train 2.07 against 1.40 m. GSR was made through the dataset's own calibration, which the `keypoints` arm starts from, so the two agree partly by construction. The clicks are independent but sit on line marks only, not where players stand.
  - **Pixel size sets a floor:** at the goals one pixel covers 0.3 to 0.6 m of pitch (0.15 to 0.3 m in the middle); clicks and keypoints differ by about 2.6 px, so no reference here is better than about 1 m at the goals.
  - **Decision under the scorecard rule: not taken;** the chain keeps the `keypoints` arm. The arm stays in the code for a new venue. Next for B1: an independent reference where players stand in the box (points clicked along the box lines between the marks, held out, about 10 minutes per match, owner), then judge again.
- 2026-12-01, B3 (prototype, scratch script, not in the repo): SAM 2.1 Hiera Tiny (Apache 2.0, through `transformers` 5.17, already installed; weights by hand under `weights/sam2/`, sha256 `48c14467...`) seeded with T2's 24 boxes on the first frame of free kick 01 of 118578 (val) and propagated over its window (88 frames, every 2nd, a 2518 by 750 px crop). **11 s per frame on the laptop's GPU** (shared with the B2 run), and against GSR within 2 m: coverage 0.64, 1.9 own ids per player, 4.1 switches per player. In the panorama a player is about 10 px tall once SAM 2 scales the crop to 1024 px, and it mixes them up in the crowd. **Dropped in this form**; a version on one crop per player would be many times slower again. Not added as a dependency.
- 2026-12-01, B2 (`st2_tracklets_118578`, commit bb6bc36, `outputs/eval/st2_tracklets_118578__11b90272de6a.parquet`): the 20 free kicks of 118578 (val), 1 s before to 6 s after the kick at 12.5 frames per second, T2 on tiles (about 2 s per frame with decoding, 55 min for the match on the laptop), ByteTrack per window, then tracklets linked offline (gap up to 2 s, a player at most 7 m/s plus 1.5 m, tracklets under 3 boxes dropped). Against GSR's players within 2 m:

  | | coverage, pitch | coverage, box | own ids per player, pitch | in the box | switches per player, pitch | in the box |
  |---|---|---|---|---|---|---|
  | ByteTrack | 0.571 | 0.612 | 1.92 | 3.81 | 2.01 | 6.80 |
  | linked | 0.570 | 0.611 | **1.79** | **3.58** | **1.86** | **6.56** |
  | linked, gaps filled | 0.576 | 0.626 | 1.79 | 3.51 | 2.06 | 7.34 |

  **Taken: linked** (S4 better, coverage level, switches fewer); filling the gaps is not (more switches). The gain is small. The larger finding: only 57 to 61% of GSR's players have an own position within 2 m although T2 finds 97 to 98% of the boxes, and the misses are systematic: the median signed offset of own against GSR positions is 1.6 m in y in the middle, 1.4 and 1.2 m in the left box, 0.9 and 1.3 m in the right. That is reference and calibration, not tracking; see "Open: the reference" in the scorecard. No free kick of 118578 lies in its MOT clip (video frames 9001 to 15000 of the 2nd half), so no image-space check of the tracking was possible here.
- 2026-12-01, owner: the scorecard reference as proposed ("Referenz wie vorgeschlagen"); the targets stay as proposed until the owner sets them.
- 2026-12-01, B5 version 1 (commit 2546894, run on 2546894 clean):
  - **What it does.** `team_review` now takes a club's inputs: the analyst's kick times (`kicks:` CSV with `half, time, kind, attacks`; `attacks` the goal attacked as seen in the camera), the calibration from the venue's clicked marks (B1's `marks` fit, started from another camera), halves without GSR. `bfcv teams` is the analyst's check as before. The new run kind `pilot_report` reads the checked labels and writes per set piece the box shape and box control at the kick, a top view with the attacked goal at the top, a clip (3 s before to 7 s after the kick), `set_pieces.csv` and `report.pdf`: a summary of every set piece, a page for each one with players in the box, a method page. Double boxes of one player (a part box inside a stronger box of the same team, overlap over 0.5) are dropped before counting: on 118578 they had put up to 17 players into one team.
  - **Run as a club's match** (`pilot_review_118578_club`, `pilot_118578_club`): SoccerTrack v2 match 118578 (val) with no dataset events, calibration or GSR; only the kick times, the owner's 19 clicked marks and another match's camera to start from. Pre-labels for 20 free kicks in 13 minutes on the laptop; the boxes are pixel-identical to step 9b's, so the owner's check of 2026-11-29 was carried over; the report in about a minute plus the clips. 2 of the 20 free kicks have players in the box (the match has no corner file).
  - **Calibration from 19 marks alone.** Against the dataset's calibration, positions move by 1.9 m in the median and 4.0 m at the 90th percentile over the pitch, but near the box the two agree: on both set pieces near the box the counts and the marking are the same but for one defender (7 against 6), the defensive line 12.0 against 13.6 m and 9.7 against 9.9 m. Nineteen marks are too few for the rest of the pitch; a venue's calibration should take about 40 marks including the box lines (the dataset uses 65).
  - **Limits of version 1:** the kick's frame only (the website promises box control "at the kick and over the following seconds" too), no ball, the click tool for marks (`bfcv click`) still needs a SoccerTrack calibration config. The report on SoccerTrack v2 shows no video frame (`show_frames: false`); the clips show players and stay internal.
- 2026-12-01, B5, the seconds after the kick (`pilot_118578_club`, `after_kick` section): for each set piece near the box, the players from the kick to 6 s later at 12.5 frames per second (T2 on tiles, cached per set piece; ByteTrack; B2's linking), each track taking the team the analyst checked for its box on the kick's frame (the same detector on the same frame gives the same boxes). A second page per set piece: box control of the attacking side and the counts in the box as curves, top views at +1, +2 and +4 s. On 118578 (2 free kicks near the box, about 2.5 minutes each on the laptop): 94% and 100% of the checked players carried a team; the tracked players fall from 17 to 13 over the 6 s (left the picture or lost in the crowd), and at +4 s one free kick shows a second goalkeeper, a track that jumped to another player. Against the same curve from GSR's positions and teams (information, not the scorecard: GSR is no longer the reference for positions): free kick 02 follows it (mean absolute difference 0.07, correlation 0.82), free kick 07 runs well under it (0.16 against 0.43 on average, correlation 0.48). Two set pieces cannot say more; a match with corners and checked teams is the next test. The page says that labels a few seconds after the kick can be wrong.
- 2026-12-01, B5, the team check on a match with corners (`st2_review_132877`, train match, so the pre-labels are better than on an unseen one; scored against GSR's image boxes, foot to foot within 25 px). 17 set pieces (13 free kicks, 4 corners), pre-labels in 22 minutes on the laptop. The owner's check without zoom: 6.7 minutes, median 19.6 s per set piece, field purity 0.932 to 0.934; free kicks 0.975, corners 0.80 (15 of the 21 wrong labels in the 4 corners). Owner: "the distinction in the crowd without zoom was sometimes difficult"; in the overview a player is about 30 px high. The duplicate filter of the report (`duplicate_overlap` 0.5) removes 31 boxes but none of the wrong labels; checked against GSR's 11 per side, it stays (val 118578: mean count error per team 0.57 without, 0.35 with it, tied best of seven rules; 132877: 0.91 and 0.71). Built (commit b1b6ed1): `z` or a right click zooms 3x around the pointer, the box a click would change gets a white frame, the status bar counts A and B and flags more than 10, Enter goes to the next open frame. Re-check with zoom (`st2_review_132877_zoom`), started from the first check, reopening without GSR every corner and every set piece with a team over 10 (8 of 17): field purity 0.974 (S5 target 0.97 met on this match); corners 0.80 to 0.93, free kicks 0.975 to 0.987; the 13 field players now marked `other` are all second boxes on a player with a team box (overlap 0.77 to 1.0). Cost: 9.8 minutes for the 8, corners 51 to 143 s each, so about 15 minutes for the match; S5's 20 s per set piece holds for free kicks, not for corners. Next for the check: zoom straight onto the box at corners, and an unseen match with corners to confirm.
- 2026-12-01, B5, the report on 132877 and two changes to it. (1) Duplicate filter: after the zoom check the analyst marks second boxes `other`, and players behind one another overlap like a part box; the filter now acts only on a team with more than 10 field players and drops only down to 10 (`duplicate_max_field: 10`). Mean count error per team against GSR (image boxes, all set pieces): val 118578 0.35 to 0.17; 132877 first check 0.71 to 0.35, zoom check 0.59 to 0.21. Taken (S7 better on val). On val's two free kicks near the box, attackers and defenders at the kick 3/8 to 4/9 and 2/6 to 5/7 (GSR 6/9, 6/8). (2) The after-kick curve against GSR's (information, GSR positions sit about 1.5 m off; mean absolute difference, correlation): free kicks 118578 02 0.07, 0.82; 118578 07 0.27 to 0.18 with the cap, correlation 0.48 to 0.20; 132877 11 0.03, 0.78. Corners of 132877 on the zoom-checked labels: 1st 03 0.10, -0.02; 1st 09 0.19, -0.48; 2nd 02 0.28, -0.67; 2nd 04 0.04, 0.80. At the kick all checked boxes have a track; most tracks then break within 1 to 3 s in the crowd and the linking does not rejoin them; cutting the curve where fewer than 90% of the players are tracked leaves 2 corners still off (0.13, 0.14). So `after_kick.kinds: [free_kick]` in all pilot configs, the method page says so, and B7 takes up tracking at corners. The report on the zoom check (`pilot_132877_zoom`): 17 set pieces, 8 pages, 4.5 minutes with the cached detections; page PNGs of an earlier, longer run are now removed.
