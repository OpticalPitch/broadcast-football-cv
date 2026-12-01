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

**The rule.** A change is taken when, on val, at least one metric gets better and none gets worse by more than 0.01 (rates, control) or 0.1 m (distances). The test matches are read for a release, and the numbers go into the log below. Results tables stay as they are (`outputs/eval/<config>__<commit>.parquet`). Every number on SoccerTrack v2 describes university matches from one camera type; say so when a number leaves this repo.

## Backlog, in order

- [ ] **B1. Calibration in the box.** First result 2026-12-01 in the log: not taken; the next step needs an independent reference in the box.
- [ ] **B2. Offline tracklet association at set pieces.** The report is made after the match, so tracks may be joined over the whole window: short tracks linked by time gap, motion and kit, after the idea of GTATrack, the SoccerTrack Challenge 2025 winner (Deep-EIoU plus global tracklet association, arXiv 2602.00484; code and licence not found, so own code). Judged on S4 and S2 against the MOT tracks. Started 2026-12-01.
- [x] **B3. Pre-labelling with SAM 2.** Tried 2026-12-01 and dropped in this form (log): too slow on the panorama and it loses players in the crowd. Labels keep coming from T2 seeds, with B2's linking for tracks.
- [ ] **B0. Scorecard command.** `bfcv scorecard <config>`: S1 to S8 for one match from the chain's outputs, one table. Until it stands, each item reports the metrics it moves.
- [ ] **B5. The pilot report, end to end.** One config: match video, calibration clicks and kick times in; per set piece the clip, the top views, box control and shape, the analyst check; a PDF out. The product deliverable.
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
