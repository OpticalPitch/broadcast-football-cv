# Labelling plan on SoccerTrack v2 (2026-11-26)

**Status: decided by the owner on 2026-11-26 ("Owner decisions", at the end). Every value marked *(proposed)* in the text was confirmed as written, except the question to the authors (decision 8). Phase 0 done on 2026-11-27 (the nine matches fetched by the owner, step 0 for all ten in the Project 1 plan, A5, "Step 0 for the ten matches"); phase 1 run on 2026-11-27 (`st2_labels`); the phase 2 pilot labelled on 2026-11-27 (about 56 seconds per frame, about twice the estimate). Next: the owner's decision on how phase 2 goes on.**

This is the "one labelling plan for all models" of L1 (Project 1 plan, L1, Training data), written for SoccerTrack v2 as the owner decided on 2026-11-25 (SoccerTrack v2 is the product's footage) and widened on 2026-11-26 (teams and goalkeepers, after step 3e of A5). It says which labels each product model needs, which of them the dataset already has, what is missing, where the missing ones come from, and in which order. It does not train anything. Every training task that uses these labels gets its own disclosed round, with definitions and pass rule set before it runs.

What every number here rests on: one match in hand (117093), read in A5 steps 0 to 3e, and the public metadata of the other nine (A5, "Inventory of the other nine matches"). Counts for the other nine are extrapolated from 117093 and marked so. Since 2026-11-27 all ten are in hand and read in A5's step 0 for the ten matches; the extrapolated counts are not redone here.

## The models and their labels

| Model (product blocker) | Label it needs | In the dataset already | Missing | Source of the missing labels *(proposed)* |
|---|---|---|---|---|
| Person detector: player, goalkeeper, referee (A6 weights research only) | person boxes with class, on frames where every person is labelled | MOT boxes, about 22 per frame, players and goalkeepers, on about 6,000 frames (4 minutes) per match; role per box from GSR once the MOT tracks are tied to GSR tracks (step 2b's `tie_tracks` tied 22 of 22 on 117093) | referee boxes (MOT and GSR have none); regions to ignore (bench, crowd, people beyond the touch lines); any box outside the MOT minutes | by hand: referees and ignore regions on the sampled MOT frames; ignore regions once per match, since the camera does not move |
| Ball detector (blocker 1: Soccana, AGPL base, SoccerNet in training) | ball boxes in the image | the ball's pitch position per frame, with a `status` whose meaning is not documented (0 to 3 in eight matches, only 4 in 132831 and 132877: coded differently, step 0) | every ball box | by hand on the sampled frames, seeded by the ball's pitch position taken to the image through the match's calibration (right for a ball on the ground, off for a ball in the air) |
| Team or kit classifier (new, owner 2026-11-26) | per person box, the team side; goalkeeper or not | all of it: GSR side and role per tied MOT box | nothing | derived, no hand work |
| Calibration of a fixed rig (blocker 2: the line segmenter) | an image-to-pitch mapping per match | the released fisheye calibration and 65 keypoints per match; GSR pitch lines per frame | not known yet: whether a mapping from keypoints alone is good enough (step 2: the keypoints arm put 66% of players within 3 m, the released one 74%, the one fitted on GSR 94.5%) | a measurement first, not labels; see "Calibration" below |
| Touch detector and ranker (blocker 3: trained on SoccerNet touch labels) | touches by frame, player and body part, exhaustive inside labelled windows (the B1 convention) | ball events (BAS) with frame and team: on 117093 2,252 events, pass 951, drive 889, free kick 17, no corner class; the ball and every player on the pitch per frame | every touch | by hand inside set-piece windows, seeded by the BAS events and the player nearest the ball at each event |
| Pose (RF-DETR Keypoint Preview, UNVERIFIED for its COCO images) | body points | none | all | not in this plan *(proposed)*: the pose verdict is a licence question of the COCO start point, and a pose label set is the largest hand job of all |

## Rules for the labels

- **Seeds only from the dataset or from hand.** Pre-labels come from SoccerTrack v2's own annotations (MOT, GSR, ball, BAS, calibration) or are drawn by hand. No detector output seeds a label *(proposed)*: not S2 or Soccana (Soccana-derived, research only by the licence rules), and not COCO RF-DETR either (UNVERIFIED for its images), so the product labels carry no inherited verdict. **Changed by the owner on 2026-11-27** (below, "Phase 2 with detector seeds"): the COCO RF-DETR checkpoint may seed referee and ball boxes; S2 and Soccana still may not.
- **Split by match**, as the owner set on 2026-11-26: train 117092, 117093, 118575, 118576, 118577, 128058, 132877; val 118578; test 128057, 132831. Val and test are labelled the same way as train. Test is scored once per round. The draft said 132831's image-side labels are off until the dataset regenerates them; checked in its step 0 (2026-11-27): release v1.2 regenerated 132831's calibration, and its GSR image boxes lie 15 px (median) from the MOT feet, as in the other matches. The match whose image-side GSR is off is 117092 (90th percentile 106 px), a train match; phase 1 takes boxes from MOT, not from GSR, so neither changes the label set.
- **Frozen frame lists.** Each label set has a frame list fixed before labelling and never resampled, as in A6 (`bfcv/dataset.py`); changed settings need a new output folder.
- **Where labels live.** Hand labels are the owner's work and go where the owner keeps them (under `data/labels/` or the CVAT exports, as in A6), never written by a run. Derived label sets (MOT boxes with GSR roles and sides, ball seeds) are written by runs under `outputs/`. Nothing from the footage or its labels is committed; checksums can be.
- **Leakage.** GSR is used to make labels (roles, sides, ball seeds through a calibration). The product chain never reads GSR, and nothing fitted on GSR (such as the `gsr_fit` calibration arm) is used as a product part or scored as one.
- **Licence.** CC BY 4.0 asks for attribution wherever the data or anything shown from it appears. The players' consent scope is UNVERIFIED (row in `docs/licensing.md`, Table 3); whether to ask the authors before training product weights is an open owner question (below).

## Phases *(proposed)*

### Phase 0: the other nine matches

- The owner fetches the nine matches (the Hugging Face copy is gated; the owner has no access today). Without them there is one training match and no val or test match.
- Step 0 for each, as for 117093: frame counts per half; the MOT window, its half and its offset to the video; the kits; the values of the ball's `status`; 132831's broken calibration; 117092's and 132831's other camera geometry.
- Done 2026-11-27 (Project 1 plan, A5, "Step 0 for the ten matches"): each MOT clip is a bit-exact cut of one half (two of them, 118576 and 118578, of the 2nd half), offsets by image comparison; 117093's *d* is 0, not step 1b's 1 (owner decision 2026-11-27); 22 of 22 MOT tracks tied to GSR in every match, confirmed by motion.
- Code: none new. A run kind of step 0 per match would make the checks repeatable; that is a choice for the first task, not this plan.

### Phase 1: labels the dataset already has (no hand work)

- **Frames:** every 25th MOT frame of each match *(proposed)*: about 240 per match, about 2,400 over the ten (extrapolated). The rig does not move, so frames one second apart differ only by the players; a denser sample adds little.
- **Person boxes:** the MOT boxes of those frames, each with the GSR role and side of its tied track: classes `player` and `goalkeeper`, side as an attribute. About 22 boxes per frame, about 53,000 in all (extrapolated).
- **Team crops:** the same boxes as crops, with side and role, for the team or kit classifier.
- **Checks written with the set:** the share of MOT tracks tied per match (22 of 22 on 117093), the median tie distance, and frames where MOT has fewer than 20 boxes.
- **Output:** a COCO set per split in the A6 layout, so `bfcv/dataset.py`'s checks and the training refusals of `bfcv/training.py` apply unchanged. Referees and the ball are missing until phase 2, so the set is not complete for detector training before then.

**Phase 1 as built, fixed before its run** (owner's go of 2026-11-27, "Phase 1 wie vorgeschlagen"; config `st2_labels`, run kind `soccertrack_labels`, `bfcv/soccertrack_labels.py`; the details are the assistant's under that go):

- **Matches:** all ten, in the split of 2026-11-26. Per match the MOT half and offset of A5's step 0 for the ten matches (Project 1 plan): MOT frame *m* is video and GSR frame *m* + 1 + *d* of that half (117093: *d* = 0, owner decision 2026-11-27).
- **Frames:** MOT frames 0, 25, 50, ... of each MOT file (240 per match, 239 for 118576 and 132877, whose MOT files end at frames 5,974 and 5,957: 2,398 frames in all), the video frame read in order from the start of the half as `bfcv.soccertrack.iter_frames` does and written as JPEG at quality 95 (A6's), named as A6 names its frames (`bfcv.dataset.image_name`).
- **Ties:** per match, the MOT tracks of those frames tied to the GSR tracks of the same video frames by `tie_tracks` on their feet through the released calibration (step 2b's tie), GSR frame = video frame (step 0: within about 2 frames). **Nothing is written** if, in any match, a MOT track is not tied, the tie by motion alone (step 0: Hungarian on the median difference of displacements between consecutive labelled frames, at least 20 in common) ties a track otherwise, or a tied GSR track has more than one role or side over the frames. No pass rule beyond these: the set is derived, not measured.
- **Boxes:** each MOT box of those frames as it is in the MOT file, clipped to the image (a box with no area left is dropped and counted); class from the GSR role (`player`, `goalkeeper`); side, MOT track and GSR track kept with it.
- **Categories:** A6's (`player`, `goalkeeper`, `referee`, `ball`), with the ignore label `ignore` for valid and test, so phase 2 adds referees, the ball and ignore regions to the same categories in CVAT and A6's checks apply.
- **Written under `outputs/st2_labels/`:** `frames.parquet` (A6's frame list, `shot` 0 for the fixed camera) and `manifest.json` (settings, frame checksum, no label checksum, `split_frozen` false), the frames under `<split>/`, `prelabels.parquet` and `prelabels/<split>.json` (COCO for CVAT, with `side`, `mot_track` and `gsr_track` as attributes), `derived.parquet` (every box with its MOT and GSR origin, role and side: the team or kit classifier's labels; its crops are cut from the frames when that round runs, no crop images are written) and `checks.json`. The frame list is frozen: a run with other settings is refused and needs another `out_dir`.
- **Checks, per match** (the plan's and a few more): share of MOT tracks tied, ties agreeing by motion, median tie distance and the worst track's, frames under 20 MOT boxes, boxes clipped and dropped, boxes per class and side, goalkeepers per frame. `bfcv eval st2_labels` checks the frames against the frozen list and writes these as a results table. Phase 2's corrected labels are read by phase 2's task, not by this eval.

**Phase 1, the result** (run 2026-11-27 on 4805a26, 5 minutes on CPU; eval `outputs/eval/st2_labels__4805a2687204.parquet`; 4.7 GB under `outputs/st2_labels/`, nothing committed):

| | train | valid | test | all |
|---|---|---|---|---|
| frames | 1,678 | 240 | 480 | 2,398 |
| `player` boxes | 33,560 | 4,800 | 9,600 | 47,960 |
| `goalkeeper` boxes | 3,356 | 480 | 960 | 4,796 |

- **Every check holds in all ten matches:** 22 of 22 MOT tracks tied, all 22 tied the same by motion, no GSR track with two roles or sides, no frame under 20 boxes, no box clipped or dropped, exactly 2 goalkeepers and 20 field players on every frame, 11 boxes per side.
- **Median tie distance** (the released calibration and GSR together, as in step 0): 1.07 to 1.52 m in eight matches, 2.51 m in 118578 and 4.66 m in 117092; the worst track's 3.3 to 16.3 m, where `released` is off on the far side. The ties do not rest on it: the tie by motion agrees everywhere.
- **Looked at, not measured:** the boxes drawn on one frame each of 118576 and 117092 sit on the players, sides and goalkeepers as GSR has them; the people without a box are the referees and linesmen phase 2 adds. 117092 is a floodlit night match stitched from two cameras, unlike the other nine.
- **Not yet a training set:** referees and the ball are missing (phase 2), the split is not frozen in the manifest, and no label checksum exists, so a `train:` run refuses it as A6's checks require.

### Phase 2: referees, ignore regions and the ball by hand

- **Frames:** phase 1's frames, so every person and the ball are labelled on the same frames.
- **Referees:** one to three boxes per frame, in CVAT as in A6.
- **Ignore regions:** drawn once per match (fixed camera) and checked per frame; label `ignore` as in A6 (no class, out of training, regions in the evaluation splits).
- **Ball:** one box per frame where the ball is visible, seeded by the ball's pitch position taken to the image through the match's calibration. The seed is a starting point, not a label; the evaluation scores against the corrected boxes only.
- **Effort, an estimate and not a measurement:** 20 to 30 seconds per frame to correct the seeds and add referees, so about 13 to 20 hours for 2,400 frames. A pilot of 50 frames on 117093 fixes the number before the rest.
- **Not labelled in this phase:** boxes outside the MOT minutes. Whether the detector carries over the rest of the match is measured without boxes, from positions against GSR over every frame (as in step 2). Boxes outside the MOT minutes are labelled only if that measurement shows a gap.

**Phase 2 pilot, prepared as built** (2026-11-27, owner: "Bereite den Phase-2-Piloten in CVAT vor"; `st2_labels` with a `ball` and a `pilot` section, run kind as phase 1; the details are the assistant's; the steps in CVAT are in `docs/runbooks/soccertrack-labelling.md`):

- **Ball seeds, every match:** the ball file of the MOT half (`ball/<match>_<half>_ball.npz`: x and y in metres from the centre, as GSR; checked against GSR at 300 of 117093's passes, the ball lies 0.68 m from the nearest player in the median, the grid step of the positions; `y_flipped` is false in all 20 files) on the frame's video frame, taken into the image through the released calibration (`to_video` of step 4). The seed box is square, its bottom centre on that point (right for a ball on the ground, off for one in the air), its side 0.125 times the median height of the 3 MOT boxes with the nearest feet (a 0.22 m ball against 1.75 m players), at least 4 px; no seed where the point falls outside the image or the file has no position. The seeds go into `prelabels.parquet` and `prelabels/<split>.json` after the persons of each frame, and into `ball_seeds.parquet` with the position and `status` they come from. A check per match: how far the same mapping puts the tied GSR players from their MOT feet (median and 90th percentile in px), about how far a seed of a ball on the ground can be off.
- **No attributes in the files for CVAT any more** (a change to phase 1's output, written here): CVAT takes an attribute only for a label that declares it, so the plain files import into the A6 label set unchanged. Side and tracks stay in `derived.parquet`; a corrected box finds its derived box again by IoU.
- **Pilot:** 50 of 117093's 240 frames, an even cut in frame order (`bfcv.dataset.even_cut`, seed 0), copied to `outputs/st2_labels/pilot/images/` with their pre-labels in `pilot/prelabels.json`. The owner corrects them in CVAT and exports them to `pilot/corrected.json`; `bfcv eval st2_labels` then reads the export against the pilot's frame list (A6's `import_corrected`) and counts per class what the correction kept, moved, added and removed (A6's `label_changes`, IoU 0.5 and 0.9). The owner notes the minutes; they go into this plan with the counts.
- **Label rules for the pilot**, confirmed by the owner on 2026-11-27 ("Label-Regeln wie vorgeschlagen"): A6's rules (Project 1 plan, A6, PR 3), with what differs on SoccerTrack v2:
  - `player` and `goalkeeper` come from MOT with GSR's role: kept as they are, fixed only when a box is clearly on the wrong person or clearly off; the class changed only when it is clearly wrong. MOT has all 22 on every frame, so a missing player is a finding to note, then boxed.
  - `referee`: the referee and the assistant referees, boxed by hand (no seed).
  - `ball`: the match ball only, at most one box: the seed moved onto the ball, deleted where the ball is not to be seen, a box drawn where the ball is seen and no seed is. Spare balls along the touch lines and in the goals get no box.
  - Not labelled: substitutes, coaches, staff, spectators, anyone beyond the touch lines. No `ignore` regions: 117093 is a train match, and A6 draws them in valid and test only.

**Phase 2 pilot, prepared** (run 2026-11-27 on the commit above, frames kept; eval `outputs/eval/st2_labels__<commit>.parquet`): a ball seed on every labelled frame (2,398; the ball files have a position on every frame and it falls in the image). The same mapping puts the tied GSR players 12.6 to 18.1 px from their MOT feet (median) in eight matches, 26.6 px in 118578 and 29.8 px in 117092: a seed of a ball on the ground is typically a few ball diameters off. Looked at on six pilot frames, not measured: with `status` 1 the seed lies at or next to the ball near the player who has it; on dead balls (`status` 0 and 3) it can lie far away (a corner: the ball at the flag, the seed at the penalty area), as the release says the ball is interpolated between events. The pilot's counts (`ball_kept`, `ball_moved`, `ball_removed`, `ball_added`) measure what the seeds are worth. Pilot: 50 frames, 1,150 boxes (1,100 persons, 50 seeds) in `outputs/st2_labels/pilot/`.

**Phase 2 pilot, the result** (2026-11-27: corrected by the owner in CVAT and exported to `pilot/corrected.json`; eval on 38fcd0e, `outputs/eval/st2_labels__38fcd0eaff4b.parquet`, variant `pilot`; 50 frames, 1,297 boxes):

- **Minutes:** about 47 for the 50 frames, as the owner noted them, so about 56 seconds per frame. That is about twice the estimate's upper end of 30 seconds. At this rate phase 2 on all 2,398 frames takes about 37 hours, against the estimate of 13 to 20. The pilot's frames lie about 5 seconds apart, so nothing could be carried from one frame to the next; in the full phase 2 the frames of a match lie 1 second apart.
- **Players and goalkeepers:** 999 of 1,000 player boxes and all 100 goalkeeper boxes kept (IoU 0.9 or more), none moved, none reclassified, one player box replaced (removed and added: under IoU 0.5 to its MOT box). No player was missing. The MOT boxes with GSR's roles need next to no correction.
- **Referees:** 150 added, three on every frame (the referee and two assistants). By count the largest part of the work.
- **Ball:** 47 boxes on 50 frames; on three frames no ball is to be seen. None of the 50 seeds survived as a box (0 kept, 0 moved, 50 removed, 47 added): the hand boxes are about 6 px wide (median; 4 to 27 px), the seeds land beside them, so no pair reaches IoU 0.5. Measured afterwards outside the eval: from the centre of the seed to the centre of the hand box 40 px in the median, 117 px at the 90th percentile; 32 of 47 within 50 px, 41 within 100 px. The ball's `status` does not separate them (medians 37 to 49 px for status 0, 1 and 2); the one frame with status 3 is 769 px off. The seed is a search hint near the ball on most frames, not a box. The counts cannot tell a moved seed from a redrawn ball.
- **Open:** how phase 2 goes on at this rate is the owner's decision.

**Second pilot, referees as tracks, prepared as built** (2026-11-27, owner: "Weg 2, bereite den zweiten Piloten mit Tracks vor"; the details are the assistant's):

- **Why:** the first pilot's frames lay about 5 seconds apart. In phase 2 a match's frames lie 1 second apart, so a referee can be one CVAT track over the frames of a match, drawn on keyframes and interpolated between them, and corrected only where the interpolation is off. Whether that is faster is what this pilot measures.
- **Frames:** 50 consecutive labelled frames of 118575 (train, 1st half; 4096 by 1080 as 117093, the tie median 1.26 m and the seeds 13.5 px off the players, the best of the train matches after 117093), the middle of its 240: video frames 8,376 to 9,601, 49 seconds of play. The ball's `status` there: 1 on 17 frames, 2 on 29, 3 on 4. Another match than the first pilot's, so the owner has seen none of the frames; the price is that the match differs too, and the minutes compare the two ways of working only roughly.
- **Config:** `st2_labels` takes a list `pilots` in place of the one `pilot`; the first pilot stays as it was (name `pilot`, the even cut, its folder and its eval variant), the second is `pilot_tracks` (cut `run`: the frames from `start_frame` on, in frame order), in `outputs/st2_labels/pilot_tracks/`. Neither changes the frozen frame list.
- **Rules:** the first pilot's, except that every referee is drawn as a track (one track per referee over the whole run, set outside where they leave the picture), not box by box. Persons and the ball as in the first pilot.
- **Counted:** the first pilot's counts, plus, if the export carries CVAT's `track_id` and `keyframe` attributes, per class the tracks, the keyframes and the boxes that come from tracks. The owner notes the minutes of the labelling alone, without setting up the task.

**Second pilot, the result** (2026-11-27: labelled by the owner in CVAT and exported to `pilot_tracks/corrected.json`; eval on df39ed7, a docs-only commit over the pilot code, `outputs/eval/st2_labels__df39ed7ece8a.parquet`, variant `pilot_tracks`; 50 frames, 1,300 boxes):

- **Minutes:** 38:51 for the 50 frames, about 30 of them on the referees, as the owner noted them; so about 47 seconds per frame, about 36 of them for the three referees (three quarters of the time). At this rate phase 2 on all 2,398 frames takes about 31 hours.
- **Tracks were not used:** the export carries no `track_id` (every box has only `occluded` and `rotation`), and the owner wrote "habe aber wirklich jeden einzeln gemacht". All 147 referee boxes were drawn one by one, so the pilot did not measure what it was set up for, interpolation between keyframes. Against the first pilot (56 seconds per frame) it differs in the match and in the owner's practice, and whether the first pilot's 47 minutes include setting up the task is not known; the 9 seconds are no effect of a way of working.
- **Players and goalkeepers:** 999 of 1,000 player boxes and all 100 goalkeepers kept, as in the first pilot. 1,003 player boxes in the export: on frame 8,601 there are 23 players and no referee, so the three referees there are almost surely labelled `player` (a slip, not corrected; it does not change the minutes).
- **Referees:** three on 49 frames (147), none on frame 8,601 (above).
- **Ball:** a box on every frame; 1 seed kept, 49 replaced, as in the first pilot: the seed is a hint, not a box.
- **Open:** how phase 2 goes on is the owner's decision; options in the conversation of 2026-11-27, not decided.
- **Owner, on the tracks:** "ich habe es nicht gecheckt dass ich es nicht einzeln machen muss": the runbook did not say plainly enough that one track runs over every frame. The runbook for the batch below says it step by step.

### Phase 2 with detector seeds (replaces the bootstrap, appendix)

**Decided by the owner on 2026-11-27.** Asked whether this much hand labelling is needed, and told that the bootstrap's second step (a detector fine-tuned from COCO RF-DETR proposing referees) breaks the rule "Seeds only from the dataset or from hand" as much as COCO seeds would, the owner wrote: "mache das was am besten ist, auch wenn es vorherige regeln abändert! Wir wollen hier so effizient und effektiv und bestmöglich vorankommen!" The assistant chose, and the details are its own:

- **The rule changed:** the released COCO checkpoint of RF-DETR Medium (`rf-detr-medium.pth`, the one L1 option (b) and A6 start from) may seed referee and ball boxes. Why it adds no new licence risk: the product detector is fine-tuned from that very checkpoint and so carries its verdict (UNVERIFIED: COCO's images) in its weights already; every seed is checked and corrected by hand. What it would cost: if a product detector is ever trained from another base to be rid of COCO, these labels still carry COCO's seeds. S2 and Soccana stay out (Soccana-derived, research only).
- **The detections:** a run kind `soccertrack_seeds` (config `st2_seeds`, group `rfdetr`) runs the COCO checkpoint on 1,080 px tiles (as A5 step 1) over every labelled frame of `st2_labels` and keeps every `person` and `sports ball` box from a score floor, in one table.
- **Referee seeds:** a `person` box above a score, overlapping no MOT box of the frame (IoU under a bound), whose foot point (bottom middle, through the released calibration) lies on the pitch grown by a margin (the assistants run outside the touch line). Substitutes warming up near the line can pass; they are deleted by hand.
- **Ball seeds:** the dataset's seed as before, replaced by the `sports ball` box above a score nearest to it within a radius in pixels, if there is one.
- **Measured before the owner labels again:** the 100 labelled pilot frames are scored with the new pre-labels by `bfcv eval st2_labels` (referee and ball: kept, moved, added, removed), and the values above are fixed after that look and written here.
- **The 400 frames by hand first are dropped.** With seeds on every frame, the owner corrects match by match; the five `ref_<match>` folders are written again with the seeds.

**Detector seeds, chosen** (2026-11-27; `st2_seeds` on d1871c1, 9 minutes on the Apple GPU (`mps`; 0.32 s per frame against 1.47 s on CPU, the same boxes on the frames timed), 401,381 boxes from score 0.1; `st2_labels` and its eval on 51ba78c, `outputs/eval/st2_labels__51ba78cd4855.parquet`, variants `pilot` and `pilot_tracks`):

- **The first values let in too much:** with person score 0.3 and a 4 m margin, the referee seeds found 79 and 84% of the hand referees (IoU 0.5) but brought 8.8 false seeds per frame on 117093 (the bench and staff beside the line, and people beyond it), 1.4 on 118575. The false ones score lower (median 0.41 and 0.36 against 0.82 and 0.76) and are smaller.
- **Chosen on the same 100 frames** (so the numbers below are optimistic, not a held-out measurement): person score 0.6, margin 2 m, at most 3 per frame, MOT IoU under 0.3; ball score 0.3, radius 100 px (the ball's numbers barely move with either).
- **Referee seeds then:** 93 of the 150 hand referees on 117093 and 94 of 147 on 118575 have a seed (IoU 0.5; most between 0.5 and 0.9, so a seed sits on the referee but is not drawn as tight as by hand), with 7 and 0 false seeds over the 50 frames. Over all ten matches 1.2 (117092, the night match) to 2.5 seeds per frame.
- **Ball seeds then:** 19 of 47 and 22 of 50 seeds lie within 10 px of the hand box's centre (before: 7 of 47 on 117093); 13 and 6 reach IoU 0.5 (before: 0). 24 to 101 of a match's 240 seeds were moved onto a detected ball.
- **What the owner does with them:** a seed that sits on its referee or ball is kept as it is, not tightened; false ones are deleted; the missing referee (about one per frame) and a ball without a seed are drawn. The minutes of the first task say what this is worth.

**The first task with seeds** (2026-11-27, `ref_118577`, exported by the owner; eval on 78bbd31, `outputs/eval/st2_labels__78bbd311cae2.parquet`, variant `ref_118577`):

- **Minutes:** about 15 for the 80 frames, as the owner noted them: about 11 seconds per frame, against 47 in the second pilot. At this rate the rest of phase 2 (about 2,200 frames) would take 7 to 8 hours.
- **Referees:** 160 seeds kept as they were (two per frame), 81 drawn (about one per frame, mostly the far assistant, small and missed by the detector), none deleted. 73 frames with three officials, 3 with two.
- **Slips on 4 frames**, sent back to the owner to fix: three with two `referee` boxes on one official (a track laid over a seed), one with a `referee` seed on a player that was not deleted.
- **Ball:** 12 of the 80 seeds good enough (11 kept, 1 moved), 68 dragged onto the ball: on this match the ball seeds help less than on the pilots.
- **Players and goalkeepers:** 1,599 of 1,600 and 160 of 160 kept.
- **CVAT's COCO export carries no track information:** tracks arrive as single boxes per frame, so keyframes cannot be counted.
- **Fixed and the second task** (eval on 9633538, `outputs/eval/st2_labels__9633538abe21.parquet`): `ref_118577` re-exported with the four slips fixed (77 frames with three officials, 3 with two, no overlapping referee boxes). `ref_128058` in about 15 minutes as well (owner): 162 referee seeds kept, 79 drawn, none deleted; 1,600 players and 160 goalkeepers kept; 77 balls (19 seeds kept, 58 dragged); again 3 frames with a track laid over a seed (two `referee` boxes on one official).
- **Overlapping referee boxes are merged when the training set is built** (the assistant's rule, so the owner need not fix them): two `referee` boxes on one frame with IoU over 0.3 become one, the one not identical to a seed kept (the hand-drawn track box). Applied in the step that builds the training set, written into its entry; the CVAT exports stay as they are.
- **And a referee box on a player is dropped there:** a `referee` box lying more than half inside a `player` or `goalkeeper` box of the same frame (a seed on a player the MOT box covers only loosely, left in by mistake). Seen on `ref_118576` (a blue player at the halfway line, 4 frames) and once on `ref_118577` before the fix. A real official standing that deep inside a player's box is rare; it is accepted as a loss.
- **`ref_118576`** (eval on 9e38cd0, `outputs/eval/st2_labels__9e38cd030ea6.parquet`): 148 referee seeds kept, 80 drawn, none deleted; 1,600 players and 160 goalkeepers kept; 74 balls (26 seeds kept, 1 moved, 47 dragged). 58 frames with three officials, 17 with two, 5 with four (2 a track over a seed, 4 frames a seed on a player; both rules above).
- **`ref_132877`, first export not taken:** the export named for it held the 80 frames of 118577 (the task was made from the wrong folder); the task was made again from `ref_132877/images`.
- **`ref_117092`** (eval on c01c6bb): 163 referee boxes; 64 of the 80 frames with two officials, 7 with one, 8 with three, 1 with four. The floodlit night match from two cameras: the far assistant is often outside the image or too dark. 78 balls. 1 referee box on a player (rule above).
- **`ref_132877`, from the right folder** (eval on c01c6bb): 161 referee seeds kept, 81 drawn, 1 deleted; 1,600 players and 160 goalkeepers kept; 78 balls (37 seeds kept, 2 moved, 39 dragged). 62 frames with three officials, 8 with two, 10 with four: 9 pairs of overlapping `referee` boxes (a track over a seed) and 2 on a player, all removed by the two rules above. Its ball boxes are wider than the other matches' (median 9.1 px against 4.5 to 7.3).
- **The five tasks took** 15 to 20 minutes each (owner: about 15 for 118577, 128058 and 132877; "between 15 and 20" for the others).
- **A repeatability check, by that mistake:** the same 80 frames of 118577 labelled twice by the owner, independently in two tasks: the ball on 79 frames in both, its centre 0.6 px apart in the median (90th percentile 1.4 px), IoU 0.5 or more on 91%; referees 240 and 237 boxes, 238 of the second matching the first at IoU 0.5. The hand labels repeat to about a pixel.

### Enough for a first detector: what is labelled, and what not (2026-11-27)

The owner asked whether all matches must be labelled. Not for a first detector; the assistant's choice, under the owner's "mache das was am besten ist":

- **Train:** the 500 frames of the pilots and the five `ref_<match>` tasks, from all seven train matches (about 11,000 player and 1,000 goalkeeper boxes from MOT, about 1,500 referees, 500 balls). The other 1,178 train frames are labelled only if the first detector's measurement shows a gap; then its own boxes seed them.
- **Val and test, not to be skipped:** without them no number on the detector is honest. Every 2nd labelled frame of 118578 (val), 128057 and 132831 (test): 120 per match, 360 frames, as three more `pilots` entries (`val_118578`, `test_128057`, `test_132831`, cut `even`, seed 0). With the seeds, and with the `ignore` regions over the bench and the spectators, drawn once per task (the camera does not move).
- **The owner's hours left:** the four `ref` tasks (about an hour) and val and test (about 1.2 hours and the ignore regions), about 2.5 hours, against 7 to 8 for all frames.
- **Then:** the detector's training and its measurement are a disclosed round with its own entry; what it must reach is the owner's to set, before it runs.

**Cut further the same day** (owner: "muss ich wirklich die all machen?"; the assistant's choice): the players and goalkeepers, which Pitch Control needs most, have boxes from MOT with GSR's roles on every labelled frame, val and test included. So the first detector is trained on the 180 frames labelled in full now (the two pilots and `ref_118577`, three train matches) and measured on the val match's MOT boxes for players and goalkeepers, with no more hand labels. Known with it: the ball class learns from 180 boxes only and is likely weak; referees and the ball cannot be scored on val until val is labelled; the test matches are labelled before any number leaves the repo, not now. The four other `ref` tasks and the val and test tasks stay prepared and are labelled only if the measurement shows a gap, then seeded by the first detector. The owner fixes the four slips of `ref_118577` first.

**Labelled anyway, the same day** (2026-11-27, eval on c01c6bb, `outputs/eval/st2_labels__c01c6bbff9cf.parquet`): the owner labelled the four other `ref` tasks and `val_118578` as well, so the cut above is overtaken and the first detector gets the larger set:

- **Train, 500 frames of all seven train matches:** about 10,000 player and 1,000 goalkeeper boxes (MOT), 1,411 referee boxes before the two cleaning rules, 484 balls.
- **Val, `val_118578`, 120 frames:** 2,398 players, 240 goalkeepers (2 player boxes moved, none added or removed), 333 referees (214 seeds kept, 119 drawn, none deleted; 91 frames with three officials, 25 with two, 2 with one, 2 with four; 1 overlapping pair and 1 on a player), 110 balls (10 frames without one), 313 `ignore` regions (2 to 5 per frame over the bench and the stands). The same cleaning rules apply to val, written before any detector is scored on it.
- **Test, `test_128057` and `test_132831`:** not labelled. They are labelled before any number on the detector leaves the repo, not before the first training.
- **The training round:** R3, step 5 of SoccerTrack v2 in the Project 1 plan (A5), drafted 2026-11-27; its bounds are the owner's to set.

### Test tasks seeded by T2 (2026-11-28)

**Asked by the owner on 2026-11-28** ("Prepare the test tasks 128057 and 132831 with seeds from the new R3 model (T2)"); round R3 had set it (`docs/archive/plans/soccertrack-v2-plan.md`, step 5, "Then"). The owner chose T2 over COCO seeds after the tilt below was put to them. The details are the assistant's.

- **Seeds:** config `st2_seeds_t2` runs T2 exactly as R3 ran it (checkpoint `9f6bd180…`, 1120 px, classes player 0, goalkeeper 1, referee 2, ball 3, person classes merged across at IoU 0.7, 1080 px tiles at overlap 0.12; a test checks it against `st2_r3`) on all 480 labelled frames of 128057 and 132831, boxes from 0.1. The two test pilots of `st2_labels` take their own `detector_seeds` from it: referee seeds from T2's `referee` boxes (not COCO persons), at T2's person threshold of R3, **0.55**; ball seeds moved onto T2's balls from **0.38**, T2's ball threshold of R3. Both thresholds were fixed on val; nothing is chosen on the test matches. The other values as the config's (MOT IoU under 0.3, on the pitch grown by 2 m, at most 3 per frame, a ball within 100 px of the dataset's seed). Players and goalkeepers stay the MOT boxes with GSR's roles, as on every task.
- **Run** (2026-11-28 on 3784397, `mps`): 128057 in 682 s, 132831 in 1,075 s (3,840 by 1,504, more tiles), 18,404 boxes. Referee seeds per frame: **2.68** on 128057 and **1.96** on 132831 (COCO's rule gave 1.98 and 2.49); ball seeds moved onto a detected ball: **62** and **79** of 240 (COCO 41 and 33). 132831's geometry was never in T2's training (117092 is the other 3,840 px match, 1,906 high); its lower referee count is a hint T2 misses officials there, to be read from the corrections.
- **Nothing else moved:** `st2_labels` was run again; every file it writes is byte-identical to before except the two test pilots' `prelabels.json` (29 files compared), and `bfcv eval st2_labels` gives every count of the labelled pilots unchanged (220 rows against c01c6bb). Each pilot now also writes its own `prelabels.parquet`, and the eval counts a pilot's corrections against it, so the test tasks' kept, moved, added and removed counts are against T2's seeds.
- **Seen on one frame each, by eye:** the officials on and beside the pitch carry referee seeds and the ball seed sits on the ball; on 128057 one referee seed sits on a person in a pink jacket with a bag on the near touchline, staff rather than an official, to be deleted.
- **The tilt, known and accepted:** referee and ball labels corrected from T2's boxes may follow T2 where the labeller keeps a near-right seed or misses what T2 missed, and the test numbers of T2 then read high on those two classes (player and goalkeeper labels come from MOT and are not affected). Kept small by labelling every frame for what T2 did not propose (runbook), and made visible by the eval's counts: the share of T2's referee and ball seeds kept unchanged is reported with any test number on those classes.
- **Next:** the owner labels `test_128057` and `test_132831` in CVAT (runbook, "Val and test"), with the ignore regions; then the checkbox below.
- **Labelled** (2026-11-28, owner, 13 and 16 minutes, then a second pass for the balls, its minutes not noted; eval on 7439925, `outputs/eval/st2_labels__743992572805.parquet`):

| | `test_128057` | `test_132831` | `val_118578` (COCO seeds) |
|---|---|---|---|
| Players kept / moved / removed | 2,400 / 0 / 0 | 2,399 / 0 / 1 | 2,398 / 2 / 0 |
| Goalkeepers kept | 240 | 240 | 240 |
| Referee seeds kept / removed, referees drawn | 321 / 0, 42 | 234 / 3, 118 | 214 / 0, 119 |
| Referee boxes | 363 | 352 | 333 |
| Ball seeds kept / removed, balls drawn | 31 / 89, 63 | 41 / 79, 66 | 27 / 92, 82 |
| Frames with a ball | 94 | 107 | 110 |
| `ignore` regions | 245 | 240 | 313 |

- **The first export left every ball seed as it was** (120 of 120 kept in both tasks); 90 and 81 of them were the dataset's seeds, which lay on empty grass on every one looked at. Found by the counts, sent back, corrected in a second pass. A second slip: the corrected 128057 was exported under the name `st2_test_128067`, so the old file was copied first; the assistant checked the new file's frames against the task and copied it. Two throw-ins with the ball in the thrower's hands (CVAT frames 7 and 32 of 128057) were left without a ball and added after a check of the frames without a ball where T2 saw one; the four other such frames are spare balls or none, as the rule says.
- **What the counts say about the tilt:** of T2's referee seeds the owner kept 555 of 558 (all 321 on 128057), so T2 proposed almost no false officials; 160 of the 715 referee boxes (22%) were drawn where T2 proposed none, most on 132831 (118 of 352, the geometry T2 never saw). 555 of 715 referee labels (78%) are T2's boxes unchanged, and 72 of the 201 ball labels are kept seeds: the test numbers of T2 on these two classes carry that, and are reported with it.

### Phase 3: touches

- **Windows:** every set piece of each match *(proposed)*, from the kick until the ball is dead, out of view or 10 seconds have passed: free kicks from BAS (17 on 117093); corners from an `out` over the goal line followed by a `cross` (BAS has no corner class; the rule is checked by hand on 117093 first, and against the `CORNER KICK` events of the extra 8-class files of 132831 and 132877, step 0). Throw-ins are left out *(proposed)*.
- **Labels:** the B1 convention unchanged (frame, player, body part, exhaustive inside the window).
- **Seeds:** each BAS event inside a window, with the GSR player nearest the ball at its frame. Receptions are not BAS events, so the seeds cover part of the touches only.
- **Tool:** `bfcv annotate` picks a player by clicking a GSR box, and SoccerTrack's GSR image boxes are not person boxes (step 0). The tool needs a panorama mode that draws each GSR player's position taken through the match calibration and snaps a click to the nearest one. That is a code change with its own entry when phase 3 starts.
- **Volume, extrapolated:** on SoccerNet, 33 windows gave 391 touches (about 12 per window). With about 25 set pieces per match that would be about 250 windows and 3,000 touches over the ten. A pilot on 117093 (its set pieces only) fixes the count and the minutes per window before the rest.

### Calibration: a measurement before any line labels

- A fixed rig is calibrated once per installation, so the product may not need a live line segmenter on this camera at all. What it needs is a mapping good enough from what an installer can click.
- Step 2's arms say the released calibration and a spline on its 65 keypoints are not good enough on 117093 (74% and 66% of players within 3 m, against 94.5% for the arm fitted on GSR, which the product cannot use).
- *(proposed)* A disclosed A5 step before any line labels: refit the fisheye model and homography on the 65 keypoints with own code (OpenCV), and score it as step 2 scored the arms, on the matches fetched in phase 0. Line labels (or more clicked points per match) are planned only if that misses.

## Order *(proposed)*

1. Phase 0 (owner: fetch; assistant: step 0 per match).
2. Phase 1 (code and a run; hours).
3. The calibration step, alongside phases 1 and 2, since it needs no labels.
4. Phase 2 pilot (50 frames), then phase 2 in full. With it the detector, ball included, can be trained: the first product weights, and blocker 1 measured.
5. The team or kit classifier on phase 1's crops, scored against step 3d (the unsupervised baseline, 0.906 for field players and 0.654 for goalkeepers on `gsr_fit`).
6. Phase 3 pilot, then phase 3, once the detector of step 4 exists (the touch chain reads its boxes).

## Owner decisions, 2026-11-26

Asked one by one on 2026-11-26 after the draft was merged (#143), and answered by the owner the same day. Recorded here, not reopened.

1. **Phases and order:** as proposed (phase 0, phase 1, the calibration measurement alongside, the phase 2 pilot and then phase 2, the team or kit classifier, then phase 3).
2. **Frames:** every 25th MOT frame, about 240 per match.
3. **Pre-labels:** from the dataset and by hand only. No detector output seeds a label, COCO RF-DETR included.
4. **Who labels:** the owner, in CVAT as in A6 (a new CVAT project for SoccerTrack v2, run from its own checkout outside the repo).
5. **Touch windows:** free kicks and corners, from the kick until the ball is dead or out of view, 10 seconds at most; throw-ins left out.
6. **Calibration:** the measurement first, as a disclosed A5 step whose values the owner sets before it runs; no line labels for now.
7. **Pose:** left out of this plan.
8. **The authors are not asked about the players' consent scope for now.** The consent scope stays UNVERIFIED in `docs/licensing.md` (Table 3). What follows, a reading and not a decision: product weights trained on these labels carry that UNVERIFIED with them, as the RF-DETR weights carry the COCO image risk, until the question is asked or settled otherwise.
9. **Phase 0, the owner's:** the owner fetches all nine other matches into `$VIDEO_LOCAL_DIR/soccertrack_v2/<match>/`.

What comes next: step 0 for each match once it lies there; then phase 1 (code and a run, a task with its checkbox below); then the calibration step, drafted in the Project 1 plan (A5) with its values for the owner.

- [x] Phase 0: the nine matches fetched (owner, 2026-11-27; release v1.2 from the authors' Drive, MD5 verified)
- [x] Phase 0: step 0 for each match, written into the Project 1 plan (A5, SoccerTrack v2, "Step 0 for the ten matches", 2026-11-27)
- [x] Phase 1: the derived label set (MOT boxes with GSR roles and sides, team crops) per split, with its checks (2026-11-27, config `st2_labels`, results above)
- [x] Calibration: the A5 step drafted (2026-11-26, Project 1 plan, A5, "Step 4"), values set by the owner, run (2026-11-28 on the seven train and val matches: bound met, 0.80 m; 1 to 4 m at the goal marks and penalty spots; 117092 2.9 m, apart)
- [x] Phase 2: pilot of 50 frames on 117093, the minutes per frame written here (2026-11-27: about 56 seconds per frame, results above)
- [x] Phase 2: second pilot, 50 consecutive frames of 118575 with the referees as tracks, the minutes per frame written here (2026-11-27: about 47 seconds per frame, referees drawn one by one, tracks not used; results above)
- [x] Phase 2, detector seeds: COCO RF-DETR detections on every labelled frame, referee and ball seeds, scored on the pilot frames (2026-11-27, results above)
- [x] Phase 2, with seeds: the five `ref_<match>` tasks labelled, the minutes per task written here (2026-11-27, all five; about 15 minutes each where noted, results above)
- [x] Phase 2, val: every 2nd frame of 118578 labelled with ignore regions (2026-11-27, 120 frames, results above; 15 to 20 minutes as the owner noted)
- [x] Phase 2, test: every 2nd frame of 128057 and 132831 labelled with ignore regions, before any detector number leaves the repo (2026-11-28, seeded by T2; results in "Test tasks seeded by T2")
- [ ] Phase 2: referees, ignore regions and ball boxes on every phase 1 frame
- [ ] Team or kit classifier: a disclosed round against step 3d
- [ ] Phase 3: pilot on 117093, then every match

## Appendix: superseded on the way

Moved here unchanged on 2026-11-28 from its place after "Enough for a first detector".

### Phase 2 by bootstrap: referees by hand on 500 frames, then a detector proposes the rest (superseded 2026-11-27)

**Decided by the owner on 2026-11-27** ("Weg 1, bereite das Labeln der Schiedsrichter auf 500 Frames vor"), the first of three ways offered after the second pilot. The details are the assistant's.

- **Why:** both pilots put the time in the referees (three quarters in the second), while the MOT players and goalkeepers needed next to no correction. A detector that proposes the referees would turn drawing into checking, as the MOT boxes did for the players.
- **The 500 frames:** the 100 of the two pilots, already labelled, and 400 new: the middle 80 consecutive labelled frames (positions 80 to 159 of the match's frames in frame order, 1 second apart) of each of the five train matches without a pilot: 117092 (video frames 11,001 to 12,976), 118576 (11,001 to 12,976, 2nd half), 118577 (11,001 to 12,976), 128058 (7,951 to 9,926) and 132877 (11,001 to 12,976). So every train match has labelled referees; 117092, the floodlit night match from two cameras, is among them. Val and test get none here: the detector is trained on train frames only, so it can later be scored on val and test.
- **How they are labelled:** as the pilots' frames, so they are complete phase 2 frames and need no second pass: MOT players and goalkeepers kept, the ball moved from its seed or drawn, the referees drawn, now as tracks (one track per referee over the 80 frames). Config: five more entries in `st2_labels`' `pilots` list (`ref_<match>`, cut `run`), each in its own folder and its own CVAT task; `bfcv eval st2_labels` counts them as for the pilots. The owner notes the minutes per task.
- **Then, not built yet and proposed:** a referee detector fine-tuned on these frames only (train split; RF-DETR as decided in L1, option (b)), which proposes referee boxes on the other train, val and test frames for the owner to correct. Its own entry, with what it must reach to be used as a seed, comes before it is trained. The slip on frame 8,601 of the second pilot (three referees labelled `player`) is corrected before training.
