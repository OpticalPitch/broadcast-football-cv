# Status

Updated 2026-11-28 (SoccerTrack v2: R3 met, step 4 met on the train and val matches, demo only on a chain fully ours; docs restructured: SoccerTrack v2 in its own plan, runbooks and archive folders), on `main` after #160 to #164.

This page only points. The plans hold every definition, number and decision: `docs/plans/project1-pitch-control-plan.md` (P1 below), `docs/plans/project2-touch-detection-plan.md` (P2), `docs/plans/soccertrack-v2-plan.md` (ST plan, moved out of P1's A5 on 2026-11-28), `docs/plans/labelling-plan-soccertrack.md` (labelling plan), `docs/plans/product-e1-match-plan.md` (E1 plan), and the licence inventory `docs/licensing.md`. Every doc is listed under "Docs" at the bottom. If this page and a plan disagree, the plan is right and this page is out of date.

Every number measured on SoccerNet frames describes the research pipeline, not a product.

## In short

The research pipeline is built and measured: pitch control, touch detection and the applications run end to end, also without ground truth (NB, NC, ND), and the goldens hold. The product path is not: every trained part is research only, blocked or UNVERIFIED, and they share one root cause, the lack of labels on footage the product may be trained on. Since 2026-11-25 that footage is SoccerTrack v2 (CC BY 4.0, a fixed panoramic camera); the Wyscout clips and the streams are research only. Two results also question the value claim itself (A4 ranking, first contact on the pipeline ball).

## Where each part stands

| Part | State | Product verdict | Last result | Plan |
|---|---|---|---|---|
| Pitch control, A1 to A3 | implemented | own code clean; inputs below | clip MAE mean control 0.105, in the box 0.162 (31 clips); box bias +0.137, +0.012 with GT teams | P1, A1 to A3 |
| Ranking test, A4 | measured, **not passed** | n/a | `pc_in_box` median Spearman 0.22, top-3 overlap 0.99 of 3 (chance 0.9); free kicks on `pc_mean` 0.83, corners 0.16 to 0.24 | P1, A4 |
| Touch detection, B1 to B5 | implemented | **blocker**: trees trained on SoccerNet labels | ±5 frames, pipeline ball, GT boxes: precision 74.7%, recall 75.4% | P2, B1 to B5 |
| Applications | implemented | as their inputs | passes miss their bounds; first contact on the pipeline ball 15 of 27, below the trivial baseline (19) | P2, Applications |
| Chain without GT (NB, NC, ND) | implemented, ND closed | as its parts | ND, RF-DETR players with RF-DETR Keypoint pose: touch F1 73.4, right player 82.6% | P2, NB, NC; ND |
| Video input, A5 part 1 | implemented | n/a | round trip on 8 clips holds; Pixabay smoke test runs, calibration wrong | P1, A5 |
| Milestone M4 (measured error profile off SoccerNet) | **open** | n/a | SoccerTrack v2 brings ground truth for positions and teams on every frame; E1 is a hand check on broadcast, research only | P1, Milestones |
| Player detector, A6, L1 and R3 | decided: RF-DETR, option (b); **R3 met 2026-11-28**: RF-DETR Medium fine-tuned on 500 SoccerTrack v2 frames (T2) | T2: SoccerTrack v2 + COCO start, **UNVERIFIED** (COCO, consent); S2 research only | on the val match (optimistic, one match): player recall 98.3%, goalkeepers 99.2%, referee AP50 0.95, ball recall 50% (S2: 93.9%, 0%, 0.29, 40%) | ST plan, step 5 (R3); L1 |
| Ball detector | Soccana on tiles | **blocker** (no licence, AGPL base, SoccerNet in training) | ND step B: the full-frame RF-DETR ball missed the resting ball at most corners | E1 plan; L1 |
| Pose | RF-DETR Keypoint Preview | UNVERIFIED (COCO images) | L1 pose round 2 passed: F1 −1.6, right player +0.8 against Body7 | P2, L1 pose round 2 |
| Line segmenter | TVCalib `train_59.pt` | **blocker** | own synthetic-only segmenter not met: median 5.00 m against 0.66 m, 50% of frames failed | P1, L1 calibration round |
| E1, one full match | tasks 1 to 4 and task 5 part 1 done | research only (as its parts, and a broadcast match from footage that is research only) | `match:` run kind, the run and the demo open | E1 plan, Tasks |
| SoccerTrack v2 | the product's footage (owner, 2026-11-25); A5 check steps 0 to 3e run on match 117093; split: the dataset's (owner, 2026-11-26); all ten matches in hand since 2026-11-27, step 0 read for each (every MOT clip a bit-exact cut of one half, 22 of 22 tracks tied to GSR per match) | CC BY 4.0, consent scope UNVERIFIED | tiles find 93% of players (IoU 0.5); a calibration fitted on GSR puts 94.5% within 3 m (median 0.79 m); colour teams with k = 2: field players 91% right, goalkeepers 65%; Pitch Control 0.23 per grid point, right box 0.03 (as with right teams), left box 0.31 (one goalkeeper wrong). The A6 detector has no trained goalkeeper class; goalkeepers by position find the goalkeeper but not its side (step 3e, worse). Teams from GSR (owner, 2026-11-26): Pitch Control 0.030 per grid point, boxes 0.00 | ST plan; labelling plan; L1 owner decision 2026-11-25 |

## Blockers of the product path

1. **Ball detector.** Soccana weights, Ultralytics AGPL, SoccerNet in training.
2. **Line segmenter.** `train_59.pt`, no licence, trained on SoccerNet-Calibration. Synthetic frames alone did not carry; the next arm (real frames with drawn lines) has no round values yet.
3. **Touch classifier and ranker.** Trained on SoccerNet touch labels; retraining needs hand-labelled touches on other footage.
4. **Training footage: decided 2026-11-25.** SoccerTrack v2 is the product's footage, every match, training and evaluation. Wyscout (Hudl's terms forbid training) and the streams (YouTube's terms forbid the download) are research only. Own footage is left out for now. Still open: the players' consent scope of SoccerTrack v2, and the follow-cam clips. Consequence: a product for broadcast footage has no training source.
5. **Legal reading** of the SoccerNet NDA and the team's answers before any commercial use.

Blockers 1 to 3 share the open L1 task "one labelling plan for all models (boxes, pitch lines, touches)", now on SoccerTrack v2. Part of its labels exist already (positions, teams and pitch lines per frame, MOT boxes on part of one match, ball events); the plan counts what is missing.

## Open questions about the value, not the licences

- **A4:** the metric a coach would rank set pieces on does not rank like ground truth, and corners do not rank on any metric. The plan points at the team split.
- **First contact** on the pipeline ball does not beat "always the defending side".
- **Passes** miss the precision bounds set before the run.

None of these needs a build to be answered first; each needs a decision on what the product promises.

## Waiting for the owner

- SoccerTrack v2: phase 0 done 2026-11-27 (nine matches fetched, step 0 for all ten; 117093's MOT offset is *d* = 0, not step 1b's 1, owner 2026-11-27); step 4 on 117093 run (2026-11-26): no keypoint-only calibration reaches the bound against GSR; the owner's clicked marks agree with the keypoints (2.6 px) and put GSR about 2.5 m off in the middle, so a keypoint calibration is good to about 0.8 m against the picture. Owner 2026-11-26: step 4's bound against clicks (held-out marks, median at most 1.0 m); on 117093 alone 1.02 m (keypoints), informative; next: the train and val matches clicked (st2_marks_<match> configs); the follow-cam clips (use not decided); the consent scope stays UNVERIFIED, the authors not asked for now (owner, 2026-11-26).
- D1, a demo on SoccerTrack v2 (P1, D1, decided and built 2026-11-27): Pitch Control from the ground truth on the set pieces of 132877's 1st half, top views to send and panorama videos for live only, in `outputs/st2_demo/`. 12 set pieces, 3 of them near a box (2 corners, 1 free kick). Demand check decided 2026-11-27 (about 8 calls with academies, women's teams and the 2. Bundesliga; go on with the labelling if at least 3 of 8 have fixed-camera footage, would use it regularly and offer footage unasked). Waiting: the conversations.
- SoccerTrack v2, 2026-11-28: R3 met (T2 beats S2 on every line on the val match; the ball the weak line, 50%). Step 4 calibration from the owner's clicks met on the seven train and val matches (0.80 m), but 1 to 4 m at goal marks and penalty spots. Next: T2 into the panorama configs; the test matches labelled with T2 seeds; a better ball and a calibration accurate in the box.
- SoccerTrack v2, step 5b (2026-11-28): R3 on the two test matches **not met**, goalkeeper recall 0.71 against 0.80 (128057's goalkeeper in black is called referee); players 0.97, ball 0.50, both over S2. Owner chose (c): T2 into the chain, the goalkeeper by a rule (step 6). Step 6a run 2026-11-28: T2 better than S2 in the chain on both test matches; the calibration decides the error (no arm right on both; against GSR, which has its own error). Step 6b run 2026-11-29: **not met**; the rule mends 128057 (goalkeeper recall 0.52 to 0.81), but on 132831 T2 calls the yellow-kit field players goalkeepers (precision 0.59): T2's goalkeeper class reads kits. Proposed: the goalkeeper role decided in the team stage, not by the detector. Step 7 (team stage on T2's boxes, goalkeeper by kit per track) run 2026-11-29 on 117093 and 118578: **fails** (goalkeepers 0.34 and 0.44, Pitch Control 0.16 to 0.28 above GSR's teams); stopped before the test matches. Step 8 drafted 2026-11-29: a learned team embedding (own small CNN, trained on the seven train matches with GSR's sides within a frame), the goalkeeper as the track far from both team clusters in it; values set by the owner the same day, as proposed. Stage A run 2026-11-29: **gate not met**, on 117092 alone (the night match of the other geometry: field purity 0.69 against HSV's 0.88); on the six others and on 118578 the learned feature is as good or better (goalkeeper AUC 0.98 to 1.00). Stopped before the chain. Decision (b) (more low-light and small-box augmentation, stage A again) run the same day: **gate not met again** (field purity 0.937 against HSV's 0.959), but goalkeepers clearly better than HSV (AUC 0.991 against 0.946). Owner chose (c) (teams by HSV, goalkeepers by the learned feature): on 118578 **the gate is missed** (goalkeepers 0.62 against 0.85, Pitch Control +0.086 against +0.05; field players 0.907 met), though better than step 7 everywhere (picks 0.99 precise, recall 0.45 against 0.24, defender vote right in both halves). Stopped before the test matches. Diagnosis: the feature works per box; the chain's tracks (fragments, identity switches) and the calibration at the goals limit it. **Step 8 closed** (owner, 2026-11-29): the chain's teams stay GSR's (a stand-in, not a product function). Step 9 (teams checked by a person per set piece, owner's values) run 2026-11-29: **not met on either test match**. About 20 to 30 s per set-piece frame (8 to 11 min per match); goalkeepers found 85% to 89% after the check, but their side was scored against an instruction the tool never gave (GK_A = goalkeeper of team A); field players hardly changed and stay 0.93 and 0.76 against GSR; on 132831 31% of GSR's players have no box within 3 m. Step 9b (goalkeeper as a role, side per half, labels explained, scored on image boxes; 118578 and 118577) run the same day: **not met** (field purity 0.96 against 0.98, goalkeeper precision 0.95; partly GSR's own error at crowded set pieces), but 13 to 15 s per set piece, goalkeeper team 1.000, Pitch Control from the checked teams as close to GSR's as with GSR's teams. Owner 2026-11-29: recorded as usable for now (analyst check per set piece, about 5 min per match); M4 not ticked. The chain's teams stay GSR's.
- Whether broadcast stays a product goal at all, given that it has no training source now.
- E1: which match; 25 fps and 520 frames *(proposed)*; the rule for a dead ball in a close-up (blocks task 5 part 2).
- L1 calibration, next arm: definitions and bounds of the round on real drawn lines.
- A4: what the product claims about ranking, given the result.
- The critical path below.

## Proposed critical path (proposal, not decided)

1. ~~Settle the training footage~~: done 2026-11-25, SoccerTrack v2.
2. ~~Run SoccerTrack v2 step 1~~: steps 1 to 3b run, inventory read and the dataset's split taken (2026-11-26). Step 3c (teams by track) run: no better. Step 3d run: k = 2 helps, the goalkeeper rule never fired (no trained goalkeeper class). Step 3e (goalkeepers by position) worse. Decided 2026-11-26: teams from GSR for Pitch Control (0.030 per grid point); teams and goalkeepers go into the labelling plan.
3. ~~Write the one labelling plan on SoccerTrack v2~~: decided 2026-11-26, `docs/plans/labelling-plan-soccertrack.md`. Phase 0 done 2026-11-27 (fetched, step 0 for all ten); phase 1 run 2026-11-27 (`st2_labels`: 2,398 frames, 52,756 player and goalkeeper boxes, every tie checked); the phase 2 pilot labelled 2026-11-27 (50 frames of 117093, about 56 seconds per frame, so about 37 hours for phase 2 against the estimate of 13 to 20; MOT persons kept as they are, three referees per frame added, the ball seeds a hint only); next: the owner's decision on how phase 2 goes on, and the clicks on the train and val matches (owner). It covered what exists, what is missing (ball boxes, person boxes outside the MOT frames, a goalkeeper class, team or kit labels from GSR's sides, touches), the split by match.
4. Label what is missing, then retrain in this order: detector with the ball, touch models; calibration measured on the fixed rig before a segmenter is retrained.
5. The chain end to end on a held-out SoccerTrack v2 match against its ground truth (M4).

Demos: no new demo until the chain is fully ours and commercially usable (owner, 2026-11-28; P1 plan, D1); D1 stays the page for the demand check. Alongside, as decisions only: A4 and what the product promises. Alongside, proposed: D1, the demo on SoccerTrack v2 from the ground truth, before the labelling hours of steps 3 and 4.

Parked until step 3 stands, proposed: new H, NB or ND variants, B6, and E1 (broadcast, research only now).

## Docs

| Doc | What | State |
|---|---|---|
| `docs/STATUS.md` | this page | kept current |
| `docs/licensing.md` | licence inventory, one row per model, dependency and dataset | kept current |
| `docs/plans/project1-pitch-control-plan.md` | P1: pitch control, A1 to A6, H1, L1 licensing, D1, milestones | A1 to A4, A6, H1 closed; A5 (M4), L1 and D1 open |
| `docs/plans/project2-touch-detection-plan.md` | P2: touches, B1 to B6, applications, NB, NC, ND | closed but for B6 (parked) |
| `docs/plans/soccertrack-v2-plan.md` | SoccerTrack v2, the panorama line of A5: steps 0 to 5, round R3 | active |
| `docs/plans/labelling-plan-soccertrack.md` | the one labelling plan on SoccerTrack v2 | active: test matches next |
| `docs/plans/product-e1-match-plan.md` | E1, one full broadcast match in | waits on the owner |
| `docs/runbooks/cvat.md` | CVAT install, start, stop | in use |
| `docs/runbooks/soccertrack-labelling.md` | the SoccerTrack v2 labelling tasks in CVAT | in use |
| `docs/archive/a6-detector-dataset.md` | A6 runbook | archived 2026-11-28 (A6 closed 2026-11-23) |
| `docs/archive/l1-detector-tracker-task.md` | L1 detector and tracker task | archived 2026-11-28 (done through A6) |

A new plan goes under `plans/`, a how-to under `runbooks/`; a doc whose work is closed and that nothing points to for current work moves to `archive/` with a dated note at its top.

## Keeping this page

Update it when a round closes, a blocker moves or the owner decides something: change the row, the date and the commit at the top. No numbers here that are not in a plan.
