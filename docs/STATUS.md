# Status

Updated 2026-11-25, `main` at `4f43561`. Two commits not yet merged are counted where marked (branch `feat/soccertrack-step-1`).

This page only points. The plans hold every definition, number and decision: `docs/plans/project1-pitch-control-plan.md` (P1 below), `docs/plans/project2-touch-detection-plan.md` (P2), `docs/plans/product-e1-match-plan.md` (E1 plan), and the licence inventory `docs/licensing.md`. If this page and a plan disagree, the plan is right and this page is out of date.

Every number measured on SoccerNet frames describes the research pipeline, not a product.

## In short

The research pipeline is built and measured: pitch control, touch detection and the applications run end to end, also without ground truth (NB, NC, ND), and the goldens hold. The product path is not: every trained part is research only, blocked or UNVERIFIED, and they share one root cause, the lack of labels on footage the product may be trained on. Two results also question the value claim itself (A4 ranking, first contact on the pipeline ball).

## Where each part stands

| Part | State | Product verdict | Last result | Plan |
|---|---|---|---|---|
| Pitch control, A1 to A3 | implemented | own code clean; inputs below | clip MAE mean control 0.105, in the box 0.162 (31 clips); box bias +0.137, +0.012 with GT teams | P1, A1 to A3 |
| Ranking test, A4 | measured, **not passed** | n/a | `pc_in_box` median Spearman 0.22, top-3 overlap 0.99 of 3 (chance 0.9); free kicks on `pc_mean` 0.83, corners 0.16 to 0.24 | P1, A4 |
| Touch detection, B1 to B5 | implemented | **blocker**: trees trained on SoccerNet labels | ±5 frames, pipeline ball, GT boxes: precision 74.7%, recall 75.4% | P2, B1 to B5 |
| Applications | implemented | as their inputs | passes miss their bounds; first contact on the pipeline ball 15 of 27, below the trivial baseline (19) | P2, Applications |
| Chain without GT (NB, NC, ND) | implemented, ND closed | as its parts | ND, RF-DETR players with RF-DETR Keypoint pose: touch F1 73.4, right player 82.6% | P2, NB, NC; ND |
| Video input, A5 part 1 | implemented | n/a | round trip on 8 clips holds; Pixabay smoke test runs, calibration wrong | P1, A5 |
| Milestone M4 (measured error profile off SoccerNet) | **open** | n/a | waits for labels on other footage, or E1 as a first hand check | P1, Milestones |
| Player detector, A6 and L1 | decided: RF-DETR, option (b) | S2 weights **research only** (Soccana pseudo-labels; Wyscout training clips, see blockers) | R2 not met (player recall, `pc_at_ball`), ahead on the ball | P1, A6 and L1 |
| Ball detector | Soccana on tiles | **blocker** (no licence, AGPL base, SoccerNet in training) | ND step B: the full-frame RF-DETR ball missed the resting ball at most corners | E1 plan; L1 |
| Pose | RF-DETR Keypoint Preview | UNVERIFIED (COCO images) | L1 pose round 2 passed: F1 −1.6, right player +0.8 against Body7 | P2, L1 pose round 2 |
| Line segmenter | TVCalib `train_59.pt` | **blocker** | own synthetic-only segmenter not met: median 5.00 m against 0.66 m, 50% of frames failed | P1, L1 calibration round |
| E1, one full match | tasks 1 to 4 and task 5 part 1 done | research only (as its parts) | `match:` run kind, the run and the demo open | E1 plan, Tasks |
| SoccerTrack v2, A5 check | step 0 done; step 1 built (unmerged branch), not run | CC BY 4.0, consent scope UNVERIFIED | none yet | P1, A5, SoccerTrack v2 |

## Blockers of the product path

1. **Ball detector.** Soccana weights, Ultralytics AGPL, SoccerNet in training.
2. **Line segmenter.** `train_59.pt`, no licence, trained on SoccerNet-Calibration. Synthetic frames alone did not carry; the next arm (real frames with drawn lines) has no round values yet.
3. **Touch classifier and ranker.** Trained on SoccerNet touch labels; retraining needs hand-labelled touches on other footage.
4. **Training footage.** The owner decision of 2026-11-24 makes the footage in hand usable for now, rights unread. New on 2026-11-25 (unmerged branch): Hudl, Wyscout's owner, forbids training models on its content; the Wyscout row reads "UNVERIFIED, likely Blocks" for training, and S2 inherits that. The streams' terms are still unread.
5. **Legal reading** of the SoccerNet NDA and the team's answers before any commercial use.

Blockers 1 to 3 share the open L1 task "one labelling plan for all models (boxes, pitch lines, touches)". Blocker 4 decides on which footage that plan can run.

## Open questions about the value, not the licences

- **A4:** the metric a coach would rank set pieces on does not rank like ground truth, and corners do not rank on any metric. The plan points at the team split.
- **First contact** on the pipeline ball does not beat "always the defending side".
- **Passes** miss the precision bounds set before the run.

None of these needs a build to be answered first; each needs a decision on what the product promises.

## Waiting for the owner

- Training footage after the Hudl note: Wyscout clips, streams, SoccerTrack v2 (CC BY 4.0, panoramic) or its follow-cam clips (use not decided).
- E1: which match; 25 fps and 520 frames *(proposed)*; the rule for a dead ball in a close-up (blocks task 5 part 2).
- L1 calibration, next arm: definitions and bounds of the round on real drawn lines.
- A4: what the product claims about ranking, given the result.
- The critical path below.

## Proposed critical path (proposal, not decided)

1. Settle the training footage (decision, no build).
2. Write the one labelling plan on that footage: player and ball boxes, pitch lines, touches.
3. Label, then retrain in this order: detector with the ball, line segmenter (real-lines arm), touch models.
4. E1 on one full match, on whatever parts are clean by then.

Alongside, as decisions only: A4 and what the product promises.

Parked until step 2 stands, proposed: new H, NB or ND variants, SoccerTrack v2 beyond step 1 (step 1 is built; running it is cheap), B6.

## Keeping this page

Update it when a round closes, a blocker moves or the owner decides something: change the row, the date and the commit at the top. No numbers here that are not in a plan.
