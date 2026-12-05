# OpticalPitch: active plan

Last updated: 2026-12-05. Audit baseline: `d1ce5cd`. Last reviewed main: `3970d4b`.

Reference: `audits/opticalpitch-bfcv-audit-2026-12-02.md` holds the findings (W1 to W10, C1 to C3, H1 to H3), target architecture, phases and sources. It describes `d1ce5cd`, not current code. Read only the sections a task needs. Where it conflicts with this file or current HEAD, current HEAD wins, then this file.

Before acting, check current HEAD, repository instructions, local changes and available artifacts.

## 1. Next

**Status: proposed 2026-12-05, after section 2 closed.** Section 2 is done. What is left does not need more work on the SoccerTrack corners first: whether the briefing is useful is open, and only an analyst and broadcast footage settle that.

1. **Briefings on the fresh 118578 check: done 2026-12-05** at `3970d4b`. Real footage. `pilot_118578_corners` (11 s, `print check: ok`, 5 team players added in the report; the check's other 3 added boxes are referees), then the Tsukuba B and C1 briefings (2 s each, `print check: ok`, 21 and 3 usable corners as before). The PDF was not looked at (no PDF renderer on this machine); the print check passed. The recurring observations rest on tags and sides, which did not change, so both stand as written. Box counts in the briefings, opponent attackers v defenders, old check to fresh check (GSR):
   - Tsukuba B in 118578: `1st/02` 5 v 8 to 5 v 7 (5 v 8); `1st/04` 6 v 8 to 5 v 8 (5 v 8); `2nd/03` 6 v 7 to 6 v 8 (6 v 8); `2nd/04` 6 v 8 to 6 v 9 (6 v 9); `2nd/05` 5 v 8 to 6 v 8 (6 v 9); `2nd/06` 4 v 8 to 5 v 8 (5 v 9); `1st/03`, `2nd/01`, `2nd/07` unchanged. Attackers exact 5 to 8 of 9 (`1st/03` still 6 against 4); defenders undercounted in 4 to 3 of 9.
   - Tsukuba C1 in 118578: `1st/01` 6 v 8 unchanged (6 v 9); `2nd/02` 5 v 9 to 5 v 8 (5 v 9), one defender fewer than GSR now.
   - Old outputs kept locally as `outputs/{pilot_118578_corners,briefing_tsukuba_b,briefing_tsukuba_c1}.pre-w2/`.
2. **Analyst conversation (owner).** Section 5. It decides which outputs matter, and it fixes the go rule of step 3. Nothing else in this list tells us whether the product is useful.
3. **Broadcast feasibility experiment (approved 2026-12-04, waiting for footage).** Section 5. Needs from the owner: two or three broadcast matches with written rights for analysis and R&D, at least 20 corners, and kick times. No pipeline code.
4. **Release blockers.** C2: done ([PR 207](https://github.com/OpticalPitch/broadcast-football-cv/pull/207)). H3: decided 2026-12-05, the owner runs `bfcv` (clubs get outputs, not software), so the GPL codecs need no dependency change; recorded in `docs/licensing.md`. SBOM and licence allowlist: in CI (job `licences`, `tools/licences.py`, `docs/licensing.md`). Clean-install smoke test: passed 2026-12-05 (`tools/smoke_install.py`, local, real weights and footage; outputs identical to the checkout). Section 4.
5. **Later, with evidence only:** better team pre-labels and visibility in the crowd at the far goal (section 2, step 5), the larger lever for check time on hard frames. It needs a daylight match with a clean calibration. Of the matches with GSR, 128057 is the only one left, and it is a held-out test match: tuning pre-labels on it would leak, so use it once, for the final measurement, or get new footage. Also open: whether the free-kick coverage drop after W2 (section 2, step 6) reaches the report.

## 2. Done: correction workflow, then count reliability

**Status: approved by the owner 2026-12-04.** Planning review of 2026-12-04 (real footage, 118578 and 118576 corners against GSR) found that hands-on check time, not detector recall, is the best-evidenced cost: median 74 s per frame against the pass rule's 20 s, and 4.67 and 4.51 label actions per net change in the first checks (7.35 and 10.88 in the re-checks), because a click only cycles forward through five labels. The cause of the remaining box-count errors is not settled (section 4, "Detector recall at corners"), so no detector work starts before the adjudication below.

Order (each step after the previous one):

1. **Direct label keys and a timed change log** (branch `feat/direct-label-keys`). With the pointer on a box, `1` A, `2` B, `3` GK, `4` referee, `0` other (a key for a label the check's set lacks does nothing; step 9's set has `GK_A` and `GK_B`, so `3` does nothing there). Clicking, Shift+click and `x` unchanged. Each change logs `via` (click, key, add, remove) and `t` (seconds on the frame in its phase). A key to the label a box already has is a logged no-op: an action, never a change. `bfcv eval` adds `actions`, `actions_<via>`, `noop_keys`, `net_changes`, `actions_per_net_change`, `seconds_to_last_change_median`, for the check and the re-checks (`recheck_`) apart. Also fixed: a frame stays in its re-check after being confirmed again, so stepping back to it no longer counts as first-check time (118578's first-check figures hold 65.6 s and 18 changes from its re-check; `data/clicks/st2_review_118578_corners.before-recheck.json` has the clean values).
2. **Owner GUI smoke test, then 117092: done 2026-12-04, targets missed; 117092 is a poor test match.** Smoke test passed (clicks and keys, re-check phase after a step back). New configs `st2_review_117092_corners`, `pilot_117092_corners`. Review 596 s, 12 corners matching the event feed one to one (Tsukuba B 9: 1st/01 to 05, 2nd/01, 03, 05 short, 07; C1 3: 2nd/02, 04, 06; 8 more in the extra period, outside the videos). Line check: the attacked ends are off, 1st half right box 3.1 m (flagged), 2nd half left goal line 2.8 m; many lines not found (other camera, 3840 x 1906). Owner's first check with the keys, against the targets (118576 for comparison):
   - Actions per net change 3.27 (360 for 110), target 1.3 (118576: 4.51). Per box: changed by keys only 1.83, by clicks only 4.24. 25 no-op keys; after 19 of them the same box got another key. Frames 1 to 6: 3.9; frames 7 to 12: 1.7 (learning).
   - Median 116 s per frame, target 52 s (118576: 74 s); 2,040 s for 12 frames. Time goes to looking, not input: 2nd/04 took 466 s for 7 actions, 2nd/07 325 s for 11.
   - Player purity 0.69 (clear 0.89), target 0.98; box counts within 1 in 0.67 of team-frames. Not a reliable quality check here: 66% of image matches are ambiguous, the calibration is about 3 m off at the attacked ends, and 117092 is a training match.
   - Why: a night match under floodlights with glare; the attacked goal at the far end of the panorama, players about 25 px tall and stacked; HSV pre-labels split the teams poorly (pitch purity 0.55), so 110 net changes (64 between A and B), 9 per frame against 118576's 5.
   - The frame split (odd keys, even clicks) was not kept (55 clicks in key frames, 25 keys in click frames), so only the per-box comparison holds.
   - Conclusions: the keys cut the input per change as intended; on hard frames the cost is looking and poor team pre-labels, not input. 117092 does not go into the Tsukuba B briefing (calibration). A fair timing test needs a daylight match with a clean calibration; of the matches with GSR only 118578 (val), 128057 and 132831 (test) are held out, and 132831's calibration rules it out. Open: what the no-op keys were (owner).
3. **Visual adjudication: done 2026-12-04, by the owner.** It covers the remaining box-count discrepancies: 22 discrepant players in 13 team-frames of the 118578 and 118576 corners after the re-check, one cause per player, decided from crops. The sheet and the verdicts are local, in `outputs/adjudication_118578_118576/` (`adjudication.csv`, column `owner_cause`). The causes suggested on the sheet were script hints, not verdicts. The owner's causes:
   - Box line, 6 (all in 118578): 3 defenders whose box is 0.01 to 0.22 m behind the goal line, where GSR places them on it. Also 3 attackers within 0.3 m inside the front line whom GSR places 0.3 m outside it; the owner judged our box right.
   - GSR wrong, 5 (3 in 118576): no player where GSR has one, or a player GSR puts in the area who is clearly outside it.
   - "Filter", 4 (see the correction below).
   - Unclear, 4: the crowds of 118578 `2nd/05` and `2nd/06`. Two are our boxes without a GSR player. Two are GSR players whose box is labelled `other`, one of them probably set so in the check as an overlapping box.
   - Position, 2: a box placed wrong in a crowd.
   - Removed as `other`, 1: a real player.
   - No player was judged missed or merged.

   **Correction (2026-12-04, after the verdicts): the 4 "filter" verdicts rest on a wrong script hint.** In none of the 24 corner frames of either match did the report's duplicate filter (`duplicate_max_field: 10`) remove a box. Each of the four boxes is the defending goalkeeper's box, labelled `GK`, so the count leaves it out as a keeper. The sheet matched image feet without GSR's goalkeepers, so our keeper box was matched to a nearby GSR outfield player and was reported as dropped. Every time our keeper box is the nearest or second nearest box to GSR's keeper, 1.6 to 3.8 m in front of it. So the cause of these four defender undercounts is open: a defender near the keeper without a counted box (missed, merged into the keeper's box, or labelled `other`). In 118576 `2nd/01`, two boxes labelled `other` stand about 1.2 m from the keeper box, and the owner wrote "should be 1 team A and 1 team B", so that case is probably a removal as `other`. The other three need a second look with the keeper boxes marked.

   Consequences:
   - The adjudication gives no evidence for changing the duplicate filter.
   - Wrong removals as `other`: 1 confirmed, at most 6 more possible (the 4 keeper cases and the 2 unclear boxes labelled `other`). Step 5's condition is therefore not met so far.
   - The box line is the largest settled cause, so step 4 comes next.
   - GSR was wrong for 5 of the 22 players, so it is not ground truth for single players in a crowd. Counts within 1 stay the yardstick.
4. **Boundary uncertainty and harmonised definitions: done 2026-12-04** (below). The definition cannot be settled from GSR, and the within-1 counts the briefings claim do not depend on it.
5. **Overlap cue in the check: not built (owner, 2026-12-04).** The owner decided against a second look at the keeper cases, kept the `box_counts` definition as it is and did not ask for the overlap cue: step 3 gave no evidence of wrong duplicate removals by the report's filter. Candidate from step 2 for later: better team pre-labels and visibility in the crowd at the far goal (the larger lever for check time on hard frames).
6. **Phase 1 scorecard: measured 2026-12-05 at `8a02401`** (below). By the rule the gate fails on box coverage against GSR (free kicks); the owner accepted W2 as it is (2026-12-05), and the owner's fresh corner check shows no loss in box counts.

No detector retraining before step 3 is done.

**The timing comparison is confounded.** Step 2 compares a first check of a new match with first checks of other matches, made before the analyst knew the tool well; match, crowding and learning all differ. Re-checks are not comparable at all (frames already labelled, only errors left). Planned for the 117092 check (not kept, see step 2): alternate the input by frame (odd frames keys only, even frames clicks only, from the same pre-labels), and compare actions per net change and seconds per frame between the two halves of the frames. The `via` field of every change shows whether the split was kept. It still mixes frame difficulty, so report both halves' box crowding (players in the box) next to the times.

**Boundary uncertainty (step 4, analysis only, no tolerance in the product yet).** The penalty area is a closed set: `soccertrack_demo.in_area` counts a player on any of its lines, the goal line included, as in. The report and the GSR comparison differ: `pilot.evaluation._gsr_in_box` also counts GSR players behind the goal line within the area's width; ours does not. In the 2026-12-04 analysis three remaining 118578 defender undercounts were post defenders whose box sits within 0.2 m of GSR's position behind the line, and all three overcounts were players within 0.3 m of the front line (ours in, GSR's out by 0.3 m). Next: recompute both counts with the same definition, then a sensitivity analysis with a tolerance behind the goal line of 0, 0.1, 0.2, 0.3 and 0.5 m applied to both sides alike. Report all five; do not pick the value that best agrees with 118578 and 118576.

Results, 2026-12-04. Real footage: the owner's checks with added players (`checked_added`) of all 24 corner frames of 118578 and 118576, both teams' corners, so 24 defending and 24 attacking team-frames. This is more than the 21 Tsukuba B corners above. `bfcv eval` writes the five tolerances as `check: box_counts_goal_line` (metrics `behind_<t>m/...`, for `checked_added`). The report's box and the `box_counts` rows are unchanged. Counts of team-frames:

| Definition | Defenders: under / over / exact / within 1 | Attackers: under / over / exact / within 1 |
|---|---|---|
| As now (ours end at the goal line, GSR's also behind it) | 7 / 0 / 17 / 23 of 24 | 3 / 2 / 19 / 23 of 24 |
| Both alike, 0 m behind | 6 / 4 / 14 / 23 | 3 / 3 / 18 / 23 |
| 0.1 m | 4 / 4 / 16 / 23 | 3 / 3 / 18 / 23 |
| 0.2 m | 4 / 4 / 16 / 23 | 3 / 3 / 18 / 23 |
| 0.3 m | 3 / 4 / 17 / 23 | 3 / 3 / 18 / 23 |
| 0.5 m | 3 / 4 / 17 / 23 | 3 / 3 / 18 / 23 |

- **GSR's positions are on a grid.** In the dataset's labels, every `bbox_pitch` position lies on a grid of 1 % of the pitch: 1.05 m along it and 0.68 m across. Near the right goal line the only values are 103.95, 105.00 (the line) and 106.05 m. GSR therefore cannot decide which side of a line a player within about 0.5 m of it stands on. This was not known before (2026-12-04).
- Because of the grid, all five tolerances count the same GSR players. Only our boxes move between them: the 3 adjudicated goal-line boxes, 0.01, 0.04 and 0.22 m behind the line, count from 0.1 or 0.3 m. Going from the current definition to any common one drops 8 GSR players placed 1.05 m or more behind the line, in 7 team-frames. That turns 4 defender frames into overcounts and 1 exact attacker frame into an overcount.
- The 3 attacker overcounts "within 0.3 m of the front line" are the grid too. The front line is at 88.5 m, and the nearest GSR value is 88.2 m. The owner's verdict "our box is right" stands, and GSR cannot contradict it.
- Within 1 is 23 of 24 for both roles under every definition. Only exact counts move: 14 to 17 of 24 for defenders.
- Recommendation: keep the report's box as it is (closed, ending at the goal line), and add no tolerance to the product. The definition shifts exact counts by up to 3 of 24 defender frames, below what GSR can resolve. Keep the claims at ±1. Changing the `box_counts` default to a common definition is the owner's decision: it would move the baseline numbers above without making them more accurate.

**Phase 1 scorecard (step 6, 2026-12-05).** Val 118578, real footage, everything scored with the eval code at `8a02401`. Baselines: tracklets `11b90272` (2026-12-01), the two reviews' pre-labels made at `da0e916` and `ca67697` (both before W2), marks `591338af`. The scorecard command (roadmap B0) was never built: S1 (recall against MOT boxes) and S6 (ball) have no config, so the gate covers what the configs score. Gate rule (audit Phase 1): no metric worse beyond noise (0.01 for rates and control, 0.1 m for distances), and S2 or S4 better.

| Change, how isolated | Result |
|---|---|
| W4, `st2_marks_118578` (S3) | Unchanged, all 69 rows identical. W4 runs on the club review only |
| W5 alone, old tracks scored at HEAD (S4) | Identical to the baseline in every row. `st2_tracklets_118578` passes no teams and no kit features, so only the Hungarian assignment is new, and it picks the greedy links. The team constraint and kit cost (pilot after-kick, `appearance_weight` 0.5) are not on the scorecard |
| W3 alone, old pre-labels and checks, eval at `9bacd09` against HEAD (S8) | Box control, checked, grid median 0.050 to 0.043; worst change +0.004 (`pc_mae_box_left_p90`, pre-labels). GSR's reference control uses the same model, so this is agreement with a changed reference, not accuracy |
| W2 and HEAD tracking, fresh detections, 20 free-kick windows (S4, coverage) | Boxes per frame 22.9 to 22.4. Linked ids per GSR player: pitch 1.79 to 1.58, box 3.58 to 3.12; switches per player in the box 6.56 to 5.73. **Coverage within 2 m of GSR worse: box 0.611 to 0.592 (linked), 0.626 to 0.601 (filled); pitch 0.570 to 0.565** |
| W2, fresh pre-labels, no analyst involved (S5, S8) | Free kicks: image purity 0.949 to 0.956 (clear 0.954 to 0.967), box control grid p90 0.209 to 0.134. Corners: pitch purity 0.72 to 0.78; image goalkeeper recall 0.73 to 0.67, precision 0.89 to 0.80 |
| W2, owner's checks carried to the fresh boxes (S5, S7) | Not measurable fairly. Labels carried by IoU (at least 0.5, one to one; a dropped team box passes its label to a surviving twin labelled `other`, 5 cases at corners). Corners: in-box counts move by 1 in 9 of 22 team-frames, both ways; defenders exact 6 to 4 of 11, within 1 11 to 10 (`checked_added`; corrected 2026-12-05 from doubled figures, by halving: the before values then match the eval at `8a02401`, the carried run's own results were not kept). Gains come from fresh boxes the owner never saw (one duplicates a player the owner added by hand); losses from boxes W2 dropped |

- What W2 drops (29 boxes with a team label across both reviews, crops inspected): mostly the narrow seam-cut half box beside a full box on the same player, a correct removal. In the crowd at the goal some dropped boxes may carry a second, partly hidden player: in 6 of the 29 the owner had labelled the dropped box and the box it overlaps as different teams. The crops cannot settle it.
- Verdict under the rule: S4 improves, but box coverage drops by 0.019 to 0.025, beyond 0.01, so **the Phase 1 gate is not met**. The coverage is against GSR within 2 m; the roadmap's reference decision (2026-12-01) wanted S2 against clicked marks, which has no config, and GSR's positions are on a 1.05 by 0.68 m grid. The coverage drop and the 6 opposite-team overlaps point the same way, so it should not be dismissed as reference error.
- Part of the S4 gain is mechanical: a duplicate box made a second track on one player. That gain is real for the product (a duplicate is a double-counted player), but it does not show better tracking.
- Owner decision (2026-12-05): **W2 stays as it is.** The owner then checked the 11 corner frames of `st2_review_118578_corners` again on the fresh pre-labels (one pass, no re-check). The fresh pre-labels replaced the old ones; the old ones are in `outputs/st2_review_118578_corners.pre-w2/` and the old check in `data/clicks/st2_review_118578_corners.pre-w2.json` (local). The next runs of `pilot_118578_corners` and of the Tsukuba B and C1 briefings read the new check.
- New check against the old one (old: check and re-check, old boxes; new: one check, fresh boxes; the analyst knew the frames, so the time is not comparable). With added players (`checked_added`), 22 team-frames: within 1 21 to 21, exact 13 to 16; defenders (11 team-frames) within 1 11 to 11, exact 6 to 6; attackers (11) within 1 10 to 10, exact 7 to 10. (Corrected 2026-12-05: the per-role figures first written here were doubled.) Pitch purity 0.862 to 0.857, box control grid p90 0.052 to 0.060 (both within 0.01). Labels alone (`checked`, image-matched): purity 0.866 to 0.837, clear 1.000 to 0.989, goalkeeper recall 1.00 to 0.92 (2nd/56737: GSR's keeper has a box labelled A, in a crowd where the box's foot is near players of both teams). Players added: 8. Hands-on 1,120 s, 2.22 actions per net change (old check without the re-check: 1,191 s, 4.67).
- Reading: the 6 possible hidden players W2 drops at corners do not show in the checked box counts; the analyst adds missed players in the check. The label-only purity drop compares two separate checks of unequal effort (old 1,872 s with the re-check), not the pipeline. The free-kick coverage drop (0.02 against GSR within 2 m) stands as measured; nobody has checked whether it reaches the report.
- Local artifacts (not committed): `outputs/eval/st2_tracklets_118578__8a024019cd1d.parquet` (fresh tracks; the W5-only scoring at the same commit was overwritten, it matched the baseline exactly), `outputs/eval/st2_review_118578{,_corners}__8a024019cd1d.parquet` and `st2_marks_118578__8a024019cd1d.parquet` (old pre-labels at HEAD), fresh pre-labels in `outputs/phase1_fresh/`, old tracklet run in `outputs/st2_tracklets_118578.pre-w2-20261201/`. The fresh tracklet run took 2,140 s and 1,338 s per half on MPS, with the review pre-labels running alongside for part of it (not a timing measurement).

**In parallel (owner-led, not waiting for the steps above):** the analyst conversation (section 5) and the broadcast feasibility experiment (section 5).

The steps below are the recipe for adding a match to a briefing; the evidence rules and constraints apply to every briefing.

### Adding a match to a briefing

1. Add `st2_review_<match>_corners` and `pilot_<match>_corners`, copied from the 118576 pair (a match without an 8-class file) or the 132831 pair (with one). Run the review, then the owner's team check. In the check, a number key sets the label of the box under the pointer (`1` A, `2` B, `3` GK, `4` referee, `0` other) and a click cycles it; Shift+click on the feet adds a player the detector missed (`x` removes one); a confirmed review is reopened with `bfcv teams <review> --recheck corner`. Record hands-on time (a re-check is timed apart).
2. Run `bfcv lines st2_review_<match>_corners`. If a half exceeds `max_m`, do not brief on it. 132831 (far touch line 8.7 m off) is the example of what to avoid.
3. Resolve the opponent's A/B label per half from the report's `taking` and `attacks` columns, checked against the event feed (`raw/<match>_player_nodes.csv`, cornerKick rows by team name). The `team` field of the review's corner list is not the attacked end. Reconcile the review's corner list with the event feed's regular-half corners.
4. Compare the box counts with GSR at the kick frames, then run the pilot report and the `corner_briefing`. Reconcile every recorded corner, including skipped, excluded and unknown-side ones. Use the attacking team's view for left and right. Say which sides were confirmed and which were inferred.
5. Draft tags from the event feed; the owner or analyst confirms them on the clips. Trace each cross-match observation to examples from both matches. Keep observed starting shape, analyst tags and model estimates separate. Use up to five clips. Open each relative link from the HTML and verify event, match, half and timestamp.
6. Check that the run printed `print check: ok` (rendered overflow, every page; `skipped` means Chrome was not found), then look at the PDF. Reconcile HTML and CSV with the review inventory. Record automated runtime and hands-on review time separately, and mark any measurement that is unavailable.

### Evidence rules

- Report observations as counts (k of n per match and side). No percentages or tendency claims at this sample size.
- Call an observation "recurring" only with at least two examples on the same side in each match. Otherwise report it as seen, with its count.
- Zero supported recurring observations is a valid result.
- A side inferred by Claude (event feed, clip) is not an analyst side. Record it in the match note, not as `side:`, which prints "analyst".
- Box counts are estimates, subject to detection (missed or merged players in the crowd), calibration and foot-point error, and the box line (a player within about 0.3 m of a line can fall either side; GSR's positions, on a 1.05 by 0.68 m grid, cannot settle such a player either). They are not lower bounds: they undercount and overcount. Against GSR on the Tsukuba B corners of 118578 (owner's check on the fresh pre-labels, 2026-12-05) and 118576 (re-check of 2026-12-04), players added: defenders were undercounted by 1 or 2 in 5 of 21 (detector boxes alone: 11 of 21), exact in 16 of 21; attackers were within 1 in 20 of 21 usable corners and exact in 19 of 21, and 118578 `1st/03` overcounted by 2 (6 against GSR's 4, both players near the front line). That agreement is a result on these 21 corners of one dataset, not an accuracy guarantee for other footage. Claim attackers in the box only (±1); show defenders, six-yard counts and box control without claims. Defender claims stay off (owner, 2026-12-04).
- Tags drafted by Claude (from the event feed) enter the briefing only after the owner or analyst confirms them on the clips.
- The event feed's corner `x` is across the pitch from the attackers' view: near 1 is right, near 0 is left (13 of 13 agreed with sides from positions in 118578 and 132831).

### Return

- Exact commands, commit, configs and local output paths.
- Per-match coverage, with overlapping coverage categories identified.
- Manual corrections.
- Up to three supported observations with event references.
- Which checks used real footage and which relied on fixtures.
- An example cleared for external presentation, or a note that it is internal only.

### Constraints

- Keep private media and generated reports local. Do not commit them.
- Do not start audit follow-ups or broadcast phases within this task, except for a defect that blocks the briefing.
- Do not repair the 132831 keypoints for this task.

## 3. Delivered so far

| Area | Evidence and scope |
|---|---|
| Product and research separation | Separate CLIs, dependency groups, workspace paths, product configs, import checks. [PR 186](https://github.com/OpticalPitch/broadcast-football-cv/pull/186) |
| Fixed-camera correctness | Frame locking, tile seam handling, team-aware linking, integrated space control (ball arrival estimated, zero player velocity at the kick), calibration checks, pilot library. [PR 187](https://github.com/OpticalPitch/broadcast-football-cv/pull/187), [PR 188](https://github.com/OpticalPitch/broadcast-football-cv/pull/188) |
| Runtime and cache | Match 118578, 20 set pieces, 7 after-kick analyses, M5 Pro/MPS: cold median 1,872.9 s to 1,389.2 s, warm report 43.1 s. Seek is default, tile batch size 1. Cache uses name, size and hashes of first and last MiB. [PR 189](https://github.com/OpticalPitch/broadcast-football-cv/pull/189) |
| CI | Research job installs the RF-DETR group and runs real ByteTrack tests. Hosted real-detector coverage requires pinned weights. [PR 190](https://github.com/OpticalPitch/broadcast-football-cv/pull/190) |
| Opponent briefing | `corner_briefing` writes `briefing.html` and `corners.csv` for one to three matches. Match 132877 checked for Tsukuba B2: three recorded corners, two usable. Cross-match behaviour tested with fixtures only. [PR 191](https://github.com/OpticalPitch/broadcast-football-cv/pull/191) |
| Pilot reports for the briefings | `pilot_118578_corners` and `pilot_132831`. Sides per half from the confirmed goalkeepers, recorded in `run.json`. The taking team of all 17 corners matches the event feed. [PR 193](https://github.com/OpticalPitch/broadcast-football-cv/pull/193) |
| Painted-line check | `bfcv lines <review>` and a `line_check.json` per run: offset of each painted line from the calibration, in metres per half; flags above `max_m: 3.0` (set by eye, not tuned). 132831: far touch line 8.7 m (1st) and 8.8 m (2nd) off, so its far-side positions are unreliable. Other reviews: 0.5 to 1.8 m. [PR 194](https://github.com/OpticalPitch/broadcast-football-cv/pull/194) |
| Tsukuba C1 briefing (closed 2026-12-04) | 118578 and 132831, real footage, at `6d29029`. Recorded C1 corners in footage: 2 and 1 (2 more in 132831's extra period, outside the footage). All 3 usable after the owner's re-check (417 s). Sides: 118578 2 of 2 right (positions); 132831 1 of 1 right, inferred from event feed and clip, not analyst-confirmed. Recurring observations: none (the rule cannot pass with 1 corner in 132831). Clip links and timestamps verified. Internal only. Its box counts were undercounts per GSR (118578: 6 v 8 is 6 v 9, 4 v 7 is 5 v 9); after the 118578 re-check (2026-12-04) the briefing showed 6 v 8 and 5 v 9; on the fresh check (2026-12-05) it shows 6 v 8 and 5 v 8. Print defect fixed: the side summary now has its own page. Details in local `outputs/briefing_tsukuba_c1/RETURN.md` |
| Tsukuba B briefing (2026-12-04) | 118578 and 118576, real footage. New configs `st2_review_118576_corners`, `pilot_118576_corners`. Review 409 s; line check 0.9 / 0.8 m; owner team check 1,041 s for 13 corners. Recorded Tsukuba B corners: 9 and 12, matching the event feed; usable 8 and 12. Tags drafted from the event feed, confirmed by the owner (time not recorded). Recurring: from the left, cross aimed central (2 of 5, 2 of 7); from the right, delivery lands in the six-yard box (4 of 4, 2 of 5). Short corners: 1 of 9 (118578) and 5 of 12 (118576), not recurring. Re-checked by the owner on 2026-12-04 (players added, some boxes relabelled), then reports and briefing re-run: 118578 `1st/03` is usable now (no team over 11), so usable 9 and 12. The briefing's "across matches" now needs 2 corners from the side in each of 2 matches. Print fixes: clips at most 3 per page, inventory at most 9 rows, tags on their own page (the 5th clip and 3 rows had been cut). Internal only. Details in local `outputs/briefing_tsukuba_b/RETURN.md` |

## 4. Open audit items (not part of the current task)

"Verify" means the delivery notes do not show the item either way. Check current source before treating it as open or done.

| Item | Status |
|---|---|
| W3 space control | Integrated model delivered. Measured player velocities not used |
| W1 kick frame | Implemented (`kick_frames`, PR 187), not enabled in any config, not validated. The corner reviews take their frames from the dataset's events, so it matters for club footage only |
| W2 tile seams | Implemented (PR 187), fixture tests only; no real-footage measurement |
| W4 calibration | Checks delivered, plus the painted-line check (PR 194). Prior refit, held-out refusal and drift check are on for the club review only. 132831 keypoints need far touch line marks in both halves |
| W5 linking | Implemented: Hungarian assignment, cross-team links forbidden, kit cost (`appearance_weight` 0.5, chosen, not tuned). Not validated (no ids-per-player rerun) |
| W6 kit colour | Open |
| W7 cache staleness | Implemented: `after_kick_v3` key covers the video fingerprint, frames, tiles, detector config (pinned `sha256` included) and kit model. Video hashing is partial (first and last MiB) |
| W8 variable frame rate | Partial. The seek reader refuses a VFR index and falls back to sequential decoding; `read_kicks` still assumes a constant frame rate. A fallback alone does not establish correct time-to-frame mapping |
| W9 foot-point bias | Open |
| W10 throughput | Partly addressed (seek). Batching stays at 1 |
| Detector recall at corners | Open. Against GSR, the detector's boxes undercount defenders in the box by 1 to 3 in most corners (crowd at the goal). The team check can add a missed player ([PR 198](https://github.com/OpticalPitch/broadcast-football-cv/pull/198)): Shift+click on the feet, placed in metres by the review's calibration; nothing a club receives tells added players apart; `added_players` per set piece in `set_pieces.csv` and the total in the report's `run.json` are internal. `bfcv eval` writes `box_counts` (corner kicks, outfield, the crowded box) for `checked` and `checked_added`; before the re-check, `checked` reproduced the baseline (defenders undercounted by 1 to 3 in 7 of 9 Tsukuba B corners in 118578, 6 of 12 in 118576). Owner's re-check, 2026-12-04: 118578 5 players added, 682 s; 118576 6 added, 322 s. Tsukuba B corners, `checked` to `checked_added`: defenders undercounted by 1 to 3 in 6 to 4 of 9 (118578) and 5 to 2 of 12 (118576), so 11 to 6 of 21; defenders exact 10 to 15 of 21; attackers within 1 in 20 of 21 usable corners (118578 `1st/03`: 6 against GSR's 4), exact 13 to 16 of 21. Box test: ours as the report counts (box ends at the goal line), GSR also behind the goal line. Most re-check clicks cycled labels to come back round (157 clicks on detector boxes for 17 net changes; addressed by section 1, step 1). Briefings claim attackers only; defender claims stay off (owner, 2026-12-04). Cause of the remaining errors not settled (analysis 2026-12-04, real footage, 24 corner frames): GSR's image boxes are projections, so in-box GSR players without a detector box are 13, 18, 38 or 89 of 324 at a matching radius of 40, 25, 18 or 12 px; 31 boxes labelled `other` sit on in-box GSR players, 30 of them overlapping a team box, and in 17 that team box matches a different GSR player (a real player possibly removed as a duplicate); in-box position difference to GSR median 1.21 m, p90 2.30 m. Visual adjudication (section 2, step 3) comes before any detector work |
| Briefing print overflow | Rendered check delivered (branch `feat/print-overflow-check`): `corner_briefing`, the pilot report and `bfcv render` measure every page in headless Chrome and fail when content reaches past a page or into its footer; `print_check` in the run output and the report's `run.json`. Skipped without Chrome. Real data: Tsukuba B, B2 and C1 briefings and the 118576, 118578 corners and 132831 reports pass. Content clipped by an inner container that fits the page is not checked (none in the CSS today) |
| C2 research code shipped | Done on branch `fix/c2-product-wheel`: the wheel holds exactly the product's import closure (lazy imports followed), 53 of 119 modules, plus the render assets; no `.DS_Store`. `bfcv-research` is gone: the research line runs from the source tree as `python -m bfcv.research_cli`. `tests/test_wheel.py` builds the wheel and checks its modules and its one script. `bfcv.video` lazily reached `bfcv.calibration` (TVCalib) through `VideoRunConfig`, which now lives in `bfcv.pipeline`; the firewall now follows lazy imports beyond the roots. The source distribution leaves the same files out |
| H1 training extra | Implemented: separate `train` group |
| Packaging details | Unknown run kind raises (`ConfigError`). Open until verified: CUDA torch on Linux, dataset `source_licence` check (none in the code), SBOM and licence allowlist: in CI since 2026-12-05 (job `licences`). `pyproject.toml` pointed to `docs/licensing.md`, which is archived (fixed separately) |
| Line segmenter backbone licence | Verify |
| H3 native libraries | Decided 2026-12-05 (owner): OpticalPitch runs `bfcv`; clubs receive outputs, not software, so no dependency change. Checked wheels: `opencv-python` bundles libx264 and libx265 (GPL) on macOS, not on Linux; PyAV (through `supervision`, not imported by `bfcv`) bundles them on both. The audit's "LGPL only" holds for the Linux OpenCV wheel only. Shipping the software to a club would need a legal review and other builds. `docs/licensing.md` |
| Phase 0 gate | Partial: no AGPL package in the product install (CI checks); the wheel ships the product only (C2); GPL codecs settled for self-operation (H3). SBOM and licence allowlist in CI (job `licences`). Open: real-detector CI (RF-DETR tests skip without weights) |
| Phase 1 gate | Measured 2026-12-05 (section 2, step 6). S4 improves (box ids per player 3.58 to 3.12); box coverage within 2 m of GSR drops 0.019 to 0.025 after W2, so the rule fails; the owner accepted W2. Owner's fresh corner check: box counts with added players equal or better (exact 13 to 16 of 22). S1, S2 (against marks) and S6 have no config |
| Clip encoding on Linux | Open (found 2026-12-05). Clips are written with OpenCV's `avc1` (H.264), else `mp4v`. The Linux OpenCV wheel has no H.264 encoder, so on a Linux server clips would be MPEG-4 Part 2, which most browsers do not play. On macOS they are H.264 (checked). Untested on Linux; resolve before report generation moves to a Linux server. `docs/licensing.md` |
| Release | Clean-install smoke test: `tools/smoke_install.py` (local; real weights, real footage, 118578 corners). Passed 2026-12-05: the wheel in a fresh venv with the locked `rfdetr` requirements reproduces the checkout's pre-labels and the report's `set_pieces.csv` exactly; review 361 s, report 13.5 s, `print check: ok`. Found: a workspace needs `weights/teams/` (goalkeeper feature model, a workspace path) next to `RFDETR_WEIGHTS_DIR`. Open: permitted footage uses for analysis, demos, delivery and training |
| Run provenance from a wheel | Open (found 2026-12-05). A wheel install writes `bfcv 0.1.0` as the commit in `run.json`; the version was never raised, so a report cannot be traced to its code. Options: raise the version and tag each deployment, or write the commit into the build |

Keep unverified findings open. Distinguish implementation evidence from club validation.

## 5. In parallel: analyst validation and broadcast feasibility

**Analyst conversation (owner: Moritz; does not wait for section 2).** Ask how the analyst selected corner clips for their last briefing. Show one clip and its kick-frame diagram (candidate: Tsukuba B, 118578 `2nd/01_corner`, 00:57, from the right, lands in the six-yard box; the briefing is `outputs/briefing_tsukuba_b/`, local). Record which observation they would use, what they would change, which preparation step it could shorten, and whether they want a briefing for an upcoming opponent.

**Broadcast feasibility experiment (approved 2026-12-04; no broadcast pipeline code).** Before committing to broadcast phases 2 to 4, review every recorded attacking corner in two or three broadcast matches the owner has written rights to use for analysis and R&D (no SoccerNet), at least 20 corners in all. Ideally one match also has the club's fixed-camera footage, as a reference for starting shapes.

- Owner provides: the footage and its rights, and kick times (event feed or typed).
- Per corner, recorded separately: starting shape at the kick (taker, box and six-yard box in frame; box players visible); runs (one continuous shot from 1 s before the kick to first contact); first contact (visible, ambiguous, not visible; team and zone); camera cuts, replays and close-ups from 3 s before to 4 s after the kick; occlusion; at least 4 non-collinear pitch keypoints within 1 s of the kick (can it be calibrated?); hands-on seconds per corner.
- Result: per briefing output (shape counts, delivery zone, tags, clip) the share of corners where it can be produced. Tags drafted from the event feed need no video.
- Provisional go rule, to be fixed after the analyst conversation has established which outputs matter: starting shape with at least 80% of box players visible in at least 70% of corners, and a calibratable frame in at least 70%. Only then scope audit Phase 2.

- Prioritise calibration if alignment is a measured bottleneck for a useful output.
- Evaluate tactical zone changes on held-out matches.
- Prioritise tracking if continuous visible runs matter to the briefing. Measure missed players and wrong joins.
- Evaluate first contact against independent labels and report coverage.

Use the audit's architecture (3.2, 3.3) and effort estimates (3.4) to scope the selected experiment.
