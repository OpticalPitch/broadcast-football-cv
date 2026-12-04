# OpticalPitch: active plan

Last updated: 2026-12-04. Audit baseline: `d1ce5cd`. Last reviewed main: `6d29029`.

Reference: `audits/opticalpitch-bfcv-audit-2026-12-02.md` holds the findings (W1 to W10, C1 to C3, H1 to H3), target architecture, phases and sources. It describes `d1ce5cd`, not current code. Read only the sections a task needs. Where it conflicts with this file or current HEAD, current HEAD wins, then this file.

Before acting, check current HEAD, repository instructions, local changes and available artifacts.

## 1. Next: analyst conversation with the Tsukuba B briefing

**Status: proposed, owner to confirm.** The Tsukuba B briefing over 118578 and 118576 is delivered (section 2), with two recurring observations. The next step is section 4's analyst conversation, using that briefing. The steps below are the recipe for adding a match to a briefing; the evidence rules and constraints apply to every briefing.

### Adding a match to a briefing

1. Add `st2_review_<match>_corners` and `pilot_<match>_corners`, copied from the 118576 pair (a match without an 8-class file) or the 132831 pair (with one). Run the review, then the owner's team check. In the check, Shift+click on the feet adds a player the detector missed (`x` removes one); a confirmed review is reopened with `bfcv teams <review> --recheck corner`. Record hands-on time (a re-check is timed apart).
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
- Box counts are lower bounds. Against GSR, defenders in the box were undercounted by 1 to 3 in 13 of 21 Tsukuba B corners at first. After the owner's re-check (players added, some boxes relabelled), 6 of 21 remain (detector boxes alone: 11 of 21). Attackers are within 1 in 20 of 21 usable corners; the exception, 118578 `1st/03` (a short corner, usable only since the re-check), shows 6 attackers in the box against GSR's 4. Claim attackers in the box only (±1); show defenders, six-yard counts and box control without claims, until the owner decides otherwise.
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

## 2. Delivered so far

| Area | Evidence and scope |
|---|---|
| Product and research separation | Separate CLIs, dependency groups, workspace paths, product configs, import checks. [PR 186](https://github.com/OpticalPitch/broadcast-football-cv/pull/186) |
| Fixed-camera correctness | Frame locking, tile seam handling, team-aware linking, integrated space control (ball arrival estimated, zero player velocity at the kick), calibration checks, pilot library. [PR 187](https://github.com/OpticalPitch/broadcast-football-cv/pull/187), [PR 188](https://github.com/OpticalPitch/broadcast-football-cv/pull/188) |
| Runtime and cache | Match 118578, 20 set pieces, 7 after-kick analyses, M5 Pro/MPS: cold median 1,872.9 s to 1,389.2 s, warm report 43.1 s. Seek is default, tile batch size 1. Cache uses name, size and hashes of first and last MiB. [PR 189](https://github.com/OpticalPitch/broadcast-football-cv/pull/189) |
| CI | Research job installs the RF-DETR group and runs real ByteTrack tests. Hosted real-detector coverage requires pinned weights. [PR 190](https://github.com/OpticalPitch/broadcast-football-cv/pull/190) |
| Opponent briefing | `corner_briefing` writes `briefing.html` and `corners.csv` for one to three matches. Match 132877 checked for Tsukuba B2: three recorded corners, two usable. Cross-match behaviour tested with fixtures only. [PR 191](https://github.com/OpticalPitch/broadcast-football-cv/pull/191) |
| Pilot reports for the briefings | `pilot_118578_corners` and `pilot_132831`. Sides per half from the confirmed goalkeepers, recorded in `run.json`. The taking team of all 17 corners matches the event feed. [PR 193](https://github.com/OpticalPitch/broadcast-football-cv/pull/193) |
| Painted-line check | `bfcv lines <review>` and a `line_check.json` per run: offset of each painted line from the calibration, in metres per half; flags above `max_m: 3.0` (set by eye, not tuned). 132831: far touch line 8.7 m (1st) and 8.8 m (2nd) off, so its far-side positions are unreliable. Other reviews: 0.5 to 1.8 m. [PR 194](https://github.com/OpticalPitch/broadcast-football-cv/pull/194) |
| Tsukuba C1 briefing (closed 2026-12-04) | 118578 and 132831, real footage, at `6d29029`. Recorded C1 corners in footage: 2 and 1 (2 more in 132831's extra period, outside the footage). All 3 usable after the owner's re-check (417 s). Sides: 118578 2 of 2 right (positions); 132831 1 of 1 right, inferred from event feed and clip, not analyst-confirmed. Recurring observations: none (the rule cannot pass with 1 corner in 132831). Clip links and timestamps verified. Internal only. Its box counts were undercounts per GSR (118578: 6 v 8 is 6 v 9, 4 v 7 is 5 v 9); after the 118578 re-check (2026-12-04) the briefing shows 6 v 8 and 5 v 9. Print defect fixed: the side summary now has its own page. Details in local `outputs/briefing_tsukuba_c1/RETURN.md` |
| Tsukuba B briefing (2026-12-04) | 118578 and 118576, real footage. New configs `st2_review_118576_corners`, `pilot_118576_corners`. Review 409 s; line check 0.9 / 0.8 m; owner team check 1,041 s for 13 corners. Recorded Tsukuba B corners: 9 and 12, matching the event feed; usable 8 and 12. Tags drafted from the event feed, confirmed by the owner (time not recorded). Recurring: from the left, cross aimed central (2 of 5, 2 of 7); from the right, delivery lands in the six-yard box (4 of 4, 2 of 5). Short corners: 1 of 9 (118578) and 5 of 12 (118576), not recurring. Re-checked by the owner on 2026-12-04 (players added, some boxes relabelled), then reports and briefing re-run: 118578 `1st/03` is usable now (no team over 11), so usable 9 and 12. The briefing's "across matches" now needs 2 corners from the side in each of 2 matches. Print fixes: clips at most 3 per page, inventory at most 9 rows, tags on their own page (the 5th clip and 3 rows had been cut). Internal only. Details in local `outputs/briefing_tsukuba_b/RETURN.md` |

## 3. Open audit items (not part of the current task)

"Verify" means the delivery notes do not show the item either way. Check current source before treating it as open or done.

| Item | Status |
|---|---|
| W3 space control | Integrated model delivered. Measured player velocities not used |
| W4 calibration | Checks delivered, plus the painted-line check (PR 194). Verify regularisation, leave-one-out refusal, drift check. 132831 keypoints need far touch line marks in both halves |
| W5 linking | Team constraint delivered. Verify appearance cost and global assignment |
| W6 kit colour | Open |
| W7 cache staleness | Verify that the key covers weights, tile config and threshold. Video hashing is partial (first and last MiB) |
| W8 variable frame rate | Open. A sequential decoder fallback alone does not establish correct time-to-frame mapping |
| W9 foot-point bias | Open |
| W10 throughput | Partly addressed (seek). Batching stays at 1 |
| Detector recall at corners | Open. Against GSR, the detector's boxes undercount defenders in the box by 1 to 3 in most corners (crowd at the goal). The team check can add a missed player ([PR 198](https://github.com/OpticalPitch/broadcast-football-cv/pull/198)): Shift+click on the feet, placed in metres by the review's calibration; nothing a club receives tells added players apart; `added_players` per set piece in `set_pieces.csv` and the total in the report's `run.json` are internal. `bfcv eval` writes `box_counts` (corner kicks, outfield, the crowded box) for `checked` and `checked_added`; before the re-check, `checked` reproduced the baseline (defenders undercounted by 1 to 3 in 7 of 9 Tsukuba B corners in 118578, 6 of 12 in 118576). Owner's re-check, 2026-12-04: 118578 5 players added, 682 s; 118576 6 added, 322 s. Tsukuba B corners, `checked` to `checked_added`: defenders undercounted by 1 to 3 in 6 to 4 of 9 (118578) and 5 to 2 of 12 (118576), so 11 to 6 of 21; defenders exact 10 to 15 of 21; attackers within 1 in 20 of 21 usable corners (118578 `1st/03`: 6 against GSR's 4), exact 13 to 16 of 21. Box test: ours as the report counts (box ends at the goal line), GSR also behind the goal line. Most re-check clicks cycled labels to come back round (157 clicks on detector boxes for 17 net changes). Briefings still claim attackers only (owner's decision pending) |
| Briefing print overflow | Rendered check delivered (branch `feat/print-overflow-check`): `corner_briefing`, the pilot report and `bfcv render` measure every page in headless Chrome and fail when content reaches past a page or into its footer; `print_check` in the run output and the report's `run.json`. Skipped without Chrome. Real data: Tsukuba B, B2 and C1 briefings and the 118576, 118578 corners and 132831 reports pass. Content clipped by an inner container that fits the page is not checked (none in the CSS today) |
| C2, H1 research code and training extra | Verify what a clean product install contains |
| Packaging details | Verify: unknown run kind raises, CUDA torch on Linux, dataset `source_licence` check, SBOM and licence gate |
| Line segmenter backbone licence | Verify |
| H3 native libraries | Track the macOS OpenCV/FFmpeg finding for the actual distribution artifact |
| Phase 0 gate | Verify: product lock free of AGPL/GPL, CI green with real detector |
| Phase 1 gate | Verify: scorecard on val 118578, no metric worse beyond noise, S2 or S4 improved. No result recorded |
| Release | Clean-install smoke test with real weights and cleared footage. Permitted footage uses for analysis, demos, delivery and training |

Keep unverified findings open. Distinguish implementation evidence from club validation.

## 4. Later: analyst validation and broadcast decision

**Analyst conversation (owner: Moritz).** Ask how the analyst selected corner clips for their last briefing. Show one clip and its kick-frame diagram (candidate: Tsukuba B, 118578 `2nd/01_corner`, 00:57, from the right, lands in the six-yard box; the briefing is `outputs/briefing_tsukuba_b/`, local). Record which observation they would use, what they would change, which preparation step it could shorten, and whether they want a briefing for an upcoming opponent.

**Before committing to broadcast phases 2 to 4.** Review every recorded attacking corner in two or three cleared broadcast matches. Record visibility of starting shape, runs and first contact separately, including camera cuts, occlusion and correction time.

- Prioritise calibration if alignment is a measured bottleneck for a useful output.
- Evaluate tactical zone changes on held-out matches.
- Prioritise tracking if continuous visible runs matter to the briefing. Measure missed players and wrong joins.
- Evaluate first contact against independent labels and report coverage.

Use the audit's architecture (3.2, 3.3) and effort estimates (3.4) to scope the selected experiment.
