# OpticalPitch: active plan

Last updated: 2026-12-03. Audit baseline: `d1ce5cd`. Last reviewed main: `5d8ef036`.

Reference: `audits/opticalpitch-bfcv-audit-2026-12-02.md` holds the findings (W1 to W10, C1 to C3, H1 to H3), target architecture, phases and sources. It describes `d1ce5cd`, not current code. Read only the sections a task needs. Where it conflicts with this file or current HEAD, current HEAD wins, then this file.

Before acting, check current HEAD, repository instructions, local changes and available artifacts.

## 1. Current task: two-match corner briefing

Produce the first verified briefing for **Tsukuba C1** across matches **118578** and **132831**. Answer which attacking setups appear from each corner side, which observations recur across both matches, and which clips illustrate them. Start with the existing product workflow.

### Steps

1. Locate configs, review cards, checked labels, completed reports and media. Identify each artifact by its underlying match and config. Resolve the target team's A/B label separately in each half and record the source. PR 191 cites 11 and 6 analyst-checked corners. Reconcile these with the inventory and the team's actual attacking corners.
2. Reuse matching completed reports. Generate missing reports through existing entry points. Run the existing `corner_briefing` config kind on both matches.
3. Reconcile all recorded target-team corners, including skipped, excluded and unknown-side events. Use the attacking team's perspective for left and right. State which sides were confirmed and which were inferred. Write "recorded corners" unless completeness was verified for that match.
4. Trace each cross-match observation to examples from both matches. Separate observed starting shape, analyst tags and model estimates. Use up to five representative clips. Open each relative link from the HTML and verify event, match, half and timestamp.
5. Check the print layout. Reconcile HTML and CSV with the review inventory. Record automated runtime and observed hands-on review time separately, and mark unavailable measurements. Fix the smallest reproducible defect if the workflow fails, then rerun the affected check.

### Evidence rules

- Report observations as counts (k of n per match and side). No percentages or tendency claims at this sample size.
- Call an observation "recurring" only with at least two examples on the same side in each match. Otherwise report it as seen, with its count.
- Zero supported recurring observations is a valid result.

### Return

- Exact commands, commit, configs and local output paths.
- Per-match coverage, with overlapping coverage categories identified.
- Manual corrections.
- Up to three supported observations with event references.
- Which checks used real footage and which relied on fixtures.
- An example cleared for external presentation, or a note that it is internal only.

If only one match is available, deliver a verified one-match output and name the missing artifact.

### Constraints

- Keep private media and generated reports local. Do not commit them.
- Do not start audit follow-ups or broadcast phases within this task, except for a defect that blocks the briefing.

## 2. Delivered so far

| Area | Evidence and scope |
|---|---|
| Product and research separation | Separate CLIs, dependency groups, workspace paths, product configs, import checks. [PR 186](https://github.com/OpticalPitch/broadcast-football-cv/pull/186) |
| Fixed-camera correctness | Frame locking, tile seam handling, team-aware linking, integrated space control (ball arrival estimated, zero player velocity at the kick), calibration checks, pilot library. [PR 187](https://github.com/OpticalPitch/broadcast-football-cv/pull/187), [PR 188](https://github.com/OpticalPitch/broadcast-football-cv/pull/188) |
| Runtime and cache | Match 118578, 20 set pieces, 7 after-kick analyses, M5 Pro/MPS: cold median 1,872.9 s to 1,389.2 s, warm report 43.1 s. Seek is default, tile batch size 1. Cache uses name, size and hashes of first and last MiB. [PR 189](https://github.com/OpticalPitch/broadcast-football-cv/pull/189) |
| CI | Research job installs the RF-DETR group and runs real ByteTrack tests. Hosted real-detector coverage requires pinned weights. [PR 190](https://github.com/OpticalPitch/broadcast-football-cv/pull/190) |
| Opponent briefing | `corner_briefing` writes `briefing.html` and `corners.csv` for one to three matches. Match 132877 checked for Tsukuba B2: three recorded corners, two usable. Cross-match behaviour tested with fixtures only. [PR 191](https://github.com/OpticalPitch/broadcast-football-cv/pull/191) |

## 3. Open audit items (not part of the current task)

"Verify" means the delivery notes do not show the item either way. Check current source before treating it as open or done.

| Item | Status |
|---|---|
| W3 space control | Integrated model delivered. Measured player velocities not used |
| W4 calibration | Checks delivered. Verify regularisation, leave-one-out refusal, drift check |
| W5 linking | Team constraint delivered. Verify appearance cost and global assignment |
| W6 kit colour | Open |
| W7 cache staleness | Verify that the key covers weights, tile config and threshold. Video hashing is partial (first and last MiB) |
| W8 variable frame rate | Open. A sequential decoder fallback alone does not establish correct time-to-frame mapping |
| W9 foot-point bias | Open |
| W10 throughput | Partly addressed (seek). Batching stays at 1 |
| C2, H1 research code and training extra | Verify what a clean product install contains |
| Packaging details | Verify: unknown run kind raises, CUDA torch on Linux, dataset `source_licence` check, SBOM and licence gate |
| Line segmenter backbone licence | Verify |
| H3 native libraries | Track the macOS OpenCV/FFmpeg finding for the actual distribution artifact |
| Phase 0 gate | Verify: product lock free of AGPL/GPL, CI green with real detector |
| Phase 1 gate | Verify: scorecard on val 118578, no metric worse beyond noise, S2 or S4 improved. No result recorded |
| Release | Clean-install smoke test with real weights and cleared footage. Permitted footage uses for analysis, demos, delivery and training |

Keep unverified findings open. Distinguish implementation evidence from club validation.

## 4. Later: analyst validation and broadcast decision

**Analyst conversation (owner: Moritz).** Ask how the analyst selected corner clips for their last briefing. Show one clip and its kick-frame diagram. Record which observation they would use, what they would change, which preparation step it could shorten, and whether they want a briefing for an upcoming opponent.

**Before committing to broadcast phases 2 to 4.** Review every recorded attacking corner in two or three cleared broadcast matches. Record visibility of starting shape, runs and first contact separately, including camera cuts, occlusion and correction time.

- Prioritise calibration if alignment is a measured bottleneck for a useful output.
- Evaluate tactical zone changes on held-out matches.
- Prioritise tracking if continuous visible runs matter to the briefing. Measure missed players and wrong joins.
- Evaluate first contact against independent labels and report coverage.

Use the audit's architecture (3.2, 3.3) and effort estimates (3.4) to scope the selected experiment.
