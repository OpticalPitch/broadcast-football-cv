# Project 1: Broadcast Pitch Control, Practical Version

Continuation of the MSc thesis pipeline as a lean, practical tool. The thesis repo (`soccernet-setpiece-vision`) stays frozen at tag `v1.0-thesis` as the graded reference. This project lives in a new repo.

## Principles

- Practical tool, not a thesis: no CRISP-DM structure, no report scaffolding, one way to run things.
- Every change is checked against a fixed eval set before it is merged. Few metrics, each tied to a practical question.
- Honest status wording: "validated proof-of-concept" until the ranking test (A4) passes.

## Known Issues (from thesis evaluation)

1. `pc_in_box` sign inversion in the penalty area, clip-level bias about +0.204
2. Autonomous ball positioning in only 21/33 clips
3. Zero-velocity assumption
4. Only tested on one broadcast source
5. Weak cross-clip ranking; pipeline does not beat the GT-mean baseline at frame level

## Constraints

- Ultralytics YOLO is AGPL-3.0: keep detectors behind an interface so they can be swapped.
- SoccerNet data and weights trained on it: non-commercial use only.
- No broadcast frames in public material beyond the short clips SoccerNet approved; prefer pitch-view visuals.

## Step 0: Repo setup and migration

- [ ] Tag thesis repo `v1.0-thesis`, add a pointer to the new repo in its README header
- [ ] Correct the thesis README headline: ICC describes within-clip dependence, not pipeline vs GT agreement
- [x] Create new repo with this structure:

```
<repo>/
├── src/<pkg>/
│   ├── detection.py
│   ├── tracking.py
│   ├── team.py
│   ├── ball.py
│   ├── calibration.py     # TVCalib wrapper, cached homographies
│   ├── velocity.py
│   ├── pitch_control.py
│   ├── eval/              # small metric set, see Eval
│   └── cli.py             # run | eval | render
├── configs/               # one YAML per experiment
├── notebooks/             # exploration only, read outputs, no pipeline logic
├── tests/
├── docs/                  # TVCalib setup, data licensing
└── README.md              # what it does, current results, one quickstart
```

- [ ] Port `_pipeline_core.py` stage by stage behind simple interfaces (`Detector`, `Tracker`, `TeamAssigner`, `BallTracker`, `Calibrator`)
- [ ] Regression check per ported stage: new output matches thesis output on the 33 clips
- [ ] Keep uv, lockfile, fixed seeds, pytest

## Eval (build right after Step 0)

One command, `cli eval <config-name>`, writes one results table per run.

| Question | Metric |
|---|---|
| Does the penalty box work? | `pc_in_box` clip-level bias |
| How close are we overall? | Clip-level MAE per metric vs GT |
| Can it rank set pieces? | Spearman between predicted and GT clip ranking |
| How many clips run without help? | Autonomous ball coverage, fallback rate |
| Where does the error come from? | GT substitution: rerun with GT positions / GT teams / GT ball / GT homography, compare MAE |

- [ ] Implement the five checks above, nothing more for now
- [ ] Store run results with config name and commit hash for comparison
- [ ] Thesis-grade statistics (ICC, Bland-Altman, bootstrap) only when publishing a result, not per run

## A1: Team assignment in the box

- [ ] GT substitution first: does `pc_in_box` bias disappear with GT team labels? If not, the problem is elsewhere
- [ ] Assign team per tracklet (majority vote) instead of per frame; cheapest fix, try first
- [ ] Replace HSV/KMeans with appearance embeddings (OSNet or ResNet crops), clustering in embedding space
- [ ] Done when the `pc_in_box` sign inversion is gone at clip level

## A2: Ball coverage

- [ ] Ball-only detector at 1280 input with SAHI tiling; compare TrackNet or WASB if recall stays low
- [ ] Kalman ball tracker with gating, gap interpolation, `ball_lost` flag, per-frame velocity and acceleration
- [ ] Fallback: analyst clicks the ball position once, rest stays automated
- [ ] Done when autonomous coverage clearly exceeds 21/33 and every other clip has a working fallback

## A3: Velocity-aware Pitch Control

- [ ] Velocity from smoothed position deltas (Savitzky-Golay or Kalman), cap implausible speeds
- [ ] Extend time-to-intercept with velocity (Spearman et al. 2017; Fernandez & Bornn 2018)
- [ ] Compare against zero-velocity config through eval, keep whichever ranks better

## A4: Ranking test and new footage

- [ ] Ranking test: sets of 10 set pieces, predicted vs GT ranking; this is the check that decides whether the tool is useful to a coach
- [ ] Record one amateur or academy match with club permission (wide-angle or broadcast-like), annotate a handful of set pieces, run unchanged
- [ ] Note what breaks on new footage; that list defines the next iteration

## Milestones

- **M1:** Step 0, Eval, A1. Penalty box fixed and measured
- **M2:** A2, A3. Ball tracker and velocity stable. **Project 2 can start**
- **M3:** A4. Ranking test result and first non-SoccerNet footage

## Handover to Project 2

At M2, stable in `src/<pkg>`: interfaces, ball tracker with velocity and acceleration, player velocity, eval command with room for new metrics. Project 2 lives in the same repo as `src/<pkg>/touch/`.
