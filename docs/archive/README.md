# Archive

Plans and runbooks of earlier lines of work, frozen. Never read them as requirements: the
one active plan is `docs/plans/ACTIVE.md`. They are kept because configs, docstrings and
results tables cite them for where a number or a setting came from. They use the config
names from before the rename of 2026-12-11; `docs/config-names.csv` maps old to new.

Two tags reproduce what they describe: `research-freeze-2026-12-01` (the research line,
Projects 1 and 2) and `v0.1.0-setpiece-baseline` (the set-piece product, `6225afc`).

## Plans

| File | What it covered | Replaced by |
|---|---|---|
| `plans/project1-pitch-control-plan.md` | Project 1: pitch control on SoccerNet broadcast clips (A1 to A6, H1, L1 licensing, D1, milestones) | the set-piece plan, then `ACTIVE.md` |
| `plans/project2-touch-detection-plan.md` | Project 2: ball touches (B1 to B6, NB, NC, ND) | `ACTIVE.md`, later milestone v0.4 (events) |
| `plans/soccertrack-v2-plan.md` | SoccerTrack v2 steps 0 to 9b: inventory, calibration, round R3 (T2), goalkeepers, teams, the analyst check | the set-piece plan |
| `plans/labelling-plan-soccertrack.md` | labelling on SoccerTrack v2, phases 0 to 2 and the pilots | the set-piece plan |
| `plans/product-e1-match-plan.md` | E1: one full broadcast match in, one row per set piece out (draft) | `ACTIVE.md`, later milestone v0.3 (full matches) |
| `plans/setpiece-active-2026-12-05.md` | the set-piece product's active plan, last updated 2026-12-05; archived 2026-12-11 at the move to research first | `ACTIVE.md` |

Configs and comments that cite "Project 1 plan", "A5, step N" or "the labelling plan"
point here.

## Runbooks and designs

| File | What it is |
|---|---|
| `a6-detector-dataset.md` | how the A6 detector dataset, its CVAT tasks and round R2 were made: the provenance of detector S2 |
| `soccertrack-labelling.md` | how the SoccerTrack v2 labelling steps were run |
| `cvat.md` | installing, starting and stopping the self-hosted CVAT |
| `2026-12-01-report-and-demo-design.md` | the brand design of the pilot report and demo pages (`bfcv.render.theme`) |

## Removed on 2026-12-11

Removed from the tree because nothing current cited them; git history and the tags above
keep them: the 2026-12-02 audit's copy (the original is in `audits/`), the Claude Code
audit plan, `STATUS.md`, `product-roadmap.md` (cited by one config through the tag), the report-and-demo implementation plan,
the L1 detector and tracker task, the old README and the plans index (both folded into
this page), and four skill-generated specs and plans of 2026-12-04 (`docs/superpowers/`).
The licensing audit moved out to `docs/licensing-register.md`, because the registry cites
it as current evidence.
