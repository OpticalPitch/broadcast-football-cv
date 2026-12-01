# L1 task: commercially clean detector and tracker (archived)

**Archived 2026-11-28, done.** Taken up and closed by A6 (Project 1 plan): T1 to T4 built (`bfcv/detection_rfdetr.py`, `bfcv/tracking.py`, the `detector:` section of pipeline configs), T5 run as round R2, T6 written as L1 detector decision (b), RF-DETR (owner, 2026-11-23). The checkboxes below stay unticked: by the note under them they were ticked in A6. The text below is unchanged from 2026-11-16.

Status, 2026-11-16: taken up by A6 in `docs/archive/plans/project1-pitch-control-plan.md`. T1 to T4 are PR 4 of A6 and are built as written here. T5 (round R1) is contained in round R2 of A6, which runs RF-DETR with COCO weights against the current chain on the 33 clips, next to the fine-tuned weights. T6 is written from R2. Decision 4 below is answered for one source by the owner decision of 2026-11-16 (L1). The checkboxes are ticked in A6, not here.

Proposed as a sub-section of `## L1: Commercial licensing` in `docs/archive/plans/project1-pitch-control-plan.md`, under "Options per blocker, Detection, option (b)". It adds no new folder and no feature outside L1. Nothing below is built until approved.

## Goal

Run the unchanged pipeline with an Apache 2.0 detector behind `Detector` and a standalone ByteTrack behind `Tracker`, and measure it against the current Ultralytics chain in one disclosed round (R1). This removes Ultralytics and Soccana from the code path. It does not yet give a shippable detector: weights fine-tuned on owned footage are a later step.

## Not in scope

Fine-tuning or any training, owned footage collection, the line segmenter, pose, touch models, changes to `thesis_baseline.yaml` or to any golden.

## Tasks

- [ ] **T1 RF-DETR adapter.** New module `src/bfcv/detection_rfdetr.py` with `RFDetrDetector` satisfying `Detector`. Ultralytics stays confined to `detection.py`; `rfdetr` is imported only in the new module. Optional dependency group `rfdetr` in `pyproject.toml`, so core pins and goldens are untouched. Weights are downloaded once by hand, pinned by checksum and loaded from a local path from `.env`; the code makes no network call. Sizes Nano to Large only (Apache 2.0).
- [ ] **T2 Standalone ByteTrack.** New `ByteTrackTracker` in `src/bfcv/tracking.py`, satisfying `Tracker` over any `Detector`. Source: `ifzhang/ByteTrack` (MIT) or `roboflow/trackers` (Apache 2.0), chosen by the one that is easier to pin; licence text copied into the repo notices. Fixed seeds, `reset()` restarts track ids.
- [ ] **T3 Config selection.** One new optional top-level field in `PipelineConfig` choosing the backend (default: current Ultralytics path, so every existing config and golden is unchanged). New configs `configs/l1_rfdetr_<size>.yaml`, one per size run.
- [ ] **T4 Tests.** Synthetic clips and a fake RF-DETR model in the style of `tests/fake_yolo.py`; no network, no real inference outside `slow`. Contract tests that both new adapters satisfy `Detector` and `Tracker`. Run `uv run pytest -q -m "not slow"`, then both golden commands from CLAUDE.md, then `ruff check` and `ruff format --check`.
- [ ] **T5 Disclosed round R1.** Definitions, bounds and pass rule written into this section and the configs before the run (see below). One run per size on the 33-clip cohort with `bfcv run` and `bfcv eval`. Results, including "not met", written back here.
- [ ] **T6 Decision.** Write the L1 detector decision (a), (b) or (c) from the R1 numbers.

## R1 design (to be fixed by Moritz before any run)

- Compared systems: current chain (Soccana + Ultralytics ByteTrack) versus RF-DETR COCO weights + standalone ByteTrack, same configs otherwise.
- Measured with the existing eval checks only (the six checks in the plan). No new metrics.
- Pass rule: non-inferiority margin per check, **values to be set by Moritz before the run**. Proposal for the form: "not worse than the baseline by more than M on each of the detection and position checks, ball reported separately".
- Known risks to state up front: COCO has `person` and `sports ball` but no goalkeeper or referee class; the ball is small and may need the existing tiling path; the Soccana class mapping must be checked before the mapping is written.
- Licence caveat for the write-up: R1 runs on SoccerNet frames and therefore describes the research pipeline, not the product (L1 reading of the SoccerNet answers). COCO-pretrained weights carry a residual image-licence risk, not a cleared one (L1).

## Decisions needed before building

1. Config schema: one new optional backend field in `PipelineConfig`, as in T3. Alternative: a separate config kind. Recommendation: the optional field.
2. Pass-rule margins for R1.
3. Accept the COCO residual risk for R1 only, with the final detector decision revisited after fine-tuning on owned footage?
4. L1 says "Do not start collecting [owned footage] yet". The roadmap (Notes, v2) plans filming amateur matches in December. Keep the hold until the lawyer's reading, or allow filming now with written club consent?
5. Branch name `feat/l1-rfdetr-detector`; PR into `main`, never a push to `main`.

## Done when

T1 to T6 ticked in the plan file, goldens and `-m "not slow"` green, ruff clean, R1 results and the decision written into L1.
