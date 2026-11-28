# broadcast-football-cv

Pitch control and ball-touch detection from a single broadcast camera, measured on set pieces of the SoccerNet Game State Reconstruction dataset (https://github.com/SoccerNet/sn-gamestate).

The package `bfcv` continues the MSc thesis repo `soccernet-setpiece-vision` (frozen at `v1.0-thesis`). It ports the thesis pipeline (bit for bit on the machine the thesis outputs were made on, within stated float tolerances elsewhere), then improves it one measured step at a time, and adds a second project on top: who touches the ball, when, and what follows from it.

Every number below comes from a config in `configs/` and is written up, with its definition and its limits, in the two plan documents:

- [docs/plans/project1-pitch-control-plan.md](docs/plans/project1-pitch-control-plan.md)
- [docs/plans/project2-touch-detection-plan.md](docs/plans/project2-touch-detection-plan.md)

## What it does

**Project 1, pitch control.** From the first 31 frames of a corner or direct free kick: detect and track players, split them into two teams without supervision, calibrate the camera (TVCalib, https://github.com/MM4SPA/tvcalib), locate the resting ball, and compute who controls which part of the pitch (zero-velocity Shaw / Spearman model).

**Project 2, ball touches.** Over hand-labelled windows of the same clips (391 touches in 33 clips): track the ball frame by frame, detect touches with a classifier on trajectory, proximity and pose features, name the touching player, and derive three applications: the first contact after the kick, pitch control at pass reception, and pressure on the receiver.

**Demo.** A Streamlit page that shows one set piece: video frame, pitch view with the control surface, the touch timeline and the applications, each next to the hand labels.

## Results

Cohort: 33 set-piece clips from 9 matches (17 corners, 16 direct free kicks). All of it was used to develop on; there is no held-out set for Project 1, and Project 2 holds out whole matches (9 folds). Read the numbers as what the method does on this cohort.

### Pitch control against ground-truth positions

| | Thesis baseline | Now (`a2_attack_fallback`) |
|---|---|---|
| Clips with a resting ball found by the pipeline | 21 of 33, 5 of them more than 5 m off | 28 of 33, none off; the other 5 take one analyst click |
| Clips scored | 21 | 31 |
| Clip MAE, mean control | 0.197 | 0.105 |
| Clip MAE, control in the box | 0.250 | 0.162 |
| Bias, control in the box | +0.204 | +0.137 |
| Spearman of the clip ranking, mean control | 0.22 | 0.67 |

What moved it: team assignment by image embeddings (DINOv2) in place of colour clustering, a tiled ball detector for corners, one attacking side per clip in place of a per-frame guess. What still limits it: the unsupervised team split. With ground-truth teams the box bias drops to +0.012.

### Touch detection, within 5 frames of the hand label, matches held out

| | Ground-truth ball | Pipeline ball |
|---|---|---|
| Precision | 86.6% | 74.7% |
| Recall | 85.7% | 75.4% |
| Right player, of the touches found | 93.4% | 88.9% |

Player boxes and teams are the dataset's labels in both columns; only the ball differs.

### Applications

| | Ground-truth ball | Pipeline ball |
|---|---|---|
| First contact: winning side right (27 clips; "always the defending side" gets 19) | 23 | 15 |
| Passes: precision / recall (94 labelled) | 52% / 64% | 33% / 39% |
| Pressure at receipt, where the pass is right: same nearest opponent | 51 of 54 | 31 of 31 |

The applications are sound where their input is: pitch control and pressure values agree with the labels wherever the touches are right. Passes miss the bounds set for them before the run (70% and 50% precision), and the first contact on the pipeline ball does not beat the trivial baseline. Both are reported as such.

### Other video

`bfcv run` takes plain video files. Checked by a round trip, 8 cohort clips re-encoded as MP4 and calibrated live: detection, positions, calibration and ball hold (97.9% of ground-truth players found, median position error 0.90 m against 0.88 m), pitch control is as fragile as its attacking side. Not yet run on footage from another source.

## Setup

```
uv sync
```

Python 3.11 or later. The core dependencies are pinned, since other builds of NumPy, PyTorch or OpenCV change the last bits. The thesis outputs are reproduced bit for bit on CPU on the machine they were written on (Apple M3). On other hardware, and at another thread count, the detector and the projection drift in the last digits. The regression test therefore compares those float columns within stated absolute tolerances (box pixels 1e-3 px, scores 1e-5, pitch positions 1e-4 m, pitch control 1e-6), and every discrete column (frames, track ids, teams, referee flag, ball and pitch-control presence) stays exact. The thread count is a config value (`num_threads`).

Nothing runs without data that is not in this repo:

- SoccerNet GSR (`SOCCERNET_LOCAL_DIR` in `.env`), under its own licence and NDA.
- `data/` (gitignored): the thesis goldens, the ground-truth reference tables, the hand labels.
- Detector weights from the Hugging Face cache (Soccana, https://huggingface.co/Adit-jain/soccana).

## Use

```
uv run bfcv run <config>      # writes tables under outputs/<config>/
uv run bfcv eval <config>     # scores them, writes outputs/eval/<config>__<commit>.parquet
uv run pytest -q -m "not slow"
uv run ruff check . --fix && uv run ruff format .
```

`<config>` is a file stem in `configs/`. One YAML is one experiment; there are no thresholds in code. Project 1 configs run the whole pipeline. Project 2 is a chain: each config reads the tables the one before it wrote (ball track, pose, features, classifier, kick, attribution, applications).

### Demo

```
uv run --group demo streamlit run src/bfcv/demo/app.py
```

It reads the tables named in `configs/demo.yaml` and the SoccerNet frames under `SOCCERNET_LOCAL_DIR`, and is served to this machine only (`.streamlit/config.toml`). The video frames are SoccerNet data: screenshots that show them are for research use, not for public or commercial material; the pitch view alone carries no such limit.

### Other video

A config with a `videos:` section runs video files; `configs/a5_roundtrip.yaml` is the worked example. Each entry is one continuous camera shot that starts on the dead ball of a set piece (`action_class: Corner` or `Direct free-kick`), or any shot with `action_class: none` for players, teams and positions without pitch control.

`.env` needs two more lines:

```
VIDEO_LOCAL_DIR=/path/to/videos
TVCALIB_DIR=/path/to/tvcalib
```

`TVCALIB_DIR` is a checkout of TVCalib with its own `.venv` and segmentation checkpoint, set up as for the thesis. Frames are cut to `outputs/<config>/frames/`, calibrated once per clip (about 3 s per frame on CPU) and then run like a SoccerNet clip. Only use footage you have the right to use; nothing is downloaded.

### Detector fine-tune (A6, closed)

A detector for the product path: RF-DETR Medium (Apache 2.0) fine-tuned on Wyscout event clips and free full-match streams instead of SoccerNet, then compared with the current detector in a disclosed round (R2). The runbook, with every command and the CVAT setup, is [docs/archive/a6-detector-dataset.md](docs/archive/a6-detector-dataset.md) (A6 closed; CVAT setup in [docs/runbooks/cvat.md](docs/runbooks/cvat.md)).

- Implemented: shot segmentation, the dataset builder (2950 frames, split by match), pseudo-labels for train from two teachers with a hand-corrected audit, the RF-DETR adapter, the training entry point (two runs, 576 and 1120 px), the R2 run kind.
- Measured: round R2, not met; the numbers, both sets apart, are in the Project 1 plan (A6, PR 6). The fine-tuned weights are research only.
- Decided: RF-DETR (L1 option (b)) is the detector path for the product. Product weights still need labels of their own, not derived from Soccana, on SoccerTrack v2 (CC BY 4.0), the product's footage by the owner's decision of 2026-11-25; the Wyscout clips and the streams are research only. Planned, not started.

The licence state of the footage and of the fine-tuned weights is UNVERIFIED ([docs/licensing.md](docs/licensing.md)).

## Layout

```
src/bfcv/          pipeline stages behind protocols (interfaces.py), pitch control, eval
src/bfcv/touch/    ball track, pose, features, classifier, attribution, applications
src/bfcv/demo/     Streamlit demo: scene (data), draw (images), app (widgets)
configs/           one YAML per experiment
docs/plans/        scope, decisions and every measured number
docs/              licence inventory, A6 runbook
tests/             synthetic clips and fake detectors; golden tests against the thesis outputs
```

## Limits

- One cohort of 33 clips, set pieces only, one broadcast style. No result here says how the pipeline does on other footage.
- Project 2 is developed on the dataset's player boxes and teams. On the pipeline's own boxes, teams and calibration (NB, NC, L1 pose round 2) the touch F1 is 74.2 and the right player is named in 77.5% of touches, against 88.9% on ground-truth boxes; the applications run without any label in the input, with pass lists in which about a fifth of the passes are real (precision 21.5%). With the RF-DETR detector in place of the Soccana one (ND, research-only weights) the touch F1 is 77.0, the right player 83.0% and the pass precision 27.0%, but the corner kick is found in 6 of 17 clips against 12: the full-frame ball track misses the ball resting at the corner flag. Measured on SoccerNet frames: research pipeline, not a product.
- The pitch is taken as 105 by 68 m, and frame-based settings assume 25 fps.
- Cut detection exists (`bfcv.shots`), but a full match does not run end to end yet: there are no windows without labels, no saved touch models and no 25 fps resampling (planned, E1).

## Licensing

Research use only as it stands. SoccerNet data and anything trained on it are non-commercial; the Soccana detector weights declare no licence; Ultralytics is AGPL-3.0 and is kept behind the `Detector` interface so it can be replaced; the TVCalib code is MIT, its line segmenter is trained on SoccerNet. The open questions are listed under L1 in the Project 1 plan.
