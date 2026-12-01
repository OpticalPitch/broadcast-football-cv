# OpticalPitch (`bfcv`)

Set-piece analysis for clubs that film with a camera that sees the whole pitch. For every corner and free kick of a match: a top view at the kick and over the following seconds, box control (who reaches which space in the box first), box shape (attackers and defenders in the box and six-yard box, the defensive line, marking), and teams checked by an analyst in about 15 seconds per set piece.

Built and measured on [SoccerTrack v2](https://github.com/AtomScott/SoccerTrack-v2) (Scott et al., CC BY 4.0): ten university matches, each filmed by one fixed panoramic camera. The plan, the scorecard and the backlog are in [docs/plans/product-roadmap.md](docs/plans/product-roadmap.md); the status in [docs/STATUS.md](docs/STATUS.md).

## What exists

**Implemented** (on SoccerTrack v2; numbers against the dataset's own annotations, university matches, one camera type):

| Stage | How | Number |
|---|---|---|
| Player detection | RF-DETR Medium (Apache 2.0) fine-tuned on 500 SoccerTrack v2 frames, 1080 px tiles | 0.97 to 0.98 of players found |
| Calibration | fisheye camera fitted on pitch marks clicked once per camera | 0.80 m median over the pitch; 1 to 4 m at the goals |
| Teams | kit pre-labels and a learned goalkeeper feature, checked by an analyst with zoom (`bfcv teams`) | 13 to 20 s per free kick, 1 to 2.5 min per corner; 0.96 to 0.97 of field players on the right team |
| Box control and box shape | own model on the positions | |

**Experimental:** the ball (found in half the frames), tracking through the crowded box (tracklets linked offline, B2; at corners tracks still break within seconds, B7).

**Implemented, version 1: the pilot report.** From a club's match video, the kick times (a CSV) and the pitch marks clicked once for the camera: pre-labels of the teams (`bfcv run <review config>`), the analyst's check (`bfcv teams <review config>`), then `bfcv run <report config>` writes `report.pdf` and one clip per set piece; for free kicks near the box also box control over the 6 s after the kick. Worked example: `configs/pilot_review_118578_club.yaml` and `configs/pilot_118578_club.yaml`.

**Planned:** box control after the kick at corners (B7), the scorecard command, broadcast footage, automatic set-piece detection.

## Setup and use

```
uv sync                        # core
uv sync --group rfdetr         # detector, training
uv run bfcv run <config>       # writes outputs/<config>/
uv run bfcv eval <config>      # scores it: outputs/eval/<config>__<commit>.parquet
uv run bfcv teams <config>     # the analyst's team check
uv run pytest -q -m "not slow"
uv run ruff check . --fix && uv run ruff format .
```

`<config>` is a file stem in `configs/`; one YAML per run, no thresholds in code. `.env` sets `VIDEO_LOCAL_DIR` (SoccerTrack v2 under `soccertrack_v2/<match>/`) and `RFDETR_WEIGHTS_DIR` (checkpoints downloaded by hand, pinned by sha256; the code downloads nothing). `data/`, `weights/` and `outputs/` are not in the repo.

## Layout

```
src/bfcv/              stages behind protocols (interfaces.py), pitch control, eval, the run kinds
src/bfcv/soccertrack*  the product path on SoccerTrack v2: detection, positions, calibration, labels, demo
src/bfcv/team_*        team feature and the analyst's team check
src/bfcv/touch/        touch detection (frozen research line)
configs/               one YAML per run
docs/plans/            the product roadmap
docs/archive/plans/    earlier plans, read-only
tests/                 synthetic clips and fake detectors
```

## Research line (frozen)

The repo began as a research pipeline on SoccerNet broadcast clips: pitch control from a single broadcast camera and ball-touch detection, continuing the MSc thesis `soccernet-setpiece-vision`. It was frozen on 2026-12-01; tag `research-freeze-2026-12-01` reproduces every number in its plans (`docs/archive/plans/`). Its SoccerNet data, the weights trained on it and anything derived from the video are research only and never part of the product.

## Licensing

The product path uses Apache, MIT and BSD code and weights trained on CC BY 4.0 footage, with two accepted residual risks (COCO pretraining under the RF-DETR weights, the SoccerTrack v2 players' consent scope); a legal review comes before the first paid contract. Ultralytics (AGPL) and SoccerNet-trained weights stay in the research line. Inventory: [docs/licensing.md](docs/licensing.md).
