# A6: detector dataset and fine-tune, runbook

How to run A6 step by step: the commands, the hand correction in CVAT, and what each step writes. Decisions, definitions and every measured number are in [plans/project1-pitch-control-plan.md](plans/project1-pitch-control-plan.md), section A6, which stays the source of truth. This page says how; the plan says what and why.

Every number on this page is from the train frames of this footage, the research dataset. None of them is a product measurement.

## Status (2026-11-21)

| Step | What | State |
|---|---|---|
| PR 2 | Shot segmentation and main-camera rule (`a6_shots`, `a6_shots_streams`) | done, frozen |
| PR 3 | Dataset builder (`a6_dataset`): frames, split by match, pre-labels | frames sampled and frozen (2950); valid and test still to be corrected |
| PR 4 | RF-DETR adapter and ByteTrack | done |
| PR 7 | Stream matches in train | done |
| PR 8 | Pseudo-labels for train, with audit | done: 1510 of 2550 train frames labelled; audit person precision 0.949 against 0.95, not met, frozen by owner decision |
| next | Correct valid (100 frames) and test (300) in CVAT, then `bfcv eval a6_dataset` | open |
| PR 5 | Training: timing, resolution and epochs on the new machine, then the real run | built and dry-run; real run open |
| PR 6 | Round R2: Soccana against RF-DETR COCO against RF-DETR fine-tuned | built; run open |

## Prerequisites

```
uv sync --group rfdetr
```

`.env` in the repo root needs:

```
VIDEO_LOCAL_DIR=/path/to/videos      # holds wyscout/<match>/ and streams/<match>/
RFDETR_WEIGHTS_DIR=/path/to/weights  # rf-detr-medium.pth, downloaded by hand, sha256 pinned in the configs
```

Soccana comes from the Hugging Face cache as for the pipeline. Nothing is downloaded by the code. Everything a run writes lies under `outputs/` (gitignored); never commit it.

Run every command from the repo root (`cd .../broadcast-football-cv`). A command run from another directory, for example the CVAT checkout, fails or creates a stray `.venv` there.

## The steps

### 1. Shots (done)

```
uv run bfcv run a6_shots            # Wyscout
uv run bfcv run a6_shots_streams    # streams
```

One row per shot with a main-camera flag, under `outputs/a6_shots*/`.

### 2. Frames, pre-labels, pseudo-labels, audit (done)

```
uv run --group rfdetr bfcv run a6_dataset
```

One command, idempotent. Each part is skipped when its output is there and was made under the same settings:

- `frames.parquet` and the images under `train/`, `valid/`, `test/`: the frame list. **Frozen once written.** A changed split, frame count or sampling setting is refused; it needs another `out_dir`.
- `prelabels/<split>.json`: Soccana's boxes in COCO, for CVAT.
- `pseudo/soccana.parquet`, `pseudo/second_opinion.parquet`: the two teachers on the train frames, cached with a card. The rule values are not part of the cache.
- `pseudo/decisions.parquet`, `pseudo/scores.parquet`: the rule per frame and the score distributions; the run prints the share kept per match.
- `audit/`: 54 train frames (2 per match), their images and pre-labels, frozen in `audit/frames.json`. With `audit/corrected.json` present and `audit.pass_rule` set, the run prints the audit scores and the pass rule.
- `corrected/train.json`, `corrected/train.dropped.json`, `pseudo/written.json`: the pseudo-labels, written only with `pseudo_labels.frozen: true`, and never over a file written under other values.

### 3. Correct valid and test in CVAT (open)

See [CVAT](#cvat) below. Export each split to:

```
outputs/a6_dataset/corrected/valid.json
outputs/a6_dataset/corrected/test.json
```

### 4. Check the dataset

```
uv run bfcv eval a6_dataset
```

Checks every corrected file against the frozen frame list and the image checksums, takes the `ignore` regions out of the training layout (`ignore/<split>.json`), writes `<split>/_annotations.coco.json` next to the images, and computes the dataset checksum in `manifest.json`. It waits until all three splits are there. The checksum is what `a6_train_rfdetr_medium` and `a6_r2` pin.

### 5. Train (PR 5, open)

First the timing on the training machine, then resolution and epochs go into `configs/a6_train_rfdetr_medium.yaml` (plan, PR 5). Then:

```
uv run --group rfdetr bfcv run a6_train_rfdetr_medium
```

Refused unless the split is frozen, every split is checked, and the dataset checksum and the start weights are pinned in the config. Checkpoints go under `weights/a6/` with a run card.

### 6. Round R2 (PR 6, open)

```
uv run --group rfdetr bfcv run a6_r2     # boxes of every system on valid and test
uv run bfcv eval a6_r2                   # thresholds on valid, test scored once, pass rule printed
```

Definitions and pass rule are fixed in the plan (R2) before the run.

## CVAT

CVAT Community, self-hosted in Docker, MIT (row in [licensing.md](licensing.md)). It runs from its own checkout outside this repo; no code here imports it.

### Install (once)

On Apple Silicon with OrbStack as Docker:

```
open -a OrbStack
git clone https://github.com/cvat-ai/cvat ~/Dev/cvat
cd ~/Dev/cvat
git checkout $(git tag --sort=-v:refname | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | head -1)
```

Installed here: v2.83.0. Its `cvat/server` and `cvat/ui` images exist for amd64 only, so on Apple Silicon `docker compose up` stops with `no matching manifest for linux/arm64/v8`. Put this file into `~/Dev/cvat/docker-compose.override.yml`; `docker compose` reads it by itself and runs those services under Rosetta:

```yaml
# Local: cvat/server and cvat/ui ship amd64 only; run them under Rosetta on Apple Silicon.
services:
  cvat_server:
    platform: linux/amd64
  cvat_ui:
    platform: linux/amd64
  cvat_worker_annotation:
    platform: linux/amd64
  cvat_worker_chunks:
    platform: linux/amd64
  cvat_worker_consensus:
    platform: linux/amd64
  cvat_worker_export:
    platform: linux/amd64
  cvat_worker_import:
    platform: linux/amd64
  cvat_worker_quality_reports:
    platform: linux/amd64
  cvat_worker_utils:
    platform: linux/amd64
  cvat_worker_webhooks:
    platform: linux/amd64
```

The list is for v2.83.0. Another version can name other services; list the ones on the `cvat/server` and `cvat/ui` images with `docker compose config --images` and `docker compose config --services`.

Then start it and create a user (any name and password; both stay on this machine):

```
docker compose up -d
docker exec -it cvat_server bash -ic 'python3 ~/manage.py createsuperuser'
```

CVAT is at http://localhost:8080. The first start runs database migrations; the page answers before the API does.

### Start and stop

```
open -a OrbStack && cd ~/Dev/cvat && docker compose up -d    # start
cd ~/Dev/cvat && docker compose stop                          # stop; projects, tasks and labels stay
```

### Project and tasks

One project `a6_dataset` with five labels, each of type Rectangle: `player`, `goalkeeper`, `referee`, `ball`, `ignore`. One task per split inside it, subset left empty (the export is then `annotations/instances_default.json`):

| Task | Images | Pre-labels | Export to | `ignore` regions |
|---|---|---|---|---|
| `a6_audit` (done) | `outputs/a6_dataset/audit/images/` | `audit/prelabels.json` | `audit/corrected.json` | none |
| `a6_valid` | `outputs/a6_dataset/valid/` | `prelabels/valid.json` | `corrected/valid.json` | yes |
| `a6_test` | `outputs/a6_dataset/test/` | `prelabels/test.json` | `corrected/test.json` | yes |

Never mix splits in one task.

Per task:

1. Tasks, **+**, Create a new task: name, project `a6_dataset`, files from "My computer" (open the folder with `open outputs/a6_dataset/<split>`, select all, drag in). Submit & Open.
2. Actions, **Upload annotations**: format **COCO 1.0**, the pre-label file, mode **Replace**. Images are matched by file name. Do not upload again once correcting has begun: Replace overwrites the corrections.
3. Open the job and correct (rules below). Keys: N draws a box, Del deletes the selected one, F and D go to the next and previous frame, Cmd+S saves.
4. Actions, **Export task dataset**: **COCO 1.0**, Save images off, a custom name such as `a6_valid`, default settings on. The zip downloads, or waits under Requests.
5. Into the repo:

```
cd /path/to/broadcast-football-cv
unzip -o ~/Downloads/a6_valid.zip -d /tmp/a6_valid
cp /tmp/a6_valid/annotations/instances_default.json outputs/a6_dataset/corrected/valid.json
```

### Label rules

The full rules, confirmed by the owner, are in the plan (A6, PR 3, label rules). In short:

- `player`: every outfield player taking part, also just off the pitch for a throw-in or corner. Partly hidden players are boxed on what is visible.
- `goalkeeper`: both goalkeepers. Soccana has no goalkeeper class, so every keeper arrives as `player` and is relabelled.
- `referee`: the referee and both assistant referees. Not the fourth official.
- `ball`: the match ball only, at most one box per frame, also out of play (rolling out, in the thrower's hands, on the corner spot). Spare balls (ball kids, boards, behind the goal, racks) get no box; when several balls are in view and none is clearly in play, no ball box (added 2026-11-21).
- Not labelled: coaches, staff, substitutes, ball kids, stewards, spectators, anyone in a replay inset or on a screen. Delete Soccana's boxes on them; Soccana often boxes stewards in high-visibility vests as `player` or `referee`.
- Boxes tight around the visible body. Fix a box only when it is clearly off; a few pixels change nothing at IoU 0.5.
- `ignore`, in valid and test only: one or two coarse boxes per frame over the bench, the technical area and the crowd, where people stand that the rules leave out. Not one box per person, never for unclear players on the pitch. Never in the audit or train.
- No team labels: teams come later in the pipeline.

Check every frame against the same list, not only the boxes that look doubtful; a correction that looks harder at some boxes than at others measures less.

## Troubleshooting

| Message | Cause | Fix |
|---|---|---|
| `no matching manifest for linux/arm64/v8` | CVAT images are amd64 only | the compose override above |
| `failed to connect to the docker API ... orbstack` | OrbStack not running | `open -a OrbStack` |
| `No such container: cvat_server` | CVAT did not start | `docker compose up -d` in `~/Dev/cvat` |
| `Group rfdetr is not defined` or `pathspec 'main' did not match` | command run outside the repo | `cd` into the repo first |
| `... carry no ignore regions` | `ignore` boxes in the audit export | delete them in CVAT, export again |
| `audit: <image>: 2 balls`, or the same note from `bfcv eval` | more than one ball box in a frame | keep at most the match ball |
| `audit not scored: the pass rule is not set` | `audit.pass_rule` all null | the owner sets it before the audit is read |
| `the frame list ... was sampled under other settings and is frozen` | a setting that fixes the frame list changed | revert it, or give the changed config another `out_dir` |
| `... exists and was not written by these teachers under these values` | `corrected/train.json` from other rule values | values are frozen; move the file away only by a written decision |
