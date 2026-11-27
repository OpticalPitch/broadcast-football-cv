# SoccerTrack v2 labelling: runbook

How to run the labelling plan's steps on SoccerTrack v2: the commands and the hand work in CVAT. What is labelled, why, and every number are in [plans/labelling-plan-soccertrack.md](plans/labelling-plan-soccertrack.md), which stays the source of truth. CVAT itself (install, start, stop, troubleshooting) is set up as for A6: [a6-detector-dataset.md](a6-detector-dataset.md), section CVAT.

Run every command from the repo root. SoccerTrack v2 is CC BY 4.0; nothing from it, its frames or its labels is committed.

| Step | Command | Writes |
|---|---|---|
| Phase 1, ball seeds, pilot | `uv run bfcv run st2_labels` | `outputs/st2_labels/`: frames, `prelabels/`, `derived.parquet`, `ball_seeds.parquet`, `pilot/` |
| Checks, pilot counts | `uv run bfcv eval st2_labels` | `outputs/eval/st2_labels__<commit>.parquet` |

## Phase 2 pilot in CVAT

1. Start CVAT: `open -a OrbStack && cd ~/Dev/cvat && docker compose up -d`, then http://localhost:8080.
2. Projects, **+**, a new project `st2_labels` with five labels, each of type Rectangle: `player`, `goalkeeper`, `referee`, `ball`, `ignore` (the A6 set; names must match exactly). In the label constructor's Raw view:

   ```json
   [
     {"name": "player", "type": "rectangle", "attributes": []},
     {"name": "goalkeeper", "type": "rectangle", "attributes": []},
     {"name": "referee", "type": "rectangle", "attributes": []},
     {"name": "ball", "type": "rectangle", "attributes": []},
     {"name": "ignore", "type": "rectangle", "attributes": []}
   ]
   ```

3. Tasks, **+**, a new task `st2_pilot` in project `st2_labels`, subset left empty, files from "My computer": the 50 images of `outputs/st2_labels/pilot/images/` (`open outputs/st2_labels/pilot/images`, select all, drag in). Submit & Open.
4. Actions, **Upload annotations**: format **COCO 1.0**, the file `outputs/st2_labels/pilot/prelabels.json`, mode **Replace**. Images are matched by file name. Do not upload again once correcting has begun: Replace overwrites the corrections.
5. **Note the time you start.** Open the job and correct every frame by the pilot's label rules (labelling plan, "Phase 2 pilot, prepared as built"). Keys: N draws a box, Del deletes the selected one, F and D go to the next and previous frame, Cmd+S saves. The ball is small: zoom with the mouse wheel. **Note the time you finish**, without breaks.
6. Actions, **Export task dataset**: **COCO 1.0**, Save images off, name `st2_pilot`. Then:

   ```
   unzip -o ~/Downloads/st2_pilot.zip -d /tmp/st2_pilot
   cp /tmp/st2_pilot/annotations/instances_default.json outputs/st2_labels/pilot/corrected.json
   uv run bfcv eval st2_labels
   ```

   The eval prints the pilot's counts (`variant` pilot): per class what was kept, moved, added and removed. Send the minutes with them; both go into the labelling plan.
