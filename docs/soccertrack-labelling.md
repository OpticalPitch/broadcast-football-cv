# SoccerTrack v2 labelling: runbook

How to run the labelling plan's steps on SoccerTrack v2: the commands and the hand work in CVAT. What is labelled, why, and every number are in [plans/labelling-plan-soccertrack.md](plans/labelling-plan-soccertrack.md), which stays the source of truth. CVAT itself (install, start, stop, troubleshooting) is set up as for A6: [a6-detector-dataset.md](a6-detector-dataset.md), section CVAT.

Run every command from the repo root. SoccerTrack v2 is CC BY 4.0; nothing from it, its frames or its labels is committed.

| Step | Command | Writes |
|---|---|---|
| Phase 1, ball seeds, pilots | `uv run bfcv run st2_labels` | `outputs/st2_labels/`: frames, `prelabels/`, `derived.parquet`, `ball_seeds.parquet`, one folder per pilot (`pilot/`, `pilot_tracks/`) |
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
   cd ~/Dev/GitHub/OpticalPitch/broadcast-football-cv
   unzip -o ~/Downloads/st2_pilot.zip -d /tmp/st2_pilot
   cp /tmp/st2_pilot/annotations/instances_default.json outputs/st2_labels/pilot/corrected.json
   uv run bfcv eval st2_labels
   ```

   The `cd` matters: the paths are relative to the repo root, and from `~/Dev/cvat` the `cp` fails.

   The eval prints the pilot's counts (`variant` pilot): per class what was kept, moved, added and removed. Send the minutes with them; both go into the labelling plan.

## Second pilot: referees as tracks

50 consecutive frames of 118575, 1 second apart (labelling plan, "Second pilot, referees as tracks, prepared as built"). In the same project `st2_labels`; CVAT already running.

1. Tasks, **+**, a new task `st2_pilot_tracks` in project `st2_labels`, files: the 50 images of `outputs/st2_labels/pilot_tracks/images/`. Under Advanced configuration leave Sorting method at **Lexicographical**: the file names carry the frame number with leading zeros, so the frames come in play order, which tracks need. Submit & Open.
2. Actions, **Upload annotations**: **COCO 1.0**, `outputs/st2_labels/pilot_tracks/prelabels.json`, mode **Replace**. Players, goalkeepers and ball seeds come in as single boxes, as in the first pilot.
3. **Note the time you start**, after the upload: the minutes count the labelling alone.
4. Players, goalkeepers and the ball as in the first pilot, box by box.
5. **Referees as tracks**, one track per referee over the whole run:
   - In the left toolbar, the rectangle tool, label `referee`, then **Track** (not Shape). Draw the referee's box on the first frame where they are seen.
   - Go forward a few frames (F, or V for several at once), drag the box onto the referee there: that frame becomes a keyframe, and CVAT interpolates the frames in between linearly. Step back through the in-between frames and fix the ones that are off; every fix is another keyframe.
   - Where a referee leaves the picture, select the track and press **O** (outside) on the first frame without them; press O again where they come back.
   - Three tracks for the run: the referee and both assistants. An assistant moves slowly along the line, so few keyframes may do; the referee needs more.
6. **Note the time you finish**, without breaks.
7. Actions, **Export task dataset**: **COCO 1.0**, Save images off, name `st2_pilot_tracks`. CVAT writes every track's box on every frame where it is not outside. Then:

   ```
   cd ~/Dev/GitHub/OpticalPitch/broadcast-football-cv
   unzip -o ~/Downloads/st2_pilot_tracks.zip -d /tmp/st2_pilot_tracks
   cp /tmp/st2_pilot_tracks/annotations/instances_default.json outputs/st2_labels/pilot_tracks/corrected.json
   uv run bfcv eval st2_labels
   ```

   The eval prints both pilots (`variant` pilot and pilot_tracks). If the export carries CVAT's track attributes, `referee_tracks`, `referee_track_keyframes` and `referee_track_boxes` show how much the interpolation did. Send the minutes.
