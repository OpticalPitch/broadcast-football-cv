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

## Phase 2 bootstrap: five tasks, referees as tracks

400 frames: the middle 80 consecutive frames of 117092, 118576, 118577, 128058 and 132877, 1 second apart (labelling plan, "Phase 2 by bootstrap"). One CVAT task per match, in the project `st2_labels`. Do one task at a time, steps 1 to 7.

**What a track is.** A track is one object followed over every frame of the task. You draw the referee's box once, and CVAT carries it to every later frame by itself. You only move it on some frames (those become keyframes), and CVAT fills the frames in between in a straight line. So per referee you draw once and move it every few frames; you do not draw a new box on each frame. Three referees, three tracks, for all 80 frames.

1. **Task:** Tasks, **+**, Create a new task. Name `st2_ref_<match>` (for example `st2_ref_117092`), project `st2_labels`. Files: the 80 images of `outputs/st2_labels/ref_<match>/images/`:

   ```
   open ~/Dev/GitHub/OpticalPitch/broadcast-football-cv/outputs/st2_labels/ref_117092/images
   ```

   Sorting method **Lexicographical** (the default). Submit & Open.
2. **Pre-labels:** on the task's page (not the project's), Actions, **Upload annotations**, **COCO 1.0**, `outputs/st2_labels/ref_<match>/prelabels.json`, **Replace**. Only once, before you start.
3. **Open the job. Note the start time.**
4. **The referees, first, as tracks.** On frame 1:
   - Left toolbar, the rectangle tool; label `referee`; click **Track** (not Shape). Draw the box round the referee.
   - Do the same for both assistant referees: three tracks on frame 1. A referee not in the picture on frame 1 gets a track from the first frame he is in.
   - Jump 5 frames on (press F five times, or V if your step is set to 5). The three boxes are there already, but where the referees stood on frame 1. Drag each box onto its referee: each becomes a keyframe.
   - Go back through the frames in between (D) and look: where a box is clearly off, drag it on. Usually they sit well enough.
   - Repeat to the end: jump 5, drag the three boxes, check the frames in between. An assistant on the line often needs only every 10 frames; the referee in a sprint every 2 or 3.
   - A referee leaves the picture: select his track, press **O** (outside) on the first frame without him. He comes back: on that frame press O again and drag the box onto him.
5. **Then players, goalkeepers and the ball,** frame by frame as in the pilots: players and goalkeepers only where clearly wrong; the ball: move the seed onto it, delete it where the ball is not to be seen, draw one where it is seen and has no seed. Cmd+S now and then.
6. **Note the end time.**
7. **Export:** Actions, Export task dataset, **COCO 1.0**, Save images off, name `st2_ref_<match>`. Then:

   ```
   cd ~/Dev/GitHub/OpticalPitch/broadcast-football-cv
   unzip -o ~/Downloads/st2_ref_117092.zip -d /tmp/st2_ref_117092
   cp /tmp/st2_ref_117092/annotations/instances_default.json outputs/st2_labels/ref_117092/corrected.json
   uv run bfcv eval st2_labels
   ```

   (with the match of the task in place of 117092). The eval prints the task as `variant` ref_<match>; if the export carries the tracks, `referee_tracks` should be 3 or about that, and `referee_track_keyframes` far below 240. Send the minutes per task.

**Check after the first task:** send the minutes of the first task before starting the second. Whether CVAT's COCO export carries `track_id` is not checked yet; if it does not, the referees' boxes still count, and the minutes show whether the tracks paid.
