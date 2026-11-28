# SoccerTrack v2 labelling: runbook

How to run the labelling plan's steps on SoccerTrack v2: the commands and the hand work in CVAT. What is labelled, why, and every number are in [plans/labelling-plan-soccertrack.md](../plans/labelling-plan-soccertrack.md), which stays the source of truth. CVAT itself (install, start, stop, troubleshooting): [cvat.md](cvat.md).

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

## Phase 2 with seeds: five tasks of 80 frames

400 frames: the middle 80 consecutive frames of 117092, 118576, 118577, 128058 and 132877, 1 second apart. One CVAT task per match, in the project `st2_labels`; one at a time. The pre-labels now hold, per frame: the 20 players and 2 goalkeepers (from MOT, as before), **referee seeds** (from the COCO detector, usually two of the three officials) and a **ball seed** (moved onto a detected ball where there is one). Labelling plan, "Phase 2 with detector seeds".

1. **Task:** Tasks, **+**, Create a new task. Name `st2_ref_<match>` (for example `st2_ref_117092`), project `st2_labels`. Files: the 80 images of the match's folder:

   ```
   open ~/Dev/GitHub/OpticalPitch/broadcast-football-cv/outputs/st2_labels/ref_117092/images
   ```

   Sorting method **Lexicographical** (the default). Submit & Open.
2. **Pre-labels:** on the task's page (not the project's), Actions, **Upload annotations**, **COCO 1.0**, `outputs/st2_labels/ref_<match>/prelabels.json`, **Replace**. Only once, before you start. A task made from an older `prelabels.json` (without referee seeds) gets the new file the same way, as long as nothing was corrected in it yet.
3. **Open the job. Note the start time.**
4. **Frame by frame** (F next, D back):
   - **Referees:** a seed that sits on a referee or assistant: leave it, even if not tight. A `referee` box on someone else (a substitute, a coach, a ball boy): select, Del. An official without a box: rectangle tool, label `referee`, **Shape**, draw it. Usually one per frame is missing.
   - **Ball:** a seed on the ball: leave it. Off the ball: drag it onto the ball. No ball to be seen: Del. A ball without a seed: draw one.
   - **Players and goalkeepers:** only where a box is clearly on the wrong person or clearly off.
   - Cmd+S now and then.
   - *If you like tracks:* an official the seeds miss on many frames in a row can be one **Track** instead (draw once, drag it every few frames, O where he leaves the picture). Not needed.
5. **Note the end time.**
6. **Export:** Actions, Export task dataset, **COCO 1.0**, Save images off, name `st2_ref_<match>`. Then:

   ```
   cd ~/Dev/GitHub/OpticalPitch/broadcast-football-cv
   unzip -o ~/Downloads/st2_ref_117092.zip -d /tmp/st2_ref_117092
   cp /tmp/st2_ref_117092/annotations/instances_default.json outputs/st2_labels/ref_117092/corrected.json
   uv run bfcv eval st2_labels
   ```

   (with the task's match in place of 117092). The eval prints it as `variant` ref_<match>: per class what was kept, moved, added and removed. Send the minutes per task, the first before you start the second.

117092 is the floodlit night match from two cameras (3840 by 1906): the fewest referee seeds (about 1 per frame) and the ball seeds farthest off. Starting with 118577 or 128058 gives the fairer first number.

## Val and test: three tasks of 120 frames, with ignore regions

Every 2nd labelled frame of the val match 118578 and the test matches 128057 and 132831, 2 seconds apart (labelling plan, "Enough for a first detector"). Same project, same steps as the `ref` tasks above (seeds included), with one more thing: the **ignore regions**.

| Task name | Images | Pre-labels |
|---|---|---|
| `st2_val_118578` | `outputs/st2_labels/val_118578/images` | `val_118578/prelabels.json` |
| `st2_test_128057` | `outputs/st2_labels/test_128057/images` | `test_128057/prelabels.json` |
| `st2_test_132831` | `outputs/st2_labels/test_132831/images` | `test_132831/prelabels.json` |

**The test tasks are seeded by T2** (since 2026-11-28; labelling plan, "Test tasks seeded by T2"): their `prelabels.json` carry T2's referee boxes and the ball seeds moved onto T2's balls, not COCO's. Rebuild them first, then upload as above:

```
uv run --group rfdetr --inexact bfcv run st2_seeds_t2   # T2 on the two test matches, about 25 min
uv run bfcv run st2_labels                              # writes test_128057/ and test_132831/ again
```

If a test task was already made in CVAT from the earlier pre-labels and nothing is corrected in it yet, upload the new `prelabels.json` with mode **Replace**; once correcting has begun, leave it as it is and say so, since its seeds then are COCO's.

Correct a T2 seed as any other: a seed is a proposal, not a label. Check every frame for officials and the ball T2 did not propose, as carefully as for the ones it did; the test numbers are only honest if the labels do not follow the detector.

**Ignore regions, once per task, before the frames:** on frame 0, rectangle tool, label `ignore`, **Track**, and draw a box over each area with people who are not labelled: the bench and the staff beside the pitch, spectators, people on the track or behind the goals. Draw it generously; nothing on the pitch inside it. A track that is never moved stays where it is on every frame, and the camera does not move, so one box per area is enough for all 120 frames. Then the frames as in the `ref` tasks.

Export and copy as there, with the task's folder:

```
cd ~/Dev/GitHub/OpticalPitch/broadcast-football-cv
unzip -o ~/Downloads/st2_val_118578.zip -d /tmp/st2_val_118578
cp /tmp/st2_val_118578/annotations/instances_default.json outputs/st2_labels/val_118578/corrected.json
uv run bfcv eval st2_labels
```
