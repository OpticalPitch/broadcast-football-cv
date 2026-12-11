# Configs

One YAML file per run. The file name without `.yaml` is the config's name: you run it by
name (`bfcv run <name>`, `python -m bfcv.research_cli run <name>`,
`python -m bfcv.engine run <name>`), its outputs go to `outputs/<name>/`, and its results
tables to `outputs/eval/<name>__<commit>.parquet`.

The names were renamed on 2026-12-11. Before that, most of them began with a short step
code from a plan (`a2_`, `a6_`, `nb_` and so on). `docs/config-names.csv` maps every old
name to its new one and says what the old code stood for. Documents under `docs/archive/`
and `audits/` still use the old names.

## Prefixes

The first word says which line of work a config belongs to. Status follows the root
README: **implemented** means in use, **frozen** means fixes only, **research** means a
finished or stopped experiment kept so its numbers can be rerun.

| Prefix | Configs | What they are | Status |
|---|---|---|---|
| `engine_` | 1 | Research engine runs: video in, contract tables out (`docs/plans/ACTIVE.md`) | Implemented, in progress |
| `bench_` | 1 | Research engine benchmarks, e.g. the detection arms on GSR valid | Implemented |
| `setpiece_team_check_` | 10 | Set-piece application: detection, tracking and the analyst's team check for one match | Frozen |
| `setpiece_report_` | 8 | Set-piece application: the report or briefing built on a team check | Frozen |
| `soccertrack_` | 50 | SoccerTrack v2 development runs: calibration, pitch marks, detector dataset and round, labels, teams, positions, demo page | Research |
| `pipeline_` | 16 | Set-piece pitch-control pipeline on SoccerNet GSR clips (the thesis pipeline and its ablations) | Research |
| `heldout_` | 3 | The pipeline on every labelled GSR clip, as a held-out test | Research |
| `detector_` | 6 | Broadcast detector S2: shot cutting, dataset, training, comparison round | Research |
| `lines_` | 4 | Own pitch-line segmenter for calibration, trained and scored, not adopted | Research |
| `touch_` | 146 | Touch detection on GSR clips: ball track, pose, contact rule, classifier, attribution, applications, demo | Research |
| `explore_` | 1 | Explorations on video files, outside any plan's numbers | Research |
| `thesis_baseline` | 1 | Reproduces the thesis pipeline bit for bit; the golden test reads it | Frozen |

### Second words

Inside `pipeline_`:

- `pipeline_rfdetr_*`: the pipeline with an RF-DETR detector in place of the thesis one:
  `coco` (COCO weights, S1), `s2` (the broadcast fine-tune S2), `t2` (the SoccerTrack v2
  fine-tune T2).
- `pipeline_video_*`: the pipeline on plain video files instead of GSR frames.

Inside `touch_`, the box source comes second:

- `touch_<stage>`: on the ground-truth GSR player boxes.
- `touch_soccana_<stage>`: on the Soccana tracker's boxes, no ground-truth boxes.
- `touch_rfdetr_<stage>`: on the RF-DETR S2 tracker's boxes.
- `touch_rfdetr_soccanaball_<stage>`: RF-DETR players with the Soccana ball track.

Then, where it applies, the pose model (`body7coco`, `mediapipe`, `rfkpose`, `nopose`;
none means the default, RTMPose-m body7) and a tile step (`tile`, `tilelink`, `mix`).

## Words at the end

| Word | Meaning |
|---|---|
| `gtball` | Uses the ground-truth ball positions |
| `trackball` | Uses the ball track (no ground truth for the ball) |
| `classifier` | The learned touch classifier |
| `attr` | Attribution: which player touched the ball |
| `contact_rule`, `kink_baseline` | The rule-based contact detector and its trajectory-kink baseline |
| `app_first_contact`, `app_pass_reception`, `app_pressure` | The three touch applications |
| `level1` | An application at level L1: touches and boxes without ground truth, teams from the labels |
| `stacked` | Classifier rows carry the features of 15 frames instead of one |
| `k5`, `nms5`, `iou03`, `temporal`, `kick` | One setting changed: pose for the 5 nearest players, peak radius 5, box match at IoU 0.3, a temporal model, the resting-ball kick rule |
| `final` | The model fitted on all data and saved |
| `s2`, `t2` | The detectors S2 (broadcast) and T2 (SoccerTrack v2) |
| `round_r2`, `round_r3` | A detector comparison round |
| a match number, e.g. `118578` | The SoccerTrack v2 match the run is for |

## Adding a config

Pick the prefix of its line of work and keep the rest readable: what changes, then the
setting. A new line of work gets a new prefix and a row in the table above;
`tests/test_config_names.py` fails on a config whose prefix is not in the table.
