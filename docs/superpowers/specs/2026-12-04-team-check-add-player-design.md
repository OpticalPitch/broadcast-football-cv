# Team check: add a missed player. Design

Status: draft for owner approval, 2026-12-04. Project. Builder check done.

## Intent

The team check (`bfcv teams`, `team_review.run_review_window`) can only relabel the
detector's boxes. At corners the detector misses players in the crowd at the goal:
against GSR, defenders in the box were undercounted by 1 to 3 in 13 of 21 Tsukuba B
corners (attackers within 1 in all usable ones). The first thing an analyst at a club
will notice is "you show 6 defenders, I count 9". The analyst should be able to add a
missed player during the team check with one click on the player's feet, so the counts
at the kick are right. This is needed whatever footage the club brings (no GSR there).

Long term the detector should find these players itself. The number of players added by
hand is therefore the yardstick for that work and is recorded, internally.

## Goals

- Shift+click on a point of the frame where no box is adds a player whose feet are at
  that point, on the frame on screen.
- An added player behaves like a detector box everywhere downstream: the kick-frame
  counts (attackers, defenders, six-yard box), box control (space control at the kick),
  the kick-frame top views, the clip crop, the briefing, the GSR comparison.
- In what a club receives (report HTML and PDF, briefing HTML and PDF, clips, top views)
  an added player is not distinguishable from a detected one (owner's decision).
- Internally, the count of added players per set piece is recorded in `set_pieces.csv`
  and the total in the report's `run.json`.
- The GSR comparison (`bfcv eval` of a review) can measure the gain: box counts with and
  without the added players against GSR.

## Non-goals

- No tracking of added players after the kick: the after-kick analyses (`after_kick`,
  ByteTrack over detector boxes) do not see them.
- No drawing of a full box by drag; the box is estimated (below).
- No change to the briefing's evidence rules. Whether defenders in the box may be claimed
  again is decided after the GSR measurement, not by this work.
- No automatic detection improvement.

## Anti-goals

- A stray click must not create a phantom player: a plain click in empty space keeps
  doing nothing.
- Added players must never be lost silently: not by the duplicate filter, not on resume,
  not by a re-check of a frame.
- Hand work must not leak into generated artifacts: the pre-labels stay detector output.

## Constraints

- Physical units: an added player's position is in pitch metres, from the same
  calibration the pre-labels used (`pilot.camera.review_arm(cfg, root, workspace)`).
- Product code only; no research imports. No new dependency.
- The session file stays readable by today's code paths for files without additions
  (old check files have no `added` key and keep working).

## Approaches (owner chose A)

- **A. In the check file (chosen).** `clicks.json` holds, per frame, the added players
  next to the labels. `with_labels` appends them when reading. All hand work lives in
  one file; confirmation and timing per frame cover additions too.
- B. As new rows in the pre-labels parquet. Readers would need no change, but hand work
  would sit in a generated file, and re-running `bfcv run` overwrites it.
- C. A separate `added.csv` per review. Clean split, but two hand-made files to keep in
  step (confirmation, re-check of a frame).

## Design

### Data

Per frame in the session JSON (`ReviewSession.to_json`), a new key:

```json
"added": [{"box": 10000, "fx": 1234.5, "fy": 678.0, "x_m": 98.1, "y_m": 30.2,
           "x1_px": 1222.0, "y1_px": 640.0, "x2_px": 1247.0, "y2_px": 678.0}]
```

- `box`: id from `ADDED_BOX_ID0 = 10000` up, unique within the frame; detector box ids are
  row indices and stay far below.
- `fx, fy`: the clicked foot point in video pixels.
- `x_m, y_m`: `arm([[fx, fy]])`, computed at click time.
- The box: centred on `fx`, bottom at `fy`, width and height the medians of the three
  detector player boxes of the frame whose foot `y` is nearest `fy` (perspective: size
  follows image height). Fewer than three player boxes: the medians of all player boxes
  of the frame; none: 25 x 70 px. Its foot point therefore equals the click, so the GSR
  image comparison (foot to foot) matches it exactly.
- The label sits in the frame's `labels` map under the same `box` id, so cycling and
  `checked_labels` treat it like any box.
- Each add and remove is logged in the frame's `changes`
  (`{"box": id, "from": null, "to": label}` and `{"box": id, "from": label, "to": null}`).

### Check tool

- Shift+left click where `box_at` finds no box: if the point maps on the pitch (within
  `cfg.pitch_margin_m`, as for pre-labels), add a player there; otherwise show
  "off the pitch: not added" in the status bar and add nothing.
- Shift+click on an existing box behaves like a plain click (cycles its label).
- New player's label: the label of the last player added in this session (the analyst
  usually adds several defenders in a row); the first addition of a session gets the
  first team label (`A`). Clicking it cycles like any box.
- `x` with the pointer on an added player removes it. `x` on a detector box does
  nothing (those are relabelled, e.g. to `other`).
- Added players are drawn exactly like boxes of their label (the box above), so the
  analyst sees what the report will use.
- Status bar: counts per team include added players; a short count "added here: n";
  the help line names Shift+click and `x`.
- `bfcv teams` builds the arm once at start (`review_arm`). If that fails (no video
  root, calibration refused) the command stops with the error before the window opens:
  without metres an addition cannot be placed.

### Re-checking confirmed frames

Owner's decision (2026-12-04): a re-check option, so players can be added to reviews
that are already confirmed (needed for the GSR measurement on 118578 and 118576, and
for club footage corrected later).

- `bfcv teams <config> --recheck <kind>`: `<kind>` is a set-piece kind of the
  pre-labels (`corner`, `free_kick`, ...) or `all`. It reopens every confirmed frame of
  that kind (`confirmed` false, `reopened` true) with its labels and additions as they
  are, then opens the window at the first reopened frame. An unknown kind fails loudly
  and lists the kinds present.
- Time on a reopened frame goes to a new per-frame `recheck_seconds`, not to `seconds`,
  so the original check time and the pass rule (`seconds_median`) stay as they were.
  Confirming the frame clears `reopened`. `changes` made while reopened carry
  `"recheck": true`.
- `bfcv teams <config>` without the option resumes an unfinished re-check (reopened
  frames are the open ones). `--recheck` while frames are still reopened is refused
  ("finish the open re-check first: `bfcv teams <config>`"), so a quit half-way does not
  reopen frames already re-checked.
- Old check files have neither key; both default to absent (0.0, false).
- `bfcv eval` reports the re-check time separately (`time / recheck_seconds_total` and
  `recheck_frames`) when any frame has some; the existing time rows are unchanged.

### Reading the checks

- `team_review.with_labels(prelabels, labels, left, added=None)`: `added` is a frame-keyed
  mapping of added rows; they are appended as pre-label rows (`class_id` the review's
  player class, `score` 1.0, `added` True; detector rows get `added` False) before the
  labels are applied. `checked_added(saved) -> pd.DataFrame` reads them from a saved
  session, in `PRELABEL_COLUMNS` plus `added`.
- Every reader of a checked review passes them: `pilot.report.load_checked_review` and
  the two calls in `pilot.evaluation` (`labelled_feet`, `with_labels`).
  `pilot_runs.check_teams` only builds the calibration once at start.
- After the kick (`after_kick`): added players are left out entirely, both from the
  denominator of `tracked_share` ("N% of the checked players tracked") and from the IoU
  matching that carries teams onto tracks (Claude's call). The after-kick analyses
  describe what the detector tracked; an addition must not lower a share the club sees.
  Today every pilot config limits `after_kick.kinds` to free kicks, so corners are not
  affected either way.
- `pilot_report.drop_duplicates`: added rows are never dropped, neither by the overlap
  filter nor by the `max_field` cap; they still count toward the cap, so a team over the
  cap loses detector boxes first.
- Report: `set_pieces.csv` gains `added_players` (count among the kick's players after
  duplicates are dropped) in `CSV_EXTRA_COLUMNS`; `run.json` gains `added_players` (sum).
  Nothing in the HTML or PDF changes.
- Briefing: no change; it reads the report's outputs. `corners.csv` gains nothing.

### GSR comparison

`bfcv eval` of a review (`pilot.evaluation.review_scores`) keeps its variants
`prelabels` and `checked` exactly as today (detector boxes only, so earlier results stay
comparable) and gains `checked_added`: the checked labels plus the added players. For
`checked` and `checked_added` it writes:

- the existing `boxes / gsr_players_no_box_3m` (GSR players with no labelled player
  within 3 m), so the gain in recall shows directly;
- new `box_counts` rows, defined as the 2026-12-04 GSR comparison was (Claude's call;
  that comparison was a scratch script and is not kept): corner kick frames only
  (`kind == "corner"`); outfield players only (goalkeeper labels and GSR goalkeepers
  left out); one penalty area per frame, the one where GSR has more outfield players at
  the kick (the crowded, attacked box); our players after `pilot_report.drop_duplicates`
  with the pilot configs' values (`overlap` 0.5, `max_field` 10, as constants in
  `pilot.evaluation`), so the counts are the ones the report shows. Per frame and team:
  our count in that area against GSR's count of the matched side. The team is matched to
  a GSR side by the majority of its matched players (as the purity rows do). Metrics:
  `undercount_mean` (GSR minus ours, mean over team-frames), `within_1` (share with
  |error| at most 1), `exact` (share with error 0). The 2026-12-04 baseline (defenders
  undercounted by 1 to 3 in 13 of 21 Tsukuba B corners) is in these terms.

## What is left to the builder

- Exact status bar wording and colours (added players use their label's colour).
- How `x` finds the player under the pointer (reuse `box_at`, restricted to added ids).
- Test layout, following `tests/test_team_review.py` and `tests/test_pilot_report.py`.

## Owner's decisions

- Added players are not distinguishable in anything a club receives (2026-12-04).
- Approach A, the check file (2026-12-04).
- A re-check option for confirmed frames, timed separately (2026-12-04).

## Calls made by Claude (correctable)

- Shift+click to add, `x` to remove; sticky label for the next addition.
- Box size from the three nearest detector boxes by foot height.
- Metres at click time, stored with the pixels.
- Internal count in `set_pieces.csv` and `run.json` only.
- `box_counts` definition (corners, outfield, crowded box, after duplicates).
- Added players left out of the after-kick analyses, including `tracked_share`.
