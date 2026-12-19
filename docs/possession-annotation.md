# Possession reference annotation (owner instructions)

Status: approved by the owner on 2026-12-15 (decision 2.1-6), with `docs/possession.md`. These
labels are the independent reference for steps 2.3 (development) and 2.6 (final
evaluation). No annotation tool is built: a video player that shows time and a
spreadsheet are enough.

## 1. Independence rules

1. Annotate a window before looking at any possession output, rendered video or contact
   sheet of the engine for that window. The engine's tables for the ten runtime windows
   already exist on disk (`outputs/bench_runtime/runs`); do not open them.
2. Annotate from the video alone. Do not use the shots stage's cut list or main-camera
   labels as a starting point.
3. The final segment's labels are written before the pipeline runs on it, kept in their own
   folder (section 5), and hashed when complete. No development code reads that folder.
4. Annotation conventions are fixed before annotation starts. If a convention has to
   change midway, record it with its date in `notes` and re-check the windows already done.

## 2. Footage

All windows are 60 s, 1920x1080, AV1, 60 fps constant frame rate, under `VIDEO_LOCAL_DIR`
(research-only stream windows, registry rows `streams_<match>`; owner decision 4 of
2026-12-11). Rule for choosing them, fixed before any possession output exists: the two
earliest windows of each of the eight matches whose windows ingest accepts, plus NPL
Victoria `03469` (the engine's development window since step 1.2). 17 windows, 17 min.

| # | `window_id` | File (relative to `VIDEO_LOCAL_DIR`) | Engine output on disk |
|---|---|---|---|
| 1 | `azerbaijan_01527` | `streams/azerbaijan__4Bovze2KgYI/azerbaijan__4Bovze2KgYI__01527.mp4` | runtime run |
| 2 | `azerbaijan_02214` | `streams/azerbaijan__4Bovze2KgYI/azerbaijan__4Bovze2KgYI__02214.mp4` | runtime run |
| 3 | `belarus_01348` | `streams/belarus__z7fLsLa-coM/belarus__z7fLsLa-coM__01348.mp4` | runtime run |
| 4 | `belarus_01954` | `streams/belarus__z7fLsLa-coM/belarus__z7fLsLa-coM__01954.mp4` | runtime run |
| 5 | `estonia_01728` | `streams/estonia__qb_Ji_ala7Y/estonia__qb_Ji_ala7Y__01728.mp4` | runtime run |
| 6 | `estonia_02505` | `streams/estonia__qb_Ji_ala7Y/estonia__qb_Ji_ala7Y__02505.mp4` | none |
| 7 | `kazakhstan_01565` | `streams/kazakhstan__5pNlFTLv2aA/kazakhstan__5pNlFTLv2aA__01565.mp4` | runtime run |
| 8 | `kazakhstan_02269` | `streams/kazakhstan__5pNlFTLv2aA/kazakhstan__5pNlFTLv2aA__02269.mp4` | none |
| 9 | `lithuania_01563` | `streams/lithuania__p1iFq0OPXHI/lithuania__p1iFq0OPXHI__01563.mp4` | runtime run |
| 10 | `lithuania_02267` | `streams/lithuania__p1iFq0OPXHI/lithuania__p1iFq0OPXHI__02267.mp4` | none |
| 11 | `npl_vic_01825` | `streams/npl_vic__HbeU2pQQuas/npl_vic__HbeU2pQQuas__01825.mp4` | runtime run |
| 12 | `npl_vic_02647` | `streams/npl_vic__HbeU2pQQuas/npl_vic__HbeU2pQQuas__02647.mp4` | none |
| 13 | `npl_vic_03469` | `streams/npl_vic__HbeU2pQQuas/npl_vic__HbeU2pQQuas__03469.mp4` | steps 1.2 to 1.7a (older configurations) |
| 14 | `serbia2_01609` | `streams/serbia2__CYXJ0G86eXU/serbia2__CYXJ0G86eXU__01609.mp4` | runtime run |
| 15 | `serbia2_02333` | `streams/serbia2__CYXJ0G86eXU/serbia2__CYXJ0G86eXU__02333.mp4` | none |
| 16 | `venezuela_01542` | `streams/venezuela__SKFKw65sr-k/venezuela__SKFKw65sr-k__01542.mp4` | runtime run; two cuts |
| 17 | `venezuela_02236` | `streams/venezuela__SKFKw65sr-k/venezuela__SKFKw65sr-k__02236.mp4` | none |

The `window_id` is the match prefix and the start second in the full stream. Known
properties, so the set covers the hard cases: the Belarus windows are the unsupported low
camera (calibration 5% and 16%) and `01954` has replays with a "RePlay" overlay and wipes;
Azerbaijan `02214` is mostly non-main camera by the shots stage; Venezuela `01542` has two
cuts; Estonia and NPL Victoria lose about a quarter of their calibration.

**Final segment.** 5 to 10 min of a match not under `streams/` (owner action open:
written permission and a local copy; ACTIVE.md owner decision 5). Same schema, its own
folder.

## 3. What to label

Times are the video player's presentation time in seconds from the start of the file,
to 0.1 s (to 0.04 s where a frame matters). Intervals are half-open: `start_s` included,
`end_s` excluded; consecutive intervals share the boundary. Each file of section 4 covers
its window from 0 to the end without gaps or overlaps. The stream files report a longer
duration than they play (an edit list; NPL Victoria, Venezuela and Belarus measured): label
up to the last frame that plays.

Work in two passes per window.

**Pass 1: the view (about 2 times real time).** Mark every cut and every view interval:

- `live`: the main wide camera at the current moment.
- `replay`: any earlier moment shown again, from the first frame of its wipe or graphic to
  the last frame before the current moment returns. A replay that cuts directly, without
  a wipe, is still a replay.
- `other_view`: the current moment, but a close-up, a different camera, crowd, bench,
  graphics.
- `unknown`: you cannot tell (for example a blurred transition).

**Pass 2: possession (about 3 to 4 times real time), on `live` intervals only.** Label
what the definitions of `docs/possession.md`, section 4, say, as seen:

- `A` or `B`: the team in possession, from the first touch by which one of its players
  controls the ball, through its passes, flights and short loose phases, until the other
  team controls it, the ball goes out, or a cut. Use your football judgement for "short";
  the engine's 2 s and 4 s limits are not the reference's.
- `contested`: players of both teams fight for a ball that neither controls.
- `loose`: in play, nobody in possession for longer than a short loose phase (a long
  bouncing ball, a ball rolling between groups).
- `stopped`: the ball is out of play or play is stopped and visible as such (throw-in
  being taken, corner set-up, a foul whistled and play halted, a goal celebration in the
  wide view). Starts when the ball crosses the line or play visibly stops; ends at the
  restart touch.
- `unknown`: you cannot see who has the ball (ball off screen while the camera follows
  something else, heavy occlusion).

Per possession interval, optional flags: `keeper` (a goalkeeper in control, hands or
feet), `set_piece` (from a restart), `in_flight` (the interval is mostly a ball in the
air), `unsure`.

## 4. Files and schema

Three CSV files for the development set and three for the final segment. UTF-8, comma
or semicolon between fields (semicolon accepted 2026-12-16, as Numbers exports under a
decimal-comma region), a point in decimals (`12.4`), header row, one row per interval or
cut.

`windows.csv`

| Column | Example | Meaning |
|---|---|---|
| `window_id` | `venezuela_01542` | From section 2 |
| `video` | `streams/venezuela__SKFKw65sr-k/venezuela__SKFKw65sr-k__01542.mp4` | Relative to `VIDEO_LOCAL_DIR` |
| `team_a` | `white shirts, dark shorts` | Kit description that defines A for this window |
| `team_b` | `red shirts` | Kit description that defines B |
| `keeper_a`, `keeper_b` | `yellow` | Keeper kits, if visible |
| `left_to_right` | `A` | Which team attacks left to right at the window's start, if known |
| `pass1_done`, `pass2_done` | `2026-12-16` | Dates |
| `minutes_spent` | `9` | Time spent, both passes |
| `notes` | | Anything that affects the labels |

`views.csv`

| Column | Example |
|---|---|
| `window_id` | `venezuela_01542` |
| `start_s` | `0.0` |
| `end_s` | `2.1` |
| `view` | `live`, `replay`, `other_view`, `unknown` |
| `cut_at_start` | `hard`, `wipe`, `dissolve`, `none` (the first row of a window: `none`) |
| `notes` | |

A cut between two views of the same kind (main camera to main camera) is a new row with
the same `view` and `cut_at_start` set. A wipe of a replay is part of the replay row.

`possession.csv`

| Column | Example |
|---|---|
| `window_id` | `venezuela_01542` |
| `start_s` | `12.4` |
| `end_s` | `17.9` |
| `state` | `A`, `B`, `contested`, `loose`, `stopped`, `unknown` |
| `flags` | `keeper;set_piece` (semicolon-separated, may be empty) |
| `notes` | |

`possession.csv` covers only the `live` rows of `views.csv`, exactly (its intervals tile
them). Mapping to `docs/possession.md`: `loose` beyond the short phase is
`unattributed`; `stopped` is the observed stoppage P; `unknown` is K.

Team A and B in the reference are defined by the kit columns. The engine's A and B are
cluster labels; before any score is read, they are mapped to the reference's by comparing
the engine's team crops with the kit descriptions by eye, and the mapping is recorded
(as for the GSR test identity check, ACTIVE.md 5.8, D-identity). The mapping is never
chosen to maximise agreement.

## 5. Where the files live

In the workspace, not in git (`data/` is ignored):

- `data/annotations/possession/dev/windows.csv`, `views.csv`, `possession.csv`
- `data/annotations/possession/final/` the same three, for the final segment only. When
  complete, its SHA-256 per file is recorded in ACTIVE.md before the final run. Step 2.3's
  loader refuses any path under `final/`; only step 2.6's configuration reads it.

A small validator (step 2.3a, `docs/plans/ACTIVE.md` section 5.15) checks the schema:
known values, no gaps or overlaps, every `live` interval tiled by possession rows, times
inside the video. Run it after each window:

```bash
uv run python -m bfcv.engine annotations --init    # once: the three files, 17 windows listed
uv run python -m bfcv.engine annotations           # check data/annotations/possession/dev
uv run python -m bfcv.engine annotations --final   # the final segment: issues and hashes only
```

It exits with status 1 on any error and lists each with its file and line (the header is
line 1). Completeness is required only once a pass's date is set in `windows.csv`.

## 6. Ambiguous situations (conventions)

| Situation | Label |
|---|---|
| A one-touch pass or a first-time clearance | The passer's team had possession for that touch; continue to the next control |
| A deflection off an opponent that does not stop the ball (a block, a touch in a duel) | No change: the deflecting player did not control it. If the ball then runs loose for long, `loose` |
| A tackle that knocks the ball away, nobody controls it | `contested` during the duel, then `loose` if it runs free, then the team that controls it |
| A 50/50 header between opponents | `contested`, then whoever controls the landing ball |
| A header or chest control to a teammate | The header's team keeps possession |
| An interception in the air (a header by an opponent) | The interceptor's team from the header only if it directs the ball to a teammate or to itself; otherwise `contested` or `loose` |
| Keeper catches or holds the ball | Keeper's team, flag `keeper` |
| Where a `keeper` interval starts and ends (added 2026-12-19) | From the keeper's first controlling touch until the ball leaves the hand or foot; the team's possession then continues without the flag |
| Keeper plays the ball with a single touch, goal kicks included (added 2026-12-19) | Keeper's team, no `keeper` flag: the touch is shorter than the labels' precision |
| Keeper parries a shot | No control: `loose` until someone controls it |
| Ball hits the referee | No change; `loose` if it runs free |
| Ball hits the post or crossbar and stays in play | `loose` until controlled |
| Ball out but play goes on (missed by the officials) | Label what the match does: play continued, so continue |
| Ball crosses the line, camera does not show it | `stopped` from when it is evident (players stop, ball retrieved), not guessed earlier |
| Quick free kick or throw-in | `stopped` from the whistle or ball out until the restart touch, however short |
| Advantage played after a foul | No stoppage: continue |
| Camera follows a player while the ball is off screen | `unknown` while you cannot tell who has the ball; the team in possession if it is evident (the ball is at the feet of a player just off the frame edge and play obviously continues) and flag `unsure` |
| A shot that goes out | Shooter's team until the ball crosses the line, then `stopped` |
| Shielding the ball near the touchline | The shielding team, if the ball is under that player's control |
| Replay starting without a wipe | `replay` from the first frame of earlier footage |
| Split screen or picture-in-picture with the live match | `other_view` unless the live wide view fills most of the frame |
| Two teams with similar kits | Note it in `windows.csv`; flag `unsure` where you cannot tell |

## 7. Minimum required annotation

1. Pass 1 (views and cuts) on all 17 development windows. This alone measures the shots
   stage's cuts and replay leakage (`docs/possession.md`, section 7.4) and can be done
   first.
2. Pass 2 (possession) on all 17 development windows.
3. Both passes on the final segment, before its pipeline run.

About 17 min of development footage at about 5 to 6 times real time is 1.5 to 2 h; a
10 min final segment about 1 h. If time is short, pass 2 on the eight windows of one per
match comes first (the earliest window of each match: rows 1, 3, 5, 7, 9, 11, 14, 16), then
the rest.

A second annotator on two windows (or the owner again a week later, without looking at
the first labels) would give an agreement figure that bounds how precise any automatic
number can be. Optional, recommended.
