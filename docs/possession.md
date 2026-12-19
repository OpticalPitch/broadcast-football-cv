# Possession: definitions, evidence and evaluation (step 2.1)

Status: approved by the owner on 2026-12-15 (decisions 2.1-1 to 2.1-5 of section 9). This
document replaces section 6 of `docs/plans/ACTIVE.md` as the definition the possession
engine (step 2.2, `src/bfcv/engine/possession.py`) and its benchmark (step 2.3) follow.
Step 2.2 implements spatial mode (arm P2), step 2.3 adds the image fallback (arm P3). It
passed section 5.2's bar on 2026-12-19, not without Belarus, and no engine config sets it yet
(`docs/plans/ACTIVE.md`, section 5.18); the interpretations step 2.2 had to make where this
text is silent or loose are listed in `docs/plans/ACTIVE.md`, section 5.11 (approved by
the owner on 2026-12-15). Every
threshold named here is a starting candidate to be set on development data, not a
validated football definition.

Annotation instructions for the reference labels: `docs/possession-annotation.md`.

## 1. Scope

v0.2 measures team possession in a 5 to 10 min broadcast segment, from the engine's
contract tables only (`docs/plans/ACTIVE.md`, section 4). The possession layer never runs
a detector, tracker, team model or calibration. It does not detect events: a change of
possession is not called a tackle, an interception or a recovery, and no event type is
written.

Three questions are kept apart throughout:

- **A. What does the video show?** (video observation state)
- **B. What is the match and the ball doing?** (match and ball state)
- **C. Who has the ball?** (possession attribution)

They are separate dimensions, not one list. The ball can be in flight while a team keeps
possession; a replay can show an earlier possession without adding live time; a close-up
can be on screen while play goes on unseen.

## 2. Time

Three clocks, never mixed:

| Clock | Meaning | Source | v0.2 |
|---|---|---|---|
| Source video time `t_s` | Presentation time in the video file, seconds from its first frame | `frames.parquet` (ingest) | The time base of every table, export and the viewer |
| Observed live-play time | The part of source time in which the current match moment is on the main camera (A = `live`) | Derived here | Reported |
| Official match time | The referee's clock | Broadcast clock graphics, event feeds | Not reconstructed. Used only where a dataset supplies it (SoccerTrack v2 `gameTime`) |

**Frame durations.** A processed frame `i` stands for the half-open interval
`[t_s(i), t_s(i+1))`; the last frame of a run stands for one processed frame period. So
every duration below is a sum of frame durations, all categories of section 6.1 sum
exactly to the source duration, and nothing depends on a frame count. Every threshold is
in seconds; at the processed 25 fps, 0.2 s is five frames, but the rule is written in
seconds.

## 3. The three dimensions

### 3.1 A. Video observation state (per processed frame, one value)

| Value | Meaning | Engine evidence in v0.2 |
|---|---|---|
| `live` | Observable live play: the main camera (wide view) shows the current match moment with enough of the pitch to place players and ball | Shots stage `main_wide` and not flagged as replay |
| `replay` | Footage of an earlier match moment, at any speed or angle, including its wipe or transition graphics | None yet: the shots stage calls main-camera replays and wipes `main_wide` (section 9, risk 5 of ACTIVE.md). Measured first (section 7.4) |
| `other_view` | The current moment, but not the main wide view: close-ups, player or coach shots, crowd, bench, full-screen graphics, a non-main camera angle | Shots stage `close` or `other` |
| `unknown` | The state cannot be determined | Shots stage `unknown`; frames outside any shot |

**Unobserved match activity** is not a property of a frame's pixels: it is what the live
match does while the video shows something else. Every second of `replay` and
`other_view` in a continuous broadcast is a second in which the current match is not
observed. It is therefore reported as a derived duration (section 6.1), not as a fifth
frame value. A gap in the source video (a cut-away for an advertisement that drops match
time, a stream discontinuity) is reported as unobserved too when the footage registry or
the annotation records it; the engine cannot see it. Owner decision 2.1-1 confirms this
choice.

Rules:

- Only `live` frames can carry possession. `replay`, `other_view` and `unknown` frames
  carry no team possession and are never counted towards A or B.
- A non-live frame is not evidence of a stoppage. Play may continue during a close-up; it
  may also have stopped. B is `unknown` on such frames unless an observed stoppage spans
  them (section 3.2).
- A main-camera shot is not by itself evidence of live play. Until replays are told apart,
  `live` means "main camera, not known to be a replay", and replay leakage is measured and
  reported (section 7.4).

### 3.2 B. Match and ball state (per `live` frame, four separate fields)

| Field | Values | Meaning |
|---|---|---|
| Play state | `in_play`, `stopped`, `unknown` | `stopped`: an observed stoppage, the ball out of play. `in_play`: evidence that play runs (section 4.6). Otherwise `unknown` |
| Ball observation | `observed`, `missing`, `rejected` | `observed`: a ball box on this frame (B1a has no position without a box). `missing`: no box. `rejected`: a box the possession layer refuses as a probable false ball (section 4.5). A missing ball and a wrong ball are different failures and are counted apart |
| Ball height | `ground`, `in_flight`, `unknown` | `in_flight`: possibly airborne, by the ball's apparent size against the expected size (`size_ratio` at least `air_ratio`, interim 2.0) or its speed (at least `v_flight`, 25 m/s), or no valid calibration to judge either. Its ground-plane projection is then not a pitch position (`projection_reliable` false) |
| Ball control | `player`, `contested`, `loose`, `unknown` | Section 4.1. `loose`: in play, observed, controlled by no one and not contested |

On non-live frames all four are `unknown`. A stoppage seen before a cut to a replay or a
close-up is not carried through it: the non-live time is counted as unobserved (section
6.1), whatever the match did meanwhile.

### 3.3 C. Possession attribution (per `live` frame)

| Field | Values | Meaning |
|---|---|---|
| Controller | a `track_id` or null | The player in control (section 4.1). A track id is never a player identity; a new id after an occlusion is a new controller at player level |
| Team possession | `A`, `B`, `contested`, `unattributed`, `unknown`, `none` | `A`, `B`: the team in possession (section 4.2), including passes, flight and short loose phases. `contested`: opponents dispute a ground ball with no control. `unattributed`: in play and observed, but no team can be credited (a long loose ball, a long flight, a controller whose team is unknown). `unknown`: the evidence needed to decide is missing. `none`: not applicable, because the frame is not `live` or play is `stopped` |

`contested` and `unattributed` are never allocated to a team. `unknown` is never
allocated to anything.

## 4. Rules

Thresholds are named in `code` with a starting candidate in brackets. Spatial values are
pitch metres and seconds. The image fallback has its own thresholds (section 5.2), never
derived from these by a nominal height.

### 4.1 Player control

A player (role `player` or `goalkeeper`, not `referee`) **establishes control** when, on
`live` frames with the ball `observed`, `ground` and inside the pitch or within 1 m of it:

1. the ball is within `r_enter` (1.2 m) of the player's foot point,
2. the ball's speed relative to the player is at most `v_rel` (3 m/s), where both
   velocities exist, and
3. both hold for at least `t_enter` (0.2 s).

Control starts at the first frame of that window (back-dated, so a 0.2 s confirmation does
not shift every transition by 0.2 s). Of several qualifying players the nearest wins; if
the nearest opponent is within `r_contest` (= `r_enter`) too, the ball is `contested`
instead (section 4.4).

Control is **held** until the ball is more than `r_exit` (2.0 m) from the controller for
at least `t_exit` (0.2 s), another player establishes control, or a reset of section 4.7
applies. Control ends at the first frame of the exit window.

### 4.2 Team possession: start, persistence, change, end

**Start.** Team possession of team T starts when a player whose team is T establishes
control. It does not start from proximity alone, from a restart position, or from a
controller whose team is `unknown`.

**Persistence.** Once T has possession it continues, with team possession T, through:

- passes and clearances: the ball leaves the controller and travels, on the ground or in
  flight, until the next control;
- control by a teammate (a completed pass): possession stays T; the controller changes;
- a `loose` ball for up to `t_loose_max` (2 s) and an `in_flight` ball for up to
  `t_flight_max` (4 s), counted from the end of the last control;
- a `missing` ball for up to `t_gap_max` (0.5 s) (section 4.5);
- a `contested` interval that ends with T's control again: it is recorded as `contested`,
  never as T, and possession of T resumes without a transition.

**Change.** Possession changes from T to the other team U when a player of U establishes
control. The interval between T's last control and U's control stays T up to the limits
above; beyond them it is `unattributed`. A change of possession is reported as a
transition only. It is not labelled a tackle, interception or recovery.

**End without change.** Possession of T ends, and team possession becomes:

- `none` at an observed stoppage (section 4.6) or at the first non-live frame;
- `unattributed` when a loose phase exceeds `t_loose_max` or a flight exceeds
  `t_flight_max`, from that moment until the next control or stoppage;
- `unknown` when the ball is missing for longer than `t_gap_max`, calibration and fallback
  are both unavailable (section 5), or after a reset (section 4.7), until control is
  established again.

### 4.3 Airborne balls

An `in_flight` ball has no reliable pitch position: its ground-plane projection lies
behind the ball along the camera ray, by up to many metres. Therefore:

- no player establishes control of an `in_flight` ball, and no contest is judged on one;
- the flight belongs to the team that had possession before it, within `t_flight_max`;
- a header or chest control is credited when the ball is back on the ground and a player
  establishes control by section 4.1 (it shows as a short delay, measured in the
  transition timing error);
- distances to an airborne ball are never written as metres.

The interim `air_ratio` 2.0 flags only 8 of 22 airborne balls in section 5.7's by-eye
sample, so many airborne balls will look like ground balls. Step 2.3 measures what this
does to possession before any change to the ball flag (ACTIVE.md, owner decision 4 of
2026-12-11).

### 4.4 Contested balls

The ball is `contested` when, on a `ground` and `observed` ball, players of both teams are
within `r_contest` of it for at least `t_enter` and neither has established control
alone. A contest ends when one player establishes control, the ball leaves both by more
than `r_exit`, or a reset applies. Contested time is reported as its own duration and is
never allocated. A ball that is contested and then leaves both players is `loose`, and
the possession that held before the contest continues under the loose limit.

### 4.5 Missing and false ball observations

- **Missing.** No ball box on a frame. Up to `t_gap_max` (0.5 s), every state holds (player
  control, team possession, contest). Beyond it, team possession becomes `unknown` from
  `t_gap_max` after the last observation until control is established again. B1a's
  longest observed gap on the NPL Victoria window is 0.9 s; most gaps are shorter.
- **Rejected (probable false ball).** A ball box the possession layer refuses: it needs a
  speed above `v_reject` (40 m/s, the assembly's ball limit) to be reached from the last
  accepted ball in the elapsed time, or it stays within one ball diameter of the same
  image point for longer than `t_static` (2 s) while no player is within `r_exit` (a
  lamp, a logo, a ball beside the pitch). A rejected box counts as missing for the rules
  above and is counted apart in the quality report.
- The detector's raw score (`score_raw`) may be used as a feature with a threshold set on
  development data. It is never described as a probability.

### 4.6 Observed stoppages and play state

`stopped` needs positive evidence on `live` frames:

1. the ball `observed`, `ground` and beyond a touchline or goal line by more than `m_out`
   (1.0 m) on a valid calibration, for at least `t_out` (0.4 s); or
2. a restart seen: the ball static for at least `t_restart` (2 s) at a restart position
   (touchline, corner arc, goal area, centre spot) on a valid calibration.

A stoppage ends at the first control or contest after it. `in_play` needs evidence too:
control, a contest, or an observed ball moving inside the pitch within the last
`t_gap_max`. Otherwise the play state is `unknown`.

The first version (step 2.2) may implement rule 1 only and leave rule 2 to step 2.3 if
rule 1's errors justify it. Without a valid calibration no out-of-play decision is made:
the play state is `unknown`, not `stopped` (the image fallback does not judge lines).

### 4.7 Camera cuts and resets

Every shot boundary (a cut) ends player control, contests and team possession: on the
first frame of a new shot the state is `unknown`, and team possession starts again only
when control is established in the new shot. Nothing is bridged across a cut, even
between two main-camera shots of the same moment (ACTIVE.md, section 3, "Shot first").
This costs coverage after every cut; the cost is reported (unknown time after cuts).

A stoppage observed before a cut does not carry into the new shot either: after a cut the
play state is `unknown` until evidence of section 4.6.

### 4.8 Tracking identity changes

Player control is tied to a `track_id`. When the controller's track ends and a new track
of the same team starts within `t_gap_max` and `r_exit` of it (an id switch after an
occlusion), team possession continues without a transition; the controller changes and
the frame carries the reason `controller_track_changed`. A track id is never treated as a
player identity, so no per-player statistic is published in v0.2.

When a track changes team within itself (a cross-team transfer, section 5.8 of ACTIVE.md),
the team of each frame is the team of that frame's tracklet. A transition caused only by
an identity transfer is a known false transition; step 2.3 measures how many transitions
coincide with a tracklet change.

### 4.9 Unknown team assignments

A controller whose team is `unknown`:

- does not start team possession and does not change it;
- during T's possession, is treated as a loose ball for T's limits: possession stays T up
  to `t_loose_max`, then becomes `unattributed`;
- outside any possession gives `unattributed`.

An unknown team is never guessed from proximity to teammates or from the side of the
pitch.

### 4.10 Goalkeepers and referees

- **Goalkeepers.** S2 emits no goalkeeper box, so keepers are tracked as players and get a
  team from the teams stage; on GSR test about half of keeper rows have the right team.
  Keepers take part in control and contest like any player. Two known failure modes are
  accepted for v0.2 and reported: a keeper given the wrong team (a false transition at a
  catch or goal kick), and a ball held in the hands, which is above the ground and may fail
  `r_enter` or be flagged `in_flight`. The annotation marks keeper possessions so these
  are measured (`docs/possession-annotation.md`). A keeper rule is a step 2.x decision
  (ACTIVE.md, owner decision of 2026-12-13).
- **Referees.** Tracks with role or team `referee` never control the ball and never count
  in a contest. A ball that touches a referee stays in play and is `loose` (Law 9).

## 5. Evidence hierarchy

Each `live` frame's decision records its evidence mode: `spatial`, `image` or `none`.

### 5.1 Spatial mode

Used where the frame's calibration is valid (`calib_valid`), the ball is `observed`,
`ground` and has pitch metres, and the candidate players have pitch metres on the same
frame. Evidence: player-to-ball distance in metres, relative speed in m/s (from the
assembly's 1.0 s player window and 0.12 s ball window), ball observation, team
assignment, projection reliability and the time each condition has held. Player and ball
are projected through the same homography, so the distance between them is less
sensitive to a calibration error than either position; out-of-play tests use absolute
positions and are more sensitive.

### 5.2 Image-space fallback

Used only where spatial mode is unavailable because the calibration is invalid, and only
if step 2.3 shows it meets the bar below. Distances are in units of the candidate player's
box height: `d_img = |ball centre - foot point| / box height`, both in pixels of the same
frame; relative speed in box heights per second. Thresholds `r_enter_img`, `r_exit_img`,
`v_rel_img` are set on development data separately from the spatial ones. Starting
candidates: 0.67, 1.1 and 1.7 box heights (the spatial ones divided by 1.8 m), used only
to start the grid.

These are approximate visual relationships, not distances. They are written with
`dist_unit: px_norm` and are never converted to or presented as metres. Image mode makes
no out-of-play decision and judges no ball height beyond `size_ratio`.

**Quality bar, fixed before step 2.3.** The fallback is enabled (arm P3) only if, on the
development windows held out by match, its time-weighted accuracy on the frames it decides
is no more than 5 points below spatial mode's on the frames spatial mode decides, and its
wrong confident attribution (section 7.3) is no higher than spatial mode's plus 3 points.
Otherwise those frames stay `unknown`. Since 2026-12-19 (owner decision 2.3-7) the same two
conditions must also hold for image mode alone against spatial mode on calibrated frames
(ACTIVE.md, section 5.18). Image-mode coverage and accuracy are always
reported apart from spatial mode, never pooled into one number.

### 5.3 Unknown

When neither mode has enough evidence (no valid calibration and the fallback is off or
fails its bar; the ball missing beyond `t_gap_max`; no player track near the ball; after a
reset), the layer abstains: team possession `unknown`, evidence mode `none`, with a
reason code. It never forces an assignment.

### 5.4 Raw scores

Detector scores, team margins and the layer's own `conf_raw` are raw model or rule
outputs. They may rank or gate decisions with thresholds set on development data. They
are never called probabilities, and no calibration of them to probabilities is claimed.

## 6. Statistics

### 6.1 Durations (seconds of source time; one partition)

Every processed frame falls in exactly one row of this partition, so the rows sum to the
source duration S:

| Symbol | Duration | Frames |
|---|---|---|
| R | Replay footage | A = `replay` |
| O | Other views | A = `other_view` |
| V | Unknown view | A = `unknown` |
| P | Observed stoppage | A = `live`, play `stopped` |
| T_A, T_B | Team A, team B possession | A = `live`, team possession `A`, `B` |
| C | Contested | A = `live`, team possession `contested` |
| U | Unattributed | A = `live`, team possession `unattributed` |
| K | Unknown in live view | A = `live`, team possession `unknown` (play `in_play` or `unknown`) |

Derived (not further rows of the partition):

- Source duration: S = R + O + V + L.
- Observable live-view duration: L = P + T_A + T_B + C + U + K.
- Observed in-play duration: I = T_A + T_B + C + U + (K on frames with play `in_play`).
- Unobserved duration: R + O (the current match not on screen), with R also reported on
  its own. Plus any registry-recorded gaps in the source.
- Unknown duration: K + V, each also on its own.
- Known-team duration: T_A + T_B.

### 6.2 Overlapping measures (reported beside the partition, never added to it)

| Measure | Definition |
|---|---|
| Ball observation coverage | Share of L with the ball `observed`; also `missing` and `rejected` shares |
| Valid calibration coverage | Share of L with `calib_valid` |
| Spatial-mode coverage | Share of L whose team possession (any value other than `unknown` and `none`) was decided in spatial mode |
| Image-fallback coverage | The same share decided in image mode |
| In-flight and loose time inside possession | Share of T_A + T_B with the ball `in_flight`, `loose` or `missing` within the limits |
| Unknown after cuts | Part of K from a cut to the first control |

### 6.3 Shares

- Team A share = T_A / (T_A + T_B); team B share = T_B / (T_A + T_B).
- Always reported with: known-team coverage (T_A + T_B) / L and (T_A + T_B) / S, and the
  excluded time itemised (C, U, K, P, R, O, V).
- Observed possession describes the observed live time of the segment only. It is not
  claimed to represent the whole match or the unobserved time, and no full-match
  extrapolation is made in v0.2.
- Replayed footage never adds possession: replay frames carry no team possession by rule.
  Where a replay is not recognised (A wrongly `live`), its possession counts; that is
  replay leakage and is measured (section 7.4).
- Team possession continues through passes, airborne balls up to `t_flight_max` and loose
  intervals up to `t_loose_max`; these limits are reported with every share.

## 7. Evaluation methodology (step 2.3)

### 7.1 References

1. **Owner annotations of broadcast windows** (`docs/possession-annotation.md`):
   intervals of A (view state), cuts, and C with play stoppages, made without seeing any
   possession output. The main reference for broadcast.
2. **SoccerTrack v2 events** (CC BY 4.0, fixed panorama camera, ten matches). Each event
   has a frame, a team side and a player id; there are 12 classes (`PASS`, `DRIVE`,
   `HIGH PASS`, `OUT`, `CROSS`, `THROW IN`, `BALL PLAYER BLOCK`, `PLAYER SUCCESSFUL
   TACKLE`, `SHOT`, `FREE KICK`, `HEADER`, `GOAL`). They are touches, not possession
   intervals. Conversion, fixed before use:
   - a touch event (every class except `OUT`, `GOAL`, `BALL PLAYER BLOCK`) by side s at
     frame f marks s in control at f;
   - between consecutive touches of the same side: that side;
   - between a touch of side s and the next touch of side t != s: s, up to `t_ref_max`
     (2 s, the same as `t_loose_max`) after s's touch; the remainder is `unattributed`;
   - `BALL PLAYER BLOCK` is a deflection, not control: it neither starts nor ends a
     possession;
   - `OUT` starts a stoppage that lasts until the next restart event (`THROW IN`,
     `FREE KICK`, or the next touch); `GOAL` starts one that lasts until the next touch
     (the kick-off);
   - sides map to A and B per half from the dataset's sides.
   This is a last-touch reference with a loose limit, not a frame-level control label. Its
   transitions are exact to about 0.12 s (event alignment); its loose phases are
   approximate. It is reported as an event-derived reference, never as frame-level
   ground truth.

   **Circularity.** SoccerTrack v2's ball track is interpolated between the annotated
   ball events (straight lines at constant speed between anchors; release notes v1.2). With
   ground-truth inputs, the ball sits on a player at every event by construction, so
   accuracy against the event reference is optimistic. It is reported with that warning,
   and it tests the possession logic only.
3. **SoccerNet GSR** has positions, teams and ball positions but no possession labels; it
   is not a possession reference.

### 7.2 Two input conditions

| Condition | Inputs | Reference | What it isolates |
|---|---|---|---|
| G (ground-truth inputs) | SoccerTrack v2 game-state positions and teams, its ball track | SoccerTrack events, converted as in 7.1 | The possession logic alone, on a fixed camera, without cuts or replays |
| E (engine outputs) | The frozen engine's tables on the broadcast development windows | Owner annotations | Logic plus upstream computer vision on broadcast |

No broadcast footage has ground-truth tracking and possession together, so the two
conditions differ in camera domain as well as in input quality. The gap between them is
read with that in mind. Condition E is not run on SoccerTrack's panorama: the engine's
calibration is not built for it.

Data use: SoccerTrack 128057 is the held-out match of the set-piece work and section 8's
possession row; 132831, the detector test match, is held out beside it (owner,
2026-12-15). Both are read once, at the end. Parameters are set on the other eight matches
by leaving one match out; 118578 already set set-piece thresholds (optimistic, reported).
On broadcast, thresholds are set on the development windows by leaving one match out
(eight matches). The final segment (step 2.6) is never used for tuning.

### 7.3 Metrics

All time-weighted, in seconds of source time, per window, per match and pooled; by
condition (calibration coverage band, ball observation band, evidence mode) as well as
pooled. Frames within 0.2 s of a reference boundary are scored but also reported without,
to show how much is boundary jitter.

| Metric | Definition |
|---|---|
| Conditional accuracy | On reference `live` in-play time where the reference says A or B and the prediction says A or B: share of matching time |
| All-interval accuracy | On all reference `live` in-play A or B time: matching time divided by all of it (abstention counts as not matching). Prevents abstention from inflating accuracy |
| Known-team coverage | Predicted A or B time on reference A or B time |
| Wrong confident attribution | Predicted A where the reference says B and vice versa, as a share of reference A or B time |
| State accuracy | Agreement over the full partition of section 6.1 (A, B, contested, unattributed, stopped, unknown, non-live), with a confusion matrix |
| Share error | Predicted team A share minus reference team A share, in percentage points, each on its own coverage; also on the time both cover |
| Transition timing | Reference A-to-B and B-to-A changes matched one to one to predicted ones within 3 s; median and p90 absolute offset of matched pairs, plus missed and spurious transitions per minute |
| Replay leakage | Predicted team possession (A, B or contested) on reference `replay` and `other_view` time, in seconds and as a share of that time |
| Unknown and unattributed | K, U and C as shares of L, beside the reference's own shares |

Accuracy is never reported without its coverage, and the all-interval accuracy is reported
next to the conditional one.

### 7.4 Replay leakage before any replay detector

From the annotated view intervals alone (before any possession output), the share of
reference `replay` and `other_view` time that the shots stage calls `main_wide` is the
upper bound of replay leakage. If it is below 2% of live-view time on the development
windows, no replay detector is proposed; above it, a proposal is written with the measured
number (ACTIVE.md, section 10).

### 7.5 Arms

All arms read the same tables and are scored by the same code on the same frames.

| Arm | Rule |
|---|---|
| P0 | Nearest player: on each `live` frame with an observed ball, the team of the nearest player (metres where calibrated, box heights otherwise); no hysteresis, no persistence; `unknown` without a ball or a player |
| P1 | The reference reel's rule: a player gains possession when the ball is within 45 px of the player for 40 consecutive frames; the team holds until another player qualifies. Applied literally in processed-frame pixels at 1080p and 25 fps (40 frames = 1.6 s); the reel's resolution and frame rate are not known, recorded as an assumption |
| P2 | This document's engine, spatial mode only: frames without valid calibration are `unknown` |
| P3 | P2 with the image fallback, only if it passes section 5.2's bar |

Upstream alternatives (B1c and B1d for the ball, velocity windows, `air_ratio`, a keeper
rule, a calibration feature guard, a replay detector) are diagnostic follow-ups, tried only
where an arm's errors point at them, and then on development data.

## 8. Contract (`possession.parquet`, amended before its first producer)

Contract v1 names a `possession` table that no stage writes yet. Its single
`ball_control` and `team_possession` mix dimensions (`out_of_play`, `dead`). Proposed
replacement, still `schema_version` 1 because nothing produces or reads the old one (owner
decision 2.1-4):

| Column | Values |
|---|---|
| frame columns | `run_id`, `frame`, `source_frame`, `t_s`, `shot_id` |
| `dur_s` | the frame's duration (section 2) |
| `view_state` | `live`, `replay`, `other_view`, `unknown` |
| `play_state` | `in_play`, `stopped`, `unknown` |
| `ball_obs` | `observed`, `missing`, `rejected` |
| `ball_height` | `ground`, `in_flight`, `unknown` |
| `ball_control` | `player`, `contested`, `loose`, `unknown` |
| `controller_track_id` | nullable int |
| `team_possession` | `A`, `B`, `contested`, `unattributed`, `unknown`, `none` |
| `evidence_mode` | `spatial`, `image`, `none` |
| `reason` | one reason code (below) |
| `dist`, `dist_unit` | distance from the ball to the controller or nearest candidate; `m`, `px_norm` or `none` |
| `second_dist` | the same for the nearest opponent (the margin of the decision) |
| `rel_speed` | m/s or box heights per second, as `dist_unit` |
| `conf_raw` | nullable, a raw rule score, never a probability |

Reason codes: `non_live_view`, `after_cut`, `control_established`, `control_held`,
`teammate_control`, `opponent_control`, `controller_track_changed`, `pass_or_flight`,
`loose_within_limit`, `loose_expired`, `flight_expired`, `contested`, `ball_missing_hold`,
`ball_missing_expired`, `ball_rejected`, `controller_team_unknown`, `calibration_invalid`,
`stoppage_out_of_line`, `stoppage_restart`, `no_candidate`.

Exports (step 2.4, `src/bfcv/engine/exports.py`; its interpretations in
`docs/plans/ACTIVE.md`, section 5.13): `possession_spans.csv` (one row per maximal
interval of one team possession value within one shot, with start and end `t_s`, end
reason and evidence shares),
`match_stats.json` (section 6, every duration and share with its denominator and the
thresholds used) and `quality_report.json` (section 6.2's coverages, reason-code
durations, rejected balls, unknown after cuts).

## 9. Owner decisions requested

1. **2.1-1 Video states.** `live`, `replay`, `other_view`, `unknown` per frame, with
   unobserved match activity reported as the derived duration R + O, not a frame value.
2. **2.1-2 Possession rules.** Section 4: control with hysteresis; team possession through
   passes, flights up to 4 s and loose balls up to 2 s; contested and unattributed never
   allocated; a reset at every cut; unknown teams never allocated; no event labels.
3. **2.1-3 Denominators.** Section 6: the partition and the shares, with known-team
   coverage and itemised excluded time always reported.
4. **2.1-4 Contract.** Replace the unproduced v1 `possession` table by section 8's columns
   without a version bump.
5. **2.1-5 Evaluation.** Section 7: the event conversion for SoccerTrack (with its
   circularity warning), the two input conditions, the metrics with all-interval accuracy
   beside conditional accuracy, the replay leakage measurement before any detector, arms P0
   to P3, and the image fallback's bar.
