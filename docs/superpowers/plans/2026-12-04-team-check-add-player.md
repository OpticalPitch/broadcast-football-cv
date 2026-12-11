# Team check: add a missed player. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the analyst add a player the detector missed (Shift+click on the feet) and re-check confirmed frames, so kick-frame counts are right, and measure the gain against GSR.

**Architecture:** Added players live in the check file (`clicks.json`) per frame, next to the labels; `team_review.with_labels` appends them as ordinary rows (`added` True), so the report, briefing and evaluation read them without further change. `bfcv teams` builds the review's calibration once to place a click in metres. A re-check option reopens confirmed frames of one kind, timed separately.

**Tech Stack:** Python 3.11, numpy, pandas, OpenCV (existing window), pytest.

**Spec:** `docs/superpowers/specs/2026-12-04-team-check-add-player-design.md`

## Global Constraints

- Added box ids start at `ADDED_BOX_ID0 = 10000`, unique within a frame.
- Positions in pitch metres from `pilot.camera.review_arm(cfg, root, workspace)`, the calibration the pre-labels used. A click off the pitch (`soccertrack_positions.on_pitch(x, y, cfg.pitch_margin_m)` false) is not added.
- Box estimate: centred on `fx`, bottom at `fy`, width and height the medians of the 3 detector player boxes (label not `referee`, `other`) of the frame whose bottom `y2_px` is nearest `fy`; fewer than 3: all of them; none: 25 x 70 px.
- New player's label: the current label of the last player added in this session (after any cycling); the session's first: `labels[0]` (`A`).
- Added rows: `score` 1.0, `class_id` the review's `player_class`, `added` True; detector rows `added` False.
- `drop_duplicates` never drops an added row; added rows still count toward `max_field`.
- After the kick, added players are left out of `track_teams`, `carry_teams` and the `tracked_share` denominator.
- Nothing in report or briefing HTML/PDF/clips distinguishes added players. Internal only: `added_players` in `set_pieces.csv` (`CSV_EXTRA_COLUMNS`) and the sum in the report's `run.json`.
- Re-check: `recheck_seconds` and `reopened` per frame; changes while reopened carry `"recheck": true`; `--recheck` refused while frames are reopened.
- Old check files (no `added`, `recheck_seconds`, `reopened`) load unchanged.
- Product code only; no research imports; English; no em dashes in prose.

## Review Focus

1. A check file written before this change, and one with additions, both resume exactly (labels, additions, times, confirmation). Test in Task 1.
2. Removing an added player removes its label too, so `checked_labels` never returns a label for a box id that has no row (`with_labels` would silently ignore it, hiding a bug). Test in Task 1.
3. A Shift+click that lands on an existing box cycles that box, never adds on top of it. Test in Task 3.
4. The calibration failing at `bfcv teams` start (no `VIDEO_LOCAL_DIR`, `CalibrationRefused`) exits 1 with the error before any window opens. Test in Task 3.
5. The new `box_counts` for `checked` reproduce the 2026-12-04 baseline on real data (defenders undercounted by 1 to 3 in 13 of 21 Tsukuba B corners), proving the definition matches. Real-data step in Task 5.

---

### Task 1: Added players in the review session

**Files:**
- Modify: `src/bfcv/team_review.py` (constants, `FrameState`, `ReviewSession`)
- Test: `tests/test_team_review.py`

**Interfaces:**
- Produces:
  - `ADDED_BOX_ID0 = 10000`
  - `@dataclass(frozen=True) class Added: fx: float; fy: float; x_m: float; y_m: float; xyxy: tuple[float, float, float, float]` with `to_json() -> dict` (keys `fx, fy, x_m, y_m, x1_px, y1_px, x2_px, y2_px`) and `from_json(d) -> Added`.
  - `added_box(players_xyxy: np.ndarray, fx: float, fy: float) -> tuple[float, float, float, float]`
  - `FrameState.added: dict[int, Added]` (default empty).
  - `ReviewSession.frame_boxes(key=None) -> tuple[np.ndarray, np.ndarray]`: detector boxes then added boxes, with ids; `box_at`, `cycle` and `draw` use it.
  - `ReviewSession.add(fx: float, fy: float, x_m: float, y_m: float) -> int`: the new id; its label is the current label of the last player added in this session (`self.last_added: str`, default `labels[0]`; `cycle` on an added box updates it); logs `{"box": id, "from": None, "to": label}`.
  - `ReviewSession.remove(box: int) -> bool`: False for a detector box; removes the entry and its label; logs `{"box": id, "from": label, "to": None}`.
  - `to_json` writes `"added": {id: Added.to_json()}` per frame; `start` reads it when present.

- [ ] **Step 1: Failing tests**

```python
def test_added_box_takes_its_size_from_the_boxes_nearest_in_height() -> None:
    xyxy = np.array([[0, 100, 20, 150], [50, 300, 80, 400], [90, 310, 120, 410],
                     [200, 290, 230, 390], [300, 600, 360, 760]], float)
    assert tr.added_box(xyxy, 500.0, 405.0) == (485.0, 305.0, 515.0, 405.0)  # 30 x 100
    assert tr.added_box(np.zeros((0, 4)), 10.0, 80.0) == (-2.5, 10.0, 22.5, 80.0)

def test_an_added_player_is_a_box_like_any_other() -> None:
    s = tr.ReviewSession.start(_prelabels(), None)
    b = s.add(200.0, 56.0, 40.0, 30.0)
    assert b == tr.ADDED_BOX_ID0 and s.box_at(200.0, 50.0) == b
    assert s.states[s.key].labels[b] == "A"
    assert s.cycle(b) == "B"
    assert s.add(260.0, 56.0, 45.0, 30.0) == tr.ADDED_BOX_ID0 + 1
    assert s.states[s.key].labels[tr.ADDED_BOX_ID0 + 1] == "B"  # sticky: the last added player's label now

def test_removing_an_added_player_removes_its_label() -> None:
    s = tr.ReviewSession.start(_prelabels(), None)
    b = s.add(200.0, 56.0, 40.0, 30.0)
    assert not s.remove(0) and s.remove(b)
    assert b not in s.states[s.key].labels and not s.states[s.key].added
    assert s.states[s.key].changes[-1] == {"box": b, "from": "A", "to": None}

def test_additions_survive_save_and_resume_and_old_files_still_load() -> None:
    s = tr.ReviewSession.start(_prelabels(), None)
    b = s.add(200.0, 56.0, 40.0, 30.0)
    saved = json.loads(json.dumps(s.to_json()))
    again = tr.ReviewSession.start(_prelabels(), saved)
    assert again.states[("1st", 100)].added[b].x_m == 40.0
    old = tr.ReviewSession.start(_prelabels(), None).to_json()
    for v in old["frames"].values():
        v.pop("added", None)
    assert tr.ReviewSession.start(_prelabels(), old).states[("1st", 100)].added == {}
```

- [ ] **Step 2: Run** `uv run pytest tests/test_team_review.py -q`. Expected: FAIL (`added_box`, `add` missing).
- [ ] **Step 3: Implement** the interfaces above. `added_box` uses `np.argsort(np.abs(y2 - fy))[:3]`. In `draw`, iterate `frame_boxes()` so added players are drawn exactly like boxes of their label; the status bar adds `added here: n`.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `feat(teams): added players in the review session`

### Task 2: Re-check of confirmed frames

**Files:**
- Modify: `src/bfcv/team_review.py` (`FrameState`, `ReviewSession`, `time_rows`)
- Test: `tests/test_team_review.py`

**Interfaces:**
- Consumes: Task 1's session and JSON.
- Produces:
  - `FrameState.recheck_seconds: float = 0.0`, `FrameState.reopened: bool = False`; both in `to_json` and read by `start` with these defaults.
  - `ReviewSession.kinds: dict[tuple[str, int], str]` (from the pre-labels' `kind`, set in `start`).
  - `ReviewSession.reopen(kind: str) -> int`: reopens confirmed frames of `kind` (`"all"`: every kind), returns how many, moves `pos` to the first reopened. Raises `ValueError` if any frame is already `reopened` ("finish the open re-check first") or if `kind` is not `"all"` and not in `kinds` (message lists the kinds present).
  - `tick` adds to `recheck_seconds` on a reopened frame, else to `seconds`. `confirm` clears `reopened`. `cycle`, `add`, `remove` add `"recheck": True` to the change on a reopened frame.
  - `time_rows`: change keys use `added` for `from None` and `removed` for `to None` (e.g. `changed_added->B`); when any frame has `recheck_seconds > 0`, extra rows `recheck_seconds_total` and `recheck_frames`.

- [ ] **Step 1: Failing tests**

```python
def test_a_recheck_reopens_one_kind_and_times_it_apart() -> None:
    pre = pd.concat([_prelabels(), _prelabels().assign(frame=lambda d: d["frame"] + 200,
                                                        kind="corner")])
    s = tr.ReviewSession.start(pre, None)
    for k in s.states.values():
        k.confirmed, k.seconds = True, 5.0
    assert s.reopen("corner") == 2 and s.key == ("1st", 300)
    s.shown_at = 0.0
    b = s.add(200.0, 56.0, 40.0, 30.0)
    assert not s.confirm(3.0)
    st = s.states[("1st", 300)]
    assert (st.seconds, st.recheck_seconds, st.reopened) == (5.0, 3.0, False)
    assert st.changes[-1]["recheck"] is True and st.changes[-1]["box"] == b

def test_a_second_recheck_waits_for_the_first() -> None:
    s = tr.ReviewSession.start(_prelabels(), None)
    for k in s.states.values():
        k.confirmed = True
    s.reopen("all")
    with pytest.raises(ValueError, match="finish the open re-check"):
        s.reopen("all")
    with pytest.raises(ValueError, match="free_kick"):
        tr.ReviewSession.start(_prelabels(), None).reopen("penalty")

def test_time_rows_name_additions_and_report_recheck_time() -> None:
    s = tr.ReviewSession.start(_prelabels(), None)
    s.add(200.0, 56.0, 40.0, 30.0)
    for k in s.states.values():
        k.confirmed = True
    s.states[("1st", 200)].recheck_seconds = 7.0
    rows = {r["metric"]: r["value"] for r in tr.time_rows(s.to_json())}
    assert rows["changed_added->A"] == 1.0
    assert rows["recheck_seconds_total"] == 7.0 and rows["recheck_frames"] == 1.0
```

- [ ] **Step 2: Run** `uv run pytest tests/test_team_review.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS, including every existing session test.
- [ ] **Step 5: Commit** `feat(teams): re-check confirmed frames, timed apart`

### Task 3: Window and `bfcv teams`

**Files:**
- Modify: `src/bfcv/team_review.py` (`run_review_window`, `draw`, new `KEY_REMOVE = ord("x")`, `click`)
- Modify: `src/bfcv/pilot_runs.py` (`check_teams`)
- Modify: `src/bfcv/cli.py` (`--recheck` on the `teams` subcommand only; `dispatch` passes it)
- Test: `tests/test_team_review.py`, `tests/test_product_cli.py`

**Interfaces:**
- Consumes: Tasks 1 and 2.
- Produces:
  - `click(session: ReviewSession, pt: tuple[float, float], shift: bool, to_pitch: Callable[[np.ndarray], np.ndarray], margin_m: float) -> str | None`: on a box cycles it (shift or not); in empty space with shift adds a player when its feet map on the pitch and returns None, else returns `"off the pitch: not added"`; in empty space without shift does nothing. `run_review_window` calls it from `on_mouse` (`flags & cv2.EVENT_FLAG_SHIFTKEY`) and shows a returned message in the status bar until the next frame.
  - `run_review_window(..., to_pitch, margin_m)`; key `x` calls `session.remove(hovered())`.
  - Help line: `"Shift+click: add a missed player at the feet   x: remove an added player"`.
  - `check_teams(cfg: TeamReviewConfig, workspace: Path, recheck: str | None = None) -> int`: builds `review_arm(cfg, video_root(workspace / ".env"), workspace)` before the window; `PilotError`, `RuntimeError`, `ValueError` (incl. `CalibrationRefused`) print `bfcv teams: <error>` to stderr and return 1. With `recheck`, calls `session.reopen(recheck)` (a `ValueError` likewise returns 1) and saves before the window opens.
  - CLI: `bfcv teams <config> [--recheck KIND]`; `--recheck` on another command is an argparse error.

- [ ] **Step 1: Failing tests**

```python
def _flat(xy: np.ndarray) -> np.ndarray:  # 1 px = 0.1 m, so (200, 56) -> (20, 5.6)
    return np.asarray(xy, float) * 0.1

def test_a_shift_click_adds_only_in_empty_space_on_the_pitch() -> None:
    s = tr.ReviewSession.start(_prelabels(), None)
    assert tr.click(s, (15.0, 30.0), True, _flat, 2.0) is None   # on box 0: cycles it
    assert s.states[s.key].labels[0] == "B" and not s.states[s.key].added
    assert tr.click(s, (200.0, 56.0), False, _flat, 2.0) is None  # plain click: nothing
    assert not s.states[s.key].added
    assert tr.click(s, (200.0, 56.0), True, _flat, 2.0) is None
    [a] = s.states[s.key].added.values()
    assert (a.x_m, a.y_m) == pytest.approx((20.0, 5.6))
    assert tr.click(s, (5000.0, 56.0), True, _flat, 2.0) == "off the pitch: not added"
```

In `tests/test_product_cli.py` (follow its existing workspace fixture):

```python
def test_teams_stops_before_the_window_when_the_calibration_fails(ws, monkeypatch, capsys):
    # a team_review config with pre-labels in place; review_arm raises
    monkeypatch.setattr(pilot_runs, "review_arm", raising_calibration_refused)
    monkeypatch.setattr(tr, "run_review_window", lambda *a, **k: pytest.fail("window opened"))
    assert cli.main(["teams", "<review>"]) == 1
    assert "bfcv teams:" in capsys.readouterr().err

def test_recheck_is_an_option_of_teams_only() -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["run", "x", "--recheck", "corner"])
    assert cli.build_parser().parse_args(["teams", "x", "--recheck", "corner"]).recheck == "corner"
```

Import `review_arm` into `pilot_runs`' module namespace so the monkeypatch takes. If `test_product_cli.py` has no fixture that writes pre-labels, build the smallest one in the test (a parquet from `_prelabels()`-like rows and a minimal `team_review` YAML copied from an existing test).

- [ ] **Step 2: Run** `uv run pytest tests/test_team_review.py tests/test_product_cli.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Manual smoke (owner's machine, GUI):** `uv run bfcv teams setpiece_team_check_118576_corners --recheck corner`; Shift+click one missed defender; `x` removes it; Shift+click again; `w`. Expected: window opens on the first corner, added box drawn in its label colour, `clicks.json` holds one `added` entry and `recheck_seconds`. Claude cannot drive the window: list this step for the owner in the final message instead of running it.
- [ ] **Step 6: Commit** `feat(teams): Shift+click adds a missed player; --recheck`

### Task 4: Readers: labels, duplicates, report, after the kick

**Files:**
- Modify: `src/bfcv/team_review.py` (`checked_added`, `with_labels`, `labelled_feet`)
- Modify: `src/bfcv/pilot_report.py` (`drop_duplicates`, `CSV_EXTRA_COLUMNS`)
- Modify: `src/bfcv/pilot/report.py` (`load_checked_review`, `kick_rows`, `make_report` run card)
- Modify: `src/bfcv/pilot/after_kick.py` (`follow_set_piece`)
- Modify: `src/bfcv/pilot/evaluation.py` (pass additions where checked labels are used; variants come in Task 5)
- Test: `tests/test_team_review.py`, `tests/test_pilot_report.py`

**Interfaces:**
- Consumes: Task 1's JSON.
- Produces:
  - `checked_added(saved: Mapping[str, Any], prelabels: pd.DataFrame, player_class: int) -> pd.DataFrame`: one row per added player in `PRELABEL_COLUMNS` (half, set_piece and kind taken from the pre-label rows of the same frame; `label` from the frame's labels) plus `added` True.
  - `with_labels(prelabels, labels, left=None, added: pd.DataFrame | None = None)`: concatenates `added` (or nothing) before applying labels; the result always has a bool `added` column. `labelled_feet` takes and passes `added` the same way.
  - `load_checked_review` passes `checked_added(saved, prelabels, review.player_class)`.
  - `drop_duplicates`: added rows are never dropped; `_overlap_filter` keeps them first; under `max_field` only detector rows are removed.
  - `kick_rows` row gains `added_players` (added rows among the kept players); `CSV_EXTRA_COLUMNS` gains `"added_players"`; `run.json` gains `"added_players"` (sum over rows).
  - `follow_set_piece`: `detected = players[~players["added"]]` is used for `track_teams`, `carry_teams` and `share`; `kick_spot` keeps all players.

- [ ] **Step 1: Failing tests**

```python
def test_with_labels_appends_added_players_as_rows() -> None:
    pre = _prelabels()
    s = tr.ReviewSession.start(pre, None)
    b = s.add(200.0, 56.0, 40.0, 30.0)
    s.cycle(b)  # A -> B
    saved = s.to_json()
    added = tr.checked_added(saved, pre, player_class=0)
    out = tr.with_labels(pre, tr.checked_labels(saved), None, added)
    row = out[out["box"] == b].iloc[0]
    assert (row["label"], row["team"], bool(row["added"]), row["x_m"]) == ("B", 1, True, 40.0)
    assert row["kind"] == "free_kick" and not out[out["box"] < b]["added"].any()
    assert "added" in tr.with_labels(pre, {}).columns
```

In `tests/test_pilot_report.py`:

```python
def test_an_added_player_is_never_dropped_as_a_duplicate() -> None:
    # two team-A rows overlapping 100 %: a detector box (score 0.9) and an added one (1.0)
    # with max_field 1: the detector box goes, the added one stays
    ...
    kept = drop_duplicates(rows, 0.5, max_field=1)
    assert kept["added"].tolist() == [True]

def test_set_pieces_csv_counts_added_players() -> None:
    # kick_rows on a CheckedReview whose labelled table has one added player in the box
    assert rows[0]["added_players"] == 1
```

Build the `drop_duplicates` fixture inline (columns `team, keeper, score, x1_px..y2_px, added`). For the `kick_rows` test reuse the module's existing `_labelled()` fixture with one row marked `added`.

For `follow_set_piece`, add to its existing test module (find it with `grep -rn follow_set_piece tests/`) a test where `players` holds one added row and the tracks cover only the detector rows: `tracked_share == 1.0`.

- [ ] **Step 2: Run** `uv run pytest tests/test_team_review.py tests/test_pilot_report.py -q` (plus the after-kick test file). Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `uv run pytest -q -m "not slow"`. Expected: PASS (old check files have no additions, so every existing report test is unchanged).
- [ ] **Step 5: Commit** `feat(report): read added players from the team check`

### Task 5: GSR comparison with and without additions

**Files:**
- Modify: `src/bfcv/pilot/evaluation.py` (`review_scores`, `variant_rows`, new `box_count_rows`)
- Create: `tests/test_pilot_evaluation.py`

**Interfaces:**
- Consumes: Task 4's `checked_added`, `with_labels(..., added)`, `labelled_feet(..., added)`; `pilot_report.drop_duplicates`; `soccertrack_positions.name_teams`.
- Produces:
  - Constants `BOX_COUNT_OVERLAP = 0.5`, `BOX_COUNT_MAX_FIELD = 10` (the pilot configs' values).
  - `box_count_rows(feet: pd.DataFrame, gsr: pd.DataFrame, names: Mapping[tuple[str, int], str], variant: str) -> list[Row]`: corner frames only (`kind == "corner"`); `feet` deduplicated per `(half, frame)` with the constants; outfield only (`keeper` False; GSR `role == "player"`); per frame the penalty area (x within `BOX_DEPTH_M` of either goal line, |y - 34| <= `BOX_WIDTH_M / 2`) where GSR has more outfield players; per team: ours minus GSR's count of side `names[(half, team)]` there. Rows `check: "box_counts"` with metrics `undercount_mean` (mean of GSR minus ours), `within_1`, `exact`, `team_frames`, each also per side of the ball: `defenders_*` and `attackers_*`, where the attacking team is the one with fewer outfield players in that area by GSR.
  - `review_scores` variants: `prelabels`, `checked` (as today), `checked_added`; `variant_rows` writes the `boxes` rows for `checked` and `checked_added`, and `box_count_rows` for both.

Ruling to make if needed: the attacking team at a corner. GSR does not label it; "fewer outfield players in the box" matches every Tsukuba B corner in the 2026-12-04 comparison. If real data in Step 5 shows a tie, report the frame under neither side and ledger it.

- [ ] **Step 1: Failing tests** (`tests/test_pilot_evaluation.py`)

```python
def test_box_counts_compare_outfield_players_in_the_crowded_box() -> None:
    # one corner frame: GSR has 4 left (defending) and 2 right outfield players in the
    # right box plus a goalkeeper; ours has 2 team-0 (named left) and 2 team-1 there
    rows = {r["metric"]: r["value"] for r in box_count_rows(feet, gsr, {("1st", 0): "left",
            ("1st", 1): "right"}, "checked")}
    assert rows["defenders_undercount_mean"] == 2.0 and rows["attackers_exact"] == 1.0
    assert rows["team_frames"] == 2.0

def test_box_counts_skip_free_kicks_and_the_empty_box() -> None: ...
```

Write the fixtures inline with the columns `with_labels` returns (`half, frame, kind, box, team, keeper, score, x1_px..y2_px, x_m, y_m, added`) and `GSR_COLUMNS`.

- [ ] **Step 2: Run** `uv run pytest tests/test_pilot_evaluation.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `uv run pytest -q -m "not slow"`. Expected: PASS.
- [ ] **Step 5: Real data, baseline check (no GUI needed).** Run `uv run bfcv eval setpiece_team_check_118578_corners` and `uv run bfcv eval setpiece_team_check_118576_corners` from the main checkout's workspace (`BFCV_WORKSPACE` pointing at it if run from the worktree). Expected: `box_counts / checked / defenders_*` agree with the baseline: defenders undercounted by 1 to 3 in 7 of 9 (118578) and 6 of 12 (118576) Tsukuba B corners, attackers within 1 in all usable ones. Check that the pitch frame is 0..105 x 0..68 on these files; if not, fix the box test, not the baseline. Record the numbers. `checked_added` equals `checked` until the owner adds players.
- [ ] **Step 6: Commit** `feat(eval): box counts against GSR with and without added players`

### Task 6: Docs

**Files:**
- Modify: `docs/plans/ACTIVE.md` (section 3 "Detector recall at corners"; section 1 recipe step 1 mentions Shift+click and `--recheck`)

- [ ] **Step 1:** Update the "Detector recall at corners" row: the team check can add a missed player (branch `feat/team-check-add-player`); the measurement on 118578 and 118576 needs the owner's re-check (`bfcv teams <review> --recheck corner`, then `bfcv eval <review>`); the briefing's evidence rules are unchanged until then.
- [ ] **Step 2: Run** `uv run pytest -q -m "not slow" && uv run ruff check . && uv run ruff format --check .`. Expected: all pass, ruff clean.
- [ ] **Step 3: Commit** `docs(plan): adding missed players in the team check`
