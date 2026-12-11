# Rendered print overflow check Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fail the briefing and pilot report runs when headless Chrome shows that content reaches past the edge of an A4 `.page`.

**Architecture:** `render/pdf.py` gains `find_overflow`, which loads a temporary copy of a page with a measuring script into `chrome --headless=new --dump-dom` and parses a JSON marker from the dumped DOM. The report's PDF step and the briefing writer call it and raise `PilotError` on overflow. Chrome is passed in explicitly, so library calls and tests stay hermetic.

**Tech Stack:** Python 3.11, pytest, headless Chrome (existing `chrome_binary()`), no new dependency.

**Spec:** `docs/superpowers/specs/2026-12-04-print-overflow-check-design.md`

## Global Constraints

- No new dependency (no Playwright, no PDF parser).
- Overflow is measured against each `.page`'s border box (`getBoundingClientRect`), tolerance 0.5 px.
- Without Chrome the check is skipped and said so: `print_check` is `"skipped (no Chrome)"`; with Chrome and no overflow `"ok"`.
- On overflow: `PilotError`; the HTML stays on disk; for the report no PDF is printed and an earlier `report.pdf` is removed.
- Report outermost overflowing elements only (an element whose parent already overflows is not listed again).
- English in code and messages; no em dashes in prose.

## Review Focus

1. Chrome present but crashing or timing out: `find_overflow` returns None (not checked), never raises; callers report `"skipped (Chrome failed)"`. Test in Task 1.
2. The temporary copy must always be removed, also when Chrome fails, and must sit next to the original so relative image and clip paths resolve. Test in Task 1.
3. Existing tests call `make_briefing` and `cli.main(["run", ...])` on a Mac with Chrome installed: they must not start Chrome unless a test asks for it. The `ws` fixture sets `CHROME_BIN` to a missing path. Task 3.
4. A page that fits exactly (content flush with the bottom edge) is not an overflow. Covered by the 0.5 px tolerance and the "fits" Chrome test in Task 1.
5. Nested overflow (a table taller than the page) yields one entry, not one per row. Test in Task 1.

---

### Task 1: `find_overflow` in `render/pdf.py`

**Files:**
- Modify: `src/bfcv/render/pdf.py`
- Test: `tests/test_render_pdf.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Overflow: page: int; element: str; text: str; bottom_mm: float; right_mm: float` (`element` is `tag.class1.class2`, `text` at most 60 characters, page 1-based).
  - `Overflow.describe() -> str`, e.g. `"page 3: div.clip 'From the left: cross' 12.4 mm past the bottom"` (name the larger of bottom and right).
  - `OVERFLOW_MARKER = "bfcv-overflow"` (id of the `<pre>` the script appends).
  - `overflow_command(chrome: Path, html: Path) -> list[str]`: `[chrome, "--headless=new", "--disable-gpu", "--dump-dom", "--virtual-time-budget=5000", html.resolve().as_uri()]`.
  - `parse_overflow(dom: str) -> list[Overflow] | None`: None when the marker is missing or its JSON is malformed.
  - `find_overflow(html: Path, chrome: Path | None) -> list[Overflow] | None`: None when not checked.

- [ ] **Step 1: Write the failing unit tests**

```python
def test_parse_overflow_reads_the_marker() -> None:
    dom = ('<html><body><pre id="bfcv-overflow">[{"page": 2, "element": "div.clip", '
           '"text": "From the left", "bottom_px": 47.0, "right_px": 0}]</pre></body></html>')
    [o] = parse_overflow(dom)
    assert (o.page, o.element, o.text) == (2, "div.clip", "From the left")
    assert o.bottom_mm == pytest.approx(47.0 * 25.4 / 96) and o.right_mm == 0
    assert "page 2" in o.describe() and "div.clip" in o.describe()

def test_parse_overflow_empty_list_means_it_fits() -> None:
    assert parse_overflow('<pre id="bfcv-overflow">[]</pre>') == []

def test_parse_overflow_without_marker_means_not_checked() -> None:
    assert parse_overflow("<html><body></body></html>") is None
    assert parse_overflow('<pre id="bfcv-overflow">not json</pre>') is None

def test_no_chrome_means_not_checked(tmp_path: Path) -> None:
    html = tmp_path / "r.html"; html.write_text("<html></html>")
    assert find_overflow(html, None) is None

def test_a_failing_chrome_means_not_checked_and_leaves_no_copy(tmp_path: Path) -> None:
    html = tmp_path / "r.html"; html.write_text("<html><body></body></html>")
    broken = tmp_path / "chrome"; broken.write_text("#!/bin/sh\nexit 3\n"); broken.chmod(0o755)
    assert find_overflow(html, broken) is None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["chrome", "r.html"]
```

The marker text is HTML-escaped in the dumped DOM (`&quot;` is not used inside `<pre>` text, but `&amp;`, `&lt;`, `&gt;` are): unescape with `html.unescape` before `json.loads`.

- [ ] **Step 2: Run them, expect ImportError**

Run: `uv run pytest tests/test_render_pdf.py -q`
Expected: FAIL, `cannot import name 'parse_overflow'`.

- [ ] **Step 3: Implement**

`find_overflow`: return None without Chrome; write `html.with_name(f".{html.stem}.overflow.html")` with `OVERFLOW_SCRIPT` inserted before the last `</body>` (appended if there is none); run `overflow_command` with `capture_output=True, text=True, timeout=TIMEOUT_S, check=False`; on `OSError`, `TimeoutExpired` or non-zero exit return None; else `parse_overflow(stdout)`; remove the copy in `finally`.

`OVERFLOW_SCRIPT` (exact, the only algorithm here):

```html
<script>
document.fonts.ready.then(() => {
  const out = [], over = new Set();
  document.querySelectorAll('.page').forEach((page, i) => {
    const p = page.getBoundingClientRect();
    page.querySelectorAll('*').forEach(el => {
      const r = el.getBoundingClientRect();
      if (r.width === 0 && r.height === 0) return;
      const bottom = r.bottom - p.bottom, right = r.right - p.right;
      if (bottom <= 0.5 && right <= 0.5) return;
      over.add(el);
      if (over.has(el.parentElement)) return;
      const cls = typeof el.className === 'string' ? el.className : '';
      out.push({page: i + 1,
                element: [el.tagName.toLowerCase(), ...cls.split(/\s+/).filter(Boolean)].join('.'),
                text: (el.textContent || '').replace(/\s+/g, ' ').trim().slice(0, 60),
                bottom_px: Math.max(bottom, 0), right_px: Math.max(right, 0)});
    });
  });
  const m = document.createElement('pre');
  m.id = 'bfcv-overflow';
  m.textContent = JSON.stringify(out);
  document.body.appendChild(m);
});
</script>
```

- [ ] **Step 4: Add the Chrome tests (skipped without Chrome)**

```python
CHROME = chrome_binary()
needs_chrome = pytest.mark.skipif(CHROME is None, reason="no Chrome; set CHROME_BIN")
PAGE = ('<html><head><style>.page{width:297mm;height:210mm;overflow:hidden;}</style></head>'
        '<body><section class="page">{}</section></body></html>')

@needs_chrome
def test_a_block_taller_than_the_page_is_reported(tmp_path: Path) -> None:
    html = tmp_path / "r.html"
    html.write_text(PAGE.format('<table class="grid">' + "<tr><td>row</td></tr>" * 400 + "</table>"))
    found = find_overflow(html, CHROME)
    assert found is not None and len(found) == 1          # the table, not every row
    assert found[0].page == 1 and found[0].element == "table.grid" and found[0].bottom_mm > 0

@needs_chrome
def test_a_page_that_fits_reports_nothing(tmp_path: Path) -> None:
    html = tmp_path / "r.html"
    html.write_text(PAGE.format('<div style="height:210mm">flush</div>'))
    assert find_overflow(html, CHROME) == []
```

Use `str.replace("{}", ...)` instead of `format` if the CSS braces get in the way.

- [ ] **Step 5: Run the file, expect PASS (Chrome tests run on this Mac)**

Run: `uv run pytest tests/test_render_pdf.py -q`
Expected: all pass, none skipped locally.

- [ ] **Step 6: Commit** `feat(render): measure rendered page overflow in headless Chrome`

### Task 2: Pilot report and `bfcv render` fail on overflow

**Files:**
- Modify: `src/bfcv/render/pdf.py` (`print_check_text`)
- Modify: `src/bfcv/pilot/report.py` (`print_report_pdf`, `make_report`)
- Modify: `src/bfcv/pilot_runs.py` (`run_pilot_report`, `render_report_files`)
- Test: `tests/test_pilot_report.py`

**Interfaces:**
- Consumes: `find_overflow`, `Overflow.describe` (Task 1).
- Produces:
  - `print_check_text(found: list[Overflow] | None, chrome: Path | None) -> str` in `render/pdf.py`: `"ok"`, `"skipped (no Chrome)"` or `"skipped (Chrome failed)"`. Raises nothing; the caller raises on a non-empty list.
  - `print_report_pdf(out: Path, chrome: Path | None) -> tuple[str, str]`: (the PDF line as today, `print_check`). Raises `PilotError` listing `describe()` of every overflow (at most 10, then `"... and N more"`), after removing `report.pdf`.
  - `ReportRun` gains `print_check: str`; `run.json` gains `"print_check"`.

- [ ] **Step 1: Failing tests**

```python
def test_an_overflowing_report_page_fails_and_leaves_no_pdf(tmp_path, monkeypatch) -> None:
    from bfcv.pilot import report as rep
    from bfcv.render import pdf
    (tmp_path / "report_print.html").write_text("<html></html>")
    (tmp_path / "report.pdf").write_bytes(b"%PDF stale")
    monkeypatch.setattr(pdf, "find_overflow",
                        lambda html, chrome: [pdf.Overflow(2, "div.clip", "x", 12.0, 0.0)])
    with pytest.raises(PilotError, match="page 2"):
        rep.print_report_pdf(tmp_path, Path("/x/chrome"))
    assert not (tmp_path / "report.pdf").exists()
    assert (tmp_path / "report_print.html").exists()

def test_render_fails_on_overflow(tmp_path, monkeypatch, capsys) -> None:
    # set up report_doc.json as in test_render_redraws_the_report_from_its_document_without_chrome
    monkeypatch.setattr(pdf, "find_overflow", lambda html, chrome: [pdf.Overflow(1, "table", "t", 3.0, 0.0)])
    assert pilot_runs.render_report_files(tmp_path, Path("/x/chrome")) == 1
    assert "page 1" in capsys.readouterr().err
```

Extend `test_render_redraws_the_report_from_its_document_without_chrome`: output also contains `"print check: skipped (no Chrome)"`.

- [ ] **Step 2: Run, expect FAIL**

Run: `uv run pytest tests/test_pilot_report.py -q`

- [ ] **Step 3: Implement**

`print_report_pdf` calls `find_overflow(out / "report_print.html", chrome)` first, raises on a non-empty list, then prints the PDF. Look `find_overflow` up through the module (`pdf.find_overflow`) so the monkeypatch takes. `make_report` stores `print_check` in `run.json` and `ReportRun`. `run_pilot_report` and `render_report_files` print `print check: <value>`; `render_report_files` catches `PilotError` with `_failed("render", e)` (returns 1, message on stderr).

- [ ] **Step 4: Run, expect PASS**

Run: `uv run pytest tests/test_pilot_report.py tests/test_pilot_package.py -q`

- [ ] **Step 5: Commit** `feat(report): fail the report when a printed page overflows`

### Task 3: Briefing fails on overflow

**Files:**
- Modify: `src/bfcv/pilot/briefing.py` (`make_briefing`, `BriefingRun`)
- Modify: `src/bfcv/pilot_runs.py` (`run_corner_briefing`)
- Test: `tests/test_corner_briefing.py`

**Interfaces:**
- Consumes: `find_overflow`, `print_check_text`, `Overflow.describe` (Tasks 1, 2).
- Produces: `make_briefing(cfg, workspace, log=progress, chrome: Path | None = None) -> BriefingRun`; `BriefingRun.print_check: str`. `run_corner_briefing` passes `chrome_binary()`.

- [ ] **Step 1: Make the fixture hermetic**

In the `ws` fixture: `monkeypatch.setenv("CHROME_BIN", str(tmp_path / "no-chrome"))`, so `cli.main(["run", ...])` never starts Chrome.

- [ ] **Step 2: Failing tests**

```python
def test_an_overflowing_briefing_page_fails_and_keeps_the_html(ws, monkeypatch) -> None:
    from bfcv.render import pdf
    m1 = write_match(ws, "m1", "1001", [_corner("1st", "01_corner", "A")])
    cfg = _cfg([{"report": m1, "opponent": {"1st": "A"}}])
    monkeypatch.setattr(pdf, "find_overflow", lambda html, chrome: [pdf.Overflow(4, "tr", "1001/1st", 6.0, 0.0)])
    with pytest.raises(PilotError, match="page 4"):
        make_briefing(cfg, ws, log=lambda _: None, chrome=Path("/x/chrome"))
    assert (ws / cfg.out_dir / "briefing.html").is_file()

def test_bfcv_run_says_the_print_check_was_skipped_without_chrome(ws, capsys) -> None:
    # as test_bfcv_run_writes_the_briefing
    assert "print check: skipped (no Chrome)" in capsys.readouterr().out

@needs_chrome   # import CHROME / needs_chrome from test_render_pdf or redefine
def test_the_fullest_fixture_briefing_fits_its_pages(ws) -> None:
    # same set-up as test_no_printed_page_holds_more_than_fits (12 corners, 5 clips, tags)
    run = make_briefing(cfg, ws, log=lambda _: None, chrome=CHROME)
    assert run.print_check == "ok"
```

If the last test fails on the current layout, that is a real overflow: report it, do not loosen the check.

- [ ] **Step 3: Run, expect FAIL**

Run: `uv run pytest tests/test_corner_briefing.py -q`

- [ ] **Step 4: Implement**

After writing HTML and CSV, `found = pdf.find_overflow(html_path, chrome)`; raise `PilotError(f"{html_path.name}: content cut off in print: ...")` on a non-empty list; else set `print_check` via `print_check_text`. `run_corner_briefing` prints `print check: <value>`.

- [ ] **Step 5: Full suite and lint**

Run: `uv run pytest -q -m "not slow" && uv run ruff check . --fix && uv run ruff format .`
Expected: all pass, ruff clean.

- [ ] **Step 6: Real-data check (local, not committed)**

Run `uv run bfcv run data/briefings/tsukuba_b_corners.yaml` and `uv run bfcv render outputs/setpiece_report_118576_corners` (or that report's `out_dir`). Expected: `print check: ok` for both. Record the result for the PR description.

- [ ] **Step 7: Commit** `feat(briefing): fail the briefing when a printed page overflows`, then update `docs/plans/ACTIVE.md` section 3 row "Briefing print overflow" to say the rendered check exists, and commit `docs(plan): rendered overflow check delivered`.
