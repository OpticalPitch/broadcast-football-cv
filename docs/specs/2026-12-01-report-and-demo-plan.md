# B8: the report and the demo page in the OpticalPitch brand, implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the matplotlib PDF and the generic demo pages with one HTML rendering in the OpticalPitch brand: the pilot report as dark `report.html` and light `report.pdf`, and one demo `index.html` with the real clip and an animated top view in sync.

**Architecture:** A new package `bfcv/render/` holds the theme (brand tokens, bundled fonts and logos), the SVG top view of the attacked box, the SVG charts and the page builders. The pipeline writes a JSON document per output (`report_doc.json`, `demo_doc.json`); the page builders turn a document into self-contained HTML, and headless Chrome prints the light HTML to PDF. `bfcv render <config>` re-renders from the saved document without rerunning the pipeline.

**Tech Stack:** Python 3.11, NumPy, pandas, OpenCV (clips and stills only), HTML and inline SVG and CSS built with the standard library (`html.escape`, `base64`, `json`), headless Google Chrome or Chromium for the PDF. No new Python dependency.

**Spec:** `docs/specs/2026-12-01-report-and-demo-design.md`

## Global Constraints

- Brand tokens exactly: ink `#100f16`, paper `#f2f2f2`, accent green `#067f38` (box control only).
- Team colours: dark theme team A `#E69F00`, team B `#56B4E9`; light theme team A `#B86E00`, team B `#0072B2`. Hues fixed; lightness may change only for at least 3:1 contrast of markers on the background.
- Shapes: attacking side's field players filled discs, defending side's rings, goalkeepers squares, all in their team colour; ball a small paper (dark) or ink (light) dot; marking dashed lines; green bands for the attacking side's control.
- Fonts: Saira (width axis, headings, numbers, uppercase labels) and Manrope (body), woff2 embedded as base64 `@font-face` data; their SIL OFL 1.1 texts in the repo; a row each in `docs/licensing.md`.
- Every page is one self-contained file plus its media files: no `http://` or `https://` URL anywhere in a page (fonts, scripts, styles, images inline or relative).
- Language English. PDF A4 landscape. Report screen form dark, print form light; demo page dark.
- The not-validated statement and the attribution (`source_note` / `attribution`) on every report page and on the demo page.
- No panorama video or stills on the website or in public posts; the demo page and the report sent to clubs may show them (owner, 2026-12-01).
- Chrome path from the environment variable `CHROME_BIN`, else `/Applications/Google Chrome.app/Contents/MacOS/Google Chrome` if it exists, else none (skip the PDF with a message, still write the HTML).
- Tests: no Chrome, no network, no real model inference outside `slow` tests; `uv run pytest -q -m "not slow"`, `uv run ruff check .`, `uv run ruff format --check .` clean after every task.
- A demo page stays under 10 MB without its clips.

## Review Focus

- A set piece whose taker stands at the flag or outside the box: the top view must show the whole attacked third plus the flags (no player drawn outside the SVG view). Test in Task 2.
- A set piece with no attackers in the box (counts 0, marked "n/a", no bands): the page renders with the numbers shown as such, no division by zero, no empty band paths. Test in Task 2 and Task 4.
- Text from configs and data (titles, team names, source notes with `&`, `<`, quotes) is escaped in HTML and SVG. Test in Task 4.
- A report with no set piece near the box, or only free kicks from deep: cover and method pages only, no broken page counter. Test in Task 4.
- No Chrome on the machine (CI, a fresh laptop): `bfcv run` and `bfcv render` still write `report.html`, print one line that the PDF was skipped, and exit 0. Test in Task 6.

---

### Task 1: Brand theme, fonts and logos

**Files:**
- Create: `src/bfcv/render/__init__.py` (empty docstring module)
- Create: `src/bfcv/render/theme.py`
- Create: `src/bfcv/render/assets/` with `saira-latin-wdth-normal.woff2`, `manrope-latin-wght-normal.woff2`, `OFL-saira.txt`, `OFL-manrope.txt`, `logo-color.svg`, `logo-color-on-dark.svg` (copied from `opticalpitch-frontend`: `node_modules/@fontsource-variable/{saira,manrope}/files/` and `LICENSE`, `assets/images/svg/`)
- Modify: `pyproject.toml` (package data so `assets/*` ships with the wheel, if the build backend needs it)
- Modify: `docs/licensing.md` (rows for Saira and Manrope: SIL OFL 1.1, bundled fonts, verdict fine for closed SaaS and in-house use; the logo is the owner's own)
- Test: `tests/test_render_theme.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Theme: name: str; background: str; text: str; muted: str; hairline: str; grid: str; accent: str; team: Mapping[str, str]; ball: str; logo: str` (logo = file name in `assets/`)
  - `DARK: Theme`, `LIGHT: Theme` with the Global Constraints' values; `muted`, `hairline`, `grid` as `rgba(...)` of the text colour (dark: 0.62, 0.14, 0.05; light: 0.62, 0.16, 0.06; builder may tune)
  - `def font_css() -> str` (two `@font-face` rules with base64 woff2 data, families `"Saira"` and `"Manrope"`)
  - `def base_css(theme: Theme) -> str` (CSS custom properties from the theme, body and type scale, eyebrow, big number, hairline rule, note, page footer; `@page { size: A4 landscape; margin: 0 }` and `print-color-adjust: exact`)
  - `def logo_svg(theme: Theme) -> str` (the inline SVG text of the theme's logo)

- [ ] **Step 1: Write the failing tests**

```python
def test_themes_carry_the_brand_and_team_colours():
    assert (DARK.background, DARK.text, DARK.accent) == ("#100f16", "#f2f2f2", "#067f38")
    assert LIGHT.text == "#100f16" and LIGHT.accent == "#067f38"
    assert DARK.team == {"A": "#E69F00", "B": "#56B4E9"}
    assert LIGHT.team == {"A": "#B86E00", "B": "#0072B2"}

def test_css_is_self_contained_and_embeds_both_fonts():
    css = font_css() + base_css(DARK) + base_css(LIGHT)
    assert "http" not in css
    assert css.count("@font-face") == 2 and "font/woff2" in css
    assert "Saira" in css and "Manrope" in css and "A4 landscape" in css

def test_logos_are_inline_svg():
    assert logo_svg(DARK).lstrip().startswith("<svg") and "#067f38" in logo_svg(LIGHT).lower()
```

- [ ] **Step 2: Run** `uv run pytest -q tests/test_render_theme.py`. Expected: FAIL (module missing).
- [ ] **Step 3: Copy the assets, implement `theme.py`** (read assets with `importlib.resources`), add the licensing rows.
- [ ] **Step 4: Run** the tests. Expected: PASS. Then the full fast suite and ruff.
- [ ] **Step 5: Commit** `feat(b8): brand theme, bundled fonts and logos for the rendered pages`

---

### Task 2: The SVG top view of the attacked box

**Files:**
- Create: `src/bfcv/render/topview.py`
- Test: `tests/test_render_topview.py`

**Interfaces:**
- Consumes: `Theme` (Task 1); `pilot_report.KickAnalysis` (players with `u, v, side, role`; `bands` as `(lo, hi, [(points, codes)])`; `marks`); `soccertrack_demo._svg_path(points, codes) -> str` and `to_still`.
- Produces:
  - `@dataclass(frozen=True) class Marker: u: float; v: float; team: str; attacking: bool; keeper: bool` (u across the pitch width 0 to 68 m, v metres from the attacked goal line, as `to_still`)
  - `@dataclass(frozen=True) class BoxScene: markers: tuple[Marker, ...]; bands: tuple[tuple[float, str], ...]; marks: tuple[tuple[int, int], ...]; ball: tuple[float, float] | None` (bands as `(opacity, svg path d)`, darker for higher levels)
  - `def scene_from_analysis(a: KickAnalysis, taking: str) -> BoxScene` (taking team `"A"` or `"B"`; ATTACK side gets `taking`, DEFENCE the other)
  - `def box_view_svg(scene: BoxScene, theme: Theme, depth_m: float = 32.0, element_id: str | None = None) -> str` (viewBox in metres: x from -3 to 71, y from -3 to `depth_m`; pitch lines, goal, six-yard box, penalty box, spot, arc, corner arcs at both flags; measuring grid in `theme.grid` every 5 m; bands in `theme.accent`; marks dashed in `theme.text` at 0.6 opacity; markers r = 0.9 m with stroke 0.35 m, squares 1.8 m; every marker carries `data-i` for the animation)

- [ ] **Step 1: Write the failing tests**

```python
def test_a_marker_lands_where_its_pitch_position_says():
    scene = BoxScene((Marker(34.0, 11.0, "A", True, False),), (), (), None)
    svg = box_view_svg(scene, DARK)
    assert 'cx="34' in svg and 'cy="11' in svg and DARK.team["A"] in svg

def test_shapes_follow_role_and_side():
    scene = BoxScene((Marker(30, 8, "A", True, False), Marker(32, 8, "B", False, False),
                      Marker(34, 1, "B", False, True)), (), ((0, 1),), None)
    svg = box_view_svg(scene, LIGHT)
    assert svg.count("<circle") >= 2 and "<rect" in svg  # discs, ring, keeper square
    assert 'fill="none"' in svg  # the defender's ring
    assert "stroke-dasharray" in svg  # the mark

def test_the_taker_at_the_flag_is_inside_the_view():
    scene = BoxScene((Marker(0.3, 0.2, "A", True, False), Marker(67.8, 0.4, "A", True, False)),
                     (), (), None)
    svg = box_view_svg(scene, DARK)
    x0, y0, w, h = (float(v) for v in svg.split('viewBox="')[1].split('"')[0].split())
    assert x0 < 0.3 - 0.9 and x0 + w > 67.8 + 0.9 and y0 < 0.2 - 0.9

def test_scene_from_analysis_colours_the_taking_team_and_keeps_empty_boxes(...):
    # build a KickAnalysis with analyse_kick on 4 objects (no attacker in the box)
    # assert every ATTACK marker has team == taking and attacking True, bands may be
    # empty, and box_view_svg renders without an empty 'd=""' path
```

- [ ] **Step 2: Run** `uv run pytest -q tests/test_render_topview.py`. Expected: FAIL.
- [ ] **Step 3: Implement `topview.py`.** Draw order: grid, bands, pitch lines, marks, markers (defenders first, then attackers, keepers last), ball. Numbers rounded to 0.01 m in the SVG.
- [ ] **Step 4: Run** the tests. Expected: PASS. Render one scene to a scratch file and look at it in a browser screenshot (headless Chrome) before committing.
- [ ] **Step 5: Commit** `feat(b8): the attacked box as SVG in the brand`

---

### Task 3: SVG charts for the seconds after the kick

**Files:**
- Create: `src/bfcv/render/charts.py`
- Test: `tests/test_render_charts.py`

**Interfaces:**
- Consumes: `Theme`.
- Produces: `def control_curve_svg(t_s: Sequence[float], control: Sequence[float], attackers: Sequence[int] | None, defenders: Sequence[int] | None, theme: Theme, attack_colour: str | None = None, defence_colour: str | None = None, width: int = 960, height: int = 220, marks_s: Sequence[float] = (), element_id: str | None = None) -> str` (control as a green line 0 to 100% on the left axis, a dashed 50% reference; attackers and defenders in the box as thin step lines in `attack_colour` and `defence_colour` on a right-hand axis 0 to 12; vertical hairlines with `class="mark"` at `marks_s`; axis labels in Saira; a cursor line with `data-cursor` the demo script moves)

- [ ] **Step 1: Write the failing tests**

```python
def test_curve_maps_time_and_share_into_the_box():
    svg = control_curve_svg([0, 3, 6], [0.4, 0.6, 0.5], None, None, DARK, marks_s=(1, 2, 4))
    assert DARK.accent in svg and svg.count('class="mark"') == 3
    assert "50%" in svg and "http" not in svg

def test_an_empty_curve_renders_a_frame_without_a_line():
    assert "<polyline" not in control_curve_svg([], [], None, None, LIGHT)
```

- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement `charts.py`.** Callers pass `theme.team[taking]` and `theme.team[other]` as the two colours.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat(b8): box control and counts over time as SVG`

---

### Task 4: The report as an HTML document

**Files:**
- Create: `src/bfcv/render/report.py`
- Test: `tests/test_render_report.py`

**Interfaces:**
- Consumes: Tasks 1 to 3; `pilot_report.SET_PIECE_COLUMNS` rows, `KickAnalysis`, `AfterKick`, `shape_lines`, `METHOD`, `KIND_NAMES`, `HALF_NAMES`.
- Produces:
  - `@dataclass(frozen=True) class SetPiecePage: key: str; heading: str; subheading: str; taking: str; stats: tuple[tuple[str, str], ...]; scene: BoxScene; still: str | None; after: AfterPart | None` (`still` a relative path to a JPEG next to the report)
  - `@dataclass(frozen=True) class AfterPart: t_s: tuple[float, ...]; control: tuple[float, ...]; attackers: tuple[int, ...]; defenders: tuple[int, ...]; snapshots: tuple[tuple[float, str, BoxScene], ...]; tracked_share: float` (snapshot label like `"+1.0 s: 5 v 6, control 68%"`)
  - `@dataclass(frozen=True) class ReportDoc: title: str; subtitle: str; note: str; team_names: Mapping[str, str]; summary: tuple[tuple[str, str], ...]; teams: tuple[TeamSummary, ...]; rows: tuple[Mapping[str, str], ...]; deep: str; pages: tuple[SetPiecePage, ...]; method: tuple[tuple[str, str], ...]`, `TeamSummary(team: str, attacking: tuple[tuple[str, str], ...], defending: tuple[tuple[str, str], ...])`
  - `def build_report_doc(title: str, subtitle: str, note: str, table: pd.DataFrame, analyses: Mapping[tuple[str, str], KickAnalysis], after: Mapping[tuple[str, str], AfterKick] | None, stills: Mapping[tuple[str, str], str] | None, team_names: Mapping[str, str] | None = None) -> ReportDoc`
  - `def doc_to_json(doc: ReportDoc) -> dict` and `def doc_from_json(d: Mapping) -> ReportDoc` (round trip)
  - `def report_html(doc: ReportDoc, theme: Theme, base: Path | None = None) -> str` (`base`: the folder the still paths are relative to; stills are embedded as base64 JPEG so the HTML is one file)

Page content as the spec's "The pilot report" section. Team summary per team over its set pieces near the box: when attacking, mean attackers v mean defenders in the box, mean box control, marked share (sum marked over sum attackers in the box); when defending, the same numbers of the set pieces the other team took. A mean over no set piece shows "n/a". The free kicks from deep: one line `"13 free kicks from deep (no box numbers): 1st 00:13, ..."`. Page counter `n / N` on every page, `N` the true total.

- [ ] **Step 1: Write the failing tests** (a synthetic table of 3 set pieces: a corner near the box with an after-kick part, a free kick near the box with no attacker in the box, a free kick from deep; analyses from `analyse_kick` on hand-made objects)

```python
def test_report_has_cover_a_page_per_near_set_piece_and_method():
    html = report_html(doc, DARK)
    assert html.count('class="page') == 1 + 2 + 1
    assert "1 / 4" in html and "4 / 4" in html
    assert "1 free kick from deep" in html

def test_team_summary_means_and_empty_means():
    # team B never attacks near the box in the fixture
    b = next(t for t in doc.teams if t.team == "B")
    assert dict(b.attacking)["Box control"] == "n/a"

def test_text_is_escaped():
    doc = build_report_doc('A & B <x>', "s", 'note "q"', table, analyses, None, None)
    html = report_html(doc, LIGHT)
    assert "A &amp; B &lt;x&gt;" in html and "<x>" not in html

def test_no_set_piece_near_the_box_gives_cover_and_method_only():
    assert report_html(deep_only_doc, DARK).count('class="page') == 2

def test_doc_round_trips_through_json():
    assert doc_from_json(json.loads(json.dumps(doc_to_json(doc)))) == doc

def test_pages_are_self_contained():
    assert "http" not in report_html(doc, DARK).replace("http-equiv", "")
```

- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement `report.py`.** Each page a `<section class="page">` of exactly 297 × 210 mm in print (`page-break-after: always`), the same proportions stacked with gaps on screen. Layout per set-piece page: header row (logo left, eyebrow and counter right), title and subheading, then a two-column grid: top view (left, about 58% width) and stats column (right); a lower band with the still (left) and, if `after`, the curve and three small box views (right) — if both still and after exist and do not fit, the after part moves to a second page of the same set piece (counted in `N`).
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat(b8): the pilot report as one HTML document, two themes`

---

### Task 5: The report run writes the HTML, sample pages for the owner (gate)

**Files:**
- Modify: `src/bfcv/cli.py` (`_run_pilot_report`: build the `ReportDoc` with `build_report_doc`; when `show_frames`, save each kick still as `stills/<half>_<set_piece>.jpg`, cropped with `pilot_report.clip_box` around the checked boxes at the clip's width; write `report_doc.json`, `report.html` (dark) and `report_print.html` (light) next to the old `report.pdf`, which stays until Task 6)
- Modify: `configs/pilot_132877_zoom.yaml` (`show_frames: true`, comment: owner 2026-12-01 allows the real video in what is sent to clubs)
- Test: `tests/test_pilot_report.py` (the run's doc for a synthetic table has one page per near set piece and the still paths that exist)

- [ ] **Step 1: Write the failing test** `test_report_doc_lists_the_stills_it_saved` (fixture: two near set pieces, `show_frames` on; assert `doc.pages[i].still == "stills/1st_03_corner.jpg"` and the file exists).
- [ ] **Step 2: Run** it. Expected: FAIL.
- [ ] **Step 3: Wire the run** (the doc building goes in a function `_pilot_report_doc(cfg, table, analyses, after, frames, labelled, out) -> ReportDoc` in `cli.py` so Task 6 reuses it).
- [ ] **Step 4: Run** the fast suite and ruff, then `uv run bfcv run pilot_132877_zoom` (cached detections, about 5 minutes).
- [ ] **Step 5: Screenshot** both HTML files with headless Chrome at 1123 px wide (A4 landscape at 96 dpi), full height, into `outputs/pilot_132877_zoom/review/`; look at every page for cut-offs, collisions, empty space and contrast; fix in Tasks 1 to 4 and rerun the render until clean.
- [ ] **Step 6: Commit** `feat(b8): the report run writes the report as HTML in both themes`
- [ ] **Step 7: Stop and show the owner** a corner page and a free-kick page in both themes (the screenshots). Continue only after the owner's go; their changes go into Tasks 1 to 4 first.

---

### Task 6: Report in the pipeline, PDF printing and `bfcv render`

**Files:**
- Create: `src/bfcv/render/pdf.py`
- Modify: `src/bfcv/cli.py` (`_run_pilot_report`: print `report_print.html` to `report.pdf` instead of the matplotlib PDF; new command `bfcv render <config>` for `pilot_report` configs that re-renders `report.html`, `report_print.html` and `report.pdf` from `report_doc.json`)
- Modify: `src/bfcv/pilot_report.py` (remove `write_pdf`, `draw_top_view`, `_footer`, `A4_LANDSCAPE`, the matplotlib imports and the `pages/` PNG output)
- Modify: `configs/pilot_*.yaml` (comments: outputs are `report.html`, `report.pdf`; `show_frames` true for the SoccerTrack v2 pilots per the owner's decision)
- Test: `tests/test_render_pdf.py`, `tests/test_pilot_report.py` (replace the `write_pdf` test with a doc-and-html test)

**Interfaces:**
- Produces:
  - `def chrome_binary(env: Mapping[str, str] = os.environ) -> Path | None`
  - `def pdf_command(chrome: Path, html: Path, pdf: Path) -> list[str]` (`--headless=new`, `--disable-gpu`, `--no-pdf-header-footer`, `--print-to-pdf=<pdf>`, `--virtual-time-budget=5000`, the `file://` URL of `html`)
  - `def print_pdf(html: Path, pdf: Path, chrome: Path | None) -> bool` (False and no file when `chrome` is None or the command fails; raises nothing)

- [ ] **Step 1: Write the failing tests**

```python
def test_chrome_from_env_wins(tmp_path):
    fake = tmp_path / "chrome"; fake.write_text(""); fake.chmod(0o755)
    assert chrome_binary({"CHROME_BIN": str(fake)}) == fake

def test_no_chrome_means_no_pdf_and_no_error(tmp_path):
    html = tmp_path / "r.html"; html.write_text("<html></html>")
    assert print_pdf(html, tmp_path / "r.pdf", None) is False and not (tmp_path / "r.pdf").exists()

def test_pdf_command_prints_without_header_and_footer(tmp_path):
    cmd = pdf_command(Path("/x/chrome"), tmp_path / "r.html", tmp_path / "r.pdf")
    assert "--no-pdf-header-footer" in cmd and cmd[-1].startswith("file://")
```

- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement `pdf.py`, wire the CLI, remove the matplotlib report code.** `bfcv render` prints `wrote: report.html, report.pdf` or `wrote: report.html (no Chrome: PDF skipped; set CHROME_BIN)`.
- [ ] **Step 4: Run** the fast suite and ruff. Expected: PASS, clean.
- [ ] **Step 5: Run** `uv run bfcv run pilot_132877_zoom` (cached detections, about 5 minutes) and `uv run bfcv render pilot_132877_zoom`; open `report.pdf` page images (Chrome screenshot of `report_print.html`) and check every page. Expected: all pages filled, nothing cut off.
- [ ] **Step 6: Commit** `feat(b8): the pilot report as HTML and PDF from one document`

---

### Task 7: The demo page with the clip and the animated top view

**Files:**
- Create: `src/bfcv/render/demo.py`
- Modify: `src/bfcv/cli.py` (`_run_panorama_demo`: write per set piece a plain panorama clip `clips/<set_piece>.mp4` from the existing panorama crop without drawn markers; sample the window's players and ball every `anim_every` frames into box scenes; bands every `bands_every` frames; write `demo_doc.json` and `index.html`; stop writing `topview/`, `live/` and `live.html`; `bfcv render` also takes `panorama_demo` configs)
- Modify: `src/bfcv/soccertrack_demo.py` (`PanoramaDemoConfig` gains `anim_every: int = 2`, `bands_every: int = 5`; remove `page`, `_card`, `curve_svg`, `live_note`, `PAGE_CSS`, `PAGE_JS`, `LIVE_BANNER` and the top-view and panorama drawing that only the old pages used; keep the still code)
- Modify: `configs/st2_demo.yaml` (the two keys; comment on the owner's decision)
- Test: `tests/test_render_demo.py`; update `tests/test_soccertrack_demo.py`, `tests/test_demo_draw.py` for the removed functions

**Interfaces:**
- Consumes: Tasks 1 to 3.
- Produces:
  - `@dataclass(frozen=True) class DemoSetPiece: key: str; heading: str; taking: str; clip: str; fps: float; frames: tuple[BoxScene, ...]; band_frames: tuple[tuple[tuple[float, str], ...], ...]; curve_t_s: tuple[float, ...]; curve: tuple[float, ...]; stats: tuple[tuple[str, str], ...]` (`frames` every `anim_every` video frames from the kick; `band_frames` every `bands_every`)
  - `@dataclass(frozen=True) class DemoDoc: title: str; eyebrow: str; intro: str; note: str; attribution: str; team_names: Mapping[str, str]; key_figures: tuple[tuple[str, str], ...]; near: tuple[DemoSetPiece, ...]; deep: tuple[tuple[str, str], ...]`
  - `def demo_html(doc: DemoDoc, theme: Theme) -> str` with an inline script: one play, pause and scrubber per set piece drive the `<video>` (`currentTime`) and the SVG (marker `cx`, `cy` and `x`, `y` per `data-i`; band paths swapped at their own rate; the curve's cursor line); the video is the clock while playing.
  - `doc_to_json` / `doc_from_json` for `DemoDoc` (same names as Task 4, in `demo.py`)

- [ ] **Step 1: Write the failing tests**

```python
def test_demo_page_has_a_clip_and_an_animated_view_per_near_set_piece():
    html = demo_html(doc, DARK)
    assert html.count("<video") == 2 and html.count('class="topview"') == 2
    assert 'src="clips/1st_03_corner.mp4"' in html

def test_frames_reach_the_script_and_the_page_has_no_url():
    html = demo_html(doc, DARK)
    assert '"frames"' in html and "http" not in html.replace("http-equiv", "")

def test_the_page_stays_light(...):  # 12 set pieces x 10 s at anim_every 2, bands_every 5
    assert len(demo_html(big_doc, DARK).encode()) < 10_000_000
```

- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement `demo.py`, rewire the run, remove the old page code.**
- [ ] **Step 4: Run** the fast suite and ruff. Expected: PASS, clean.
- [ ] **Step 5: Run** `uv run bfcv run st2_demo` (about 5 minutes), open `outputs/st2_demo/index.html` in headless Chrome: screenshot at 1440 and 1280 px wide, and one screenshot after a scripted play of 3 s (check the markers moved and the video time matches). Expected: no overflow, video and top view in step.
- [ ] **Step 6: Commit** `feat(b8): one demo page, the real clip and the animated top view in sync`

---

### Task 8: Records

**Files:**
- Modify: `docs/plans/product-roadmap.md` (tick B8; log entry with what changed, page counts, file sizes, the outputs that replaced which), `docs/STATUS.md` (report and demo outputs), `CLAUDE.md` (`pilot_report` and `panorama_demo` lines: outputs `report.html`/`report.pdf` and one `index.html`; `bfcv render` under Commands; `CHROME_BIN` under `.env`)

- [ ] **Step 1: Update the three files.**
- [ ] **Step 2: Run** the fast suite and ruff. Expected: PASS, clean.
- [ ] **Step 3: Commit** `docs(b8): report and demo page in the brand, records` and open the PR.
