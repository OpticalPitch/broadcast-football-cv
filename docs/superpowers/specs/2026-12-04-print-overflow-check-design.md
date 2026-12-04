# Rendered print overflow check: design

Status: approved by the owner 2026-12-04. Small change.

## Intent

Every `.page` of the briefing and the pilot report is a fixed A4 landscape box
(`297mm x 210mm`, `render/report.py`) that clips what does not fit. Twice in the week of
2026-12-01 content went missing from a briefing this way (the 5th clip, 3 inventory rows,
the side summary). Page capacities (`CLIPS_PER_PAGE`, `INVENTORY_ROWS_PER_PAGE`,
`SHAPES_PER_PAGE`) are fixed counts checked only by structure tests. A run must fail when
anything is cut off in what a club receives, so it cannot be sent by accident.

## Goals

- Measure the rendered page in headless Chrome and report every element that reaches
  past the edge of its `.page`, with the page number and a short text of the element.
- `corner_briefing` (`briefing.html`) and the pilot report (`report_print.html`) fail
  with that list when anything overflows.
- Without Chrome the check is skipped, and the output line and `run.json` say so.

## Non-goals

- No automatic repagination and no change of the page capacities.
- No check of the dark `report.html` or the demo page (screen only, not printed).

## Approach

Considered:

1. Chrome `--dump-dom` on a copy of the page with a measuring script (chosen). `.page`
   has the same fixed size on screen and in print, so the screen layout measured by the
   DOM equals the printed one. Uses the Chrome already found by `chrome_binary()`, no
   new dependency.
2. Playwright: a heavy new dependency that downloads browsers at install time.
3. Reading text back out of the PDF: unreliable, clipped text can remain in the PDF
   content stream.

## Design

- `render/pdf.py`: `overflow_command(chrome, html)` and
  `find_overflow(html, chrome) -> list[Overflow] | None`. It writes a temporary copy of
  the HTML next to the original (so relative links and images resolve) with a script
  appended before `</body>`. After fonts are ready (`document.fonts.ready`), the script
  compares each element inside a `.page` against that page's border box and writes the
  overflowing ones as JSON into a marker element. Chrome runs with
  `--headless=new --dump-dom --virtual-time-budget=5000`; Python parses the marker out
  of stdout. `None` means not checked (no Chrome, Chrome failed, or no marker). The
  temporary copy is always removed.
- `Overflow`: page number (1-based), the element's tag and class, its first 60
  characters of text, and how far it reaches past the page in mm (bottom and right).
- A pure function `parse_overflow(stdout) -> list[Overflow] | None` holds the parsing,
  so it is unit-testable without Chrome.
- Pilot report: after writing the HTML and before printing the PDF, check
  `report_print.html`. On overflow: no PDF is printed (an earlier one is removed),
  the HTML stays for inspection, and `PilotError` lists the overflowing pages and
  elements. `run.json` gains `"print_check": "ok" | "skipped (no Chrome)"`.
- Briefing: same check on `briefing.html` after it is written (the briefing prints no
  PDF itself); `PilotError` on overflow, the HTML and CSV stay for inspection;
  `BriefingRun` gains `print_check`, which `run_corner_briefing` prints.
- `bfcv render` (`pilot_runs.render_report_files`) redraws the report from
  `report_doc.json` and prints it through `print_report_pdf`: it gets the same check, so
  the PDF step is the single place that checks the report.

## Tests

- Unit: `parse_overflow` on fixed stdout (one overflow, none, missing marker).
- Chrome (skipped when `chrome_binary()` is None): one page with a block taller than the
  page is reported with page 1; a page that fits reports nothing.
- Existing briefing and report tests keep passing; their pages must not overflow when
  Chrome is present.

## Builder's calls (marked as such)

- Fail rather than warn (owner agreed).
- Measure against the page's border box, not its padding box: text in the bottom margin
  is untidy but not lost. A stricter margin check can come later.
- Amended after the final review: content inside `.page-body` is measured against the
  body's bottom, because below it the content is painted over the page footer (the
  body shrinks, `min-height: 0`) and is unreadable, though still inside the page.
- Elements with zero size and the measuring marker itself are ignored.
