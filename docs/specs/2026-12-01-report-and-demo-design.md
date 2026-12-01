# Design: the pilot report and the demo pages in the OpticalPitch brand

Status: proposed 2026-12-01, waiting on the owner's approval. Backlog item B8 in `docs/plans/product-roadmap.md`.

## Intent

The pilot report (`pilot_report` run kind, today a matplotlib PDF) and the D1 demo page (`panorama_demo`: today `index.html` to send and `live.html` for live showing; one page after this design) are what a club sees of OpticalPitch. Today they look like generic tool output: system fonts, red and blue heatmaps on a green pitch, default matplotlib on white, cut-off pitches, half-empty pages. They should look like one product with the website (opticalpitch.com): professional, modern and like football analytics, and never like a generic generated page. The occasion is the pilot conversations with clubs (B6), where the report is the thing shown.

## Decisions by the owner (2026-12-01)

- On screen: dark, the layout of the website.
- The PDF for printing: light.
- Team colours are an exception to the brand's three colours; use what is best practice and professional.
- How it is built: approach A below (the owner left the how to the assistant: "ja a").
- The real video goes on the demo page sent to clubs, next to the animation ("ich würde das einfach so machen und zeigen. das ist ja sowieso ein forschungsdatensatz und die lizenz ist ja auch öffentlich"). This changes the rule of 2026-11-27 (top view only in anything sent; panorama for live showing only). The assistant had pointed out that CC BY 4.0 covers copyright, not the players' image rights, whose consent scope is unverified; the owner decided to show it. Scope: the demo page and the pilot report sent to clubs; the website and public posts are unchanged.

## Goals

- One visual language for the report, the demo pages and the website: the brand tokens, fonts and drawing style of `opticalpitch-frontend` (see Brand).
- The report in two forms from one source: `report.html`, dark, for the screen, and `report.pdf`, light, for printing (A4 landscape).
- Every page reads at a glance: what happened, then the numbers, then the method. No half-empty pages, no cut-off drawings, no colliding notes.
- The top view as crisp vector graphics everywhere (pages, report, stills), drawn by one module.

## Non-goals

- New numbers or analyses. The content stays what the report and the pages compute today (box counts, six-yard box, line, marking, box control, the seconds after the kick); only how it is shown changes. Grouping and summing what exists (for example per team over the match) is in scope.
- The website still (`still/<set_piece>.json`) and the frontend repo: unchanged.
- Club logos or kit colours per club.
- Interactive editing, logins, hosting.

## Anti-goals (failure even if it works)

- Anything that looks generic: system or default fonts, default matplotlib styling, bootstrap-like cards, gradients, emoji, purple or other off-brand hues, decorative icons without meaning.
- Claims beyond `docs/STATUS.md`, or a number presented as validated. The existing caveats stay, typeset properly (not deleted).
- External requests from a page (fonts, scripts, CDNs): pages must open offline and send no visitor data anywhere.
- Panorama video or stills showing players on the website or in public posts (unchanged; the owner's decision above covers the demo page and the report sent to clubs).
- SoccerNet material anywhere.

## Brand (from `opticalpitch-frontend`, `src/styles/main.css` and its CLAUDE.md)

- Colours: ink `#100f16` (dark background), paper `#f2f2f2` (text, lines), accent green `#067f38` (box control shading and nothing else here; on the website also call-to-action buttons). Secondary text and hairlines are paper at reduced opacity (dark theme) or ink at reduced opacity (light theme).
- Fonts: Saira for headings, numbers and uppercase labels (wide, `font-stretch: 112%`, light weights for big headings as on the LinkedIn slides), Manrope for body text. Both SIL OFL 1.1, self-hosted woff2 files.
- Drawing style (the reference is slide 3 of `social/linkedin-corner.html` and `SampleStill.tsx`): the penalty box with the goal at the top, paper hairlines for pitch lines, a faint measuring grid in the background, attackers as filled discs, defenders as rings, the goalkeeper as a square, the ball as a small dot, box control as green bands, marking as dashed lines, movement as thin arrows.
- Layout: generous margins, hairline rules, eyebrow labels in Saira uppercase with letter spacing, large numerals, page counters like `03 / 06`, the logo (`logo-color-on-dark` on dark, `logo-color` on light) top left.

## Team colours (the exception)

Best practice in match analysis is one colour per team, held for the whole match, so the reader recognises a team at once across pages, with the role (attacking or defending) said in words and kept by shape. The two colours must stay apart for colour-blind readers and from the green of box control, on dark and on light.

- Team A amber, team B sky blue, from the Okabe-Ito colour-blind-safe set: dark theme `#E69F00` and `#56B4E9`; light theme the darker partners `#B86E00` and `#0072B2`. The builder may adjust lightness for contrast (at least 3:1 against the background for markers) but keeps the hues.
- Shape stays redundant with colour: the attacking side's players are filled discs, the defending side's rings, in their team colour; goalkeepers squares in their team colour. So a page printed in black and white still reads.
- Box control stays brand green (the attacking side's control), which is never a team colour.
- Team names: "Team A" and "Team B" from the analyst's check by default; a config may give names (for example the club and the opponent). No kit colours from config.

## Approaches considered

- **A. One HTML rendering, two themes (chosen).** Python writes the graphics as SVG and the pages as HTML with the brand tokens and bundled fonts. The demo pages use the dark theme; the report is the same HTML in the dark theme (`report.html`) and the light theme printed to PDF by headless Chrome (`report.pdf`). Website-grade typography and one drawing module for pages, report and stills. Cost: printing the PDF needs a Chrome or Chromium binary on the machine.
- **B. Restyled matplotlib for the PDF, CSS for the pages.** Smallest change, but two drawing paths that drift apart, and matplotlib layout and type do not reach the website's level. Against the intent.
- **C. Pages in the frontend repo (React), fed with JSON.** Most on-brand, but every report per match would need Node and the website repo in the pipeline, coupling product output to the website. Wrong place for a generator.

## The design

### Rendering (approach A)

- A new package `bfcv/render/`: theme tokens (dark and light), the SVG drawing of the top view (box view with the goal at the top, half-pitch or full-pitch where a page needs it, players, ball, control bands, marking, arrows), small SVG charts (box control and counts over time), and page building blocks (header with logo and counter, eyebrow, big number, stat row, note, footer with attribution).
- Pages are HTML strings built in Python with escaping, as the current pages are (no new template dependency). CSS lives in one stylesheet per theme, inlined into each page so a page is one self-contained file plus its fonts and media.
- Fonts: Saira (with the width axis) and Manrope as woff2 files in the repo, with their OFL licence text; a row each in `docs/licensing.md`.
- PDF: headless Chrome prints the light `report.html` to `report.pdf` (A4 landscape, backgrounds on, page breaks by CSS). The Chrome path comes from the environment (`CHROME_BIN`, with the macOS default), not from code. If no Chrome is found, the run still writes `report.html` and says that the PDF was skipped.
- The top view on the demo pages is an animated SVG driven by a small inline script from the positions over the set-piece window (no MP4 for the top view on the pages), with play, pause, a scrubber and the box-control curve synced to it. The panorama stays MP4 (`live.html` only). Box control bands at the kick are drawn as in the still; whether bands also follow the animation (at a lower rate) is the builder's call by page weight (a page should stay under about 10 MB).
- The website still keeps its JSON and its drawing in the frontend; the new SVG module draws the same scene the same way so the report and the website agree.

### The pilot report

Same content in both forms; the layout is a page grid (A4 landscape for print, the same proportions on screen with pages stacked).

1. **Cover and summary.** Logo, "Set-piece report", match and date line, eyebrow with source. A row of key figures: set pieces, corners, free kicks near the box, free kicks from deep. Per team (A and B, in their colours): when attacking, mean attackers v defenders in the box, mean box control, marked share; when defending, the same from the other side. A compact list of the set pieces near the box (time, kind, attacking team, counts, control, page). Free kicks from deep as one line with their count and times, not as empty table rows.
2. **One page per set piece near the box.** Header: kind, half and time, "Team B attacks", goal side. Main: the top view at the kick, large, goal at the top, uncropped (the taker at the flag inside the drawing). Beside it: the stats column (box counts, six-yard box, line, marked, box control) in big Saira numerals with one-line labels, and the legend. Below: the still from the clip at the kick (cropped to the box, private report only) and, where the seconds after the kick exist (free kicks), the box-control curve with the counts and three small top views at +1, +2 and +4 s. If a set piece does not fit one page, it takes two, both filled; never a half-empty page.
3. **How the numbers are made.** The method text as today, typeset in two columns, with the data source and the "not validated" statement.
- Running footer on every page: small logo, attribution (SoccerTrack v2, Scott et al., CC BY 4.0, or the club's footage), page `n / N`.

### The demo pages

- **`index.html` (dark), the one demo page:** a header like the website (logo, eyebrow with match and half, a light Saira headline), a short intro, the key figures of the half, then one section per set piece near the box: the real clip (panorama, cropped to the set piece's half or box as today's panorama crop) and the animated top view side by side, synced to one play, pause and scrubber, with the box-control curve under them and the stats column beside. Free kicks from deep as a compact list. "What this shows" as a typeset note with hairlines. Footer with attribution (CC BY 4.0, Scott et al.) and the not-validated statement.
- **`live.html` is dropped:** with the video allowed on the page that is sent, one page serves both sending and showing live.
- Responsive down to a laptop screen (1280 px); not optimised for phones.

## Delivery order

1. Two sample pages first, from real data: one set-piece page of the report in both themes (dark HTML, light PDF) and one set-piece section of `index.html`. The owner looks at them before the rest is built.
2. The full report (all pages, both forms) replacing the matplotlib PDF; the `pilot_report` outputs change from `report.pdf` + `pages/*.png` to `report.html` + `report.pdf`.
3. The demo page (`index.html`) on the new module, with the clip and the animation synced; `live.html` and the top-view MP4s dropped.
4. Roadmap log and STATUS updated; the old matplotlib report code removed.

## Testing

- Unit tests without Chrome or real models: theme tokens, the SVG geometry (goal at the top, a player at a known pitch position lands at the expected SVG point, the taker at the flag lies inside the view), that every page is self-contained (no `http` URLs in it), that the PDF step builds the right Chrome command and is skipped cleanly without Chrome.
- A visual check by the assistant before handing over: headless screenshots of every page type in both themes, looked at for cut-offs, collisions and empty space.
- The owner's review of the sample pages (step 1) and of the finished report and pages.

## Calls made by the assistant (the owner may change them)

- **Language: English**, as the website and today's report. A German report is a later option (all text lives in the page builders, so a second language is a translation, not a redesign).
- **No top-view MP4 files any more.** The animated SVG replaces them on the pages. A video file for messengers would need a separate export; not built unless asked.
- **A4 landscape** for the PDF, as today.
- **Per-team summary** on the cover from the numbers each set piece already has (means and shares), nothing new computed.
- **Key figures of a demo half:** set pieces, near the box, mean box control of each team when attacking.

## Left to the builder

- Exact sizes, spacing and type scale within the brand; the page grid; how many small top views fit after the kick.
- Animation details (frame rate, controls styling), within the page-weight limit.
- File layout inside `bfcv/render/` and how the existing `soccertrack_demo` and `pilot_report` code moves onto it.
- The lightness of the team colours per theme for contrast, keeping the hues.
