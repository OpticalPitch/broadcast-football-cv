# Status

Updated 2026-12-01: the repo reoriented to the product (owner); research line frozen at tag `research-freeze-2026-12-01`; B1 not taken, B2 taken (small gain), B3 dropped, B5 version 1 built (the pilot report, at the kick and over the 6 s after it).

This page points; the plan is `docs/plans/product-roadmap.md`. If the two disagree, the roadmap is right.

## In short

The product is a set-piece report for clubs with a fixed or panoramic camera that sees the whole pitch. Every stage of the chain exists on SoccerTrack v2: detection (T2, players 0.97 to 0.98), calibration from clicked marks (0.80 m median), teams by a 15 s analyst check per set piece, box control and box shape. A first pilot report runs from a club's inputs (kick times, clicked marks) through the analyst's check to a PDF (B5, version 1). What limits it: positions at the goals are good to about 1 m at best, the ball is found half the time (B4), after the kick tracks lose or swap players in the crowd within a few seconds, and a venue needs about 40 clicked marks. Whether clubs want it is the open question of the demand check (B6).

## Product chain

| Stage | State | Last number | Roadmap |
|---|---|---|---|
| Detection (T2, RF-DETR Medium on SoccerTrack v2) | built | players 0.98 val, 0.97 test; goalkeeper class 0.71 test | |
| Tracking (ByteTrack, linked offline) | built | in the box 3.6 own ids per GSR player (3.8 before linking) | B2 done |
| Calibration (keypoints arm; `marks` arm for a new venue) | built | 0.80 m median; about 1 m at goal marks, floor 0.3 to 0.6 m per pixel there | B1: needs a reference |
| Teams (pre-labels and analyst check) | built | 13 to 15 s per set piece; field purity 0.96 | |
| Ball | T2 ball class | recall 0.50 | B4 |
| Box control and shape | built | scored on GSR positions only | B0 |
| Pilot report (`pilot_report`) | version 1: kick times and clicked marks in, analyst check, PDF and clips out | 118578 run as a club's match: 20 free kicks, 13 min to pre-labels on a laptop | B5: after the kick added; a match with corners checked next |
| Scorecard | defined, targets proposed | | B0; targets: owner |

## Waiting for the owner

- The scorecard reference and targets: GSR sits 1.2 to 1.6 m off the chain in a consistent direction, so the roadmap proposes clicks and MOT boxes as reference for positions and tracking.
- The demand check conversations (B6); the LinkedIn carousel and post are ready in the frontend repo.
- For B1: points clicked along the box lines between the marks, about 10 minutes per match, as an independent reference where players stand.

## Licences

Product path clean but for two accepted residual risks (owner, 2026-12-01): COCO pretraining under the Apache-licensed RF-DETR weights, and the SoccerTrack v2 players' consent scope. Legal review before the first paid contract. Details: `docs/licensing.md`.

## Docs

| Doc | What |
|---|---|
| `docs/plans/product-roadmap.md` | the plan: product, decisions, scorecard, backlog, log |
| `docs/licensing.md` | licence inventory |
| `docs/runbooks/cvat.md`, `docs/runbooks/soccertrack-labelling.md` | CVAT, SoccerTrack v2 labelling |
| `docs/archive/plans/` | the earlier plans (P1, P2, E1, SoccerTrack v2 steps 0 to 9b, labelling plan), read-only |
| `docs/archive/` | closed runbooks (A6, L1 detector task) |
