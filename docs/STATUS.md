# Status

Updated 2026-12-01: the repo reoriented to the product (owner); research line frozen at tag `research-freeze-2026-12-01`; backlog items B1 to B3 started.

This page points; the plan is `docs/plans/product-roadmap.md`. If the two disagree, the roadmap is right.

## In short

The product is a set-piece report for clubs with a fixed or panoramic camera that sees the whole pitch. Every stage of the chain exists on SoccerTrack v2: detection (T2, players 0.97 to 0.98), calibration from clicked marks (0.80 m median), teams by a 15 s analyst check per set piece, box control and box shape. Three things keep it from a pilot report on a new match: positions in the box are off by 1 to 4 m at the goals and about a fifth of the players go missing in the crowded box (B1, B2), the ball is found half the time (B4), and there is no single command from video to report (B5). Whether clubs want it is the open question of the demand check (B6).

## Product chain

| Stage | State | Last number | Roadmap |
|---|---|---|---|
| Detection (T2, RF-DETR Medium on SoccerTrack v2) | built | players 0.98 val, 0.97 test; goalkeeper class 0.71 test | |
| Tracking (ByteTrack) | built | fragments at set pieces | B2 |
| Calibration (clicked marks, fisheye fit) | built | 0.80 m median; 1 to 4 m at goal marks | B1 |
| Teams (pre-labels and analyst check) | built | 13 to 15 s per set piece; field purity 0.96 | |
| Ball | T2 ball class | recall 0.50 | B4 |
| Box control and shape | built | scored on GSR positions only | B0 |
| Pilot report | D1 pages and the website still only | | B5 |
| Scorecard | defined, targets proposed | | B0; targets: owner |

## Waiting for the owner

- The scorecard targets (S1 to S8, proposed in the roadmap).
- The demand check conversations (B6); the LinkedIn carousel and post are ready in the frontend repo.
- Clicked marks around both boxes for B1, if the existing marks are too few (B1 says which).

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
