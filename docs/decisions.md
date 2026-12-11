# Architectural decisions

One entry per decision: date, context, decision, consequences. Newest last. Owner decisions
recorded elsewhere before 2026-12-11 are in `docs/archive/`.

## D1. Research-first scope (2026-12-11, owner)

**Context.** OpticalPitch was built as a commercial B2B set-piece product for fixed
cameras. Its rules (no copyleft anywhere, permissive models only, no SoccerNet, the wheel
ships the product only) were written to make distribution clean. The owner wants a
general engine that turns match video into tracking data, match state, events and
statistics, starting with broadcast possession (v0.2).

**Decision.** OpticalPitch is research-first. Commercialisation, deployment and packaging
are deferred. The set-piece product is preserved at tag `v0.1.0-setpiece-baseline` and
kept green as a frozen application. The roadmap is `docs/plans/ACTIVE.md`.

**Consequences.** Research may use Ultralytics, SoccerNet, TVCalib and research
checkpoints, within their terms and the registry gate (D3). No result is claimed as
commercially cleared without evidence. The 2026-12-02 audit's advice against broadcast
possession (section 3.1) is superseded for its commercial reasoning; its technical
cautions stay in force.

## D2. Import firewall by dependency, not by location (2026-12-11)

**Context.** `tests/import_graph.py` treated every module under `bfcv.touch`,
`bfcv.lines`, `bfcv.calibration`, `bfcv.detection` and `bfcv.pipeline` as research. Own
NumPy and OpenCV code there (the ball track, camera motion) could not be reused outside
the research line.

**Decision.** The set-piece app keeps its existing check: it reaches no research module
and no restricted package. In addition, restricted packages may be imported only by listed
adapter modules, and core engine modules import no optional package at all. The wheel test
is kept for the set-piece app; the engine is excluded from the wheel by a glob until
packaging is reconsidered.

**Consequences.** The engine can reuse `bfcv.touch.ball_track` and friends directly. The
existing tests stay; new ones are added. Nothing in the licence job is removed.

## D3. Footage and weights registry gate (2026-12-11)

**Context.** Blanket bans did the work of permission tracking. Under research-first use,
each source needs its own analysis, training and redistribution status.

**Decision.** A local registry (`bfcv.registry`, files in the workspace, not committed)
records every video source and weight file with its permissions and evidence. The engine
refuses an unregistered video or one whose analysis permission is `no`; training refuses
data whose training permission is not granted.

**Consequences.** Every `run.json` lists the registry rows it used, so a result can be
traced to its permissions.
