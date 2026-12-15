# OpticalPitch: research-first audit and capability inventory

Date: 2026-12-11. Commit audited: `6225afc` (tag `v0.1.0-setpiece-baseline`).

This audit backs the research-first roadmap in `docs/plans/ACTIVE.md`. It records the state
of the code and the evidence at the scope change. It describes `6225afc`, not later code.
Where it conflicts with current HEAD or `ACTIVE.md`, those win.

Method: code, configs, tests and local artefacts were read; numbers come from the archived
plans (`docs/archive/plans/`, reproducible at tag `research-freeze-2026-12-01`) and from
`docs/archive/plans/setpiece-active-2026-12-05.md`. The golden tests were run on
2026-12-11. No model was run for this audit.

## 1. Assessment

The set-piece product works on SoccerTrack v2 with an analyst check. The frozen SoccerNet
research line already holds a first version of every broadcast stage: detection, TVCalib
calibration, HSV and embedding teams, a ball track, camera motion and touch detection,
measured on 33 to 164 SoccerNet GSR clips. No component has run on continuous broadcast
play longer than a 30 s clip or a set-piece window, and no possession logic exists.

Architectural problems found:

1. The import firewall classifies by module location. Own permissive algorithms under
   `bfcv.touch` (`ball_track`, `camera_motion`) count as research, so the code a broadcast
   pipeline needs most is fenced off from any new main path.
2. Three orchestrators exist: `pipeline.py` (thesis, frames written as JPEG per clip),
   `pilot/` (set pieces) and `research_cli.py` (7,584 lines). None processes a continuous
   video.
3. There is no shared on-disk data contract. `interfaces.Calibrator` is a clip-id cache
   lookup, the wrong shape for per-frame broadcast calibration.
4. Two pitch coordinate conventions coexist: centre origin in the TVCalib code, corner
   origin in `interfaces.py` and SoccerTrack v2.
5. The rename of `data/reference/` to `data/references/` broke 9 golden tests and 19
   research configs. Fixed on the `phase0/scope-reset` branch; the hashes did not change.
6. Governance (CLAUDE.md rules 1 to 3, README, the old active plan) described the
   commercial set-piece mandate.

The 2026-12-02 audit (section 3.1) advised against full-match possession from broadcast for
commercial reasons. The owner's research-first decision supersedes that reasoning. Its
technical warnings still hold: pixel thresholds have no physical meaning under zoom, a
controlled ball is often hidden by the player, off-camera time biases team possession, and
replays double count.

## 2. Capability matrix

V: implemented and validated on real data. L: implemented, validated on fixtures or a
limited dataset only. X: experimental or incomplete. M: missing.

| Capability | Status | Evidence | Where |
|---|---|---|---|
| Decode, probe, seek, refusal of variable frame rate | V (fixed camera) | Seek reader pixel-identical on 5,972 frame uses | `frame_reader.py`, `video.py` |
| Resampling to 25 fps | L | Synthetic video tests | `video.resample_indices` |
| Cut detection, main-camera flag | L | Thresholds set by inspection on Wyscout and streams; no labelled precision or recall | `shots.py` |
| Replay, close-up and dead-ball detection; overlay mask | M | | |
| Player detection, broadcast | V (research data) | S2: recall 0.962, AP50 0.989 on 3 Wyscout test matches. Soccana: 95.7% of GT players matched on 131 held-out GSR clips | `detection_rfdetr.py`, `detection.py` |
| Referee class | L | S2 AP50 0.903 | same |
| Goalkeeper class, broadcast | X | S2 goalkeeper AP50 0.000 (no keeper in its training split) | `goalkeeper_rule.py`, `team_feature.py` |
| Ball detection | L | S2 ball recall 0.646 (Wyscout test); corner ball needs tiles | `tiling.py`, `ball.py` |
| Player tracking | L | ByteTrack plus offline linking; identity measured only as ids per player in the SoccerTrack box (3.12); no HOTA or IDF1 | `tracking.py`, `tracklets.py` |
| Ball tracking | L | 33 SoccerNet set-piece windows: hit within one ball diameter 70 to 73%, on the wrong object 23 to 29% (pass rule of 75% not met); open play untested | `touch/ball_track.py` |
| Camera motion | L | LK homography on 17,432 frame pairs, median 749 inliers; no overlay or player mask | `touch/camera_motion.py` |
| Team assignment | V / L | HSV median purity 0.93 on 131 held-out GSR clips (16 of 125 under 0.7); 0.924 over 600-frame windows; DINOv2 0.85; SigLIP 0.70 | `team.py`, `team_embedding.py` |
| Team consistency across shots and halves | M | Fits are per clip or window | |
| Broadcast calibration | V (research data) | TVCalib live on held-out GSR: median 0.68 m, p90 1.93 m, 8 of 131 clips over 2 m. Key frames every 25 frames carried by camera motion: median 0.72 m, p90 1.73 m. Own segmenter on synthetic frames failed (+4.33 m) | `calibration.py`, `touch/window_calib.py`, `lines/` |
| Calibration validity checks | X | The loss flags collapsed fits (77 of 96); a converged wrong fit (SNGS-089, 10 m off) is not detectable from its own clip | archived H1b to H1d |
| Fixed-camera calibration | V (SoccerTrack v2) | 0.80 m median from clicked marks; painted-line check | `soccertrack_calibration.py`, `line_check.py` |
| Touch detection | L | F1 about 72 to 74 at ±5 frames, right player 77 to 82% (33 SoccerNet set-piece clips) | `touch/` |
| First contact, passes, pressure | X | Pass precision 21.5%, recall 33.0% | `touch/first_contact.py`, `touch/pass_reception.py` |
| Possession, possession statistics and timeline | M | | |
| Pitch control | L | Integrated model; compared with a GSR-based reference only | `pitch_control.py` |
| Set-piece report and briefing | V (SoccerTrack v2, analyst check) | archived active plan, section 3 | `pilot/`, `render/` |
| Annotated video of continuous play | M | Set-piece clips only | `soccertrack_demo.open_writer` |
| Video synchronised with a top view | X | HTML page for set-piece clips on GSR positions | `render/demo.py` |
| Unified exports, quality report | M / X | Ad hoc parquet per stage; `line_check.json` | |
| Run provenance, content-addressed cache | V / L | `run.json` with commit; video hash covers first and last MiB only | `eval/results.py`, `pilot/after_kick.py` |
| Dataset tooling | L | Frames by shot, split by match, COCO export, pseudo-labels, fine-tuning | `dataset.py`, `pseudo_labels.py`, `training.py` |
| Footage permission registry | M | Licence notes in docs only | |
| Full matches, match clock, identity across cuts | M | E1 half built | `match.py` |

Duplicated or obsolete: two ball trackers (`ball.KalmanBallTracker`,
`touch.ball_track.ChainBallTracker`); three team methods; three orchestrators; the
Streamlit `demo/` (a SoccerNet viewer) next to the HTML `render/demo.py`;
`interfaces.Calibrator`; two pitch origins; the failed own line segmenter in `lines/`.

## 3. Models and checkpoints (local, `weights/`, SHA-256 pinned)

| Model | Training data | Evidence | Research use | Commercial |
|---|---|---|---|---|
| Soccana YOLO11n (S0, Ultralytics) | includes SoccerNet; AGPL base | Wyscout test: player recall 0.994, ball 0.546; on GSR it is on home ground | yes, AGPL terms apply to distribution | blocks |
| RF-DETR Medium COCO (S1) | COCO | player recall 0.941, ball 0.479 | yes | accepted residual risk (COCO images) |
| RF-DETR Medium A6 1120 px (S2) | Wyscout clips and 19 stream channels, Soccana pseudo-labels | see section 2; touch chain F1 74.4 | yes; has seen frames of all 19 stream matches | blocks |
| RF-DETR Medium SoccerTrack v2 (T2) | 500 owner-corrected SoccerTrack v2 frames | players 0.97 to 0.98 (panorama) | yes | UNVERIFIED (players' consent scope) |
| TVCalib optimiser (MIT) with segmenter `train_59.pt` | SoccerNet; segmenter code unlicensed | see section 2 | yes, external environment | blocks |
| Team feature CNN | SoccerTrack v2 | panorama keepers | candidate | UNVERIFIED |
| Touch classifier and ranker | 33 SoccerNet clips | F1 71.5 alone | later milestone | blocks |
| RF-DETR Keypoint Preview XL, MediaPipe heavy, RTMPose Body7 | COCO Keypoints; Google; MPII among others | pose rounds | later milestone | Body7 blocks |

The local XL checkpoint is the RF-DETR Keypoint Preview, declared Apache 2.0, not the
Platform-licensed XL detector.

## 4. Datasets (local)

| Dataset | Content | Permission state | Use |
|---|---|---|---|
| SoccerNet GSR 2024 | 204 clips of 30 s at 25 fps (train 58, valid 59, test 50, challenge 37); per frame boxes of players, keepers, referees and ball, track ids, team side, jerseys, pitch positions | NDA with KAUST, non-commercial research until 2028-04-26; labels open per the SoccerNet team | broadcast component benchmark |
| SoccerTrack v2 | 10 full matches, fixed 4K panorama; per-frame positions and ball; 12-class events with team, player and frame (118578: 856 passes, 838 drives, 87 outs); an event feed | CC BY 4.0; players' consent scope UNVERIFIED | possession reference from human-annotated events (fixed camera) |
| Streams | 19 matches, six 60 s windows each, 1920 by 1080 at 25 to 60 fps; includes NPL Victoria, Toplyga, JFL and Georgia; no Football NSW | fetched under owner decisions of 2026-11-16 and 2026-11-24, research only since 2026-11-25 (YouTube's terms forbid downloading without permission); UNVERIFIED | development and annotation |
| Wyscout clips | 12 matches of event clips | Hudl's terms forbid training without written permission; research only | detector test split |
| Thesis references | `data/references/*.parquet`, SoccerNet-derived | blocks commercially | goldens |
| SoccerNet Ball Action Spotting, SoccerNet full matches | not local | NDA | missing |

Known failure modes: the corner ball at 5 to 8 px; the penalty spot and boots taken for
the ball; a ball track on the wrong object in about a quarter of frames; converged wrong
TVCalib fits; calibration 2 to 4 m off on clearances and shots; HSV on red (hue wrap),
white and black kits and on keepers forced into two clusters; tracks breaking in crowds;
the team of a touching player wrong about 1 time in 10; 25 fps assumed in settings while
streams run at 30 to 60 fps.

Runtime: RF-DETR Medium at 1120 px takes about 0.25 s per forward pass on an M5 Pro (MPS),
96% of the set-piece pipeline's runtime; batching gave no gain. TVCalib takes about 1.5 min
per 600-frame window with key frames every 25 frames (CPU).

## 5. Reference files (owner, `data/references/`, not tracked)

**`possession_reference.mov`.** HEVC, 1180 by 2556 portrait, 60 fps, 56.9 s. A phone
screen recording of a third-party social-media reel showing LaLiga broadcast footage. It is
a functional reference only: never data, never committed, never redistributed. What it
shows:

1. A wide-shot filter (grass share 66%, players 9% of the frame tall; close-ups dropped).
2. Detection of players, referee and ball (Ultralytics; the ball about 9 px).
3. Persistent track ids on team-coloured boxes.
4. Teams by HSV colour clustering into three clusters: two teams and the referee.
5. Possession from ball-to-player distance in pixels: a 45 px radius and a counter of 40
   frames (0.8 s).
6. A synchronised top view with team dots, referee, ball and the player in possession.
7. A running possession bar with team names and percentages.
8. A possession-share timeline chart.
9. An annotated broadcast video.

Requirements derived for v0.2: items 1 to 9, with distances in metres (or scale-normalised
pixels, flagged), explicit unknown time, structured exports and a quality report.
OpticalPitch has a version of items 1 to 4 and of the top view for set pieces; it lacks
items 5, 7, 8 and 9 for continuous play.

**`streaming_sources.xlsx`.** 70 rows (confederation, country, tier, link): AFC 29,
UEFA 20, CAF 8, CONCACAF 5, CONMEBOL 3, women's competitions 5. Mostly league or federation
YouTube channels; about 12 DAZN competitions behind a login; other league or broadcaster
sites. It is a discovery catalogue. Being viewable legally gives no permission to download,
analyse, train on or redistribute. Of the owner's priority sources, Football NSW is not held
locally; NPL Victoria and Toplyga are held as six 60 s windows each, which are in S2's
training set.

## 6. Decisions that constrained the research direction

| Decision | Effect | Change (roadmap Phase 0) |
|---|---|---|
| Firewall by module location | fences off own algorithms | restricted packages only in adapters; the set-piece app keeps its check |
| Wheel equals the product closure | every new module must be placed | unchanged for the set-piece app; the engine is excluded by one glob |
| CLAUDE.md rules on copyleft, permissive models and SoccerNet | forbid the research now wanted | scoped to the commercial-candidate profile; research is gated by the registry |
| Audit 3.1, no full-match possession | commercial reasoning | superseded; technical cautions kept |

Useful decisions kept: weights local and SHA-256 pinned; no paths relative to the source
tree; configs fail on unknown keys; content-addressed caches; library first with a thin
command line; physical units; determinism helpers and `run.json`; the licence job and
SBOM; the goldens.
