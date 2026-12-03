# OpticalPitch | Active Claude Code plan and complete technical audit

## Execution update, 2026-12-03

Audit baseline: `d1ce5cd`. Last reviewed main: `5d8ef036`. Read this update for the current task. The complete original audit follows, including its findings, architecture, phased roadmap, estimates, verification scripts and sources. Interpret historical findings and estimates at their original commit. Check current HEAD, repository instructions, local changes and available artifacts before acting.

### Delivered and verified to date

| Area | Evidence and scope |
|---|---|
| Product and research separation | Separate CLIs, dependency groups, workspace paths, product configs and import checks. [PR 186](https://github.com/OpticalPitch/broadcast-football-cv/pull/186) |
| Fixed-camera correctness | Frame locking, tile seam handling, team-aware linking, integrated space control, calibration checks and the pilot library are implemented. The integrated model estimates ball arrival and assumes zero player velocity at the kick. [PR 187](https://github.com/OpticalPitch/broadcast-football-cv/pull/187), [PR 188](https://github.com/OpticalPitch/broadcast-football-cv/pull/188) |
| Runtime and cache | On match 118578, 20 set pieces and 7 after-kick analyses, M5 Pro/MPS cold median fell from 1,872.9 s to 1,389.2 s. The warm report took 43.1 s. Seek is the default, tile batch size is 1. The cache uses the name, size and hashes of the first and last MiB. [PR 189](https://github.com/OpticalPitch/broadcast-football-cv/pull/189) |
| CI | The research job installs the RF-DETR group and runs real ByteTrack tests. Hosted real-detector coverage requires the pinned weights. [PR 190](https://github.com/OpticalPitch/broadcast-football-cv/pull/190) |
| Opponent briefing | The corner_briefing config writes briefing.html and corners.csv for one to three matches. Match 132877 was checked for Tsukuba B2, with three recorded corners and two usable. Cross-match behavior was tested with fixtures. [PR 191](https://github.com/OpticalPitch/broadcast-football-cv/pull/191) |

### Immediate task: a genuine two-match briefing

Produce the first verified briefing for **Tsukuba C1** across matches **118578 and 132831**. Answer which attacking setups appear from each corner side, which observations recur across both matches, and which clips illustrate them. Start with the existing product workflow.

1. Locate the configs, review cards, checked labels, completed reports and media. Identify each artifact by its underlying match and config. Resolve the target team's A/B label separately in each half and record the source. PR 191 cites 11 and 6 analyst-checked corners. Reconcile these clues with the inventory and the target team's actual attacking corners.
2. Reuse matching completed reports. Generate missing reports through the existing entry points. Run the existing briefing config kind on both matches. Keep private media and generated reports local.
3. Reconcile all recorded target-team corners, including skipped, excluded and unknown-side events. Use the attacking team's perspective for left/right. Identify which sides were confirmed and which were inferred. Use “recorded corners” unless completeness was verified for each match.
4. Trace each cross-match observation to examples from both matches. Separate observed starting shape, analyst tags and model estimates. Use up to five representative clips. Open each relative link from the HTML and verify its event, match, half and timestamp.
5. Check the print layout and reconcile the HTML and CSV with the review inventory. Record automated runtime and observed hands-on review time separately. Mark unavailable measurements explicitly. Fix the smallest reproducible defect if the workflow fails, then rerun the affected check.

Return the exact commands, commit, configs, local output paths, per-match coverage, manual corrections and up to three supported observations with event references. Identify overlapping coverage categories. If only one match is available, deliver the verified one-match output and name the missing artifact. Report which checks used real footage and which relied on fixtures. Identify an example cleared for external presentation or mark it for internal use.

### Analyst validation and broadcast investment

Moritz owns outreach. Ask the analyst how they selected the corner clips for their last briefing. Show one clip and its kick-frame diagram. Record which observation they would use, what they would change, which preparation step it could shorten, and whether they want a briefing for an upcoming opponent.

Before committing to the original broadcast phases 2 to 4, review every recorded attacking corner in two or three cleared broadcast matches. Record visibility of starting shape, runs and first contact separately, including camera cuts, occlusion and correction time. Prioritize calibration if alignment is a measured bottleneck for a useful output. Evaluate tactical zone changes on held-out matches. Prioritize tracking if continuous visible runs matter to the briefing, measuring missed players and wrong joins. Evaluate first contact against independent labels and report coverage. Use the detailed architecture and original effort estimates below when scoping the selected experiment.

### Release and outstanding audit follow-ups

Track a clean-install smoke test with real weights and cleared footage, the macOS OpenCV/FFmpeg finding for the actual distribution artifact, and permitted footage uses for analysis, demos, delivery and training. Reconcile remaining audit items against current source as they become relevant, including W6 (kit colour), W8 (kick timestamps on variable-frame-rate footage) and W9 (foot-point bias). A sequential decoder fallback alone does not establish correct time-to-frame mapping. Keep unverified findings open and distinguish implementation evidence from club validation.

---

# OpticalPitch `bfcv`: Technical and Commercial-Readiness Audit, and Broadcast Feasibility

Date: 2026-12-02. Commit audited: `d1ce5cd` (main, merge of PR #184).
Scope: `src/bfcv/` (101 modules, 40,460 lines), `configs/`, `tests/` (109 files, 1,110 test functions), `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml`.

Method and caveats:
- Every finding below is grounded in code, configs or the lock file, with file and function names. Three claims were checked by running the repo's own code (pitch control invariance, tile layout, tile-seam duplicates); the scripts are in the appendix.
- README.md and CLAUDE.md were read once before this audit was requested. They were not used as evidence. Where the code contradicts what they say, this is noted.
- The test suite was not run: this environment cannot install packages (`pyarrow`, `rfdetr`, `trackers` missing).
- Licence verdicts are an engineering reading of primary sources, not legal advice. Items marked UNVERIFIED could not be confirmed from a primary source.

---

## 0. Verdict

1. **The product is not commercially clean as packaged.** [Certain] The product's own model and code stack is permissive: RF-DETR Medium, `trackers` ByteTrack, own fisheye fit, own kit CNN and own pitch control. But `ultralytics==8.3.107` (AGPL-3.0) is a core dependency in `pyproject.toml`, and `bfcv/cli.py` imports `bfcv.detection` at module level. `bfcv.detection` imports and monkeypatches ultralytics, so every `bfcv` command loads AGPL code into the process, including `bfcv run pilot_*`. The fix is mechanical, about 15 to 25 hours.
2. **Readiness: a pilot-grade analyst tool, not a deployable product.** [Certain] Product logic lives in an 8,245-line `cli.py`, and the product path bypasses the protocols in `interfaces.py`. All I/O is relative to the source checkout (`REPO_ROOT`), and Linux resolves CPU-only torch. CI never installs the detector or tracker the product actually runs.
3. **Four measurement-validity problems affect the numbers the report shows a club:**
   - The kick frame comes from a mm:ss time, so it is only accurate to about one second.
   - "Box control" is a smoothed Voronoi, and its `reaction_time` has no effect (verified).
   - Tile seams create duplicate player boxes that feed the after-kick tracker (verified).
   - Tracklets are linked on motion alone, with a 15.5 m reach and no team constraint.
4. **Broadcast: the proposed 5-stage pipeline would fail as specified.** [Likely] Each stage has thresholds that do not survive camera zoom, perspective or illumination. The more important finding is that the frozen research line already contains a first version of every stage: shot segmentation, tiled ball detection with a DP ball chain, LK camera motion, embedding teams, touch and contact events, and per-frame calibration. It was built on SoccerNet frames, TVCalib and Ultralytics. The broadcast extension is therefore mostly a clean-room retraining, a calibration rewrite and an input-rights problem, not a greenfield build.
5. **The biggest commercial risk for broadcast is the rights to the footage, not the models.** [Likely] This covers both the footage a club uploads and the frames used to train models. No permissive dataset of broadcast football frames with clear image rights exists.

---

## PART 1: Codebase and licence audit

### 1.1 Actual architecture

#### Execution paths (product)

| Command | Path through the code | Inputs | Outputs |
|---|---|---|---|
| `bfcv run pilot_review_<m>` | `cli.main` → `_run` (first match in a 40-key `if "<key>" in raw` chain) → `_run_team_review` → `_review_arm` (calibration) → `_panorama_detectors` (RF-DETR + `TiledDetector`) → `ByteTrackTracker` per set-piece window → `team.fit_global_kmeans` (HSV) → `team_feature.embed` + `team_review.box_keepers` (goalkeepers) → `team_review.half_defender` (sides) → `team_review.prelabel` | match video, kicks CSV (`half,time,kind,attacks`), clicked marks CSV, start intrinsics/homography of another camera, `st2_pipeline_t2.yaml`, `thesis_baseline.yaml` | `prelabels.parquet`, kick-frame JPEGs, `run.json` |
| `bfcv teams pilot_review_<m>` | `_teams` → `team_review.ReviewSession.start` → `run_review_window` (OpenCV GUI) | prelabels, frames | analyst labels JSON in `data/clicks/` |
| `bfcv run pilot_<m>` | `_run_pilot_report` → `pilot_report.drop_duplicates`, `analyse_kick` → `_pilot_after_kick` (tiles on every 2nd frame for 6 s, cached; ByteTrack on cached boxes; `tracklets.associate`; `pilot_report.carry_teams`; `after_kick`) → `render.report.build_report_doc` → `render.pdf.print_pdf` (headless Chrome subprocess) | checked labels, video | `report_doc.json`, `report.html`, `report.pdf`, clips, stills |
| `bfcv eval <cfg>` | `_eval` → per-kind scorer, all against SoccerTrack v2 GSR | GSR labels | `outputs/eval/<cfg>__<commit>.parquet` |

`bfcv eval` cannot score a club match, because a club match has no GSR. In production there is no automated quality signal. The only QA is the analyst's team check.

#### Assessment

| Area | Verdict | Evidence |
|---|---|---|
| YAML per run, dataclass `from_dict` with validation | Good | e.g. `tracklets.Association.from_dict`, `soccertrack_calibration.MarksFit.from_dict` reject bad values |
| Weight hygiene | Good, above typical | `detection_rfdetr.resolve_weights`: path must stay inside the weights root, sha256 required and checked, no downloads; `load_released` uses `allow_pickle=False` |
| Failure behaviour | Good | Product modules swallow no exceptions; missing inputs raise with actionable messages |
| CLI design | Poor | `cli.py` has 8,245 lines and 151 functions, about 20% of the package. Product business logic (team stage, after-kick tracking, calibration arm choice) lives in CLI functions, not in library modules, so it can only be tested end to end |
| Run-kind dispatch | Fragile | `_run` checks 40 top-level keys in order; a config with none of them is parsed as the research SoccerNet `PipelineConfig`. A typo in a product config fails with an error from the research parser |
| Protocols (`interfaces.py`) | Bypassed by the product | Calibration is a bare `ToPitch = Callable` (`soccertrack_positions.py:54`), not `Calibrator`. Teams call `fit_global_kmeans` and `tf.team_fit` directly from `cli._run_team_review`, not `TeamAssigner`. `Calibrator.homographies(clip_id)` is a cache lookup keyed by SoccerNet clip id: the wrong shape for a live camera |
| Config coupling | Hidden | The product team stage loads `configs/thesis_baseline.yaml` (`team_config:` in `pilot_review_118578_club.yaml`) for its crop band and KMeans settings. That config also names the Soccana YOLO weights. The detector comes from `st2_pipeline_t2.yaml`, parsed by the research `PipelineConfig`, with SoccerNet golden paths in it. Editing a research config silently changes the product |
| Deployability | Not deployable | `cli.REPO_ROOT = Path(__file__).resolve().parents[2]`: every input and output path is joined to the source checkout, and run cards call `git_revision(REPO_ROOT)`. A wheel install breaks this. `[tool.uv.sources]` pins torch and torchvision to the CPU index on Linux (`uv.lock`: `torch 2.12.0+cpu` for linux), so a Linux GPU server gets no CUDA |
| CI | Inverted | CI runs `uv sync --locked` (core only). The product's RF-DETR and `trackers` code is tested only through `tests/fake_rfdetr.py` and injected fakes, while AGPL ultralytics is installed on every CI run |

### 1.2 CV and math weaknesses

Ranked by impact on what a club sees in the report.

**W1. The kick frame is accurate only to about one second.** [Certain]
`team_review.read_kicks` converts the analyst's `mm:ss` to `int(round(seconds * fps)) + 1`. Nothing refines it: no ball-motion onset and no frame step in the review UI. Analysts who truncate (12:34 for a kick at 12:34.8) bias every frame toward before the kick. Attackers making runs at 5 to 7 m/s are then up to 3 to 7 m from where they were at the kick. "Box shape at the kick" and "box control at the kick" are measured at a nearby frame, not at the kick.
Fix: let the analyst step to the exact kick frame in `bfcv teams` (cheapest, and it uses a step that already exists), or detect ball-motion onset within ±1.5 s of the typed time. Store the refined frame alongside the typed time.

**W2. Tile seams create duplicate players.** [Certain, demonstrated]
`tiling.TiledDetector` merges tiles by greedy NMS at IoU 0.7 (`tiles: {tile_px: 1080, overlap: 0.12, nms_iou: 0.7}`). A player cut by a tile edge comes back as a full box from one tile and a partial box from the other, at IoU of about 0.5, so both survive. With the repo's own `TiledDetector`, one 60 px player across the 950 to 1080 px seam came back as two boxes, the partial one at score 0.45. That is above the tracker's `track_activation_threshold: 0.25`.
- At the kick frame this is patched downstream by `pilot_report.drop_duplicates` (intersection over the smaller box, same team).
- In `_pilot_after_kick` the cached tile boxes go straight into ByteTrack, so partial boxes start their own tracklets. `tracklets.associate` can then chain them into real players.
- Compute is also wasted: at 4096 × 1080 the tile starts are `[0, 950, 1900, 2850, 3016]`, so the last tile overlaps its neighbour by 914 of its 1080 px.

Fix at the source: merge by intersection over the smaller box (IoS) or weighted box fusion, or drop boxes that touch an interior tile edge when the neighbouring tile holds a box containing them. Rebalance the tiles to equal overlap.

**W3. "Box control" is a smoothed Voronoi, and two of its three parameters do nothing.** [Certain, demonstrated]
`pitch_control.control_surface` computes `logistic(k * (min_att_TTI - min_def_TTI))` with `TTI = reaction_time + distance / max_speed`. The constant reaction time cancels in the difference. Changing `reaction_time` from 0.0 to 2.0 changed the surface by at most 1e-15. `max_speed` and `sigma` collapse into a single length scale, sigma × v ≈ 2.25 m.
- Velocities are ignored, although `velocity.py` exists and after-kick tracks are available.
- Ball flight time is ignored, and only the nearest player of each team counts, unlike the integrated Spearman (2018) model.

At a corner, the ball reaches the box 1.5 to 2.5 s after the kick, so control computed from static positions at the kick does not say who controls the landing zone. `control_surface` also silently returns 0.5 everywhere when a team has no players, for example after a team-label error.
Fix: either rename the metric honestly ("space dominance at the kick") or implement time-to-intercept with velocities and a ball arrival time. Raise an error, or flag the set piece, when a team is empty.

**W4. Fisheye calibration is under-constrained and static.** [Likely]
`soccertrack_calibration.refit` fits 16 parameters (fx, fy, cx, cy, k1..k4 and 8 homography terms) to about 19 clicked marks by `least_squares`, with no prior or regularisation. Focal scale and the homography are partially degenerate, so there are many near-equal-residual solutions that extrapolate differently, worst at the goals. `marks_fit` then adds a thin-plate spline (`smoothing: 1000`) on the same 19 points, which hides the structure of the residuals.
- `cv2.fisheye.undistortPoints` is called without a validity-domain check, so points beyond the model's field of view map to garbage. `on_pitch` later drops some of them.
- Calibration is one fit per match from the mean of the clicks (`mark_means`). A camera knock or a change in the panorama stitch mid-match is not detected anywhere.

Fix: fix or prior-regularise cx, cy and the distortion toward the start camera. Report leave-one-out error per mark at fit time and refuse above a threshold. Add a per-set-piece drift check, for example line-mask residuals or the image positions of a few fixed marks.

**W5. Tracklet linking is motion-only, greedy and team-blind.** [Certain]
`tracklets.associate` links each tracklet end to a later start within `max_speed_mps * gap + radius_m`. With the after-kick settings (7 m/s, 2 s, 1.5 m) that reach is 15.5 m, which covers most of a crowded penalty box. Pairs are taken greedily by normalised distance, not by a global assignment.

Teams are then carried from the kick frame by a one-to-one IoU match ≥ 0.5 (`pilot_report.carry_teams`). One wrong link therefore moves a player to the other team for the rest of the window. The team is known at the kick and the kit embedding exists (`team_feature`), but neither is used in linking.
Fix: forbid cross-team links. Add a kit-embedding cost. Solve the links as one assignment (Hungarian or min-cost flow) instead of greedily.

**W6. HSV team clustering is mathematically wrong for some kits.** [Certain] Its impact is limited because the analyst corrects it.
`team.jersey_hsv` averages OpenCV HSV and `fit_global_kmeans` clusters it with Euclidean distance.
- Hue is circular (0 to 179), so a red kit whose pixels straddle the wrap averages to about 90 (cyan).
- White and black kits have undefined hue at low saturation.
- The product crop has no grass mask (`team_embedding`'s colour histogram has one, but the product does not use it).
- Goalkeepers are merged into the player class (`class_map: {0: 0, 1: 0, ...}`) before the k=2 fit.

The learned kit CNN (`team_feature.TeamFeatureNet`, SupCon, trained from scratch) is the better asset, but it is trained on nine SoccerTrack matches from one camera type.

**W7. Silent staleness in the detection cache.** [Certain]
`_pilot_after_kick` caches boxes as `out_dir/after_kick/{half}_{set_piece}.parquet`, keyed only by name. If the weights, tile layout, threshold or video change while `out_dir` stays the same, stale boxes are reused without warning.
Fix: key the cache by a hash of the weights sha256, tile config, threshold and video file hash.

**W8. Time-base assumptions.** [Likely]
`soccertrack.iter_frames` decodes sequentially from frame 1, which is frame-accurate. But `read_kicks` assumes constant frame rate. Variable-frame-rate exports from phones and some auto-cameras will misplace kicks without any error.
Fix: probe for VFR and refuse, or transcode to CFR on ingest.

**W9. Foot point.** [Likely, minor]
Feet are the bottom centre of the axis-aligned box. In a fisheye panorama, players near the image edges lean, so the bias grows toward the corners, which is where corners are taken. RF-DETR Keypoint (Apache 2.0, already adapted in `touch/pose_rfdetr.py`) could give ankle points.

**W10. Throughput.** [Certain]
Inference runs per tile, per frame, serially, without batching. The after-kick step is 75 frames × 5 tiles = 375 forward passes per set piece. Each pass over a half decodes from frame 1. This is acceptable for offline pilots, but it sets the cost per match for SaaS margins. Batch the tiles, use a GPU, and seek to keyframes.

### 1.3 Commercial IP and dependency hygiene

#### Critical

**C1. AGPL in the product process.** [Certain]
- `pyproject.toml` `[project] dependencies` includes `ultralytics==8.3.107`, which also brings `ultralytics-thop`. Both are AGPL-3.0.
- `bfcv/detection.py` imports `ultralytics` and `ultralytics.trackers.byte_tracker.BYTETracker` at module level, and patches `ultralytics.utils.torch_utils`. That patch is a modification.
- `bfcv/cli.py` imports from `bfcv.detection` at module level (`UltralyticsDetector`, `load_yolo`, `pin_ultralytics_threads` and others). An AST import closure of `bfcv.cli` contains 76 modules, including `bfcv.detection`. So `bfcv run pilot_118578_club` executes inside a process that has loaded AGPL code.
- The product modules themselves are clean. The closures of `pilot_report`, `team_review`, `soccertrack_positions`, `soccertrack_calibration`, `team_feature`, `training`, `detection_rfdetr` and `tracking` do not reach `bfcv.detection`. The leak is entirely the CLI.

Ultralytics' licensing page states that an Enterprise licence is needed for any commercial product or service unless the whole project is open-sourced (ultralytics.com/licensing). Whether importing an unmodified AGPL library creates a derivative work is legally debated, and here the library is also patched. The practical risk is due diligence: an investor, acquirer or club procurement team will find `ultralytics` in the lock file and stop.

Fix:
1. Move `ultralytics` to a `research` dependency group.
2. Split the entry points into `bfcv` (product run kinds only) and `bfcv-research`.
3. Lazy-import `bfcv.detection` only inside research functions.
4. Add a CI test that `import bfcv.cli` leaves `ultralytics` out of `sys.modules`.
5. Add an `import-linter` contract that product modules cannot import `bfcv.touch`, `bfcv.lines`, `bfcv.pipeline`, `bfcv.detection` or `bfcv.calibration`.

**C2. The research tree ships with the product.** [Certain]
The CLI closure loads all of `bfcv.touch` (32 modules), `bfcv.lines` and the SoccerNet pipeline. Among them:
- `calibration.calibrate`: a subprocess into an external TVCalib checkout. TVCalib's licence was not found: UNVERIFIED.
- `lines.segmenter.load_checkpoint(trusted_pickle=True)`, which loads TVCalib's `train_59.pt` with full unpickling, a code-execution surface even with sha256 pinning.
- `touch/pose.py`: `rtmlib.download_checkpoint(cfg.model_url)` downloads at runtime.
- `touch/depth.py`: `from_pretrained` with network access.

These contradict the product's "downloads nothing" discipline. They are research paths, but nothing stops them from running in a product install.

**C3. Product parameters live in a research config.** [Certain] `thesis_baseline.yaml` names `Adit-jain/soccana` (YOLO, Ultralytics-trained) and is loaded by the product team stage. Twenty-four configs reference Soccana. The weights are not loaded on the product path, but the config dependency means the product's behaviour is defined in a research artefact. Move the crop and KMeans parameters into the product config.

#### High

**H1. The training extra is in the product group.** `rfdetr[train]==1.12.1` pulls in `roboflow`, `peft`, `pytorch-lightning`, `torch-hungarian`, `vernier`, `hotcoco`, `ultrafast-pycocotools`, `simplejpeg` and `pillow-avif-plugin` (from `uv.lock`). Inference needs none of them. I did not verify the licences of `torch-hungarian`, `vernier`, `hotcoco` or `ultrafast-pycocotools`: UNVERIFIED. Split the group into `rfdetr` (inference) and `train`.

**H2. Model licences in use.**

| Model | Where | Licence | Verdict |
|---|---|---|---|
| RF-DETR Medium (T2 starts from it) | product detector | Apache 2.0 | Clean for N/S/M/L sizes. XL/2XL and Atto/Femto/Pico are under the Platform Model License 1.0, so never move to those sizes without a licence decision |
| RF-DETR Keypoint Preview | `touch/pose_rfdetr.py` | Apache 2.0 per Roboflow | Clean |
| `trackers` ByteTrack | product tracker | Apache 2.0 | Clean |
| DINOv2-small, SigLIP-base | `team_embedding.py` | Apache 2.0 | Clean. Do not drift to DINOv3, which uses its own custom licence |
| Own kit CNN | `team_feature.py` | own weights, SoccerTrack v2 CC BY 4.0 | Clean, apart from the SoccerTrack v2 players' consent scope |
| Own line segmenter | `lines/` | own weights on synthetic renders, ImageNet ResNet101 backbone | Backbone UNVERIFIED (ImageNet terms are non-commercial research). Training from scratch on renders, or from a permissive backbone, removes this |
| Soccana YOLO, TVCalib segmenter, MediaPipe pose, RTMPose, Depth Anything V2 Small | research only | AGPL / UNVERIFIED / Apache / Apache / Apache | Keep out of the product distribution |

**H3. Bundled native code.** PyAV (`av`, via `supervision`) and `opencv-python` wheels bundle FFmpeg under the LGPL. This is fine with dynamic linking, but the product must ship the notices. Headless Chrome for the PDF (`render/pdf.py`) should be Chromium (BSD) on servers.

#### Legacy and dead code that carries risk

- **Default run kind.** `_run` parses any config without a known key as the research `PipelineConfig`. Make "unknown kind" an error.
- **Dataset builders without a source check.** `dataset.py`, `pseudo_labels.py` and `eval/detector_round.py` build datasets from SoccerNet frames. `training.py` refuses an unpinned dataset checksum, which is good, but it does not check the licence of the dataset's source. Add a `source_licence` field to the dataset manifest and refuse anything that is not on an allowlist.
- **No SBOM and no licence gate.** Add CycloneDX SBOM generation and a licence allowlist check in CI on the product lock.

---

## PART 2: Stress test of the proposed broadcast pipeline

### Cross-cutting gap: per-frame pitch calibration

The proposal has no stage that maps broadcast pixels to pitch metres, and every metric-valid output depends on one. The product's calibration (`FisheyeCalibration`, `marks_fit`) assumes one fixed camera for the whole match. Broadcast needs a homography per frame (pinhole with radial distortion, focal length changing with zoom), recovered from pitch lines or keypoints, propagated between keyframes by camera motion, and rejected when it is unreliable. The research line did this with TVCalib through a subprocess (`calibration.py`), which cannot be used in the product (C2). This is the largest single piece of new work.

### Stage 1: Shot filtering (">66% grass, small boxes")

**Failure modes:**
- At corners the main camera zooms toward the box, and stands, players and advertising boards fill the frame. Grass share falls below 66% and boxes get larger, exactly on the frames OpticalPitch needs.
- Replays reuse the main camera angle in slow motion, so they pass both thresholds and duplicate events.
- Worn, snowy or artificial pitches, hard sun and shadow splits, and floodlit evenings shift grass hue.
- Per-frame thresholds flicker. The decision has to be per shot, with temporal smoothing.

**Better:** segment shots first, then classify each shot as main camera, close-up, behind the goal or replay. Detect replays from broadcaster wipe transitions, slow-motion statistics (optical-flow magnitude per frame versus frame rate) and near-duplicate content matching against earlier live frames.

**Commercial-safe stack:** own histogram cut detector (exists). For the view classifier, SigLIP or DINOv2 embeddings (Apache 2.0) plus logistic regression on a few hundred own-labelled shots, or a small CNN trained from scratch. TransNetV2's weights licence was not verified: UNVERIFIED.

**Reuse:** `shots.py` almost directly. `cut_scores`, `find_cuts`, `green_share`, `is_main_camera` and `detect_shots` already make shot-level decisions with green share, median box height and box count, with boxes passed in through a callback and no detector import. Add a `ShotClassifier` protocol beside it.

### Stage 2: Dual detection (players; ball at about 9 px)

**Failure modes:**
- A 9 px ball in a wide 1080p frame is indistinguishable in a single frame from heads, socks, the penalty spot, white advertising and floodlight glare.
- Motion blur turns it into a streak, and in a crowd it is occluded.
- A ball in the air leaves the ground plane, so projecting it with a ground homography gives wrong metres.
- The repo's own experience on the fixed camera (ball found in about half the frames) shows that single-frame detection is not enough even without camera motion.

**Better:**
- Players: RF-DETR S or M (Apache 2.0) fine-tuned on own broadcast labels at 1280 px or more.
- Ball: a heatmap model with three stacked frames, such as the WASB architecture (BMVC 2023; code MIT). The published weights' training data must be checked, so train own weights.
- Run the ball model on a region of interest predicted by the ball track instead of tiling the whole frame.
- Link and smooth offline. Flag in-air segments (an image-space parabola that is inconsistent with the ground homography) instead of projecting them.
- For set pieces, the ball starts at rest at a known spot (corner arc or free-kick position), which removes most of the difficulty for the windows the product needs.

**Reuse:**
- `touch/ball_track.py`: Singer-model Kalman tracklets, a global DP chain and RTS smoothing in pixels, own code. This is the right offline backbone.
- `ball.GatedBallLocator`, with its pitch-margin and corner-radius gates.
- `tiling.TiledDetector`, after the W2 fix.

### Stage 3: Tracking with camera motion compensation

**Failure modes:**
- CMC gives image-to-image motion only, not pitch metres. Without per-frame calibration, tracks cannot be measured.
- `touch/camera_motion.LkCameraMotion` tracks corners over the whole frame. Static overlays (scoreboard, broadcaster logo) contribute zero-motion inliers that bias slow pans toward "no motion", and players dominate the features in zoomed shots. There is no mask for either.
- Fast pans move boxes by more than their width per frame, so ByteTrack's IoU gate fails.
- Cuts end every track, and identities do not survive a cut. Per-player match stats are impossible without re-identification or jersey numbers.

**Better:**
- Mask overlays (a static-pixel map learned per broadcast) and player boxes before LK.
- Use CMC to propagate the calibration between keyframes, not as the calibration itself.
- Track in pitch metres after projection, where a constant-velocity model is physically meaningful.
- Use BoT-SORT with CMC from `trackers` (Apache 2.0).

**Re-ID:** commercially clean person re-ID weights are scarce. Common benchmarks such as MOT17 and Market-1501 carry non-commercial or withdrawn terms. The default BoT-SORT ReID encoder in `trackers` is trained on MOT17. Verify before use; treat as UNVERIFIED and assume not clean. Use the own kit CNN with a team constraint and pitch-space motion instead. Jersey-number recognition is valuable but needs own training data.

**Reuse:**
- `touch/camera_motion.py` (`LkCameraMotion`, `carry_homography`, `join_motion`, `FrameMotion`), extended with masks.
- `tracking.ByteTrackTracker` as the adapter pattern: the same package offers OC-SORT and BoT-SORT.
- `tracklets.associate`, after the W5 fix.

### Stage 4: Team and role separation in HSV

**Failure modes:**
- Everything in W6, plus broadcast colour grading that differs across matches.
- Shadow lines across half the pitch.
- Similar kits, for example dark blue against black.
- Per-frame clustering swaps labels between frames. Clusters have to be anchored per match and voted per track.
- Referees and goalkeepers in a colour k-means either steal a cluster or get forced into a team.

**Better:**
- Track-level embeddings with SigLIP or DINOv2 (Apache 2.0), plus a grass-masked colour histogram, UMAP and k=2 per match.
- Referees as a detector class. Goalkeepers as embedding outliers combined with position.
- The analyst confirmation UI as QA.

**Reuse:**
- `team_embedding.EmbeddingKMeansTeamAssigner` already implements this, behind the `TeamAssigner` protocol the product does not use, following the roboflow/sports recipe without copying its code.
- `team_feature` (retrain on broadcast crops).
- `team_review.box_keepers`, `half_defender` and the review UI.

### Stage 5: Possession (within 45 px for 40 frames) and team stats

**Failure modes:**
- 45 px means about 0.5 m on the near touchline in a medium shot and 2 to 3 m on the far side of a wide shot, and it changes with every zoom. The threshold has no stable physical meaning.
- 40 frames is 1.6 s at 25 fps or 0.8 s at 50 fps. One-touch passes, headers and deflections (contacts under 0.3 s) never register.
- Dribbles that push the ball 1 to 2 m ahead break proximity.
- A ball in the air above a player counts as possession.
- The ball is often hidden by the body of the player who has it, so possession drops exactly when it is held.
- Off-camera time is unobserved, so team possession from one broadcast view is biased by the director's framing.

**Commercial risk:** automated team stats from broadcast will be compared with licensed event data that clubs already buy. Visible disagreements cost credibility, and this space is already served by established providers.

**Better:**
- Work in metres and seconds.
- Detect touches as change points in the ball trajectory, confirmed by a foot or head keypoint near the ball.
- Model possession as a hidden-state sequence (player in control / contested / loose / in flight) decoded with Viterbi, with hysteresis.
- Report observed-time coverage next to every aggregate.

**Reuse:**
- `touch/contact.py`: trajectory-change touch candidates with camera motion removed, plus a pose check at the ball.
- `touch/first_contact.py`, `touch/pass_reception.py` and `touch/pressure.py` derive set-piece events from touches.
- `velocity.py`.

### Input and training-data rights (the gating issue)

- **Club input.** Clubs rarely own broadcast rights; leagues and rights holders do. Footage a club receives through a video platform is governed by that platform's terms. Each customer contract needs a warranty that the club has the right to have the footage processed.
- **Training data.** Roboflow Universe lists many football keypoint and ball datasets as CC BY 4.0. That licence is granted by the uploader for the annotations. The uploader rarely holds the rights to the broadcast frames themselves.
- **SoccerNet.** Video access requires the SoccerNet NDA, and derived video may not be used commercially. SoccerNet-trained weights are excluded, as the brief says.
- **EU text-and-data-mining exception.** It may allow commercial training on lawfully accessed content where rights holders have not opted out. [Speculative] This is a question for the legal review, not an assumption to build on.
- **Clean routes:**
  1. Synthetic renders. `lines/render.py` already renders broadcast-like frames with exact line masks, own code.
  2. Footage licensed directly from a club or league for training.
  3. Own recordings (amateur and youth matches with consent).
  4. SoccerTrack v2 (CC BY 4.0) for players and teams, though it is not broadcast.

### Reuse versus rewrite summary

| Component | Broadcast verdict |
|---|---|
| `interfaces.Detector`, `Detections`, `Tracks`, `FrameMotion`, `Homographies` | Reuse as is |
| `interfaces.Calibrator` | Replace: needs `calibrate(image, frame_idx, prior)` per frame, not `homographies(clip_id)` |
| `detection_rfdetr.RFDetrDetector`, `resolve_weights` | Reuse; retrain weights on broadcast |
| `tiling.TiledDetector` | Reuse after the W2 fix; use for ball ROI only |
| `tracking.ByteTrackTracker` | Reuse the adapter; switch the inner tracker to BoT-SORT or OC-SORT; track in metres |
| `tracklets.associate` | Rewrite the linking (W5) |
| `soccertrack_calibration.refit` (least-squares camera fit) | Reuse the pattern for a pinhole + k1 refinement on line points |
| `soccertrack_positions.FisheyeCalibration`, `marks_fit` | Keep for the fixed-camera product only |
| `calibration.py` (TVCalib) | Do not reuse: external, licence UNVERIFIED, SoccerNet-trained segmenter |
| `lines/render.py`, `lines/segmenter.py` (architecture), `lines/extract.py` | Reuse: own synthetic training path; retrain without the ImageNet backbone or with a permissive one |
| `shots.py` | Reuse directly; add a view classifier |
| `touch/camera_motion.py` | Reuse; add overlay and player masks |
| `touch/ball_track.py`, `ball.py` gates | Reuse as the offline ball backbone |
| `team_embedding.py`, `team_feature.py`, `team_review` UI | Reuse; retrain the kit CNN on broadcast crops |
| `pitch_control.py` | Rewrite the model (W3) |
| `touch/contact.py`, `first_contact.py`, `pass_reception.py`, `velocity.py` | Reuse the logic; port thresholds to metres and seconds |
| `cli.py` orchestration | Rewrite as library pipelines with a thin CLI |

---

## PART 3: Commercial-grade broadcast architecture and roadmap

### 3.1 Strategic scope (ranked)

1. **Recommended: broadcast set-piece windows only.** Same report, new camera type. Set pieces start from a dead ball at a known spot, last about 10 s, and are usually filmed by the main camera at a moderate zoom. That removes most of the ball problem, needs no cross-cut re-ID, and keeps the product's differentiation.
2. **Possible later: broadcast tracking for open play in short windows** (pressing, rest defence). Higher value, much higher risk, and competes with established broadcast-tracking vendors.
3. **Not recommended: full-match possession and team stats from broadcast (Stage 5 as proposed).** These are commoditised, will be compared with event data the club already licenses, and are the most fragile output of the pipeline.

### 3.2 Target architecture

```
src/opticalpitch/                # product package; cannot import bfcv research modules (import-linter)
  ingest/      video probe (refuse VFR or transcode), decode with keyframe seek, content hashes
  shots/       ShotSegmenter (from bfcv.shots), ViewClassifier (main | close | behind_goal | replay)
  calib/       FrameCalibrator protocol
               FixedFisheyeCalibrator   (current product: marks_fit, regularised, drift check)
               BroadcastCalibrator      (keypoints + lines -> H per keyframe, CMC propagation, verification)
  detect/      RFDetrDetector (players, referees), BallHeatmapDetector (3-frame input, ROI mode)
  track/       PitchSpaceTracker (BoT-SORT/OC-SORT adapter, motion model in metres), TrackletLinker
  teams/       EmbeddingTeamAssigner (SigLIP/DINOv2 + kit CNN), GoalkeeperRule, review UI
  ball/        BallChain (DP chain + RTS from touch/ball_track), in-air segment flag
  events/      TouchDetector (trajectory change + keypoint check), SetPieceEvents (first contact, reception)
  metrics/     SpaceControl (velocity-aware TTI, ball arrival time), BoxShape
  report/      bfcv.render moved here
  pipeline/    pure functions: SetPieceJob -> SetPieceResult; no CLI, no REPO_ROOT
  cli.py       thin; workspace root from config/env, not the source tree
```

New contracts (code in English, shapes and units documented as in the repo's style):

```python
@dataclass(frozen=True)
class CameraState:
    """Image-to-pitch mapping of one frame.

    Attributes:
        frame_idx: 1-based frame index.
        image_to_pitch: (3, 3) float64, homogeneous undistorted pixels -> pitch metres.
        distortion_k1: radial distortion of the pinhole model, 0 for none.
        reproj_err_px: median line/keypoint reprojection error in pixels.
        source: "keypoints" (solved on this frame), "propagated" (CMC from a keyframe)
            or "fixed" (fixed camera).
        valid: False when verification failed; downstream metres must not be used.
    """
    frame_idx: int
    image_to_pitch: NDArray[np.float64]
    distortion_k1: float
    reproj_err_px: float
    source: Literal["keypoints", "propagated", "fixed"]
    valid: bool


class FrameCalibrator(Protocol):
    def calibrate(
        self, image: Image, frame_idx: int, prior: CameraState | None
    ) -> CameraState: ...


class ShotClassifier(Protocol):
    def classify(self, frames: Sequence[Image]) -> Literal["main", "close", "behind_goal", "replay"]: ...
```

Every cache is keyed by a content hash: model sha256, config hash and video hash.

### 3.3 Algorithmic upgrades by stage

| Stage | Upgrade |
|---|---|
| 1 Shots | Histogram cuts (existing) → per-shot view classifier on embeddings (Apache) trained on own labels → replay detection by slow-motion statistics plus near-duplicate matching to earlier live frames. Decide per shot with temporal smoothing; no per-frame grass threshold |
| Calibration | Keypoint and line segmentation model trained on `lines/render.py` synthetic frames plus a small own-labelled real set with cleared rights → DLT/RANSAC homography from keypoints → least-squares refinement of focal, rotation, position and k1 on line points (the `refit` pattern) → verification by reprojection error and line-mask IoU, rejecting frames above a threshold → CMC propagation between verified keyframes, with re-solve on drift |
| 2 Players | RF-DETR S/M fine-tuned on broadcast labels at 1280 px; referees as their own class; goalkeepers merged as now |
| 2 Ball | 3-frame heatmap model (WASB-style architecture, own weights), run on a region of interest from the predicted track; initialise at the dead-ball spot for set pieces; offline DP chain plus RTS (`touch/ball_track`); in-air segments flagged, never projected |
| 3 Tracking | Mask overlays and players before LK; project boxes to metres; BoT-SORT/OC-SORT with a constant-velocity model in metres; offline linking with team constraint plus kit-embedding cost plus global assignment; no identity across cuts (set-piece windows do not need it) |
| 4 Teams | Track-level SigLIP/DINOv2 embeddings plus a grass-masked Lab histogram, UMAP, k=2 per match; kit CNN retrained on broadcast crops; goalkeepers by outlier score plus position; analyst confirmation as QA with timed review |
| 5 Events | Touches as trajectory-change points (`touch/contact`) with a foot or head keypoint within a radius in metres; first contact and reception (`first_contact`, `pass_reception`); possession, if needed, as a Viterbi-decoded state sequence with hysteresis in metres and seconds; observed-time coverage reported with every aggregate |
| Metrics | Space control with velocities from tracks (`velocity.py`), ball arrival time to each grid cell, and a time-integrated model; rename until then |

### 3.4 Phased plan

Effort is in focused hours, with a rough calendar at about 8 hours per week. [Speculative estimates; the ball and calibration phases carry the widest spread.]

**Phase 0. Licence firewall and packaging (15 to 25 h, 2 to 3 weeks).** This comes before any pilot that involves money.
1. Move `ultralytics` and the research groups out of the core dependencies. Split the entry points. Lazy-import research modules.
2. Add CI checks: `import bfcv.cli` without `ultralytics` in `sys.modules`; an import-linter contract; CycloneDX SBOM; a licence allowlist on the product lock.
3. Install the `rfdetr` inference group in CI and run one real-model smoke test on a tiny CC BY frame.
4. Remove `REPO_ROOT`: use a workspace root from config or environment. Resolve CUDA torch on Linux.
5. Move the product team parameters out of `thesis_baseline.yaml`. Make an unknown run kind an error. Key caches by content hash.

Gate: `uv pip compile` of the product group has no AGPL/GPL package; CI is green with the real detector.

**Phase 1. Fixed-camera correctness (25 to 40 h, 3 to 5 weeks).** This improves the current product and builds the pieces broadcast needs.
1. Kick-frame refinement in `bfcv teams` (W1).
2. Tile seam merge by IoS and balanced tiles (W2).
3. Team-constrained, appearance-aware, globally assigned tracklet linking (W5).
4. Velocity-aware space control with ball arrival time, or the rename (W3).
5. Regularised calibration with leave-one-out refusal and a drift check (W4).
6. Move the product orchestration from `cli.py` into `pipeline/` functions with unit tests.

Gate: the existing scorecard on val 118578. No metric gets worse beyond noise, and at least one of S2 (positions) or S4 (ids per player) improves.

**Phase 2. Broadcast calibration (60 to 100 h, 2 to 3 months).**
1. A rights-cleared evaluation set first: 200 to 400 broadcast frames with manually clicked pitch keypoints, from footage OpticalPitch is licensed to use.
2. Keypoint and line model trained on synthetic renders, then fine-tuned on the cleared real set.
3. Homography solve and refinement, verification, and CMC propagation with masks.

Gate: on held-out cleared frames, a median projected-position error of a few metres for players inside the attacked third (set the exact target before measuring), and a share of frames that are valid. If the gate fails, stop: everything downstream depends on it.

**Phase 3. Broadcast players, tracks and teams in set-piece windows (60 to 80 h, 2 months).**
1. Shot segmentation and view classifier.
2. RF-DETR fine-tune on cleared broadcast labels.
3. Pitch-space tracker and linker.
4. Embedding teams with the review UI.

Gate: on cleared windows, purity of team labels and ids per player, measured against own labels, comparable to the fixed-camera scorecard.

**Phase 4. Broadcast ball and set-piece events (80 to 120 h, 2 to 4 months).**
1. 3-frame heatmap ball model with a region of interest and a dead-ball start.
2. DP chain plus RTS.
3. First contact and reception events in metres.

Gate: first-contact team and location agree with manual labels on cleared set pieces at a threshold set before measuring.

**Not planned: full-match possession and team stats** (see 3.1).

Total for broadcast set pieces: about 240 to 365 hours after Phase 0, which is 7 to 11 months at 8 hours per week. The ball and calibration phases decide whether the extension is viable. Run Phase 2's gate before committing to Phase 3.

---

## Appendix: verification scripts

1. **Reaction time has no effect** (run with `src` on the path):
   `control_surface(att, def, PitchGrid.build(60, 40), cfg)` with `reaction_time=0.0` against `2.0`, everything else equal, on 10 random players per side: max abs difference `9.99e-16`.
2. **Tile layout at 4096 × 1080:** `tile_origins(4096, 1080, 1080, 0.12)` gives x starts `[0, 950, 1900, 2850, 3016]` and overlaps `[130, 130, 130, 914]` px.
3. **Seam duplicate:** `TiledDetector(fake, TileConfig(1080, 0.12, 0.7))`, where the fake inner detector returns a player box clipped to each tile with a score proportional to its visible fraction. One player at x 1050 to 1110 px gives 2 boxes: `[1050, 400, 1110, 560]` at 0.90 and `[1050, 400, 1080, 560]` at 0.45.
4. **Import closure:** AST walk of module-level `bfcv` imports from `bfcv.cli` gives 76 modules, including `bfcv.detection` and all of `bfcv.touch`. Same walk from the product modules: no path to `bfcv.detection`, `bfcv.pipeline` or `bfcv.touch`.

## Sources (external)

- Ultralytics licensing: https://www.ultralytics.com/licensing
- RF-DETR model licences: https://roboflow.com/model-licenses/rf-detr and https://roboflow.com/licensing
- Roboflow Trackers licence: https://trackers.roboflow.com/latest/learn/about/
- WASB (BMVC 2023), MIT: https://github.com/nttcom/WASB-SBDT
- DINOv3 licence: https://ai.meta.com/resources/models-and-libraries/dinov3-license
- SoccerNet NDA terms as applied to derived video: https://huggingface.co/datasets/SimulaMet/SoccerChat
