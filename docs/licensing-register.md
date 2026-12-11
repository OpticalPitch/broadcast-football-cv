# Licence register

The detailed record of third-party licences: models and weights (Table 1), code
dependencies (Table 2), data and footage (Table 3), pose training data and candidates
(Tables 4 and 5), and what was trained or tuned on SoccerNet. The footage and weights
registry (`bfcv.registry`) cites these tables as permission evidence. Written as the
licensing audit of 2026-11-03 and kept up during the set-piece product; moved here from
`docs/archive/licensing.md` on 2026-12-11. The operating model since the research-first
decision is `docs/licensing.md`, which takes precedence where the two differ. Its verdicts
on the product path describe that time.

Audit date: 2026-11-03. Read-only: nothing was installed, downloaded or changed to produce it. Not legal advice; a lawyer reads the final picture before the first contract (see L1 in `docs/archive/plans/project1-pitch-control-plan.md`, which also holds the options per blocker).

## Scope

Three environments, each read from its installed package metadata (`importlib.metadata`) and its source tree:

| Environment | Path | What it is |
|---|---|---|
| bfcv | this repo, `.venv` (from `uv.lock`) | the current pipeline, Project 1 and 2, demo |
| thesis | `soccernet-setpiece-vision` @ `v1.0-thesis` (path in `CLAUDE.local.md`), `.venv` | frozen MSc thesis repo, read-only reference |
| TVCalib | `$TVCALIB_DIR`, `.venv`, with the `sn_segmentation` submodule | external checkout both repos call as a subprocess for live calibration |

Models are the ones referenced by `configs/`, by the thesis scripts, by TVCalib, and the ones found in the local model caches (`~/.cache/huggingface/hub`, `~/.cache/torch/hub`, `~/.cache/rtmlib`).

## Scenarios and verdicts

- **(a) Closed SaaS distribution:** customers use a proprietary hosted service over the network (upload footage, get results in an app or API). Code stays on our servers. AGPL section 13 applies to this; GPL and LGPL do not, as nothing is conveyed. Where shipping the software to a customer (on-prem install) changes the answer, the note says so.
- **(b) Paid analysis services run in-house:** only our machines run the code; customers receive reports, tables or annotated video.

Verdicts: **Blocks**, **No** (with the obligation that remains, if any), **UNVERIFIED** (could not be confirmed from a primary source in this audit; the reason is given).

## Summary

| | (a) closed SaaS | (b) in-house services |
|---|---|---|
| Ultralytics code and every YOLO weight file (Soccana, YOLO11) | Blocks | Blocks per Ultralytics' published terms; AGPL text alone UNVERIFIED |
| Soccana weights | Blocks | Blocks |
| TVCalib segmenter `train_59.pt` and `sn_segmentation` code | Blocks | Blocks |
| Touch trees, attribution model (trained on SoccerNet labels) | Blocks | Blocks |
| SoccerNet video and everything derived from it | Blocks | Blocks |
| RTMPose Body7 weights | Blocks (MPII forbids commercial use; Table 4, 2026-11-23) | Blocks (same) |
| ImageNet backbone inside `train_59.pt` | UNVERIFIED | UNVERIFIED |
| Everything else on the product path (torch, OpenCV, scikit-learn, NumPy stack, transformers, DINOv2, TVCalib optimiser, own code) | No (notices) | No |
| COCO pretraining under Apache-licensed weights: RF-DETR Medium COCO, T2 fine-tuned from it, RF-DETR Keypoint Preview | Accepted residual risk (owner, 2026-12-01) | Accepted residual risk (owner, 2026-12-01) |
| SoccerTrack v2 players' consent scope (the dataset itself is CC BY 4.0) | Accepted residual risk (owner, 2026-12-01); panorama video showing players stays off the website and out of public posts; the demo page and pilot reports sent to clubs may show it (owner, 2026-12-01, B8) | same |

**Owner decision, 2026-12-01: two UNVERIFIED points accepted as residual risk.** The COCO images under Apache-licensed weights belong to their photographers (Table 3), and the SoccerTrack v2 authors do not state what their players consented to. Industry practice uses COCO-pretrained Apache models commercially; the owner chose to accept both points for the product path ("Accept as residual risk"): free pilots may use them, a legal review comes before the first paid contract, and panorama video showing players stays out of anything public. The rows below keep their UNVERIFIED readings as the record of what could not be confirmed.

`supervision` was not installed in any of the three environments at the audit. Since 2026-11-16 it comes with the optional dependency group `rfdetr` of bfcv (Table 2); the core environment still has none of that group.

## Table 1: models and weights

| Model | Where used | Licence | Training data | (a) closed SaaS | (b) in-house | Source |
|---|---|---|---|---|---|---|
| Soccana `Model/weights/best.pt` @ `305936007fe7` (YOLO11n fine-tune) | bfcv `thesis_baseline` and every pipeline config, thesis `run_optimized_pipeline.py`; product path, player and ball detector | none declared on the model card or in the API `cardData`; as an Ultralytics-trained model, AGPL-3.0 per Ultralytics | dataset `Adit-jain/Soccana_player_ball_detection_v1` (no licence declared): "SoccerNet dataset, video game renders, and publicly available match footage", raw images from eight Roboflow Universe datasets (their licences UNVERIFIED) | **Blocks**: no licence, AGPL base, SoccerNet in training | **Blocks**: same | [model card](https://huggingface.co/Adit-jain/soccana), [dataset card](https://huggingface.co/datasets/Adit-jain/Soccana_player_ball_detection_v1) |
| YOLO11 base weights (inside Soccana via fine-tuning) | indirect | AGPL-3.0 | COCO | **Blocks** without Enterprise licence | **Blocks** per Ultralytics' terms (internal use listed as Enterprise); AGPL text alone UNVERIFIED | [ultralytics.com/license](https://www.ultralytics.com/license) |
| TVCalib segmenter `data/segment_localization/train_59.pt` (DeepLabV3-ResNet101) | TVCalib `run_inference.py`, called by bfcv `calibration.calibrate` (H1, A5, NC) and by the thesis `run_tvcalib_batch.py`; product path, calibration | none (submodule `jtheiner/sn-calibration-segmentation` has no LICENSE; neither has its upstream `SoccerNet/sn-calibration`) | SoccerNet-Calibration; backbone initialised from torchvision ResNet101 ImageNet1K_V1 (`src/segmentation/README.md`) | **Blocks** | **Blocks** | [jtheiner/sn-calibration-segmentation](https://github.com/jtheiner/sn-calibration-segmentation), [SoccerNet/sn-calibration](https://github.com/SoccerNet/sn-calibration) |
| torchvision ResNet101 IMAGENET1K_V1 (`resnet101-63fe2227.pth`, torch hub cache) | pretraining init of `train_59.pt`; also downloaded by `deeplabv3_resnet101()` at TVCalib inference before the checkpoint is loaded with `strict=False` | torchvision code BSD-3; weights carry no own licence statement here | ImageNet-1k | **UNVERIFIED**: whether ImageNet's non-commercial research terms bind weights trained on it was not checked | **UNVERIFIED**: same | `sn_segmentation/src/custom_extremities.py:225`, [torchvision](https://github.com/pytorch/vision) |
| RTMPose-m SimCC Body7 Halpe26 ONNX (`rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192`) | bfcv B2 to NC pose configs (`model_url`), via rtmlib; product path, touch features | no licence stated for the weights (rtmlib Apache-2.0, mmpose Apache-2.0 cover code only) | Body7: AI Challenger, COCO, CrowdPose, MPII, sub-JHMDB, Halpe, PoseTrack18 | **Blocks**: MPII, one of the seven, forbids commercial use; five others state no terms that could be read (Table 4, read 2026-11-23) | **Blocks**: same | [rtmlib](https://github.com/Tau-J/rtmlib), [mmpose RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose), [COCO terms](https://cocodataset.org/#termsofuse) |
| DINOv2 small `facebook/dinov2-small` @ `ed25f3a31f01` | bfcv A1, H1e, NC team configs; product path, team embedding | Apache-2.0 | LVD-142M (curated web images); terms of the images UNVERIFIED, residual risk only | **No** (Apache notice) | **No** | [HF API](https://huggingface.co/api/models/facebook/dinov2-small), [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) |
| SigLIP base `google/siglip-base-patch16-224` @ `7fd15f0689c7` | bfcv `a1_siglip_teams` only; not on product path | Apache-2.0 | WebLI (not public); not checked | **No** | **No** | [HF API](https://huggingface.co/api/models/google/siglip-base-patch16-224) |
| Depth Anything V2 Small `depth-anything/Depth-Anything-V2-Small-hf` | bfcv `b4_depth_*` only; not adopted, not on product path | Apache-2.0 (Small only; the larger variants were not checked in this audit, UNVERIFIED) | synthetic plus pseudo-labelled real images; not checked | **No** | **No** | [HF API](https://huggingface.co/api/models/depth-anything/Depth-Anything-V2-Small-hf) |
| RF-DETR SoccerNet `julianzu9612/RFDETR-Soccernet` | only in the local HF cache; referenced by no code or config in either repo | Apache-2.0 declared | SoccerNet-Tracking | **Blocks** (training data) | **Blocks** (training data) | [HF API](https://huggingface.co/api/models/julianzu9612/RFDETR-Soccernet) |
| RF-DETR Medium, COCO checkpoint `rf-detr-medium.pth` (`repo.roboflow.com/rfdetr/medium_coco/checkpoint_best_regular.pth`, md5 `7223f764a87b863f02eb8d52bf0ce2ee` as listed by rfdetr 1.12.1; added 2026-11-16, not downloaded yet) | bfcv `l1_rfdetr_medium` (L1 option (b), A6), behind `Detector`; start weights of the A6 fine-tune | Apache 2.0, stated by Roboflow for the Nano to Large detection checkpoints ("commercially usable", closed-source and self-hosted included). Atto, Femto, Pico, XL and 2XL are under PML 1.0 and not used | COCO. Backbone DINOv2. Whether Objects365 is in the pretraining of the released detection checkpoints is not stated on the pages read; the paper pretrains its ablation and segmentation models on Objects365 | **UNVERIFIED**: the licence is clear; the training data is not confirmed (COCO images under each photographer's terms, the residual risk of L1; Objects365 neither confirmed nor excluded) | **UNVERIFIED**: same | [roboflow/rf-detr](https://github.com/roboflow/rf-detr), [docs](https://rfdetr.roboflow.com/latest/), [paper](https://arxiv.org/abs/2511.09554) |
| RF-DETR Medium fine-tuned on the Wyscout event clips (`weights/a6/a6_train_rfdetr_medium/` at 576 px and `weights/a6/a6_train_rfdetr_medium_1120/` at 1120 px, both trained 2026-11-22 on the same data; the 1120 px `checkpoint_best_total.pth` is S2, sha256 `b2cac9dd…`; row added 2026-11-16) | A6: system S2 of round R2; the candidate for the product detector | code and start weights Apache 2.0; the fine-tuned weights are own work with no licence of their own | Wyscout event clips, 12 matches (Table 3, owner decision 2026-11-16), and in train the free full-match streams of 19 channels (Table 3, second owner decision of 2026-11-16), on top of the start checkpoint's data (row above). Labels: train split Soccana pseudo-labels without manual correction (owner decision 2026-11-20, A6 PR 8; built 2026-11-21): Soccana's boxes from a score threshold up; RF-DETR Medium with the COCO weights (row above) settles Soccana's uncertain person boxes (box rule, owner decision 2026-11-21): it makes some of them labels, leaves others out and drops the frame where it is unsure, so the COCO model chooses boxes and frames, but every box's coordinates are Soccana's; 54 train frames hand-corrected as an audit that scores the labels and trains nothing; valid and test own corrections of Soccana pre-labels | **UNVERIFIED**: training data per Table 3 (Wyscout's terms and the competitions' rights not read) and per the start checkpoint | **UNVERIFIED**: same | A6 and L1 in the Project 1 plan |
| RF-DETR Medium fine-tuned on SoccerTrack v2 (`weights/st2/st2_train_rfdetr_medium/`, trained 2026-11-27 to 28 at 1120 px on 1080 px tiles; `checkpoint_best_total.pth` sha256 `9f6bd180…`, copied as `st2_train_rfdetr_medium.pth`; row added 2026-11-28) | A5, SoccerTrack v2 step 5: T2 of round R3 (met 2026-11-28); the product path's detector candidate | code and start weights Apache 2.0; the fine-tuned weights are own work with no licence of their own | SoccerTrack v2 (Table 3; CC BY 4.0, players' consent scope UNVERIFIED), 500 frames of the seven train matches, on top of the start checkpoint's data (COCO row above). Labels: the dataset's MOT boxes with GSR roles for players and goalkeepers, referees and the ball corrected or drawn by the owner in CVAT from seeds of the COCO checkpoint (owner decision 2026-11-27, labelling plan) and of the dataset's ball positions. Nothing from SoccerNet, Soccana, Wyscout or the streams | **UNVERIFIED**: through the start checkpoint's COCO data, and SoccerTrack v2's consent scope (Table 3); CC BY 4.0 itself allows commercial use with attribution | **UNVERIFIED**: same | A5 step 5 in the Project 1 plan; `docs/archive/plans/labelling-plan-soccertrack.md` |
| Step 8 team feature, own CNN trained from scratch on SoccerTrack v2 (`weights/teams/st2_team_feature.pt`, card `st2_team_feature.json` with its sha256; config `st2_team_feature`; row added 2026-11-29, before training) | A5, SoccerTrack v2 step 8: the learned team feature of the panorama chain's team stage; product path candidate | own code and own weights (torch, BSD-3), no pretrained weights, no licence of their own | SoccerTrack v2 only (Table 3; CC BY 4.0, players' consent scope UNVERIFIED): the labelled frames of the seven train matches, MOT boxes with GSR's roles and sides, and the referees the owner drew in CVAT on 500 of those frames. Nothing from SoccerNet, Soccana, Wyscout, the streams or any pretraining set | **UNVERIFIED**: SoccerTrack v2's consent scope (Table 3) only; CC BY 4.0 itself allows commercial use with attribution | **UNVERIFIED**: same | `docs/archive/plans/soccertrack-v2-plan.md`, step 8 |
| MediaPipe Pose Landmarker heavy (BlazePose GHUM 3D) `weights/mediapipe/pose_landmarker_heavy.task`, sha256 `64437af8…` (added 2026-11-24, downloaded by hand from `storage.googleapis.com/mediapipe-models`, bucket version 1) | bfcv `nb_mppose_pose_*` (L1 pose round 2), behind `PoseEstimator`; candidate for the product pose | Apache 2.0 (model card) | Google's own consented smartphone images; details in Table 5 | **No** (Apache notice) | **No** | Table 5 |
| RF-DETR Keypoint Preview `rf-detr-keypoint-preview-xlarge.pth`, sha256 `2b70ddf5…`, md5 `6de51194…` as rfdetr 1.12.1 lists it (added 2026-11-24, downloaded by hand from `repo.roboflow.com`) | bfcv `nb_rfkp_pose_*` (L1 pose round 2), behind `PoseEstimator`; candidate for the product pose | Apache 2.0 for code and weights (Roboflow) | COCO Keypoints; pretraining of the checkpoint not stated; details in Table 5 | **UNVERIFIED**: COCO image risk, pretraining not stated | **UNVERIFIED**: same | Table 5 |
| SAM 2.1 Hiera Tiny `facebook/sam2.1-hiera-tiny` (`model.safetensors` sha256 `48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7`, downloaded by hand 2026-12-01 to `weights/sam2/`; row added 2026-12-01) | roadmap B3 prototype only (scratch script, not in the repo); not adopted | Apache-2.0 (HF model card metadata); code in `transformers` (Apache-2.0) | SA-1B and SA-V (SA-V CC BY 4.0; the terms of SA-1B for weights trained on it not read, **UNVERIFIED**) | **No** (Apache notice) as an offline teacher; training data UNVERIFIED | **No**; same | [HF](https://huggingface.co/facebook/sam2.1-hiera-tiny) |
| Touch frame classifier (scikit-learn `HistGradientBoostingClassifier`, `bfcv/touch/classifier.py`) and attribution model (`bfcv/touch/attribution.py`) | bfcv `b5_*`, `nb_*`, `nc_*`, `app_*`; product path | own code; fit at run time out of fold, and since E1 task 3 (2026-11-25) also fitted on all 33 clips and saved under `weights/touch/` (`e1_fit_touch`, `e1_fit_attr`) | hand labels in `data/labels/` on SoccerNet GSR frames | **Blocks** as trained; retrain on owned footage | **Blocks** as trained | local code |
| Conv1d temporal touch model (`bfcv/touch/temporal.py`, torch) | bfcv `b5_touch_*_temporal`; not adopted | own code; not persisted | same labels | **Blocks** as trained | **Blocks** as trained | local code |

Not counted: `distilbert-base-uncased-finetuned-sst-2-english` sits in the HF cache but nothing in either repo references it.

## Table 2: code dependencies that matter

Versions are the installed ones (bfcv / thesis / TVCalib, a dash where absent). The full transitive list is in the appendix.

| Package | Versions | Licence | (a) closed SaaS | (b) in-house | Note |
|---|---|---|---|---|---|
| ultralytics | 8.3.107 / 8.3.107 / - | AGPL-3.0 | **Blocks** without Enterprise licence | **Blocks** per Ultralytics' terms; **UNVERIFIED** under the AGPL text alone | Ultralytics lists SaaS, APIs, internal business tools and R&D as needing Enterprise, and says trained models fall under AGPL ([licence page](https://www.ultralytics.com/license)). The AGPL text itself only obliges on conveying or on remote interaction with a modified version; bfcv does not modify the package (it wraps `torch.load` at call time in `bfcv/detection.py`). Swappable behind `Detector` and `Tracker`. |
| ultralytics-thop | 2.0.19 / 2.0.19 / - | AGPL-3.0 | **Blocks** | as ultralytics | transitive of ultralytics; goes when ultralytics goes |
| TVCalib (`tvcalib/`, `run_inference.py`) | external checkout | MIT (local `LICENSE`, Copyright 2022 MM4SPA) | **No** (MIT notice) | **No** | optimiser is reusable; [MM4SPA/tvcalib](https://github.com/MM4SPA/tvcalib) |
| sn_segmentation (TVCalib submodule code) | external checkout | none declared | **Blocks** | **Blocks** | no licence means all rights reserved; the code that runs `train_59.pt` |
| torch | 2.12.0 (all) | BSD-3-Clause | **No** | **No** | a Linux GPU deployment from PyPI also pulls NVIDIA CUDA wheels under NVIDIA's licence: not installed here, **UNVERIFIED** |
| torchvision | 0.27.0 (all) | BSD-3-Clause | **No** | **No** | pretrained weights see Table 1 |
| opencv-python, opencv-python-headless | 4.13.0.92 (all; headless only in TVCalib) | OpenCV Apache-2.0, packaging scripts MIT; wheels bundle FFmpeg LGPL-2.1, non-headless Linux wheels Qt 5 LGPL-3 | **No** for hosted SaaS; for an on-prem install, LGPL notices and replaceable libraries | **No** | [opencv/opencv-python](https://github.com/opencv/opencv-python) |
| scikit-learn | 1.8.0 / 1.8.0 / - | BSD-3-Clause | **No** | **No** | |
| numpy, scipy, pandas, pyarrow | pinned (bfcv `pyproject.toml`) | BSD-3 (numpy, scipy, pandas), Apache-2.0 (pyarrow) | **No** | **No** | |
| transformers, tokenizers, safetensors, huggingface-hub | 5.17.0, 0.23.2, 0.8.0, 1.17.0 (bfcv) | Apache-2.0 | **No** | **No** | huggingface-hub also in thesis (Soccana download) and TVCalib |
| rtmlib | 0.0.16 / - / - | Apache-2.0 | **No** | **No** | weights see Table 1 |
| onnxruntime | 1.30.0 / - / - | MIT | **No** | **No** | |
| umap-learn, pynndescent, numba, llvmlite | 0.5.12, 0.6.0, 0.67.0, 0.49.0 (bfcv) | BSD-3, BSD-2, BSD-2, BSD-2 AND Apache-2.0 WITH LLVM-exception | **No** | **No** | A1 embedding path |
| lap | 0.5.13 / 0.5.13 / - | BSD-2-Clause | **No** | **No** | ByteTrack assignment inside ultralytics |
| kornia, pytorch-lightning, torchmetrics | 0.8.2, 2.6.4, 1.9.0 (TVCalib) | Apache-2.0 | **No** | **No** | |
| SoccerNet (package) | - / 0.1.62 / 0.1.62 | MIT | **No** for the code | **No** for the code | the downloader and the pitch template TVCalib imports (`SoccerNet.Evaluation.utils_calibration.SoccerPitch`); the data it downloads is in Table 3 |
| certifi, tqdm, fqdn | all envs (fqdn thesis only) | MPL-2.0 (tqdm MPL-2.0 AND MIT) | **No** | **No** | file-level copyleft, only modified MPL files would have to be published |
| pingouin | - / 0.6.1 / - | GPL-3.0 | **No** for hosted SaaS; **Blocks** in closed software shipped on-prem | **No** | thesis ICC statistics only, not on the product path |
| statsbombpy | - / 1.18.0 / - | none declared (metadata and repository) | **UNVERIFIED** | **UNVERIFIED** | thesis context table only; [statsbomb/statsbombpy](https://github.com/statsbomb/statsbombpy) |
| imageio-ffmpeg | - / 0.6.0 / - | BSD-2-Clause (wrapper) | **UNVERIFIED**: licence of the bundled ffmpeg binary not checked | **UNVERIFIED** | thesis MP4 export only |
| pycocoevalcap | - / 1.2 / 1.2 | UNKNOWN in metadata | **UNVERIFIED** | **UNVERIFIED** | transitive, imported by neither repo's code |
| matplotlib, mplsoccer, seaborn | all envs (mplsoccer thesis only) | PSF-based, MIT, BSD-3 | **No** | **No** | |
| streamlit | 1.65.0 / - / - | Apache-2.0 | **No** | **No** | demo only; the demo shows SoccerNet frames, so it stays internal (Table 3) |
| jupyter stack (jupyterlab, notebook, ipykernel, ...) | thesis | BSD-3 | **No** | **No** | notebooks only |
| rfdetr (added 2026-11-16, optional group `rfdetr`) | 1.12.1 / - / - | Apache-2.0 (package metadata; `LICENSE` Copyright 2025 Roboflow, Inc.) | **No** (Apache notice) | **No** | imported only in `bfcv/detection_rfdetr.py`, lazily. Its `plus` extra (PML 1.0 models) is not installed. Given an existing local checkpoint it downloads nothing: no weights, no backbone (`rfdetr/assets/model_weights.py`, `rfdetr/models/lwdetr.py`). Weights see Table 1. [roboflow/rf-detr](https://github.com/roboflow/rf-detr) |
| trackers (added 2026-11-16, optional group `rfdetr`) | 2.7.0 / - / - | Apache-2.0 (package metadata) | **No** (Apache notice) | **No** | standalone ByteTrack behind `Tracker`, imported only in `bfcv/tracking.py`, lazily. The algorithm is MIT upstream ([ifzhang/ByteTrack](https://github.com/ifzhang/ByteTrack)). [roboflow/trackers](https://github.com/roboflow/trackers) |
| supervision | 0.31.7 / - / - (optional group `rfdetr` only) | MIT (package metadata) | **No** | **No** | transitive of rfdetr and trackers; only its `Detections` container is used, through `bfcv/tracking.py`. Not installed at the audit of 2026-11-03 |
| av (PyAV) | 18.1.0 / - / - (optional group `rfdetr` only) | BSD-3-Clause (wrapper); the wheel bundles FFmpeg 8.1.2 libraries | **UNVERIFIED**: licence of the bundled FFmpeg build (LGPL or GPL) not checked | **UNVERIFIED** | transitive of supervision (video I/O); imported by no bfcv code |
| pydantic, pydantic-core, annotated-types, typing-inspection, jsonargparse | 2.13.5, 2.46.5, 0.8.0, 0.4.5, 4.53.0 (optional group `rfdetr` only) | MIT | **No** | **No** | transitive of rfdetr and trackers |
| pydeprecate, defusedxml | 0.9.0, 0.7.1 (optional group `rfdetr` only) | Apache-2.0, PSF | **No** | **No** | transitive of rfdetr, trackers and supervision |
| Training stack of `rfdetr[train]` (added 2026-11-16, optional group `rfdetr`): pytorch-lightning, lightning-utilities, torchmetrics, peft, accelerate | 2.6.6, 0.15.3, 1.8.2, 0.21.3, 1.15.0 | Apache-2.0 (package metadata) | **No** | **No** | training time only, reached through `model.train` in `bfcv/training.py`; not on the inference path |
| COCO evaluation backends of the training stack: pycocotools, ultrafast-pycocotools, hotcoco, vernier | 2.0.11, 0.1.14, 1.2.1, 0.6.0 | BSD-2-Clause (pycocotools "FreeBSD", ultrafast-pycocotools), MIT (hotcoco), MIT OR Apache-2.0 (vernier) | **No** | **No** | validation mAP during training; the R2 metrics are own code, not these |
| faster-coco-eval, torch-hungarian | 1.8.0, 0.1.0rc0 (optional group `rfdetr` only) | no licence in the package metadata | **UNVERIFIED**: not looked up beyond the metadata | **UNVERIFIED** | training time only, pulled by `rfdetr[train]`; imported by no bfcv code. To be read before a trained model ships |
| simplejpeg, pillow-avif-plugin, filetype | 1.9.0, 1.6.0, 1.2.0 (optional group `rfdetr` only) | MIT | **No** | **No** | image decoding of the training loader; simplejpeg bundles libjpeg-turbo (BSD-style, not re-read here) |
| roboflow (cloud client), requests-toolbelt | 1.7.3, 1.0.0 (optional group `rfdetr` only) | Apache-2.0 (classifiers, metadata) | **No** | **No** | pulled by `rfdetr[train]`; rfdetr imports it only in its upload method, bfcv never calls that, nothing is sent to Roboflow. It lists `opencv-python-headless`, which a uv override keeps out (as `opencv-contrib-python`), so the pinned cv2 stays the only one |
| aiohttp, aiohappyeyeballs, aiosignal, frozenlist, multidict, propcache, yarl | optional group `rfdetr` only | Apache-2.0 (aiohttp Apache-2.0 AND MIT), PSF-2.0 (aiohappyeyeballs) | **No** | **No** | transitive of the training stack |
| mediapipe (added 2026-11-24, optional group `mediapipe`) | 1.2.3 / - / - | Apache 2.0 (package metadata; repository `LICENSE` Apache-2.0) | **No** (Apache notice) | **No** | imported only in `bfcv/touch/pose_mediapipe.py`, lazily; loads the pinned local `.task` file and downloads nothing. Lists `opencv-contrib-python`, which the uv override keeps out, so the pinned cv2 stays the only one (checked: cv2 4.13.0 after the sync). Native libraries bundled in the wheel were not inventoried, UNVERIFIED beyond the package metadata. Weights see Table 1 |
| absl-py, cffi, pycparser, sounddevice (optional group `mediapipe` only) | 2.5.1, 2.1.1, 3.12, 0.5.6 | Apache-2.0, MIT-0, BSD-3-Clause, MIT (package metadata) | **No** | **No** | transitive of mediapipe; `sounddevice` (audio I/O, bundles PortAudio) is imported by no bfcv code |
| Saira font (bundled 2026-12-01, B8: `src/bfcv/render/assets/saira-latin-wdth-normal.woff2`, from `@fontsource-variable/saira` 5.x as used by the website) | variable, latin, width axis | SIL Open Font License 1.1 (`assets/OFL-saira.txt`, Copyright 2020 The Saira Project Authors) | **No** (OFL: bundling and embedding allowed; the font may not be sold on its own; the licence text ships with it) | **No** | embedded as base64 in the rendered report and demo pages; no font request leaves the page. [Omnibus-Type/Saira](https://github.com/Omnibus-Type/Saira) |
| Manrope font (bundled 2026-12-01, B8: `src/bfcv/render/assets/manrope-latin-wght-normal.woff2`, from `@fontsource-variable/manrope` 5.x) | variable, latin, weight axis | SIL Open Font License 1.1 (`assets/OFL-manrope.txt`, Copyright 2019 The Manrope Project Authors) | **No** (as Saira) | **No** | as Saira. [sharanda/manrope](https://github.com/sharanda/manrope) |
| OpticalPitch logo (`src/bfcv/render/assets/logo-color.svg`, copied from `opticalpitch-frontend/assets/images/svg/`) | | the owner's own brand mark | **No** | **No** | the wordmark is recoloured per theme |
| CVAT Community (external annotation tool, self-hosted in Docker; added 2026-11-16 for A6) | not installed in any environment, imported by no code | MIT (`LICENSE`: Copyright 2018-2022 Intel Corporation, 2022-2025 CVAT.ai Corporation) | **No** | **No** | used by hand to correct the detector pre-labels (COCO in, COCO out). Its `/serverless` model integrations carry their own licences, some non-commercial, and are not used; its containers ship FFmpeg under LGPL/GPL. [cvat-ai/cvat](https://github.com/cvat-ai/cvat), [LICENSE](https://github.com/cvat-ai/cvat/blob/develop/LICENSE) |

## Table 3: data

| Data | Where | Terms | (a) closed SaaS | (b) in-house | Source |
|---|---|---|---|---|---|
| SoccerNet GSR video and frames | `SOCCERNET_LOCAL_DIR` | NDA with KAUST (signed 2026-04-26, non-commercial research, ends 2028-04-26); copyright held by the leagues, which does not end | **Blocks** (training, evaluation and demos of a product) | **Blocks** | L1 section, SoccerNet team's written answers 2026-06-01 and 2026-07-19 |
| SoccerNet GSR labels (`Labels-GameState.json`) | same | open per the SoccerNet team's written answer ("do whatever you want with them"); no licence file | **UNVERIFIED** formally; usable per the answer | **UNVERIFIED** formally; usable per the answer | L1 section |
| Content derived from the video: `data/golden/` (homography cache, detections, pitch control), `outputs/`, demo images | this repo | per the SoccerNet team, "theoretically holds the same copyright" as the video | **Blocks** | **Blocks** | L1 section |
| Touch labels `data/labels/touches.csv`, `touch_windows.csv`, clicks `data/clicks/` | this repo | own work made on SoccerNet frames; whether derived content is open | **UNVERIFIED**, treat as Blocks | **UNVERIFIED**, treat as Blocks | L1 section |
| `data/reference/setpieces.parquet` (StatsBomb Euro 2024 open data) | this repo, thesis | StatsBomb user agreement (`LICENSE.pdf`, not read); stated purpose "research projects and genuine interest in football analytics", attribution required | **UNVERIFIED** | **UNVERIFIED** | [statsbomb/open-data](https://github.com/statsbomb/open-data) |
| SoccerTrack v2 (10 full university-level amateur matches, fixed panoramic 4K cameras; videos with GSR, BAS and MOT annotations; row added 2026-11-25) | `VIDEO_LOCAL_DIR/soccertrack_v2/<match>/` | dataset under **CC BY 4.0** (`LICENSE-DATA`: "for any purpose, even commercially", attribution with a link to the licence and a note of changes); code under MIT (`LICENSE`). The authors recorded the matches themselves, "with approval from the university ethics board, ... under informed consent"; no player names, jersey numbers only. Not stated: whether the players' consent covers commercial use by third parties; the access terms of the Hugging Face and Google Drive copies were not read. Owner decision 2026-11-25, see L1: one match for the A5 feasibility check; widened the same day: **the product's footage**, every match, training and evaluation of every model, with attribution | **Yes by its licence**, with attribution; the consent scope is **UNVERIFIED** | **Yes by its licence**, with attribution; consent scope **UNVERIFIED** | [repo](https://github.com/AtomScott/SoccerTrack-v2) (`LICENSE`, `LICENSE-DATA`, README, read 2026-11-25), [project page](https://atomscott.github.io/SoccerTrack-v2/), arXiv:2508.01802 |
| SoccerTrack v2 follow-cam event clips (1,721 clips of 30 s from the 10 SoccerTrack v2 matches, 1280 by 720, 25 fps, 28 GB; a virtual camera cropped from the panorama that pans and zooms with play, no cuts and no close-ups; ball-event labels, and machine-made player and ball boxes at 12.5 fps marked noisy; row added 2026-11-25) | not fetched; would be `VIDEO_LOCAL_DIR/soccertrack_v2_followcam/` | dataset card: `license: cc-by-4.0`, "CC BY 4.0, as the source", with the changes to the source listed (virtual camera, label mapping) and a request to cite SoccerTrack v2. Not gated; no licence file besides the card. Made by the Hugging Face account `algo-dev99`, no person or organisation named. A derivative of SoccerTrack v2, so it inherits that row's open points (the players' consent scope). The models behind the machine-made boxes are not named. Added to the inventory by the owner on 2026-11-25; its use is not decided (L1) | **Yes by its licence**, attribution to this dataset and to SoccerTrack v2; consent scope **UNVERIFIED** (inherited) | **Yes by its licence**, same attribution; consent scope **UNVERIFIED** | [dataset card](https://hf.co/datasets/algo-dev99/soccertrack-v2-followcam-events) (README, read 2026-11-25) |
| Pixabay corner clip (`a5_pixabay`) | `VIDEO_LOCAL_DIR` | Pixabay Content License; machine learning use left unclear by its terms | **UNVERIFIED** (smoke test only, no training or evaluation) | **UNVERIFIED** | A5 section of the Project 1 plan |
| Wyscout event clips (12 matches: Eliteserien, EFL Championship, League One; 4 players) | `VIDEO_LOCAL_DIR/wyscout/` | owner decision 2026-11-16, see L1: training and evaluation data for the detector (A6). Wyscout's terms and the competitions' rights in the footage were not read in this audit. Owner decision 2026-11-24: usable for every model, training and evaluation; not a blocker for now (rights still not read). Read 2026-11-25: Hudl, Wyscout's owner, forbids training models on its content in its User Terms (3.2.8: no use of "any Hudl Content or data from the Services to train, fine-tune, or develop any machine learning or artificial intelligence model" without Hudl's written permission; the terms cover the sites of "Hudl, Inc. and/or its affiliates") and its Organization Terms (2.3(a): no training of models "with" its Products or Content). Wyscout is not named in either; Wyscout's own terms (`get.wyscout.com/service.pdf`, redirected) were not read; on 2026-11-25 every Wyscout terms URL tried redirected to Hudl. **Owner decision 2026-11-25: research only**, not used to train or evaluate any model of the product path | **Blocks** (research only by the owner decision of 2026-11-25; Hudl's clause against training) | **Blocks**: same | L1 section, "Owner decision, 2026-11-16", the note of 2026-11-25 and "Owner decision, 2026-11-25: SoccerTrack v2 is the product's footage"; A6 section of the Project 1 plan; [Hudl User Terms](https://www.hudl.com/terms), [Hudl Organization Terms](https://www.hudl.com/eula) |
| Free full-match streams (sheet "Free streaming for ALL GAMES in football leagues": league and federation YouTube channels, DAZN free competitions, league and broadcaster sites) | `VIDEO_LOCAL_DIR/streams/` | owner decision 2026-11-16, see L1: training data for the detector (A6). The terms of YouTube, DAZN and the other platforms, and the rights of the leagues, federations and broadcasters in the footage, were not read in this audit. Owner decision 2026-11-24: usable for every model, training and evaluation; not a blocker for now (rights still not read). Read 2026-11-25: YouTube's Terms of Service (dated 2023-11-29) allow viewing "for your personal, non-commercial use" and forbid downloading Content except where the Service offers it, with prior written permission of YouTube and the rights holders, or as applicable law permits; the third-party training setting is off by default and the channel's choice. Every stream in the A6 dataset is a YouTube download; DAZN's and the other sites' terms were not read. **Owner decision 2026-11-25: research only**, not used to train or evaluate any model of the product path | **Blocks** (research only by the owner decision of 2026-11-25; YouTube's terms forbid the download) | **Blocks**: same | L1 section, "Owner decision, 2026-11-16: free full-match streams", "Owner decision, 2026-11-24" and "Owner decision, 2026-11-25: SoccerTrack v2 is the product's footage"; [YouTube Terms of Service](https://www.youtube.com/t/terms), [third-party training](https://support.google.com/youtube/answer/15509945) |

## Table 4: training data of the pose weights (Body7), read 2026-11-23

The RTMPose weights of Table 1 (`rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192`) are trained on seven datasets, listed in the mmpose RTMPose README ("model trained on 7 public datasets") and named by the rtmlib maintainer for this very checkpoint in [rtmlib issue #65](https://github.com/Tau-J/rtmlib/issues/65) (comment of 2026-11-07). Each was looked up on its primary source on 2026-11-23. Verdicts are for the weights as trained on the dataset: a model trained on data whose terms forbid commercial use is treated as bound by them, as everywhere in this audit.

What the weights' own sources say: mmpose and rtmlib are Apache-2.0 and state no licence for the weights. The rtmlib README, section "Commercial Use Statement": "If you intend to use this project (especially model weights) for commercial purposes, please carefully review the datasets used for training and their applicable license terms, and contact the respective dataset authors or maintainers for authorization and consultation." Asked in issue #65 whether this checkpoint may be used commercially, the maintainer answered: "As the author of an open-source project, I have not checked their commercial licenses one by one". No licence for the weights exists to rely on; the dataset terms decide.

| Dataset | Terms found | Commercial use | Source read |
|---|---|---|---|
| MPII Human Pose | Download page: "Licensed under the Simplified BSD License"; "We are making the annotations and the corresponding code freely available for research purposes."; "Commercial use is not allowed due to the fact that the authors do not have the copyright for the images themselves." Images are frames of YouTube videos. The linked `bsd.txt` now redirects to the dataset page and was not read | **Forbidden** | [MPII download page](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/software-and-datasets/mpii-human-pose-dataset/download) |
| MS COCO | Annotations: "licensed under a Creative Commons Attribution 4.0 License". Images: "The COCO Consortium does not own the copyright of the images. Use of the images must abide by the Flickr Terms of Use. The users of the images accept full responsibility for the use of the dataset" | annotations allowed with attribution; images under each photographer's terms, the residual risk of L1 | [COCO terms (site source)](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/termsofuse.htm) |
| AI Challenger (keypoints, 2017) | The dataset site `challenger.ai` refuses connections; the GitHub repo has no licence file and no terms; the paper states none ("others can also use our dataset as a new resource to pre-train their models" is not a licence) | **not stated**; primary terms page unreachable | [AIChallenger/AI_Challenger_2017](https://github.com/AIChallenger/AI_Challenger_2017), [arXiv 1711.06475](https://arxiv.org/abs/1711.06475) |
| CrowdPose | No licence file, no terms in the README; images and annotations on Google Drive. Where the images come from was not confirmed from the repo (the paper was not read) | **not stated** | [Jeff-sjtu/CrowdPose](https://github.com/Jeff-sjtu/CrowdPose) |
| sub-JHMDB (JHMDB, videos from HMDB51) | `jhmdb.is.tue.mpg.de` refuses connections; the HMDB51 page of the Serre lab is gone (redirects to the lab's home page) | **not stated**; no terms readable | none reachable |
| Halpe-FullBody | No licence file; the README asks only for a citation ("If the data helps your research, please cite"). Train images from HICO-DET, val images from COCO. The HICO-DET page answers 403 | **not stated**; HICO-DET terms not readable | [Fang-Haoshu/Halpe-FullBody](https://github.com/Fang-Haoshu/Halpe-FullBody) |
| PoseTrack18 | `posetrack.net` does not resolve. The code of `poseval` (BSD-2) and PoseTrack21 (MIT) covers code only; PoseTrack21 data needs a signed agreement (not read) | **not stated**; no terms readable | [poseval](https://github.com/leonid-pishchulin/poseval), [PoseTrack21](https://github.com/anDoer/PoseTrack21) |

Result: **one of the seven datasets, MPII, forbids commercial use in writing**, five state nothing that could be read, and COCO leaves the images to the photographers. Asking the authors of all seven for permission is the only way to clear the weights, and the MPII authors say they cannot grant it for the images. So the Body7 weights are **Blocks** on the product path, for both scenarios. Option (a) of L1 (read the terms and decide) ends here; options (b) to (d) remain. An option (b) model on COCO plus AI Challenger only carries the open AI Challenger terms and the COCO image risk.

## Table 5: pose candidates for L1 option (b), read 2026-11-24

L1 option (b) replaces the Body7 weights with a model whose licence and training data allow the product path. Each candidate below was read on its primary source on 2026-11-24. None is referenced by a config, and nothing was downloaded or installed to read them; `rfdetr` 1.12.1 was already in the optional group `rfdetr`, and its installed source was read. Verdicts follow the rule of Table 4: weights trained on, or initialised from, material under non-commercial terms count as bound by those terms.

What the touch chain takes from pose today (Halpe26 indices in `src/bfcv/touch/pose.py`): heel and big toe of each foot (the foot segments of B3, `contact.BODY_POINTS`), head top and neck (the head segment), and hip, knee, ankle and heel for the keypoint height. The column "Keypoints" says which of these a candidate gives.

| Candidate | Licence (code, weights) | Training data and initialisation | Keypoints | (a) closed SaaS | (b) in-house | Source |
|---|---|---|---|---|---|---|
| RF-DETR Keypoint Preview: `RFDETRKeypointPreview` in rfdetr 1.12.1; weights `rf-detr-keypoint-preview-xlarge.pth` from `repo.roboflow.com`, md5 `6de511943ee85a547d4c5cb527daf0eb` as listed in `rfdetr/assets/model_weights.py` | Apache 2.0 for code and weights, stated by Roboflow: "released under the Apache 2.0 license: code and weights, free for commercial use"; the docs list "Keypoint (Preview)" among the Apache 2.0 items. The weight asset is part of the Apache core package, not of `rfdetr_plus` (PML 1.0), despite "xlarge" in its file name | "trained on COCO Keypoints (people, 17 keypoints)". The start checkpoint, and whether Objects365 is in its pretraining, are not stated; the family's backbone is DINOv2. A preview: Roboflow says the checkpoints will change before the full release | COCO 17: no heel, toe, head top or neck. The skeleton is a config value (`num_keypoints_per_class`, default `[17]`), and Roboflow states that fine-tuning on own skeletons works as for detection | **UNVERIFIED**: the licence is clear; COCO images are under each photographer's terms (the residual risk of L1, as for RF-DETR Medium in Table 1), and the pretraining of the checkpoint is not stated | **UNVERIFIED**: same | [launch post](https://roboflow.com/blog/launch-rf-detr-keypoint-in-roboflow), [technical post](https://roboflow.com/blog/real-time-keypoint-detection-with-rf-detr), [inference-models page](https://inference-models.roboflow.com/models/rfdetr-keypoint-detection/), [rfdetr docs](https://rfdetr.roboflow.com/latest/) |
| MediaPipe BlazePose GHUM 3D (Pose Landmarker lite, full, heavy; `pose_landmarker_heavy.task` from `storage.googleapis.com/mediapipe-models`) | Model card: "LICENSED UNDER Apache License, Version 2.0". The `mediapipe` repository is Apache 2.0. The dependencies of the `mediapipe` Python package were not checked | Google's model card (2021-04-16): "trained and evaluated on images, including consented images (30K), of people using a mobile AR application captured with smartphone cameras"; "The majority of training images (85K) capture a wide range of fitness poses"; "All dataset images were captured on a diverse set of back-facing smartphone cameras". No third-party dataset is named | 33 landmarks with heel and foot index (toe) per foot; no head top or neck (nose, eyes, ears, mouth). Out of scope per the card: "Multiple people in an image", "People too far away from the camera (e.g. further than 14 feet/4 meters)", "Head is not visible"; input is a crop of one person | **No** (Apache notice). The training data are described only by Google's card and cannot be checked further | **No** (same) | [model card PDF](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf), [Pose Landmarker docs](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker), [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) |
| ViTPose-B, simple decoder, COCO single-task (`usyd-community/vitpose-base-simple`, transformers) | HF card: apache-2.0. The ViTPose repository's LICENSE is Apache 2.0 (code); its README states no licence for the weights | Listed under "single-task training" on MS COCO, "Pretrain: MAE". The MAE repository "is under the CC-BY-NC 4.0 license" and states no separate licence for its checkpoints. The HF card's training data section copies the paper (COCO, AI Challenger, MPII, CrowdPose) and calls MPII "BSD", which MPII's own page contradicts (Table 4) | COCO 17 | **Blocks**: initialised from MAE weights published under CC BY-NC 4.0 | **Blocks**: same | [HF card](https://huggingface.co/usyd-community/vitpose-base-simple), [ViTAE-Transformer/ViTPose](https://github.com/ViTAE-Transformer/ViTPose), [facebookresearch/mae](https://github.com/facebookresearch/mae) |
| ViTPose+ (`usyd-community/vitpose-plus-*`) | as the row above | "COCO+AIC+MPII+AP10K+APT36K+WholeBody" (ViTPose README) | COCO 17 and more per dataset head | **Blocks**: MPII (Table 4) and COCO-WholeBody (row below); MAE as above | **Blocks**: same | [ViTAE-Transformer/ViTPose](https://github.com/ViTAE-Transformer/ViTPose) |
| RTMPose-m COCO (`rtmpose-m_8xb256-420e_coco-256x192`, mmpose) | mmpose Apache 2.0 (code); no licence stated for the weights, as in Table 1 | COCO person keypoints train2017; backbone initialised from `cspnext-m_udp-aic-coco_210e-256x192-f2f7d6f6_20230130.pth`, by its name a pose model trained on AI Challenger plus COCO. So it is not COCO only. What that checkpoint was itself initialised from was not read | COCO 17 | **UNVERIFIED**: AI Challenger states no terms that could be read (Table 4) | **UNVERIFIED**: same | [config](https://github.com/open-mmlab/mmpose/blob/main/projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-m_8xb256-420e_coco-256x192.py) |
| RTMPose-m COCO-WholeBody (`rtmpose-m_8xb64-270e_coco-wholebody-256x192`, mmpose), and any model trained on COCO-WholeBody | as the row above | COCO-WholeBody v1.0 annotations on COCO 2017 images; the same backbone initialisation as the row above. COCO-WholeBody's terms: "ONLY for research and non-commercial use"; the annotations "belong to SenseTime Research" (the link text says CC BY 4.0, the link goes to CC BY-NC 4.0); "For commercial usage of our COCO-WholeBody annotations, please contact" SenseTime | 133, among them 6 foot points (names not stated in the README) | **Blocks**: COCO-WholeBody is non-commercial | **Blocks**: same | [config](https://github.com/open-mmlab/mmpose/blob/main/projects/rtmpose/rtmpose/wholebody_2d_keypoint/rtmpose-m_8xb64-270e_coco-wholebody-256x192.py), [jin-s13/COCO-WholeBody](https://github.com/jin-s13/COCO-WholeBody) |

Result: **two candidates are not blocked**: MediaPipe BlazePose (**No**, Google's own consented images) and RF-DETR Keypoint Preview (**UNVERIFIED**, the same COCO image risk as the detector chosen in L1). ViTPose falls on MAE's non-commercial licence, everything on COCO-WholeBody on its non-commercial terms, and RTMPose's COCO models carry AI Challenger through their backbone. What this read does not settle is fit: no candidate gives the head top, and only BlazePose gives heel and toe, while its card puts several people per image and people far from the camera out of scope, which is the broadcast case (the chain passes it one player crop at a time, but the crops are small). A COCO 17 model needs a stated mapping from its points to the foot and head segments of the features; that mapping is a definition of the round, not of this audit. RF-DETR's configurable skeleton also makes it the training stack for option (d).

## Artifacts trained or tuned on SoccerNet data

### Trained

| Artifact | SoccerNet part | Persisted | Where |
|---|---|---|---|
| Soccana detector weights | partly: SoccerNet among the dataset's sources | yes, HF cache | `configs/thesis_baseline.yaml` `weights`, thesis `run_optimized_pipeline.py` |
| TVCalib segmenter `train_59.pt` | SoccerNet-Calibration | yes, `$TVCALIB_DIR/data/segment_localization/` | TVCalib `run_inference.py` |
| RF-DETR SoccerNet weights | SoccerNet-Tracking | yes, HF cache only, unused | none |
| Touch frame classifier (trees on 15-frame rows) | hand labels on SoccerNet GSR frames, `data/labels/` | no, fit at run time out of fold | `bfcv/touch/classifier.py`, `configs/b5_touch_*_stacked.yaml`, `nb_*touch*`, `nc_*` |
| Attribution model | same labels | no, fit at run time out of fold | `bfcv/touch/attribution.py`, `configs/b5_attr_*`, `nb_*attr*` |
| Conv1d temporal model (not adopted) | same labels | no | `bfcv/touch/temporal.py`, `configs/b5_touch_*_temporal.yaml` |
| Team KMeans (HSV or embedding) | fit per clip on that clip's frames, unsupervised | no, nothing carries over between clips | `bfcv/team.py`, `bfcv/team_embedding.py` |
| RF-DETR fine-tune of A6 (added 2026-11-16, trained 2026-11-22 at 576 and 1120 px) | none in its training frames (Wyscout event clips, the streams in train). Indirect: its train labels are Soccana pseudo-labels (A6 PR 8) and its valid and test labels hand corrections of Soccana pre-labels, and Soccana has SoccerNet among its sources | yes, `weights/a6/`, with a run card | `bfcv/training.py`, `configs/a6_train_rfdetr_medium.yaml`, `configs/a6_train_rfdetr_medium_1120.yaml` |

### Tuned (parameters chosen by measuring on SoccerNet clips)

Lower risk than trained weights: these are numbers in configs, not learned from the frames. Whether parameters chosen on the leagues' video count as derived content is **UNVERIFIED** (not covered by the SoccerNet team's answers).

| What was chosen on SoccerNet | Config or module |
|---|---|
| Detector settings (player conf 0.25, ball conf 0.15, imgsz 1280); whether these were tuned on the cohort or taken over as defaults is **UNVERIFIED** | thesis `run_optimized_pipeline.py`, `configs/thesis_baseline.yaml` |
| Ball tracker (Kalman noise, gates, max gap, fallback, corner tiles) | `configs/a2_ball_track.yaml`, `a2_ball_fallback.yaml`, `a2_corner_tiles.yaml`, `b3_ball_track*.yaml` |
| Team stage: colour histogram adopted next to DINOv2, `fitting_window` 31 | `configs/a2_team_colour.yaml`, `a2_fit31.yaml`, `h1g_team_colour.yaml` |
| Touch detector: row window radius 7 (15-frame rows), NMS radius 5, peak and threshold radii | `configs/b5_touch_*_nms5.yaml`, `b5_touch_*_stacked.yaml` |
| Kick from the rest (rule based, thresholds) | `bfcv/touch/rest_kick.py`, `configs/b5_touch_*_kick.yaml` |
| Attribution with 5 candidates | `configs/b5_attr_*_k5.yaml`, `b5_pose_*_k5.yaml` |
| Loss guard (not adopted) | `configs/h1c_loss_guard.yaml` |
| Application rules (first contact, pass reception, pressure) measured on the cohort | `configs/app_*.yaml`, `nc_*.yaml` |

## Appendix: all installed packages

From the package metadata of each environment on 2026-11-03 (`License-Expression`, else the licence classifiers, else a short `License` field). Copyleft and unknown entries in bold. `setuptools` 79.0.1 in TVCalib carries no licence metadata; setuptools is MIT upstream.

| Package | bfcv | thesis | TVCalib | Licence (package metadata) |
|---|---|---|---|---|
| aiohappyeyeballs |  |  | 2.6.2 | Python Software Foundation License |
| aiohttp |  |  | 3.13.5 | Apache-2.0 AND MIT |
| aiosignal |  |  | 1.4.0 | Apache Software License |
| altair | 6.3.0 |  |  | BSD License |
| annotated-doc | 0.0.4 | 0.0.4 | 0.0.4 | MIT |
| anyio | 4.13.0 | 4.13.0 | 4.13.0 | MIT |
| appnope |  | 0.1.4 |  | BSD License |
| argon2-cffi |  | 25.1.0 |  | MIT |
| argon2-cffi-bindings |  | 25.1.0 |  | MIT |
| arrow |  | 1.4.0 |  | Apache Software License |
| asttokens |  | 3.0.1 |  | Apache 2.0 |
| async-lru |  | 2.3.0 |  | MIT License |
| attrs | 26.1.0 | 26.1.0 | 26.1.0 | MIT |
| babel |  | 2.18.0 | 2.18.0 | BSD License |
| beautifulsoup4 |  | 4.14.3 |  | MIT License |
| bleach |  | 6.3.0 |  | Apache Software License |
| boto3 |  | 1.43.36 | 1.43.13 | Apache-2.0 |
| botocore |  | 1.43.36 | 1.43.13 | Apache-2.0 |
| cattrs |  | 26.1.0 |  | MIT License |
| certifi | 2026.5.20 | 2026.5.20 | 2026.5.20 | **Mozilla Public License 2.0 (MPL 2.0)** |
| cffi |  | 2.0.0 |  | MIT |
| charset-normalizer | 3.4.7 | 3.4.7 | 3.4.7 | MIT |
| click | 8.4.1 | 8.4.1 | 8.4.1 | BSD-3-Clause |
| comm |  | 0.2.3 |  | BSD License |
| contourpy | 1.3.3 | 1.3.3 | 1.3.3 | BSD License |
| cycler | 0.12.1 | 0.12.1 | 0.12.1 | BSD License |
| debugpy |  | 1.8.20 |  | MIT License |
| decorator |  | 5.3.1 |  | BSD-2-Clause |
| defusedxml |  | 0.7.1 |  | Python Software Foundation License |
| executing |  | 2.2.1 |  | MIT License |
| fastjsonschema |  | 2.21.2 |  | BSD License |
| filelock | 3.29.0 | 3.29.0 | 3.29.0 | MIT |
| flatbuffers | 25.12.19 |  |  | Apache Software License |
| fonttools | 4.63.0 | 4.63.0 | 4.63.0 | MIT |
| fqdn |  | 1.5.1 |  | **Mozilla Public License 2.0 (MPL 2.0)** |
| frozenlist |  |  | 1.8.0 | Apache-2.0 |
| fsspec | 2026.4.0 | 2026.4.0 | 2026.4.0 | BSD-3-Clause |
| google-measurement-protocol |  | 1.1.0 | 1.1.0 | BSD License |
| h11 | 0.16.0 | 0.16.0 | 0.16.0 | MIT License |
| hf-xet | 1.5.0 | 1.5.0 | 1.5.0 | Apache-2.0 |
| httpcore | 1.0.9 | 1.0.9 | 1.0.9 | BSD-3-Clause |
| httptools | 0.8.0 |  |  | MIT |
| httpx | 0.28.1 | 0.28.1 | 0.28.1 | BSD License |
| huggingface-hub | 1.17.0 | 1.17.0 | 1.16.1 | Apache Software License |
| idna | 3.17 | 3.17 | 3.16 | BSD-3-Clause |
| imageio-ffmpeg |  | 0.6.0 |  | BSD License |
| inflect |  | 7.5.0 |  | MIT License |
| iniconfig | 2.3.0 |  |  | MIT |
| ipykernel |  | 7.2.0 |  | BSD-3-Clause |
| ipython |  | 9.13.0 |  | BSD-3-Clause |
| ipython-pygments-lexers |  | 1.1.1 |  | BSD License |
| ipywidgets |  | 8.1.8 |  | BSD License |
| isoduration |  | 20.11.0 |  | ISC License (ISCL) |
| itsdangerous | 2.2.0 |  |  | BSD License |
| jedi |  | 0.20.0 |  | MIT License |
| jinja2 | 3.1.6 | 3.1.6 | 3.1.6 | BSD License |
| jmespath |  | 1.1.0 | 1.1.0 | MIT License |
| joblib | 1.5.3 | 1.5.3 |  | BSD-3-Clause |
| json5 |  | 0.14.0 |  | Apache Software License |
| jsonpointer |  | 3.1.1 |  | BSD License |
| jsonschema | 4.26.0 | 4.26.0 |  | MIT |
| jsonschema-specifications | 2025.9.1 | 2025.9.1 |  | MIT |
| jupyter |  | 1.1.1 |  | BSD License |
| jupyter-client |  | 8.8.0 |  | BSD License |
| jupyter-console |  | 6.6.3 |  | BSD License |
| jupyter-core |  | 5.9.1 |  | BSD-3-Clause |
| jupyter-events |  | 0.12.1 |  | BSD License |
| jupyter-lsp |  | 2.3.1 |  | BSD License |
| jupyter-server |  | 2.18.2 |  | BSD License |
| jupyter-server-terminals |  | 0.5.4 |  | BSD License |
| jupyterlab |  | 4.5.7 |  | BSD License |
| jupyterlab-pygments |  | 0.3.0 |  | BSD License |
| jupyterlab-server |  | 2.28.0 |  | BSD License |
| jupyterlab-widgets |  | 3.0.16 |  | BSD License |
| kiwisolver | 1.5.0 | 1.5.0 | 1.5.0 | BSD License |
| kornia |  |  | 0.8.2 | Apache Software License |
| kornia-rs |  |  | 0.1.14 | Apache Software License |
| lap | 0.5.13 | 0.5.13 |  | BSD-2-Clause |
| lark |  | 1.3.1 |  | MIT License |
| lightning-utilities |  |  | 0.15.3 | Apache-2.0 |
| llvmlite | 0.49.0 |  |  | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception |
| markdown-it-py | 4.2.0 | 4.2.0 | 4.2.0 | MIT License |
| markupsafe | 3.0.3 | 3.0.3 | 3.0.3 | BSD-3-Clause |
| matplotlib | 3.10.9 | 3.10.9 | 3.10.9 | Python Software Foundation License |
| matplotlib-inline |  | 0.2.2 |  | BSD-3-Clause |
| mdurl | 0.1.2 | 0.1.2 | 0.1.2 | MIT License |
| mistune |  | 3.2.1 |  | BSD License |
| more-itertools |  | 11.1.0 |  | MIT |
| mplsoccer |  | 1.6.1 |  | MIT |
| mpmath | 1.3.0 | 1.3.0 | 1.3.0 | BSD License |
| multidict |  |  | 6.7.1 | Apache License 2.0 |
| narwhals | 2.26.0 |  |  | MIT |
| nbclient |  | 0.10.4 |  | BSD License |
| nbconvert |  | 7.17.1 |  | BSD License |
| nbformat |  | 5.10.4 |  | BSD License |
| nest-asyncio |  | 1.6.0 |  | BSD License |
| networkx | 3.6.1 | 3.6.1 | 3.6.1 | BSD-3-Clause |
| notebook |  | 7.5.6 |  | BSD License |
| notebook-shim |  | 0.2.4 |  | BSD License |
| numba | 0.67.0 |  |  | BSD License |
| numpy | 2.1.1 | 2.1.1 | 2.4.4 | BSD License / BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| onnxruntime | 1.30.0 |  |  | MIT License |
| opencv-python | 4.13.0.92 | 4.13.0.92 | 4.13.0.92 | Apache Software License |
| opencv-python-headless |  |  | 4.13.0.92 | Apache Software License |
| overrides |  | 7.7.0 |  | Apache License, Version 2.0 |
| packaging | 26.2 | 26.2 | 26.2 | Apache-2.0 OR BSD-2-Clause |
| pandas | 3.0.3 | 3.0.3 | 3.0.3 | BSD License |
| pandas-flavor |  | 0.8.1 |  | MIT License |
| pandocfilters |  | 1.5.1 |  | BSD License |
| parso |  | 0.8.7 |  | MIT License |
| patsy |  | 1.0.2 |  | BSD License |
| pexpect |  | 4.9.0 |  | ISC License (ISCL) |
| pillow | 12.2.0 | 12.2.0 | 12.2.0 | MIT-CMU |
| pingouin |  | 0.6.1 |  | **GPL-3.0** |
| pip |  |  | 26.1.1 | MIT |
| platformdirs |  | 4.10.0 |  | MIT |
| pluggy | 1.6.0 |  |  | MIT License |
| prices |  | 1.1.1 | 1.1.1 | BSD License |
| prometheus-client |  | 0.25.0 |  | Apache-2.0 AND BSD-2-Clause |
| prompt-toolkit |  | 3.0.52 |  | BSD License |
| propcache |  |  | 0.5.2 | Apache Software License |
| protobuf | 7.36.2 |  |  | 3-Clause BSD License |
| psutil | 7.2.2 | 7.2.2 |  | BSD-3-Clause |
| ptyprocess |  | 0.7.0 |  | ISC License (ISCL) |
| pure-eval |  | 0.2.3 |  | MIT License |
| py-cpuinfo | 9.0.0 | 9.0.0 |  | MIT License |
| pyarrow | 24.0.0 | 24.0.0 |  | Apache-2.0 |
| pycocoevalcap |  | 1.2 | 1.2 | **UNKNOWN** |
| pycocotools |  | 2.0.11 | 2.0.11 | FreeBSD |
| pycparser |  | 3.0 |  | BSD-3-Clause |
| pydeck | 0.9.3 |  |  | Apache License 2.0 |
| pygments | 2.20.0 | 2.20.0 | 2.20.0 | BSD-2-Clause |
| pynndescent | 0.6.0 |  |  | BSD-2-Clause |
| pyparsing | 3.3.2 | 3.3.2 | 3.3.2 | MIT |
| pytest | 9.1.1 |  |  | MIT |
| python-dateutil | 2.9.0.post0 | 2.9.0.post0 | 2.9.0.post0 | BSD License / Apache Software License |
| python-dotenv | 1.2.2 | 1.2.2 |  | BSD-3-Clause |
| python-json-logger |  | 4.1.0 |  | BSD-2-Clause |
| python-multipart | 0.0.32 |  |  | Apache-2.0 |
| pytorch-lightning |  |  | 2.6.4 | Apache Software License |
| pyyaml | 6.0.3 | 6.0.3 | 6.0.3 | MIT License |
| pyzmq |  | 27.1.0 |  | BSD License |
| referencing | 0.37.0 | 0.37.0 |  | MIT |
| regex | 2026.9.10 |  |  | Apache-2.0 AND CNRI-Python |
| requests | 2.34.2 | 2.34.2 | 2.34.2 | Apache Software License |
| requests-cache |  | 1.3.2 |  | BSD-2-Clause |
| rfc3339-validator |  | 0.1.4 |  | MIT License |
| rfc3986-validator |  | 0.1.1 |  | MIT License |
| rfc3987-syntax |  | 1.1.0 |  | MIT |
| rich | 15.0.0 | 15.0.0 | 15.0.0 | MIT License |
| rpds-py | 2026.9.1 | 2026.5.1 |  | MIT |
| rtmlib | 0.0.16 |  |  | Apache License 2.0 |
| ruff | 0.16.8 |  |  | MIT |
| s3transfer |  | 0.19.0 | 0.17.0 | Apache Software License |
| safetensors | 0.8.0 |  |  | Apache Software License |
| scikit-learn | 1.8.0 | 1.8.0 |  | BSD-3-Clause |
| scikit-video |  | 1.1.11 | 1.1.11 | BSD License |
| scipy | 1.17.1 | 1.17.1 | 1.17.1 | BSD License |
| seaborn | 0.13.2 | 0.13.2 |  | BSD License |
| send2trash |  | 2.1.0 |  | BSD-3-Clause |
| setuptools | 81.0.0 | 81.0.0 | 79.0.1 | **MIT / UNKNOWN** |
| shellingham | 1.5.4 | 1.5.4 | 1.5.4 | ISC License (ISCL) |
| six | 1.17.0 | 1.17.0 | 1.17.0 | MIT License |
| soccernet |  | 0.1.62 | 0.1.62 | MIT License |
| soupsieve |  | 2.8.4 |  | MIT |
| stack-data |  | 0.6.3 |  | MIT License |
| starlette | 1.7.0 |  |  | BSD-3-Clause |
| statsbombpy |  | 1.18.0 |  | **UNKNOWN** |
| statsmodels |  | 0.14.6 |  | BSD License |
| streamlit | 1.65.0 |  |  | Apache-2.0 |
| sympy | 1.14.0 | 1.14.0 | 1.14.0 | BSD License |
| tabulate |  | 0.10.0 |  | MIT |
| terminado |  | 0.18.1 |  | BSD License |
| threadpoolctl | 3.6.0 | 3.6.0 |  | BSD License |
| tinycss2 |  | 1.4.0 |  | BSD License |
| tokenizers | 0.23.2 |  |  | Apache Software License |
| toml | 0.10.2 |  |  | MIT License |
| torch | 2.12.0 | 2.12.0 | 2.12.0 | BSD-3-Clause |
| torchmetrics |  |  | 1.9.0 | Apache Software License |
| torchvision | 0.27.0 | 0.27.0 | 0.27.0 | BSD |
| tornado |  | 6.5.6 |  | Apache Software License |
| tqdm | 4.67.3 | 4.67.3 | 4.67.3 | **MPL-2.0 AND MIT** |
| traitlets |  | 5.15.0 |  | BSD License |
| transformers | 5.17.0 |  |  | Apache 2.0 License |
| typeguard |  | 4.5.2 |  | MIT |
| typer | 0.25.1 | 0.25.1 | 0.25.1 | MIT |
| typing-extensions | 4.15.0 | 4.15.0 | 4.15.0 | PSF-2.0 |
| tzdata |  | 2026.2 |  | Apache-2.0 |
| ultralytics | 8.3.107 | 8.3.107 |  | **GNU Affero General Public License v3 or later (AGPLv3+)** |
| ultralytics-thop | 2.0.19 | 2.0.19 |  | **GNU Affero General Public License v3 or later (AGPLv3+)** |
| umap-learn | 0.5.12 |  |  | BSD |
| uri-template |  | 1.3.0 |  | MIT License |
| url-normalize |  | 3.0.0 |  | MIT |
| urllib3 | 2.7.0 | 2.7.0 | 2.7.0 | MIT |
| uvicorn | 0.54.0 |  |  | BSD-3-Clause |
| wcwidth |  | 0.7.0 |  | MIT |
| webcolors |  | 25.10.0 |  | BSD License |
| webencodings |  | 0.5.1 |  | BSD License |
| websocket-client |  | 1.9.0 |  | Apache Software License |
| websockets | 17.2 |  |  | BSD-3-Clause |
| widgetsnbextension |  | 4.0.15 |  | BSD License |
| xarray |  | 2026.4.0 |  | Apache-2.0 |
| yarl |  |  | 1.24.2 | Apache-2.0 |
