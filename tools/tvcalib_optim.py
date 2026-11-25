"""TVCalib's camera optimiser on line points given in a file (L1 calibration round).

Runs in the TVCalib checkout's own environment, not in bfcv's: ``bfcv.calibration``
calls it with ``$TVCALIB_DIR/.venv/bin/python``, the checkout as working directory and on
``PYTHONPATH``. It is phase 2 of the checkout's ``run_inference.py`` (TVCalib, MIT), with
the line points read from ``--keypoints`` instead of taken from TVCalib's segmenter, so
neither ``train_59.pt`` nor the ``sn_segmentation`` code is loaded.

Input, ``--keypoints``: JSON ``{image_id: {class_name: [{"x": .., "y": ..}, ...]}}``, the
points normalised by the mask size, as ``bfcv.lines.extract`` writes them. Output,
``<output_dir>/calib.json``: ``{image_id: {"H_world_to_image": 3x3, "loss_ndc_total": float}}``,
the format of ``run_inference.py``.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tvcalib.cam_distr.tv_main_center import get_cam_distr
from tvcalib.inference import InferenceDatasetCalibration, get_camera_from_per_sample_output
from tvcalib.module import TVCalibModule
from tvcalib.sncalib_dataset import custom_list_collate
from tvcalib.utils.io import detach_dict, tensor2list
from tvcalib.utils.objects_3d import SoccerPitchLineCircleSegments, SoccerPitchSNCircleCentralSplit


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TVCalib optimiser on given line points")
    p.add_argument("--keypoints", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--image_width", type=int, required=True)
    p.add_argument("--image_height", type=int, required=True)
    p.add_argument("--batch_size_calib", type=int, default=256)
    p.add_argument("--optim_steps", type=int, default=2000)
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    return p.parse_args()


def homography_from_cam(cam) -> np.ndarray:
    """3 by 3 world to image homography of the pitch plane (z = 0)."""
    P = cam.P_raster.squeeze().cpu().numpy()
    if P.ndim == 3:
        P = P[0]
    return P[:, [0, 1, 3]].astype(np.float64)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "cpu":
        torch.use_deterministic_algorithms(True, warn_only=True)
    keypoints = json.loads(args.keypoints.read_text())
    image_ids = sorted(keypoints)
    object3d = SoccerPitchLineCircleSegments(
        device=args.device, base_field=SoccerPitchSNCircleCentralSplit()
    )
    model = TVCalibModule(
        object3d,
        get_cam_distr(1.96, args.batch_size_calib, 1),
        None,  # no lens distortion, as in the live runs
        (args.image_height, args.image_width),
        args.optim_steps,
        args.device,
        log_per_step=False,
        tqdm_kwqargs=None,
    )
    dataset = InferenceDatasetCalibration(
        [keypoints[i] for i in image_ids], args.image_width, args.image_height, object3d
    )
    loader = torch.utils.data.DataLoader(
        dataset, args.batch_size_calib, collate_fn=custom_list_collate
    )
    per_sample: dict = defaultdict(list)
    per_sample["image_id"] = [[x] for x in image_ids]
    for x_dict in loader:
        bs = x_dict["lines__ndc_projected_selection_shuffled"].shape[0]
        loss, cam, _ = model.self_optim_batch(x_dict)
        out = tensor2list(detach_dict({**cam.get_parameters(bs), **loss}))
        for k, v in out.items():
            per_sample[k].extend(v)
    df = pd.DataFrame.from_dict(per_sample)
    df = df.explode(column=[k for k, v in per_sample.items() if isinstance(v, list)])
    results = {}
    for _, row in df.iterrows():
        image_id = row["image_id"]
        if isinstance(image_id, list):
            image_id = image_id[0]
        results[image_id] = {
            "H_world_to_image": homography_from_cam(
                get_camera_from_per_sample_output(row, False)
            ).tolist(),
            "loss_ndc_total": float(row.get("loss_ndc_total", float("nan"))),
        }
    out_path = args.output_dir / "calib.json"
    out_path.write_text(json.dumps(results))
    print(f"wrote {len(results)} calibrations -> {out_path}")


if __name__ == "__main__":
    main()
