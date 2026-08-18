"""Ablation: verify the do_flip un-flip correction for the HaWoR left hand.

Runs the real HaWoR backbone on 16 frames of the left-hand track of
wipe_kitchen_surfaces__0 (work dir retained), then recomputes the
camera-frame translation for 4 variants of the flip correction:
  A: current code      (tx *= -1, center restored)
  B: no correction     (raw network output on flipped crop)
  C: tx flip only
  D: center restore only
and projects the MANO wrist into the image to compare with GT 2D.

Read-only w.r.t. experiments: only reads retained work-dir artifacts and
model weights; writes nothing.
"""
import json
import os
import sys

import cv2
import numpy as np
import torch

HR = "/video_check/data/lyc/do-as-i-do/reconstruction/modules/HaWoR"
os.chdir(HR)
sys.path.insert(0, HR)

from torch.utils.data._utils.collate import default_collate  # noqa: E402
from lib.datasets.track_dataset import TrackDatasetEval  # noqa: E402
from scripts.scripts_test_video.hawor_video import load_hawor  # noqa: E402
from hawor.utils.process import run_mano_left  # noqa: E402
from hawor.utils.rotation import rotation_matrix_to_angle_axis  # noqa: E402

W = ("/video_check/data/lyc/HAMER_and_HAWOR/predictions/hawor_work/"
     "wipe_kitchen_surfaces__0/video")
K = np.array([[736.6339, 0, 960], [0, 736.6339, 540], [0, 0, 1.0]])

model = load_hawor(os.path.join(HR, "weights/hawor/checkpoints/hawor.ckpt"))
model = model.cuda().eval()

# left-hand track boxes (frames 96..111)
tr = np.load(f"{W}/tracks_0_300/model_tracks.npy", allow_pickle=True).item()
lk = tr[np.float32(2.0)]
boxes = np.array([t["det_box"] for t in lk])[:, 0, :4]
sel = list(range(96, 112))
imgfiles_all = sorted(
    os.path.join(W, "extracted_images", x)
    for x in os.listdir(f"{W}/extracted_images"))
imgfiles = [imgfiles_all[i] for i in sel]
img0 = cv2.imread(imgfiles_all[0])
img_center = [img0.shape[1] / 2, img0.shape[0] / 2]

db = TrackDatasetEval(imgfiles, boxes[sel], img_focal=736.6339,
                      img_center=img_center, normalization=True, dilate=1.2,
                      do_flip=True)
items = [db[i] for i in range(16)]
batch = default_collate(items)
batch = {k: v.cuda().unsqueeze(0) for k, v in batch.items()
         if isinstance(v, torch.Tensor)}

with torch.no_grad():
    output = model.forward(batch)
out = output["out"]

pred_cam_corr = out["pred_cam"][0].cpu().clone()      # (16,3) corrected
center_rest = batch["center"][0].cpu().clone()        # restored by forward
scale = batch["scale"][0].cpu()
focal = batch["img_focal"][0].cpu()
imgc = batch["img_center"][0].cpu()


def get_trans(pred_cam: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    b = scale * 200
    cx, cy = center[:, 0], center[:, 1]
    s, tx, ty = pred_cam.unbind(-1)
    bs = b * s
    tx_full = tx + 2 * (cx - imgc[:, 0]) / bs
    ty_full = ty + 2 * (cy - imgc[:, 1]) / bs
    tz_full = 2 * focal / bs
    return torch.stack([tx_full, ty_full, tz_full], -1)


def raw_cam() -> torch.Tensor:
    """Undo forward()'s in-place tx negation to recover the raw network out."""
    return torch.stack([pred_cam_corr[:, 0], -pred_cam_corr[:, 1],
                        pred_cam_corr[:, 2]], -1)


center_ds = imgc[:, 0] * 2 - center_rest - 1          # dataset-mirrored
variants = {
    "A 现行(tx翻+中心还原)": get_trans(pred_cam_corr, center_rest),
    "B 完全不还原": get_trans(raw_cam(), center_ds),
    "C 仅tx翻": get_trans(pred_cam_corr, center_ds),
    "D 仅中心还原": get_trans(raw_cam(), center_rest),
}

# wrist 2D per variant (pose from cam_space json, only trans varies)
d = json.load(open(f"{W}/cam_space/0/0_299.json"))
ra = rotation_matrix_to_angle_axis(torch.tensor(d["init_root_orient"]))[sel]
hpa = rotation_matrix_to_angle_axis(torch.tensor(d["init_hand_pose"]))[sel]
betas = torch.tensor(d["init_betas"])[sel]

g = np.load("/tmp/gt_left2d.npz")
uv_gt = g["uv"][sel, 0]  # wrist

for name, trans in variants.items():
    J = run_mano_left(trans[None], ra[None], hpa[None], betas=betas[None],
                      use_cuda=False)["joints"][0].detach().numpy()
    uv = J[:, 0, :2] / J[:, 0, 2:3] @ K[:2, :2].T + K[:2, 2]
    err = np.linalg.norm(uv - uv_gt, axis=-1)
    print(f"{name}: wrist 2D误差中位={np.median(err):6.0f}px  "
          f"wrist u中位={np.median(uv[:, 0]):6.0f} "
          f"v中位={np.median(uv[:, 1]):6.0f} "
          f"(GT u={np.median(uv_gt[:, 0]):.0f} v={np.median(uv_gt[:, 1]):.0f})")
