"""Algebraic ablation of HaWoR left-hand flip-restore variants.

The flip handling on the left-hand path is:
  dataset:  img mirrored, center[0] = W-1-cx          (mirrored center)
  forward:  pred_cam[...,1] *= -1  (tx negated, pred_cam=(s,tx,ty))
            center[...,0] = 2*img_cx - center[...,0] - 1  (restore center)
  get_trans: tx_full = tx + 2*(cx-img_cx)/bs ;  tz = 2*f/bs ;  b=200*scale

All of this is algebraic and involutive, so given the pipeline's stored
cam-space translation (init_trans in cam_space/0/*.json, variant A) we can
recover the raw network output and evaluate ANY restore variant WITHOUT
re-running the network:

  bs  = 2*f / tz
  tx_corr = txA - 2*(cx0-img_cx)/bs        # corrected tx (variant A view)
  tx_raw  = -tx_corr                        # raw network output (mirrored img)

Variants (differ only in x):
  A current   : tx_corr + 2*(cx0-img_cx)/bs         == stored init_trans
  B no-restore: tx_raw  + 2*(cxm-img_cx)/bs         (mirror-frame projection)
  C tx only   : tx_corr + 2*(cxm-img_cx)/bs
  D center only: tx_raw + 2*(cx0-img_cx)/bs

trans_full is the metric cam-space translation (verified on the right hand:
u = f*x/z + cx projects within 10px of GT).

Run with any python that has numpy:
    python tools/ablation_flip_algebra.py
"""
from __future__ import annotations

import json
import os

import numpy as np

WORK = "/video_check/data/lyc/HAMER_and_HAWOR/predictions/hawor_work/wipe_kitchen_surfaces__0/video"
TRACKS = os.path.join(WORK, "tracks_0_300/model_tracks.npy")
CAM_SPACE = os.path.join(WORK, "cam_space/0/0_299.json")  # left-hand track
GT = "/tmp/gt_left2d.npz"
FOCAL = 736.6339
IMG_W, IMG_H = 1920, 1080
IMG_CX, IMG_CY = IMG_W / 2.0, IMG_H / 2.0
DILATE = 1.2  # TrackDatasetEval dilate


def main():
    tracks = np.load(TRACKS, allow_pickle=True).item()
    left_trk = tracks[np.float32(2.0)]
    frames = np.array([t["frame"] for t in left_trk])
    boxes = np.concatenate([t["det_box"] for t in left_trk])[:, :4]

    with open(CAM_SPACE) as f:
        cs = json.load(f)
    trans = np.asarray(cs["init_trans"][0], dtype=np.float64)  # (T,3) variant A
    n = len(trans)
    assert n == len(boxes), (n, len(boxes))
    print(f"left track: {n} frames, global frames {frames[0]}..{frames[-1]}")

    # boxes_2_cs + dilate (as TrackDatasetEval does)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    cx0 = x1 + (x2 - x1) / 2
    cy = y1 + (y2 - y1) / 2
    cxm = IMG_W - 1 - cx0  # mirrored center used by dataset

    tz = trans[:, 2]
    bs = 2 * FOCAL / tz                     # b*s
    txA = trans[:, 0]
    ty = trans[:, 1]
    tx_corr = txA - 2 * (cx0 - IMG_CX) / bs
    tx_raw = -tx_corr

    variants = {
        "A current(tx-flip+center-restore)": tx_corr + 2 * (cx0 - IMG_CX) / bs,
        "B no-restore (mirror frame)": tx_raw + 2 * (cxm - IMG_CX) / bs,
        "C tx-flip only": tx_corr + 2 * (cxm - IMG_CX) / bs,
        "D center-restore only": tx_raw + 2 * (cx0 - IMG_CX) / bs,
    }

    gt_uv = None
    if os.path.exists(GT):
        g = np.load(GT)
        gt_uv, gt_valid = g["uv"][:, 0], g["valid"]  # wrist (300,2)
        print(f"GT loaded: {int(gt_valid.sum())} valid frames")
    else:
        print("WARN: /tmp/gt_left2d.npz missing; using det-box centers as proxy")

    print(f"\n{'variant':40s} {'mean_err(px)':>12s} {'median':>8s} {'mean_x(m)':>10s}")

    def report(name, tx, mirror_back=False):
        u = FOCAL * tx / tz + IMG_CX
        v = FOCAL * ty / tz + IMG_CY
        if mirror_back:
            u = IMG_W - 1 - u
        uv = np.stack([u, v], axis=1)
        if gt_uv is not None:
            m = gt_valid[frames]
            err = np.linalg.norm(uv[m] - gt_uv[frames][m], axis=1)
        else:
            err = np.linalg.norm(uv - np.stack([cx0, cy], axis=1), axis=1)
        print(f"{name:40s} {err.mean():12.1f} {np.median(err):8.1f} {tx.mean():10.4f}")

    for name, tx in variants.items():
        report(name, tx)
    # B mirrored back to original frame: tests if raw network output is
    # self-consistent in the mirror frame (i.e. tx-flip sign wrong)
    report("B* no-restore, mirror back", variants["B no-restore (mirror frame)"],
           mirror_back=True)

    if gt_uv is not None:
        m = gt_valid[frames]
        e = np.linalg.norm(gt_uv[frames][m] - np.stack([cx0, cy], axis=1)[m], axis=1)
        print(f"\n[ref] GT-wrist vs det-box-center: mean {e.mean():.1f} "
              f"median {np.median(e):.1f} px")


if __name__ == "__main__":
    main()
