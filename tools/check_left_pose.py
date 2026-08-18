"""Verify the left-hand mirror identity used by HaWoR's pose restore.

Identity under test:  M * f_right(raw)  ==  f_left(conj(raw))
where M = diag(-1,1,1), conj = negate aa components (1,2) (what
hawor_video.py does for do_flip), and raw = the network's un-flipped aa
(recovered as conj(stored), since stored = conj(raw) and conj is involutive).

  P1 pipeline : stored(=conj(raw)) -> run_mano_left   (what HaWoR does)
  P2 identity : raw -> run_mano(right), joints mirrored by M   (must == P1)
  P3          : raw -> run_mano_left
  P4          : stored -> run_mano(right), mirrored (identity partner of P3)

Usage: CUDA_VISIBLE_DEVICES=x python tools/check_left_pose.py
"""
import json
import os
import sys

import torch

HAWOR = "/video_check/data/lyc/do-as-i-do/reconstruction/modules/HaWoR"
os.chdir(HAWOR)
sys.path.insert(0, HAWOR)
sys.path.insert(0, os.path.join(HAWOR, "scripts/scripts_test_video"))

from hawor.utils.process import run_mano, run_mano_left  # noqa: E402
from hawor_video import rotation_matrix_to_angle_axis  # noqa: E402

M = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))


def conj(aa):
    out = aa.clone()
    out[..., 1] *= -1
    out[..., 2] *= -1
    return out


def main():
    d = json.load(open("example/video_0/cam_space/0/0_73.json"))
    i = 30
    trans = torch.tensor(d["init_trans"][0])[None, i:i+1]
    root_rotmat = torch.tensor(d["init_root_orient"][0])[i:i+1]
    hp_rotmat = torch.tensor(d["init_hand_pose"][0])[i:i+1]
    betas = torch.tensor(d["init_betas"][0])[None, i:i+1]

    stored_root_aa = rotation_matrix_to_angle_axis(root_rotmat[None])
    stored_hp_aa = rotation_matrix_to_angle_axis(hp_rotmat[None])
    raw_root_aa = conj(stored_root_aa)
    raw_hp_aa = conj(stored_hp_aa)

    res = {}
    o = run_mano_left(trans, stored_root_aa, stored_hp_aa, betas=betas)
    res["P1 pipeline(stored->left)"] = o["joints"][0, 0].cpu()

    o = run_mano(trans, raw_root_aa, raw_hp_aa, betas=betas)
    res["P2 raw->right+M-mirror"] = torch.einsum("ij,tj->ti", M, o["joints"][0, 0].cpu())

    o = run_mano_left(trans, raw_root_aa, raw_hp_aa, betas=betas)
    res["P3 raw->left"] = o["joints"][0, 0].cpu()

    o = run_mano(trans, stored_root_aa, stored_hp_aa, betas=betas)
    res["P4 stored->right+M-mirror"] = torch.einsum("ij,tj->ti", M, o["joints"][0, 0].cpu())

    base = res["P1 pipeline(stored->left)"]
    for k, v in res.items():
        d_ = (v - base).norm(dim=-1)
        print(f"{k:28s} max|dJ| vs P1 = {d_.max():.4f} m  wrist={np_round(v[0])}")


def np_round(t):
    return [round(float(x), 3) for x in t]


if __name__ == "__main__":
    main()
