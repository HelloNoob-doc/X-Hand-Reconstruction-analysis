"""Convert a Dyn-HaMR run directory into the unified prediction format.

Must be executed with the Dyn-HaMR environment, with CWD = ``<repo>/dyn-hamr``::

    /video_check/data/Dyn-HaMR-Vipe/envs/dynhamr/bin/python \
        <project>/scripts/convert_dynhamr_out.py \
        --run_dir <hydra_run_dir> --out_path predictions/dynhamr/<uid>.npz \
        --uid <uid> --task <task>

It reads:
- ``<run_dir>/smooth_fit/*_world_results.npz``   -> optimized MANO params + camera

and runs the Dyn-HaMR MANO model (exactly as ``run_opt.py`` constructs it) to
obtain world-frame 21-joint hand positions, mapped to the canonical MANO joint
layout used by ``ego_eval``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ego_eval.methods.prediction_io import PredictionIO, save_prediction  # noqa: E402

# Dyn-HaMR emits joints in OpenPose-21 order; convert to canonical MANO order
# (wrist, index, middle, pinky, ring, thumb - each finger contiguous, tip last).
_OPENPOSE_TO_MANO = [
    0,                      # wrist
    5, 6, 7, 8,             # index
    9, 10, 11, 12,          # middle
    17, 18, 19, 20,         # pinky
    13, 14, 15, 16,         # ring
    1, 2, 3, 4,             # thumb
]


def build_hand_model(repo_root: str, batch_size: int, data_cfg: str = "video_vipe"):
    """Construct the MANO model exactly like run_opt.py does."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from body_model import MANO  # noqa: E402  (needs cwd=<repo>/dyn-hamr)
    from util.loaders import resolve_cfg_paths  # noqa: E402

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    conf_dir = os.path.join(repo_root, "confs")
    with initialize_config_dir(config_dir=conf_dir, version_base=None):
        cfg = compose(config_name="config", overrides=[f"data={data_cfg}"])
    cfg = resolve_cfg_paths(cfg)
    cfg.paths.base_dir = os.path.abspath(os.path.join(repo_root, "../"))
    mano_cfg = {k.lower(): v for k, v in dict(cfg.MANO).items()}
    print("MANO cfg:", mano_cfg)
    hand_model = MANO(batch_size=batch_size, pose2rot=True, **mano_cfg)
    hand_model.eval()
    return hand_model


def mano_joints_world(hand_model, res: dict) -> tuple:
    """Run MANO forward on world params; return (joints_per_track, is_right).

    joints: (B, T, 21, 3) canonical MANO order, world frame.
    Mirrors the (B,T) hand tracks exactly like body_model/utils.py:run_mano,
    including the x-flip for left hands.
    """
    trans = torch.from_numpy(res["trans"]).float()             # (B, T, 3)
    root_orient = torch.from_numpy(res["root_orient"]).float()  # (B, T, 3)
    pose_body = torch.from_numpy(res["pose_body"]).float()      # (B, T, 15, 3)
    betas = torch.from_numpy(res["betas"]).float()              # (B, 10)
    is_right = torch.from_numpy(res["is_right"]).float()        # (B, T)
    B, T, _ = trans.shape

    with torch.no_grad():
        mano_out = hand_model(
            hand_pose=pose_body.reshape(B * T, -1),
            betas=betas.unsqueeze(1).expand(B, T, -1).reshape(B * T, -1),
            global_orient=root_orient.reshape(B * T, -1),
            transl=trans.reshape(B * T, -1),
        )
    joints = mano_out.joints.reshape(B, T, -1, 3)               # OpenPose-21

    # left hand = mirrored right-hand MANO (same as Dyn-HaMR's run_mano:
    # body_model/utils.py flips ONLY the x axis, not a full point inversion)
    sign = (2 * is_right - 1).view(B, T, 1, 1)
    joints = joints.clone()
    joints[..., 0] = joints[..., 0] * sign.squeeze(-1)

    # OpenPose-21 -> canonical MANO-21
    joints = joints[:, :, _OPENPOSE_TO_MANO, :]
    return joints.numpy(), is_right.numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True, help="hydra run dir of a Dyn-HaMR run")
    ap.add_argument("--repo_root", required=True, help="path to <Dyn-HaMR>/dyn-hamr")
    ap.add_argument("--out_path", required=True)
    ap.add_argument("--uid", required=True)
    ap.add_argument("--task", default="")
    ap.add_argument("--focal", type=float, default=736.6339)
    ap.add_argument("--data_cfg", default="video_vipe",
                    help="hydra data config used when the run was produced "
                         "(video_vipe or video_driod)")
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run_dir)

    # ---- load world results first (needed for both camera and hands) ----- #
    res_files = sorted(glob.glob(os.path.join(run_dir, "smooth_fit", "*_world_results.npz")))
    if not res_files:
        raise FileNotFoundError(f"no world_results.npz under {run_dir}/smooth_fit")
    # multiple files are optimizer checkpoints (different stages); the last one
    # is the final smooth_fit result (same convention as run_vis.py)
    res = dict(np.load(res_files[-1], allow_pickle=True))
    print(f"[convert] using {os.path.basename(res_files[-1])}")

    B, T = res["trans"].shape[:2]

    # ---- camera trajectory ------------------------------------------------ #
    # Use optimized cam_R/cam_t from world_results.npz instead of the raw
    # cameras.json (which contains unoptimized DROID-SLAM estimates).
    # cam_R: (B, T, 3, 3) world-to-camera rotation, already in OpenCV
    #        convention (x-right, y-down, z-forward).
    # cam_t: (B, T, 3)     world-to-camera translation.
    # Both share the same optimized world frame as the MANO parameters.
    cam_R = np.asarray(res["cam_R"][0], dtype=np.float64)   # (T, 3, 3) w2c
    cam_t = np.asarray(res["cam_t"][0], dtype=np.float64)   # (T, 3)
    T_cam = cam_R.shape[0]

    # Convert Dyn-HaMR's reprojection convention (p_cam = cam_R @ p_w + cam_t)
    # to our unified T_world_cam convention (p_cam = (p_w - c) @ R_c2w):
    #   R_c2w = cam_R^T          (camera-to-world rotation)
    #   c     = -cam_R^T @ cam_t (camera center in world frame)
    T_world_cam = np.zeros((T_cam, 4, 4), dtype=np.float64)
    T_world_cam[:, :3, :3] = np.transpose(cam_R, (0, 2, 1))
    for t in range(T_cam):
        T_world_cam[t, :3, 3] = -cam_R[t].T @ cam_t[t]
    T_world_cam[:, 3, 3] = 1.0

    # ---- hand parameters --------------------------------------------------- #
    print(f"[convert] tracks B={B}, frames T={T}, cam frames={T_cam}")

    if T_cam < T:
        # The optimized camera may have fewer frames than the track length;
        # pad the trajectory with the last pose.
        pad = np.repeat(T_world_cam[-1:], T - T_cam, axis=0)
        T_world_cam = np.concatenate([T_world_cam, pad], axis=0)
        print(f"[convert] padded camera trajectory {T_cam} -> {T} frames")
        T_cam = T

    left_joints = np.zeros((T_cam, 21, 3), dtype=np.float64)
    right_joints = np.zeros((T_cam, 21, 3), dtype=np.float64)
    left_valid = np.zeros(T_cam, dtype=bool)
    right_valid = np.zeros(T_cam, dtype=bool)

    if B > 0:
        # per-frame visibility per track (batch index order)
        track_info_path = os.path.join(run_dir, "track_info.json")
        vis_by_index: dict[int, np.ndarray] = {}
        if os.path.exists(track_info_path):
            ti = json.load(open(track_info_path))
            for _tid, td in ti.get("tracks", {}).items():
                vm = np.asarray(td["vis_mask"], dtype=bool)
                vis_by_index[int(td["index"])] = vm

        # build the model with a batch size matching the chunk lengths
        hand_model = build_hand_model(os.path.abspath(args.repo_root),
                                      batch_size=B * T, data_cfg=args.data_cfg)
        joints, is_right = mano_joints_world(hand_model, res)  # (B,T,21,3)

        n = min(T, T_cam)
        for b in range(B):
            # per-track handedness: majority vote over the track
            track_right = float(is_right[b].mean()) > 0.5
            # frames where this track carries a detection
            if b in vis_by_index:
                vm = vis_by_index[b]
                valid_b = np.zeros(T_cam, dtype=bool)
                m = min(len(vm), T_cam)
                valid_b[:m] = vm[:m]
            else:
                valid_b = np.linalg.norm(res["trans"][b, :n], axis=1) > 0
                valid_b = np.pad(valid_b, (0, max(0, T_cam - n)))
            valid_b[:n] &= np.linalg.norm(res["trans"][b, :n], axis=1) > 0
            valid_b[n:] = False
            if track_right:
                right_joints[valid_b] = joints[b][valid_b]
                right_valid |= valid_b
            else:
                left_joints[valid_b] = joints[b][valid_b]
                left_valid |= valid_b

    intrins = np.asarray(res.get("intrins"), dtype=np.float64)
    if intrins is not None and intrins.shape[-1] >= 4:
        intr = np.array([[intrins[0], 0, intrins[2]],
                         [0, intrins[1], intrins[3]],
                         [0, 0, 1.0]])
    else:
        intr = np.array([[args.focal, 0, 960.0],
                         [0, args.focal, 540.0],
                         [0, 0, 1.0]])

    pred = PredictionIO(
        frames=np.arange(T_cam, dtype=np.int64),
        left_joints_world=left_joints,
        right_joints_world=right_joints,
        left_valid=left_valid,
        right_valid=right_valid,
        T_world_cam=T_world_cam,
        intrinsic=intr,
        meta={"method": "dynhamr", "uid": args.uid, "task": args.task},
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    save_prediction(pred, args.out_path)
    print(f"[convert] saved {args.out_path} "
          f"(L valid={int(left_valid.sum())}, R valid={int(right_valid.sum())})")


if __name__ == "__main__":
    main()
