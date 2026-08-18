"""Convert HandFlow per-hand npz outputs to the unified prediction format.

Must be executed inside the *handflow* conda environment so that
manopth and HandFlow's MANO FK utilities are importable.

Usage (normally invoked by run_handflow.py)::

    /video_check/data/envs/handflow/bin/python scripts/convert_handflow_out.py \\
        --work_dir predictions/handflow_work/make_sandwich__8 \\
        --out_path predictions/handflow/make_sandwich__8.npz \\
        --uid make_sandwich__8 --task make_sandwich --focal 736.6339
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

# --------------------------------------------------------------------------- #
# Project imports
# --------------------------------------------------------------------------- #
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# HandFlow project (for MANO FK)
_HANDFLOW_ROOT = os.environ.get("HANDFLOW_ROOT",
                                "/video_check/data/lyc/HandFlow")
if _HANDFLOW_ROOT not in sys.path:
    sys.path.insert(0, _HANDFLOW_ROOT)

from ego_eval.methods.prediction_io import PredictionIO, save_prediction  # noqa: E402
from utils.mano_utils import compute_joints_global, MANOForwardKinematics  # noqa: E402


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _load_hand_data(work_dir: str, side: str,
                    mano_fk, device) -> dict:
    """Load one hand's HandFlow npz and compute camera-space joints (m)."""
    npz_path = os.path.join(work_dir, f"{side}.npz")
    d = dict(np.load(npz_path, allow_pickle=True))

    pose = torch.as_tensor(d["pose"], dtype=torch.float32, device=device)
    betas_raw = torch.as_tensor(d["betas"], dtype=torch.float32, device=device)
    trans = torch.as_tensor(d["trans"], dtype=torch.float32, device=device)

    # betas shape varies by HandFlow version: (10,), (1,10), (T,10), or (1,T,10)
    # Normalise to (T, 10).
    T = pose.shape[0]
    if betas_raw.ndim == 1:
        betas_seq = betas_raw.unsqueeze(0).expand(T, -1)
    elif betas_raw.ndim == 3 and betas_raw.shape[0] == 1:
        # (1, T_b, 10) — per-window betas; take the average or first frame
        betas_seq = betas_raw[0, :T] if betas_raw.shape[1] >= T else \
                    betas_raw[0, 0].unsqueeze(0).expand(T, -1)
    elif betas_raw.shape[0] == 1:
        betas_seq = betas_raw[0].unsqueeze(0).expand(T, -1)
    else:
        betas_seq = betas_raw[:T]

    sides = [side] * T

    # (T, 21, 3) in metres, camera frame
    joints_cam = compute_joints_global(
        pose, betas_seq, trans, sides, mano_fk
    )

    c2w = np.asarray(d["c2w"], dtype=np.float64)   # (T, 4, 4)
    valid = np.asarray(d["pred_valid"]).astype(bool)

    return dict(joints_cam=joints_cam, c2w=c2w, valid=valid, T=T)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work_dir", required=True,
                    help="dir containing right.npz and left.npz from HandFlow")
    ap.add_argument("--out_path", required=True)
    ap.add_argument("--uid", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--focal", type=float, default=736.6339)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # MANO model path: prefer env var, fall back to HandFlow config default
    mano_root = os.environ.get("MANO_ROOT", "")
    if not mano_root:
        raise RuntimeError(
            "MANO_ROOT env var not set; export MANO_ROOT=/path/to/mano")

    mano_fk = MANOForwardKinematics(mano_root, device)

    # Load both hands
    right = _load_hand_data(args.work_dir, "right", mano_fk, device)
    left  = _load_hand_data(args.work_dir, "left",  mano_fk, device)

    # Align frame counts (take minimum across both hands + c2w)
    T = min(right["T"], left["T"],
            right["c2w"].shape[0], left["c2w"].shape[0])

    right_joints_cam = right["joints_cam"][:T]   # (T, 21, 3) m
    left_joints_cam  = left["joints_cam"][:T]
    right_valid      = right["valid"][:T]
    left_valid       = left["valid"][:T]

    # Use right hand's c2w as the unified camera trajectory
    # (ViPE depends only on RGB frames, so both runs give the same result)
    c2w = right["c2w"][:T]   # (T, 4, 4)  world <- cam

    # Camera-space → world-space:  j_w = R·j_c + t
    R = c2w[:, :3, :3]            # (T, 3, 3)
    t = c2w[:, :3, 3:]            # (T, 3, 1)
    right_joints_world = np.einsum("tij,tnj->tni", R, right_joints_cam) + t.transpose(0, 2, 1)
    left_joints_world  = np.einsum("tij,tnj->tni", R, left_joints_cam)  + t.transpose(0, 2, 1)

    # T_world_cam stores c2w directly (same convention as GT and dynhamr).
    # The renderer uses: pc = (p_w - T[:3,3]) @ T[:3,:3], which recovers
    # camera-space coords when T = c2w and p_w = R_c2w @ p_c + t_c2w.
    T_world_cam = c2w.copy()

    # Intrinsic matrix (3×3)
    intrinsic = np.array([
        [args.focal, 0.0, 960.0],
        [0.0, args.focal, 540.0],
        [0.0, 0.0, 1.0],
    ])

    frames = np.arange(T, dtype=np.int64)

    pred = PredictionIO(
        frames=frames,
        left_joints_world=left_joints_world.astype(np.float64),
        right_joints_world=right_joints_world.astype(np.float64),
        left_valid=left_valid,
        right_valid=right_valid,
        T_world_cam=T_world_cam,
        intrinsic=intrinsic,
        meta={"method": "handflow", "uid": args.uid, "task": args.task},
    )
    save_prediction(pred, args.out_path)
    print(f"[convert_handflow] saved {args.out_path}  ({T} frames)")


if __name__ == "__main__":
    main()
