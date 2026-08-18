"""Salvage camera-only predictions for Dyn-HaMR runs where hand optimization
failed (no valid hand tracks) but DROID-SLAM produced a camera trajectory.

Hand validity flags are all False, so hand metrics skip these episodes while
trajectory metrics (ATE / rotation error / RPE) are still evaluated.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ego_eval.methods.prediction_io import PredictionIO, save_prediction  # noqa: E402

UIDS = [
    "assemble_disassemble_furniture_bench_desk__37",
    "assemble_disassemble_furniture_bench_stool__24",
    "assemble_disassemble_furniture_bench_stool__41",
    "assemble_disassemble_legos__14",
    "assemble_disassemble_legos__23",
    "wipe_screen__0",
]

WORK = os.path.join(_PROJECT_ROOT, "predictions", "dynhamr_work")
OUT = os.path.join(_PROJECT_ROOT, "predictions", "dynhamr")
FOCAL = 736.6339


def main() -> None:
    for uid in UIDS:
        cam_path = os.path.join(WORK, uid, "cameras.json")
        if not os.path.exists(cam_path):
            print(f"[skip] {uid}: no cameras.json")
            continue
        cam = json.load(open(cam_path))
        rot = np.asarray(cam["rotation"], dtype=np.float64).reshape(-1, 3, 3)
        trans = np.asarray(cam["translation"], dtype=np.float64)
        # Dyn-HaMR cameras.json uses "x right, y up, z back"; convert to
        # OpenCV "x right, y down, z forward": R' = R @ diag(1,-1,-1)
        rot = rot @ np.diag([1.0, -1.0, -1.0])
        T = rot.shape[0]
        T_world_cam = np.zeros((T, 4, 4), dtype=np.float64)
        T_world_cam[:, :3, :3] = rot
        T_world_cam[:, :3, 3] = trans
        T_world_cam[:, 3, 3] = 1.0

        intr = np.array([[FOCAL, 0, 960.0],
                         [0, FOCAL, 540.0],
                         [0, 0, 1.0]])
        pred = PredictionIO(
            frames=np.arange(T, dtype=np.int64),
            left_joints_world=np.zeros((T, 21, 3), dtype=np.float64),
            right_joints_world=np.zeros((T, 21, 3), dtype=np.float64),
            left_valid=np.zeros(T, dtype=bool),
            right_valid=np.zeros(T, dtype=bool),
            T_world_cam=T_world_cam,
            intrinsic=intr,
            meta={"method": "dynhamr", "uid": uid, "task": uid.rsplit("__", 1)[0],
                  "note": "camera-only; hand optimization failed (no valid tracks)"},
        )
        out_path = os.path.join(OUT, f"{uid}.npz")
        save_prediction(pred, out_path)
        print(f"[ok] {uid}: camera-only prediction, {T} frames -> {out_path}")


if __name__ == "__main__":
    main()
