"""Post-hoc correction of existing dynhamr prediction npz files.

Applies the same two fixes as the patched convert_dynhamr_out.py, in a
mathematically equivalent form (verified identical on
wipe_kitchen_surfaces__0):

1. left hand joints: old code applied a full point inversion (x,y,z) * -1,
   the repo convention flips only x -> undo with L_new = diag(-1,1,1) @ L_old
2. camera frame: old T_world_cam keeps Dyn-HaMR's "y-up z-back" camera axes;
   convert to OpenCV "y-down z-forward" -> R_new = R_old @ diag(1,-1,-1),
   camera center unchanged.

Only valid frames of the hand arrays matter, but the flip is applied to all
rows (invalid rows carry zeros anyway).
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ego_eval.methods.prediction_io import PredictionIO, save_prediction  # noqa: E402

_FLIP_L = np.diag([1.0, -1.0, -1.0])  # old=-J, new=J*diag(-1,1,1) => new=old@diag(1,-1,-1)
_F = np.diag([1.0, -1.0, -1.0])       # y-up z-back -> y-down z-forward


def main() -> None:
    pred_dir = os.path.join(_PROJECT_ROOT, "predictions", "dynhamr")
    files = sorted(glob.glob(os.path.join(pred_dir, "*.npz")))
    print(f"[postfix] {len(files)} files")
    for path in files:
        d = dict(np.load(path, allow_pickle=True))
        left = np.asarray(d["left_joints_world"], dtype=np.float64)
        left = left @ _FLIP_L.T                      # (M,21,3)
        T = np.asarray(d["T_world_cam"], dtype=np.float64)
        if T.size:
            T = T.copy()
            T[:, :3, :3] = T[:, :3, :3] @ _F
        meta = d["meta"].item() if "meta" in d else {}
        meta["axis_fix"] = "2026-08-06: left-hand x-only flip + cam z-forward"
        pred = PredictionIO(
            frames=np.asarray(d["frames"]),
            left_joints_world=left,
            right_joints_world=np.asarray(d["right_joints_world"]),
            left_valid=np.asarray(d["left_valid"], dtype=bool),
            right_valid=np.asarray(d["right_valid"], dtype=bool),
            T_world_cam=T if T.size else None,
            intrinsic=np.asarray(d["intrinsic"]) if "intrinsic" in d else None,
            meta=meta,
        )
        save_prediction(pred, path)
    print("[postfix] done")


if __name__ == "__main__":
    main()
