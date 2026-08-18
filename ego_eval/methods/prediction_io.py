"""Unified prediction format shared by all method runners and the evaluator.

Each method, for each episode, saves a single ``.npz`` with the fields below.
Coordinates are in metres; joints follow the MANO 21-joint layout.

Fields
------
``frames``              (M,) int    video frame index for each predicted row
``left_joints_world``   (M, 21, 3)  left hand joints in the *method's world frame*
``right_joints_world``  (M, 21, 3)
``left_valid``          (M,) bool   hand detected/reconstructed in that frame
``right_valid``         (M,) bool
``T_world_cam``         (M, 4, 4)   OPTIONAL predicted camera poses (world <- cam),
                                    in the *same* world frame as the joints.
                                    Present only if the method estimates camera motion.
``intrinsic``           (3, 3)      camera intrinsics used (for reference)
``meta``                dict-ish, stored as JSON string under key ``meta_json``

Important
---------
A method's world frame generally differs from EgoDex's ARKit world frame by a
Sim(3) transform (rotation/translation/scale). The evaluator therefore aligns
predictions to GT with Sim(3) before computing world-frame errors.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

SIDE_KEYS = {"left": "left_joints_world", "right": "right_joints_world"}
SIDE_VALID = {"left": "left_valid", "right": "right_valid"}


@dataclass
class PredictionIO:
    """In-memory representation of a method's prediction for one episode."""

    frames: np.ndarray                    # (M,) int
    left_joints_world: np.ndarray         # (M, 21, 3)
    right_joints_world: np.ndarray        # (M, 21, 3)
    left_valid: np.ndarray                # (M,) bool
    right_valid: np.ndarray               # (M,) bool
    T_world_cam: np.ndarray | None = None  # (M, 4, 4) optional
    intrinsic: np.ndarray | None = None    # (3, 3)
    meta: dict | None = None

    @property
    def num_frames(self) -> int:
        return int(self.frames.shape[0])


def save_prediction(pred: PredictionIO, path: str) -> None:
    """Save a prediction to ``path`` (.npz)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = {
        "frames": np.asarray(pred.frames, dtype=np.int64),
        "left_joints_world": np.asarray(pred.left_joints_world, dtype=np.float64),
        "right_joints_world": np.asarray(pred.right_joints_world, dtype=np.float64),
        "left_valid": np.asarray(pred.left_valid, dtype=bool),
        "right_valid": np.asarray(pred.right_valid, dtype=bool),
    }
    if pred.T_world_cam is not None:
        arrays["T_world_cam"] = np.asarray(pred.T_world_cam, dtype=np.float64)
    if pred.intrinsic is not None:
        arrays["intrinsic"] = np.asarray(pred.intrinsic, dtype=np.float64)
    if pred.meta is not None:
        arrays["meta_json"] = np.array(json.dumps(pred.meta))
    np.savez_compressed(path, **arrays)


def load_prediction(path: str) -> PredictionIO:
    """Load a prediction from ``path`` (.npz)."""
    with np.load(path, allow_pickle=False) as z:
        meta = None
        if "meta_json" in z.files:
            try:
                meta = json.loads(str(z["meta_json"]))
            except Exception:
                meta = None
        return PredictionIO(
            frames=z["frames"],
            left_joints_world=z["left_joints_world"],
            right_joints_world=z["right_joints_world"],
            left_valid=z["left_valid"],
            right_valid=z["right_valid"],
            T_world_cam=z["T_world_cam"] if "T_world_cam" in z.files else None,
            intrinsic=z["intrinsic"] if "intrinsic" in z.files else None,
            meta=meta,
        )


def prediction_path(pred_root: str, method: str, uid: str) -> str:
    """Canonical path for a method's prediction of an episode."""
    return os.path.join(pred_root, method, f"{uid}.npz")
