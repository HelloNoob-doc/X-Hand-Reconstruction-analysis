"""EgoDex dataset loading and ground-truth extraction.

EgoDex structure (per `apple/ml-egodex`)::

    test/
    ├── task_a/
    │   ├── 0.hdf5     # paired with 0.mp4
    │   ├── 0.mp4
    │   └── ...
    └── ...

Each HDF5 contains::

    camera/intrinsic           # (3, 3)
    transforms/camera          # (N, 4, 4)  world <- cam  (ARKit world frame)
    transforms/leftHand        # (N, 4, 4)
    transforms/rightHand       # (N, 4, 4)
    transforms/<64 more joints>
    confidences/<joint>        # (N,)  optional

All transforms are expressed in the ARKit origin (world) frame, which is
stationary within an episode but not consistent across episodes.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field

import numpy as np

from .joints import JointMap, build_joint_map

SIDES = ("left", "right")


@dataclass
class Episode:
    """A single EgoDex episode (one mp4 + one hdf5)."""

    hdf5_path: str
    mp4_path: str
    task: str
    index: int

    @property
    def uid(self) -> str:
        return f"{self.task}__{self.index}"


def list_episodes(data_root: str, tasks: list[str] | None = None) -> list[Episode]:
    """Discover episodes under ``data_root`` (e.g. ``.../egodex/test``).

    Args:
        data_root: path containing task sub-folders.
        tasks: optional whitelist of task folder names.

    Returns:
        Sorted list of :class:`Episode`.
    """
    episodes: list[Episode] = []
    for task_dir in sorted(glob.glob(os.path.join(data_root, "*"))):
        if not os.path.isdir(task_dir):
            continue
        task = os.path.basename(task_dir)
        if tasks is not None and task not in tasks:
            continue
        for hdf5 in sorted(glob.glob(os.path.join(task_dir, "*.hdf5"))):
            base = hdf5[: -len(".hdf5")]
            mp4 = base + ".mp4"
            if not os.path.exists(mp4):
                continue
            try:
                idx = int(os.path.basename(base))
            except ValueError:
                idx = -1
            episodes.append(Episode(hdf5_path=hdf5, mp4_path=mp4, task=task, index=idx))
    episodes.sort(key=lambda e: (e.task, e.index))
    return episodes


@dataclass
class EpisodeGT:
    """Ground truth for one episode, in MANO joint layout.

    Attributes:
        intrinsic: (3, 3) camera intrinsics.
        T_world_cam: (N, 4, 4) camera poses, world <- cam.
        cam_centers_world: (N, 3).
        hand_joints_world: (N, 2, 21, 3) left/right MANO joints in world frame;
            NaN where the EgoDex skeleton has no matching joint.
        hand_valid: (N, 2) bool, whether the hand is observed (conf > 0).
        confidences: (N, 2) wrist confidence in [0, 1].
        joint_map: per-side JointMap used for the extraction.
        n_frames: number of frames.
    """

    intrinsic: np.ndarray
    T_world_cam: np.ndarray
    cam_centers_world: np.ndarray
    hand_joints_world: np.ndarray
    hand_valid: np.ndarray
    confidences: np.ndarray
    joint_map: dict = field(default_factory=dict)
    n_frames: int = 0


def _read_transforms(h5, names: list[str]) -> np.ndarray:
    """Stack a list of transform datasets -> (N, len(names), 4, 4)."""
    arrays = []
    for name in names:
        arrays.append(np.asarray(h5[f"transforms/{name}"], dtype=np.float64))
    return np.stack(arrays, axis=1)


def load_episode_gt(
    episode: Episode,
    conf_thresh: float = 0.0,
    max_frames: int | None = None,
) -> EpisodeGT:
    """Load ground truth for an episode.

    Args:
        episode: the episode to load.
        conf_thresh: a frame/hand is valid only if wrist confidence exceeds this.
        max_frames: if set, truncate to the first ``max_frames`` frames.

    Returns:
        :class:`EpisodeGT`.
    """
    import h5py

    with h5py.File(episode.hdf5_path, "r") as h5:
        intrinsic = np.asarray(h5["camera/intrinsic"], dtype=np.float64)

        joint_names = list(h5["transforms"].keys())
        joint_map = {side: build_joint_map(joint_names, side) for side in SIDES}

        # camera poses
        T_world_cam = np.asarray(h5["transforms/camera"], dtype=np.float64)
        n_frames = T_world_cam.shape[0]
        if max_frames is not None:
            n_frames = min(n_frames, max_frames)
            T_world_cam = T_world_cam[:n_frames]

        cam_centers_world = T_world_cam[:, :3, 3].copy()

        # hand joints -> MANO layout
        hand_joints_world = np.full((n_frames, 2, 21, 3), np.nan, dtype=np.float64)
        hand_valid = np.zeros((n_frames, 2), dtype=bool)
        confidences = np.zeros((n_frames, 2), dtype=np.float64)

        for si, side in enumerate(SIDES):
            jm = joint_map[side]
            # read only the EgoDex joints we actually need
            needed = jm.mano_to_egodex[jm.mano_to_egodex >= 0]
            needed_names = [jm.egodex_names[i] for i in needed]
            data = _read_transforms(h5, needed_names)  # (N, K, 4, 4)
            data = data[:n_frames]
            positions = data[..., :3, 3]  # (N, K, 3)

            # scatter into MANO slots
            for mano_idx in range(21):
                eg_idx = jm.mano_to_egodex[mano_idx]
                if eg_idx < 0:
                    continue
                k = int(np.where(needed == eg_idx)[0][0])
                hand_joints_world[:, si, mano_idx, :] = positions[:, k, :]

            # wrist confidence -> validity
            wrist_name = f"{side}Hand"
            conf = np.ones(n_frames, dtype=np.float64)
            conf_key = f"confidences/{wrist_name}"
            if conf_key in h5:
                conf = np.asarray(h5[conf_key], dtype=np.float64)[:n_frames]
            confidences[:, si] = conf
            hand_valid[:, si] = conf > conf_thresh

    return EpisodeGT(
        intrinsic=intrinsic,
        T_world_cam=T_world_cam,
        cam_centers_world=cam_centers_world,
        hand_joints_world=hand_joints_world,
        hand_valid=hand_valid,
        confidences=confidences,
        joint_map=joint_map,
        n_frames=n_frames,
    )


def gt_hand_joints_cam(gt: EpisodeGT) -> np.ndarray:
    """Convert GT world-frame hand joints into the camera frame.

    Returns:
        (N, 2, 21, 3) joints in camera coordinates (OpenCV: z forward).
    """
    from ..geometry.transforms import se3_inverse, transform_points

    cam_T_world = se3_inverse(gt.T_world_cam)  # (N, 4, 4)
    out = np.full_like(gt.hand_joints_world, np.nan)
    for si in range(2):
        out[:, si] = transform_points(cam_T_world, gt.hand_joints_world[:, si])
    return out
