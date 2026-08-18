"""Run HaWoR on EgoDex episodes and emit the unified prediction format.

This script must be executed with the HaWoR conda environment, e.g.::

    /video_check/data/envs/hawor/bin/python scripts/run_hawor.py \
        --egodex_root data/egodex/test \
        --hawor_root /video_check/data/lyc/do-as-i-do/reconstruction/modules/HaWoR \
        --out_root predictions \
        --task wipe_kitchen_surfaces --limit 2 --max_frames 300

It drives HaWoR's own video pipeline (detect/track -> camera-space hand
reconstruction -> masked DROID-SLAM -> motion infiller) and saves, per episode:

- world-frame 21-joint hand positions (MANO layout) for left & right hand
- the estimated camera trajectory ``T_world_cam`` (SLAM world <- cam)

Outputs are written to ``<out_root>/hawor/<episode_uid>.npz``.
"""

from __future__ import annotations

import argparse
import os
import sys
import types

import numpy as np

# Make the project importable when run from the repo root.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ego_eval.egodex.dataset import list_episodes  # noqa: E402
from ego_eval.methods.prediction_io import PredictionIO, save_prediction, prediction_path  # noqa: E402


# --------------------------------------------------------------------------- #
# HaWoR plumbing
# --------------------------------------------------------------------------- #
class HaWoRContext:
    """Holds imported HaWoR callables after repo setup."""

    def __init__(self, hawor_root: str):
        self.root = os.path.abspath(hawor_root)
        os.chdir(self.root)
        if self.root not in sys.path:
            sys.path.insert(0, self.root)

        from scripts.scripts_test_video.detect_track_video import detect_track_video
        from scripts.scripts_test_video.hawor_video import (
            hawor_motion_estimation,
            hawor_infiller,
        )
        import scripts.scripts_test_video.hawor_slam as slam_mod
        from scripts.scripts_test_video.hawor_slam import hawor_slam
        from hawor.utils.process import run_mano, run_mano_left
        from lib.eval_utils.custom_utils import load_slam_cam

        self.detect_track_video = detect_track_video
        self.hawor_motion_estimation = hawor_motion_estimation
        self.hawor_infiller = hawor_infiller
        self.slam_mod = slam_mod
        self.hawor_slam = hawor_slam
        self.run_mano = run_mano
        self.run_mano_left = run_mano_left
        self.load_slam_cam = load_slam_cam


def _densify_slam_traj(slam_path: str, n_frames: int) -> None:
    """Interpolate SLAM keyframe poses to per-frame poses, in-place.

    DROID-SLAM only stores *keyframes*; HaWoR's infiller however indexes the
    trajectory directly by frame id. We therefore slerp rotations and lerp
    translations onto every frame, bake the metric scale into the
    translations and rewrite the npz (original is kept as ``*_keyframes.npz``).
    traj layout is kept identical to the original: (t_c2w | quat xyzw).
    """
    data = dict(np.load(slam_path, allow_pickle=True))
    traj = np.asarray(data["traj"], dtype=np.float64)
    tstamp = np.asarray(data["tstamp"]).astype(np.int64)

    if len(traj) == n_frames and np.array_equal(tstamp, np.arange(n_frames)):
        return  # already dense

    from scipy.spatial.transform import Rotation, Slerp

    scale = float(data["scale"])
    t_c2w = traj[:, :3] * scale
    quat_xyzw = traj[:, 3:7]

    if len(traj) >= 2:
        times = tstamp.astype(np.float64)
        order = np.argsort(times, kind="stable")
        times, uniq_idx = np.unique(times[order], return_index=True)
        order = order[uniq_idx]
        rot = Rotation.from_quat(quat_xyzw[order])
        slerp = Slerp(times, rot)
        query = np.clip(np.arange(n_frames, dtype=np.float64),
                        times[0], times[-1])
        t_full = np.empty((n_frames, 3), dtype=np.float64)
        for d in range(3):
            t_full[:, d] = np.interp(query, times, t_c2w[order, d])
        quat_full = slerp(query).as_quat()  # (x,y,z,w)
    else:  # degenerate: single keyframe -> constant pose
        t_full = np.broadcast_to(t_c2w[0], (n_frames, 3)).copy()
        quat_full = np.broadcast_to(quat_xyzw[0], (n_frames, 4)).copy()

    if not os.path.exists(slam_path.replace(".npz", "_keyframes.npz")):
        os.replace(slam_path, slam_path.replace(".npz", "_keyframes.npz"))
    np.savez(slam_path,
             tstamp=np.arange(n_frames, dtype=np.int64),
             disps=data["disps"],
             traj=np.concatenate([t_full, quat_full], axis=1).astype(np.float32),
             img_focal=data["img_focal"],
             img_center=data["img_center"],
             scale=np.float32(1.0))
    print(f"[slam] densified {len(traj)} keyframes -> {n_frames} frames")


def _trim_video(src: str, dst: str, max_frames: int) -> None:
    """Copy at most ``max_frames`` frames from ``src`` into ``dst``."""
    import subprocess

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", src, "-frames:v", str(int(max_frames)),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", dst,
    ]
    subprocess.run(cmd, check=True)


def run_episode(ctx: HaWoRContext, mp4_path: str, focal: float,
                work_dir: str, static_camera: bool = False):
    """Run the full HaWoR pipeline for one episode.

    Returns:
        dict with keys: left_joints, right_joints (T,21,3) world frame,
        left_valid, right_valid (T,), T_world_cam (T,4,4) or None.
    """
    import torch

    os.makedirs(work_dir, exist_ok=True)
    video_path = os.path.join(work_dir, "video.mp4")
    if not os.path.exists(video_path):
        # symlink is fine; ffmpeg follows it
        os.symlink(os.path.abspath(mp4_path), video_path)

    args = types.SimpleNamespace(
        video_path=video_path,
        img_focal=float(focal),
        input_type="file",
        checkpoint=os.path.join(ctx.root, "weights/hawor/checkpoints/hawor.ckpt"),
        infiller_weight=os.path.join(ctx.root, "weights/hawor/checkpoints/infiller.pt"),
        static_camera=static_camera,
    )

    # 1) detect + track
    start_idx, end_idx, seq_folder, imgfiles = ctx.detect_track_video(args)
    n_frames = len(imgfiles)

    # 2) camera-space hand reconstruction + masks
    frame_chunks_all, img_focal = ctx.hawor_motion_estimation(args, start_idx, end_idx, seq_folder)

    # 3) masked SLAM (world camera trajectory)
    slam_path = os.path.join(seq_folder, f"SLAM/hawor_slam_w_scale_{start_idx}_{end_idx}.npz")
    if not static_camera:
        # patch the module-level `video_folder` expected by hawor_slam
        ctx.slam_mod.video_folder = seq_folder
        if not os.path.exists(slam_path):
            ctx.hawor_slam(args, start_idx, end_idx)
        _densify_slam_traj(slam_path, n_frames)
        R_w2c, t_w2c, R_c2w, t_c2w = ctx.load_slam_cam(slam_path)
    else:
        R_c2w = torch.eye(3).repeat(n_frames, 1, 1)
        t_c2w = torch.zeros(n_frames, 3)

    # 4) world-space hand motion (with infiller)
    pred_trans, pred_rot, pred_hand_pose, pred_betas, pred_valid = ctx.hawor_infiller(
        args, start_idx, end_idx, frame_chunks_all, args.static_camera
    )
    # cached reruns (joblib.load of world_space_res.pth) may return numpy arrays
    pred_trans = torch.as_tensor(pred_trans)
    pred_rot = torch.as_tensor(pred_rot)
    pred_hand_pose = torch.as_tensor(pred_hand_pose)
    pred_betas = torch.as_tensor(pred_betas)
    pred_valid = torch.as_tensor(np.asarray(pred_valid))

    # 5) MANO forward -> 21 joints (world frame)
    T = pred_trans.shape[1]
    r = ctx.run_mano(
        pred_trans[1:2], pred_rot[1:2], pred_hand_pose[1:2], betas=pred_betas[1:2]
    )
    l = ctx.run_mano_left(
        pred_trans[0:1], pred_rot[0:1], pred_hand_pose[0:1], betas=pred_betas[0:1]
    )
    right_joints = r["joints"][0].detach().cpu().numpy()  # (T,21,3)
    left_joints = l["joints"][0].detach().cpu().numpy()   # (T,21,3)

    left_valid = (pred_valid[0].numpy() > 0)
    right_valid = (pred_valid[1].numpy() > 0)

    # camera trajectory world <- cam
    T_world_cam = None
    if not static_camera:
        T_world_cam = np.zeros((T, 4, 4), dtype=np.float64)
        R = R_c2w[:T].detach().cpu().numpy()
        t = t_c2w[:T].detach().cpu().numpy()
        T_world_cam[:, :3, :3] = R
        T_world_cam[:, :3, 3] = t
        T_world_cam[:, 3, 3] = 1.0

    return {
        "left_joints": left_joints,
        "right_joints": right_joints,
        "left_valid": left_valid,
        "right_valid": right_valid,
        "T_world_cam": T_world_cam,
        "n_frames": n_frames,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--egodex_root", required=True)
    ap.add_argument("--hawor_root", required=True)
    ap.add_argument("--out_root", default="predictions")
    ap.add_argument("--task", default=None, help="only run this task folder")
    ap.add_argument("--uid", default=None, help="only run this episode uid (task__idx)")
    ap.add_argument("--uid_file", default=None,
                    help="text file with one episode uid per line")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_frames", type=int, default=None,
                    help="trim videos to this many frames (for quick runs)")
    ap.add_argument("--focal", type=float, default=736.6339,
                    help="camera focal length (EgoDex default)")
    ap.add_argument("--static_camera", action="store_true",
                    help="skip SLAM; hands stay in camera frame")
    ap.add_argument("--keep_work", action="store_true",
                    help="keep per-episode working dirs (default: cleanup)")
    args = ap.parse_args()

    # resolve relative paths *before* HaWoRContext chdir's away from the CWD
    args.egodex_root = os.path.abspath(args.egodex_root)
    args.out_root = os.path.abspath(args.out_root)

    ctx = HaWoRContext(args.hawor_root)

    episodes = list_episodes(args.egodex_root, tasks=[args.task] if args.task else None)
    if args.uid is not None:
        episodes = [e for e in episodes if e.uid == args.uid]
    if args.uid_file is not None:
        with open(args.uid_file) as f:
            wanted = {ln.strip() for ln in f if ln.strip()}
        episodes = [e for e in episodes if e.uid in wanted]
    if args.limit is not None:
        episodes = episodes[: args.limit]

    print(f"[run_hawor] {len(episodes)} episode(s) to process")
    for ep in episodes:
        out_path = prediction_path(args.out_root, "hawor", ep.uid)
        if os.path.exists(out_path):
            print(f"[skip] {ep.uid} (exists)")
            continue
        work_dir = os.path.join(args.out_root, "hawor_work", ep.uid)
        print(f"[run] {ep.uid}  ({ep.mp4_path})")
        try:
            mp4 = ep.mp4_path
            if args.max_frames is not None:
                trimmed = os.path.join(work_dir, "trimmed.mp4")
                _trim_video(ep.mp4_path, trimmed, args.max_frames)
                mp4 = trimmed
            res = run_episode(ctx, mp4, args.focal, work_dir, args.static_camera)

            frames = np.arange(res["n_frames"], dtype=np.int64)
            pred = PredictionIO(
                frames=frames,
                left_joints_world=res["left_joints"],
                right_joints_world=res["right_joints"],
                left_valid=res["left_valid"],
                right_valid=res["right_valid"],
                T_world_cam=res["T_world_cam"],
                intrinsic=np.array([[args.focal, 0, 960.0],
                                    [0, args.focal, 540.0],
                                    [0, 0, 1.0]]),
                meta={"method": "hawor", "uid": ep.uid, "task": ep.task},
            )
            save_prediction(pred, out_path)
            print(f"[ok] saved {out_path}")
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] {ep.uid}: {exc}")
        finally:
            if not args.keep_work and os.path.isdir(work_dir):
                import shutil
                shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
