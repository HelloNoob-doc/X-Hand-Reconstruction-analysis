"""Run HandFlow on EgoDex episodes and emit the unified prediction format.

This script drives HandFlow's own video pipeline (Online HaMeR detection +
FM Denoiser → MANO parameters → ViPE SLAM for camera poses) via subprocess,
then converts the per-hand outputs into a single unified ``.npz`` prediction.

HandFlow processes one hand at a time (``--side right`` / ``--side left``);
for each episode we run both sides and merge the results.

Usage::

    /video_check/data/envs/ego_eval/bin/python scripts/run_handflow.py \\
        --egodex_root data/egodex/test \\
        --handflow_root /video_check/data/lyc/HandFlow \\
        --fm_ckpt /video_check/data/lyc/HandFlow/weights/handflow_denoiser.pt \\
        --out_root predictions \\
        --task wipe_kitchen_surfaces --uid wipe_kitchen_surfaces__0 \\
        --max_frames 300 --gpu 2

Per episode it:
1. optionally trims the video to ``--max_frames``
2. runs HandFlow ``demo.py`` (via wrapper) for right hand → ``<work>/right.npz``
3. runs HandFlow ``demo.py`` (via wrapper) for left  hand → ``<work>/left.npz``
4. converts both npz files into ``<out_root>/handflow/<uid>.npz``
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ego_eval.egodex.dataset import list_episodes  # noqa: E402
from ego_eval.methods.prediction_io import prediction_path  # noqa: E402

DEFAULT_HANDFLOW_ROOT = "/video_check/data/lyc/HandFlow"
DEFAULT_ENV_ROOT = "/video_check/data/envs"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _trim_video(src: str, dst: str, max_frames: int) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-i", src, "-frames:v", str(int(max_frames)),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", dst]
    subprocess.run(cmd, check=True)


def _build_env(env_root: str, gpu: int) -> dict:
    """Build subprocess env vars for the handflow conda environment."""
    env = os.path.join(env_root, "handflow")
    env_vars = os.environ.copy()
    visible = env_vars.get("CUDA_VISIBLE_DEVICES")
    env_vars.update({
        "PATH": f"{os.path.join(env, 'bin')}:{env_vars.get('PATH', '')}",
        "CONDA_PREFIX": env,
        "HF_HOME": os.path.join(env_root, "cache", "huggingface"),
        "CUDA_VISIBLE_DEVICES": visible if visible else str(gpu),
        "MANO_ROOT": env_vars.get("MANO_ROOT",
            "/video_check/data/Dyn-HaMR-Vipe/Dyn-HaMR-vipe/_DATA/data/mano"),
        "HAMER_ROOT": env_vars.get("HAMER_ROOT",
            "/video_check/data/Dyn-HaMR-Vipe/Dyn-HaMR-vipe"),
        "HAMER_CKPT": env_vars.get("HAMER_CKPT",
            "/video_check/data/Dyn-HaMR-Vipe/Dyn-HaMR-vipe/_DATA/hamer_ckpts/checkpoints/hamer.ckpt"),
        "HANDFLOW_NORMALIZATION_STATS": env_vars.get(
            "HANDFLOW_NORMALIZATION_STATS",
            "/video_check/data/lyc/HandFlow/weights/normalization_stats.npz"),
        "DETECTOR_CKPT": env_vars.get("DETECTOR_CKPT",
            "/video_check/data/lyc/HandFlow/third_party/hamer/pretrained_models/detector.pt"),
    })
    return env_vars


def run_handflow_side(uid: str, mp4: str, work_dir: str, side: str,
                      handflow_root: str, env_root: str, fm_ckpt: str,
                      focal: float, gpu: int) -> None:
    """Run HandFlow demo.py for one hand side via the wrapper script."""
    py = os.path.join(env_root, "handflow", "bin", "python")
    wrapper = os.path.join(_PROJECT_ROOT, "scripts", "handflow_demo_wrapper.py")
    output_dir = os.path.join(work_dir, side)
    save_npz = os.path.join(work_dir, f"{side}.npz")
    os.makedirs(output_dir, exist_ok=True)

    cmd = [
        py, wrapper,
        "--input", mp4,
        "--fm_ckpt", fm_ckpt,
        "--intrinsics", f"{focal},{focal},960.0,540.0",
        "--side", side,
        "--output_dir", output_dir,
        "--save_npz", save_npz,
    ]
    env_vars = _build_env(env_root, gpu)

    log_path = os.path.join(work_dir, f"run_{side}.log")
    with open(log_path, "ab") as logf:
        proc = subprocess.run(cmd, env=env_vars,
                              stdout=logf, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(
            f"HandFlow ({side}) failed (rc={proc.returncode}); see {log_path}")


def convert(work_dir: str, out_path: str, uid: str, task: str,
            env_root: str, focal: float) -> None:
    """Convert per-hand HandFlow npz files to unified prediction format."""
    py = os.path.join(env_root, "handflow", "bin", "python")
    conv = os.path.join(_PROJECT_ROOT, "scripts", "convert_handflow_out.py")
    cmd = [
        py, conv,
        "--work_dir", work_dir,
        "--out_path", out_path,
        "--uid", uid,
        "--task", task,
        "--focal", str(focal),
    ]
    env_vars = _build_env(env_root, gpu=0)  # GPU not needed for conversion
    proc = subprocess.run(cmd, env=env_vars)
    if proc.returncode != 0:
        raise RuntimeError(f"conversion failed for {uid}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--egodex_root", required=True)
    ap.add_argument("--handflow_root", default=DEFAULT_HANDFLOW_ROOT)
    ap.add_argument("--env_root", default=DEFAULT_ENV_ROOT)
    ap.add_argument("--fm_ckpt", required=True,
                    help="path to handflow_denoiser.pt checkpoint")
    ap.add_argument("--out_root", default="predictions")
    ap.add_argument("--task", default=None)
    ap.add_argument("--uid", default=None)
    ap.add_argument("--uid_file", default=None,
                    help="text file with one episode uid per line")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--focal", type=float, default=736.6339)
    ap.add_argument("--cleanup_after", action="store_true",
                    help="remove per-episode work dir after successful conversion")
    args = ap.parse_args()

    args.out_root = os.path.abspath(args.out_root)
    args.egodex_root = os.path.abspath(args.egodex_root)

    episodes = list_episodes(args.egodex_root,
                             tasks=[args.task] if args.task else None)
    if args.uid is not None:
        episodes = [e for e in episodes if e.uid == args.uid]
    if args.uid_file is not None:
        with open(args.uid_file) as f:
            wanted = {ln.strip() for ln in f if ln.strip()}
        episodes = [e for e in episodes if e.uid in wanted]
    if args.limit is not None:
        episodes = episodes[: args.limit]

    print(f"[run_handflow] {len(episodes)} episode(s) to process")
    for ep in episodes:
        out_path = prediction_path(args.out_root, "handflow", ep.uid)
        if os.path.exists(out_path):
            print(f"[skip] {ep.uid} (exists)")
            continue
        work_dir = os.path.join(args.out_root, "handflow_work", ep.uid)
        os.makedirs(work_dir, exist_ok=True)

        mp4 = ep.mp4_path
        if args.max_frames is not None:
            trimmed = os.path.join(work_dir, "trimmed.mp4")
            if not os.path.exists(trimmed):
                _trim_video(ep.mp4_path, trimmed, args.max_frames)
            mp4 = trimmed

        print(f"[run] {ep.uid}  ({mp4})")
        try:
            # Run both hands
            for side in ("right", "left"):
                side_npz = os.path.join(work_dir, f"{side}.npz")
                if not os.path.exists(side_npz):
                    run_handflow_side(
                        ep.uid, mp4, work_dir, side,
                        args.handflow_root, args.env_root, args.fm_ckpt,
                        args.focal, args.gpu,
                    )
                else:
                    print(f"  [skip {side}] already exists")

            # Convert to unified format
            convert(work_dir, out_path, ep.uid, ep.task,
                    args.env_root, args.focal)
            print(f"[ok] saved {out_path}")

        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] {ep.uid}: {exc}")
            continue

        if args.cleanup_after:
            import shutil
            shutil.rmtree(work_dir, ignore_errors=True)
            print(f"[cleanup] removed work dir for {ep.uid}")


if __name__ == "__main__":
    main()
