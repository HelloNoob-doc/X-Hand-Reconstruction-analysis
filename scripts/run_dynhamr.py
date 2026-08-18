"""Run Dyn-HaMR (VIPE variant) on EgoDex episodes and emit unified predictions.

This script orchestrates the Dyn-HaMR pipeline as a subprocess (it must run
inside its own environment) and then converts the outputs with
``convert_dynhamr_out.py``.

Usage::

    /video_check/data/envs/ego_eval/bin/python scripts/run_dynhamr.py \
        --egodex_root data/egodex/test --out_root predictions \
        --task wipe_kitchen_surfaces --uid wipe_kitchen_surfaces__0 \
        --max_frames 300 --gpu 2

Per episode it:
1. stages the video (optionally trimmed) at ``<staging>/videos/<uid>.mp4``
2. runs ``run_opt.py data=video_vipe`` with hydra overrides so that all
   intermediate artifacts land under ``--staging`` and the final log under
   ``<out_root>/dynhamr_work/<uid>``
3. converts ``cameras.json`` + ``smooth_fit/*_world_results.npz`` into
   ``<out_root>/dynhamr/<uid>.npz`` (unified prediction format)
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

DEFAULT_DYNHAMR_ROOT = "/video_check/data/Dyn-HaMR-Vipe/Dyn-HaMR-vipe"
DEFAULT_ENV_ROOT = "/video_check/data/Dyn-HaMR-Vipe"


def _trim_video(src: str, dst: str, max_frames: int) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-i", src, "-frames:v", str(int(max_frames)),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", dst]
    subprocess.run(cmd, check=True)


def run_pipeline(uid: str, mp4: str, staging: str, work_dir: str,
                 dynhamr_root: str, env_root: str, gpu: int,
                 focal: float, is_static: bool, slam: str = "droid") -> None:
    repo_dyn = os.path.join(dynhamr_root, "dyn-hamr")
    env = os.path.join(env_root, "envs", "dynhamr")
    py = os.path.join(env, "bin", "python")

    os.makedirs(os.path.join(staging, "videos"), exist_ok=True)
    staged = os.path.join(staging, "videos", f"{uid}.mp4")
    if not os.path.exists(staged):
        if os.path.abspath(mp4) != os.path.abspath(staged):
            os.symlink(os.path.abspath(mp4), staged)

    os.makedirs(work_dir, exist_ok=True)

    if slam == "droid":
        # EgoDex intrinsics file for DROID-SLAM (fx fy cx cy per line)
        intrins_txt = os.path.join(staging, "intrins", "egodex.txt")
        os.makedirs(os.path.dirname(intrins_txt), exist_ok=True)
        if not os.path.exists(intrins_txt):
            with open(intrins_txt, "w") as f:
                f.write(f"{focal} {focal} 960.0 540.0\n")
        data_cfg = "video_driod"  # NB: repo spelling
        overrides = [
            f"data={data_cfg}",
            "run_opt=True",
            "run_vis=False",
            f"data.seq={uid}",
            f"data.root={staging}",
            f"is_static={is_static}",
            f"+data.sources.intrins={intrins_txt}",
            f"hydra.run.dir={work_dir}",
        ]
    else:  # vipe
        data_cfg = "video_vipe"
        overrides = [
            f"data={data_cfg}",
            "run_opt=True",
            "run_vis=False",
            f"data.seq={uid}",
            f"data.root={staging}",
            f"is_static={is_static}",
            # EgoDex intrinsics (constant across the dataset, 1920x1080)
            f"data.calib_intrins.fx={focal}",
            f"data.calib_intrins.fy={focal}",
            "data.calib_intrins.cx=960.0",
            "data.calib_intrins.cy=540.0",
            "data.calib_intrins.calib_width=1920",
            "data.calib_intrins.calib_height=1080",
            f"hydra.run.dir={work_dir}",
        ]

    env_vars = os.environ.copy()
    # If the caller already restricted visible devices (e.g. shard scripts set
    # CUDA_VISIBLE_DEVICES=<physical gpu>), keep that mapping; overwriting it
    # with a numeric --gpu would remap everything onto that physical device.
    visible = env_vars.get("CUDA_VISIBLE_DEVICES")
    env_vars.update({
        "PATH": f"{os.path.join(env, 'bin')}:{env_vars.get('PATH', '')}",
        "CONDA_PREFIX": env,
        "TORCH_HOME": os.path.join(env_root, "cache", "torch"),
        "HF_HOME": os.path.join(env_root, "cache", "huggingface"),
        "CUDA_VISIBLE_DEVICES": visible if visible else str(gpu),
    })

    log_path = os.path.join(work_dir, "run_harness.log")
    with open(log_path, "ab") as logf:
        proc = subprocess.run(
            [py, "run_opt.py", *overrides],
            cwd=repo_dyn, env=env_vars,
            stdout=logf, stderr=subprocess.STDOUT,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"run_opt.py failed (rc={proc.returncode}); see {log_path}")


def convert(work_dir: str, out_path: str, uid: str, task: str,
            dynhamr_root: str, env_root: str, focal: float,
            data_cfg: str = "video_vipe") -> None:
    repo_dyn = os.path.join(dynhamr_root, "dyn-hamr")
    env = os.path.join(env_root, "envs", "dynhamr")
    py = os.path.join(env, "bin", "python")
    conv = os.path.join(_PROJECT_ROOT, "scripts", "convert_dynhamr_out.py")
    cmd = [py, conv,
           "--run_dir", work_dir,
           "--repo_root", repo_dyn,
           "--out_path", out_path,
           "--uid", uid,
           "--task", task,
           "--focal", str(focal),
           "--data_cfg", data_cfg]
    proc = subprocess.run(cmd, cwd=repo_dyn)
    if proc.returncode != 0:
        raise RuntimeError(f"conversion failed for {uid}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--egodex_root", required=True)
    ap.add_argument("--out_root", default="predictions")
    ap.add_argument("--dynhamr_root", default=DEFAULT_DYNHAMR_ROOT)
    ap.add_argument("--env_root", default=DEFAULT_ENV_ROOT)
    ap.add_argument("--staging", default=None,
                    help="shared staging dir (default <out_root>/dynhamr_staging)")
    ap.add_argument("--task", default=None)
    ap.add_argument("--uid", default=None)
    ap.add_argument("--uid_file", default=None,
                    help="text file with one episode uid per line")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--focal", type=float, default=736.6339)
    ap.add_argument("--slam", choices=["droid", "vipe"], default="droid",
                    help="camera estimation backend (default: droid)")
    ap.add_argument("--is_static", action="store_true")
    ap.add_argument("--convert_only", action="store_true",
                    help="skip inference; only convert existing work dirs")
    ap.add_argument("--cleanup_after", action="store_true",
                    help="remove per-episode work dir + staged images after "
                         "successful conversion (saves disk; not resumable)")
    args = ap.parse_args()

    staging = args.staging or os.path.join(args.out_root, "dynhamr_staging")
    # subprocesses run with a different CWD -> everything must be absolute
    staging = os.path.abspath(staging)
    args.out_root = os.path.abspath(args.out_root)
    episodes = list_episodes(args.egodex_root, tasks=[args.task] if args.task else None)
    if args.uid is not None:
        episodes = [e for e in episodes if e.uid == args.uid]
    if args.uid_file is not None:
        with open(args.uid_file) as f:
            wanted = {ln.strip() for ln in f if ln.strip()}
        episodes = [e for e in episodes if e.uid in wanted]
    if args.limit is not None:
        episodes = episodes[: args.limit]

    print(f"[run_dynhamr] {len(episodes)} episode(s) to process")
    for ep in episodes:
        out_path = prediction_path(args.out_root, "dynhamr", ep.uid)
        if os.path.exists(out_path):
            print(f"[skip] {ep.uid} (exists)")
            continue
        work_dir = os.path.join(args.out_root, "dynhamr_work", ep.uid)

        if not args.convert_only:
            mp4 = ep.mp4_path
            if args.max_frames is not None:
                trimmed = os.path.join(staging, "trimmed", f"{ep.uid}.mp4")
                if not os.path.exists(trimmed):
                    _trim_video(ep.mp4_path, trimmed, args.max_frames)
                mp4 = trimmed
            print(f"[run] {ep.uid}  ({mp4})")
            try:
                run_pipeline(ep.uid, mp4, staging, work_dir,
                             args.dynhamr_root, args.env_root, args.gpu,
                             args.focal, args.is_static, slam=args.slam)
            except Exception as exc:  # noqa: BLE001
                print(f"[FAIL-infer] {ep.uid}: {exc}")
                continue

        data_cfg = "video_driod" if args.slam == "droid" else "video_vipe"
        try:
            convert(work_dir, out_path, ep.uid, ep.task,
                    args.dynhamr_root, args.env_root, args.focal,
                    data_cfg=data_cfg)
            print(f"[ok] saved {out_path}")
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL-convert] {ep.uid}: {exc}")
            continue

        if args.cleanup_after:
            import shutil
            for p in (work_dir, os.path.join(staging, "images", ep.uid),
                      os.path.join(staging, "vipe_results", ep.uid),
                      os.path.join(staging, "dynhamr", ep.uid)):
                if os.path.isdir(p):
                    shutil.rmtree(p, ignore_errors=True)
            print(f"[cleanup] removed intermediates for {ep.uid}")


if __name__ == "__main__":
    main()
