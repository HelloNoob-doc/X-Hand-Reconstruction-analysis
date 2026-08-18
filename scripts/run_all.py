"""Batch scheduler: sample EgoDex episodes and run all methods on N GPUs.

For each GPU shard it generates a shell script that sequentially runs
``run_hawor.py`` (hawor env), ``run_dynhamr.py`` (dynhamr env), and
``run_handflow.py`` (handflow env) over the shard's episodes, and optionally
launches them in the background with nohup.

Usage::

    /video_check/data/envs/ego_eval/bin/python scripts/run_all.py \
        --episodes_per_task 2 --gpus 1 2 3 5 6 7 --max_frames 900 --launch

Resumable: runners skip episodes whose prediction npz already exists.
"""

from __future__ import annotations

import argparse
import os
import random
import stat
import subprocess
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ego_eval.egodex.dataset import list_episodes  # noqa: E402

HAWOR_PY = "/video_check/data/envs/hawor/bin/python"
EVAL_PY = "/video_check/data/envs/ego_eval/bin/python"
HANDFLOW_PY = "/video_check/data/envs/handflow/bin/python"
HAWOR_ROOT = "/video_check/data/lyc/do-as-i-do/reconstruction/modules/HaWoR"
HANDFLOW_ROOT = "/video_check/data/lyc/HandFlow"
DEFAULT_FM_CKPT = "/video_check/data/lyc/HandFlow/weights/handflow_denoiser.pt"
FOCAL = 736.6339


def sample_uids(egodex_root: str, episodes_per_task: int, seed: int) -> list[str]:
    episodes = list_episodes(egodex_root)
    by_task: dict[str, list[str]] = {}
    for ep in episodes:
        by_task.setdefault(ep.task, []).append(ep.uid)

    rng = random.Random(seed)
    picked: list[str] = []
    for task in sorted(by_task):
        uids = sorted(by_task[task])
        k = min(episodes_per_task, len(uids))
        picked.extend(rng.sample(uids, k))
    return picked


def build_shard_script(shard_id: int, gpu: int, uids: list[str],
                       args, uid_file: str, log_dir: str) -> str:
    hawor_cmd = (
        f'CUDA_VISIBLE_DEVICES={gpu} {HAWOR_PY} '
        f'{_PROJECT_ROOT}/scripts/run_hawor.py '
        f'--egodex_root {args.egodex_root} --hawor_root {HAWOR_ROOT} '
        f'--out_root {args.out_root} --uid_file {uid_file} '
        f'--max_frames {args.max_frames} --focal {FOCAL}'
    )
    dynhamr_cmd = (
        f'{EVAL_PY} {_PROJECT_ROOT}/scripts/run_dynhamr.py '
        f'--egodex_root {args.egodex_root} --out_root {args.out_root} '
        f'--uid_file {uid_file} --max_frames {args.max_frames} '
        f'--gpu 0 --focal {FOCAL} --cleanup_after'  # --gpu 0: CUDA_VISIBLE_DEVICES below
    )
    handflow_cmd = (
        f'{EVAL_PY} {_PROJECT_ROOT}/scripts/run_handflow.py '
        f'--egodex_root {args.egodex_root} --handflow_root {HANDFLOW_ROOT} '
        f'--fm_ckpt {args.fm_ckpt} --out_root {args.out_root} '
        f'--uid_file {uid_file} --max_frames {args.max_frames} '
        f'--gpu 0 --focal {FOCAL} --cleanup_after'
    )
    script = f"""#!/bin/bash
# auto-generated shard {shard_id} (gpu {gpu}, {len(uids)} episodes)
set -uo pipefail
cd {_PROJECT_ROOT}
"""
    if not args.skip_hawor:
        script += f"""
echo "=== shard {shard_id} / gpu {gpu}: hawor ==="
{hawor_cmd} 2>&1 | tee -a {log_dir}/shard{shard_id}_hawor.log
"""
    script += f"""
echo "=== shard {shard_id} / gpu {gpu}: dynhamr ==="
CUDA_VISIBLE_DEVICES={gpu} {dynhamr_cmd} 2>&1 | tee -a {log_dir}/shard{shard_id}_dynhamr.log
"""
    if not args.skip_handflow:
        script += f"""
echo "=== shard {shard_id} / gpu {gpu}: handflow ==="
CUDA_VISIBLE_DEVICES={gpu} {handflow_cmd} 2>&1 | tee -a {log_dir}/shard{shard_id}_handflow.log
"""
    script += f"""
echo "=== shard {shard_id} done ==="
"""
    return script


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--egodex_root", default=os.path.join(_PROJECT_ROOT, "data/egodex/test"))
    ap.add_argument("--out_root", default=os.path.join(_PROJECT_ROOT, "predictions"))
    ap.add_argument("--episodes_per_task", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpus", nargs="+", type=int, default=[1, 2, 3, 5, 6, 7])
    ap.add_argument("--max_frames", type=int, default=900)
    ap.add_argument("--uid_list", default=None,
                    help="explicit uid list file (skips sampling)")
    ap.add_argument("--skip_hawor", action="store_true",
                    help="skip the hawor stage")
    ap.add_argument("--skip_handflow", action="store_true",
                    help="skip the handflow stage")
    ap.add_argument("--fm_ckpt", default=DEFAULT_FM_CKPT,
                    help="HandFlow FM denoiser checkpoint path")
    ap.add_argument("--launch", action="store_true",
                    help="nohup-launch the shard scripts in background")
    args = ap.parse_args()

    sched_dir = os.path.join(_PROJECT_ROOT, "schedules")
    log_dir = os.path.join(sched_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    if args.uid_list:
        with open(args.uid_list) as f:
            uids = [ln.strip() for ln in f if ln.strip()]
    else:
        uids = sample_uids(args.egodex_root, args.episodes_per_task, args.seed)
    print(f"[run_all] {len(uids)} episodes sampled across "
          f"{len(args.gpus)} GPUs ({args.gpus})")

    # round-robin shard assignment
    shards: list[list[str]] = [[] for _ in args.gpus]
    for i, uid in enumerate(uids):
        shards[i % len(args.gpus)].append(uid)

    for shard_id, (gpu, shard_uids) in enumerate(zip(args.gpus, shards)):
        if not shard_uids:
            continue
        uid_file = os.path.join(sched_dir, f"uids_shard{shard_id}.txt")
        with open(uid_file, "w") as f:
            f.write("\n".join(shard_uids) + "\n")
        script = build_shard_script(shard_id, gpu, shard_uids, args, uid_file, log_dir)
        script_path = os.path.join(sched_dir, f"shard{shard_id}.sh")
        with open(script_path, "w") as f:
            f.write(script)
        os.chmod(script_path, os.stat(script_path).st_mode | stat.S_IEXEC)
        print(f"[shard {shard_id}] gpu={gpu} episodes={len(shard_uids)} -> {script_path}")

        if args.launch:
            nohup_log = os.path.join(log_dir, f"shard{shard_id}.nohup")
            with open(nohup_log, "ab") as nf:
                subprocess.Popen(
                    ["nohup", "bash", script_path],
                    stdout=nf, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            print(f"  launched (log: {nohup_log})")

    if not args.launch:
        print("[run_all] dry-run only; add --launch to start")


if __name__ == "__main__":
    main()
