"""Full-batch scheduler: run HaWoR + Dyn-HaMR + HandFlow on all EgoDex episodes.

Launches 8 GPU workers. Each worker processes one episode at a time,
cycling across all three methods. When a method's todo list is exhausted,
remaining GPUs redistribute to other methods.

Usage:
    nohup /video_check/data/envs/ego_eval/bin/python schedules/run_all.py \
        > schedules/logs/run_all_master.log 2>&1 &
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import threading
from collections import deque
from pathlib import Path

PROJECT_ROOT = Path("/video_check/data/lyc/HAMER_and_HAWOR")
EGODEX_ROOT = PROJECT_ROOT / "data" / "egodex" / "test"
OUT_ROOT = PROJECT_ROOT / "predictions"
SCHEDULES = PROJECT_ROOT / "schedules"
LOGS = SCHEDULES / "logs"
NUM_GPUS = 8
PROGRESS_INTERVAL = 600  # report progress every 10 minutes

# ── Method configs ──────────────────────────────────────────────
METHODS = {
    "hawor": {
        "python": "/video_check/data/envs/hawor/bin/python",
        "script": str(PROJECT_ROOT / "scripts" / "run_hawor.py"),
        "extra_args": [
            "--egodex_root", str(EGODEX_ROOT),
            "--hawor_root", "/video_check/data/lyc/do-as-i-do/reconstruction/modules/HaWoR",
            "--out_root", str(OUT_ROOT),
        ],
    },
    "dynhamr": {
        "python": "/video_check/data/envs/ego_eval/bin/python",
        "script": str(PROJECT_ROOT / "scripts" / "run_dynhamr.py"),
        "extra_args": [
            "--egodex_root", str(EGODEX_ROOT),
            "--out_root", str(OUT_ROOT),
            "--focal", "736.6339",
            "--cleanup_after",
        ],
    },
    "handflow": {
        "python": "/video_check/data/envs/ego_eval/bin/python",
        "script": str(PROJECT_ROOT / "scripts" / "run_handflow.py"),
        "extra_args": [
            "--egodex_root", str(EGODEX_ROOT),
            "--handflow_root", "/video_check/data/lyc/HandFlow",
            "--fm_ckpt", "/video_check/data/lyc/HandFlow/weights/handflow_denoiser.pt",
            "--out_root", str(OUT_ROOT),
            "--focal", "736.6339",
            "--cleanup_after",
        ],
    },
}


def load_todo(method: str) -> deque:
    """Load todo list for a method; returns deque of uids."""
    fp = SCHEDULES / f"todo_{method}.txt"
    if not fp.exists():
        print(f"[init] no todo file for {method}, skipping")
        return deque()
    uids = [line.strip() for line in fp.read_text().splitlines() if line.strip()]
    print(f"[init] {method}: {len(uids)} remaining")
    return deque(uids)


def check_done(method: str, uid: str) -> bool:
    """Check if npz already exists (in case of crash+resume)."""
    npz = OUT_ROOT / method / f"{uid}.npz"
    return npz.exists()


def run_one(gpu: int, method: str, uid: str) -> bool:
    """Run one episode on a specific GPU. Returns True on success."""
    cfg = METHODS[method]
    log_file = LOGS / f"{method}_{uid}.log"
    cmd = [
        cfg["python"], cfg["script"],
        "--uid", uid,
    ] + cfg["extra_args"]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    try:
        with open(log_file, "w") as lf:
            proc = subprocess.run(
                cmd, env=env, cwd=str(PROJECT_ROOT),
                stdout=lf, stderr=subprocess.STDOUT,
                timeout=7200,  # 2 hour timeout per episode
            )
        success = proc.returncode == 0 and check_done(method, uid)
        if not success:
            print(f"[FAIL] gpu={gpu} {method}/{uid} rc={proc.returncode}")
            return False
        return True
    except subprocess.TimeoutExpired:
        print(f"[TIMEOUT] gpu={gpu} {method}/{uid}")
        return False
    except Exception as e:
        print(f"[ERROR] gpu={gpu} {method}/{uid}: {e}")
        return False


def worker_loop():
    """Main scheduler loop running in the main thread."""
    # Load all todo queues
    queues = {}
    for m in METHODS:
        q = load_todo(m)
        if q:
            queues[m] = q

    if not queues:
        print("[done] nothing to do!")
        return

    # Counters
    done = {m: 0 for m in METHODS}
    fail = {m: 0 for m in METHODS}
    total_initial = sum(len(q) for q in queues.values())
    total_done = 0

    # GPU status: None = free, otherwise (method, uid)
    gpu_tasks = [None] * NUM_GPUS
    gpu_threads = [None] * NUM_GPUS
    lock = threading.Lock()
    stop_event = threading.Event()

    def gpu_worker(gpu: int):
        """Thread that runs on a single GPU, pulling tasks from any queue."""
        nonlocal total_done
        while not stop_event.is_set():
            # Pick next task from any non-empty queue
            task = None
            method = None
            with lock:
                for m in METHODS:
                    if m in queues and queues[m]:
                        # Try to pop, skip if already done
                        while queues[m]:
                            uid = queues[m].popleft()
                            if check_done(m, uid):
                                done[m] += 1
                                total_done += 1
                                continue  # already done, skip
                            task = uid
                            method = m
                            break
                        if task:
                            break

                if task is None:
                    # No more tasks - check if all queues empty
                    all_empty = all(
                        m not in queues or not queues[m] for m in METHODS
                    )

            if task is None:
                if all_empty:
                    break
                time.sleep(5)
                continue

            gpu_tasks[gpu] = (method, task)
            ok = run_one(gpu, method, task)
            gpu_tasks[gpu] = None

            with lock:
                if ok:
                    done[method] += 1
                else:
                    fail[method] += 1
                total_done += 1

    # Start GPU worker threads
    threads = []
    for g in range(NUM_GPUS):
        t = threading.Thread(target=gpu_worker, args=(g,), daemon=True)
        t.start()
        threads.append(t)
        gpu_threads[g] = t

    # Progress reporting loop
    start_time = time.time()
    last_report = start_time
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(PROGRESS_INTERVAL)
            now = time.time()
            elapsed = now - start_time
            rate = total_done / (elapsed / 3600) if elapsed > 0 else 0
            remaining = total_initial - total_done
            eta_h = remaining / rate if rate > 0 else float("inf")
            with lock:
                print(f"\n{'='*60}")
                print(f"[progress] {total_done}/{total_initial} done "
                      f"({total_done/total_initial*100:.1f}%) "
                      f"elapsed={elapsed/3600:.1f}h rate={rate:.1f}/h "
                      f"ETA={eta_h:.1f}h")
                for m in METHODS:
                    if m in queues:
                        remaining_m = len(queues[m])
                    else:
                        remaining_m = 0
                    print(f"  {m}: done={done[m]} fail={fail[m]} "
                          f"remaining_queue={remaining_m}")
                # Show active tasks
                active = [(g, t) for g, t in enumerate(gpu_tasks) if t]
                if active:
                    print(f"  active: " + " | ".join(
                        f"GPU{g}={m}/{uid}" for g, (m, uid) in active
                    ))
                print(f"{'='*60}\n")
    except KeyboardInterrupt:
        print("\n[stop] interrupt received, waiting for active tasks...")
        stop_event.set()
        for t in threads:
            t.join(timeout=300)

    # Final report
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"[FINAL] {total_done}/{total_initial} episodes in {elapsed/3600:.1f}h")
    for m in METHODS:
        print(f"  {m}: done={done[m]} fail={fail[m]}")
    print(f"{'='*60}")


if __name__ == "__main__":
    os.makedirs(LOGS, exist_ok=True)
    worker_loop()
