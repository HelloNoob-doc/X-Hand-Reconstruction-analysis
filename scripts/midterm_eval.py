"""中期评估脚本：对指定 uid 列表的三管线结果进行数值评估 + overlay 渲染。

Usage:
    /video_check/data/envs/ego_eval/bin/python scripts/midterm_eval.py \
        --uid_file /tmp/refresh18_uids.txt \
        --name refresh --egodex_root data/egodex/test \
        --pred_root predictions --out_root results/midterm
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

METHODS = ["dynhamr", "hawor", "handflow"]


def symlink_preds(uid_file: str, pred_root: Path, method: str, tmp_dir: Path) -> int:
    """Symlink only the specified uids' npz files into tmp_dir."""
    tmp_method = tmp_dir / method
    tmp_method.mkdir(parents=True, exist_ok=True)
    uids = set()
    with open(uid_file) as f:
        for line in f:
            uid = line.strip()
            if not uid:
                continue
            src = pred_root / method / f"{uid}.npz"
            if src.exists():
                dst = tmp_method / f"{uid}.npz"
                if not dst.exists():
                    dst.symlink_to(src.resolve())
                uids.add(uid)
    return len(uids)


def run_evaluate(egodex_root: str, tmp_pred_root: str, out_json: str) -> None:
    """Run evaluate.py on the temp pred root."""
    evaluate_py = str(_PROJECT_ROOT / "scripts" / "evaluate.py")
    env_python = "/video_check/data/envs/ego_eval/bin/python"
    cmd = [
        env_python, evaluate_py,
        "--egodex_root", egodex_root,
        "--pred_root", tmp_pred_root,
        "--methods", *METHODS,
        "--out", out_json,
    ]
    print(f"[eval] running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(_PROJECT_ROOT))
    if proc.returncode != 0:
        print(f"[eval] FAILED (rc={proc.returncode})")
    else:
        print(f"[eval] done -> {out_json}")


def run_overlay(uid_file: str, pred_root: str, egodex_root: str, out_dir: str) -> None:
    """Render overlay videos for all uids × methods."""
    overlay_py = str(_PROJECT_ROOT / "scripts" / "render_overlay.py")
    env_python = "/video_check/data/envs/ego_eval/bin/python"
    os.makedirs(out_dir, exist_ok=True)

    uids = []
    with open(uid_file) as f:
        uids = [line.strip() for line in f if line.strip()]

    total = len(uids) * len(METHODS)
    done = 0
    for uid in uids:
        task = uid.rsplit("__", 1)[0]
        idx = uid.rsplit("__", 1)[1]
        mp4 = os.path.join(egodex_root, task, f"{idx}.mp4")
        if not os.path.exists(mp4):
            print(f"[overlay] SKIP {uid}: video not found")
            continue
        for method in METHODS:
            npz = os.path.join(pred_root, method, f"{uid}.npz")
            if not os.path.exists(npz):
                print(f"[overlay] SKIP {uid}/{method}: npz not found")
                continue
            out_mp4 = os.path.join(out_dir, f"{uid}_{method}_overlay.mp4")
            if os.path.exists(out_mp4):
                print(f"[overlay] SKIP {uid}/{method}: exists")
                done += 1
                continue
            cmd = [env_python, overlay_py, "--npz", npz, "--mp4", mp4, "--out", out_mp4]
            print(f"[overlay] ({done+1}/{total}) {uid}/{method}")
            proc = subprocess.run(cmd, cwd=str(_PROJECT_ROOT))
            if proc.returncode != 0:
                print(f"[overlay] FAIL {uid}/{method} (rc={proc.returncode})")
            done += 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--uid_file", required=True)
    ap.add_argument("--name", required=True, help="group name (e.g. refresh, old)")
    ap.add_argument("--egodex_root", required=True)
    ap.add_argument("--pred_root", default="predictions")
    ap.add_argument("--out_root", default="results/midterm")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--overlay_only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- numerical evaluation ---
    if not args.overlay_only:
        with tempfile.TemporaryDirectory(prefix=f"midterm_{args.name}_") as tmp:
            tmp_path = Path(tmp)
            for m in METHODS:
                cnt = symlink_preds(args.uid_file, Path(args.pred_root), m, tmp_path)
                print(f"[symlink] {args.name}/{m}: {cnt} npz")

            out_json = str(out_dir / f"eval_{args.name}.json")
            run_evaluate(args.egodex_root, tmp, out_json)

    # --- overlay rendering ---
    if not args.eval_only:
        overlay_dir = str(out_dir / f"overlay_{args.name}")
        run_overlay(args.uid_file, args.pred_root, args.egodex_root, overlay_dir)


if __name__ == "__main__":
    main()
