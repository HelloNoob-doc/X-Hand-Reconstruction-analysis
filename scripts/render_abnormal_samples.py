"""Render abnormal samples listed in results/abnormal_samples/<method>/error_distribution.csv
into the two render subfolders:

  results/abnormal_samples/<method>/<category>/single/{uid}_overlay.mp4
      single-method overlay via scripts/render_overlay.py (red=left, green=right)
  results/abnormal_samples/<method>/<category>/all_methods/{uid}_overlay.mp4
      multi-method comparison via tools/render_video.py
      (GT green + dynhamr red + hawor orange + handflow cyan)

Resumable: existing output files are skipped. all_methods renders each uid once
and copies to every category folder that lists it.

Usage:
  /video_check/data/envs/ego_eval/bin/python scripts/render_abnormal_samples.py
      [--methods dynhamr hawor handflow] [--single_only | --all_methods_only]
      [--abn_root results/abnormal_samples] [--pred_root predictions]
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

ABN_ROOT_DEFAULT = os.path.join(_PROJECT_ROOT, "results", "abnormal_samples")
ALL_METHODS = ["dynhamr", "hawor", "handflow"]


def read_categories(abn_root, methods):
    """Return list of (method, category, uid); 'normal' rows are skipped."""
    entries = []
    for m in methods:
        csv_path = os.path.join(abn_root, m, "error_distribution.csv")
        if not os.path.isfile(csv_path):
            print(f"[warn] {csv_path} 不存在，跳过 {m}")
            continue
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                if row["category"] == "normal":
                    continue
                entries.append((m, row["category"], row["uid"]))
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS)
    ap.add_argument("--single_only", action="store_true")
    ap.add_argument("--all_methods_only", action="store_true")
    ap.add_argument("--abn_root", default=os.path.join(
        _PROJECT_ROOT, "results", "abnormal_samples"),
        help="目录含 <method>/error_distribution.csv")
    ap.add_argument("--pred_root", default=os.path.join(
        _PROJECT_ROOT, "predictions"), help="npz 预测目录")
    args = ap.parse_args()
    abn_root = os.path.abspath(args.abn_root)
    pred_root = os.path.abspath(args.pred_root)
    # all_methods 暂存目录跟随 abn_root，避免与 baseline 渲染混用
    cache_root = os.path.join(abn_root, "_all_methods_cache")
    render_check_videos = os.path.join(cache_root, "abnormal", "videos")

    from ego_eval.egodex.dataset import list_episodes
    from ego_eval.methods.prediction_io import prediction_path

    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "render_overlay", os.path.join(_PROJECT_ROOT, "scripts", "render_overlay.py"))
    ro = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ro)
    render_single = ro.render

    eps = {e.uid: e for e in list_episodes(
        os.path.join(_PROJECT_ROOT, "data", "egodex", "test"))}

    entries = read_categories(abn_root, args.methods)
    print(f"共 {len(entries)} 条 (方法, 类别, uid) 记录")

    # ---------- 单算法渲染 ----------
    if not args.all_methods_only:
        done = skip = fail = 0
        for i, (m, cat, uid) in enumerate(entries):
            out_dir = os.path.join(abn_root, m, cat, "single")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"{uid}_overlay.mp4")
            if os.path.isfile(out_path):
                skip += 1
                continue
            npz = prediction_path(pred_root, m, uid)
            if uid not in eps or not os.path.isfile(npz):
                print(f"[skip] {m}/{cat}/{uid}: npz 或 mp4 缺失")
                fail += 1
                continue
            try:
                render_single(npz, eps[uid].mp4_path, out_path)
                done += 1
                print(f"[single {i + 1}/{len(entries)}] {m}/{cat}/{uid} done")
            except Exception as e:
                fail += 1
                print(f"[fail] {m}/{cat}/{uid}: {e}")
        print(f"[single] 新渲染 {done}, 已存在跳过 {skip}, 失败 {fail}")

    # ---------- 全算法对比渲染 ----------
    if not args.single_only:
        uids = sorted({uid for _, _, uid in entries})
        todo = [u for u in uids if not os.path.isfile(
            os.path.join(render_check_videos, f"{u}_overlay.mp4"))]
        print(f"[all_methods] {len(uids)} 个 uid，其中 {len(todo)} 个需渲染")
        if todo:
            os.makedirs(render_check_videos, exist_ok=True)
            sys.argv = ["render_video.py"] + todo
            os.chdir(_PROJECT_ROOT)
            spec = importlib.util.spec_from_file_location(
                "render_video",
                os.path.join(_PROJECT_ROOT, "tools", "render_video.py"))
            rv = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rv)
            # 重定向输出目录与 npz 来源（pred_root != predictions 时）
            rv.OUT_DIR = cache_root
            rv.NORMAL_UIDS = set()  # 全部归入 abnormal/ 子目录，便于统一拷贝
            if pred_root != os.path.join(_PROJECT_ROOT, "predictions"):
                _orig_pp = rv.prediction_path
                rv.prediction_path = lambda root, method, uid: _orig_pp(
                    pred_root, method, uid)
            rv.main()
        # 复制到各分类目录
        copied = 0
        for m, cat, uid in entries:
            src = os.path.join(render_check_videos, f"{uid}_overlay.mp4")
            if not os.path.isfile(src):
                print(f"[warn] all_methods 渲染缺失: {uid}")
                continue
            dst_dir = os.path.join(abn_root, m, cat, "all_methods")
            os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, f"{uid}_overlay.mp4")
            if not os.path.isfile(dst):
                shutil.copyfile(src, dst)
                copied += 1
        print(f"[all_methods] 复制 {copied} 个文件到分类目录")


if __name__ == "__main__":
    main()
