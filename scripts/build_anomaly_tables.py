"""Build per-method anomaly distribution tables for results/abnormal_samples/.

Reads results/full_eval.json + results/depth_analysis/depth_report.json,
classifies each episode into exactly one error category (priority-based),
scans hawor npz for frozen-pose segments, and writes
results/abnormal_samples/<method>/error_distribution.csv.

Usage:
  python scripts/build_anomaly_tables.py [--hawor_mpjpe_thresh 150] [--scan_frozen]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJECT_ROOT, "results")
OUT_ROOT = os.path.join(RESULTS, "abnormal_samples")

# ---- 阈值（与 docs/0807.md 及前期分析一致） ----
SCALE_COLLAPSE = 0.05      # sim3_scale 低于此值视为轨迹坍塌
M1_REL_SEVERE = 2.0        # M1 相对误差 >200% 视为严重深度高估
ATE_HIGH = 0.015           # m
ROT_HIGH = 2.0             # deg
PA_HIGH = 15.0             # mm, dynhamr 纯手部姿势异常
HANDFLOW_MPJPE_HIGH = 150.0  # mm
FROZEN_FRAC_THRESH = 0.10  # 冻结帧占有效帧 >10% 视为冻结段 episode


def load_reports():
    with open(os.path.join(RESULTS, "full_eval.json")) as f:
        full = json.load(f)
    with open(os.path.join(RESULTS, "depth_analysis", "depth_report.json")) as f:
        depth = json.load(f)
    return full, depth


def base_record(ep, depth_ep):
    h = ep["hand"]["both"]
    t = ep["traj"]
    m1_rel = None
    if depth_ep:
        m1 = depth_ep.get("m1_hcde", {})
        m1_rel = m1.get("both_rel", {}).get("signed_mean")
    return {
        "uid": ep["uid"],
        "task": ep["uid"].rsplit("__", 1)[0],
        "mpjpe_mm": h["mpjpe_mm"],
        "pa_mpjpe_mm": h["pa_mpjpe_mm"],
        "pck_auc": h["pck_auc"],
        "sim3_scale": ep["sim3_scale"],
        "ate_m": t["ate_rmse_m"],
        "rot_err_deg": t["rot_err_mean_deg"],
        "n_frames": ep["n_frames_eval"],
        "m1_rel": m1_rel,
    }


def classify_dynhamr(r):
    if r["sim3_scale"] < SCALE_COLLAPSE:
        return "slam_collapse"
    if r["m1_rel"] is not None and r["m1_rel"] > M1_REL_SEVERE:
        return "depth_overestimation"
    if r["ate_m"] > ATE_HIGH or r["rot_err_deg"] > ROT_HIGH:
        return "slam_drift"
    if not np.isnan(r["pa_mpjpe_mm"]) and r["pa_mpjpe_mm"] > PA_HIGH:
        return "hand_pose_error"
    return "normal"


def classify_handflow(r):
    if r["sim3_scale"] < SCALE_COLLAPSE:
        return "m2_rigid_anomaly"
    if not np.isnan(r["mpjpe_mm"]) and r["mpjpe_mm"] > HANDFLOW_MPJPE_HIGH:
        return "high_mpjpe"
    return "normal"


def detect_frozen_from_npz(path):
    """Return (frozen_frac, left_frac, right_frac) using render_video 同款逻辑."""
    d = np.load(path)
    T = np.asarray(d["T_world_cam"])
    N = T.shape[0]
    frozen_cnt, valid_cnt = np.zeros(2), np.zeros(2)
    for si, hand in enumerate(("left", "right")):
        v = np.asarray(d[f"{hand}_valid"])[:N].astype(bool)
        if not v.any():
            continue
        pj = np.asarray(d[f"{hand}_joints_world"])[:N]
        pc = np.einsum("tij,tnj->tni", T[:, :3, :3].transpose(0, 2, 1),
                       pj - T[:, :3, 3][:, None, :])
        w = pc[:, 0]  # wrist camera-frame coords
        nf = 0
        for t in np.where(v)[0]:
            lo, hi = max(t - 2, 0), min(t + 3, N)
            seg = w[lo:hi]
            if len(seg) >= 3 and seg.std(axis=0).max() < 0.005 and abs(w[t, 2]) < 0.05:
                nf += 1
        frozen_cnt[si] = nf
        valid_cnt[si] = v.sum()
    tot_f, tot_v = frozen_cnt.sum(), valid_cnt.sum()
    lf = frozen_cnt[0] / valid_cnt[0] if valid_cnt[0] else 0.0
    rf = frozen_cnt[1] / valid_cnt[1] if valid_cnt[1] else 0.0
    return (tot_f / tot_v if tot_v else 0.0), lf, rf


def write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=fieldnames)
        wcsv.writeheader()
        for r in rows:
            out = {k: (f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k, ""))
                   for k in fieldnames}
            wcsv.writerow(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hawor_mpjpe_thresh", type=float, default=150.0)
    ap.add_argument("--hawor_scope", choices=["common", "all"], default="common",
                    help="common=仅三管线交集 episode（与 dynhamr/handflow 可比）；all=全部 1746 条")
    ap.add_argument("--no_scan_frozen", action="store_true",
                    help="跳过 hawor 冻结段扫描（用缓存中的值）")
    args = ap.parse_args()

    full, depth = load_reports()
    depth_by_method = {m: {e["uid"]: e for e in depth["methods"][m]["per_episode"]}
                       for m in depth["methods"]}
    common_uids = ({e["uid"] for e in full["methods"]["dynhamr"]["per_episode"]}
                   & {e["uid"] for e in full["methods"]["hawor"]["per_episode"]}
                   & {e["uid"] for e in full["methods"]["handflow"]["per_episode"]})
    print(f"三管线交集 episode: {len(common_uids)} 条")

    common_fields = ["uid", "task", "category", "mpjpe_mm", "pa_mpjpe_mm", "pck_auc",
                     "sim3_scale", "ate_m", "rot_err_deg", "n_frames", "m1_rel"]

    # ---------- Dyn-HaMR ----------
    rows = []
    for ep in full["methods"]["dynhamr"]["per_episode"]:
        r = base_record(ep, depth_by_method["dynhamr"].get(ep["uid"]))
        r["category"] = classify_dynhamr(r)
        if r["category"] != "normal":
            rows.append(r)
    sev = {"slam_collapse": 0, "depth_overestimation": 1, "slam_drift": 2,
           "hand_pose_error": 3}
    rows.sort(key=lambda r: (sev[r["category"]], -r["mpjpe_mm"]))
    write_csv(os.path.join(OUT_ROOT, "dynhamr", "error_distribution.csv"),
              rows, common_fields)
    print(f"[dynhamr] {len(rows)} 条异常 -> error_distribution.csv")
    from collections import Counter
    print("   ", dict(Counter(r["category"] for r in rows)))

    # ---------- HandFlow ----------
    rows = []
    for ep in full["methods"]["handflow"]["per_episode"]:
        r = base_record(ep, depth_by_method["handflow"].get(ep["uid"]))
        r["category"] = classify_handflow(r)
        if r["category"] != "normal":
            rows.append(r)
    sev = {"m2_rigid_anomaly": 0, "high_mpjpe": 1}
    rows.sort(key=lambda r: (sev[r["category"]], -r["mpjpe_mm"]))
    write_csv(os.path.join(OUT_ROOT, "handflow", "error_distribution.csv"),
              rows, common_fields)
    print(f"[handflow] {len(rows)} 条异常 -> error_distribution.csv")
    print("   ", dict(Counter(r["category"] for r in rows)))

    # ---------- HaWoR ----------
    hawor_eps = full["methods"]["hawor"]["per_episode"]
    if args.hawor_scope == "common":
        hawor_eps = [e for e in hawor_eps if e["uid"] in common_uids]
        print(f"[hawor] 限定三管线交集: {len(hawor_eps)} 条")
    frozen_info = {}
    cache_path = os.path.join(RESULTS, "hawor_frozen_cache.json")
    if os.path.isfile(cache_path):
        with open(cache_path) as f:
            frozen_info = {k: tuple(v) for k, v in json.load(f).items()}
        print(f"[hawor] 从缓存加载冻结段: {len(frozen_info)} 条")
    need_scan = [ep for ep in hawor_eps if ep["uid"] not in frozen_info]
    if need_scan and not args.no_scan_frozen:
        pred_dir = os.path.join(PROJECT_ROOT, "predictions", "hawor")
        print(f"[hawor] 扫描 {len(need_scan)} 个 npz 的冻结段 ...")
        for i, ep in enumerate(need_scan):
            p = os.path.join(pred_dir, ep["uid"] + ".npz")
            if os.path.isfile(p):
                try:
                    frozen_info[ep["uid"]] = detect_frozen_from_npz(p)
                except Exception as e:
                    print(f"  [warn] {ep['uid']}: {e}")
            if (i + 1) % 200 == 0:
                print(f"  ... {i + 1}/{len(need_scan)}")
        with open(cache_path, "w") as f:
            json.dump(frozen_info, f)
        print(f"[hawor] 冻结段缓存已写入 {cache_path}")

    fields = common_fields + ["frozen_frac", "frozen_frac_left", "frozen_frac_right"]
    rows = []
    for ep in hawor_eps:
        r = base_record(ep, depth_by_method["hawor"].get(ep["uid"]))
        ff, lf, rf = frozen_info.get(ep["uid"], (0.0, 0.0, 0.0))
        r["frozen_frac"], r["frozen_frac_left"], r["frozen_frac_right"] = ff, lf, rf
        if ff > FROZEN_FRAC_THRESH:
            r["category"] = "frozen_pose"
        elif not np.isnan(r["mpjpe_mm"]) and r["mpjpe_mm"] > args.hawor_mpjpe_thresh:
            r["category"] = "high_mpjpe"
        else:
            continue
        rows.append(r)
    sev = {"frozen_pose": 0, "high_mpjpe": 1}
    rows.sort(key=lambda r: (sev[r["category"]], -r["mpjpe_mm"]))
    write_csv(os.path.join(OUT_ROOT, "hawor", "error_distribution.csv"), rows, fields)
    print(f"[hawor] {len(rows)} 条异常 (口径: {args.hawor_scope}, 共 {len(hawor_eps)} 条) -> error_distribution.csv")
    print("   ", dict(Counter(r["category"] for r in rows)))


if __name__ == "__main__":
    main()
