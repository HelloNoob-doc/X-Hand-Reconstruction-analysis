"""Unified-rule anomaly classification applied identically to all three methods.

Motivation: scripts/build_anomaly_tables.py uses method-specific typologies
(dynhamr 4 类 / handflow 2 类 / hawor 2 类)，阈值按各方法噪声地板定制，
跨方法不可直接比较。本脚本用同一套优先级规则跑三个方法，作为人工审查
时的对照口径。

统一规则（优先级互斥，先命中先归类，遵循 phase2_plan §4.4 优先级链）:
  1. slam_collapse        sim3_scale < 0.05                         (A1 极端)
  2. mirror_solution      M3 neg_frac > 0.3                         (A6)
  3. chirality_error      双手 PA-MPJPE 不对称度 > 1.0（绝对阈值）    (A5)
  4. frozen_pose          冻结帧占比 > 10%                           (B1)
  5. depth_overestimation M1 rel > 200%                             (A1 轻度)
  6. depth_distortion     M3 校正残差 robust-z > 3 且 > 2mm          (A2)
  7. root_displacement    rootrel−PA gap robust-z > 3 且 > 35mm     (A3)
  8. traj_outlier         ATE/rot robust-z > 3 且 ATE>0.02m 或 rot>3°
  9. pose_outlier         PA-MPJPE 的 robust-z > 3                   (A4)
 10. mpjpe_outlier        MPJPE robust-z > 3 且 > 80mm
 11. normal

规则 6-10 采用双阈值：方法内 robust-z > 3（统计离群）+ 绝对误差地板（肉眼可感知）。
仅 robust-z 离群但绝对误差微不足道（如 Dyn-HaMR traj ATE=1.4cm、HaWoR M3 残差
=0.4mm）的样本会落入 normal，避免"统计上罕见但视觉上正常"的伪异常。

评测范围限定三管线 uid 交集（baseline 213 / focal700 213）。

Usage:
  python scripts/build_anomaly_tables_unified.py \
      --eval_json results/full_eval.json \
      --depth_json results/depth_analysis/depth_report.json \
      --frozen_file results/hawor_frozen_cache.json \
      --out results/anomaly_unified/baseline.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

METHODS = ["hawor", "dynhamr", "handflow"]
SCALE_COLLAPSE = 0.05
MIRROR_NEG_FRAC_THRESH = 0.3       # A6: 任一手的 M3 neg_frac 超过此值
CHIRALITY_ASYM_THRESH = 1.0        # A5: 双手 PA-MPJPE 不对称度 > 1.0（一手 2x 于另一手）
FROZEN_FRAC_THRESH = 0.10
M1_REL_SEVERE = 2.0
ROBUST_Z_THRESH = 3.0
# 统计类绝对地板：仅 robust-z > 3 不够，还需绝对误差肉眼可感知
ATE_FLOOR_M = 0.02              # traj_outlier: ATE > 2cm 或 rot > 3°
ROT_FLOOR_DEG = 3.0
M3_RESIDUAL_FLOOR_MM = 2.0      # depth_distortion: M3 校正残差 > 2mm
MPJPE_FLOOR_MM = 80.0           # mpjpe_outlier: MPJPE > 80mm
ROOTREL_GAP_FLOOR_MM = 35.0     # root_displacement: rootrel−PA gap > 35mm

FIELDS = ["uid", "method", "category", "mpjpe_mm", "pa_mpjpe_mm", "sim3_scale",
          "ate_m", "rot_err_deg", "m1_rel", "frozen_frac",
          "m3_residual", "rootrel_gap_mm", "pa_asymmetry", "neg_frac_max",
          "z_mpjpe", "z_pa", "z_ate", "z_rot",
          "z_m3_residual", "z_rootrel_gap", "z_pa_asymmetry"]


def load_frozen(path: str) -> dict:
    """Return {uid: frozen_frac}. Supports hawor_frozen_cache.json
    (uid -> [total, left, right]) or error_distribution.csv (frozen_frac 列)."""
    out = {}
    if path.endswith(".json"):
        with open(path) as f:
            for uid, v in json.load(f).items():
                out[uid] = v[0]
    else:
        with open(path) as f:
            for row in csv.DictReader(f):
                if row.get("frozen_frac"):
                    out[row["uid"]] = float(row["frozen_frac"])
    return out


def robust_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    sigma = 1.4826 * mad
    if sigma < 1e-9:  # 退化分布（几乎常数），用均值绝对偏差兜底
        sigma = max(np.mean(np.abs(x - med)), 1e-9)
    return (x - med) / sigma


def build_records(eval_json: str, depth_json: str, frozen_map: dict) -> list[dict]:
    with open(eval_json) as f:
        ev = json.load(f)
    with open(depth_json) as f:
        dp = json.load(f)

    # 三管线 uid 交集
    uid_sets = [{e["uid"] for e in ev["methods"][m]["per_episode"]} for m in METHODS]
    inter = set.intersection(*uid_sets)
    print(f"三管线交集: {len(inter)} 条")

    depth_by = {m: {e["uid"]: e for e in dp["methods"][m]["per_episode"]}
                for m in METHODS}

    records = []
    for m in METHODS:
        for ep in ev["methods"][m]["per_episode"]:
            uid = ep["uid"]
            if uid not in inter:
                continue
            h_both = ep["hand"]["both"]
            h_left = ep["hand"].get("left", {})
            h_right = ep["hand"].get("right", {})
            t = ep["traj"]
            d_ep = depth_by[m].get(uid, {})
            m1_rel = d_ep.get("m1_hcde", {}).get("both_rel", {}).get("signed_mean")

            # A2: M3 校正残差 = |raw - corrected|
            m3 = d_ep.get("m3_cde", {})
            m3_raw = m3.get("both", {}).get("signed_mean")
            m3_cor = m3.get("both_corrected", {}).get("signed_mean")
            m3_res = float(abs(m3_raw - m3_cor)) if (m3_raw is not None and m3_cor is not None) else float("nan")

            # A3: rootrel − PA-MPJPE gap（腕部位移成分）
            rr = h_both.get("mpjpe_rootrel_mm")
            pa = h_both.get("pa_mpjpe_mm")
            rootrel_gap = float(rr - pa) if (rr is not None and pa is not None) else float("nan")

            # A5: 双手 PA-MPJPE 不对称度 = max/min − 1
            l_pa = h_left.get("pa_mpjpe_mm")
            r_pa = h_right.get("pa_mpjpe_mm")
            if l_pa is not None and r_pa is not None and min(l_pa, r_pa) > 0:
                pa_asym = float(max(l_pa, r_pa) / min(l_pa, r_pa) - 1.0)
            else:
                pa_asym = float("nan")

            # A6: M3 负深度帧占比（取左右手最大值）
            ln = m3.get("left_neg_frac")
            rn = m3.get("right_neg_frac")
            neg_frac_max = float(max(ln, rn)) if (ln is not None and rn is not None) else float("nan")

            records.append({
                "uid": uid,
                "method": m,
                "mpjpe_mm": float(h_both["mpjpe_mm"]),
                "pa_mpjpe_mm": float(pa),
                "sim3_scale": float(ep["sim3_scale"]),
                "ate_m": float(t["ate_rmse_m"]),
                "rot_err_deg": float(t["rot_err_mean_deg"]),
                "m1_rel": float(m1_rel) if m1_rel is not None else float("nan"),
                "frozen_frac": frozen_map.get(uid, 0.0) if m == "hawor" else 0.0,
                "m3_residual": m3_res,
                "rootrel_gap_mm": rootrel_gap,
                "pa_asymmetry": pa_asym,
                "neg_frac_max": neg_frac_max,
            })
    return records


def classify(records: list[dict]) -> list[dict]:
    # 方法内 robust z-score（基于交集样本自身分布）
    z_pairs = [
        ("mpjpe_mm", "z_mpjpe"),
        ("pa_mpjpe_mm", "z_pa"),
        ("ate_m", "z_ate"),
        ("rot_err_deg", "z_rot"),
        ("m3_residual", "z_m3_residual"),        # A2
        ("rootrel_gap_mm", "z_rootrel_gap"),      # A3
        ("pa_asymmetry", "z_pa_asymmetry"),        # A5
    ]
    for m in METHODS:
        sub = [r for r in records if r["method"] == m]
        for key, zkey in z_pairs:
            vals = np.array([r[key] for r in sub if not np.isnan(r[key])])
            if len(vals) == 0:
                for r in sub:
                    r[zkey] = float("nan")
                continue
            zs = robust_z(vals)
            # 回填：有值的样本赋 z，NaN 的赋 NaN
            idx = 0
            for r in sub:
                if not np.isnan(r[key]):
                    r[zkey] = float(zs[idx])
                    idx += 1
                else:
                    r[zkey] = float("nan")

    # 优先级互斥分类（遵循 phase2_plan §4.4: A6>A5>A1(极端)>B1>A1(轻度)>A4>A2/A3）
    # 统计类（#6-10）采用双阈值：robust-z > 3 且绝对误差超过地板值
    for r in records:
        if r["sim3_scale"] < SCALE_COLLAPSE:
            r["category"] = "slam_collapse"                        # A1 极端
        elif (not np.isnan(r["neg_frac_max"])
              and r["neg_frac_max"] > MIRROR_NEG_FRAC_THRESH):
            r["category"] = "mirror_solution"                     # A6
        elif (not np.isnan(r["pa_asymmetry"])
              and r["pa_asymmetry"] > CHIRALITY_ASYM_THRESH):
            r["category"] = "chirality_error"                     # A5
        elif r["frozen_frac"] > FROZEN_FRAC_THRESH:
            r["category"] = "frozen_pose"                          # B1
        elif not np.isnan(r["m1_rel"]) and r["m1_rel"] > M1_REL_SEVERE:
            r["category"] = "depth_overestimation"                # A1 轻度
        elif (not np.isnan(r["z_m3_residual"])
              and r["z_m3_residual"] > ROBUST_Z_THRESH
              and r["m3_residual"] > M3_RESIDUAL_FLOOR_MM):
            r["category"] = "depth_distortion"                    # A2
        elif (not np.isnan(r["z_rootrel_gap"])
              and r["z_rootrel_gap"] > ROBUST_Z_THRESH
              and r["rootrel_gap_mm"] > ROOTREL_GAP_FLOOR_MM):
            r["category"] = "root_displacement"                   # A3
        elif ((r["z_ate"] > ROBUST_Z_THRESH or r["z_rot"] > ROBUST_Z_THRESH)
              and (r["ate_m"] > ATE_FLOOR_M or r["rot_err_deg"] > ROT_FLOOR_DEG)):
            r["category"] = "traj_outlier"
        elif r["z_pa"] > ROBUST_Z_THRESH:
            r["category"] = "pose_outlier"                         # A4
        elif r["z_mpjpe"] > ROBUST_Z_THRESH and r["mpjpe_mm"] > MPJPE_FLOOR_MM:
            r["category"] = "mpjpe_outlier"
        else:
            r["category"] = "normal"
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_json", required=True)
    ap.add_argument("--depth_json", required=True)
    ap.add_argument("--frozen_file", required=True,
                    help="hawor_frozen_cache.json 或含 frozen_frac 列的 csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    frozen_map = load_frozen(args.frozen_file)
    records = classify(build_records(
        args.eval_json, args.depth_json, frozen_map))

    records.sort(key=lambda r: (r["method"], r["category"], -r["mpjpe_mm"]))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in records:
            w.writerow({k: (f"{r[k]:.4f}" if isinstance(r[k], float) else r[k])
                        for k in FIELDS})

    from collections import Counter
    print(f"[out] {args.out}")
    for m in METHODS:
        c = Counter(r["category"] for r in records if r["method"] == m)
        tot = sum(c.values())
        abn = tot - c.get("normal", 0)
        dist = " · ".join(f"{k} {v}" for k, v in c.most_common()
                          if k != "normal")
        print(f"  {m:9s} 异常={abn}/{tot} ({100 * abn / tot:.1f}%)  {dist}")


if __name__ == "__main__":
    main()
