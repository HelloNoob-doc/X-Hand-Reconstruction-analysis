"""阶段二 D2:三方法误差成分分解与错误占比统计(只读分析)。

对每条 episode 将近似总度量误差 M2_rigid 分解为三个成分:
  scale_c = M2_rigid − M2_sim3   尺度成分(Sim(3) 对齐吸收掉的部分)
  trans_c = M2_sim3 − PA-MPJPE   全局旋转/平移残余
  pose_c  = PA-MPJPE             纯构型/姿态误差
(成分非严格可加,为诊断性近似;口径:both 手,conf_thresh=0.5)

产出 results/error_composition/:
  decomp_<method>.csv   逐 episode 分解明细
  composition.csv       帧数加权的方法级成分占比(full / 三管线交集两口径)
  composition.json      汇总 JSON(含 top 尺度误差 episode)

Usage:
    /video_check/data/envs/ego_eval/bin/python scripts/error_composition.py
"""

from __future__ import annotations

import csv
import json
import os

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FULL_EVAL = os.path.join(_PROJECT_ROOT, "results", "full_eval.json")
DEPTH_REPORT = os.path.join(_PROJECT_ROOT, "results", "depth_analysis",
                            "depth_report.json")
OUT_DIR = os.path.join(_PROJECT_ROOT, "results", "error_composition")

METHODS = ("dynhamr", "hawor", "handflow")


def _finite(*vals) -> bool:
    return all(v is not None and v == v and abs(v) < 1e9 for v in vals)


def build_rows(method: str, eval_eps: list, depth_eps: list) -> list:
    """Join full_eval(W MPJPE/PA) with depth_report(M2) per uid."""
    ev = {e["uid"]: e for e in eval_eps}
    rows = []
    for d in depth_eps:
        uid = d["uid"]
        e = ev.get(uid)
        if e is None:
            continue
        both = e["hand"]["both"]
        wmpjpe = both.get("mpjpe_mm")
        pa = both.get("pa_mpjpe_mm")
        rootrel = both.get("mpjpe_rootrel_mm")
        m2 = d.get("m2_wmpjpe_rt", {})
        rigid = m2.get("mpjpe_rigid_mm")
        sim3 = m2.get("mpjpe_sim3_mm")
        if not _finite(wmpjpe, pa, rigid):
            continue
        scale_c = max(rigid - (sim3 if _finite(sim3) else wmpjpe), 0.0)
        trans_c = max((sim3 if _finite(sim3) else wmpjpe) - pa, 0.0)
        pose_c = max(pa, 0.0)
        total = scale_c + trans_c + pose_c
        if total <= 0:
            continue
        s = d.get("sim3_scale")
        m1 = d.get("m1_hcde", {}).get("both_rel", {})
        rows.append({
            "uid": uid, "task": d.get("task", ""),
            "n_frames": d.get("n_frames_eval", 0),
            "s_hat": s if _finite(s) else None,
            "m1_rel": m1.get("signed_mean"),
            "rigid_mm": rigid, "wmpjpe_mm": wmpjpe, "pa_mm": pa,
            "rootrel_mm": rootrel,
            "scale_c_mm": scale_c, "trans_c_mm": trans_c,
            "pose_c_mm": pose_c,
            "scale_frac": scale_c / total, "trans_frac": trans_c / total,
            "pose_frac": pose_c / total,
        })
    return rows


def weighted_composition(rows: list) -> dict:
    """帧数加权的成分占比 + 汇总统计。"""
    w = float(sum(r["n_frames"] for r in rows)) or 1.0
    comp = {k: sum(r[k] * r["n_frames"] for r in rows) / w
            for k in ("scale_frac", "trans_frac", "pose_frac")}
    sh = [r["s_hat"] for r in rows if r["s_hat"] is not None]
    sh.sort()
    return {
        "n_episodes": len(rows),
        "total_frames": int(sum(r["n_frames"] for r in rows)),
        "scale_frac": comp["scale_frac"],
        "trans_frac": comp["trans_frac"],
        "pose_frac": comp["pose_frac"],
        "rigid_mean_mm": sum(r["rigid_mm"] * r["n_frames"] for r in rows) / w,
        "s_hat_median": sh[len(sh) // 2] if sh else None,
        "s_hat_collapse_frac": sum(1 for v in sh if v < 0.05) / len(sh)
        if sh else None,
    }


def main() -> None:
    with open(FULL_EVAL) as f:
        full = json.load(f)
    with open(DEPTH_REPORT) as f:
        depth = json.load(f)

    os.makedirs(OUT_DIR, exist_ok=True)
    all_rows = {}
    for m in METHODS:
        rows = build_rows(m, full["methods"][m]["per_episode"],
                          depth["methods"][m]["per_episode"])
        all_rows[m] = rows
        out_csv = os.path.join(OUT_DIR, f"decomp_{m}.csv")
        with open(out_csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v)
                             for k, v in r.items()})
        print(f"[{m}] {len(rows)} episodes joined -> {out_csv}")

    # 三管线交集口径
    common = (set(r["uid"] for r in all_rows["dynhamr"])
              & set(r["uid"] for r in all_rows["hawor"])
              & set(r["uid"] for r in all_rows["handflow"]))
    print(f"[common] intersection = {len(common)} episodes")

    summary = {"scope_full": {}, "scope_common_213": {}}
    for m in METHODS:
        summary["scope_full"][m] = weighted_composition(all_rows[m])
        summary["scope_common_213"][m] = weighted_composition(
            [r for r in all_rows[m] if r["uid"] in common])

    # top 尺度误差 episode(按 scale_frac,且 rigid>200mm)
    summary["top_scale_error"] = {
        m: sorted([r for r in all_rows[m] if r["rigid_mm"] > 200],
                  key=lambda r: -r["scale_frac"])[:10]
        for m in METHODS}

    with open(os.path.join(OUT_DIR, "composition.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)

    # 控制台摘要
    for scope in ("scope_full", "scope_common_213"):
        print(f"\n=== {scope} ===")
        for m in METHODS:
            s = summary[scope][m]
            print(f"  {m:9s} n={s['n_episodes']:4d}  "
                  f"scale {s['scale_frac']*100:5.1f}%  "
                  f"trans {s['trans_frac']*100:5.1f}%  "
                  f"pose  {s['pose_frac']*100:5.1f}%  "
                  f"| rigid {s['rigid_mean_mm']:7.1f}mm  "
                  f"s_hat_med {s['s_hat_median']:.3f}  "
                  f"collapse(<0.05) {s['s_hat_collapse_frac']*100:.1f}%")

    # composition.csv 扁平表
    with open(os.path.join(OUT_DIR, "composition.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["scope", "method", "n_episodes", "scale_frac",
                     "trans_frac", "pose_frac", "rigid_mean_mm",
                     "s_hat_median", "s_hat_collapse_frac"])
        for scope in ("scope_full", "scope_common_213"):
            for m in METHODS:
                s = summary[scope][m]
                wr.writerow([scope, m, s["n_episodes"],
                             f"{s['scale_frac']:.4f}",
                             f"{s['trans_frac']:.4f}",
                             f"{s['pose_frac']:.4f}",
                             f"{s['rigid_mean_mm']:.2f}",
                             f"{s['s_hat_median']:.4f}"
                             if s["s_hat_median"] else "",
                             f"{s['s_hat_collapse_frac']:.4f}"
                             if s["s_hat_collapse_frac"] is not None else ""])
    print(f"\nsaved -> {OUT_DIR}")


if __name__ == "__main__":
    main()
