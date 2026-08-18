"""Phase A depth/distance anomaly analysis (see docs/depth_analysis_metric_spec.md).

Read-only post-processing of ``predictions/{method}/*.npz`` against EgoDex GT:

- M1 HCDE : hand-camera distance error (wrist), signed/abs stats + relative error
- M2      : world MPJPE with rigid-only alignment (scale fixed to 1) vs Sim(3)
- M3 CDE  : camera-frame wrist depth (z) error, raw and scale-corrected
- M4      : relative distance error vs GT distance (binned stats + regression)
- M5      : cross statistics with episode Sim(3) scale
- M6      : mirror anomaly - fraction of valid frames whose predicted wrist
            lies behind the camera (z_cam <= 0), per hand

Outputs (under --out_dir, default ``results/depth_analysis/``):

- ``depth_report.json``  : full per-episode + aggregate report
- ``per_task.csv``       : per-task table, both methods side by side
- ``top20_dynhamr_m1.csv``: worst dynhamr episodes by M1 abs mean
- ``raw_arrays.npz``     : pooled M4/M5 arrays for Phase B plotting

Usage::

    /video_check/data/envs/ego_eval/bin/python scripts/analyze_depth.py \
        --egodex_root data/egodex/test --pred_root predictions \
        --methods hawor dynhamr
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ego_eval.egodex.dataset import list_episodes, load_episode_gt  # noqa: E402
from ego_eval.geometry.transforms import umeyama_sim3, apply_sim3  # noqa: E402
from ego_eval.methods.prediction_io import load_prediction, prediction_path  # noqa: E402

SIDES = ("left", "right")
WRIST = 0
MIN_GT_DIST = 0.05  # m; exclude near-zero GT distances from relative error
BIN_WIDTH = 0.1     # m for M4 binning


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _gather_joint_pairs(pred_joints, gt_joints, valid):
    """Collect valid (pred, gt) joint point clouds (same layout as evaluate.py)."""
    m = (valid
         & np.isfinite(pred_joints).all(-1).any(-1)
         & np.isfinite(gt_joints).all(-1).any(-1))
    p_pts, g_pts = [], []
    for f in range(pred_joints.shape[0]):
        for s in range(2):
            if not m[f, s]:
                continue
            pj, gj = pred_joints[f, s], gt_joints[f, s]
            ok = np.isfinite(pj).all(-1) & np.isfinite(gj).all(-1)
            if ok.sum() >= 3:
                p_pts.append(pj[ok])
                g_pts.append(gj[ok])
    if not p_pts:
        return None, None
    return np.concatenate(p_pts, 0), np.concatenate(g_pts, 0)


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0, "signed_mean": float("nan"), "abs_mean": float("nan"),
                "median": float("nan"), "p90": float("nan")}
    return {"n": int(x.size),
            "signed_mean": float(x.mean()),
            "abs_mean": float(np.abs(x).mean()),
            "median": float(np.median(x)),
            "p90": float(np.percentile(np.abs(x), 90))}


def task_of(uid: str) -> str:
    return uid.rsplit("__", 1)[0]


# --------------------------------------------------------------------------- #
# per-episode analysis
# --------------------------------------------------------------------------- #
def analyze_episode(pred, gt, conf_thresh: float) -> tuple[dict, tuple | None]:
    M = pred.num_frames
    N = min(M, gt.n_frames)

    pred_joints = np.stack(
        [np.asarray(pred.left_joints_world, dtype=np.float64),
         np.asarray(pred.right_joints_world, dtype=np.float64)], axis=1)  # (M,2,21,3)
    pred_valid = np.stack([np.asarray(pred.left_valid, dtype=bool),
                           np.asarray(pred.right_valid, dtype=bool)], axis=1)
    gt_joints = gt.hand_joints_world
    gt_valid = gt.hand_valid

    out: dict = {"n_frames_eval": int(N)}

    # ---------------- Sim(3) fits (same collection as evaluate.py) --------- #
    P, G = _gather_joint_pairs(pred_joints[:N], gt_joints[:N],
                               pred_valid[:N] & gt_valid[:N])
    sim3, rigid = None, None
    if P is not None and P.shape[0] >= 3:
        try:
            sim3 = umeyama_sim3(P, G, with_scale=True)
            rigid = umeyama_sim3(P, G, with_scale=False)
        except Exception:  # noqa: BLE001
            pass
    out["sim3_scale"] = float(sim3[0]) if sim3 is not None else float("nan")

    # ---------------- M1: hand-camera distance error ----------------------- #
    need_cam = pred.T_world_cam is not None
    m1: dict = {}
    dist_records = []  # (d_gt, rel_err) pairs pooled for M4
    if need_cam:
        c_g = gt.T_world_cam[:N, :3, 3]
        c_p = np.asarray(pred.T_world_cam, dtype=np.float64)[:N, :3, 3]
        for si, side in enumerate(SIDES):
            v = pred_valid[:N, si] & gt_valid[:N, si]
            v &= np.isfinite(gt_joints[:N, si, WRIST]).all(-1)
            v &= np.isfinite(pred_joints[:N, si, WRIST]).all(-1)
            if not v.any():
                m1[side] = _stats(np.array([]))
                continue
            d_g = np.linalg.norm(gt_joints[:N, si, WRIST][v] - c_g[v], axis=1)
            d_p = np.linalg.norm(pred_joints[:N, si, WRIST][v] - c_p[v], axis=1)
            e = d_p - d_g
            m1[side] = _stats(e)
            ok = d_g >= MIN_GT_DIST
            rel = e[ok] / d_g[ok]
            m1[side + "_rel"] = _stats(rel)
            dist_records.append((d_g[ok], rel))
        # pooled both hands
        if dist_records:
            dg_all = np.concatenate([r[0] for r in dist_records])
            rel_all = np.concatenate([r[1] for r in dist_records])
            e_all = rel_all * dg_all  # signed distance error again
            m1["both"] = _stats(e_all)
            m1["both_rel"] = _stats(rel_all)
            m4_pool = (dg_all, rel_all)
        else:
            m1["both"] = _stats(np.array([]))
            m1["both_rel"] = _stats(np.array([]))
            m4_pool = None
    else:
        for side in (*SIDES, "both"):
            m1[side] = _stats(np.array([]))
            m1[side + "_rel"] = _stats(np.array([]))
        m4_pool = None
    out["m1_hcde"] = m1

    # ---------------- M2: rigid-only vs Sim(3) world MPJPE ----------------- #
    m2 = {"mpjpe_sim3_mm": float("nan"), "mpjpe_rigid_mm": float("nan"),
          "delta_mm": float("nan")}
    v_all = pred_valid[:N] & gt_valid[:N]
    if v_all.any():
        Pj = pred_joints[:N][v_all]
        Gj = gt_joints[:N][v_all]
        fin = np.isfinite(Pj).all(-1) & np.isfinite(Gj).all(-1)
        Pj, Gj = Pj[fin], Gj[fin]
        if Pj.shape[0] >= 3:
            if sim3 is not None:
                m2["mpjpe_sim3_mm"] = float(
                    np.linalg.norm(apply_sim3(Pj, *sim3) - Gj, axis=-1).mean() * 1e3)
            if rigid is not None:
                m2["mpjpe_rigid_mm"] = float(
                    np.linalg.norm(apply_sim3(Pj, *rigid) - Gj, axis=-1).mean() * 1e3)
            if np.isfinite(m2["mpjpe_sim3_mm"]) and np.isfinite(m2["mpjpe_rigid_mm"]):
                m2["delta_mm"] = m2["mpjpe_rigid_mm"] - m2["mpjpe_sim3_mm"]
    out["m2_wmpjpe_rt"] = m2

    # ---------------- M3: camera-frame wrist depth error ------------------- #
    m3: dict = {}
    if need_cam:
        T_g = gt.T_world_cam[:N]
        T_p = np.asarray(pred.T_world_cam, dtype=np.float64)[:N]
        s = out["sim3_scale"]
        for si, side in enumerate(SIDES):
            v = pred_valid[:N, si] & gt_valid[:N, si]
            v &= np.isfinite(gt_joints[:N, si, WRIST]).all(-1)
            v &= np.isfinite(pred_joints[:N, si, WRIST]).all(-1)
            if not v.any():
                m3[side] = _stats(np.array([]))
                m3[side + "_corrected"] = _stats(np.array([]))
                m3[side + "_neg_frac"] = float("nan")
                continue
            zg = (np.transpose(T_g[v, :3, :3], (0, 2, 1))
                  @ (gt_joints[:N, si, WRIST][v] - T_g[v, :3, 3])[..., None]
                  )[..., 2, 0]
            zp = (np.transpose(T_p[v, :3, :3], (0, 2, 1))
                  @ (pred_joints[:N, si, WRIST][v] - T_p[v, :3, 3])[..., None]
                  )[..., 2, 0]
            m3[side] = _stats(zp - zg)
            # M6: mirror anomaly - predicted wrist behind the camera plane
            m3[side + "_neg_frac"] = float((zp <= 0).mean())
            if np.isfinite(s) and s > 1e-8:
                m3[side + "_corrected"] = _stats(zp / s - zg)
            else:
                m3[side + "_corrected"] = _stats(np.array([]))
        # pooled over both hands (recompute directly for correctness)
        zg_list, zp_list = [], []
        for si in range(2):
            v = pred_valid[:N, si] & gt_valid[:N, si]
            v &= np.isfinite(gt_joints[:N, si, WRIST]).all(-1)
            v &= np.isfinite(pred_joints[:N, si, WRIST]).all(-1)
            if not v.any():
                continue
            zg_list.append((np.transpose(T_g[v, :3, :3], (0, 2, 1))
                            @ (gt_joints[:N, si, WRIST][v] - T_g[v, :3, 3])[..., None]
                            )[..., 2, 0])
            zp_list.append((np.transpose(T_p[v, :3, :3], (0, 2, 1))
                            @ (pred_joints[:N, si, WRIST][v] - T_p[v, :3, 3])[..., None]
                            )[..., 2, 0])
        if zg_list:
            zg_all = np.concatenate(zg_list)
            zp_all = np.concatenate(zp_list)
            m3["both"] = _stats(zp_all - zg_all)
            if np.isfinite(s) and s > 1e-8:
                m3["both_corrected"] = _stats(zp_all / s - zg_all)
            else:
                m3["both_corrected"] = _stats(np.array([]))
        else:
            m3["both"] = _stats(np.array([]))
            m3["both_corrected"] = _stats(np.array([]))
    else:
        for side in (*SIDES, "both"):
            m3[side] = _stats(np.array([]))
            m3[side + "_corrected"] = _stats(np.array([]))
            if side != "both":
                m3[side + "_neg_frac"] = float("nan")
    out["m3_cde"] = m3

    return out, m4_pool


# --------------------------------------------------------------------------- #
# M4 / M5 aggregation
# --------------------------------------------------------------------------- #
def m4_bins(dg: np.ndarray, rel: np.ndarray) -> list[dict]:
    if dg.size == 0:
        return []
    edges = np.arange(0.0, float(dg.max()) + BIN_WIDTH, BIN_WIDTH)
    bins = []
    idx = np.clip(np.digitize(dg, edges) - 1, 0, len(edges) - 2)
    for b in range(len(edges) - 1):
        sel = idx == b
        if not sel.any():
            continue
        r = rel[sel]
        bins.append({"lo_m": float(edges[b]), "hi_m": float(edges[b + 1]),
                     "n": int(sel.sum()), "rel_mean": float(r.mean()),
                     "rel_median": float(np.median(r)),
                     "rel_p90": float(np.percentile(np.abs(r), 90))})
    return bins


def m4_regression(dg: np.ndarray, rel: np.ndarray) -> dict:
    if dg.size < 2:
        return {"slope": float("nan"), "intercept": float("nan"),
                "pearson_r": float("nan"), "n": int(dg.size)}
    slope, intercept = np.polyfit(dg, rel, 1)
    r = np.corrcoef(dg, rel)[0, 1]
    return {"slope": float(slope), "intercept": float(intercept),
            "pearson_r": float(r), "n": int(dg.size)}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--egodex_root", required=True)
    ap.add_argument("--pred_root", default="predictions")
    ap.add_argument("--methods", nargs="+", default=["hawor", "dynhamr"])
    ap.add_argument("--conf_thresh", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--uid", default=None)
    ap.add_argument("--out_dir", default="results/depth_analysis")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    episodes = list_episodes(args.egodex_root)
    if args.uid is not None:
        episodes = [e for e in episodes if e.uid == args.uid]
    if args.limit is not None:
        episodes = episodes[: args.limit]
    ep_by_uid = {e.uid: e for e in episodes}

    report: dict = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "conf_thresh": args.conf_thresh, "methods": {}}
    raw_arrays = {}

    for method in args.methods:
        pred_files = sorted(glob.glob(
            os.path.join(args.pred_root, method, "*.npz")))
        uids = [os.path.splitext(os.path.basename(p))[0] for p in pred_files]
        uids = [u for u in uids if u in ep_by_uid]
        print(f"\n=== method={method}: {len(uids)} episodes ===")

        per_ep = []
        dg_pool, rel_pool = [], []
        for uid in uids:
            try:
                pred = load_prediction(prediction_path(args.pred_root, method, uid))
                gt = load_episode_gt(ep_by_uid[uid], conf_thresh=args.conf_thresh,
                                     max_frames=pred.num_frames)
                res, m4_pool = analyze_episode(pred, gt, args.conf_thresh)
                res["uid"] = uid
                res["task"] = task_of(uid)
                per_ep.append(res)
                if m4_pool is not None:
                    dg_pool.append(m4_pool[0])
                    rel_pool.append(m4_pool[1])
                m1b = res["m1_hcde"]["both"]
                print(f"  [{uid}] n={res['n_frames_eval']} "
                      f"M1signed={m1b['signed_mean']*1e3:+.1f}mm "
                      f"M1abs={m1b['abs_mean']*1e3:.1f}mm "
                      f"s={res['sim3_scale']:.3f} "
                      f"M2rig={res['m2_wmpjpe_rt']['mpjpe_rigid_mm']:.1f}mm")
            except Exception as exc:  # noqa: BLE001
                print(f"  [{uid}] FAILED: {exc}")

        dg = np.concatenate(dg_pool) if dg_pool else np.zeros(0)
        rel = np.concatenate(rel_pool) if rel_pool else np.zeros(0)
        m4 = {"regression": m4_regression(dg, rel), "bins": m4_bins(dg, rel)}

        # ---- M5: per-episode scale vs M1 signed mean ---------------------- #
        s_arr, m1_arr = [], []
        for r in per_ep:
            s = r["sim3_scale"]
            sm = r["m1_hcde"]["both"]["signed_mean"]
            if np.isfinite(s) and np.isfinite(sm) and r["m1_hcde"]["both"]["n"] > 0:
                s_arr.append(s)
                m1_arr.append(sm)
        s_arr, m1_arr = np.asarray(s_arr), np.asarray(m1_arr)
        m5 = {"n": int(s_arr.size),
              "scale_mean": float(s_arr.mean()) if s_arr.size else float("nan"),
              "scale_median": float(np.median(s_arr)) if s_arr.size else float("nan"),
              "pearson_r_scale_vs_m1":
                  float(np.corrcoef(s_arr, m1_arr)[0, 1]) if s_arr.size >= 2 else float("nan")}

        # ---- M6: mirror anomaly aggregate --------------------------------- #
        m6 = {}
        for side in SIDES:
            fr, w = [], []
            for r in per_ep:
                nf = r["m3_cde"].get(side + "_neg_frac", float("nan"))
                n = r["m3_cde"][side]["n"]
                if np.isfinite(nf) and n > 0:
                    fr.append(nf)
                    w.append(n)
            m6[side + "_neg_frac"] = (float(np.average(fr, weights=w)) if fr
                                      else float("nan"))
            m6["episodes_" + side + "_mostly_behind"] = int(sum(f > 0.5 for f in fr))
            m6["episodes_" + side + "_any_behind"] = int(sum(f > 0.0 for f in fr))
        m6["num_episodes"] = len(per_ep)

        # ---- robust M3 (corrected) aggregates ----------------------------- #
        # pooled mean is dominated by episodes with tiny sim3 scale; report
        # per-episode medians and a scale-clipped pool instead.
        corr_ep_signed = [r["m3_cde"]["both_corrected"]["signed_mean"]
                          for r in per_ep
                          if r["m3_cde"]["both_corrected"]["n"] > 0]
        corr_ep_signed = np.asarray([x for x in corr_ep_signed if np.isfinite(x)])
        s_floor = 0.05
        clipped_vals, clipped_w = [], []
        for r in per_ep:
            st = r["m3_cde"]["both_corrected"]
            if st["n"] > 0 and np.isfinite(r["sim3_scale"]) \
                    and r["sim3_scale"] >= s_floor:
                clipped_vals.append(st["signed_mean"])
                clipped_w.append(st["n"])
        m3_robust = {
            "corrected_ep_median_m": float(np.median(corr_ep_signed))
            if corr_ep_signed.size else float("nan"),
            "corrected_ep_median_abs_m": float(np.median(np.abs(corr_ep_signed)))
            if corr_ep_signed.size else float("nan"),
            "corrected_pool_clipped_m": float(np.average(clipped_vals,
                                                         weights=clipped_w))
            if clipped_vals else float("nan"),
            "scale_floor_used": s_floor,
            "num_episodes_clipped": int(len(clipped_vals)),
        }

        # ---- M1 episode-level medians -------------------------------------- #
        # Keep a robust episode-level statistic alongside the pooled,
        # frame-weighted mean.  The latter can be dominated by a few long or
        # catastrophic episodes, while the median describes a typical episode.
        m1_episode_signed = []
        m1_episode_abs = []
        for r in per_ep:
            st = r["m1_hcde"]["both"]
            if st["n"] <= 0:
                continue
            if np.isfinite(st["signed_mean"]):
                m1_episode_signed.append(st["signed_mean"])
            if np.isfinite(st["abs_mean"]):
                m1_episode_abs.append(st["abs_mean"])
        m1_episode_signed = np.asarray(m1_episode_signed, dtype=np.float64)
        m1_episode_abs = np.asarray(m1_episode_abs, dtype=np.float64)

        # ---- aggregate (frame-weighted = pooled stats) -------------------- #
        def _pool(key: str, sub: str):
            vals = []
            w = []
            for r in per_ep:
                st = r[key][sub]
                if st["n"] > 0:
                    vals.append(st["signed_mean"])
                    w.append(st["n"])
            return float(np.average(vals, weights=w)) if vals else float("nan")

        m1_signed_overall = _pool("m1_hcde", "both")

        report["methods"][method] = {
            "per_episode": per_ep,
            "m4": m4,
            "m5": m5,
            "m6_mirror": m6,
            "m3_robust": m3_robust,
            "aggregate": {
                "num_episodes": len(per_ep),
                "m1_signed_mean_m": m1_signed_overall,
                "m1_abs_mean_m": float(np.abs(rel * dg).mean()) if rel.size else float("nan"),
                "m1_rel_mean": float(rel.mean()) if rel.size else float("nan"),
                "m1_episode_signed_median_m": (
                    float(np.median(m1_episode_signed))
                    if m1_episode_signed.size else float("nan")
                ),
                "m1_episode_abs_median_m": (
                    float(np.median(m1_episode_abs))
                    if m1_episode_abs.size else float("nan")
                ),
                "m2_mpjpe_sim3_mm": float(np.nanmean([
                    r["m2_wmpjpe_rt"]["mpjpe_sim3_mm"] for r in per_ep])),
                "m2_mpjpe_rigid_mm": float(np.nanmean([
                    r["m2_wmpjpe_rt"]["mpjpe_rigid_mm"] for r in per_ep])),
            },
        }
        raw_arrays[f"{method}_m4_dg"] = dg
        raw_arrays[f"{method}_m4_rel"] = rel
        raw_arrays[f"{method}_m5_scale"] = s_arr
        raw_arrays[f"{method}_m5_m1_signed"] = m1_arr

        agg = report["methods"][method]["aggregate"]
        print(f"--- {method}: M1 signed={agg['m1_signed_mean_m']*1e3:+.1f}mm "
              f"rel={agg['m1_rel_mean']:+.3f} | "
              f"M2 sim3={agg['m2_mpjpe_sim3_mm']:.1f}mm "
              f"rigid={agg['m2_mpjpe_rigid_mm']:.1f}mm | "
              f"M4 slope={m4['regression']['slope']:+.3f} "
              f"r={m4['regression']['pearson_r']:+.3f} | "
              f"M5 s_med={m5['scale_median']:.3f} "
              f"corr(s,M1)={m5['pearson_r_scale_vs_m1']:+.3f} | "
              f"M6 negFrac L={m6['left_neg_frac']:.3f} R={m6['right_neg_frac']:.3f} "
              f"(mostly-behind eps L={m6['episodes_left_mostly_behind']} "
              f"R={m6['episodes_right_mostly_behind']}) | "
              f"M3corr epmed={m3_robust['corrected_ep_median_m']*1e3:+.1f}mm")

    # ---- per-task CSV ----------------------------------------------------- #
    tasks = sorted({r["task"] for m in report["methods"].values()
                    for r in m["per_episode"]})
    csv_path = os.path.join(args.out_dir, "per_task.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        header = ["task"]
        for method in args.methods:
            header += [f"{method}_m1_abs_mm", f"{method}_m2_rigid_mm",
                       f"{method}_sim3_scale", f"{method}_n_ep"]
        w.writerow(header)
        for task in tasks:
            row = [task]
            for method in args.methods:
                rs = [r for r in report["methods"][method]["per_episode"]
                      if r["task"] == task]
                n = sum(r["m1_hcde"]["both"]["n"] for r in rs)
                m1 = (sum(r["m1_hcde"]["both"]["abs_mean"]
                          * r["m1_hcde"]["both"]["n"] for r in rs
                          if r["m1_hcde"]["both"]["n"] > 0) / n
                      if n else float("nan"))
                m2 = np.nanmean([r["m2_wmpjpe_rt"]["mpjpe_rigid_mm"] for r in rs]) \
                    if rs else float("nan")
                ss = np.nanmean([r["sim3_scale"] for r in rs]) if rs else float("nan")
                row += [f"{m1*1e3:.2f}" if np.isfinite(m1) else "",
                        f"{m2:.2f}" if np.isfinite(m2) else "",
                        f"{ss:.4f}" if np.isfinite(ss) else "", str(len(rs))]
            w.writerow(row)
    print(f"\n[csv] per-task table -> {csv_path}")

    # ---- top20 dynhamr by M1 abs mean ------------------------------------- #
    if "dynhamr" in report["methods"]:
        rows = [r for r in report["methods"]["dynhamr"]["per_episode"]
                if r["m1_hcde"]["both"]["n"] > 0]
        rows.sort(key=lambda r: r["m1_hcde"]["both"]["abs_mean"], reverse=True)
        top_path = os.path.join(args.out_dir, "top20_dynhamr_m1.csv")
        with open(top_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rank", "uid", "m1_abs_mm", "m1_signed_mm", "m1_rel_mean",
                        "m2_sim3_mm", "m2_rigid_mm", "sim3_scale"])
            for i, r in enumerate(rows[:20], 1):
                m1, m2, s = r["m1_hcde"], r["m2_wmpjpe_rt"], r["sim3_scale"]
                w.writerow([i, r["uid"], f"{m1['both']['abs_mean']*1e3:.2f}",
                            f"{m1['both']['signed_mean']*1e3:.2f}",
                            f"{m1['both_rel']['signed_mean']:+.4f}",
                            f"{m2['mpjpe_sim3_mm']:.2f}",
                            f"{m2['mpjpe_rigid_mm']:.2f}", f"{s:.4f}"])
        print(f"[csv] top20 dynhamr  -> {top_path}")

    # ---- save --------------------------------------------------------------#
    out_json = os.path.join(args.out_dir, "depth_report.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=1)
    print(f"[json] report -> {out_json}")

    np.savez(os.path.join(args.out_dir, "raw_arrays.npz"), **raw_arrays)
    print(f"[npz] raw arrays -> {os.path.join(args.out_dir, 'raw_arrays.npz')}")


if __name__ == "__main__":
    main()
