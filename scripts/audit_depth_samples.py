"""Audit workbench for Phase A depth metrics (human verification).

Exports ALL intermediate quantities for selected episodes so every metric
(M1/M2/M3/M6) can be recomputed by hand / spreadsheet from raw values:

- per sampled frame & hand: GT/pred wrist world coords, GT/pred camera
  centers, distances d_g/d_p, error e, relative error, camera-frame depths
  z_g/z_p, behind-camera flag
- full per-frame arrays (npz) for re-aggregating episode statistics
- Sim(3)/rigid fit inputs (point clouds) & fitted parameters for M2
- cross-check vs results/depth_analysis/depth_report.json

Usage::

    /video_check/data/envs/ego_eval/bin/python scripts/audit_depth_samples.py \
        --egodex_root data/egodex/test --pred_root predictions \
        --uids basic_fold__2 wipe_kitchen_surfaces__0 wrap__6
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ego_eval.egodex.dataset import list_episodes, load_episode_gt  # noqa: E402
from ego_eval.geometry.transforms import umeyama_sim3, apply_sim3  # noqa: E402
from ego_eval.methods.prediction_io import load_prediction, prediction_path  # noqa: E402

WRIST = 0
SIDES = ("left", "right")
MIN_GT_DIST = 0.05


def gather_points(pred_joints, gt_joints, valid):
    """Same collection rule as evaluate.py::_fit_sim3_for_hands."""
    m = (valid
         & np.isfinite(pred_joints).all(-1).any(-1)
         & np.isfinite(gt_joints).all(-1).any(-1))
    p_pts, g_pts, tags = [], [], []
    for f in range(pred_joints.shape[0]):
        for s in range(2):
            if not m[f, s]:
                continue
            pj, gj = pred_joints[f, s], gt_joints[f, s]
            ok = np.isfinite(pj).all(-1) & np.isfinite(gj).all(-1)
            if ok.sum() >= 3:
                p_pts.append(pj[ok])
                g_pts.append(gj[ok])
                tags.extend([(f, s)] * int(ok.sum()))
    if not p_pts:
        return None, None, []
    return np.concatenate(p_pts, 0), np.concatenate(g_pts, 0), tags


def audit_episode(method: str, uid: str, ep, pred_root: str,
                  egodex_root: str, conf_thresh: float,
                  n_samples: int, out_dir: str) -> None:
    pred = load_prediction(prediction_path(pred_root, method, uid))
    gt = load_episode_gt(ep, conf_thresh=conf_thresh,
                         max_frames=pred.num_frames)
    M, N = pred.num_frames, min(pred.num_frames, gt.n_frames)

    pred_joints = np.stack(
        [np.asarray(pred.left_joints_world, dtype=np.float64),
         np.asarray(pred.right_joints_world, dtype=np.float64)], axis=1)
    pred_valid = np.stack([np.asarray(pred.left_valid, dtype=bool),
                           np.asarray(pred.right_valid, dtype=bool)], axis=1)
    gt_joints, gt_valid = gt.hand_joints_world, gt.hand_valid

    tag = f"{method}__{uid}"
    stem = os.path.join(out_dir, tag)

    header = {
        "method": method, "uid": uid,
        "gt_source": ep.hdf5_path,
        "pred_source": prediction_path(pred_root, method, uid),
        "n_frames_eval": N, "conf_thresh": conf_thresh,
    }

    has_cam = pred.T_world_cam is not None
    T_p = (np.asarray(pred.T_world_cam, dtype=np.float64)[:N]
           if has_cam else None)
    T_g = gt.T_world_cam[:N]

    # --------------------------------------------------------------------- #
    # M2 fits (independent recomputation)
    # --------------------------------------------------------------------- #
    P, G, tags = gather_points(pred_joints[:N], gt_joints[:N],
                               pred_valid[:N] & gt_valid[:N])
    m2 = {"n_fit_points": int(P.shape[0]) if P is not None else 0}
    if P is not None and P.shape[0] >= 3:
        s, R, t = umeyama_sim3(P, G, with_scale=True)
        s1, R1, t1 = umeyama_sim3(P, G, with_scale=False)
        v_all = pred_valid[:N] & gt_valid[:N]
        Pj = pred_joints[:N][v_all]
        Gj = gt_joints[:N][v_all]
        fin = np.isfinite(Pj).all(-1) & np.isfinite(Gj).all(-1)
        Pj, Gj = Pj[fin], Gj[fin]
        m2.update({
            "sim3": {"scale": float(s), "R": R.tolist(), "t": t.tolist()},
            "rigid": {"scale": float(s1), "R": R1.tolist(), "t": t1.tolist()},
            "mpjpe_sim3_mm": float(np.linalg.norm(
                apply_sim3(Pj, s, R, t) - Gj, axis=-1).mean() * 1e3),
            "mpjpe_rigid_mm": float(np.linalg.norm(
                apply_sim3(Pj, s1, R1, t1) - Gj, axis=-1).mean() * 1e3),
            "n_metric_points": int(Pj.shape[0]),
        })
        np.savez(stem + "_sim3_points.npz",
                 fit_pred_points=P, fit_gt_points=G,
                 fit_point_frame_side=np.asarray(tags, dtype=np.int64),
                 metric_pred_points=Pj, metric_gt_points=Gj)
    header["m2"] = m2

    # --------------------------------------------------------------------- #
    # M1 / M3 / M6 per-frame arrays
    # --------------------------------------------------------------------- #
    rows = []
    arrays = {}
    m1_agg, m3_agg, m6_agg = {}, {}, {}
    if has_cam:
        c_g = T_g[:, :3, 3]
        c_p = T_p[:, :3, 3]
        for si, side in enumerate(SIDES):
            v = pred_valid[:N, si] & gt_valid[:N, si]
            v &= np.isfinite(gt_joints[:N, si, WRIST]).all(-1)
            v &= np.isfinite(pred_joints[:N, si, WRIST]).all(-1)
            fr = np.where(v)[0]
            if fr.size == 0:
                continue
            Jg = gt_joints[:N, si, WRIST][v]
            Jp = pred_joints[:N, si, WRIST][v]
            dg = np.linalg.norm(Jg - c_g[v], axis=1)
            dp = np.linalg.norm(Jp - c_p[v], axis=1)
            e = dp - dg
            ok = dg >= MIN_GT_DIST
            rel = np.full_like(e, np.nan)
            rel[ok] = e[ok] / dg[ok]
            zg = (np.transpose(T_g[v, :3, :3], (0, 2, 1))
                  @ (Jg - c_g[v])[..., None])[..., 2, 0]
            zp = (np.transpose(T_p[v, :3, :3], (0, 2, 1))
                  @ (Jp - c_p[v])[..., None])[..., 2, 0]
            arrays[f"{side}_frames"] = fr
            arrays[f"{side}_dg"], arrays[f"{side}_dp"] = dg, dp
            arrays[f"{side}_e"], arrays[f"{side}_rel"] = e, rel
            arrays[f"{side}_zg"], arrays[f"{side}_zp"] = zg, zp
            arrays[f"{side}_Jg"], arrays[f"{side}_Jp"] = Jg, Jp
            arrays[f"{side}_cg"], arrays[f"{side}_cp"] = c_g[v], c_p[v]

            m1_agg[side] = {"n": int(fr.size),
                            "signed_mean": float(e.mean()),
                            "abs_mean": float(np.abs(e).mean()),
                            "rel_mean": float(rel[ok].mean())}
            m3_agg[side] = {"signed_mean": float((zp - zg).mean()),
                            "abs_mean": float(np.abs(zp - zg).mean())}
            s = header["m2"].get("sim3", {}).get("scale", float("nan"))
            if np.isfinite(s) and s > 1e-8:
                m3_agg[side + "_corrected"] = float((zp / s - zg).mean())
            m6_agg[side + "_neg_frac"] = float((zp <= 0).mean())

            for f, jg, jp, d1, d2, ee, rr, z1, z2 in zip(
                    fr, Jg, Jp, dg, dp, e, rel, zg, zp):
                rows.append({
                    "frame": int(f), "side": side,
                    "Jg_wrist_world_x": jg[0], "Jg_wrist_world_y": jg[1],
                    "Jg_wrist_world_z": jg[2],
                    "Jp_wrist_world_x": jp[0], "Jp_wrist_world_y": jp[1],
                    "Jp_wrist_world_z": jp[2],
                    "cg_x": c_g[f][0], "cg_y": c_g[f][1], "cg_z": c_g[f][2],
                    "cp_x": c_p[f][0], "cp_y": c_p[f][1], "cp_z": c_p[f][2],
                    "d_g_m": d1, "d_p_m": d2, "e_m": ee, "rel_err": rr,
                    "z_g_m": z1, "z_p_m": z2, "behind_cam": bool(z2 <= 0),
                })

    header["m1"] = m1_agg
    header["m3"] = m3_agg
    header["m6"] = m6_agg

    # --------------------------------------------------------------------- #
    # sampled-frame CSV (for hand calculation) + full npz
    # --------------------------------------------------------------------- #
    if rows:
        idx = np.linspace(0, len(rows) - 1, min(n_samples, len(rows))).astype(int)
        sampled = [rows[i] for i in sorted(set(idx))]
        with open(stem + "_sampled_frames.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sampled[0].keys()))
            w.writeheader()
            for r in sampled:
                for k in r:
                    if isinstance(r[k], (float, np.floating)):
                        r[k] = float(f"{r[k]:.6f}")
                w.writerow(r)
        np.savez(stem + "_full_arrays.npz", **arrays)

    # cross-check against depth_report.json if present
    rep_path = os.path.join(os.path.dirname(out_dir), "depth_report.json")
    header["report_crosscheck"] = None
    if os.path.exists(rep_path):
        rep = json.load(open(rep_path))
        for e in rep["methods"].get(method, {}).get("per_episode", []):
            if e.get("uid") == uid:
                header["report_crosscheck"] = {
                    "m1_both_signed_mean_m": e["m1_hcde"]["both"]["signed_mean"],
                    "m2_mpjpe_sim3_mm": e["m2_wmpjpe_rt"]["mpjpe_sim3_mm"],
                    "m2_mpjpe_rigid_mm": e["m2_wmpjpe_rt"]["mpjpe_rigid_mm"],
                    "sim3_scale": e["sim3_scale"],
                    "left_neg_frac": e["m3_cde"].get("left_neg_frac"),
                    "right_neg_frac": e["m3_cde"].get("right_neg_frac"),
                }
                break

    with open(stem + "_header.json", "w") as f:
        json.dump(header, f, indent=1)
    print(f"[{tag}] n_eval={N} fit_pts={m2['n_fit_points']} "
          f"rows={len(rows)} -> {stem}_*")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--egodex_root", required=True)
    ap.add_argument("--pred_root", default="predictions")
    ap.add_argument("--methods", nargs="+", default=["hawor", "dynhamr"])
    ap.add_argument("--uids", nargs="+",
                    default=["basic_fold__2", "wipe_kitchen_surfaces__0",
                             "wrap__6", "make_sandwich__8"])
    ap.add_argument("--conf_thresh", type=float, default=0.5)
    ap.add_argument("--n_samples", type=int, default=15)
    ap.add_argument("--out_dir", default="results/depth_analysis/audit")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    eps = {e.uid: e for e in list_episodes(args.egodex_root)}
    for method in args.methods:
        for uid in args.uids:
            if uid not in eps:
                print(f"[skip] {uid} not in dataset")
                continue
            try:
                audit_episode(method, uid, eps[uid], args.pred_root,
                              args.egodex_root, args.conf_thresh,
                              args.n_samples, args.out_dir)
            except FileNotFoundError as exc:
                print(f"[skip] {method}__{uid}: {exc}")


if __name__ == "__main__":
    main()
