"""Phase B visualizations for the depth/distance analysis (V1-V6).

Reads results from ``results/depth_analysis/`` (depth_report.json +
raw_arrays.npz) and, for episode-level figures, loads GT/predictions
read-only. Outputs PNGs to ``results/depth_analysis/figs/``.

Usage::

    /video_check/data/envs/ego_eval/bin/python scripts/plot_depth.py \
        --egodex_root data/egodex/test --pred_root predictions
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ego_eval.egodex.dataset import list_episodes, load_episode_gt  # noqa: E402
from ego_eval.geometry.transforms import umeyama_sim3, apply_sim3  # noqa: E402
from ego_eval.methods.prediction_io import load_prediction, prediction_path  # noqa: E402

WRIST = 0
MIN_GT_DIST = 0.05
METHOD_COLORS = {"hawor": "tab:green", "dynhamr": "tab:red"}


# --------------------------------------------------------------------------- #
# data loading helpers
# --------------------------------------------------------------------------- #
def load_episode_pack(uid: str, ep, pred_root: str, methods, conf_thresh: float):
    """Load GT + per-method prediction arrays for one episode."""
    preds = {}
    for m in methods:
        path = prediction_path(pred_root, m, uid)
        if os.path.exists(path):
            preds[m] = load_prediction(path)
    if not preds:
        return None
    nmax = max(p.num_frames for p in preds.values())
    gt = load_episode_gt(ep, conf_thresh=conf_thresh, max_frames=nmax)
    return gt, preds


def wrist_distance_series(gt, pred):
    """Per-frame mean (over valid hands) wrist-camera distance.

    Returns (frames, d_gt, d_pred) with NaN where unavailable.
    """
    N = min(pred.num_frames, gt.n_frames)
    T_p = np.asarray(pred.T_world_cam, dtype=np.float64)
    if T_p.size == 0:
        return None
    c_g = gt.T_world_cam[:N, :3, 3]
    c_p = T_p[:N, :3, 3]
    cnt = np.zeros(N)
    d_g = np.zeros(N)
    d_p = np.zeros(N)
    for si in range(2):
        v = (pred.left_valid[:N] if si == 0 else pred.right_valid[:N]) \
            & gt.hand_valid[:N, si]
        Jg = gt.hand_joints_world[:N, si, WRIST]
        Jp = (np.asarray(pred.left_joints_world, dtype=np.float64)[:N, WRIST] if si == 0
              else np.asarray(pred.right_joints_world, dtype=np.float64)[:N, WRIST])
        v &= np.isfinite(Jg).all(-1) & np.isfinite(Jp).all(-1)
        if not v.any():
            continue
        d_g[v] += np.linalg.norm(Jg[v] - c_g[v], axis=1)
        d_p[v] += np.linalg.norm(Jp[v] - c_p[v], axis=1)
        cnt[v] += 1
    ok = cnt > 0
    dg_out = np.full(N, np.nan)
    dp_out = np.full(N, np.nan)
    dg_out[ok] = d_g[ok] / cnt[ok]
    dp_out[ok] = d_p[ok] / cnt[ok]
    return np.arange(N), dg_out, dp_out


def cam_frame_depth_series(gt, pred):
    """Per-frame wrist depth in each method's own camera frame, per hand."""
    N = min(pred.num_frames, gt.n_frames)
    T_p = np.asarray(pred.T_world_cam, dtype=np.float64)
    if T_p.size == 0:
        return None
    out = {}
    for si, side in enumerate(("left", "right")):
        v = (pred.left_valid[:N] if si == 0 else pred.right_valid[:N]) \
            & gt.hand_valid[:N, si]
        Jp = (np.asarray(pred.left_joints_world, dtype=np.float64)[:N, WRIST] if si == 0
              else np.asarray(pred.right_joints_world, dtype=np.float64)[:N, WRIST])
        v &= np.isfinite(Jp).all(-1)
        zp = np.full(N, np.nan)
        if v.any():
            R = T_p[v, :3, :3]
            c = T_p[v, :3, 3]
            zp[v] = np.einsum("nij,nj->ni", np.transpose(R, (0, 2, 1)),
                              Jp[v] - c)[:, 2]
        out[side] = zp
    return out


def gather_fit_points(pred, gt, N):
    pred_joints = np.stack(
        [np.asarray(pred.left_joints_world, dtype=np.float64)[:N],
         np.asarray(pred.right_joints_world, dtype=np.float64)[:N]], axis=1)
    pred_valid = np.stack([np.asarray(pred.left_valid, dtype=bool)[:N],
                           np.asarray(pred.right_valid, dtype=bool)[:N]], axis=1)
    m = (pred_valid & gt.hand_valid[:N]
         & np.isfinite(pred_joints).all(-1).any(-1)
         & np.isfinite(gt.hand_joints_world[:N]).all(-1).any(-1))
    p_pts, g_pts = [], []
    for f in range(N):
        for s in range(2):
            if not m[f, s]:
                continue
            pj = pred_joints[f, s]
            gj = gt.hand_joints_world[:N][f, s]
            ok = np.isfinite(pj).all(-1) & np.isfinite(gj).all(-1)
            if ok.sum() >= 3:
                p_pts.append(pj[ok])
                g_pts.append(gj[ok])
    if not p_pts:
        return None, None
    return np.concatenate(p_pts, 0), np.concatenate(g_pts, 0)


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def fig_v1_distance_series(uids, ep_by_uid, pred_root, methods, conf, fig_dir):
    """V1: per-frame wrist-camera distance time series."""
    for uid in uids:
        if uid not in ep_by_uid:
            continue
        pack = load_episode_pack(uid, ep_by_uid[uid], pred_root, methods, conf)
        if pack is None:
            continue
        gt, preds = pack
        fig, ax = plt.subplots(figsize=(10, 4))
        dg_all = None
        for m in methods:
            if m not in preds:
                continue
            s = wrist_distance_series(gt, preds[m])
            if s is None:
                continue
            fr, dg, dp = s
            if dg_all is None:
                dg_all = dg
                ax.plot(fr, dg, color="k", lw=1.5, label="GT", alpha=0.9)
            ax.plot(fr, dp, color=METHOD_COLORS[m], lw=1.0, alpha=0.85, label=m)
        ax.set_xlabel("frame")
        ax.set_ylabel("wrist-camera distance (m)")
        ax.set_title(f"V1 hand-camera distance  [{uid}]")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"v1_distance_{uid}.png"), dpi=150)
        plt.close(fig)
        print(f"[V1] {uid}")


def fig_v2_m4_scatter(raw, fig_dir, bin_width=0.1):
    """V2: M4 scatter + binned medians, both methods side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, m in zip(axes, ("hawor", "dynhamr")):
        dg = raw[f"{m}_m4_dg"]
        rel = raw[f"{m}_m4_rel"]
        if dg.size == 0:
            continue
        sel = np.abs(rel) < np.percentile(np.abs(rel), 99)  # clip outliers
        ax.scatter(dg[sel], rel[sel], s=3, alpha=0.12,
                   color=METHOD_COLORS[m], rasterized=True)
        # binned median + IQR
        edges = np.arange(0.0, float(dg.max()) + bin_width, bin_width)
        idx = np.clip(np.digitize(dg, edges) - 1, 0, len(edges) - 2)
        bx, bmed, bq1, bq3 = [], [], [], []
        for b in range(len(edges) - 1):
            s = idx == b
            if s.sum() >= 10:
                r = rel[s]
                bx.append((edges[b] + edges[b + 1]) / 2)
                bmed.append(np.median(r))
                bq1.append(np.percentile(r, 25))
                bq3.append(np.percentile(r, 75))
        bx = np.asarray(bx)
        ax.fill_between(bx, bq1, bq3, color="gray", alpha=0.5, label="IQR")
        ax.plot(bx, bmed, "k-o", ms=3, lw=1.5, label="binned median")
        if dg[sel].size > 2:
            k, c0 = np.polyfit(dg[sel], rel[sel], 1)
            xs = np.linspace(dg[sel].min(), dg[sel].max(), 50)
            ax.plot(xs, k * xs + c0, "r--", lw=1,
                    label=f"fit: slope={k:+.2f}")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("GT wrist-camera distance (m)")
        ax.set_title(f"{m}  (n={dg.size} frames)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("relative distance error (d_pred - d_gt)/d_gt")
    fig.suptitle("V2 distance error vs GT distance (M4)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "v2_m4_scatter.png"), dpi=150)
    plt.close(fig)
    print("[V2] saved")


def fig_v3_3d_traj(uids, ep_by_uid, pred_root, conf, fig_dir,
                   method="dynhamr"):
    """V3: 3D wrist + camera-center trajectories, raw and rigid-aligned."""
    for uid in uids:
        if uid not in ep_by_uid:
            continue
        pack = load_episode_pack(uid, ep_by_uid[uid], pred_root, [method], conf)
        if pack is None:
            continue
        gt, preds = pack
        if method not in preds:
            continue
        pred = preds[method]
        N = min(pred.num_frames, gt.n_frames)
        T_p = np.asarray(pred.T_world_cam, dtype=np.float64)
        if T_p.size == 0:
            continue

        # collect trajectories
        def trajs(joints, valid, T):
            wl, wr = [], []
            for si, lst in enumerate((wl, wr)):
                v = valid[:N, si]
                J = joints[:N, si, WRIST]
                v &= np.isfinite(J).all(-1)
                lst.append(J[v])
            return wl[0], wr[0], T[:N, :3, 3]

        gl, gr, cc_g = trajs(gt.hand_joints_world, gt.hand_valid, gt.T_world_cam)
        Pj = np.stack([np.asarray(pred.left_joints_world, dtype=np.float64),
                       np.asarray(pred.right_joints_world, dtype=np.float64)], 1)
        Pv = np.stack([np.asarray(pred.left_valid, dtype=bool),
                       np.asarray(pred.right_valid, dtype=bool)], 1)
        pl, pr, cc_p = trajs(Pj, Pv, T_p)

        # rigid alignment of the predicted world onto GT
        P, G = gather_fit_points(pred, gt, N)
        rig = None
        if P is not None and P.shape[0] >= 3:
            try:
                rig = umeyama_sim3(P, G, with_scale=False)
            except Exception:  # noqa: BLE001
                rig = None

        for tag, do_align in (("raw", False), ("rigid", True)):
            fig = plt.figure(figsize=(12, 5))
            for vi, elev in enumerate((90, 15)):
                ax = fig.add_subplot(1, 2, vi + 1, projection="3d")
                for lst_g, lst_p, col, lab in (
                        (gl, pl, "tab:blue", "left"),
                        (gr, pr, "tab:red", "right")):
                    if lst_g.size:
                        ax.plot(*lst_g.T, color=col, lw=1.2,
                                label=f"GT {lab}")
                    if lst_p.size:
                        pts = apply_sim3(lst_p, *rig) if (do_align and rig) else lst_p
                        ax.plot(*pts.T, color=col, lw=1.2, ls="--",
                                label=f"pred {lab}")
                ax.plot(*cc_g.T, color="k", lw=1.5, label="GT cam")
                cc = apply_sim3(cc_p, *rig) if (do_align and rig) else cc_p
                ax.plot(*cc.T, color="gray", lw=1.5, ls=":", label="pred cam")
                ax.set_title(f"{'top' if vi == 0 else 'side'} view")
                ax.view_init(elev=elev, azim=-60)
                if vi == 0:
                    ax.legend(fontsize=7, loc="upper left")
            title = f"V3 3D trajectories [{uid}] - {method} " \
                    f"({'no alignment' if tag == 'raw' else 'rigid-aligned'})"
            fig.suptitle(title)
            fig.tight_layout()
            fig.savefig(os.path.join(fig_dir, f"v3_traj3d_{uid}_{tag}.png"),
                        dpi=150)
            plt.close(fig)
        print(f"[V3] {uid}")


def fig_v4_distribution(report, raw, fig_dir):
    """V4: per-episode paired scatter + relative-error violin."""
    per_h = {e["uid"]: e for e in report["methods"]["hawor"]["per_episode"]}
    per_d = {e["uid"]: e for e in report["methods"]["dynhamr"]["per_episode"]}
    uids = sorted(set(per_h) & set(per_d))
    pairs = [(per_h[u]["m1_hcde"]["both"]["abs_mean"],
              per_d[u]["m1_hcde"]["both"]["abs_mean"])
             for u in uids
             if per_h[u]["m1_hcde"]["both"]["n"] > 0
             and per_d[u]["m1_hcde"]["both"]["n"] > 0]
    xh = [p[0] * 1e3 for p in pairs]
    xd = [p[1] * 1e3 for p in pairs]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    lim = max(np.percentile(xd, 99), np.percentile(xh, 99))
    ax.scatter(xh, xd, s=14, alpha=0.6, color="tab:purple")
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="y=x")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("hawor M1 abs mean (mm)")
    ax.set_ylabel("dynhamr M1 abs mean (mm)")
    ax.set_title(f"V4 per-episode M1 ({len(xd)} episodes)")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    parts = ax.violinplot([np.clip(raw["hawor_m4_rel"], -5, 5),
                           np.clip(raw["dynhamr_m4_rel"], -5, 5)],
                          showmedians=True)
    for body, m in zip(parts["bodies"], ("hawor", "dynhamr")):
        body.set_facecolor(METHOD_COLORS[m])
        body.set_alpha(0.6)
    ax.set_xticks([1, 2], ["hawor", "dynhamr"])
    ax.set_ylabel("relative distance error (clipped [-5,5])")
    ax.set_title("frame-level relative error distribution")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "v4_distribution.png"), dpi=150)
    plt.close(fig)
    print("[V4] saved")


def fig_v5_scale_hist(raw, fig_dir):
    """V5: overlaid sim3-scale histograms with medians."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m in ("hawor", "dynhamr"):
        s = raw[f"{m}_m5_scale"]
        s = s[np.isfinite(s)]
        ax.hist(s, bins=40, alpha=0.55, color=METHOD_COLORS[m], label=m)
        med = np.median(s)
        ax.axvline(med, color=METHOD_COLORS[m], ls="--", lw=1.5)
        ax.text(med, ax.get_ylim()[1] * 0.92, f" med={med:.2f}",
                color=METHOD_COLORS[m], fontsize=9)
    ax.set_xlabel("episode Sim(3) scale (pred -> GT)")
    ax.set_ylabel("episodes")
    ax.set_title("V5 Sim(3) scale distribution")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "v5_scale_hist.png"), dpi=150)
    plt.close(fig)
    print("[V5] saved")


def fig_v6_camdepth(uids, ep_by_uid, pred_root, methods, conf, fig_dir):
    """V6: per-hand camera-frame wrist depth time series + zero line."""
    for uid in uids:
        if uid not in ep_by_uid:
            continue
        pack = load_episode_pack(uid, ep_by_uid[uid], pred_root, methods, conf)
        if pack is None:
            continue
        gt, preds = pack
        nm = len([m for m in methods if m in preds])
        fig, axes = plt.subplots(nm, 2, figsize=(12, 3.2 * nm), squeeze=False)
        for row, m in enumerate([m for m in methods if m in preds]):
            s = cam_frame_depth_series(gt, preds[m])
            if s is None:
                continue
            for col, side in enumerate(("left", "right")):
                ax = axes[row, col]
                zp = s[side]
                ax.plot(np.arange(len(zp)), zp, lw=1.0,
                        color=METHOD_COLORS[m])
                ax.axhline(0, color="k", lw=0.8, ls="--")
                frac = float(np.nanmean(zp <= 0))
                ax.set_title(f"{m} {side} (behind-cam frac={frac:.3f})",
                             fontsize=9)
                ax.set_xlabel("frame")
                ax.set_ylabel("wrist depth z_cam (m)")
                ax.grid(alpha=0.3)
        fig.suptitle(f"V6 camera-frame wrist depth [{uid}]")
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"v6_camdepth_{uid}.png"), dpi=150)
        plt.close(fig)
        print(f"[V6] {uid}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--egodex_root", required=True)
    ap.add_argument("--pred_root", default="predictions")
    ap.add_argument("--analysis_dir", default="results/depth_analysis")
    ap.add_argument("--conf_thresh", type=float, default=0.5)
    ap.add_argument("--n_anomaly", type=int, default=6)
    args = ap.parse_args()

    fig_dir = os.path.join(args.analysis_dir, "figs")
    os.makedirs(fig_dir, exist_ok=True)

    report = json.load(open(os.path.join(args.analysis_dir, "depth_report.json")))
    raw = dict(np.load(os.path.join(args.analysis_dir, "raw_arrays.npz")))
    ep_by_uid = {e.uid: e for e in list_episodes(args.egodex_root)}

    # episode selection from current (fixed) depth report
    eps = [e for e in report["methods"]["dynhamr"]["per_episode"]
           if e["m1_hcde"]["both"]["n"] > 0]
    eps.sort(key=lambda e: e["m1_hcde"]["both"]["abs_mean"], reverse=True)
    anomaly = [e["uid"] for e in eps[: args.n_anomaly]]
    controls = [e["uid"] for e in eps[-2:]]
    v6_uids = ["wipe_kitchen_surfaces__0", "add_remove_lid__8", "basic_fold__2"]
    print(f"[select] anomaly={anomaly}")
    print(f"[select] controls={controls}")

    fig_v1_distance_series(anomaly + controls, ep_by_uid, args.pred_root,
                           ["hawor", "dynhamr"], args.conf_thresh, fig_dir)
    fig_v2_m4_scatter(raw, fig_dir)
    fig_v3_3d_traj(anomaly[:3], ep_by_uid, args.pred_root, args.conf_thresh,
                   fig_dir)
    fig_v4_distribution(report, raw, fig_dir)
    fig_v5_scale_hist(raw, fig_dir)
    fig_v6_camdepth(v6_uids, ep_by_uid, args.pred_root,
                    ["hawor", "dynhamr"], args.conf_thresh, fig_dir)
    print(f"\n[done] figures -> {fig_dir}")


if __name__ == "__main__":
    main()
