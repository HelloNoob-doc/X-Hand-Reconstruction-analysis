"""Render hand-pose overlays + 3D distance diagnostics for selected episodes.

Read-only w.r.t. experiments: only reads predictions/, data/egodex/ and writes
PNG figures to results/render_check/.

For each selected episode:
- FIG A (2D overlay): sampled video frames with 21-joint skeletons projected
  from GT (green), dynhamr (red), hawor (blue), using each source's own
  camera trajectory + intrinsics.  Shows 2D fit quality.
- FIG B (3D): raw-scale wrist trajectories + camera centers (no Sim(3)
  alignment).  Shows the hand-camera distance anomaly directly.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ego_eval.egodex.dataset import list_episodes, load_episode_gt  # noqa: E402
from ego_eval.methods.prediction_io import load_prediction, prediction_path  # noqa: E402

OUT_DIR = os.path.join(_PROJECT_ROOT, "results", "render_check")

# 已确认为正常(两方法尺度均正常、无冻结段)的 episode，产出归入 normal/ 子目录
NORMAL_UIDS = {
    "assemble_disassemble_furniture_bench_lamp__20", "pour__11",
    "rake_smooth_zen_garden__10", "declutter_desk__1",
}

# canonical MANO-21 edges (wrist, index, middle, pinky, ring, thumb)
_EDGES = []
for start in (1, 5, 9, 13, 17):
    _EDGES.append((0, start))
    for j in range(start, start + 3):
        _EDGES.append((j, j + 1))

_COLORS = {"gt": (0, 200, 0), "dynhamr": (0, 0, 230), "hawor": (230, 140, 0)}


def project(points_world, T_world_cam, K):
    """(*,3) world -> (*,2) pixel + depth; returns (uv, z)."""
    R = T_world_cam[:3, :3]
    c = T_world_cam[:3, 3]
    pc = (points_world - c) @ R  # (n,3) camera frame (z-forward, fixed npz)
    z = pc[..., 2]
    uv = np.full(pc[..., :2].shape, np.nan)
    m = z > 1e-4
    uv[m] = (pc[m, :2] / z[m, None]) @ K[:2, :2].T + K[:2, 2]
    return uv, z


def draw_skeleton(img, uv, z, color, lw=2):
    for i, j in _EDGES:
        if z[i] > 0 and z[j] > 0:
            p1 = tuple(np.round(uv[i]).astype(int))
            p2 = tuple(np.round(uv[j]).astype(int))
            cv2.line(img, p1, p2, color, lw)
    for k in range(uv.shape[0]):
        if z[k] > 0:
            p = tuple(np.round(uv[k]).astype(int))
            cv2.circle(img, p, 3 if k else 5, color, -1)


def read_frames(mp4_path, idxs):
    cap = cv2.VideoCapture(mp4_path)
    frames = {}
    for t in sorted(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, t)
        ok, fr = cap.read()
        if ok:
            frames[t] = fr
    cap.release()
    return frames


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    report = json.load(open(os.path.join(_PROJECT_ROOT, "results",
                                         "depth_analysis", "depth_report.json")))
    smap = {e["uid"]: e.get("sim3_scale") for e in
            report["methods"]["dynhamr"]["per_episode"]}

    episodes = sys.argv[1:] or [
        "make_sandwich__8",       # ŝ=0.004 极端
        "add_remove_lid__8",      # ŝ=0.023
        "basic_fold__2",          # ŝ=0.067
        "wipe_kitchen_surfaces__0",  # 中等对照
    ]
    eps = {e.uid: e for e in list_episodes(
        os.path.join(_PROJECT_ROOT, "data", "egodex", "test"))}

    for uid in episodes:
        if uid not in eps:
            print(f"[skip] {uid} not found")
            continue
        ep = eps[uid]
        preds = {}
        for method in ("dynhamr", "hawor"):
            p = prediction_path(os.path.join(_PROJECT_ROOT, "predictions"),
                                method, uid)
            if os.path.exists(p):
                preds[method] = load_prediction(p)
        ref = preds.get("dynhamr") or preds.get("hawor")
        if ref is None:
            print(f"[skip] {uid} no prediction")
            continue
        gt = load_episode_gt(ep, conf_thresh=0.5, max_frames=ref.num_frames)
        N = min(ref.num_frames, gt.n_frames)
        ts = [N // 4, N // 2, 3 * N // 4]
        frames = read_frames(ep.mp4_path, ts)
        imgdir = os.path.join(OUT_DIR,
                              "normal" if uid in NORMAL_UIDS else "abnormal",
                              "images")
        os.makedirs(imgdir, exist_ok=True)

        # ---------- FIG A: 2D overlay ----------
        fig, axes = plt.subplots(1, len(ts), figsize=(6 * len(ts), 4))
        if len(ts) == 1:
            axes = [axes]
        for ax, t in zip(axes, ts):
            img = frames[t].copy() if t in frames else np.zeros((1080, 1920, 3), np.uint8)
            sources = [("gt", gt.hand_joints_world[t], gt.T_world_cam[t], None)]
            for method, pred in preds.items():
                pj = np.stack([np.asarray(pred.left_joints_world),
                               np.asarray(pred.right_joints_world)], 1)[t]
                sources.append((method, pj, np.asarray(pred.T_world_cam)[t],
                                np.asarray(pred.intrinsic)))
            for name, joints, Twc, Ksrc in sources:
                if name == "gt":
                    K = Ksrc if Ksrc is not None else np.asarray(preds[list(preds)[0]].intrinsic)
                    # GT intrinsic: use pred's K (same sensor)
                    K = np.asarray(ref.intrinsic)
                else:
                    K = Ksrc
                for s in (0, 1):
                    uv, z = project(joints[s], Twc, K)
                    draw_skeleton(img, uv, z, _COLORS[name])
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(f"frame {t}")
            ax.axis("off")
        s = smap.get(uid)
        fig.suptitle(f"{uid}   dynhamr ŝ={s if s is None else round(s, 3)}   "
                     f"绿=GT 红=dynhamr 蓝=hawor")
        fig.tight_layout()
        fig.savefig(os.path.join(imgdir, f"{uid}_overlay2d.png"), dpi=90)
        plt.close(fig)

        # ---------- FIG B: 3D raw scale ----------
        fig = plt.figure(figsize=(12, 5))
        for vi, (elev, azim) in enumerate([(20, -70), (85, -90)]):
            ax = fig.add_subplot(1, 2, vi + 1, projection="3d")
            idx = np.arange(N)
            cg = gt.T_world_cam[:N, :3, 3]
            ax.plot(cg[:, 0], cg[:, 1], cg[:, 2], "k-", lw=1, label="GT cam")
            for s, cname in ((0, "tab:cyan"), (1, "tab:olive")):
                v = gt.hand_valid[:N, s]
                ax.plot(gt.hand_joints_world[:N, s, 0][v, 0],
                        gt.hand_joints_world[:N, s, 0][v, 1],
                        gt.hand_joints_world[:N, s, 0][v, 2],
                        color=cname, lw=1.5, label=f"GT {'L' if s == 0 else 'R'}")
            for method, ls in (("dynhamr", "--"), ("hawor", ":")):
                pred = preds.get(method)
                if pred is None:
                    continue
                cp = np.asarray(pred.T_world_cam)[:N, :3, 3]
                ax.plot(cp[:, 0], cp[:, 1], cp[:, 2], ls, color="k", lw=1,
                        label=f"{method} cam")
                pj = np.stack([np.asarray(pred.left_joints_world),
                               np.asarray(pred.right_joints_world)], 1)[:N]
                pv = np.stack([np.asarray(pred.left_valid, bool),
                               np.asarray(pred.right_valid, bool)], 1)[:N]
                for s, cname in ((0, "tab:red"), (1, "tab:orange")):
                    v = pv[:, s]
                    ax.plot(pj[:N, s, 0][v, 0], pj[:N, s, 0][v, 1],
                            pj[:N, s, 0][v, 2], ls, color=cname, lw=1.5,
                            label=f"{method} {'L' if s == 0 else 'R'}")
            ax.set_title(f"view {vi + 1}")
            if vi == 0:
                ax.legend(fontsize=6, loc="upper left")
        fig.suptitle(f"{uid} — 原始尺度 3D(无对齐):dynhamr 手-相机距离异常可见")
        fig.tight_layout()
        fig.savefig(os.path.join(imgdir, f"{uid}_3d_rawscale.png"), dpi=90)
        plt.close(fig)

        # ---------- FIG C: hawor freeze-segment diagnosis ----------
        pred = preds.get("hawor")
        if pred is not None:
            fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
            Tp = np.asarray(pred.T_world_cam)[:N]
            for ax, (si, hand) in zip(axes, ((0, "left"), (1, "right"))):
                v = np.asarray(getattr(pred, f"{hand}_valid"))[:N].astype(bool)
                pj = np.asarray(getattr(pred, f"{hand}_joints_world"))[:N]
                pc = np.einsum("tij,tnj->tni", Tp[:, :3, :3].transpose(0, 2, 1),
                               pj - Tp[:, :3, 3][:, None, :])
                w = pc[:, 0]
                t_idx = np.arange(N)
                for ci, lab in enumerate("xyz"):
                    ax.plot(t_idx[v], w[v, ci], lw=1, label=lab)
                frozen = np.zeros(N, bool)
                for t in np.where(v)[0]:
                    lo, hi = max(t - 2, 0), min(t + 3, N)
                    seg = w[lo:hi]
                    if len(seg) >= 3 and seg.std(axis=0).max() < 0.005 and abs(w[t, 2]) < 0.05:
                        frozen[t] = True
                for t in np.where(frozen)[0]:
                    ax.axvspan(t - 0.5, t + 0.5, color="red", alpha=0.15, lw=0)
                ax.set_ylabel(f"{hand} cam-frame wrist (m)")
                ax.legend(fontsize=7, ncol=4, loc="upper right")
                ax.set_title(f"{hand} hand — frozen frames: {frozen[v].sum()}/{v.sum()}",
                             fontsize=9)
            fig.suptitle(f"{uid} — hawor 相机系冻结段诊断(红色=疑似冻结)")
            fig.tight_layout()
            fig.savefig(os.path.join(imgdir, f"{uid}_freeze_diag.png"), dpi=90)
            plt.close(fig)
        print(f"[done] {uid}")


if __name__ == "__main__":
    main()
