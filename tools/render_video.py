"""Render full-video hand-skeleton overlays for selected episodes.

Outputs: results/render_check/<uid>_overlay.mp4
- green  = GT skeleton
- red    = dynhamr skeleton
- orange = hawor skeleton
- cyan   = handflow skeleton
- a red border + "FROZEN" tag marks hawor frames whose wrist is pinned in
  camera frame (infilled default pose), detected by local variance.
"""
from __future__ import annotations

import os
import sys

import cv2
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

_EDGES = []
for start in (1, 5, 9, 13, 17):
    _EDGES.append((0, start))
    for j in range(start, start + 3):
        _EDGES.append((j, j + 1))

_COLORS = {"gt": (0, 200, 0), "dynhamr": (0, 0, 230), "hawor": (230, 140, 0),
           "handflow": (0, 220, 220)}


def project(points_world, T_world_cam, K):
    R = T_world_cam[:3, :3]
    c = T_world_cam[:3, 3]
    pc = (points_world - c) @ R
    z = pc[..., 2]
    uv = np.full(pc[..., :2].shape, np.nan)
    m = z > 1e-4
    uv[m] = (pc[m, :2] / z[m, None]) @ K[:2, :2].T + K[:2, 2]
    return uv, z


def _pt(uv_row, img):
    if not np.isfinite(uv_row).all():
        return None
    x, y = int(round(uv_row[0])), int(round(uv_row[1]))
    H, W = img.shape[:2]
    if x < -W or x > 2 * W or y < -H or y > 2 * H:
        return None
    return (x, y)


def draw_skeleton(img, uv, z, color, lw=2):
    for i, j in _EDGES:
        if z[i] > 0 and z[j] > 0:
            p1 = _pt(uv[i], img)
            p2 = _pt(uv[j], img)
            if p1 and p2:
                cv2.line(img, p1, p2, color, lw)
    for k in range(uv.shape[0]):
        if z[k] > 0:
            p = _pt(uv[k], img)
            if p:
                cv2.circle(img, p, 3 if k else 5, color, -1)


def detect_frozen(pred, N: int) -> np.ndarray:
    """(N,2) bool: wrist pinned near camera center in camera frame."""
    T = np.asarray(pred.T_world_cam)[:N]
    out = np.zeros((N, 2), bool)
    for si, hand in enumerate(("left", "right")):
        v = np.asarray(getattr(pred, f"{hand}_valid"))[:N].astype(bool)
        pj = np.asarray(getattr(pred, f"{hand}_joints_world"))[:N]
        pc = np.einsum("tij,tnj->tni", T[:, :3, :3].transpose(0, 2, 1),
                       pj - T[:, :3, 3][:, None, :])
        w = pc[:, 0]
        for t in np.where(v)[0]:
            lo, hi = max(t - 2, 0), min(t + 3, N)
            seg = w[lo:hi]
            if len(seg) >= 3 and seg.std(axis=0).max() < 0.005 and abs(w[t, 2]) < 0.05:
                out[t, si] = True
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    episodes = sys.argv[1:] or [
        "scoop_dump_ice__30", "type_keyboard__9",
        "arrange_topple_dominoes__3", "make_sandwich__8",
    ]
    eps = {e.uid: e for e in list_episodes(
        os.path.join(_PROJECT_ROOT, "data", "egodex", "test"))}

    for uid in episodes:
        if uid not in eps:
            print(f"[skip] {uid}")
            continue
        ep = eps[uid]
        preds = {}
        for method in ("dynhamr", "hawor", "handflow"):
            p = prediction_path(os.path.join(_PROJECT_ROOT, "predictions"),
                                method, uid)
            if os.path.exists(p):
                preds[method] = load_prediction(p)
        ref = preds.get("dynhamr") or preds.get("hawor") or preds.get("handflow")
        if ref is None:
            print(f"[skip] {uid} no prediction")
            continue
        gt = load_episode_gt(ep, conf_thresh=0.5, max_frames=ref.num_frames)
        N = min(ref.num_frames, gt.n_frames)
        K = np.asarray(ref.intrinsic)
        frozen = detect_frozen(preds["hawor"], N) if "hawor" in preds else \
            np.zeros((N, 2), bool)

        cap = cv2.VideoCapture(ep.mp4_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        sub = os.path.join(OUT_DIR, "normal" if uid in NORMAL_UIDS else "abnormal",
                           "videos")
        os.makedirs(sub, exist_ok=True)
        out_path = os.path.join(sub, f"{uid}_overlay.mp4")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (W, H))

        gj_all = gt.hand_joints_world[:N]
        gv_all = gt.hand_valid[:N]
        Tg_all = gt.T_world_cam[:N]
        pj_all, pv_all, Tp_all = {}, {}, {}
        for method, pred in preds.items():
            pj_all[method] = np.stack(
                [np.asarray(pred.left_joints_world),
                 np.asarray(pred.right_joints_world)], 1)[:N]
            pv_all[method] = np.stack(
                [np.asarray(pred.left_valid, bool),
                 np.asarray(pred.right_valid, bool)], 1)[:N]
            Tp_all[method] = np.asarray(pred.T_world_cam)[:N]

        t = 0
        while t < N:
            ok, frame = cap.read()
            if not ok:
                break
            # GT (green)
            for s in (0, 1):
                if gv_all[t, s]:
                    uv, z = project(gj_all[t, s], Tg_all[t], K)
                    draw_skeleton(frame, uv, z, _COLORS["gt"])
            # predictions
            for method in ("dynhamr", "hawor", "handflow"):
                if method not in preds:
                    continue
                for s in (0, 1):
                    if pv_all[method][t, s]:
                        uv, z = project(pj_all[method][t, s], Tp_all[method][t], K)
                        draw_skeleton(frame, uv, z, _COLORS[method],
                                      lw=2 if method == "dynhamr" else 3)
            # frozen marker
            if frozen[t].any():
                hands = "L" if frozen[t, 0] else ""
                hands += "R" if frozen[t, 1] else ""
                cv2.rectangle(frame, (0, 0), (W - 1, H - 1), (0, 0, 255), 8)
                cv2.putText(frame, f"hawor FROZEN {hands}", (20, H - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv2.putText(frame, f"{uid}  frame {t}/{N}   "
                        f"green=GT red=dynhamr orange=hawor cyan=handflow", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            writer.write(frame)
            t += 1
        cap.release()
        writer.release()
        print(f"[done] {uid} -> {out_path} ({t} frames)")


if __name__ == "__main__":
    main()
