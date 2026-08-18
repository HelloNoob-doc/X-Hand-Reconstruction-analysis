"""Unified evaluation of predictions against EgoDex ground truth.

Computes, per method / episode:
- hand reconstruction: MPJPE (Sim(3)-aligned world frame), root-relative MPJPE,
  PA-MPJPE, PCK@{20,30,50}mm and PCK-AUC (in mm), per hand and pooled
- camera trajectory: Sim(3)-aligned ATE (m), rotation error (deg), RPE

Usage::

    /video_check/data/envs/ego_eval/bin/python scripts/evaluate.py \
        --egodex_root data/egodex/test --pred_root predictions \
        --methods hawor dynhamr --out results/report.json
"""

from __future__ import annotations

import argparse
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
from ego_eval.metrics.hand_metrics import compute_hand_metrics  # noqa: E402
from ego_eval.metrics.traj_metrics import compute_traj_metrics  # noqa: E402

SIDES = ("left", "right")


def _fit_sim3_for_hands(pred_joints: np.ndarray, gt_joints: np.ndarray,
                        valid: np.ndarray):
    """Fit Sim(3) mapping predicted world joints onto GT world joints.

    Args:
        pred_joints/gt_joints: (N, 2, 21, 3).
        valid: (N, 2) bool.

    Returns:
        (s, R, t) or None if not enough points.
    """
    m = valid & np.isfinite(pred_joints).all(-1).any(-1) & \
        np.isfinite(gt_joints).all(-1).any(-1)
    p_pts, g_pts = [], []
    for f in range(pred_joints.shape[0]):
        for s in range(2):
            if not m[f, s]:
                continue
            pj = pred_joints[f, s]
            gj = gt_joints[f, s]
            ok = np.isfinite(pj).all(-1) & np.isfinite(gj).all(-1)
            if ok.sum() >= 3:
                p_pts.append(pj[ok])
                g_pts.append(gj[ok])
    if not p_pts:
        return None
    P = np.concatenate(p_pts, axis=0)
    G = np.concatenate(g_pts, axis=0)
    if P.shape[0] < 3:
        return None
    try:
        return umeyama_sim3(P, G, with_scale=True)
    except Exception:  # noqa: BLE001
        return None


def evaluate_episode(pred, gt, conf_thresh: float, rpe_delta: int) -> dict:
    """Evaluate one episode; returns a dict of metric blocks."""
    M = pred.num_frames
    N = min(M, gt.n_frames)

    out: dict = {"n_frames_pred": int(M), "n_frames_gt": int(gt.n_frames),
                 "n_frames_eval": int(N)}

    # ------------------------------------------------------------------ #
    # hand metrics
    # ------------------------------------------------------------------ #
    pred_joints = np.stack(
        [np.asarray(pred.left_joints_world, dtype=np.float64),
         np.asarray(pred.right_joints_world, dtype=np.float64)], axis=1)  # (M,2,21,3)
    pred_valid = np.stack([np.asarray(pred.left_valid, dtype=bool),
                           np.asarray(pred.right_valid, dtype=bool)], axis=1)

    gt_joints = gt.hand_joints_world
    gt_valid = gt.hand_valid

    # Sim(3): predicted method world -> EgoDex ARKit world
    joint_valid_fit = pred_valid[:N] & gt_valid[:N]
    sim3 = _fit_sim3_for_hands(pred_joints[:N], gt_joints[:N], joint_valid_fit)

    hand_blocks = {}
    for si, side in enumerate(SIDES):
        v = pred_valid[:N, si] & gt_valid[:N, si]
        if v.sum() == 0:
            hand_blocks[side] = compute_hand_metrics(
                np.zeros((0, 21, 3)), np.zeros((0, 21, 3))).as_dict()
            continue

        p = pred_joints[:N, si][v]
        g = gt_joints[:N, si][v]
        if sim3 is not None:
            p_aligned = apply_sim3(p, *sim3)
        else:
            # no global alignment possible -> fall back to per-frame
            # Procrustes-compatible comparison (world MPJPE unreliable)
            p_aligned = p
        hand_blocks[side] = compute_hand_metrics(p_aligned, g).as_dict()

    # pooled over both hands
    v_all = pred_valid[:N] & gt_valid[:N]
    if v_all.any() and sim3 is not None:
        P = pred_joints[:N][v_all]
        G = gt_joints[:N][v_all]
        hand_blocks["both"] = compute_hand_metrics(
            apply_sim3(P, *sim3), G).as_dict()
    else:
        hand_blocks["both"] = compute_hand_metrics(
            np.zeros((0, 21, 3)), np.zeros((0, 21, 3))).as_dict()

    out["hand"] = hand_blocks
    out["sim3_scale"] = float(sim3[0]) if sim3 is not None else float("nan")

    # ------------------------------------------------------------------ #
    # trajectory metrics
    # ------------------------------------------------------------------ #
    if pred.T_world_cam is not None:
        T_pred = np.asarray(pred.T_world_cam, dtype=np.float64)[:N]
        T_gt = gt.T_world_cam[:N]
        out["traj"] = compute_traj_metrics(
            T_pred, T_gt, rpe_delta=rpe_delta).as_dict()
    else:
        out["traj"] = None

    return out


def _aggregate(per_ep: list[dict]) -> dict:
    """Average metric blocks across episodes (skip NaN/None)."""
    def _mean_of(dicts: list[dict]) -> dict:
        keys = set()
        for d in dicts:
            keys.update(d.keys())
        agg = {}
        for k in sorted(keys):
            vals = [d[k] for d in dicts
                    if k in d and isinstance(d[k], (int, float))
                    and np.isfinite(d[k])]
            agg[k] = float(np.mean(vals)) if vals else float("nan")
        return agg

    hand_sides = set()
    for e in per_ep:
        hand_sides.update(e.get("hand", {}).keys())
    agg = {"num_episodes": len(per_ep), "hand": {}}
    for side in sorted(hand_sides):
        agg["hand"][side] = _mean_of(
            [e["hand"][side] for e in per_ep if side in e.get("hand", {})])
    traj_dicts = [e["traj"] for e in per_ep if e.get("traj")]
    agg["traj"] = _mean_of(traj_dicts) if traj_dicts else None
    scales = [e.get("sim3_scale", float("nan")) for e in per_ep]
    scales = [s for s in scales if np.isfinite(s)]
    agg["sim3_scale_mean"] = float(np.mean(scales)) if scales else float("nan")
    return agg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--egodex_root", required=True)
    ap.add_argument("--pred_root", default="predictions")
    ap.add_argument("--methods", nargs="+", default=["hawor", "dynhamr"])
    ap.add_argument("--task", default=None)
    ap.add_argument("--uid", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--conf_thresh", type=float, default=0.5,
                    help="EgoDex wrist-confidence threshold for GT validity")
    ap.add_argument("--rpe_delta", type=int, default=30)
    ap.add_argument("--out", default=None, help="output JSON report path")
    args = ap.parse_args()

    episodes = list_episodes(args.egodex_root, tasks=[args.task] if args.task else None)
    if args.uid is not None:
        episodes = [e for e in episodes if e.uid == args.uid]
    if args.limit is not None:
        episodes = episodes[: args.limit]
    ep_by_uid = {e.uid: e for e in episodes}

    report = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
              "conf_thresh": args.conf_thresh, "methods": {}}

    for method in args.methods:
        pred_files = sorted(glob.glob(
            os.path.join(args.pred_root, method, "*.npz")))
        uids = [os.path.splitext(os.path.basename(p))[0] for p in pred_files]
        uids = [u for u in uids if u in ep_by_uid]
        print(f"\n=== method={method}: {len(uids)} episodes with predictions ===")

        per_ep = []
        for uid in uids:
            ep = ep_by_uid[uid]
            try:
                pred = load_prediction(prediction_path(args.pred_root, method, uid))
                gt = load_episode_gt(ep, conf_thresh=args.conf_thresh,
                                     max_frames=pred.num_frames)
                res = evaluate_episode(pred, gt, args.conf_thresh, args.rpe_delta)
                res["uid"] = uid
                per_ep.append(res)
                h = res["hand"].get("both", {})
                t = res.get("traj") or {}
                print(f"  [{uid}] frames={res['n_frames_eval']} "
                      f"MPJPE={h.get('mpjpe_mm', float('nan')):.1f}mm "
                      f"PA={h.get('pa_mpjpe_mm', float('nan')):.1f}mm "
                      f"ATE={t.get('ate_rmse_m', float('nan')):.3f}m "
                      f"rot={t.get('rot_err_mean_deg', float('nan')):.2f}deg")
            except Exception as exc:  # noqa: BLE001
                print(f"  [{uid}] FAILED: {exc}")

        report["methods"][method] = {
            "per_episode": per_ep,
            "summary": _aggregate(per_ep),
        }

        s = report["methods"][method]["summary"]
        if s["num_episodes"] > 0:
            hb = s["hand"].get("both", {})
            print(f"--- {method} summary over {s['num_episodes']} episodes ---")
            print(f"  hand(both): MPJPE={hb.get('mpjpe_mm', float('nan')):.2f}mm "
                  f"rootrel={hb.get('mpjpe_rootrel_mm', float('nan')):.2f}mm "
                  f"PA-MPJPE={hb.get('pa_mpjpe_mm', float('nan')):.2f}mm "
                  f"PCK-AUC={hb.get('pck_auc', float('nan')):.3f}")
            if s["traj"]:
                tr = s["traj"]
                print(f"  traj: ATE_RMSE={tr.get('ate_rmse_m', float('nan')):.4f}m "
                      f"rot={tr.get('rot_err_mean_deg', float('nan')):.2f}deg "
                      f"RPE_t={tr.get('rpe_trans_rmse_m', float('nan')):.4f}m "
                      f"RPE_r={tr.get('rpe_rot_rmse_deg', float('nan')):.2f}deg")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        print(f"\n[report] saved to {args.out}")


if __name__ == "__main__":
    main()
