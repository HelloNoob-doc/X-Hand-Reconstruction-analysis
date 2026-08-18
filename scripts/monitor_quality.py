#!/usr/bin/env python3
"""Hourly quality monitor: compare latest predictions against GT and flag anomalies.

All monitor artefacts live under ``schedules/logs/monitor/`` (not the noisy
top-level logs dir)::

    schedules/logs/monitor/
    ├── state.json          # tracks already-checked uids
    └── alerts.txt          # anomaly reports (appended)

Usage::

    # one-shot check of new npz since last run
    python scripts/monitor_quality.py --once

    # daemon mode (loop every 3600 s)
    nohup python scripts/monitor_quality.py \
        > schedules/logs/monitor/daemon.log 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ego_eval.egodex.dataset import Episode, list_episodes, load_episode_gt
from ego_eval.geometry.transforms import umeyama_sim3, apply_sim3
from ego_eval.methods.prediction_io import load_prediction
from ego_eval.metrics.hand_metrics import compute_hand_metrics

# ── paths ────────────────────────────────────────────────────────
EGODEX_ROOT = _PROJECT_ROOT / "data" / "egodex" / "test"
PRED_ROOT   = _PROJECT_ROOT / "predictions"
MONITOR_DIR = _PROJECT_ROOT / "schedules" / "logs" / "monitor"
STATE_FILE  = MONITOR_DIR / "state.json"
ALERT_FILE  = MONITOR_DIR / "alerts.txt"
SIDES = ("left", "right")

# ── anomaly thresholds ───────────────────────────────────────────
THRESHOLDS = {
    "mpjpe_alert_mm":    300.0,
    "pa_mpjpe_alert_mm": 200.0,
    "sim3_scale_min":      0.05,
    "sim3_scale_max":     20.0,
    "valid_ratio_min":     0.10,
    "side_ratio_max":      5.0,
}


# ------------------------------------------------------------------ #
def _fit_sim3_for_hands(pred_joints, gt_joints, valid):
    m = (valid & np.isfinite(pred_joints).all(-1).any(-1) &
         np.isfinite(gt_joints).all(-1).any(-1))
    p_pts, g_pts = [], []
    for f in range(pred_joints.shape[0]):
        for s in range(2):
            if not m[f, s]:
                continue
            pj, gj = pred_joints[f, s], gt_joints[f, s]
            ok = np.isfinite(pj).all(-1) & np.isfinite(gj).all(-1)
            if ok.sum() >= 3:
                p_pts.append(pj[ok]); g_pts.append(gj[ok])
    if not p_pts:
        return None
    P = np.concatenate(p_pts, axis=0)
    G = np.concatenate(g_pts, axis=0)
    if P.shape[0] < 3:
        return None
    try:
        return umeyama_sim3(P, G, with_scale=True)
    except Exception:
        return None


def evaluate_one(method: str, uid: str, ep: Episode) -> dict:
    pred_path = PRED_ROOT / method / f"{uid}.npz"
    if not pred_path.exists():
        return {"error": "npz not found"}

    try:
        pred = load_prediction(str(pred_path))
    except Exception as e:
        return {"error": f"load_prediction: {e}"}

    try:
        gt = load_episode_gt(ep, conf_thresh=0.5, max_frames=pred.num_frames)
    except Exception as e:
        return {"error": f"load_gt: {e}"}

    M, N = pred.num_frames, min(pred.num_frames, gt.n_frames)

    pred_joints = np.stack([
        np.asarray(pred.left_joints_world, dtype=np.float64),
        np.asarray(pred.right_joints_world, dtype=np.float64)], axis=1)
    pred_valid  = np.stack([
        np.asarray(pred.left_valid, dtype=bool),
        np.asarray(pred.right_valid, dtype=bool)], axis=1)

    sim3 = _fit_sim3_for_hands(
        pred_joints[:N], gt.hand_joints_world[:N],
        pred_valid[:N] & gt.hand_valid[:N])

    res = {"uid": uid, "eval_frames": N, "pred_frames": M,
           "sim3_scale": float(sim3[0]) if sim3 else None}

    for si, side in enumerate(SIDES):
        v = pred_valid[:N, si] & gt.hand_valid[:N, si]
        if v.sum() == 0:
            res[f"{side}_mpjpe_mm"] = res[f"{side}_pa_mpjpe_mm"] = None
            res[f"{side}_valid_frames"] = 0
            continue
        p = pred_joints[:N, si][v]; g = gt.hand_joints_world[:N, si][v]
        m = compute_hand_metrics(apply_sim3(p, *sim3) if sim3 else p, g)
        res[f"{side}_mpjpe_mm"]    = m.mpjpe
        res[f"{side}_pa_mpjpe_mm"] = m.pa_mpjpe
        res[f"{side}_valid_frames"] = int(v.sum())

    v_all = pred_valid[:N] & gt.hand_valid[:N]
    if v_all.any() and sim3 is not None:
        P = pred_joints[:N][v_all]; G = gt.hand_joints_world[:N][v_all]
        both = compute_hand_metrics(apply_sim3(P, *sim3), G)
        res["mpjpe_mm"] = both.mpjpe; res["pa_mpjpe_mm"] = both.pa_mpjpe
        res["valid_frames"] = int(v_all.sum())
    else:
        res["mpjpe_mm"] = res["pa_mpjpe_mm"] = None
        res["valid_frames"] = 0

    res["valid_ratio"] = res["valid_frames"] / max(N, 1)
    return res


def check_anomalies(res: dict) -> list[str]:
    alerts = []
    uid    = res.get("uid", "?")
    method = res.get("method", "?")
    if "error" in res:
        return [f"[{method}] {uid}: eval error → {res['error']}"]

    mpjpe, pa, scale = res.get("mpjpe_mm"), res.get("pa_mpjpe_mm"), res.get("sim3_scale")
    ratio = res.get("valid_ratio", 0)

    if mpjpe is not None and mpjpe > THRESHOLDS["mpjpe_alert_mm"]:
        alerts.append(
            f"[{method}] {uid}: MPJPE={mpjpe:.0f}mm "
            f"(frames={res.get('eval_frames','?')}, valid={res.get('valid_frames','?')})")

    if pa is not None and pa > THRESHOLDS["pa_mpjpe_alert_mm"]:
        alerts.append(f"[{method}] {uid}: PA-MPJPE={pa:.0f}mm")

    if scale is not None and (scale < THRESHOLDS["sim3_scale_min"] or
                              scale > THRESHOLDS["sim3_scale_max"]):
        alerts.append(f"[{method}] {uid}: Sim(3) scale={scale:.3f} → world anomaly")

    if ratio < THRESHOLDS["valid_ratio_min"]:
        alerts.append(
            f"[{method}] {uid}: valid={ratio*100:.0f}% "
            f"({res.get('valid_frames',0)}/{res.get('eval_frames','?')}) → detection failure?")

    lm, rm = res.get("left_mpjpe_mm"), res.get("right_mpjpe_mm")
    if lm and rm and min(lm, rm) > 20:
        sr = max(lm, rm) / max(min(lm, rm), 1e-6)
        if sr > THRESHOLDS["side_ratio_max"]:
            alerts.append(
                f"[{method}] {uid}: L/R MPJPE={lm:.0f}/{rm:.0f}mm ratio={sr:.1f}x")

    return alerts


# ------------------------------------------------------------------ #
def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {}


def save_state(state: dict) -> None:
    MONITOR_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=1))


def scan_npz(method: str) -> list[str]:
    d = PRED_ROOT / method
    return sorted(p.stem for p in d.glob("*.npz")) if d.exists() else []


def run_check(methods: list[str]) -> int:
    episodes   = list_episodes(str(EGODEX_ROOT))
    ep_by_uid  = {e.uid: e for e in episodes}
    state      = load_state()
    n_alerts   = 0
    ts         = time.strftime("%Y-%m-%d %H:%M:%S")
    alert_lines: list[str] = []
    checked = skipped = 0

    total_new = 0
    for method in methods:
        state.setdefault(method, [])
        new = [u for u in scan_npz(method) if u not in state[method]]
        total_new += len(new)
        if not new:
            continue
        print(f"[{ts}] {method}: {len(new)} new npz to check")

        for uid in new:
            if uid not in ep_by_uid:
                alert_lines.append(f"[{method}] {uid}: no GT episode")
                n_alerts += 1; state[method].append(uid); continue

            r = evaluate_one(method, uid, ep_by_uid[uid])
            r["method"], r["uid"] = method, uid
            state[method].append(uid); checked += 1

            a = check_anomalies(r)
            if a:
                alert_lines.extend(a); n_alerts += len(a)
            else:
                skipped += 1

    if alert_lines:
        MONITOR_DIR.mkdir(parents=True, exist_ok=True)
        with open(ALERT_FILE, "a") as f:
            f.write(f"\n{'='*60}\n"
                    f"Check: {ts}  checked={checked}  ⚠ alerts={n_alerts}  "
                    f"✓ normal={skipped}\n{'='*60}\n")
            for line in alert_lines:
                f.write(f"  {line}\n")
        print(f"[{ts}] ⚠ {n_alerts} alert(s) → {ALERT_FILE}")
    elif checked > 0:
        print(f"[{ts}] ✓ {checked} checked, all normal")
    else:
        print(f"[{ts}] no new npz (skip)")

    save_state(state)
    return n_alerts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=3600)
    ap.add_argument("--methods", nargs="+",
                    default=["hawor", "handflow", "dynhamr"])
    args = ap.parse_args()

    MONITOR_DIR.mkdir(parents=True, exist_ok=True)

    if args.once:
        run_check(args.methods)
        return

    print(f"[monitor] daemon start, interval={args.interval}s, "
          f"methods={args.methods}")
    while True:
        try:
            run_check(args.methods)
        except Exception as e:
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] error: {e}",
                  file=sys.stderr)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
