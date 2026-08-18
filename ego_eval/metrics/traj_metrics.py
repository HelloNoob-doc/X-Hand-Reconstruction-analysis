"""Camera trajectory metrics: ATE (Sim(3)-aligned), rotation error, RPE.

Predicted trajectories from monocular SLAM are up-to-scale, so all metrics
are computed after Sim(3) alignment (Umeyama) of camera centers unless noted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry.transforms import (
    align_trajectory,
    apply_sim3,
    rotation_angle_error,
    umeyama_sim3,
)


@dataclass
class TrajMetricsSummary:
    """Aggregated camera trajectory metrics."""

    ate_rmse_m: float = float("nan")
    ate_mean_m: float = float("nan")
    ate_median_m: float = float("nan")
    rot_err_mean_deg: float = float("nan")
    rot_err_median_deg: float = float("nan")
    rpe_trans_rmse_m: float = float("nan")
    rpe_rot_rmse_deg: float = float("nan")
    sim3_scale: float = float("nan")
    num_frames: int = 0

    def as_dict(self) -> dict:
        return {
            "ate_rmse_m": self.ate_rmse_m,
            "ate_mean_m": self.ate_mean_m,
            "ate_median_m": self.ate_median_m,
            "rot_err_mean_deg": self.rot_err_mean_deg,
            "rot_err_median_deg": self.rot_err_median_deg,
            "rpe_trans_rmse_m": self.rpe_trans_rmse_m,
            "rpe_rot_rmse_deg": self.rpe_rot_rmse_deg,
            "sim3_scale": self.sim3_scale,
            "num_frames": self.num_frames,
        }


def ate_rmse(pred_centers: np.ndarray, gt_centers: np.ndarray) -> float:
    """RMSE of camera-center distances (after alignment, done by caller)."""
    d = np.linalg.norm(pred_centers - gt_centers, axis=-1)
    return float(np.sqrt((d**2).mean()))


def rotation_error_deg(pred_T: np.ndarray, gt_T: np.ndarray) -> np.ndarray:
    """Per-frame geodesic rotation error in degrees (aligned orientations).

    Rotations are compared after rotating predicted orientations by the
    alignment rotation is handled by the caller via ``align_rotations``.
    """
    return np.degrees(
        rotation_angle_error(pred_T[:, :3, :3], gt_T[:, :3, :3])
    )


def rpe(
    pred_T_world_cam: np.ndarray,
    gt_T_world_cam: np.ndarray,
    s: float,
    R: np.ndarray,
    t: np.ndarray,
    delta: int = 1,
) -> tuple[float, float]:
    """Relative pose error over fixed frame intervals.

    Args:
        pred_T_world_cam: (N, 4, 4) predicted poses (unaligned).
        gt_T_world_cam: (N, 4, 4) GT poses.
        s, R, t: Sim(3) alignment parameters (from camera centers).
        delta: frame interval.

    Returns:
        (translation RPE RMSE in metres, rotation RPE RMSE in degrees).
    """
    from ..geometry.transforms import se3_inverse

    N = pred_T_world_cam.shape[0]
    ids = np.arange(0, N - delta, delta)

    trans_errs = []
    rot_errs = []
    for i in ids:
        j = i + delta
        # relative motion in predicted trajectory
        rel_pred = se3_inverse(pred_T_world_cam[i]) @ pred_T_world_cam[j]
        rel_gt = se3_inverse(gt_T_world_cam[i]) @ gt_T_world_cam[j]
        # scale the predicted translation
        rel_pred = rel_pred.copy()
        rel_pred[:3, 3] *= s
        # compare: E = rel_gt^-1 @ rel_pred
        E = se3_inverse(rel_gt) @ rel_pred
        trans_errs.append(np.linalg.norm(E[:3, 3]))
        cos = (np.trace(E[:3, :3]) - 1.0) / 2.0
        rot_errs.append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

    trans_errs = np.asarray(trans_errs)
    rot_errs = np.asarray(rot_errs)
    return float(np.sqrt((trans_errs**2).mean())), float(np.sqrt((rot_errs**2).mean()))


def compute_traj_metrics(
    pred_T_world_cam: np.ndarray,
    gt_T_world_cam: np.ndarray,
    valid: np.ndarray | None = None,
    with_scale: bool = True,
    rpe_delta: int = 30,
) -> TrajMetricsSummary:
    """Full trajectory evaluation for one episode.

    Args:
        pred_T_world_cam: (N, 4, 4) predicted world<-cam poses.
        gt_T_world_cam: (N, 4, 4) GT world<-cam poses.
        valid: (N,) mask; alignment is fit on valid frames, metrics computed on them.
        with_scale: estimate Sim(3) scale (set False for metric-scale methods).
        rpe_delta: interval (frames) for RPE.

    Returns:
        :class:`TrajMetricsSummary`.
    """
    pred_T_world_cam = np.asarray(pred_T_world_cam, dtype=np.float64)
    gt_T_world_cam = np.asarray(gt_T_world_cam, dtype=np.float64)
    N = pred_T_world_cam.shape[0]
    if valid is None:
        valid = np.ones(N, dtype=bool)
    valid = np.asarray(valid, dtype=bool)
    if valid.sum() < 3:
        return TrajMetricsSummary()

    # --- Sim(3) alignment on camera centers ------------------------------- #
    aligned_centers, (s, R, t) = align_trajectory(
        pred_T_world_cam, gt_T_world_cam, valid=valid, with_scale=with_scale
    )

    gt_centers = gt_T_world_cam[:, :3, 3]
    d = np.linalg.norm(aligned_centers[valid] - gt_centers[valid], axis=-1)
    ate = float(np.sqrt((d**2).mean()))

    # --- rotation error (align predicted orientations by R) ---------------- #
    pred_R_aligned = np.einsum("ij,njk->nik", R, pred_T_world_cam[:, :3, :3])
    rot_err = np.degrees(
        rotation_angle_error(pred_R_aligned[valid], gt_T_world_cam[valid, :3, :3])
    )

    # --- RPE ---------------------------------------------------------------- #
    # restrict to valid contiguous segment for RPE
    rpe_t, rpe_r = (float("nan"), float("nan"))
    if valid.sum() > 2 * rpe_delta:
        rpe_t, rpe_r = rpe(
            pred_T_world_cam[valid], gt_T_world_cam[valid], s, R, t, delta=rpe_delta
        )

    return TrajMetricsSummary(
        ate_rmse_m=ate,
        ate_mean_m=float(d.mean()),
        ate_median_m=float(np.median(d)),
        rot_err_mean_deg=float(rot_err.mean()),
        rot_err_median_deg=float(np.median(rot_err)),
        rpe_trans_rmse_m=rpe_t,
        rpe_rot_rmse_deg=rpe_r,
        sim3_scale=float(s),
        num_frames=int(valid.sum()),
    )
