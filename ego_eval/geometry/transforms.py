"""SE(3) / Sim(3) geometry utilities for trajectory & hand evaluation.

Conventions
-----------
- A pose matrix ``T`` (4x4) maps points from the *source* frame into the
  *target* frame: ``p_target = T[:3, :3] @ p_source + T[:3, 3]``.
- ``T_world_cam`` maps camera-frame points into the world frame (this is how
  EgoDex stores ``transforms/camera``).
- ``cam_T_world = se3_inverse(T_world_cam)``.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# SE(3)
# --------------------------------------------------------------------------- #
def se3_inverse(T: np.ndarray) -> np.ndarray:
    """Inverse of a batch of rigid transforms.

    Args:
        T: (..., 4, 4) rigid transform(s).

    Returns:
        (..., 4, 4) inverse transform(s).
    """
    T = np.asarray(T, dtype=np.float64)
    inv = np.zeros_like(T)
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Rt = np.swapaxes(R, -1, -2)
    inv[..., :3, :3] = Rt
    inv[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, t)
    inv[..., 3, 3] = 1.0
    return inv


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply rigid transform(es) to points.

    Args:
        T: (..., 4, 4) transforms.
        pts: (..., N, 3) points, broadcasting against T's leading dims.

    Returns:
        Transformed points, same shape as ``pts``.
    """
    T = np.asarray(T, dtype=np.float64)
    pts = np.asarray(pts, dtype=np.float64)
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    return np.einsum("...ij,...nj->...ni", R, pts) + t[..., None, :]


def project_points(pts_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Perspective projection of camera-frame points.

    Args:
        pts_cam: (..., N, 3) points in camera frame (OpenCV convention,
            z forward).
        K: (3, 3) intrinsic matrix.

    Returns:
        (..., N, 2) pixel coordinates.
    """
    pts_cam = np.asarray(pts_cam, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    z = np.clip(pts_cam[..., 2:3], a_min=1e-6, a_max=None)
    xy = pts_cam[..., :2] / z
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    uv = np.empty_like(xy)
    uv[..., 0] = xy[..., 0] * fx + cx
    uv[..., 1] = xy[..., 1] * fy + cy
    return uv


# --------------------------------------------------------------------------- #
# Sim(3): Umeyama alignment (used for monocular scale ambiguity)
# --------------------------------------------------------------------------- #
def umeyama_sim3(
    src: np.ndarray,
    dst: np.ndarray,
    with_scale: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares Sim(3) alignment of ``src`` onto ``dst`` (Umeyama 1991).

    Finds ``s, R, t`` minimising ``sum_i || s * R @ src_i + t - dst_i ||^2``.

    Args:
        src: (N, 3) points to be aligned (e.g. predicted trajectory).
        dst: (N, 3) reference points (e.g. ground truth).
        with_scale: if False, forces ``s = 1`` (pure rigid alignment).

    Returns:
        (scale, R, t) with R (3, 3) and t (3,).
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    assert src.shape == dst.shape and src.shape[1] == 3

    n = src.shape[0]
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    var_src = float((src_c**2).sum()) / n
    cov = dst_c.T @ src_c / n  # (3, 3)

    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        S[2, 2] = -1.0
    R = U @ S @ Vt

    if with_scale:
        s = float(np.trace(np.diag(D) @ S) / max(var_src, 1e-12))
    else:
        s = 1.0
    t = mu_dst - s * (R @ mu_src)
    return s, R, t


def apply_sim3(
    pts: np.ndarray,
    scale: float,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Apply a Sim(3) transform: ``s * R @ p + t`` (vectorised)."""
    pts = np.asarray(pts, dtype=np.float64)
    return scale * np.einsum("ij,...j->...i", R, pts) + t


def align_rotations(
    pred_T_world_cam: np.ndarray,
    gt_T_world_cam: np.ndarray,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate the constant world rotation ``R`` with
    ``R_gt[n] ~= R @ R_pred[n]`` via rotation averaging (Markley/SVD).

    Robust even for (nearly) static cameras, unlike center-based alignment.
    """
    if valid is None:
        valid = np.ones(pred_T_world_cam.shape[0], dtype=bool)
    Rp = pred_T_world_cam[valid, :3, :3]
    Rg = gt_T_world_cam[valid, :3, :3]
    Q = np.einsum("nij,nkj->ik", Rg, Rp) / max(Rp.shape[0], 1)  # mean Rg Rp^T
    U, _D, Vt = np.linalg.svd(Q)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        S[2, 2] = -1.0
    return U @ S @ Vt


def align_trajectory(
    pred_T_world_cam: np.ndarray,
    gt_T_world_cam: np.ndarray,
    valid: np.ndarray | None = None,
    with_scale: bool = True,
) -> tuple[np.ndarray, tuple[float, np.ndarray, np.ndarray]]:
    """Align a predicted camera trajectory to GT (Sim(3)).

    Two-stage fit, robust to degenerate (near-static) camera motion:
      1. rotation ``R`` from rotation averaging over all frames;
      2. scale ``s`` and translation ``t`` from the camera centers with ``R``
         held fixed.

    Args:
        pred_T_world_cam: (N, 4, 4) predicted world<-cam poses.
        gt_T_world_cam: (N, 4, 4) ground-truth world<-cam poses.
        valid: optional (N,) boolean mask of frames to use for alignment.
        with_scale: estimate scale (monocular SLAM) or rigid-only.

    Returns:
        (aligned_pred_centers, (s, R, t)): aligned camera centers (N, 3) and
        the Sim(3) parameters applied.
    """
    pred_c = pred_T_world_cam[:, :3, 3]
    gt_c = gt_T_world_cam[:, :3, 3]
    if valid is None:
        valid = np.ones(pred_c.shape[0], dtype=bool)

    R = align_rotations(pred_T_world_cam, gt_T_world_cam, valid)

    # scale + translation with R fixed (least squares on centers)
    p = pred_c[valid]
    g = gt_c[valid]
    p_rot = p @ R.T
    mu_p, mu_g = p_rot.mean(axis=0), g.mean(axis=0)
    p_c_, g_c_ = p_rot - mu_p, g - mu_g
    var_p = float((p_c_**2).sum()) / max(p.shape[0], 1)
    if with_scale and var_p > 1e-12:
        s = float((p_c_ * g_c_).sum() / (var_p * p.shape[0]))
    else:
        s = 1.0
    t = mu_g - s * mu_p

    aligned = apply_sim3(pred_c, s, R, t)
    return aligned, (s, R, t)


# --------------------------------------------------------------------------- #
# Rotations
# --------------------------------------------------------------------------- #
def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert (..., 3, 3) rotation matrices to (..., 4) unit quaternions (w, x, y, z)."""
    R = np.asarray(R, dtype=np.float64)
    batch = R.shape[:-2]
    R = R.reshape(-1, 3, 3)
    n = R.shape[0]
    q = np.empty((n, 4), dtype=np.float64)

    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    # Branch masks (mutually exclusive, cover all rotations).
    m0 = tr > 0
    m1 = (~m0) & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
    m2 = (~m0) & (~m1) & (R[:, 1, 1] > R[:, 2, 2])
    m3 = (~m0) & (~m1) & (~m2)

    s = np.sqrt(np.clip(tr[m0] + 1.0, 1e-12, None)) * 2  # = 4w
    q[m0, 0] = 0.25 * s
    q[m0, 1] = (R[m0, 2, 1] - R[m0, 1, 2]) / s
    q[m0, 2] = (R[m0, 0, 2] - R[m0, 2, 0]) / s
    q[m0, 3] = (R[m0, 1, 0] - R[m0, 0, 1]) / s

    s = np.sqrt(np.clip(1.0 + R[m1, 0, 0] - R[m1, 1, 1] - R[m1, 2, 2], 1e-12, None)) * 2
    q[m1, 0] = (R[m1, 2, 1] - R[m1, 1, 2]) / s
    q[m1, 1] = 0.25 * s
    q[m1, 2] = (R[m1, 0, 1] + R[m1, 1, 0]) / s
    q[m1, 3] = (R[m1, 0, 2] + R[m1, 2, 0]) / s

    s = np.sqrt(np.clip(1.0 + R[m2, 1, 1] - R[m2, 0, 0] - R[m2, 2, 2], 1e-12, None)) * 2
    q[m2, 0] = (R[m2, 0, 2] - R[m2, 2, 0]) / s
    q[m2, 1] = (R[m2, 0, 1] + R[m2, 1, 0]) / s
    q[m2, 2] = 0.25 * s
    q[m2, 3] = (R[m2, 1, 2] + R[m2, 2, 1]) / s

    s = np.sqrt(np.clip(1.0 + R[m3, 2, 2] - R[m3, 0, 0] - R[m3, 1, 1], 1e-12, None)) * 2
    q[m3, 0] = (R[m3, 1, 0] - R[m3, 0, 1]) / s
    q[m3, 1] = (R[m3, 0, 2] + R[m3, 2, 0]) / s
    q[m3, 2] = (R[m3, 1, 2] + R[m3, 2, 1]) / s
    q[m3, 3] = 0.25 * s

    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q.reshape(*batch, 4)


def quat_angle_diff(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Geodesic rotation angle (radians) between quaternion batches (w, x, y, z)."""
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    dot = np.clip(np.abs((q1 * q2).sum(axis=-1)), 0.0, 1.0)
    return 2.0 * np.arccos(dot)


def rotation_angle_error(R1: np.ndarray, R2: np.ndarray) -> np.ndarray:
    """Geodesic angle (radians) between rotation matrix batches (..., 3, 3)."""
    R1 = np.asarray(R1, dtype=np.float64)
    R2 = np.asarray(R2, dtype=np.float64)
    Rrel = np.einsum("...ij,...kj->...ik", R1, R2)  # R1 @ R2^T
    cos = (np.trace(Rrel, axis1=-2, axis2=-1) - 1.0) / 2.0
    cos = np.clip(cos, -1.0, 1.0)
    return np.arccos(cos)
