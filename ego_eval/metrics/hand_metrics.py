"""Hand reconstruction metrics: MPJPE, PA-MPJPE, PCK.

All distances are reported in millimetres. Input joints are expected in
metres; conversion is handled internally.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MM = 1000.0

# numpy>=2 removed np.trapz; numpy<2 lacks np.trapezoid
_trapz = getattr(np, "trapezoid", None) or np.trapz


# --------------------------------------------------------------------------- #
# Procrustes (similarity) alignment, per sample
# --------------------------------------------------------------------------- #
def procrustes_align(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Align ``pred`` to ``gt`` with a similarity transform (per frame).

    Args:
        pred: (N, J, 3) predictions.
        gt: (N, J, 3) references.

    Returns:
        (N, J, 3) aligned predictions.
    """
    from ..geometry.transforms import umeyama_sim3

    N = pred.shape[0]
    aligned = np.empty_like(pred)
    for i in range(N):
        s, R, t = umeyama_sim3(pred[i], gt[i], with_scale=True)
        aligned[i] = s * (pred[i] @ R.T) + t
    return aligned


def _root_relative(joints: np.ndarray) -> np.ndarray:
    """Subtract the wrist (joint 0) from all joints."""
    return joints - joints[:, :1, :]


# --------------------------------------------------------------------------- #
# Core error measures
# --------------------------------------------------------------------------- #
def mpjpe(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Per-joint position error.

    Args:
        pred, gt: (N, J, 3).

    Returns:
        (N, J) Euclidean errors.
    """
    return np.linalg.norm(pred - gt, axis=-1)


def pa_mpjpe(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Procrustes-aligned MPJPE (per-frame similarity alignment)."""
    aligned = procrustes_align(pred, gt)
    return mpjpe(aligned, gt)


def pck(errors: np.ndarray, thresholds_mm: np.ndarray) -> np.ndarray:
    """Percentage of Correct Keypoints at given thresholds.

    Args:
        errors: (...,) errors in millimetres (flattened internally).
        thresholds_mm: (T,) ascending thresholds.

    Returns:
        (T,) PCK values, each in [0, 1].
    """
    errors = np.asarray(errors, dtype=np.float64).ravel()
    thresholds_mm = np.asarray(thresholds_mm, dtype=np.float64)
    return np.array([(errors <= th).mean() for th in thresholds_mm])


def pck_auc(errors: np.ndarray, max_thresh_mm: float, num_samples: int = 100) -> float:
    """Area under the PCK curve on [0, max_thresh], normalised to [0, 1].

    Evaluated on a fine grid so a perfect predictor (zero error) yields 1.0.

    Args:
        errors: (...,) errors in millimetres.
        max_thresh_mm: upper integration bound.
        num_samples: number of grid samples.

    Returns:
        AUC in [0, 1].
    """
    errors = np.asarray(errors, dtype=np.float64).ravel()
    grid = np.linspace(0.0, max_thresh_mm, num_samples + 1)  # includes 0
    curve = np.array([(errors <= th).mean() for th in grid])
    return float(_trapz(curve, grid) / max_thresh_mm)


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
@dataclass
class HandMetricsSummary:
    """Aggregated hand metrics (distances in mm)."""

    mpjpe: float = float("nan")
    mpjpe_rootrel: float = float("nan")
    pa_mpjpe: float = float("nan")
    pck_at: dict = field(default_factory=dict)
    pck_auc: float = float("nan")
    num_frames: int = 0
    num_joints_eval: int = 0

    def as_dict(self) -> dict:
        d = {
            "mpjpe_mm": self.mpjpe,
            "mpjpe_rootrel_mm": self.mpjpe_rootrel,
            "pa_mpjpe_mm": self.pa_mpjpe,
            "pck_auc": self.pck_auc,
            "num_frames": self.num_frames,
        }
        for th, v in self.pck_at.items():
            d[f"pck@{th}mm"] = v
        return d


def compute_hand_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray | None = None,
    thresholds_mm: tuple[float, ...] = (20.0, 30.0, 50.0),
) -> HandMetricsSummary:
    """Compute hand metrics over valid frames.

    Args:
        pred: (N, J, 3) predictions (metres).
        gt: (N, J, 3) ground truth (metres).
        valid: (N,) bool mask; frames where either pred/gt is NaN are dropped
            regardless.
        thresholds_mm: PCK thresholds.

    Returns:
        :class:`HandMetricsSummary`.
    """
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    N = pred.shape[0]

    finite = np.isfinite(pred).all(axis=(1, 2)) & np.isfinite(gt).all(axis=(1, 2))
    if valid is None:
        mask = finite
    else:
        mask = finite & np.asarray(valid, dtype=bool)

    if mask.sum() == 0:
        return HandMetricsSummary()

    p = pred[mask]
    g = gt[mask]

    err = mpjpe(p, g) * MM
    err_rr = mpjpe(_root_relative(p), _root_relative(g)) * MM
    err_pa = pa_mpjpe(p, g) * MM

    pck_vals = pck(err, np.array(thresholds_mm))
    auc = pck_auc(err, max_thresh_mm=float(thresholds_mm[-1]))

    return HandMetricsSummary(
        mpjpe=float(err.mean()),
        mpjpe_rootrel=float(err_rr.mean()),
        pa_mpjpe=float(err_pa.mean()),
        pck_at={th: float(v) for th, v in zip(thresholds_mm, pck_vals)},
        pck_auc=auc,
        num_frames=int(mask.sum()),
        num_joints_eval=int(p.shape[1]),
    )
