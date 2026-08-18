"""Render HaWoR/DynHaMR 3D skeleton overlay onto the original EgoDex video."""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from ego_eval.geometry.transforms import se3_inverse, project_points

# MANO 21-joint skeleton connectivity (parent, child)
MANO_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (0, 9), (9, 10), (10, 11), (11, 12),    # middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # pinky
]

LEFT_COLOR = (0, 0, 255)     # red (BGR)
RIGHT_COLOR = (0, 255, 0)    # green (BGR)
JOINT_RADIUS = 3
LINE_THICKNESS = 2


def _safe_pt(uv: np.ndarray, w: int, h: int) -> tuple[int, int] | None:
    """Return integer pixel coords if valid, else None."""
    x, y = float(uv[0]), float(uv[1])
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    ix, iy = int(round(x)), int(round(y))
    # allow small margin overflow
    if ix < -50 or ix > w + 50 or iy < -50 or iy > h + 50:
        return None
    return (ix, iy)


def draw_skeleton(
    img: np.ndarray,
    joints_uv: np.ndarray,  # (21, 2)
    valid: bool,
    color: tuple[int, int, int],
) -> None:
    """Draw MANO skeleton on the image."""
    if not valid:
        return
    h, w = img.shape[:2]
    pts = [_safe_pt(joints_uv[j], w, h) for j in range(21)]

    # draw bones
    for pa, pb in MANO_BONES:
        a, b = pts[pa], pts[pb]
        if a is not None and b is not None:
            cv2.line(img, a, b, color, LINE_THICKNESS, cv2.LINE_AA)

    # draw joints
    for j in range(21):
        p = pts[j]
        if p is not None:
            cv2.circle(img, p, JOINT_RADIUS, color, -1, cv2.LINE_AA)


def render(npz_path: str, mp4_path: str, out_path: str,
           conf_thresh: float = 0.5, fps: int | None = None) -> None:
    """Render overlay video."""
    data = np.load(npz_path, allow_pickle=True)
    left_j = data["left_joints_world"]       # (T, 21, 3)
    right_j = data["right_joints_world"]     # (T, 21, 3)
    left_v = data["left_valid"]               # (T,)
    right_v = data["right_valid"]             # (T,)
    T_wc = data["T_world_cam"]                # (T, 4, 4) world<-cam
    K = data["intrinsic"]                     # (3, 3)
    T = len(data["frames"])

    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {mp4_path}")

    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    in_fps = cap.get(cv2.CAP_PROP_FPS)
    out_fps = fps if fps else in_fps

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, out_fps, (in_w, in_h))
    if not out.isOpened():
        raise RuntimeError(f"Cannot create output: {out_path}")

    # Precompute camera-from-world transforms
    cam_T_world = se3_inverse(T_wc)  # (T, 4, 4)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx >= T:
            break

        # Right hand
        if right_v[frame_idx]:
            r_cam = cam_T_world[frame_idx]  # (4,4)
            r_pts = np.einsum("ij,nj->ni", r_cam[:3, :3], right_j[frame_idx]) + r_cam[:3, 3]
            r_uv = project_points(r_pts, K)
            draw_skeleton(frame, r_uv, True, RIGHT_COLOR)

        # Left hand
        if left_v[frame_idx]:
            l_cam = cam_T_world[frame_idx]
            l_pts = np.einsum("ij,nj->ni", l_cam[:3, :3], left_j[frame_idx]) + l_cam[:3, 3]
            l_uv = project_points(l_pts, K)
            draw_skeleton(frame, l_uv, True, LEFT_COLOR)

        # Progress info on frame
        cv2.putText(frame, f"frame {frame_idx}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        out.write(frame)

        if frame_idx % 100 == 0:
            print(f"  rendered {frame_idx}/{T} frames")
        frame_idx += 1

    cap.release()
    out.release()
    print(f"[done] {frame_idx} frames -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", required=True, help="prediction npz path")
    ap.add_argument("--mp4", required=True, help="original video path")
    ap.add_argument("--out", default=None, help="output mp4 path (default: <npz>.mp4)")
    ap.add_argument("--fps", type=int, default=None, help="output fps")
    args = ap.parse_args()

    out_path = args.out or args.npz.replace(".npz", "_overlay.mp4")
    render(args.npz, args.mp4, out_path, fps=args.fps)


if __name__ == "__main__":
    main()
