"""Eye-line affine landmark normalization and aligned face cropping (DeepFace style)."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def compute_eye_roll_degrees(
    landmarks_xy: np.ndarray | None,
    left_eye_xy: Tuple[float, float] | None = None,
    right_eye_xy: Tuple[float, float] | None = None,
) -> float:
    """Compute head roll angle (degrees) from outer eye landmarks or explicit eye coords."""
    if left_eye_xy is not None and right_eye_xy is not None:
        lx, ly = float(left_eye_xy[0]), float(left_eye_xy[1])
        rx, ry = float(right_eye_xy[0]), float(right_eye_xy[1])
    elif landmarks_xy is not None and len(landmarks_xy) >= 468:
        # MediaPipe FaceMesh indices: 33 = subject right outer corner (image left), 263 = subject left outer
        lx, ly = float(landmarks_xy[33, 0]), float(landmarks_xy[33, 1])
        rx, ry = float(landmarks_xy[263, 0]), float(landmarks_xy[263, 1])
    else:
        return 0.0

    dx = rx - lx
    dy = ry - ly
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 0.0
    if dx < 0:
        dx, dy = -dx, -dy
    return float(np.degrees(np.arctan2(dy, max(abs(dx), 1e-6))))


def align_landmarks_by_eyes(landmarks_xy: np.ndarray) -> Tuple[np.ndarray, float]:
    """Rotate 2D landmark coordinates so the eye line is horizontal (roll = 0)."""
    aligned = np.asarray(landmarks_xy, dtype=np.float64).copy()
    if len(aligned) < 468:
        return aligned, 0.0

    roll_deg = compute_eye_roll_degrees(aligned)
    if abs(roll_deg) < 0.5:
        return aligned, roll_deg

    center = 0.5 * (aligned[33, :2] + aligned[263, :2])
    theta = -np.radians(roll_deg)
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
    aligned[:, :2] = (aligned[:, :2] - center) @ rot.T + center
    return aligned, roll_deg


def extract_aligned_face_crop(
    frame_bgr: np.ndarray,
    landmarks_xy: np.ndarray | None = None,
    bbox_xywh: Tuple[int, int, int, int] | None = None,
    expand_percentage: int = 12,
    target_size: Tuple[int, int] | None = None,
) -> Tuple[np.ndarray, float, Tuple[int, int, int, int]]:
    """Extract an upright, eye-aligned, padded BGR face crop without disk writes.

    Returns ``(crop_bgr_uint8, roll_deg, padded_bbox_xywh)``.
    """
    h, w = frame_bgr.shape[:2]
    if h == 0 or w == 0:
        return frame_bgr.copy(), 0.0, (0, 0, 0, 0)

    if bbox_xywh is not None:
        x, y, bw, bh = bbox_xywh
    elif landmarks_xy is not None and len(landmarks_xy) > 0:
        xs = np.clip(landmarks_xy[:, 0] * w, 0, max(0, w - 1))
        ys = np.clip(landmarks_xy[:, 1] * h, 0, max(0, h - 1))
        x = int(np.min(xs))
        y = int(np.min(ys))
        bw = max(1, int(np.max(xs)) - x)
        bh = max(1, int(np.max(ys)) - y)
    else:
        x, y, bw, bh = 0, 0, w, h

    pad_frac = max(0.0, float(expand_percentage) / 100.0)
    pad_w = int(round(bw * pad_frac))
    pad_h = int(round(bh * pad_frac))
    px0 = max(0, x - pad_w)
    py0 = max(0, y - pad_h)
    px1 = min(w, x + bw + pad_w)
    py1 = min(h, y + bh + pad_h)
    if px1 <= px0 or py1 <= py0:
        px0, py0, px1, py1 = 0, 0, w, h

    roll_deg = compute_eye_roll_degrees(landmarks_xy)
    if landmarks_xy is not None and len(landmarks_xy) >= 468 and abs(roll_deg) >= 1.5:
        cx = float(0.5 * (landmarks_xy[33, 0] + landmarks_xy[263, 0]) * w)
        cy = float(0.5 * (landmarks_xy[33, 1] + landmarks_xy[263, 1]) * h)
        mat = cv2.getRotationMatrix2D((cx, cy), roll_deg, 1.0)
        rotated = cv2.warpAffine(
            frame_bgr,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        crop = rotated[py0:py1, px0:px1].copy()
    else:
        crop = frame_bgr[py0:py1, px0:px1].copy()

    if target_size is not None and crop.size > 0:
        crop = cv2.resize(crop, target_size, interpolation=cv2.INTER_LINEAR)

    return crop, roll_deg, (px0, py0, max(1, px1 - px0), max(1, py1 - py0))
