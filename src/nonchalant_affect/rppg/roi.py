"""Facial skin Region of Interest (ROI) extraction with eyeglasses & occlusion resilience."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Sequence, Tuple

import cv2
import numpy as np


# Standard MediaPipe 468/478 FaceMesh indices placed away from eyeglasses rims,
# eyebrows, nostrils, and lips for clean skin perfusion.
FOREHEAD_INDICES: Tuple[int, ...] = (10, 338, 297, 332, 109, 67, 103, 151)
LEFT_CHEEK_INDICES: Tuple[int, ...] = (50, 101, 205, 207, 214, 192, 147, 123)
RIGHT_CHEEK_INDICES: Tuple[int, ...] = (280, 330, 425, 427, 434, 416, 376, 352)


@dataclass(slots=True)
class ROISample:
    """Extracted RGB intensities, quality scores, background reference, and occlusion flags."""

    left_cheek_rgb: np.ndarray
    right_cheek_rgb: np.ndarray
    forehead_rgb: np.ndarray
    left_cheek_quality: float
    right_cheek_quality: float
    forehead_quality: float
    polygons: Dict[str, np.ndarray] = field(default_factory=dict)
    bg_rgb: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    occluded: bool = False
    glare_detected: bool = False


def _clip_polygon(pts: np.ndarray, width: int, height: int) -> np.ndarray:
    """Clip polygon integer coordinates to frame bounds and take convex hull."""
    clipped = pts.copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0, max(0, width - 1))
    clipped[:, 1] = np.clip(clipped[:, 1], 0, max(0, height - 1))
    if len(clipped) >= 3:
        hull = cv2.convexHull(clipped)
        return hull.reshape(-1, 2)
    return clipped


def welford_mean_std(
    samples: np.ndarray,
    max_subsample: int = 4000,
    chunk_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute channel-wise mean & std via streaming Welford recurrence (with Hoeffding subsampling)."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_total, n_cols = arr.shape
    if n_total == 0:
        return np.zeros(n_cols, dtype=np.float64), np.zeros(n_cols, dtype=np.float64)

    if max_subsample > 0 and n_total > max_subsample:
        idx = np.linspace(0, n_total - 1, max_subsample, dtype=int)
        arr = arr[idx]
        n_total = max_subsample

    n_acc = 0
    mean_acc = np.zeros(n_cols, dtype=np.float64)
    m2_acc = np.zeros(n_cols, dtype=np.float64)
    step = max(1, int(chunk_size))

    for start in range(0, n_total, step):
        blk = arr[start : start + step]
        n_b = len(blk)
        if step == 1:
            n_acc += 1
            delta = blk[0] - mean_acc
            mean_acc = mean_acc + delta / n_acc
            delta2 = blk[0] - mean_acc
            m2_acc = m2_acc + delta * delta2
        else:
            mean_b = np.mean(blk, axis=0)
            m2_b = np.sum((blk - mean_b) ** 2, axis=0)
            if n_acc == 0:
                n_acc = n_b
                mean_acc = mean_b
                m2_acc = m2_b
            else:
                n_new = n_acc + n_b
                delta = mean_b - mean_acc
                mean_acc = mean_acc + delta * (n_b / n_new)
                m2_acc = m2_acc + m2_b + (delta ** 2) * (n_acc * n_b / n_new)
                n_acc = n_new

    std_acc = np.sqrt(np.maximum(0.0, m2_acc / max(1, n_acc)))
    return mean_acc, std_acc


def _mean_rgb_in_polygon(
    frame_rgb: np.ndarray,
    polygon: np.ndarray,
    min_intensity: float = 15.0,
    max_intensity: float = 242.0,
) -> Tuple[np.ndarray, float, bool]:
    """Compute mean RGB inside a polygon while rejecting glare, dark edges, and non-skin."""
    h, w = frame_rgb.shape[:2]
    if len(polygon) < 3 or h == 0 or w == 0:
        return np.zeros(3, dtype=np.float64), 0.0, False

    x, y, bw, bh = cv2.boundingRect(polygon)
    if bw <= 2 or bh <= 2:
        return np.zeros(3, dtype=np.float64), 0.0, False

    x2 = min(w, x + bw)
    y2 = min(h, y + bh)
    patch = frame_rgb[y:y2, x:x2]
    local_poly = polygon - np.array([[x, y]], dtype=np.int32)

    poly_mask = np.zeros((y2 - y, x2 - x), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [local_poly], 255)
    total_poly_pixels = int(np.count_nonzero(poly_mask))
    if total_poly_pixels == 0:
        return np.zeros(3, dtype=np.float64), 0.0, False

    luma = patch.mean(axis=2)
    glare_mask = (poly_mask > 0) & (luma > max_intensity)
    glare_frac = float(np.count_nonzero(glare_mask)) / float(total_poly_pixels)
    glare_detected = glare_frac > 0.15

    ycrcb = cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    skin_mask = (cr >= 125) & (cr <= 185) & (cb >= 70) & (cb <= 135)
    valid = (poly_mask > 0) & (luma >= min_intensity) & (luma <= max_intensity) & skin_mask
    valid_count = int(np.count_nonzero(valid))

    if valid_count < 16:
        # Relax skin chroma slightly for unusual lighting while still avoiding glare/dark frames
        valid = (poly_mask > 0) & (luma >= min_intensity) & (luma <= max_intensity)
        valid_count = int(np.count_nonzero(valid))
        chroma_penalty = 0.35
    else:
        chroma_penalty = 1.0

    if valid_count < 16:
        return np.zeros(3, dtype=np.float64), 0.0, glare_detected

    skin_pixels = patch[valid].astype(np.float64)
    mean_rgb, channel_std = welford_mean_std(skin_pixels, max_subsample=4000)
    # High spatial std inside a tiny cheek/forehead patch signals hand/hair/frame occlusion
    spatial_std = float(np.mean(channel_std))
    uniformity_score = float(np.clip(1.0 - max(0.0, spatial_std - 28.0) / 45.0, 0.25, 1.0))

    valid_fraction = valid_count / float(total_poly_pixels)
    area_score = min(1.0, valid_count / 400.0)
    quality = float(
        np.clip(valid_fraction * area_score * uniformity_score * chroma_penalty * (1.0 - glare_frac), 0.0, 1.0)
    )
    return mean_rgb, quality, glare_detected


def _landmarks_to_polygon(
    landmarks_xy: np.ndarray,
    indices: Sequence[int],
    width: int,
    height: int,
) -> np.ndarray:
    """Convert normalized (x, y) landmarks to clipped pixel polygon."""
    pts = []
    n_lm = len(landmarks_xy)
    for idx in indices:
        if 0 <= idx < n_lm:
            px = int(round(float(landmarks_xy[idx, 0]) * width))
            py = int(round(float(landmarks_xy[idx, 1]) * height))
            pts.append([px, py])
    if not pts:
        return np.empty((0, 2), dtype=np.int32)
    return _clip_polygon(np.array(pts, dtype=np.int32), width, height)


def _bbox_to_roi_polygons(
    bbox_xywh: Tuple[int, int, int, int],
    width: int,
    height: int,
) -> Dict[str, np.ndarray]:
    """Create proportional forehead and cheek polygons from a face bounding box."""
    bx, by, bw, bh = bbox_xywh

    def rect_poly(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
        pts = np.array(
            [
                [int(bx + x0 * bw), int(by + y0 * bh)],
                [int(bx + x1 * bw), int(by + y0 * bh)],
                [int(bx + x1 * bw), int(by + y1 * bh)],
                [int(bx + x0 * bw), int(by + y1 * bh)],
            ],
            dtype=np.int32,
        )
        return _clip_polygon(pts, width, height)

    return {
        "forehead": rect_poly(0.28, 0.12, 0.72, 0.27),
        "left_cheek": rect_poly(0.16, 0.54, 0.36, 0.72),
        "right_cheek": rect_poly(0.64, 0.54, 0.84, 0.72),
    }


def extract_facial_rois(
    frame_rgb: np.ndarray,
    landmarks_xy: np.ndarray | None = None,
    bbox_xywh: Tuple[int, int, int, int] | None = None,
) -> ROISample:
    """Extract mean RGB traces, quality metrics, and occlusion status from forehead/cheeks."""
    h, w = frame_rgb.shape[:2]
    if landmarks_xy is not None and len(landmarks_xy) >= 468:
        polygons = {
            "forehead": _landmarks_to_polygon(landmarks_xy, FOREHEAD_INDICES, w, h),
            "left_cheek": _landmarks_to_polygon(landmarks_xy, LEFT_CHEEK_INDICES, w, h),
            "right_cheek": _landmarks_to_polygon(landmarks_xy, RIGHT_CHEEK_INDICES, w, h),
        }
    elif bbox_xywh is not None:
        polygons = _bbox_to_roi_polygons(bbox_xywh, w, h)
    else:
        empty = np.zeros(3, dtype=np.float64)
        return ROISample(
            left_cheek_rgb=empty.copy(),
            right_cheek_rgb=empty.copy(),
            forehead_rgb=empty.copy(),
            left_cheek_quality=0.0,
            right_cheek_quality=0.0,
            forehead_quality=0.0,
            polygons={},
            occluded=True,
            glare_detected=False,
        )

    left_rgb, left_q, g_l = _mean_rgb_in_polygon(frame_rgb, polygons["left_cheek"])
    right_rgb, right_q, g_r = _mean_rgb_in_polygon(frame_rgb, polygons["right_cheek"])
    forehead_rgb, forehead_q, g_f = _mean_rgb_in_polygon(frame_rgb, polygons["forehead"])

    # Detect sudden hand/depth anomalies if 3D z-landmarks collapse or jump abnormally
    z_occluded = False
    if landmarks_xy is not None and landmarks_xy.shape[1] >= 3 and len(landmarks_xy) >= 468:
        # Nose tip z relative to face span; extreme distortion signals hand-on-face tracker lock
        iod = float(np.linalg.norm(landmarks_xy[263, :2] - landmarks_xy[33, :2]))
        if iod < 0.04:
            z_occluded = True

    max_q = max(left_q, right_q, forehead_q)
    occluded = z_occluded or (max_q < 0.18)

    # Extract non-face corner strip RGB as ambient/screen-flicker common-mode reference
    bh_strip = max(4, h // 12)
    bw_strip = max(4, w // 12)
    corner_l = frame_rgb[0:bh_strip, 0:bw_strip].reshape(-1, 3)
    corner_r = frame_rgb[0:bh_strip, max(0, w - bw_strip) : w].reshape(-1, 3)
    bg_rgb = np.vstack([corner_l, corner_r]).mean(axis=0).astype(np.float64)

    return ROISample(
        left_cheek_rgb=left_rgb,
        right_cheek_rgb=right_rgb,
        forehead_rgb=forehead_rgb,
        left_cheek_quality=left_q,
        right_cheek_quality=right_q,
        forehead_quality=forehead_q,
        polygons=polygons,
        bg_rgb=bg_rgb,
        occluded=occluded,
        glare_detected=(g_l or g_r or g_f),
    )


def combine_weighted_roi_rgb(
    left_rgb_seq: np.ndarray,
    right_rgb_seq: np.ndarray,
    forehead_rgb_seq: np.ndarray,
    left_quality: np.ndarray,
    right_quality: np.ndarray,
    forehead_quality: np.ndarray,
    base_weights: Tuple[float, float, float] = (0.5, 0.5, 0.45),
    expression_activity: np.ndarray | None = None,
    expression_threshold: float = 0.35,
    speaking_activity: np.ndarray | None = None,
    max_jump_rgb: float = 12.0,
) -> np.ndarray:
    """Combine per-ROI RGB time-series using quality, occlusion-jump, expression, and speech gating."""
    w_l = np.maximum(0.0, left_quality) * base_weights[0]
    w_r = np.maximum(0.0, right_quality) * base_weights[1]
    w_f = np.maximum(0.0, forehead_quality) * base_weights[2]

    # Reject single-ROI sudden jumps (e.g., hand covering one cheek or lens glare flash)
    for seq, w_arr in ((left_rgb_seq, w_l), (right_rgb_seq, w_r), (forehead_rgb_seq, w_f)):
        if len(seq) >= 3:
            med_color = np.median(seq, axis=0)
            dev = np.linalg.norm(seq - med_color, axis=1)
            w_arr[dev > max_jump_rgb * 2.0] *= 0.05

    if expression_activity is not None:
        cheek_scale = np.where(
            expression_activity > expression_threshold,
            0.20,
            1.0,
        )
        w_l = w_l * cheek_scale
        w_r = w_r * cheek_scale

    if speaking_activity is not None:
        speech_scale = np.where(speaking_activity > 0.5, 0.15, 1.0)
        w_l = w_l * speech_scale
        w_r = w_r * speech_scale

    denom = w_l + w_r + w_f
    safe_denom = np.where(denom > 1e-8, denom, 1.0)
    combined = (
        left_rgb_seq * w_l[:, None]
        + right_rgb_seq * w_r[:, None]
        + forehead_rgb_seq * w_f[:, None]
    ) / safe_denom[:, None]

    collapsed = denom <= 1e-8
    if np.any(collapsed):
        combined[collapsed] = (
            left_rgb_seq[collapsed] + right_rgb_seq[collapsed] + forehead_rgb_seq[collapsed]
        ) / 3.0
    return combined
