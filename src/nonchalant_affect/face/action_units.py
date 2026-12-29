"""FACS Action Unit mapping, per-eye blink, lip-motion speaking detection, and asymmetry."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Mapping, Sequence, Tuple

import cv2
import numpy as np

from nonchalant_affect.config import FaceAUConfig
from nonchalant_affect.face.alignment import align_landmarks_by_eyes
from nonchalant_affect.face.smoothing import OneEuroFilterArray


# Inner-lip contour indices (MediaPipe 468/478 FaceMesh) for oral-cavity tongue inspection
INNER_LIP_INDICES: Tuple[int, ...] = (
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
)


# Canonical order of tracked FACS Action Units (focus on subtle & concealed affect)
AU_NAMES: Tuple[str, ...] = (
    "AU1",   # Inner Brow Raiser
    "AU2",   # Outer Brow Raiser
    "AU4",   # Brow Lowerer
    "AU5",   # Upper Lid Raiser
    "AU6",   # Cheek Raiser
    "AU7",   # Lid Tightener
    "AU9",   # Nose Wrinkler
    "AU10",  # Upper Lip Raiser
    "AU12",  # Lip Corner Puller
    "AU14",  # Dimpler
    "AU15",  # Lip Corner Depressor
    "AU17",  # Chin Raiser
    "AU20",  # Lip Stretcher
    "AU23",  # Lip Tightener
    "AU24",  # Lip Pressor
    "AU26",  # Jaw Drop
    "AU45",  # Blink
)

BLENDSHAPE_NAMES: Tuple[str, ...] = (
    "_neutral",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
)


@dataclass(slots=True)
class FacialDynamicsSample:
    """Per-frame facial kinematics resilient to natural asymmetry and eye differences."""

    timestamp: float
    aus: Dict[str, float]
    au_vector: np.ndarray
    au_velocity: np.ndarray
    asymmetry_index: float
    gaze_aversion_score: float
    blink_left: float
    blink_right: float
    blink_active: bool
    blink_rate_per_min: float
    head_motion: float
    expression_activity: float
    lip_motion: float
    cheek_puff: float = 0.0
    tongue_activity: float = 0.0
    perclos: float = 0.0
    avg_blink_duration_ms: float = 0.0
    eyes_closed_duration_s: float = 0.0
    yawn_active: bool = False
    micro_active_aus: Tuple[str, ...] = field(default_factory=tuple)


def blendshapes_to_aus(blendshapes: Mapping[str, float]) -> Tuple[Dict[str, float], float]:
    """Translate MediaPipe 52 ARKit blendshapes into FACS Action Units + asymmetry score."""
    g = lambda k: float(blendshapes.get(k, 0.0))

    pairs = [
        (g("browDownLeft"), g("browDownRight")),
        (g("browOuterUpLeft"), g("browOuterUpRight")),
        (g("cheekSquintLeft"), g("cheekSquintRight")),
        (g("eyeSquintLeft"), g("eyeSquintRight")),
        (g("mouthSmileLeft"), g("mouthSmileRight")),
        (g("mouthFrownLeft"), g("mouthFrownRight")),
        (g("mouthDimpleLeft"), g("mouthDimpleRight")),
        (g("mouthPressLeft"), g("mouthPressRight")),
        (g("noseSneerLeft"), g("noseSneerRight")),
    ]
    asymmetry = float(np.mean([abs(l - r) for l, r in pairs]))

    aus: Dict[str, float] = {
        "AU1": g("browInnerUp"),
        "AU2": 0.5 * (g("browOuterUpLeft") + g("browOuterUpRight")),
        "AU4": 0.5 * (g("browDownLeft") + g("browDownRight")),
        "AU5": 0.5 * (g("eyeWideLeft") + g("eyeWideRight")),
        "AU6": 0.5 * (g("cheekSquintLeft") + g("cheekSquintRight")),
        "AU7": 0.5 * (g("eyeSquintLeft") + g("eyeSquintRight")),
        "AU9": 0.5 * (g("noseSneerLeft") + g("noseSneerRight")),
        "AU10": 0.5 * (g("mouthUpperUpLeft") + g("mouthUpperUpRight")),
        "AU12": 0.5 * (g("mouthSmileLeft") + g("mouthSmileRight")),
        "AU14": 0.5 * (g("mouthDimpleLeft") + g("mouthDimpleRight")),
        "AU15": 0.5 * (g("mouthFrownLeft") + g("mouthFrownRight")),
        "AU17": g("mouthShrugLower"),
        "AU20": 0.5 * (g("mouthStretchLeft") + g("mouthStretchRight")),
        "AU23": 0.5 * (g("mouthRollLower") + g("mouthRollUpper")),
        "AU24": 0.5 * (g("mouthPressLeft") + g("mouthPressRight")),
        "AU26": g("jawOpen"),
        "AU45": 0.5 * (g("eyeBlinkLeft") + g("eyeBlinkRight")),
    }
    return aus, asymmetry


def detect_tongue_activity(
    frame_rgb: np.ndarray | None,
    landmarks_xy: np.ndarray | None,
    blendshapes: Mapping[str, float] | None = None,
) -> float:
    """Estimate tongue protrusion / oral-cavity tongue movement in ``[0.0, 1.0]``.

    MediaPipe has no explicit tongue landmarks; this combines:
    1. Inner-mouth cavity optical analysis when the mouth is open (pink/red flesh
       tones filling the normally dark oral void, avoiding white teeth).
    2. Subtle closed-mouth tongue-in-cheek / lip-licking proxies (asymmetric puff/roll).
    """
    closed_oral = 0.0
    if blendshapes:
        puck = float(blendshapes.get("mouthPucker", 0.0))
        roll = 0.5 * (
            float(blendshapes.get("mouthRollLower", 0.0))
            + float(blendshapes.get("mouthRollUpper", 0.0))
        )
        puff = float(blendshapes.get("cheekPuff", 0.0))
        mouth_lr = abs(float(blendshapes.get("mouthLeft", 0.0)) - float(blendshapes.get("mouthRight", 0.0)))
        closed_oral = float(np.clip(0.45 * puff + 0.35 * mouth_lr + 0.25 * (puck * roll), 0.0, 0.7))

    if frame_rgb is None or landmarks_xy is None or len(landmarks_xy) < 468:
        return closed_oral

    h, w = frame_rgb.shape[:2]
    if h == 0 or w == 0:
        return closed_oral

    iod = max(float(np.linalg.norm(landmarks_xy[263, :2] - landmarks_xy[33, :2])), 1e-4)
    open_ratio = float(np.linalg.norm(landmarks_xy[14, :2] - landmarks_xy[13, :2])) / iod
    if open_ratio < 0.045:
        return closed_oral

    pts = np.array(
        [
            [int(round(float(landmarks_xy[idx, 0]) * w)), int(round(float(landmarks_xy[idx, 1]) * h))]
            for idx in INNER_LIP_INDICES
        ],
        dtype=np.int32,
    )
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    x, y, bw, bh = cv2.boundingRect(pts)
    if bw < 6 or bh < 4:
        return closed_oral

    patch = frame_rgb[y : y + bh, x : x + bw]
    mask = np.zeros((bh, bw), dtype=np.uint8)
    cv2.fillPoly(mask, [pts - np.array([[x, y]], dtype=np.int32)], 255)
    total_px = int(np.count_nonzero(mask))
    if total_px < 12:
        return closed_oral

    # In YCrCb + HSV, tongue tissue is bright/moderate luma with strong redness (Cr >= 138)
    # while an empty oral cavity is dark (Y < 55) and teeth have low Cr/saturation.
    ycrcb = cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb)
    y_ch = ycrcb[:, :, 0]
    cr_ch = ycrcb[:, :, 1]
    cb_ch = ycrcb[:, :, 2]
    tongue_px = (
        (mask > 0)
        & (y_ch >= 60)
        & (y_ch <= 230)
        & (cr_ch >= 140)
        & (cb_ch >= 85)
        & (cb_ch <= 135)
    )
    tongue_frac = float(np.count_nonzero(tongue_px)) / float(total_px)
    open_score = float(np.clip((tongue_frac - 0.18) / 0.45, 0.0, 1.0))
    return float(max(closed_oral, open_score))


def compute_gaze_aversion(blendshapes: Mapping[str, float]) -> float:
    """Estimate eye-gaze off-center magnitude from look-in/out/up/down blendshapes."""
    g = lambda k: float(blendshapes.get(k, 0.0))
    horiz = 0.5 * (
        abs(g("eyeLookInLeft") - g("eyeLookOutLeft"))
        + abs(g("eyeLookInRight") - g("eyeLookOutRight"))
    )
    vert = 0.5 * (
        abs(g("eyeLookUpLeft") - g("eyeLookDownLeft"))
        + abs(g("eyeLookUpRight") - g("eyeLookDownRight"))
    )
    return float(np.clip(np.hypot(horiz, vert), 0.0, 1.0))


def geometric_aus_from_landmarks(landmarks_xy: np.ndarray) -> Tuple[Dict[str, float], float, float]:
    """Fallback geometric AU proxies + (blink_left, blink_right) from 468+ aligned landmarks."""
    if len(landmarks_xy) < 468:
        return {name: 0.0 for name in AU_NAMES}, 0.0, 0.0

    landmarks_xy, _ = align_landmarks_by_eyes(landmarks_xy)
    iod = float(np.linalg.norm(landmarks_xy[263, :2] - landmarks_xy[33, :2]))
    iod = max(iod, 1e-4)

    inner_brow_dist = 0.5 * (
        float(landmarks_xy[159, 1] - landmarks_xy[107, 1])
        + float(landmarks_xy[386, 1] - landmarks_xy[336, 1])
    ) / iod
    outer_brow_dist = 0.5 * (
        float(landmarks_xy[33, 1] - landmarks_xy[70, 1])
        + float(landmarks_xy[263, 1] - landmarks_xy[300, 1])
    ) / iod

    left_ear = float(np.linalg.norm(landmarks_xy[159, :2] - landmarks_xy[145, :2])) / max(
        float(np.linalg.norm(landmarks_xy[33, :2] - landmarks_xy[133, :2])), 1e-4
    )
    right_ear = float(np.linalg.norm(landmarks_xy[386, :2] - landmarks_xy[374, :2])) / max(
        float(np.linalg.norm(landmarks_xy[362, :2] - landmarks_xy[263, :2])), 1e-4
    )
    ear = 0.5 * (left_ear + right_ear)

    mouth_width = float(np.linalg.norm(landmarks_xy[291, :2] - landmarks_xy[61, :2])) / iod
    mouth_open = float(np.linalg.norm(landmarks_xy[14, :2] - landmarks_xy[13, :2])) / iod
    lip_mid_y = 0.5 * (float(landmarks_xy[13, 1]) + float(landmarks_xy[14, 1]))
    corner_y = 0.5 * (float(landmarks_xy[61, 1]) + float(landmarks_xy[291, 1]))
    smile_lift = (lip_mid_y - corner_y) / iod

    blink_l = float(np.clip((0.18 - left_ear) * 8.0, 0.0, 1.0))
    blink_r = float(np.clip((0.18 - right_ear) * 8.0, 0.0, 1.0))

    aus = {name: 0.0 for name in AU_NAMES}
    aus["AU1"] = float(np.clip((inner_brow_dist - 0.22) * 4.0, 0.0, 1.0))
    aus["AU2"] = float(np.clip((outer_brow_dist - 0.24) * 4.0, 0.0, 1.0))
    aus["AU4"] = float(np.clip((0.20 - inner_brow_dist) * 5.0, 0.0, 1.0))
    aus["AU5"] = float(np.clip((ear - 0.32) * 5.0, 0.0, 1.0))
    aus["AU7"] = float(np.clip((0.24 - ear) * 3.5, 0.0, 1.0))
    aus["AU12"] = float(np.clip(smile_lift * 6.0, 0.0, 1.0))
    aus["AU15"] = float(np.clip(-smile_lift * 6.0, 0.0, 1.0))
    aus["AU20"] = float(np.clip((mouth_width - 0.55) * 4.0, 0.0, 1.0))
    aus["AU26"] = float(np.clip(mouth_open * 3.5, 0.0, 1.0))
    aus["AU45"] = 0.5 * (blink_l + blink_r)
    return aus, blink_l, blink_r


class SubtleFacialTracker:
    """Tracks smoothed AUs, per-eye blinks, lip speaking motion, and head motion."""

    def __init__(self, config: FaceAUConfig | None = None) -> None:
        self.cfg = config or FaceAUConfig()
        self._au_filter = OneEuroFilterArray(
            min_cutoff=self.cfg.one_euro_min_cutoff,
            beta=self.cfg.one_euro_beta,
            d_cutoff=self.cfg.one_euro_d_cutoff,
        )
        self._prev_au_vec: np.ndarray | None = None
        self._prev_time: float | None = None
        self._prev_nose_xy: np.ndarray | None = None
        self._prev_blink: bool = False
        self._blink_start_t: float | None = None
        self._blink_timestamps: Deque[float] = deque()
        self._blink_durations: Deque[Tuple[float, float]] = deque()
        self._eye_closure_hist: Deque[Tuple[float, bool]] = deque()
        self._eye_closure_sum: int = 0
        self._yawn_start_t: float | None = None
        self._last_yawn_t: float = -1e9
        self._lip_history: Deque[Tuple[float, float]] = deque()
        self._eye_rest_l: float | None = None
        self._eye_rest_r: float | None = None

    def reset(self) -> None:
        """Reset all temporal buffers."""
        self._au_filter.reset()
        self._prev_au_vec = None
        self._prev_time = None
        self._prev_nose_xy = None
        self._prev_blink = False
        self._blink_start_t = None
        self._blink_timestamps.clear()
        self._blink_durations.clear()
        self._eye_closure_hist.clear()
        self._eye_closure_sum = 0
        self._yawn_start_t = None
        self._last_yawn_t = -1e9
        self._lip_history.clear()
        self._eye_rest_l = None
        self._eye_rest_r = None

    def update(
        self,
        timestamp: float,
        blendshapes: Mapping[str, float] | None = None,
        landmarks_xy: np.ndarray | None = None,
        blink_left_base: float | None = None,
        blink_right_base: float | None = None,
        frame_rgb: np.ndarray | None = None,
    ) -> FacialDynamicsSample:
        """Process one frame's blendshapes/landmarks and compute smoothed AU kinematics."""
        cheek_puff = 0.0
        lip_aperture = 0.0
        if blendshapes:
            raw_aus, asymmetry = blendshapes_to_aus(blendshapes)
            gaze_aversion = compute_gaze_aversion(blendshapes)
            blink_l = float(blendshapes.get("eyeBlinkLeft", 0.0))
            blink_r = float(blendshapes.get("eyeBlinkRight", 0.0))
            cheek_puff = float(blendshapes.get("cheekPuff", 0.0))
            lip_aperture = float(
                blendshapes.get("jawOpen", 0.0)
                + 0.5 * blendshapes.get("mouthLowerDownLeft", 0.0)
                + 0.5 * blendshapes.get("mouthLowerDownRight", 0.0)
                + 0.4 * blendshapes.get("mouthFunnel", 0.0)
                + 0.4 * blendshapes.get("mouthPucker", 0.0)
            )
        elif landmarks_xy is not None:
            raw_aus, blink_l, blink_r = geometric_aus_from_landmarks(landmarks_xy)
            asymmetry = 0.0
            gaze_aversion = 0.0
            if len(landmarks_xy) >= 468:
                iod = max(float(np.linalg.norm(landmarks_xy[263, :2] - landmarks_xy[33, :2])), 1e-4)
                lip_aperture = float(np.linalg.norm(landmarks_xy[14, :2] - landmarks_xy[13, :2])) / iod
        else:
            raw_aus = {name: 0.0 for name in AU_NAMES}
            asymmetry = 0.0
            gaze_aversion = 0.0
            blink_l = 0.0
            blink_r = 0.0

        # Track lip aperture dynamics over 0.7s to distinguish talking from static mouth pose
        self._lip_history.append((timestamp, lip_aperture))
        while self._lip_history and (timestamp - self._lip_history[0][0]) > 0.7:
            self._lip_history.popleft()
        if len(self._lip_history) >= 3:
            vals = np.asarray([v for _, v in self._lip_history], dtype=np.float64)
            lip_oscillation = float(np.mean(np.abs(np.diff(vals))))
            lip_motion = float(np.std(vals) + 0.5 * lip_oscillation)
        else:
            lip_oscillation = 0.0
            lip_motion = 0.0

        raw_vec = np.array([raw_aus[name] for name in AU_NAMES], dtype=np.float64)
        smooth_vec = np.clip(self._au_filter(timestamp, raw_vec), 0.0, 1.0)
        smooth_aus = {name: float(smooth_vec[i]) for i, name in enumerate(AU_NAMES)}

        if self._prev_au_vec is not None and self._prev_time is not None:
            dt = max(1e-3, timestamp - self._prev_time)
            velocity = (smooth_vec - self._prev_au_vec) / dt
        else:
            velocity = np.zeros_like(smooth_vec)

        self._prev_au_vec = smooth_vec.copy()
        self._prev_time = float(timestamp)

        # Per-eye resting aperture adaptation so one permanently closed/squinted eye doesn't freeze blinks
        if self._eye_rest_l is None:
            self._eye_rest_l = blink_l
            self._eye_rest_r = blink_r
        else:
            self._eye_rest_l = 0.992 * self._eye_rest_l + 0.008 * blink_l
            self._eye_rest_r = 0.992 * (self._eye_rest_r or blink_r) + 0.008 * blink_r

        base_l = blink_left_base if blink_left_base is not None else self._eye_rest_l
        base_r = blink_right_base if blink_right_base is not None else (self._eye_rest_r or 0.0)
        delta_l = max(0.0, blink_l - base_l)
        delta_r = max(0.0, blink_r - base_r)

        # Blink detection uses max(delta_l, delta_r) so one closed eye never freezes blink tracking;
        # Sleepiness PERCLOS uses bilateral closure when both eyes rest open (ignores single winks).
        blink_pulse = max(delta_l, delta_r)
        blink_active = blink_pulse >= self.cfg.blink_threshold
        if blink_active and not self._prev_blink:
            self._blink_timestamps.append(timestamp)
            self._blink_start_t = timestamp
        elif not blink_active and self._prev_blink and self._blink_start_t is not None:
            dur_ms = (timestamp - self._blink_start_t) * 1000.0
            if 40.0 <= dur_ms <= 3000.0:
                self._blink_durations.append((timestamp, dur_ms))
            self._blink_start_t = None
        self._prev_blink = blink_active

        eyes_closed_duration_s = (
            max(0.0, timestamp - self._blink_start_t)
            if (blink_active and self._blink_start_t is not None)
            else 0.0
        )

        while self._blink_timestamps and (timestamp - self._blink_timestamps[0]) > 60.0:
            self._blink_timestamps.popleft()
        while self._blink_durations and (timestamp - self._blink_durations[0][0]) > 60.0:
            self._blink_durations.popleft()

        blink_rate_per_min = float(len(self._blink_timestamps))
        avg_blink_duration_ms = (
            float(np.median([d for _, d in self._blink_durations]))
            if self._blink_durations
            else 0.0
        )

        # PERCLOS over rolling 20s window (percentage of frames with >= 40% eyelid droop)
        if base_l < 0.55 and base_r < 0.55:
            droop = min(delta_l, delta_r)
        elif base_l >= 0.55:
            droop = delta_r
        else:
            droop = delta_l
        is_drooped = bool(droop >= 0.38)
        self._eye_closure_hist.append((timestamp, is_drooped))
        if is_drooped:
            self._eye_closure_sum += 1
        while self._eye_closure_hist and (timestamp - self._eye_closure_hist[0][0]) > 20.0:
            _, expired_closed = self._eye_closure_hist.popleft()
            if expired_closed:
                self._eye_closure_sum -= 1
        perclos = float(self._eye_closure_sum / len(self._eye_closure_hist)) if self._eye_closure_hist else 0.0

        # Yawn detection: sustained wide jaw opening (>= 1.0s) without speech-like jaw chatter
        jaw_open = float(blendshapes.get("jawOpen", smooth_aus["AU26"])) if blendshapes else smooth_aus["AU26"]
        if jaw_open >= 0.35 and lip_oscillation < 0.08:
            if self._yawn_start_t is None:
                self._yawn_start_t = timestamp
        else:
            self._yawn_start_t = None

        yawn_now = (self._yawn_start_t is not None) and ((timestamp - self._yawn_start_t) >= 1.0)
        if yawn_now:
            self._last_yawn_t = timestamp
        yawn_active = yawn_now or ((timestamp - self._last_yawn_t) <= 4.0)

        # Head motion metric normalized by inter-ocular distance (for rPPG gating)
        head_motion = 0.0
        if landmarks_xy is not None and len(landmarks_xy) >= 468:
            nose_xy = landmarks_xy[1, :2].astype(np.float64)
            iod = max(float(np.linalg.norm(landmarks_xy[263, :2] - landmarks_xy[33, :2])), 1e-4)
            if self._prev_nose_xy is not None:
                head_motion = float(np.linalg.norm(nose_xy - self._prev_nose_xy) / iod)
            self._prev_nose_xy = nose_xy.copy()

        tongue_activity = detect_tongue_activity(frame_rgb, landmarks_xy, blendshapes)

        expression_activity = float(
            max(
                smooth_aus["AU6"],
                smooth_aus["AU9"],
                smooth_aus["AU10"],
                smooth_aus["AU12"],
                smooth_aus["AU26"],
                cheek_puff,
                tongue_activity * 0.7,
            )
        )

        micro_active = tuple(
            AU_NAMES[i]
            for i in range(len(AU_NAMES))
            if AU_NAMES[i] != "AU45" and abs(velocity[i]) >= self.cfg.micro_velocity_threshold
        )

        return FacialDynamicsSample(
            timestamp=float(timestamp),
            aus=smooth_aus,
            au_vector=smooth_vec,
            au_velocity=velocity,
            asymmetry_index=asymmetry,
            gaze_aversion_score=gaze_aversion,
            blink_left=blink_l,
            blink_right=blink_r,
            blink_active=blink_active,
            blink_rate_per_min=blink_rate_per_min,
            head_motion=head_motion,
            expression_activity=expression_activity,
            lip_motion=lip_motion,
            cheek_puff=cheek_puff,
            tongue_activity=tongue_activity,
            perclos=perclos,
            avg_blink_duration_ms=avg_blink_duration_ms,
            eyes_closed_duration_s=eyes_closed_duration_s,
            yawn_active=yawn_active,
            micro_active_aus=micro_active,
        )


def vector_to_au_dict(au_vector: Sequence[float]) -> Dict[str, float]:
    """Convert an ordered AU vector back into a named dictionary."""
    return {name: float(au_vector[i]) for i, name in enumerate(AU_NAMES)}
