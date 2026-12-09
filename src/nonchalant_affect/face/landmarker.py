"""MediaPipe FaceLandmarker wrapper (478 landmarks + 52 blendshapes) with bbox fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple
import urllib.request

import cv2
import numpy as np

from nonchalant_affect.face.alignment import compute_eye_roll_degrees


DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL_PATH = Path("models") / "face_landmarker.task"


@dataclass(slots=True)
class FaceObservation:
    """Single-frame facial detection result."""

    detected: bool
    landmarks_xy: np.ndarray | None = None
    blendshapes: Dict[str, float] | None = None
    bbox_xywh: Tuple[int, int, int, int] | None = None
    roll_deg: float = 0.0
    face_confidence: float = 1.0
    tracked_faces_count: int = 1
    eyes_xy: Tuple[Tuple[float, float], Tuple[float, float]] | None = None


def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx1, by1 = bx0 + bw, by0 + bh
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    union = max(1, aw * ah + bw * bh - inter)
    return float(inter / union)


def ensure_face_landmarker_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    url: str = DEFAULT_MODEL_URL,
) -> Path:
    """Ensure the MediaPipe ``face_landmarker.task`` file exists locally."""
    path = Path(model_path)
    if path.exists() and path.stat().st_size > 100_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".task.tmp")
    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.replace(path)
    return path


class FacialDetector:
    """Extracts 478 normalized facial landmarks and 52 ARKit blendshapes per frame."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        backend: Literal["auto", "mediapipe", "yunet", "retinaface", "bbox"] = "auto",
        auto_download: bool = True,
        running_mode: Literal["VIDEO", "IMAGE"] = "VIDEO",
        max_faces: int = 3,
    ) -> None:
        self.model_path = Path(model_path)
        self.backend_requested = backend
        self.running_mode = running_mode
        self.max_faces = max(1, int(max_faces))
        self._landmarker = None
        self._mp = None
        self._vision = None
        self._last_ts_ms: int = -1
        self._cascade = None
        self._prev_bbox_xywh: Tuple[int, int, int, int] | None = None
        self.active_backend: str = "bbox"

        if backend in ("auto", "mediapipe"):
            if self._init_mediapipe(auto_download=auto_download):
                self.active_backend = "mediapipe"
            elif backend == "mediapipe":
                raise RuntimeError(
                    f"MediaPipe FaceLandmarker requested but failed to initialize (model={self.model_path})."
                )
        elif backend in ("yunet", "retinaface"):
            self.active_backend = backend

        if self.active_backend == "bbox":
            cascade_cls = getattr(cv2, "CascadeClassifier", None)
            if cascade_cls is None and hasattr(cv2, "objdetect"):
                cascade_cls = getattr(cv2.objdetect, "CascadeClassifier", None)
            haarcascades_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
            if cascade_cls is not None and haarcascades_dir is not None:
                cascade_path = Path(haarcascades_dir) / "haarcascade_frontalface_default.xml"
                if cascade_path.exists():
                    self._cascade = cascade_cls(str(cascade_path))

    def _select_primary_index(self, bboxes: Sequence[Tuple[int, int, int, int]]) -> int:
        """Select primary subject face using IoU + center continuity + face size."""
        if len(bboxes) <= 1:
            return 0
        if self._prev_bbox_xywh is None:
            return int(max(range(len(bboxes)), key=lambda i: bboxes[i][2] * bboxes[i][3]))

        px, py, pw, ph = self._prev_bbox_xywh
        pcx, pcy = px + pw * 0.5, py + ph * 0.5
        best_idx = 0
        best_score = -1e9
        max_area = float(max(max(1, b[2] * b[3]) for b in bboxes))
        for i, box in enumerate(bboxes):
            bx, by, bw, bh = box
            bcx, bcy = bx + bw * 0.5, by + bh * 0.5
            dist_norm = float(np.hypot(bcx - pcx, bcy - pcy) / max(pw, ph, 40.0))
            iou = _bbox_iou(box, self._prev_bbox_xywh)
            area_rel = float((bw * bh) / max(max_area, 1.0))
            score = 2.0 * iou - 0.5 * dist_norm + 0.45 * area_rel
            if score > best_score:
                best_score = score
                best_idx = i
        return best_idx

    def _init_mediapipe(self, auto_download: bool) -> bool:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except Exception:
            return False

        if not self.model_path.exists():
            if not auto_download:
                return False
            try:
                ensure_face_landmarker_model(self.model_path)
            except Exception:
                return False

        mode = (
            mp_vision.RunningMode.VIDEO
            if self.running_mode == "VIDEO"
            else mp_vision.RunningMode.IMAGE
        )
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mode,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            num_faces=self.max_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._mp = mp
        self._vision = mp_vision
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        return True

    def detect(self, frame_rgb: np.ndarray, timestamp_s: float) -> FaceObservation:
        """Detect facial landmarks and blendshapes (or bounding box fallback)."""
        h, w = frame_rgb.shape[:2]
        if self._landmarker is not None and self._mp is not None:
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
            if self.running_mode == "VIDEO":
                ts_ms = max(self._last_ts_ms + 1, int(round(timestamp_s * 1000.0)))
                self._last_ts_ms = ts_ms
                result = self._landmarker.detect_for_video(mp_image, ts_ms)
            else:
                result = self._landmarker.detect(mp_image)

            if not result.face_landmarks:
                return FaceObservation(detected=False, tracked_faces_count=0)

            cand_bboxes: List[Tuple[int, int, int, int]] = []
            cand_lms: List[np.ndarray] = []
            for lm_list in result.face_landmarks:
                arr = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float64)
                xs = np.clip(arr[:, 0] * w, 0, max(0, w - 1))
                ys = np.clip(arr[:, 1] * h, 0, max(0, h - 1))
                x0, x1 = int(np.min(xs)), int(np.max(xs))
                y0, y1 = int(np.min(ys)), int(np.max(ys))
                cand_bboxes.append((x0, y0, max(1, x1 - x0), max(1, y1 - y0)))
                cand_lms.append(arr)

            pick_idx = self._select_primary_index(cand_bboxes)
            landmarks_xy = cand_lms[pick_idx]
            bbox = cand_bboxes[pick_idx]
            self._prev_bbox_xywh = bbox

            blendshapes: Optional[Dict[str, float]] = None
            if result.face_blendshapes and pick_idx < len(result.face_blendshapes):
                blendshapes = {
                    cat.category_name: float(cat.score)
                    for cat in result.face_blendshapes[pick_idx]
                }

            roll_deg = compute_eye_roll_degrees(landmarks_xy)
            eyes_xy = None
            if len(landmarks_xy) >= 468:
                eyes_xy = (
                    (float(landmarks_xy[33, 0] * w), float(landmarks_xy[33, 1] * h)),
                    (float(landmarks_xy[263, 0] * w), float(landmarks_xy[263, 1] * h)),
                )

            return FaceObservation(
                detected=True,
                landmarks_xy=landmarks_xy,
                blendshapes=blendshapes,
                bbox_xywh=bbox,
                roll_deg=roll_deg,
                face_confidence=1.0,
                tracked_faces_count=len(cand_bboxes),
                eyes_xy=eyes_xy,
            )

        if self.active_backend in ("yunet", "retinaface"):
            try:
                from deepface.modules import detection as df_det

                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                det_faces = df_det.detect_faces(
                    detector_backend=self.active_backend,
                    img=frame_bgr,
                    align=False,
                    expand_percentage=0,
                    max_faces=self.max_faces,
                )
                if not det_faces:
                    return FaceObservation(detected=False, tracked_faces_count=0)
                boxes = [
                    (
                        int(f.facial_area.x),
                        int(f.facial_area.y),
                        max(1, int(f.facial_area.w)),
                        max(1, int(f.facial_area.h)),
                    )
                    for f in det_faces
                ]
                pick_idx = self._select_primary_index(boxes)
                picked = det_faces[pick_idx]
                bbox = boxes[pick_idx]
                self._prev_bbox_xywh = bbox
                le = picked.facial_area.left_eye
                re = picked.facial_area.right_eye
                roll_deg = compute_eye_roll_degrees(None, left_eye_xy=le, right_eye_xy=re)
                eyes = (
                    ((float(le[0]), float(le[1])), (float(re[0]), float(re[1])))
                    if (le is not None and re is not None)
                    else None
                )
                return FaceObservation(
                    detected=True,
                    landmarks_xy=None,
                    blendshapes=None,
                    bbox_xywh=bbox,
                    roll_deg=roll_deg,
                    face_confidence=float(picked.confidence or 1.0),
                    tracked_faces_count=len(boxes),
                    eyes_xy=eyes,
                )
            except Exception:
                return FaceObservation(detected=False, tracked_faces_count=0)

        # Fallback: OpenCV Haar cascade bounding box
        if self._cascade is not None:
            gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
            faces = self._cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(80, 80))
            if len(faces) > 0:
                boxes = [(int(x), int(y), int(bw), int(bh)) for (x, y, bw, bh) in faces]
                pick_idx = self._select_primary_index(boxes)
                bbox = boxes[pick_idx]
                self._prev_bbox_xywh = bbox
                return FaceObservation(
                    detected=True,
                    landmarks_xy=None,
                    blendshapes=None,
                    bbox_xywh=bbox,
                    tracked_faces_count=len(boxes),
                )

        return FaceObservation(detected=False, tracked_faces_count=0)

    def close(self) -> None:
        """Release underlying detector resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "FacialDetector":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
