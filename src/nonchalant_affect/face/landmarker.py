"""MediaPipe FaceLandmarker wrapper (478 landmarks + 52 blendshapes) with bbox fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple
import urllib.request

import cv2
import numpy as np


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
        backend: Literal["auto", "mediapipe", "bbox"] = "auto",
        auto_download: bool = True,
        running_mode: Literal["VIDEO", "IMAGE"] = "VIDEO",
    ) -> None:
        self.model_path = Path(model_path)
        self.backend_requested = backend
        self.running_mode = running_mode
        self._landmarker = None
        self._mp = None
        self._vision = None
        self._last_ts_ms: int = -1
        self._cascade = None
        self.active_backend: str = "bbox"

        if backend in ("auto", "mediapipe"):
            if self._init_mediapipe(auto_download=auto_download):
                self.active_backend = "mediapipe"
            elif backend == "mediapipe":
                raise RuntimeError(
                    f"MediaPipe FaceLandmarker requested but failed to initialize (model={self.model_path})."
                )

        if self.active_backend == "bbox":
            cascade_cls = getattr(cv2, "CascadeClassifier", None)
            if cascade_cls is None and hasattr(cv2, "objdetect"):
                cascade_cls = getattr(cv2.objdetect, "CascadeClassifier", None)
            haarcascades_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
            if cascade_cls is not None and haarcascades_dir is not None:
                cascade_path = Path(haarcascades_dir) / "haarcascade_frontalface_default.xml"
                if cascade_path.exists():
                    self._cascade = cascade_cls(str(cascade_path))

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
            num_faces=1,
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
                return FaceObservation(detected=False)

            lms = result.face_landmarks[0]
            landmarks_xy = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float64)

            xs = np.clip(landmarks_xy[:, 0] * w, 0, max(0, w - 1))
            ys = np.clip(landmarks_xy[:, 1] * h, 0, max(0, h - 1))
            x0, x1 = int(np.min(xs)), int(np.max(xs))
            y0, y1 = int(np.min(ys)), int(np.max(ys))
            bbox = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))

            blendshapes: Optional[Dict[str, float]] = None
            if result.face_blendshapes:
                blendshapes = {
                    cat.category_name: float(cat.score)
                    for cat in result.face_blendshapes[0]
                }

            return FaceObservation(
                detected=True,
                landmarks_xy=landmarks_xy,
                blendshapes=blendshapes,
                bbox_xywh=bbox,
            )

        # Fallback: OpenCV Haar cascade bounding box
        if self._cascade is not None:
            gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
            faces = self._cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(80, 80))
            if len(faces) > 0:
                x, y, bw, bh = max(faces, key=lambda f: int(f[2]) * int(f[3]))
                return FaceObservation(
                    detected=True,
                    landmarks_xy=None,
                    blendshapes=None,
                    bbox_xywh=(int(x), int(y), int(bw), int(bh)),
                )

        return FaceObservation(detected=False)

    def close(self) -> None:
        """Release underlying detector resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "FacialDetector":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
