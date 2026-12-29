"""Non-blocking DeepFace adapter (PyTorch CUDA): Age, Gender, MiniFASNet liveness, & profile matching."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import os
import threading
from typing import TYPE_CHECKING, Any, Callable, Deque, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from nonchalant_affect.config import DeepFaceConfig
from nonchalant_affect.face.alignment import extract_aligned_face_crop

if TYPE_CHECKING:
    from nonchalant_affect.fusion.profiles import SubjectProfileStore


@dataclass(slots=True)
class DeepFaceAnalysisResult:
    """Latest demographic, liveness, and identity-profile readings from DeepFace."""

    timestamp: float
    age: float | None = None
    gender: str | None = None
    gender_confidence: float = 0.0
    gender_scores: Dict[str, float] = field(default_factory=dict)
    antispoof_is_real: bool | None = None
    antispoof_score: float | None = None
    embedding: Tuple[float, ...] | None = None
    matched_profile_id: str | None = None
    profile_distance: float | None = None
    device: str = "cpu"
    backend_engine: str = "pytorch"
    ready: bool = False
    error: str = ""


class DeepFaceAnalyzer:
    """Runs DeepFace Age, Gender, MiniFASNet anti-spoofing, and embeddings cleanly on PyTorch/CUDA."""

    def __init__(
        self,
        config: DeepFaceConfig | None = None,
        profile_store: SubjectProfileStore | None = None,
        predictor_override: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> None:
        self.cfg = config or DeepFaceConfig()
        self.profile_store = profile_store
        self._predictor_override = predictor_override

        self._deepface = None
        self._modeling = None
        self._backend_engine = "pytorch"
        self._device_label = "cpu"
        self._spoof_model = None

        self._age_hist: Deque[float] = deque(maxlen=7)
        self._gender_ema: Optional[Dict[str, float]] = None
        self._last_age: Optional[float] = None
        self._last_gender: Optional[str] = None
        self._last_gender_conf: float = 0.0
        self._last_gender_scores: Dict[str, float] = {}
        self._last_is_real: Optional[bool] = None
        self._last_spoof_score: Optional[float] = None
        self._last_embedding: Optional[Tuple[float, ...]] = None
        self._last_emb_thumb: Optional[np.ndarray] = None
        self.embedding_cache_hits: int = 0
        self._last_profile_id: Optional[str] = None
        self._last_profile_dist: Optional[float] = None

    def _init_backend(self) -> None:
        if self._predictor_override is not None or self._deepface is not None:
            return
        import torch

        use_cuda = (self.cfg.device == "cuda") or (self.cfg.device == "auto" and torch.cuda.is_available())
        self._device_label = "cuda:0" if use_cuda else "cpu"
        os.environ.setdefault("DEEPFACE_BACKEND_ENGINE", "pytorch")

        from deepface import DeepFace
        from deepface.commons import backend_utils
        from deepface.modules import modeling

        self._deepface = DeepFace
        self._modeling = modeling
        try:
            self._backend_engine = backend_utils.get_backend_engine()
        except Exception:
            self._backend_engine = "pytorch"

    def evaluate(
        self,
        frame_bgr: np.ndarray,
        landmarks_xy: np.ndarray | None = None,
        bbox_xywh: Tuple[int, int, int, int] | None = None,
        timestamp_s: float = 0.0,
        need_age_gender: bool = True,
        need_antispoof: bool = True,
        need_embedding: bool = True,
    ) -> DeepFaceAnalysisResult:
        """Analyze aligned face crop + full frame for Age, Gender, MiniFASNet, & Embedding."""
        if not self.cfg.enabled:
            return DeepFaceAnalysisResult(timestamp=timestamp_s, ready=False)

        crop_bgr, _, padded_box = extract_aligned_face_crop(
            frame_bgr=frame_bgr,
            landmarks_xy=landmarks_xy,
            bbox_xywh=bbox_xywh,
            expand_percentage=self.cfg.expand_percentage,
            target_size=None,
        )
        raw_box = bbox_xywh if bbox_xywh is not None else padded_box
        bx, by, bw, bh = raw_box
        if bw < 20 or bh < 20 or crop_bgr.size == 0:
            return DeepFaceAnalysisResult(
                timestamp=timestamp_s,
                age=self._last_age,
                gender=self._last_gender,
                gender_confidence=self._last_gender_conf,
                gender_scores=dict(self._last_gender_scores),
                antispoof_is_real=self._last_is_real,
                antispoof_score=self._last_spoof_score,
                embedding=self._last_embedding,
                matched_profile_id=self._last_profile_id,
                profile_distance=self._last_profile_dist,
                device=self._device_label,
                backend_engine=self._backend_engine,
                ready=False,
                error="face_crop_too_small",
            )

        # Lipschitz embedding cache (Proposition 7.3): reuse embedding if aligned crop delta <= delta_e
        thumb = cv2.resize(crop_bgr, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        run_embedding = bool(need_embedding and self.cfg.enable_recognition)
        if (
            run_embedding
            and self._last_embedding is not None
            and self._last_emb_thumb is not None
            and self.cfg.embedding_cache_delta_e > 0.0
        ):
            rms_delta = float(np.sqrt(np.mean((thumb - self._last_emb_thumb) ** 2)))
            if rms_delta <= self.cfg.embedding_cache_delta_e:
                run_embedding = False
                self.embedding_cache_hits += 1

        err_notes: list[str] = []
        raw_out: Optional[Dict[str, Any]] = None
        if self._predictor_override is not None:
            try:
                raw_out = self._predictor_override(
                    crop_bgr=crop_bgr,
                    frame_bgr=frame_bgr,
                    bbox_xywh=raw_box,
                    need_age_gender=need_age_gender and self.cfg.enable_age_gender,
                    need_antispoof=need_antispoof and self.cfg.enable_antispoof,
                    need_embedding=run_embedding,
                )
                self._device_label = str(raw_out.get("device", self._device_label))
            except Exception as exc:
                err_notes.append(f"override: {exc}")
                raw_out = {}
        else:
            try:
                self._init_backend()
            except Exception as exc:
                return DeepFaceAnalysisResult(
                    timestamp=timestamp_s,
                    age=self._last_age,
                    gender=self._last_gender,
                    gender_confidence=self._last_gender_conf,
                    gender_scores=dict(self._last_gender_scores),
                    antispoof_is_real=self._last_is_real,
                    antispoof_score=self._last_spoof_score,
                    embedding=self._last_embedding,
                    matched_profile_id=self._last_profile_id,
                    profile_distance=self._last_profile_dist,
                    device=self._device_label,
                    backend_engine=self._backend_engine,
                    ready=False,
                    error=str(exc),
                )
            raw_out = self._run_deepface_models(
                crop_bgr=crop_bgr,
                frame_bgr=frame_bgr,
                raw_box=raw_box,
                need_age_gender=need_age_gender and self.cfg.enable_age_gender,
                need_antispoof=need_antispoof and self.cfg.enable_antispoof,
                need_embedding=run_embedding,
                err_notes=err_notes,
            )

        # Temporal stabilization for Age & Gender so live HUD stays smooth
        if raw_out is not None:
            if "age" in raw_out and raw_out["age"] is not None:
                self._age_hist.append(float(raw_out["age"]))
                self._last_age = round(float(np.median(list(self._age_hist))), 1)

            if "gender_scores" in raw_out and raw_out["gender_scores"]:
                raw_scores = {
                    str(k): float(v)
                    for k, v in raw_out["gender_scores"].items()
                }
                total = sum(max(0.0, v) for v in raw_scores.values())
                if total > 1e-6:
                    norm_scores = {k: max(0.0, v) / total for k, v in raw_scores.items()}
                    if self._gender_ema is None or set(self._gender_ema.keys()) != set(norm_scores.keys()):
                        self._gender_ema = norm_scores
                    else:
                        self._gender_ema = {
                            k: 0.65 * self._gender_ema[k] + 0.35 * norm_scores[k]
                            for k in norm_scores
                        }
                    dom_g = max(self._gender_ema, key=lambda k: self._gender_ema[k])
                    self._last_gender = dom_g
                    self._last_gender_conf = float(self._gender_ema[dom_g])
                    self._last_gender_scores = dict(self._gender_ema)
            elif "gender" in raw_out and raw_out["gender"] is not None:
                self._last_gender = str(raw_out["gender"])
                self._last_gender_conf = float(raw_out.get("gender_confidence", 0.9))

            if "antispoof_is_real" in raw_out and raw_out["antispoof_is_real"] is not None:
                self._last_is_real = bool(raw_out["antispoof_is_real"])
                self._last_spoof_score = (
                    float(raw_out["antispoof_score"])
                    if raw_out.get("antispoof_score") is not None
                    else None
                )

            if "embedding" in raw_out and raw_out["embedding"] is not None:
                emb = tuple(float(v) for v in raw_out["embedding"])
                self._last_embedding = emb
                self._last_emb_thumb = thumb
                if self.profile_store is not None:
                    matched, dist = self.profile_store.match(
                        emb,
                        threshold=self.cfg.recognition_threshold,
                        model_name=self.cfg.recognition_model,
                    )
                    self._last_profile_id = matched.profile_id if matched is not None else None
                    self._last_profile_dist = dist

        ready = (
            self._last_age is not None
            or self._last_gender is not None
            or self._last_is_real is not None
            or self._last_embedding is not None
        )
        return DeepFaceAnalysisResult(
            timestamp=timestamp_s,
            age=self._last_age,
            gender=self._last_gender,
            gender_confidence=self._last_gender_conf,
            gender_scores=dict(self._last_gender_scores),
            antispoof_is_real=self._last_is_real,
            antispoof_score=self._last_spoof_score,
            embedding=self._last_embedding,
            matched_profile_id=self._last_profile_id,
            profile_distance=self._last_profile_dist,
            device=self._device_label,
            backend_engine=self._backend_engine,
            ready=ready,
            error="; ".join(err_notes),
        )

    def _run_deepface_models(
        self,
        crop_bgr: np.ndarray,
        frame_bgr: np.ndarray,
        raw_box: Tuple[int, int, int, int],
        need_age_gender: bool,
        need_antispoof: bool,
        need_embedding: bool,
        err_notes: list[str],
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        assert self._deepface is not None and self._modeling is not None

        # 1. Multi-scale MiniFASNet liveness (uses 2.7x & 4.0x context on full frame)
        if need_antispoof:
            try:
                if self._spoof_model is None:
                    self._spoof_model = self._modeling.build_model(task="spoofing", model_name="Fasnet")
                is_real, score = self._spoof_model.analyze(img=frame_bgr, facial_area=raw_box)
                out["antispoof_is_real"] = bool(is_real)
                out["antispoof_score"] = float(score)
            except Exception as exc:
                err_notes.append(f"antispoof: {exc}")

        # 2. Age + Gender on eye-aligned crop (detector_backend="skip" avoids double detection)
        if need_age_gender:
            try:
                res = self._deepface.analyze(
                    img_path=crop_bgr,
                    actions=("age", "gender"),
                    enforce_detection=False,
                    detector_backend="skip",
                    align=False,
                    silent=True,
                )
                first = res[0] if isinstance(res, list) and res else res
                if isinstance(first, dict):
                    if "age" in first:
                        out["age"] = float(first["age"])
                    if "gender" in first and isinstance(first["gender"], dict):
                        out["gender_scores"] = dict(first["gender"])
                    elif "dominant_gender" in first:
                        out["gender"] = str(first["dominant_gender"])
            except Exception as exc:
                err_notes.append(f"age_gender: {exc}")

        # 3. Identity embedding for persistent SubjectBaseline auto-loading (zero photos)
        if need_embedding:
            try:
                rep = self._deepface.represent(
                    img_path=crop_bgr,
                    model_name=self.cfg.recognition_model,
                    enforce_detection=False,
                    detector_backend="skip",
                    align=False,
                    l2_normalize=True,
                )
                first = rep[0] if isinstance(rep, list) and rep else rep
                if isinstance(first, dict) and "embedding" in first:
                    out["embedding"] = [float(x) for x in first["embedding"]]
            except Exception as exc:
                err_notes.append(f"embedding: {exc}")

        return out


class AsyncDeepFaceMonitor:
    """Non-blocking background worker running DeepFace inference on its own cadence."""

    def __init__(
        self,
        analyzer: DeepFaceAnalyzer | None = None,
        config: DeepFaceConfig | None = None,
        profile_store: SubjectProfileStore | None = None,
    ) -> None:
        self.cfg = config or (analyzer.cfg if analyzer is not None else DeepFaceConfig())
        self.analyzer = analyzer or DeepFaceAnalyzer(self.cfg, profile_store=profile_store)
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop_flag = threading.Event()
        self._pending: Optional[Tuple[float, np.ndarray, Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]] = None
        self._latest: Optional[DeepFaceAnalysisResult] = None
        self._last_demog_t: float = -1e9
        self._last_spoof_t: float = -1e9
        self._last_rec_t: float = -1e9
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if not self.cfg.enabled:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._worker_loop, name="deepface-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_flag.set()
        self._wakeup.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def submit_frame(
        self,
        timestamp_s: float,
        frame_rgb: np.ndarray,
        landmarks_xy: np.ndarray | None = None,
        bbox_xywh: Tuple[int, int, int, int] | None = None,
    ) -> None:
        """Schedule latest frame for background inference without blocking the 30 fps loop."""
        if not self.cfg.enabled or bbox_xywh is None:
            return
        due_demog = self.cfg.enable_age_gender and (timestamp_s - self._last_demog_t) >= self.cfg.demography_interval_s
        due_spoof = self.cfg.enable_antispoof and (timestamp_s - self._last_spoof_t) >= self.cfg.antispoof_interval_s
        due_rec = self.cfg.enable_recognition and (timestamp_s - self._last_rec_t) >= self.cfg.recognition_interval_s
        if not (due_demog or due_spoof or due_rec):
            return

        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        lm_copy = landmarks_xy.copy() if landmarks_xy is not None else None
        with self._lock:
            self._pending = (timestamp_s, frame_bgr, lm_copy, bbox_xywh)
        self._wakeup.set()

    def latest(self) -> Optional[DeepFaceAnalysisResult]:
        with self._lock:
            return self._latest

    def _worker_loop(self) -> None:
        while not self._stop_flag.is_set():
            self._wakeup.wait(timeout=0.4)
            self._wakeup.clear()
            if self._stop_flag.is_set():
                break

            with self._lock:
                item = self._pending
                self._pending = None
            if item is None:
                continue

            ts, frame_bgr, lm_xy, bbox = item
            need_demog = self.cfg.enable_age_gender and (ts - self._last_demog_t) >= self.cfg.demography_interval_s
            need_spoof = self.cfg.enable_antispoof and (ts - self._last_spoof_t) >= self.cfg.antispoof_interval_s
            need_rec = self.cfg.enable_recognition and (ts - self._last_rec_t) >= self.cfg.recognition_interval_s
            if not (need_demog or need_spoof or need_rec):
                continue

            if need_demog:
                self._last_demog_t = ts
            if need_spoof:
                self._last_spoof_t = ts
            if need_rec:
                self._last_rec_t = ts

            res = self.analyzer.evaluate(
                frame_bgr=frame_bgr,
                landmarks_xy=lm_xy,
                bbox_xywh=bbox,
                timestamp_s=ts,
                need_age_gender=need_demog,
                need_antispoof=need_spoof,
                need_embedding=need_rec,
            )
            with self._lock:
                self._latest = res
