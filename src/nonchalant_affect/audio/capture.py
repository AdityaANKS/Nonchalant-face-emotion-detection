"""Live microphone audio capture and WAV file I/O for subtle vocal analysis."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Optional, Tuple
import wave

import numpy as np
from scipy import signal as sp_signal

from nonchalant_affect.audio.features import SubtleVocalAnalyzer
from nonchalant_affect.config import AudioConfig


class MicrophoneStreamer:
    """Thread-safe non-blocking microphone stream feeding ``SubtleVocalAnalyzer``."""

    def __init__(
        self,
        analyzer: SubtleVocalAnalyzer | None = None,
        config: AudioConfig | None = None,
        device: int | str | None = None,
        record_wav_path: str | Path | None = None,
    ) -> None:
        self.cfg = config or (analyzer.cfg if analyzer is not None else AudioConfig())
        self.analyzer = analyzer or SubtleVocalAnalyzer(self.cfg)
        self.device = device
        self.record_wav_path = Path(record_wav_path) if record_wav_path else None

        self._stream = None
        self._wav_file: Optional[wave.Wave_write] = None
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self.active: bool = False
        self.device_name: str = "default"
        self.error: Optional[str] = None

    def start(self, t0: float | None = None) -> bool:
        """Start background microphone capture; returns False gracefully if unavailable."""
        self._t0 = time.monotonic() if t0 is None else float(t0)
        try:
            import sounddevice as sd
        except Exception as exc:
            self.error = f"sounddevice unavailable: {exc}"
            return False

        if self.record_wav_path is not None:
            self.record_wav_path.parent.mkdir(parents=True, exist_ok=True)
            wf = wave.open(str(self.record_wav_path), "wb")
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit PCM
            wf.setframerate(self.cfg.sample_rate)
            self._wav_file = wf

        blocksize = max(256, int(round(self.cfg.sample_rate * self.cfg.chunk_ms / 1000.0)))

        def _callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
            del frames, time_info, status
            mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
            now = time.monotonic() - self._t0
            with self._lock:
                self.analyzer.push_chunk(mono, timestamp_s=now)
                if self._wav_file is not None:
                    pcm16 = np.clip(mono * 32767.0, -32768, 32767).astype(np.int16)
                    self._wav_file.writeframes(pcm16.tobytes())

        try:
            self._stream = sd.InputStream(
                samplerate=self.cfg.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=blocksize,
                device=self.device,
                callback=_callback,
            )
            try:
                dev_idx = self.device if self.device is not None else sd.default.device[0]
                self.device_name = str(sd.query_devices(dev_idx)["name"])
            except Exception:
                self.device_name = str(self.device or "default")
            self._stream.start()
            self.active = True
            return True
        except Exception as exc:
            self.error = str(exc)
            self.stop()
            return False

    def analyze_latest(
        self,
        timestamp_s: float | None = None,
        lip_motion: float | None = None,
        face_visible: bool = True,
        lip_motion_threshold: float = 0.015,
    ):
        """Thread-safely compute latest VocalMetrics with optional audio-visual lip gate."""
        with self._lock:
            return self.analyzer.analyze(
                timestamp_s=timestamp_s,
                lip_motion=lip_motion,
                face_visible=face_visible,
                lip_motion_threshold=lip_motion_threshold,
            )

    def stop(self) -> None:
        """Stop microphone stream and close any open WAV file."""
        self.active = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        with self._lock:
            if self._wav_file is not None:
                try:
                    self._wav_file.close()
                except Exception:
                    pass
                self._wav_file = None

    def __enter__(self) -> "MicrophoneStreamer":
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()


def load_wav_mono(path: str | Path, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Load a PCM WAV file as float32 mono samples in ``[-1, 1]`` resampled to ``target_sr``."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    if sr != target_sr and len(data) > 0:
        n_out = max(1, int(round(len(data) * target_sr / sr)))
        data = sp_signal.resample(data, n_out).astype(np.float32)
        sr = target_sr

    return data, sr
