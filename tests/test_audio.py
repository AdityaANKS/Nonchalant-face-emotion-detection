"""Tests for subtle vocal micro-acoustics (F0, jitter, shimmer, HNR, pauses) and WAV I/O."""

from pathlib import Path
import wave

import numpy as np

from nonchalant_affect.audio.capture import load_wav_mono
from nonchalant_affect.audio.features import SubtleVocalAnalyzer
from nonchalant_affect.config import AudioConfig


def _make_voiced_wave(
    sr: int = 16000,
    duration_s: float = 2.0,
    f0_hz: float = 140.0,
    jitter_amp: float = 0.0,
    pause_fraction: float = 0.0,
    seed: int = 9,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(sr * duration_s)
    t = np.arange(n) / sr
    # Slight F0 modulation simulating jitter across frames
    f0_inst = f0_hz + jitter_amp * rng.normal(0.0, 1.0, size=n)
    phase = 2.0 * np.pi * np.cumsum(np.clip(f0_inst, 60.0, 400.0)) / sr
    sig = 0.18 * (np.sin(phase) + 0.5 * np.sin(2.0 * phase) + 0.25 * np.sin(3.0 * phase))
    if pause_fraction > 0.0:
        sig[: int(n * pause_fraction)] = 0.0
    return sig.astype(np.float32)


def test_vocal_analyzer_recovers_f0_hnr_and_silence() -> None:
    cfg = AudioConfig(sample_rate=16000, window_seconds=2.0)
    analyzer = SubtleVocalAnalyzer(cfg)

    # Silence first
    analyzer.push_chunk(np.zeros(16000, dtype=np.float32), timestamp_s=1.0)
    silent = analyzer.analyze(timestamp_s=1.0)
    assert not silent.is_speech
    assert silent.pitch_hz is None

    # Clean voiced speech at 140 Hz
    calm_wave = _make_voiced_wave(f0_hz=140.0, duration_s=2.0)
    analyzer.push_chunk(calm_wave, timestamp_s=3.0)
    voiced = analyzer.analyze(timestamp_s=3.0)
    assert voiced.is_speech
    assert voiced.pitch_hz is not None
    assert abs(voiced.pitch_hz - 140.0) <= 5.0
    assert voiced.hnr_db is not None and voiced.hnr_db > 8.0


def test_vocal_analyzer_detects_pause_and_pitch_jitter() -> None:
    analyzer = SubtleVocalAnalyzer()
    tense_wave = _make_voiced_wave(
        f0_hz=185.0,
        jitter_amp=18.0,
        pause_fraction=0.45,
        duration_s=2.4,
    )
    analyzer.push_chunk(tense_wave, timestamp_s=2.4)
    metrics = analyzer.analyze(timestamp_s=2.4)
    assert metrics.is_speech
    assert metrics.pause_ratio >= 0.35
    assert metrics.jitter_pct is not None and metrics.jitter_pct > 0.2


def test_load_wav_mono_roundtrip(tmp_path: Path) -> None:
    wav_path = tmp_path / "sample.wav"
    sr = 16000
    wave_f = _make_voiced_wave(sr=sr, duration_s=0.5, f0_hz=150.0)
    pcm = np.clip(wave_f * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    loaded, out_sr = load_wav_mono(wav_path, target_sr=16000)
    assert out_sr == 16000
    assert len(loaded) == len(pcm)
    assert np.max(np.abs(loaded)) > 0.1


def test_audio_visual_gate_filters_surround_voice() -> None:
    analyzer = SubtleVocalAnalyzer(AudioConfig(sample_rate=16000, window_seconds=2.0))
    speech_wave = _make_voiced_wave(f0_hz=155.0, jitter_amp=12.0, duration_s=2.0)
    analyzer.push_chunk(speech_wave, timestamp_s=2.0)

    # Lips completely still while face is visible -> surround noise ignored
    surround = analyzer.analyze(timestamp_s=2.0, lip_motion=0.0, face_visible=True)
    assert surround.is_speech
    assert not surround.is_self_speech
    assert surround.audio_source_label == "surround_voice"
    assert surround.vocal_tension_score == 0.0
    assert surround.mic_level_norm > 0.2

    # Lips actively moving -> self speech attributed
    self_sp = analyzer.analyze(timestamp_s=2.2, lip_motion=0.05, face_visible=True)
    assert self_sp.is_self_speech
    assert self_sp.audio_source_label == "self_speech"
