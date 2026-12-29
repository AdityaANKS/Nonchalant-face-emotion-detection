"""Offline validation with a known synthetic pulse or timestamped video references."""
from contextlib import ExitStack
import csv
import math
from pathlib import Path
from time import perf_counter, process_time

import cv2
import numpy as np
import psutil

from nonchalant_affect.apps.insights import guidance
from nonchalant_affect.apps.live_monitor import AffectPipelineSession, FacialDetector, FaceObservation
from nonchalant_affect.apps.performance import Governor


def compare(samples, reference, tolerance=0.25):
    """One-to-one nearest video frame, no interpolation of missing measurements."""
    times = np.array([row[0] for row in samples])
    errors = {"bpm": [], "rmssd_ms": []}
    counts = dict.fromkeys(errors, 0)
    last_index = -1
    last_t = -1
    for row in reference:
        t = float(row["timestamp_s"])
        if not math.isfinite(t) or t < 0 or t <= last_t:
            raise ValueError("Reference times must be finite, nonnegative and increasing")
        last_t = t
        j = int(np.searchsorted(times, t))
        candidates = [i for i in (j-1, j) if last_index < i < len(times)]
        idx = min(candidates, key=lambda i: abs(times[i]-t), default=None)
        if idx is not None and abs(times[idx] - t) > tolerance:
            idx = None
        if idx is not None:
            last_index = idx
        for k, key in enumerate(errors, start=1):
            if row.get(key) in ("", None):
                continue
            expected = float(row[key])
            if not math.isfinite(expected) or expected < 0 or (key == "bpm" and expected == 0):
                raise ValueError("Invalid reference measurement")
            counts[key] += 1
            if idx is not None and samples[idx][k] is not None:
                errors[key].append(float(samples[idx][k]) - expected)
    if not any(counts.values()):
        raise ValueError("Expected timestamp_s and bpm or rmssd_ms measurements")
    return {key: {
        "reference_count": counts[key], "matched": len(e),
        "coverage": len(e) / counts[key],
        "mae": float(np.mean(np.abs(e))) if e else None,
        "rmse": float(np.sqrt(np.mean(np.square(e)))) if e else None,
        "bias": float(np.mean(e)) if e else None,
    } for key, e in errors.items() if counts[key]}


def synthetic(t):
    frame = np.full((160, 200, 3), 70, dtype=np.uint8)
    pulse = math.sin(2 * math.pi * 1.2 * t)
    frame[15:145, 40:160] = np.rint([165 + pulse, 132 + 3 * pulse, 112 + pulse])
    return frame, FaceObservation(True, blendshapes={}, bbox_xywh=(40, 15, 120, 130))


def benchmark(seconds=35, preset="auto", video=None, reference=None):
    if seconds <= 0 or (reference and not video):
        raise ValueError("Use a positive duration and supply --video for reference comparisons")
    governor = Governor(preset)
    process = psutil.Process()
    peak = process.memory_info().rss
    samples, latency = [], []
    with ExitStack() as stack:
        fps = 30
        detector = None
        if video:
            if not Path(video).is_file():
                raise ValueError("Expected a local video file")
            cap = cv2.VideoCapture(str(video))
            stack.callback(cap.release)
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not 0 < fps < 1000:
                raise ValueError("Video must have a known constant frame rate")
            detector = stack.enter_context(FacialDetector(backend="mediapipe", auto_download=False))
        session = AffectPipelineSession(detector=detector)
        start, cpu = perf_counter(), process_time()
        for i in range(int(seconds * fps)):
            t = i / fps
            if video:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb, obs = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), None
            else:
                rgb, obs = synthetic(t)
            governor.apply(session)
            tick = perf_counter()
            step = session.step_frame(rgb, t, face_obs=obs)
            dt = perf_counter() - tick
            governor.observe(dt, t)
            latency.append(dt * 1000)
            good = guidance(step, rgb.shape[1], rgb[::12, ::12].mean())[0] == "Good"
            samples.append((t, step.estimate.hr_bpm if good else None,
                            step.estimate.rmssd_ms if good else None))
            if i % 15 == 0:
                peak = max(peak, process.memory_info().rss)
        elapsed = perf_counter() - start
        cpu_elapsed = process_time() - cpu
    if not samples:
        raise ValueError("No frames decoded")
    result = {
        "source": "video" if video else "synthetic 72 bpm, no detector",
        "preset": preset, "final_mode": governor.name, "frames": len(samples),
        "throughput_fps": len(samples) / elapsed, "elapsed_s": elapsed,
        "step_ms_p50": float(np.median(latency)), "step_ms_p95": float(np.percentile(latency, 95)),
        "cpu_core_equivalents": cpu_elapsed / elapsed, "sampled_peak_rss_mib": peak / 2**20,
        "pulse_availability": sum(v is not None for _, v, _ in samples) / len(samples),
    }
    if reference:
        with open(reference, encoding="utf-8-sig", newline="") as f:
            result["comparison"] = compare(samples, csv.DictReader(f))
    elif not video:
        result["comparison"] = compare(samples, ({"timestamp_s": t, "bpm": 72} for t in range(seconds)))
    return result
