# Nonchalant Face Emotion Detection & rPPG Multimodal Affective Analysis

A multimodal engineering and research framework for detecting **subtle, low-intensity ("nonchalant") facial dynamics**, **non-contact camera pulse/HRV (rPPG)**, **lip-gated vocal micro-acoustics**, **drowsiness/fatigue**, and optional **`jaredpalmer/kev` System One decisions**—built specifically to work even when someone keeps a composed ("poker") face.

> **Research & Non-Diagnostic Note:** All rPPG, facial AU, vocal, and Kev outputs are probabilistic physiological/behavioral research indicators calibrated relative to each person's baseline—not clinical diagnoses or lie-detector proof.

---

## Why Traditional Emotion Models Fail on Nonchalant Faces

1. **Dataset bias:** Standard FER datasets train on exaggerated macro-expressions (wide grins, scowls, dropped jaws) that rarely appear in calm or composed conversations.
2. **Absolute thresholds break across individuals:** Resting brow height, eyelid openness, natural facial asymmetry, and resting heart rate (e.g., 58 vs. 88 BPM) vary widely from person to person.
3. **Timescale mismatch:** Micro-expressions and blink bursts happen in `< 200–500 ms`, while reliable camera rPPG heart rate and HRV require a `5–30 s` window.

---

## Core Architecture (All 3 Paths + Kev System One)

### Path 1 — Real-Time Trimodal Prototype (`src/nonchalant_affect/apps/live_monitor.py`)

- **Contactless rPPG Pulse & HRV (`src/nonchalant_affect/rppg/`):**
  - Uses forehead and lower-cheek ROIs placed below eyeglass rims, with YCrCb skin filtering, highlight/lens glare detection, hand/occlusion rejection, and inter-frame jump gating.
  - Combines `YCgCo` (`Cg` + zero-phase Butterworth `[0.72–3.00 Hz]` + FFT–iFFT reconstruction), `POS`, and `CHROM` chrominance projections (`--method hybrid|pos|ycgco_cg|chrom`), with a low-frequency sway guard, smoothed HR tracking, brief low-SNR hold, and IBI/HRV extraction (`RMSSD`, `SDNN`, `pNN50`, `LF/HF`).
  - Suppresses rPPG updates only during strong common-mode screen/lamp flicker rather than mislabeling a normal camera feed as a spoof.
- **Subtle, Macro & Sleepiness Facial Kinematics (`src/nonchalant_affect/face/`):**
  - Extracts MediaPipe 478 facial landmarks + 52 ARKit blendshapes mapped to 17 FACS Action Units (`AU1`, `AU2`, `AU4`, `AU6`, `AU7`, `AU12`, `AU14`, `AU15`, `AU23`, `AU24`, `AU45`, etc.; automatically downloads `models/face_landmarker.task` on first run if missing).
  - Applies **One-Euro temporal smoothing**, per-eye resting blink baselines (works even if one eye remains closed or squinted), resting facial asymmetry and gaze offset subtraction (tolerant of misaligned eyes), oral/tongue protrusion checks, exaggerated macro-pose classification, and optional temporal motion magnification (`0.8–6.0 Hz`, `--magnify`).
  - Tracks **sleepiness & fatigue** continuously via `PERCLOS`, slow blink duration (`avg_blink_duration_ms`), prolonged eye closure, and yawning (`Drowsy / Very Sleepy`, `Tired / Mild Sleepiness`).
- **Lip-Gated Vocal Micro-Acoustics (`src/nonchalant_affect/audio/`):**
  - Optional live microphone stream (`sounddevice`, disable anytime with `--no-audio`) with an adaptive noise floor, live HUD Mic Level meter, and **audio-visual lip-motion gating** (`self_speech` when your lips move vs. `surround_voice` ignored when background voices occur while your lips are still).
  - Extracts $F_0$ pitch + speaker-relative semitone shift, cycle-to-cycle **jitter & shimmer**, **Harmonics-to-Noise Ratio (HNR)**, and **micro-pause ratio**, while prioritizing forehead rPPG ROIs during speech.
- **Per-Subject Calibration + Trimodal Fusion (`src/nonchalant_affect/fusion/`):**
  - Learns each user's neutral facial/pulse baseline (`20 s` default, recalibrate anytime with `r`) plus lazy speech-baseline calibration.
  - Fuses subtle AU $z$-scores, rolling `ΔHR` / HRV shifts, ocular sleepiness metrics, and vocal micro-tension into **Arousal**, **Valence Tendency**, **Cognitive Load**, **Sleepiness**, **Vocal Tension**, and **Suppression / Concealed Arousal Mismatch** (`Calm / Baseline Neutral`, `Engaged / Positive (Subtle)`, `Focused / High Cognitive Load`, `Masked Smile / Elevated Tension`, `Suppressed Arousal / Concealed Tension`, `Concealed Tension (Face+Pulse+Voice)`, `Tired / Mild Sleepiness`, `Drowsy / Very Sleepy`, plus occlusion and exaggerated poses).
- **Optional `jaredpalmer/kev` System One Decisions (`src/nonchalant_affect/decision/`):**
  - Non-blocking background client (`AsyncKevMonitor` + `KevDecisionClient`) over stdlib `urllib.request` talking to `POST /v1/systemone` (`kev.serve` or compatible APIs) with single-slot state coalescing so the 30 FPS camera loop never drops frames.
  - Evaluates `DEFAULT_AFFECT_QUESTIONS` over `5 s` live windows or post-session summaries:
    - `noul` (`0..1`): `concealed_tension`, `needs_break_fatigue`, `vocal_stress_mismatch`, `signal_trustworthy`
    - `choice`: `affect_state` (`calm_neutral`, `focused_cognitive_load`, `suppressed_stress`, `drowsy_fatigued`, `subtle_positive`) + class probabilities
    - `score`: `strain_level` (`minimal`, `mild`, `moderate`, `high`)
- **Zero-Photo Lightweight Session Archiving (`src/nonchalant_affect/apps/session_archive.py`):**
  - Saves compact numeric logs and deterministic (non-AI) statistical summaries without writing JPEG/PNG photos.

### Path 2 — Self-Supervised + Cross-Modal Training (`src/nonchalant_affect/training/`)

- Pretrains a Temporal Conv + Transformer encoder (`FacialMicroSSLModel`) using masked span reconstruction + InfoNCE contrastive learning on **unlabeled** videos (`pretrain-ssl`), then fine-tunes a cross-modal attention network (`NonchalantMultimodalNet`) on labeled subtle/physiological datasets (`CAS(ME)^3`, `DISFA`, `MAHNOB-HCI`, `DDPM`, `UBFC-Phys`, or custom sessions via `train-fusion`).
- Supports loading trained `.pt` fusion checkpoints during live monitoring via `--fusion-ckpt` (automatically uses CUDA GPU when available, or CPU fallback).

### Path 3 — Controlled Data Collection & Sync (`src/nonchalant_affect/apps/collect_session.py`)

- Guided 6-phase protocol recorder (neutral baseline, cognitive load, concealed emotion, truth/deception mock interview, recovery) with frame timestamps, optional `audio.wav` recording, phase markers, and optional external smartwatch/oximeter HR CSV alignment (`extract-session`).

---

## Installation & Setup

Requires **Python 3.11 or 3.12** (`>=3.11,<3.13`).

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install package + test dependencies
pip install -e ".[dev]"

# 3. Optional: install sounddevice for live microphone vocal analysis
pip install sounddevice
```

To enable `--kev` / `kev-decide` locally, run `jaredpalmer/kev` (`kev.serve`) in a **separate** environment/terminal (for example with `uv`):

```powershell
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-0.8b --port 8009
```

See [docs/KEV_DECISION_GUIDE.md](docs/KEV_DECISION_GUIDE.md) for local GPU sizing (`kev-0.8b` vs. `kev-4b`) and hosted API configuration.

---

## Quick Start & CLI Commands

### 1. Live Webcam or Video Monitor (`monitor`)

```powershell
# Webcam monitor with 20s resting calibration & automatic zero-photo session logs
python -m nonchalant_affect monitor --source 0 --calibration-sec 20

# Lock camera exposure + run trained fusion checkpoint + motion magnification
python -m nonchalant_affect monitor --source 0 --lock-exposure --fusion-ckpt models\fusion.pt --magnify

# Enable live non-blocking Kev System One decisions alongside rPPG + facial + vocal cues
python -m nonchalant_affect monitor --source 0 --kev --kev-url http://127.0.0.1:8009 --kev-interval 5.0

# Run headless on a pre-recorded video without mic audio and export JSONL
python -m nonchalant_affect monitor --source sample.mp4 --headless --no-audio --export-jsonl telemetry.jsonl
```

**Monitor window keys:** `q` = quit & write summary, `r` = recalibrate resting baseline, `m` = drop manual event marker.

### 2. Post-Session Summaries & Kev Decisions (`summarize-session`, `kev-decide`)

```powershell
# Generate / print deterministic (zero-AI) session summary from saved logs
python -m nonchalant_affect summarize-session --session-dir data\live_sessions\<session_dir>

# Query running Kev /v1/systemone endpoint from a saved session and save kev_decisions.json
python -m nonchalant_affect kev-decide --session-dir data\live_sessions\<session_dir> --save

# Inspect the exact /v1/systemone JSON payload without making an HTTP call
python -m nonchalant_affect kev-decide --state-text "HR_delta_bpm=+9.5, suppression=0.72" --print-payload
```

### 3. Self-Supervised + Multimodal Training (`synth-demo`, `pretrain-ssl`, `train-fusion`)

```powershell
# End-to-end synthetic dataset + SSL pretraining + fusion training sanity run
python -m nonchalant_affect synth-demo --work-dir data\synth_demo

# Train on your own manifests
python -m nonchalant_affect pretrain-ssl --manifest data\unlabeled_manifest.jsonl --out models\ssl_encoder.pt
python -m nonchalant_affect train-fusion --manifest data\labeled_manifest.jsonl --ssl-ckpt models\ssl_encoder.pt --out models\fusion.pt
```

### 4. Controlled Data Collection (`collect`, `extract-session`)

```powershell
python -m nonchalant_affect collect --subject-id subj_01 --fps 30
python -m nonchalant_affect extract-session --session-dir data\sessions\subj_01_... --output-dir data\processed
```

---

## Saved Session Artifacts (Zero-Photo Policy)

Every `monitor` run writes lightweight structured logs to `data/live_sessions/<timestamp>/` (unless `--no-save-session` is set) and **never saves JPEG or PNG photos**:

- `telemetry.csv`: compact ~5 Hz numeric log (raw + `z`-scored AUs, HR/HRV, SNR, PERCLOS, yawn/blink/tongue metrics, vocal metrics, state label, and optional `kev_state`, `kev_concealed_tension`, `kev_needs_break`).
- `events.csv`: baseline calibration, expression/state changes, manual `m` markers, and session boundaries.
- `summary.json` & `summary.txt`: deterministic statistical breakdown and timeline.
- `kev_summary.json` / `kev_decisions.json`: saved when `--kev` exits cleanly after a final check or when `kev-decide --save` is run.

---

## Project Layout & Tests

```text
src/nonchalant_affect/
  apps/       # live_monitor.py, session_archive.py, collect_session.py, cli.py
  audio/      # live mic capture, lip-gated speech filter, F0/jitter/shimmer/HNR
  decision/   # jaredpalmer/kev System One client, formatters, AsyncKevMonitor
  face/       # MediaPipe FaceLandmarker, One-Euro AU dynamics, motion magnification
  fusion/     # per-subject baseline calibration & trimodal affect inference
  rppg/       # ROIs, glare/occlusion checks, YCgCo/POS/CHROM/hybrid pulse & HRV
  training/   # SSL masked+contrastive pretraining & multimodal attention fusion
tests/        # unit & integration tests (31 tests across audio, face, rPPG, fusion, kev, archive, SSL)
docs/         # protocol, dataset/SSL, and Kev System One guides
```

Run the test suite:

```powershell
pytest -v
```

---

## Guides & References

- [Kev / System One Decision Engine Guide](docs/KEV_DECISION_GUIDE.md)
- [Datasets & Self-Supervised Learning Guide](docs/DATASETS_AND_SSL_GUIDE.md)
- [Controlled Data Collection & Calibration Protocol](docs/DATA_COLLECTION_PROTOCOL.md)
- rPPG references cited by the project:
  - Sahin et al., *"Non-Contact Heart Rate Monitoring from Face Video Utilizing Color Intensity"*, JMIS 2021 (`DOI: 10.33851/JMIS.2021.8.1.1`)
  - Park & Hong, *"Robust Pulse Rate Measurements from Facial Videos in Diverse Environments"*, Sensors 2022 (`PMC9735565`)
