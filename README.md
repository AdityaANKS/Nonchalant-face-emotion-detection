# Nonchalant Face Emotion Detection & rPPG Multimodal Affective Analysis

A three-part engineering and research framework for reading **subtle, low-intensity ("nonchalant") facial dynamics** alongside **non-contact camera pulse/HRV (rPPG)**—designed specifically to overcome the lack of large "nonchalant face" emotion datasets.

---

## Why Traditional Emotion Models Fail on Nonchalant Faces

1. **Dataset bias:** Standard FER datasets focus on exaggerated macro-expressions that rarely appear in natural calm/composed interactions.
2. **Absolute thresholds break across individuals:** Resting brow position, eyelid aperture, and resting heart rate (e.g., 58 vs. 88 BPM) differ by person.
3. **Timescale mismatch:** Micro-expressions last `< 200–500 ms`, while reliable rPPG HR/HRV requires a `5–30 s` window.

### How This Repository Solves It (All 3 Paths)

- **Path 1 — Real-Time Trimodal Prototype (`live_monitor.py`):**
  - **rPPG (`src/nonchalant_affect/rppg/`):** Forehead + lower-cheek ROIs positioned below eyeglass rims (with YCrCb skin filtering, glare/occlusion rejection, and jump gating), `YCgCo` (`Cg` + zero-phase Butterworth `[0.72–3.00 Hz]` + FFT-iFFT reconstruction), `POS` & `CHROM` chrominance projections, sub-58 BPM sway guard, smoothed HR tracking with brief low-SNR hold, and IBI/HRV extraction (`RMSSD`, `SDNN`, `pNN50`, `LF/HF`).
  - **Subtle & Macro Facial Kinematics (`src/nonchalant_affect/face/`):** MediaPipe 478 landmarks + 52 ARKit blendshapes mapped to 17 FACS Action Units (`AU1`, `AU2`, `AU4`, `AU6`, `AU7`, `AU12`, `AU14`, `AU15`, `AU23`, `AU24`, `AU45`, etc.), **One-Euro temporal smoothing**, per-eye resting blink baselines (supports one closed/squinted eye), resting asymmetry & gaze offset subtraction (supports natural facial asymmetry / misaligned eyes), exaggerated-pose recognition, and optional temporal motion magnification (`0.8–6.0 Hz`).
  - **Lip-Gated Subtle Vocal Micro-Acoustics (`src/nonchalant_affect/audio/`):** Live microphone streaming via `sounddevice` with a **live Mic Level HUD meter**, adaptive noise floor, and **audio-visual lip-motion gating** (`YOU SPEAKING` when lips move vs. `SURROUND NOISE (ignored)` when background voices occur while your lips are still), extracting $F_0$ pitch + speaker-relative semitone shift, cycle-to-cycle **jitter & shimmer**, **Harmonics-to-Noise Ratio (HNR)**, and **micro-pause ratio** while prioritizing the forehead ROI during speech.
  - **Per-Subject Calibration + Trimodal Fusion (`src/nonchalant_affect/fusion/`):** Learns each person's resting neutral face & pulse (`20s`) plus automatic lazy speech-baseline calibration, fusing instant subtle AU $z$-scores, rolling `ΔHR`/HRV drops, and vocal micro-tension into **Arousal**, **Valence Tendency**, **Cognitive Load**, **Vocal Tension**, **Suppression / Concealed Arousal Mismatch**, **Occlusion**, and **Exaggerated Expressions** (`--no-audio` disables mic if desired).
- **Path 2 — Self-Supervised + Cross-Modal Training (`src/nonchalant_affect/training/`):**
  - Pretrains a Temporal Conv + Transformer encoder (`FacialMicroSSLModel`) using masked span reconstruction + InfoNCE contrastive learning on **unlabeled** videos, then fine-tunes a cross-modal attention network (`NonchalantMultimodalNet`) on labeled subtle/physiological datasets (`CAS(ME)^3`, `DISFA`, `MAHNOB-HCI`, `DDPM`, `UBFC-Phys`, or custom sessions).
- **Path 3 — Controlled Data Collection & Sync (`apps/collect_session.py`):**
  - Guided 6-phase protocol recorder (neutral baseline, cognitive load, concealed emotion, truth/deception mock interview, recovery) with frame timestamps, phase markers, and optional external smartwatch/oximeter HR CSV alignment.

---

## Quick Start

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 1. Run Live Webcam / Video Monitor (Path 1)

```powershell
# Live webcam with 20s neutral baseline calibration & lightweight telemetry archiving
python -m nonchalant_affect monitor --source 0 --calibration-sec 20

# Lock webcam exposure + run trained GPU neural fusion model + motion magnification
python -m nonchalant_affect monitor --source 0 --lock-exposure --fusion-ckpt models\fusion.pt --magnify
```

Controls inside the monitor window: `q` to quit & save summary, `r` to recalibrate baseline, `m` to insert a manual event marker.

Every run automatically saves lightweight numeric logs (unless `--no-save-session` is passed)—**no photos/JPEGs are saved** to keep disk usage tiny:
- `events.csv`: timestamped baseline, expression/state changes, and manual `m` markers linked to all readings (`hr_bpm`, HRV, vocal pitch/jitter, tongue activity, 17 raw AUs & 17 AU $z$-scores)
- `telemetry.csv`: compact 5 Hz numerical log for ML sequence training
- `summary.json` & `summary.txt`: deterministic (zero-AI) statistical summary and event timeline

### 2. Run Self-Supervised + Multimodal Training Demo (Path 2)

```powershell
python -m nonchalant_affect synth-demo --work-dir data\synth_demo
```

Or run on your own unlabeled/labeled manifests:

```powershell
python -m nonchalant_affect pretrain-ssl --manifest data\unlabeled_manifest.jsonl --out models\ssl_encoder.pt
python -m nonchalant_affect train-fusion --manifest data\labeled_manifest.jsonl --ssl-ckpt models\ssl_encoder.pt --out models\fusion.pt
```

### 3. Collect Synchronized Nonchalant Affect Data (Path 3)

```powershell
python -m nonchalant_affect collect --subject-id subj_01 --fps 30
python -m nonchalant_affect extract-session --session-dir data\sessions\subj_01_... --output-dir data\processed
```

---

## Guides & References

- [Datasets & Self-Supervised Learning Guide](docs/DATASETS_AND_SSL_GUIDE.md)
- [Controlled Data Collection & Calibration Protocol](docs/DATA_COLLECTION_PROTOCOL.md)
- rPPG references cited by the project:
  - Sahin et al., *"Non-Contact Heart Rate Monitoring from Face Video Utilizing Color Intensity"*, JMIS 2021 (`DOI: 10.33851/JMIS.2021.8.1.1`)
  - Park & Hong, *"Robust Pulse Rate Measurements from Facial Videos in Diverse Environments"*, Sensors 2022 (`PMC9735565`)
