# Pro Engineering Architecture & Technical Reference

> Looking for the quick, beginner-friendly setup and single-command quick start? Head back to the main [README.md](../README.md).

This document details the mathematical signal processing, deep learning architectures, threading model, and calibration mechanics powering **Nonchalant Face Emotion Detection & rPPG Multimodal Affective Analysis**.

---

## 1. Core Research Problem & Architectural Thesis

Standard Facial Expression Recognition (FER) models (such as FER-2013 CNNs) fail on naturalistic, composed ("nonchalant") faces for three structural reasons:

1. **Macro-expression dataset bias:** Composed adults exhibit subtle muscle contractions (`< 0.15` blendshape amplitude) or micro-expressions (`< 200–500 ms`), whereas public FER datasets skew toward posed macro-expressions.
2. **Inter-subject baseline variance:** Resting brow furrow, eyelid aperture (including natural ptosis or asymmetrical eyes), facial symmetry, voice $F_0$ register, and resting heart rate (`~54–95 BPM`) vary substantially across individuals. Absolute thresholds cause systematic false positives.
3. **Cross-modal timescale mismatch:** Facial micro-twitches occur over `100–500 ms`, while camera remote photoplethysmography (rPPG) requires `5–11 s` for heart rate estimation and `10–20 s` for Heart Rate Variability (`RMSSD`, `SDNN`, `pNN50`, `LF/HF`).

**Solution:** Anchor all modalities to a **per-subject resting baseline (`SubjectBaseline`)**, isolate self-speech with **audio-visual lip-motion gating**, normalize facial geometry via **eye-line affine alignment**, run asynchronous PyTorch CUDA models (`Age`, `Gender`, `MiniFASNet`, `GhostFaceNet`) without blocking the 30 FPS video/rPPG thread, and optionally fuse everything with **self-supervised Conv1D/Cross-Attention networks** or **prefill-only System One (`jaredpalmer/kev`) reasoning**.

---

## 2. System Dataflow & Concurrency Model

```text
Webcam (BGR @ ~30fps) ──► FacialDetector (MediaPipe max_faces=3 / YuNet / RetinaFace / Haar)
   │                             │
   │                             ├──► Primary Subject Lock (_select_primary_index IoU + area)
   │                             ├──► Eye-Line Affine Alignment (alignment.py)
   │                             ├──► SubtleFacialTracker (17 AUs + One-Euro + PERCLOS + Tongue)
   │                             └──► ROI Extractor (Forehead + Lower Cheeks + Corner BG ref)
   │                                         │
   │                                         ▼
   │                             rPPG Engine (hybrid: YCgCo/POS/CHROM + [0.72–3.00 Hz] + IBI/HRV)
   │
   ├──► AsyncDeepFaceMonitor (daemon thread, single-slot frame overwrite, PyTorch CUDA)
   │         ├── MiniFASNetV2 + MiniFASNetV1SE (0.8s cadence, 2.7x & 4.0x frame crops)
   │         ├── AgeModel + GenderModel (4.0s cadence, rolling median / EMA stabilized)
   │         └── GhostFaceNet 512-d L2 Embedding (3.0s cadence) ──► SubjectProfileStore (JSON)
   │
   └──► MicrophoneStreamer (sounddevice @ 16 kHz) ──► SubtleVocalAnalyzer
             ├── Lip-motion gated VAD (self_speech vs surround_voice)
             └── F0 (norm autocorr), HNR (Boersma), Jitter, Shimmer, Pause, 13 MFCCs, ΔMFCC, Tilt(dB)
                       │
                       ▼
           MultimodalAffectFuser (Baseline Z-Scores + Arousal + Suppression + Probabilities)
                       │
                       ├──► Optional NonchalantMultimodalNet (PyTorch CUDA Path 2 NN)
                       ├──► Optional AsyncKevMonitor (POST /v1/systemone, 5s rolling text state)
                       └──► SessionArchiver (5Hz telemetry.csv + events.csv + summary.json/txt; NO JPEGs)
```

---

## 3. Signal-Processing & Modeling Subsystems

### 3.1 Contactless rPPG & HRV (`src/nonchalant_affect/rppg/`)
- **Eyewear-Resilient ROI Placement (`roi.py`):** Polygons are placed over the forehead (`FOREHEAD_INDICES`) and lower cheeks (`LEFT_CHEEK_INDICES`, `RIGHT_CHEEK_INDICES`) strictly below typical eyeglass rims, with YCrCb chrominance skin masking (`Y/Cr/Cb` thresholds), specular glare saturation filtering, hand/object occlusion detection, and inter-frame jump gating (`max_roi_jump_rgb=12.0`).
- **Dynamic Motion & Speech Weighting:** Cheek ROI weights attenuate automatically when `expression_activity` rises (`expression_gate_threshold=0.35`) or during `self_speech`, shifting perfusion trust toward the stiffer forehead ROI.
- **Multi-Algorithm Pulse Extraction (`signal.py`):** Resamples irregular frame timestamps onto a uniform `30 Hz` grid and supports `ycgco_cg`, `pos` (Plane-Orthogonal-to-Skin), `chrom`, and `hybrid` (consensus across projections). Applies zero-phase Butterworth bandpass filtering (`[0.72–3.00 Hz]` $\approx 43\text{–}180\text{ BPM}$ to reject `<0.7 Hz` breathing sway), sub-58 BPM sway harmonic guarding, spectral + FFT–iFFT waveform reconstruction, and `max_hr_slew_bpm_per_sec` physiological slew clamping with brief low-SNR hold (`<= 12 s`).
- **Liveness vs. Lighting Tolerance:** Common-mode corner-background vs. facial-ROI spectral comparisons reject severe direct screen/lamp flicker (`common_mode_screen_or_light_flicker`) without misclassifying ordinary dim-room camera noise as spoofing.
- **HRV Biomarkers (`hrv.py`):** Cubic-spline peak refinement extracts inter-beat intervals (`ibi_ms`), **RMSSD** (parasympathetic tone), **SDNN**, **pNN50**, and **LF/HF** spectral power ratio (`[0.04–0.15 Hz]` vs `[0.15–0.40 Hz]`).

### 3.2 Facial Alignment, Kinematics & Sleepiness (`src/nonchalant_affect/face/`)
- **Multi-Face Tracking (`landmarker.py`):** MediaPipe runs with `max_faces=3` and selects the primary subject by maximizing continuity score $S = 2.0\cdot\text{IoU} - 0.5\cdot d_{\text{norm}} + 0.45\cdot A_{\text{rel}}$, preventing background passersby from hijacking landmark or rPPG buffers. Alternative backends include `yunet`, `retinaface`, and OpenCV Haar cascade (`bbox`).
- **Eye-Line Affine Normalization (`alignment.py`):** `compute_eye_roll_degrees` measures the outer-eye angle (landmarks `33` and `263`). `align_landmarks_by_eyes` rotates `(x, y)` coordinates before computing geometric AUs (`geometric_aus_from_landmarks`), eliminating head-tilt errors. `extract_aligned_face_crop` produces `expand_percentage`-padded, roll-corrected BGR crops for DeepFace.
- **17 FACS Action Units & Smoothing (`action_units.py`, `smoothing.py`):** Maps 52 ARKit blendshapes (or aligned geometric fallback) to 17 AUs (`AU1`, `AU2`, `AU4`, `AU5`, `AU6`, `AU7`, `AU9`, `AU10`, `AU12`, `AU14`, `AU15`, `AU17`, `AU20`, `AU23`, `AU24`, `AU26`, `AU45`), filtered through `OneEuroFilterArray` (`min_cutoff=1.6`, `beta=0.16`) for jitter suppression without micro-expression lag.
- **Asymmetry, Ocular Baselines & Sleepiness:** Tracks per-eye resting blink offsets (`eye_rest_l`, `eye_rest_r`) so permanently squinting or one-closed-eye users keep working blink counters; tracks `PERCLOS` (fraction of closed frames over rolling window), median blink duration (`avg_blink_duration_ms`), microsleep closure (`eyes_closed_duration_s`), and sustained jaw drops (`yawn_active`), alongside oral-cavity Cr/Cb tongue protrusion detection (`detect_tongue_activity`).
- **Motion Magnification (`magnification.py`):** Optional Eulerian-style temporal bandpass filter (`[0.8–6.0 Hz]`, $\alpha = 8.0$) rendering a side-by-side amplified stream for subtle muscle strain inspection.

### 3.3 Lip-Gated Subtle Vocal Micro-Acoustics (`src/nonchalant_affect/audio/`)
- **Audio-Visual Speaker Attribution (`features.py`):** Adaptive room noise floor + ZCR-bounded VAD paired with a `0.55 s` lip-activity latch (`lip_motion >= 0.015`). Audio during motionless lips is tagged `surround_voice` (`vocal_tension_score = 0.0`) so background speakers or room TV do not corrupt self-stress inference.
- **Biomarker Extraction (Zero-`librosa`, Pure NumPy/SciPy):**
  - Normalized autocorrelation $F_0$ (`75–400 Hz`) with parabolic lag interpolation + Boersma window-corrected **HNR (dB)**.
  - Period **jitter (%)**, voiced amplitude **shimmer (%)**, and **pause ratio**.
  - `build_mel_filterbank(n_mels=26)` + orthonormal SciPy Type-II DCT -> **13 MFCCs**, inter-frame velocity **`mfcc_delta_norm`**, and **`spectral_tilt_db`** ($10\log_{10}(E_{1000\text{–}4000}/E_{100\text{–}1000})$) to detect pressed/constricted phonation even when $F_0$ stays flat.

### 3.4 DeepFace CUDA Engine & Zero-Photo Profiles (`face/deepface_engine.py`, `fusion/profiles.py`)
- **Framework Selection:** Forces `DEEPFACE_BACKEND_ENGINE="pytorch"` on CUDA (`torch.cuda.is_available()`) so DeepFace runs on `cuda:0` alongside PyTorch `2.11+cu128` without TensorFlow or `facenet-pytorch` conflicts.
- **Cadenced Async Execution (`AsyncDeepFaceMonitor`):** Overwrites pending slots rather than queuing frames, running **`MiniFASNetV2` + `MiniFASNetV1SE`** (`0.8 s` cadence on 2.7× and 4.0× crops), **`GhostFaceNet`** (`3.0 s` cadence, 512-d L2 embedding), and **`Age` + `Gender`** (`4.0 s` cadence with rolling-median age & EMA gender probabilities).
- **Persistent Identity Store (`SubjectProfileStore`):** Stores only numeric 512-d embeddings + serialized `SubjectBaseline` dictionaries inside `data/subject_profiles.json` (zero image pixels saved). Returning subjects match via cosine distance (`threshold=0.55`) and immediately restore their calibrated resting baseline (`load_saved_baseline`), bypassing the 20 s warmup.

### 3.5 Trimodal Fusion & Calibrated State Probabilities (`src/nonchalant_affect/fusion/`)
- `BaselineCalibrator` computes MAD-robust AU medians/scales, SNR-weighted resting HR (`hr_bpm_mean`), HRV (`rmssd_ms_mean`, `sdnn_ms_mean`), resting asymmetry/gaze/per-eye offsets, and lazy speech baselines (`pitch_hz_mean`, `jitter_pct_mean`, `hnr_db_mean`, `spectral_centroid_mean`, `spectral_tilt_db_mean`, `mfcc_mean/std`). `adapt_calm` updates gradual drift during verified calm frames.
- `MultimodalAffectFuser.update` computes:
  - `arousal_score`, `valence_tendency`, `cognitive_load_score`, `sleepiness_score`, `vocal_tension_score`, and `suppression_mismatch_index` (elevated internal HR/HRV/vocal arousal paired with low outward macro-AUs plus subtle AU4/AU24/gaze/asymmetry leaks).
  - High-confidence presentation-attack gating (`antispoof_is_real is False and antispoof_score >= 0.75`) disables spoofed rPPG while preserving visual state honesty.
  - Emits calibrated 6-class `state_probabilities` (`calm_neutral`, `subtle_positive`, `focused_cognitive_load`, `suppressed_stress`, `unmasked_tension`, `drowsy_fatigued`).

### 3.6 Path 2 Self-Supervised + `AudioConv1DEncoder` Training (`src/nonchalant_affect/training/`)
- **Tensor Signatures:** `visual: (B, 64, 20)` (17 baseline-relative AU deltas + asymmetry + gaze + blink-rate delta), `phys: (B, 32, 6)`, `audio: (B, 32, 10)` (`[speech_active, pitch_shift_st, jitter_norm, shimmer_norm, hnr_norm, pause_ratio, mfcc_dev_norm, mfcc_delta_norm, spectral_tilt_norm, spectral_centroid_dev]`). Legacy 6-column `.npz` audio arrays auto-pad cleanly on dataset load.
- **SSL Pretraining (`ssl_pretrain.py`):** `VisualMicroEncoder` (Temporal Conv + Transformer) trained jointly with masked span reconstruction and InfoNCE contrastive loss over unlabeled video windows.
- **Trimodal Fusion (`multimodal_model.py`):** `NonchalantMultimodalNet` initializes `visual_encoder` from SSL weights and cross-attends visual queries over `SequenceContextEncoder` (rPPG) + **`AudioConv1DEncoder`** (multi-scale `Conv1d(k=3, k=5) + LayerNorm + GRU`), predicting arousal, valence, suppression, and 5 state logits.
- **Dataset Helpers (`datasets.py`):** Supports `CAS(ME)^3` (`build_casme3_manifest`), generic DISFA/MAHNOB-HCI/DDPM/custom manifests (`build_generic_tabular_manifest`), `RAVDESS`/`SAVEE` discovery (`inspect_ravdess_savee_directory`), and synthetic end-to-end benchmarking (`generate_synthetic_multimodal_dataset`).

### 3.7 Path 3 Collection, Zero-Photo Archiving & Kev System One
- **Collection (`collect_session.py`):** 6-phase synchronized video + WAV + JSON phase recorder (`extract-session` aligns optional oximeter CSVs).
- **Zero-Photo Archiving (`session_archive.py`):** Logs ~5 Hz numerical snapshots to `telemetry.csv`, transitions to `events.csv`, and deterministic rule-based reports to `summary.json` / `summary.txt`.
- **Kev System One (`decision/kev_client.py`):** Stdlib `urllib.request` client posting compact state summaries to `POST /v1/systemone` for prefill-only (`output_tokens: 0`) `noul` (`concealed_tension`, `needs_break_fatigue`, `vocal_stress_mismatch`, `signal_trustworthy`), `choice` (`affect_state`), and `score` (`strain_level`) inference.

---

## 4. Complete CLI Reference

| Command | Key Flags & Behavior |
| --- | --- |
| `monitor` | `--source`, `--calibration-sec`, `--method {hybrid,pos,ycgco_cg,chrom}`, `--backend {auto,mediapipe,yunet,retinaface,bbox}`, `--magnify`, `--no-audio`, `--audio-device`, `--fusion-ckpt`, `--lock-exposure`, `--no-deepface`, `--no-age-gender`, `--no-antispoof`, `--no-profiles`, `--profile-db`, `--profile-name`, `--deepface-device`, `--kev`, `--kev-url`, `--kev-model`, `--kev-api-key`, `--kev-interval`, `--all`, `--export-jsonl`, `--headless`, `--session-dir`, `--no-save-session` |
| `analyze-face` | `--image`, `--backend`, `--model-path`, `--no-age-gender`, `--no-antispoof`, `--no-embedding`, `--profile-db`, `--device` |
| `kev-decide` | `--session-dir` / `--state-text`, `--kev-url`, `--kev-model`, `--kev-api-key`, `--print-payload`, `--save` |
| `summarize-session` | `--session-dir` (recomputes deterministic summary from CSVs) |
| `collect` | `--subject-id`, `--output-dir`, `--camera`, `--fps`, `--no-audio`, `--audio-device` |
| `extract-session` | `--session-dir`, `--output-dir`, `--external-hr-csv`, `--backend` |
| `pretrain-ssl` | `--manifest`, `--out`, `--epochs`, `--batch-size`, `--lr` |
| `train-fusion` | `--manifest`, `--out`, `--ssl-ckpt`, `--epochs`, `--batch-size`, `--lr` |
| `synth-demo` | `--work-dir`, `--epochs-ssl`, `--epochs-fusion` |

---

## 5. Companion Guides & Papers

- [Beginner Quick Start (`README.md`)](../README.md)
- [Kev / System One Decision Engine Guide](KEV_DECISION_GUIDE.md)
- [Datasets & Self-Supervised Learning Guide](DATASETS_AND_SSL_GUIDE.md)
- [Controlled Data Collection & Calibration Protocol](DATA_COLLECTION_PROTOCOL.md)
- Sahin et al., *"Non-Contact Heart Rate Monitoring from Face Video Utilizing Color Intensity"*, JMIS 2021 (`DOI: 10.33851/JMIS.2021.8.1.1`)
- Park & Hong, *"Robust Pulse Rate Measurements from Facial Videos in Diverse Environments"*, Sensors 2022 (`PMC9735565`)
