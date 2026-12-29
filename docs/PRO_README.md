# Pro Engineering Architecture, DSP Internals & Technical Specification

See [Desktop, performance presets and validation](DESKTOP.md) for v0.3.0 defaults.

> Looking for the quick, beginner-friendly setup and single-command quick start? Head back to the main [README.md](../README.md).
>
> **Formal Mathematical Reference:** Every filter equation, rPPG projection matrix, One-Euro recurrence, acoustic DSP formula, MAD calibration rule, Kalman tracker, HMM/conformal uncertainty model, convex optimization objective, and neural cross-attention layer is typeset in **[`mathematical_formulation_and_signal_processing_reference.tex`](../mathematical_formulation_and_signal_processing_reference.tex)** and pre-compiled to **[`Mathematical Formulation and Signal-Processing Reference.pdf`](../Mathematical%20Formulation%20and%20Signal-Processing%20Reference.pdf)** (`Tectonic 0.17.0`).

This document provides the deep systems-engineering specification, concurrency guarantees, mathematical signal processing pipelines, PyTorch CUDA execution layout, and multi-task representation architecture powering **Nonchalant Face Emotion Detection & rPPG Multimodal Affective Analysis**.

---

## 1. Core Engineering Problem & Architectural Thesis

Standard Facial Expression Recognition (FER) models (such as FER-2013 CNNs) fail on naturalistic, composed ("nonchalant") faces due to three coupled engineering and signal-theoretic bottlenecks:

1. **Macro-expression dataset bias & SNR collapse:** Composed subjects exhibit sub-threshold micro-contractions (`< 0.15` blendshape amplitude) and `< 200–500 ms` leakage transients buried beneath webcam sensor noise and natural facial resting differences.
2. **Inter-subject non-stationarity:** Resting brow height, eyelid aperture (including ptosis, one closed/squinted eye, and misaligned eyes), facial asymmetry, speaker $F_0$ register/vocal-tract length, and resting heart rate (`~54–95 BPM`) span wide distributions—making global thresholds systematically miscalibrated.
3. **Multi-horizon timescale & latency mismatch:** Facial micro-twitches live at `100–500 ms` (`30 Hz` sample scale), whereas sub-pixel remote photoplethysmography (rPPG) pulse extraction requires `5–11 s` windows (`0.72–3.00 Hz`) and autonomic Heart Rate Variability (`RMSSD`, `SDNN`, `pNN50`, `LF/HF`) requires `10–20 s` windows, all while heavy GPU models (`Age`, `Gender`, `MiniFASNet`, `GhostFaceNet`) and LLM prefills (`kev`) must execute **zero-drop** without blocking the `33 ms` capture loop.

**Architectural Solution:**
- **Zero-Backpressure Decoupled Concurrency:** Isolate the `30 FPS` capture + `MediaPipe` + `rPPG` real-time thread from heavyweight CUDA Vision inference (`AsyncDeepFaceMonitor`) and System One HTTP prefill calls (`AsyncKevMonitor`) using single-slot latest-state overwriting rather than unbounded queues.
- **Scale-Robust Per-Subject Anchoring (`SubjectBaseline`):** Normalize every facial Action Unit (`MAD`-scaled $z$-scores with `tanh` soft-clipping), pulse delta, ocular asymmetry/ptosis offset, and vocal MFCC/spectral-tilt profile relative to each individual's resting baseline, persisted anonymously by `512`-d face embedding (`zero` JPEG images saved).
- **Geometric & Acoustic Isolation:** Apply $SE(2)$ eye-line affine alignment to eliminate head-roll AU distortion, `OneEuroFilterArray` velocity-adaptive cutoff to crush jitter without smearing micro-leaks, and a visual lip-oscillation speaker gate (`0.55 s` latch) to strip surrounding background voices from vocal stress analysis.
- **Self-Supervised Cross-Timescale Neural Fusion:** Pretrain a `Conv1d + Transformer` encoder via masked span reconstruction + symmetric InfoNCE contrastive loss, then cross-attend visual tokens over residual `AudioConv1DEncoder` (`10`-ch acoustic frames) and physiological `GRU` tokens.

---

## 2. Real-Time Concurrency & Execution Topology

```text
Webcam (BGR @ ~30fps, main thread, zero blocking I/O)
   ├──► FacialDetector (MediaPipe max_faces=3 / YuNet / RetinaFace / Haar)
   │         ├──► Primary Subject Continuity Lock (_select_primary_index: IoU + centroid + area)
   │         ├──► SE(2) Eye-Line Affine Alignment (alignment.py) -> roll-invariant geometric AUs
   │         ├──► SubtleFacialTracker (17 AUs + OneEuro + PERCLOS + blink dur + yawn + YCrCb tongue)
   │         └──► Eyewear-Safe ROI Extractor (Forehead + Lower Cheeks + Corner Ambient BG Reference)
   │                     │
   │                     ▼
   │         Uniform Cubic-Spline Resampler (30 Hz) -> rPPG DSP (NLMS Flicker + POS/YCgCo/CHROM + Butterworth [0.72–3.00 Hz])
   │                                                -> Geometric SQI + Sub-58 BPM Guard + Scalar Kalman HR (χ²) + HRV Welch PSD
   │
   ├──► AsyncDeepFaceMonitor (daemon thread, single-slot frame overwrite, DEEPFACE_BACKEND_ENGINE="pytorch" @ cuda:0)
   │         ├──► Multi-Scale Presentation-Attack Net: MiniFASNetV2 (2.7x) + MiniFASNetV1SE (4.0x) @ 0.8s cadence
   │         ├──► Demography Trunk: AgeModel (101-bin softmax + 7-pt median) & GenderModel (EMA) @ 4.0s cadence
   │         └──► Identity Matcher: GhostFaceNet (512-d L2 cosine match <= 0.55) -> SubjectProfileStore (JSON)
   │
   ├──► MicrophoneStreamer (sounddevice @ 16 kHz ring buffer, 40ms frame / 20ms hop) -> SubtleVocalAnalyzer
   │         ├──► Adaptive Noise Floor + ZCR VAD + Visual Lip-Motion Gate (self_speech vs surround_voice)
   │         └──► Boersma Autocorrelation F0 & HNR, Jitter/Shimmer, 26-band Mel -> 13 MFCCs, ΔMFCC, Spectral Tilt
   │
   ▼
MultimodalAffectFuser (Baseline Z-Scores + Suppression Mismatch + Cognitive Load + Sleepiness + 6-Class Softmax)
   ├──► Optional CUDA NonchalantMultimodalNet (Path 2 SSL + AudioConv1DEncoder + 4-head Cross-Attention)
   ├──► Optional AsyncKevMonitor (POST /v1/systemone prefills over 5s rolling state strings)
   └──► SessionArchiver (5Hz telemetry.csv + state-transition events.csv + summary.json/txt; strictly NO JPEGs)
```

---

## 3. Signal-Processing & Modeling Subsystems

### 3.1 Contactless rPPG & HRV (`src/nonchalant_affect/rppg/`)
- **Eyewear-Resilient ROI Placement (`roi.py`):** Polygons are placed over the forehead (`FOREHEAD_INDICES`) and lower cheeks (`LEFT_CHEEK_INDICES`, `RIGHT_CHEEK_INDICES`) strictly below typical eyeglass rims, with YCrCb chrominance skin masking (`Y/Cr/Cb` thresholds), specular glare saturation filtering, hand/object occlusion detection, streaming Welford single-pass channel stats (with 4,000-pixel Hoeffding subsampling), and inter-frame jump gating (`max_roi_jump_rgb=12.0`).
- **Dynamic Motion & Speech Weighting:** Cheek ROI weights attenuate automatically when `expression_activity` rises (`expression_gate_threshold=0.35`) or during `self_speech`, shifting perfusion trust toward the stiffer forehead ROI.
- **Multi-Algorithm Pulse Extraction (`signal.py`, `kalman.py`):** Resamples irregular frame timestamps onto a uniform `30 Hz` grid and supports `ycgco_cg`, `pos` (stride $S=L/2$ overlap-add), `chrom` (stride $S=L/2$ + SNR-adaptive sign selection), and `hybrid` (consensus across `pos` and `ycgco_cg`). Applies Normalized LMS (`nlms_flicker_cancel`) ambient interference cancellation when uncorrelated narrowband background flicker is present, zero-phase Butterworth bandpass filtering (`[0.72–3.00 Hz]` $\approx 43\text{–}180\text{ BPM}$ to reject `<0.7 Hz` breathing sway), sub-58 BPM sway harmonic guarding, FFT–iFFT waveform reconstruction, composite geometric Signal Quality Index (`compute_pulse_sqi`: skewness, excess kurtosis, spectral entropy, template correlation, in-band power ratio, and ROI PSI), and **`ScalarKalmanHRTracker`** with $\chi^2$ innovation gating + sustained-shift re-anchoring and brief low-SNR hold (`<= 12 s`).
- **Liveness vs. Lighting Tolerance:** Common-mode corner-background vs. facial-ROI spectral comparisons reject severe direct screen/lamp flicker (`common_mode_screen_or_light_flicker`) without misclassifying ordinary dim-room camera noise as spoofing.
- **HRV Biomarkers (`hrv.py`):** Z-scored systolic peak detection (`find_peaks`) with refractory gating and median-filtered inter-beat intervals (`ibi_ms`) extracts **RMSSD** (parasympathetic tone), **SDNN**, **pNN50**, and **LF/HF** spectral power ratio (`[0.04–0.15 Hz]` vs `[0.15–0.40 Hz]`) via linear IBI resampling + Welch PSD.

### 3.2 Facial Alignment, Kinematics & Sleepiness (`src/nonchalant_affect/face/`)
- **Multi-Face Tracking (`landmarker.py`):** MediaPipe runs with `max_faces=3` and selects the primary subject by maximizing continuity score $S = 2.0\cdot\text{IoU} - 0.5\cdot d_{\text{norm}} + 0.45\cdot A_{\text{rel}}$, preventing background passersby from hijacking landmark or rPPG buffers. Alternative backends include `yunet`, `retinaface`, and OpenCV Haar cascade (`bbox`).
- **Eye-Line Affine Normalization (`alignment.py`):** `compute_eye_roll_degrees` measures the outer-eye angle (landmarks `33` and `263`). `align_landmarks_by_eyes` rotates `(x, y)` coordinates before computing geometric AUs (`geometric_aus_from_landmarks`), eliminating head-tilt errors. `extract_aligned_face_crop` produces `expand_percentage`-padded, roll-corrected BGR crops for DeepFace.
- **17 FACS Action Units & Smoothing (`action_units.py`, `smoothing.py`):** Maps 52 ARKit blendshapes (or aligned geometric fallback) to 17 AUs (`AU1`, `AU2`, `AU4`, `AU5`, `AU6`, `AU7`, `AU9`, `AU10`, `AU12`, `AU14`, `AU15`, `AU17`, `AU20`, `AU23`, `AU24`, `AU26`, `AU45`), filtered through `OneEuroFilterArray` (`min_cutoff=1.6`, `beta=0.16`) for jitter suppression without micro-expression lag.
- **Asymmetry, Ocular Baselines & Sleepiness:** Tracks per-eye resting blink offsets (`eye_rest_l`, `eye_rest_r`) so permanently squinting or one-closed-eye users keep working blink counters; tracks $O(1)$ running-counter `PERCLOS` (fraction of closed frames over rolling 20 s window), median blink duration (`avg_blink_duration_ms`), microsleep closure (`eyes_closed_duration_s`), and sustained jaw drops (`yawn_active`), alongside oral-cavity Cr/Cb tongue protrusion detection (`detect_tongue_activity`).
- **Motion Magnification (`magnification.py`):** Optional Eulerian-style temporal bandpass filter (`[0.8–6.0 Hz]`, $\alpha = 8.0$) rendering a side-by-side amplified stream for subtle muscle strain inspection.

### 3.3 Lip-Gated Subtle Vocal Micro-Acoustics (`src/nonchalant_affect/audio/`)
- **Audio-Visual Speaker Attribution (`features.py`):** Adaptive room noise floor + ZCR-bounded VAD paired with a `0.55 s` lip-activity latch (`lip_motion >= 0.015`). Audio during motionless lips is tagged `surround_voice` (`vocal_tension_score = 0.0`) so background speakers or room TV do not corrupt self-stress inference.
- **Biomarker Extraction (Zero-`librosa`, Pure NumPy/SciPy):**
  - Normalized autocorrelation $F_0$ (`75–400 Hz`) with parabolic lag interpolation, monotone likelihood-ratio octave-halving rejection ($\rho_{2:1} \ge 0.50$, `h1_h2_db`), and Boersma window-corrected **HNR (dB)**.
  - Period **jitter (%)**, voiced amplitude **shimmer (%)**, and **pause ratio**.
  - `build_mel_filterbank(n_mels=26)` + orthonormal SciPy Type-II DCT -> **13 MFCCs**, inter-frame velocity **`mfcc_delta_norm`**, and **`spectral_tilt_db`** ($10\log_{10}(E_{1000\text{–}4000}/E_{100\text{–}1000})$) to detect pressed/constricted phonation even when $F_0$ stays flat.

### 3.4 DeepFace CUDA Engine & Zero-Photo Profiles (`face/deepface_engine.py`, `fusion/profiles.py`)
- **Framework Selection:** Forces `DEEPFACE_BACKEND_ENGINE="pytorch"` on CUDA (`torch.cuda.is_available()`) so DeepFace runs on `cuda:0` alongside PyTorch `2.11+cu128` without TensorFlow or `facenet-pytorch` conflicts.
- **Cadenced Async Execution (`AsyncDeepFaceMonitor`):** Overwrites pending slots rather than queuing frames, running **`MiniFASNetV2` + `MiniFASNetV1SE`** (`0.8 s` cadence on 2.7× and 4.0× crops), **`GhostFaceNet`** (`3.0 s` cadence, 512-d L2 embedding with Lipschitz crop-delta caching `embedding_cache_delta_e`), and **`Age` + `Gender`** (`4.0 s` cadence with rolling-median age & EMA gender probabilities).
- **Persistent Identity Store (`SubjectProfileStore`):** Stores only numeric 512-d embeddings + serialized `SubjectBaseline` dictionaries inside `data/subject_profiles.dpapi` (zero image pixels saved). Returning subjects match via cosine distance (`threshold=0.55`) and immediately restore their calibrated resting baseline (`load_saved_baseline`), bypassing the 20 s warmup.

### 3.5 Trimodal Fusion & Calibrated State Probabilities (`src/nonchalant_affect/fusion/`)
- `BaselineCalibrator` computes MAD-robust AU medians/scales, SNR-weighted resting HR (`hr_bpm_mean`), HRV (`rmssd_ms_mean`, `sdnn_ms_mean`), resting asymmetry/gaze/per-eye offsets, and lazy speech baselines (`pitch_hz_mean`, `jitter_pct_mean`, `hnr_db_mean`, `spectral_centroid_mean`, `spectral_tilt_db_mean`, `mfcc_mean/std`). `adapt_calm` updates gradual drift during verified calm frames.
- `MultimodalAffectFuser.update` computes:
  - `arousal_score`, `valence_tendency`, `cognitive_load_score`, `sleepiness_score`, `vocal_tension_score`, and `suppression_mismatch_index` (elevated internal HR/HRV/vocal arousal paired with low outward macro-AUs plus subtle AU4/AU24/gaze/asymmetry leaks).
  - High-confidence presentation-attack gating (`antispoof_is_real is False and antispoof_score >= 0.75`) disables spoofed rPPG while preserving visual state honesty.
  - Emits calibrated 6-class `state_probabilities` (`calm_neutral`, `subtle_positive`, `focused_cognitive_load`, `suppressed_stress`, `unmasked_tension`, `drowsy_fatigued`), normalized `predictive_entropy`, log-domain `AffectHMM` smoothed posteriors (`hmm_state_probabilities`), optional split `ConformalAffectPredictor` sets, and `DwellTimeFilter` + hysteresis stabilization (`calibration_and_hmm.py` also provides `fit_temperature_newton` and `solve_simplex_fusion_qp`).

### 3.6 Path 2 Self-Supervised + `AudioConv1DEncoder` Training (`src/nonchalant_affect/training/`)
- **Tensor Signatures:** `visual: (B, 64, 20)` (17 baseline-relative AU deltas + asymmetry + gaze + blink-rate delta), `phys: (B, 32, 6)`, `audio: (B, 32, 10)` (`[speech_active, pitch_shift_st, jitter_norm, shimmer_norm, hnr_norm, pause_ratio, mfcc_dev_norm, mfcc_delta_norm, spectral_tilt_norm, spectral_centroid_dev]`). Legacy 6-column `.npz` audio arrays auto-pad cleanly on dataset load.
- **SSL Pretraining (`ssl_pretrain.py`):** `VisualMicroEncoder` (Temporal Conv + Transformer) trained jointly with masked span reconstruction and InfoNCE contrastive loss over unlabeled video windows.
- **Trimodal Fusion (`multimodal_model.py`):** `NonchalantMultimodalNet` initializes `visual_encoder` from SSL weights and cross-attends visual queries over `SequenceContextEncoder` (rPPG) + **`AudioConv1DEncoder`** (multi-scale `Conv1d(k=3, k=5) + LayerNorm + GRU`), with `encode_context_kv` / `forward_with_cached_kv` caching slow context $(K, V)$ projections during streaming, predicting arousal, valence, suppression, and 5 state logits.
- **Dataset Helpers (`datasets.py`):** Supports `CAS(ME)^3` (`build_casme3_manifest`), generic DISFA/MAHNOB-HCI/DDPM/custom manifests (`build_generic_tabular_manifest`), `RAVDESS`/`SAVEE` discovery (`inspect_ravdess_savee_directory`), and synthetic end-to-end benchmarking (`generate_synthetic_multimodal_dataset`).

### 3.7 Path 3 Collection, Zero-Photo Archiving & Kev System One
- **Collection (`collect_session.py`):** 6-phase synchronized video + WAV + JSON phase recorder (`extract-session` aligns optional oximeter CSVs).
- **Opt-in Zero-Photo Archiving (`session_archive.py`):** Logs ~5 Hz numerical snapshots to `telemetry.csv`, transitions to `events.csv`, and deterministic rule-based reports to `summary.json` / `summary.txt`.
- **Kev System One (`decision/kev_client.py`):** Stdlib `urllib.request` client posting compact state summaries to `POST /v1/systemone` for prefill-only (`output_tokens: 0`) `noul` (`concealed_tension`, `needs_break_fatigue`, `vocal_stress_mismatch`, `signal_trustworthy`), `choice` (`affect_state`), and `score` (`strain_level`) inference.

---

## 4. Complete CLI Reference

| Command | Key Flags & Behavior |
| --- | --- |
| `monitor` | `--preset`, `--audio`, `--save-session`, `--profiles`, `--age-gender`, `--deepface`, `--source`, `--calibration-sec`, `--method {hybrid,pos,ycgco_cg,chrom}`, `--backend {auto,mediapipe,yunet,retinaface,bbox}`, `--magnify`, `--no-audio`, `--audio-device`, `--fusion-ckpt`, `--lock-exposure`, `--no-deepface`, `--no-age-gender`, `--no-antispoof`, `--no-profiles`, `--profile-db`, `--profile-name`, `--deepface-device`, `--kev`, `--kev-url`, `--kev-model`, `--kev-api-key`, `--kev-interval`, `--all`, `--export-jsonl`, `--headless`, `--session-dir`, `--no-save-session` |
| `analyze-face` | `--age-gender`, `--embedding`, `--image`, `--backend`, `--model-path`, `--no-age-gender`, `--no-antispoof`, `--no-embedding`, `--profile-db`, `--device` |
| `kev-decide` | `--session-dir` / `--state-text`, `--kev-url`, `--kev-model`, `--kev-api-key`, `--print-payload`, `--save` |
| `summarize-session` | `--session-dir` (recomputes post-calibration deterministic summary from CSVs) |
| `compare-sessions` | `--sessions` (2+ folders), `--json` (compares HR/HRV/arousal/suppression across sessions) |
| `profiles` | `--profile-db` (lists enrolled zero-photo biometric subject profiles) |
| `collect` | `--audio`, `--subject-id`, `--output-dir`, `--camera`, `--fps`, `--no-audio`, `--audio-device` |
| `extract-session` | `--session-dir`, `--output-dir`, `--external-hr-csv`, `--backend` |
| `pretrain-ssl` | `--manifest`, `--out`, `--epochs`, `--batch-size`, `--lr` |
| `train-fusion` | `--manifest`, `--out`, `--ssl-ckpt`, `--epochs`, `--batch-size`, `--lr` |
| `synth-demo` | `--work-dir`, `--epochs-ssl`, `--epochs-fusion` |

---

## 5. Mathematical Reference Compilation (`Tectonic` / LaTeX Workshop)

All signal-processing equations, adaptive filter recurrences, Mel/DCT transforms, Kalman/HMM/conformal derivations, convex calibration proofs, trimodal fusion weights, and neural loss formulations live in **[`mathematical_formulation_and_signal_processing_reference.tex`](../mathematical_formulation_and_signal_processing_reference.tex)** and are compiled to **[`Mathematical Formulation and Signal-Processing Reference.pdf`](../Mathematical%20Formulation%20and%20Signal-Processing%20Reference.pdf)** (`Tectonic 0.17.0`).

- **Workspace IDE integration:** [.vscode/settings.json](../.vscode/settings.json) configures LaTeX Workshop to compile directly with **`tectonic`** (`tectonic --synctex --keep-logs -o %OUTDIR% %DOC%`), avoiding heavyweight `MiKTeX`/`latexmk` requirements.
- **Recompile from terminal:**
  ```powershell
  tectonic --synctex --keep-logs mathematical_formulation_and_signal_processing_reference.tex
  ```

---

## 6. Companion Guides & Papers

- [Beginner Quick Start (`README.md`)](../README.md)
- [**Formal Mathematical Formulation (PDF)**](../Mathematical%20Formulation%20and%20Signal-Processing%20Reference.pdf) | [**LaTeX Source**](../mathematical_formulation_and_signal_processing_reference.tex)
- [Kev / System One Decision Engine Guide](KEV_DECISION_GUIDE.md)
- [Datasets & Self-Supervised Learning Guide](DATASETS_AND_SSL_GUIDE.md)
- [Controlled Data Collection & Calibration Protocol](DATA_COLLECTION_PROTOCOL.md)
- Sahin et al., *"Non-Contact Heart Rate Monitoring from Face Video Utilizing Color Intensity"*, JMIS 2021 (`DOI: 10.33851/JMIS.2021.8.1.1`)
- Park & Hong, *"Robust Pulse Rate Measurements from Facial Videos in Diverse Environments"*, Sensors 2022 (`PMC9735565`)
