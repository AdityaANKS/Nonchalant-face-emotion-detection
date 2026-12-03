# Path 2: Datasets & Self-Supervised Learning Guide

Because large, clean datasets specifically labeled for **"nonchalant / masked facial emotions"** do not exist at FER-2013 scale, the recommended workflow combines **unlabeled naturalistic facial video** (via self-supervised learning) with **FACS Action Unit intensity** and **multimodal physiological benchmarks**.

---

## 1. Recommended Public Research Benchmarks

| Dataset | Best Used For | Key Modalities | Notes |
| :--- | :--- | :--- | :--- |
| **CAS(ME)³** | High-stakes concealed micro-expressions + SSL | RGB-D video, voice, wearable HR/EDA/resp, 1,109 MEs, 3,490 macro, **1,508 unlabeled videos** | Mock-crime & interrogation paradigm produces authentic leakage. |
| **DISFA / DISFA+** | Subtle Action Unit intensity (`0–5`) | Stereo RGB video, frame-level AU intensity | Ideal for calibrating AU regressors on low-intensity movements. |
| **BP4D / BP4D+** | Spontaneous affect + pulse pressure | 3D/2D/thermal video + blood pressure pulse wave | Great for cross-checking subtle facial kinematics vs. vascular response. |
| **Aff-Wild2** | In-the-wild Valence/Arousal + 12 AUs | Unconstrained YouTube videos | Adds pose/lighting diversity missing from lab datasets. |
| **MEVIEW** | "Poker face" / concealed expressions | YouTube close-ups (e.g., poker games) | Unconstrained subtle expression benchmark. |
| **MAHNOB-HCI / DEAP** | Camera rPPG + ECG/BVP + Valence/Arousal | Face video + contact ECG/BVP + EEG | Standard benchmarks for validating camera HR/HRV against contact sensors. |
| **DDPM** | Conversational deception + rPPG ground truth | RGB, NIR, Thermal video, audio, contact pulse oximeter | Useful for evaluating speech/motion gating in rPPG. |
| **UBFC-Phys** | Social stress & physiological arousal | RGB video + BVP + EDA | Clean benchmark for stress-induced HR elevation and HRV drop. |

*(All restricted academic datasets require applying to their respective institutional maintainers; use `build_casme3_manifest` or `build_generic_tabular_manifest` in `nonchalant_affect.training.datasets` once downloaded locally.)*

---

## 2. Two-Stage Training Pipeline (Solving Data Scarcity)

### Stage A: Self-Supervised Pretraining (`pretrain-ssl`)
1. Collect abundant **unlabeled** video (interviews, reading aloud, webcam recordings, or `CAS(ME)³` unlabeled clips).
2. Run `extract_video_to_feature_arrays(...)` to extract per-frame baseline-normalized AU vectors, asymmetry, gaze aversion, and blink dynamics (`D_au = 20`).
3. Pretrain `FacialMicroSSLModel` (`src/nonchalant_affect/training/ssl_pretrain.py`):
   - **Masked Temporal Reconstruction:** Masks ~22% of frames and forces the Conv1D + Transformer encoder to reconstruct missing subtle muscle shifts from surrounding context.
   - **Contrastive InfoNCE:** Pulls augmented views (scale/jitter variations) of the same micro-sequence together.

### Stage B: Cross-Modal Attention Fine-Tuning (`train-fusion`)
1. Initialize `NonchalantMultimodalNet` (`src/nonchalant_affect/training/multimodal_model.py`) with the SSL encoder weights (`--ssl-ckpt`).
2. Feed paired:
   - **Fast visual tokens** (`(B, 64, 20)` over ~2s at 30fps)
   - **Rolling rPPG physiological tokens** (`(B, 32, 6)`: normalized `ΔHR`, `RMSSD` ratio, `SDNN` ratio, cardiac SNR, pulse amplitude, `LF/HF` ratio)
   - **Subtle vocal acoustic tokens** (`(B, 32, 6)`: speech activity, normalized `ΔF0` semitone shift, jitter, shimmer, HNR, pause ratio — falls back gracefully to zeros when silent or video-only)
3. **Cross-Modal Attention** allows visual micro-movements to query the slower autonomic arousal and vocal-tension streams jointly, outputting `arousal`, `valence`, `suppression` (masked arousal), and `state_logits`.
