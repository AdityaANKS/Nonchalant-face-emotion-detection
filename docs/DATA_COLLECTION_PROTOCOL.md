# Path 3: Controlled Data-Collection & Calibration Protocol

When building your own dataset or testing subjects for **nonchalant / suppressed facial emotion**, camera setup and physiological baselines matter far more than raw video volume.

---

## 1. Camera & Lighting Setup Requirements

1. **Frame Rate:** Use **30 fps minimum**; **60 fps** is strongly preferred if your webcam supports it (micro-expressions last `< 200–500 ms`, so 60 fps doubles temporal resolution and sharpens rPPG IBI peak timing for HRV).
2. **Disable Auto-Exposure / Auto-White-Balance if Possible:** Sudden camera gain/white-balance jumps inject false color swings into rPPG channels (`YCgCo` `Cg` and `POS` reduce uniform brightness noise, but locking camera exposure helps enormously).
3. **Diffuse Front Lighting:** Avoid strong side shadows or flickering fluorescent lights; even illumination across forehead and both cheeks maximizes rPPG SNR.
4. **Compression:** Save recordings with high bitrate (`mp4v` / lossless or near-lossless) because heavy H.264 chroma subsampling destroys the tiny green-channel pulse signal.

---

## 2. Standard 6-Phase Session Protocol (~125 seconds per subject)

Implemented directly in `python -m nonchalant_affect collect --subject-id <id> --audio` (omit `--audio` to disable microphone recording, records `video.mp4`, `audio.wav`, `frame_timestamps.csv`, and `markers.json`):

| Phase | Duration | Task | Target Signal |
| :--- | :--- | :--- | :--- |
| 1. `resting_baseline` | 20s | Calm gaze at camera, neutral relaxed face | Personal neutral AU offsets + resting `HR` & `RMSSD` |
| 2. `cognitive_load` | 25s | Mental arithmetic (e.g., subtract 7s from 300 silently) while staying calm | `AU4`/`AU7` focus, blink suppression, moderate `ΔHR` |
| 3. `concealed_emotion` | 25s | Emotional video/recall while keeping a strict nonchalant face | High `ΔHR` / lower `RMSSD` + micro-leaks (`AU24`, asymmetry) |
| 4. `mock_interview_truth` | 20s | Calm truthful responses | Speech-gated rPPG baseline under speaking motion |
| 5. `mock_interview_concealed` | 20s | Rehearsed deceptive response while keeping poker face | Autonomic arousal + micro-restraint under cognitive control |
| 6. `recovery` | 15s | Quiet breathing recovery | Validates HR return toward baseline |

---

## 3. Syncing External Ground-Truth Pulse (Smartwatch / Finger Oximeter)

To validate or upgrade your rPPG channel, record a simultaneous CSV from a pulse oximeter or chest strap (`timestamp_s,hr_bpm` relative to session start) and pass it to:

```powershell
python -m nonchalant_affect extract-session `
  --session-dir data\sessions\subj_01_1700000000 `
  --output-dir data\processed `
  --external-hr-csv data\sessions\subj_01_1700000000\oximeter.csv
```

---

## 4. Scientific Interpretation Boundary

- **Do use** the fused outputs for **autonomic arousal (`ΔHR`, HRV drop), cognitive load, and suppression mismatch** (high internal arousal despite flat outward face).
- **Do not treat** a pulse spike + micro-twitch as definitive "lie detection": anxiety about being tested, surprise, embarrassment, or difficult recall raise heart rate identically. Always interpret results relative to a controlled within-subject baseline.
