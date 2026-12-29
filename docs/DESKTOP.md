# Desktop monitor and validation · 0.3.2

Use the Windows x64 MSI or open the portable Nonchalant.exe with its _internal folder beside it. The MSI targets the current user's LocalAppData folder and adds a Start menu shortcut. Uninstall from Windows Settings → Apps. The build is unsigned. Test on a clean Windows machine before distribution.

## Choose a launcher

For an existing checkout with the full dependencies, double-click **Start Full Desktop.cmd**. It runs `.venv/Scripts/pythonw.exe -m nonchalant_affect desktop` from this folder. For a standalone build use the versioned executable or installer under `dist/v0.3.2`. If the older version is installed, the two shortcuts are separate. Choose **Nonchalant 0.3.2**.

| Feature | Standalone | Full project |
|---|---|---|
| Facial actions, blink and pulse, voice, feedback | Yes | Yes |
| ROI outlines, magnified preview, exposure lock | Options | Options |
| Session archives and Mark button | Options | Options |
| Kev decisions | Requires local server | Requires local server |
| DeepFace, liveness, demographics and profile matching | No | Requires DeepFace and PyTorch |
| Trained fusion | No | Requires PyTorch and `models/multimodal_fusion.pt` |

**Live details** shows the active facial action units, eye closure, blink duration, gaze shifts, voice source, acoustic measurements, pulse quality, variability and experimental scores. With motion magnification enabled the preview is amplified while the engine analyzes the original frames. The CLI retains its side-by-side view. The [classic command](../README.md#classic-full-monitor-command) opens that view.

## First session

1. Sit alone facing a steady light. Select camera 0 and Auto. Try camera 1 for an external camera. Microphone access uses the system default input only if selected.
2. Press **Start session**. The preview describes visible actions immediately. A smile can appear while baseline learning is in progress. Strong poses are skipped when fitting the resting baseline. Recent actions remain visible for up to eight seconds. Use **Recalibrate** after changing posture or lighting. A second detected face pauses desktop inference and resets calibration. The preview remains visible. Stop the session before someone else takes your place.
3. Pulse is estimated from face color changes. RMSSD measures variation between successive estimated beat intervals. It can remain blank even with a pulse reading. A gap in the graph means no usable measurement. Motion, glare or uneven lighting can cause misleading estimates.
4. Read the cues alongside each experimental state. They describe observed features used by the rules, not causal explanations or a validated probability of an emotion. A label can change without your feelings changing.
5. If you want to teach the app, select your actual feeling. Undo removes the most recent label. The app compares six normalized features with earlier examples. It shows a separate personal hint only if the three closest examples agree and each falls within Euclidean distance 0.3. The threshold is experimental. The base classifier and resting baseline never train on predicted feelings. Voice on and off may produce different matches.
6. Stop the session before leaving. The latest preview replaces any pending frame in memory, so display lag cannot create an unbounded queue.

## How do you feel?

Check-ins unlock after calibration when a single face is visible. Pulse dropouts do not disable the buttons. Pick **Calm**, **Happy**, **Focused** or **Tired** immediately. **More** offers 20 choices and a custom label up to 32 characters. **Undo** removes the last selection. A short cooldown prevents double clicks.

![Check-in choices](feelings.png)

Local Kev can suggest one label from live observations. A suggestion is a prompt for reflection, not a determination of emotion. A fresh suggestion appears beside the feedback controls with a **Use** button. If Kev is offline, returns an uncertain result, or its response is more than eight seconds old, the suggestion stays hidden. Manually choosing a label never requires Kev. Check-ins and Kev decisions stay out of the activity summary.

## Session summary

Press **Stop session** or close the live monitor. After the camera and mic are released a review shows activity counts, observed time, mean pulse, coverage and up to 12 recent events. **Done** returns to setup, or closes the app if you were exiting. **Last summary** reopens the last review until you start another session. There is no model call to generate this report. The same text report prints when the classic monitor stops. Opt-in recording adds `activity.txt` alongside the existing research summaries.

The counter uses the analysis clock, independent of the display refresh. It combines slight and strong smiles into one action, requires 120 ms of activity except for short blinks, and merges brief classification gaps under 180 ms. Episodes end when face tracking is lost. A frame gap over half a second counts as unobserved time. Simultaneous actions can overlap. Mean pulse weights valid estimates by time. The report summarizes observed signals and does not infer intent. Face tracking itself uses MediaPipe.

## Privacy and deletion

Standalone desktop processing starts with Kev, DeepFace identity matching, demographic models and session archiving disabled. The project launcher preselects local Kev. Clear its checkbox under Options to disable live requests. **Options** lets you opt in. Kev receives derived observations at 127.0.0.1:8009. The separate server must be started independently. DeepFace may download missing model weights.

Enabled session recording writes plaintext telemetry including facial actions, events and summaries to `%LOCALAPPDATA%\Nonchalant\sessions`. Use **Mark** to insert a timestamp in the summary, even with recording off. Enabled profile matching uses `%LOCALAPPDATA%\Nonchalant\profiles.dpapi`. Entering a name enrolls or updates an embedding and baseline. Exit the app before removing those files. Delete feedback only removes feedback. The Windows **Remember feedback** option stores up to 500 timestamped labels and feature vectors at `%LOCALAPPDATA%\Nonchalant\feedback.dpapi`. It uses Windows user-bound DPAPI. Expired records are pruned on app launch, when loaded and hourly while running. Programs running as the same Windows user may access that data. **Delete feedback** clears both stored and current desktop labels. Uninstalling the app may leave feedback behind.

CLI profile matching requires `--profiles`. Enrollment requires `--profile-name NAME`. The Windows default is `data/subject_profiles.dpapi`. A legacy `--profile-db data/subject_profiles.json` remains plaintext. On other operating systems use an explicit JSON path only if that storage is acceptable. No migration or deletion of existing files occurs. Close the CLI and remove the chosen profile file to erase all its profiles. Separately remove any CLI session and export files you chose to create. Check whether your folder syncs to OneDrive. The desktop deletion control never touches CLI files or backups.

## Performance

| Mode | Requested capture at 30 FPS | Pulse interval | HRV interval | Audio interval | Preview cap |
|---|---|---|---|---|---|
| Eco | 640 × 480 | 1 s | 6 s | 500 ms | 12 FPS |
| Balanced | 1280 × 720 | 0.5 s | 5 s | 250 ms | 20 FPS |
| Research | 1920 × 1080 | 0.5 s | 2 s | 120 ms | 30 FPS |

Camera drivers can reject requests. Auto starts in Eco on machines with at most four logical CPUs or less than 3 GiB available RAM. Otherwise it starts in Balanced and reviews average processing cost every five seconds. Above 30 ms it backs off to Eco. Below 16 ms it returns to Balanced. Capture resolution stays fixed during a session. Choose Eco manually before starting if decoding or landmark detection is slow. All modes process every delivered camera frame. The app cannot guarantee 30 usable samples per second.

## Reproduce the tests

Run from the project root with the Python extras in the README. Place the [MediaPipe face model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) at `models/face_landmarker.task` for video tests and builds.

```powershell
python -m pytest -q
python -m nonchalant_affect benchmark --preset eco --seconds 35
python -m nonchalant_affect benchmark --video data/trial.mp4 --reference data/pulse.csv --seconds 120
python -m nonchalant_affect validate --telemetry data/trial/telemetry.csv --reference data/annotations.csv
```

The [local synthetic run](synthetic-benchmark.json) uses a 72 BPM color modulation, 200 × 160 frames, fixed face box and no camera, neural detector, audio or GUI. All modes produced 30 of 35 one-second samples including a five-second warmup. Mean absolute error ranged from 0.10 to 0.13 BPM on available samples. Throughput is offline processing speed. Peak RSS samples the process every 15 frames. These figures cannot establish real accuracy, battery life, startup time or actual webcam FPS.

For **benchmark**, use constant-frame-rate video and CSV columns `timestamp_s,bpm,rmssd_ms`. Supply either measurement or both. Times are seconds from the first frame. Align clocks independently before the run. Use the same trailing window and units as the estimate. Missing predictions count against coverage. Match each reference to an unused nearby frame within 250 ms. Report bias, MAE, RMSE and coverage together.

For **validate**, use the opt-in CLI telemetry and a separate annotation CSV. Match column names exactly. Example rows below illustrate format only.

```csv
timestamp_s,condition,hr_bpm,rmssd_ms,blink_rate_per_min,pitch_hz,AU1_raw,yawn_active
30,steady,73,38,12,180,0.1,false
60,motion,81,32,15,,0.2,true
```

Use strictly increasing times, at most one annotation per telemetry sample. Supported fields also include perclos, other AU raw and z values, is_self_speech, face_detected, state_label, vocal_tension_score, arousal_score and valence_tendency. Blank annotations are omitted. Stale pulse entries and uncalibrated state labels are excluded from matches. Check coverage by condition. Compare labels only after agreeing on the same vocabulary and scales. Agreement and confusion counts measure agreement with those annotations.

For independent evaluation, recruit consenting participants, keep participants separate across training and evaluation, and synchronize a reference sensor with recordings. Include variations in skin tone, lighting, glasses, movement and camera quality. Use blinded blink and facial annotations, speech labels and voluntary self-reports. Report participant counts and per-participant error distributions. Do not count adjacent frames as independent participants. Validate across multiple machines and run extended sessions before making performance claims.

## Build Windows artifacts

With uv, CPython 3.12 x64 and the model in place, run `./packaging_windows/build.ps1` from the repository root. The script creates a separate environment, bundles the desktop and model, runs a camera-free startup test and builds a per-user MSI. On a repeat build PyInstaller can ask to replace its previous generated output. Keep personal files out of dist. The MSI builder uses the Python 3.12 msilib module. The desktop runtime has no PyTorch dependency. Review redistribution licenses and sign the installer before a public release.
