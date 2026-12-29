# Nonchalant Face Emotion Detection & Pulse Reader

**Nonchalant 0.3.2** is a local webcam monitor for facial movements, blink trends and estimated pulse. Optional microphone analysis adds voice cues. The experimental labels are hypotheses for personal reflection. They cannot establish someone's feelings, honesty or health.

## Windows desktop

**With the full project environment**, double-click [Start Full Desktop.cmd](Start%20Full%20Desktop.cmd). This launcher uses the project's Python environment and preselects local Kev for live decisions. You can switch it off in Options. DeepFace and PyTorch models are optional. Open **Options** before starting to choose modules. Use **Live details** during a session for measurements, evidence and optional model results.

**For standalone use**, open `dist/v0.3.2/Nonchalant-0.3.2-x64.msi` and launch **Nonchalant 0.3.2** from Start, or open `dist/v0.3.2/Nonchalant/Nonchalant.exe` with its entire folder. The lightweight package omits PyTorch and DeepFace. These are local build outputs. See the [build and validation guide](docs/DESKTOP.md) for source checkouts.

![Desktop setup with the camera off](docs/desktop-setup.png)

Choose camera 0 and Auto, then press **Start session**. Facial actions appear immediately. Baseline learning runs for about 20 seconds in the background. Movement can interrupt pulse estimates while facial tracking continues. Choose **Happy** directly or open **More** for 20 feelings and a custom label. If local Kev suggests a feeling, only **Use** adds that suggestion to your feedback. **Stop session** releases the sensors and opens a summary with action counts, observed durations, recent events, tracked time and usable pulse time. **Last summary** reopens it until the next session. The summary requires no AI call.

![Example session summary from synthetic observations](docs/session-review.png)

The sample above uses generated inputs. The desktop and CLI use the same counting rules. Feedback retention is opt-in.

> **Looking for the deep math, neural network architecture & DSP internals?**
> Read the detailed **[Pro Engineering README (`docs/PRO_README.md`)](docs/PRO_README.md)** for the full technical breakdown (rPPG bandpass equations, One-Euro filters, Eye-Line Alignment, `AudioConv1DEncoder`, SSL contrastive pretraining, and CUDA GPU threading)!

---

## How the Program Works (In Plain English)

```mermaid
flowchart LR
    Cam["Webcam + Mic"] --> Face["1. Face & Eye Tracking"]
    Cam --> Pulse["2. Invisible Heartbeat (rPPG)"]
    Cam --> Voice["3. Voice Tone (Only When Lips Move)"]
    Cam --> DF["4. DeepFace AI (GPU)"]
    Face --> Base["20s Calm Personal Baseline"]
    Pulse --> Base
    Voice --> Base
    Base --> Out["Live Mood, Stress, Sleepiness, Age/Gender & Optional Kev AI"]
```

1. **You sit calmly for 20 seconds (`Baseline`):** Everyone has a different resting face (even crooked smiles or one sleepy/closed eye) and different resting pulse (`~55–95 BPM`). The app learns *your* normal first so it doesn't judge you unfairly. *(The CLI can optionally enroll a named profile and reuse a matched baseline.)*
2. **Reads micro face movements:** Tracks eyebrows, squinting, lip presses, blinks, yawning, sleepiness (`PERCLOS`), and even tilted heads or tongue poses.
3. **Reads your pulse without touching you (`rPPG`):** Every heartbeat sends blood to your forehead and cheeks, causing tiny color shifts invisible to human eyes. Your webcam measures live Heart Rate (`BPM`) and Heart Rate Variability (`HRV`).
4. **Optional voice analysis:** Uses your lip movement to tell when *you* are speaking vs. background noise/other people talking nearby, checking voice shakiness (jitter), pitch changes, and tone (`MFCC` + vocal tension).
5. **Checks Age, Gender & Real-vs-Phone Liveness (`DeepFace` on GPU):** Uses fast PyTorch CUDA models in the background so the webcam stays smooth while estimating Age, Gender, and whether the face is real or a phone screen/photo replay.
6. **Optional Yes/No AI Brain (`Kev`):** Summarizes your live biometrics every few seconds into clean yes/no & mood decisions (`concealed_tension`, `needs_break_fatigue`, etc.).

> *Note: This is a research & self-awareness project, not a medical device or a lie detector.*

---

## Python setup

Use Python 3.11 or 3.12 from the repository root. The desktop source build requires the local MediaPipe model described in the guide.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[desktop]"
python -m nonchalant_affect desktop
```

For training or session extraction, install `.[training]`. For the full test suite use `.[dev,desktop]`. DeepFace is a separate optional dependency. See the [engineering notes](docs/PRO_README.md).

## CLI consent and storage

The monitor starts with camera analysis only. Add `--audio` for the microphone, `--deepface` for optional anti-spoofing, `--age-gender` for demographic models, or `--kev` to send summaries to the configured Kev URL. The CLI may download missing models. The packaged desktop works offline. The CLI `--all` preset selects magnification, exposure lock and an available fusion checkpoint. It does not grant these permissions.

## Local Kev

After setting up the sibling Kev checkout, open **Start Local Kev.cmd** once per reboot or whenever the server is stopped. Leave it running and open **Start Full Desktop.cmd**. The desktop can work without Kev. The optional service processes live observations on localhost and never writes your check-in labels. See [Kev setup](docs/KEV_DECISION_GUIDE.md).

## Classic full monitor command

Paste this in PowerShell from the project root to use the OpenCV view, microphone, liveness, age and gender estimates, profile matching, session files and local Kev. This sends observations to the configured local Kev service and writes plaintext telemetry. Omit `--kev` if the server is unavailable. Use `--profile-name myname` to enroll a new profile. The default encrypted CLI profile path differs from the older JSON file and from desktop storage.

```powershell
.\.venv\Scripts\python.exe -m nonchalant_affect monitor --source 0 --all --audio --deepface --age-gender --profiles --save-session --kev
```

## Easy Commands by Feature

Don't need every feature at once? Pick the exact command you want:

| What You Want to Do | Simple Command |
| --- | --- |
| **Default webcam monitor** (Face + Pulse) | `python -m nonchalant_affect monitor --source 0` |
| **Magnification + exposure lock** | `python -m nonchalant_affect monitor --source 0 --all` |
| **Enroll a CLI face profile** (use `--profiles` to match later) | `python -m nonchalant_affect monitor --source 0 --profile-name myname` |
| **Enable optional liveness checks** | `python -m nonchalant_affect monitor --source 0 --deepface` |
| **Low power mode** | `python -m nonchalant_affect monitor --source 0 --preset eco` |
| **Archive a session** (plaintext) | `python -m nonchalant_affect monitor --source 0 --save-session` |
| **Test on a saved video file** | `python -m nonchalant_affect monitor --source path\to\video.mp4` |
| **Check Age, Gender & Liveness on one photo** | `python -m nonchalant_affect analyze-face --image photo.jpg --age-gender` |
| **See emotion muscle waves amplified** (side-by-side window) | `python -m nonchalant_affect monitor --source 0 --magnify` |
| **Run the AI training sanity demo** (creates fake data & trains neural nets) | `python -m nonchalant_affect synth-demo --work-dir data\synth_demo` |
| **Print summary of a past session** | `python -m nonchalant_affect summarize-session --session-dir data\live_sessions\<folder>` |
| **Record a guided study session** (neutral / focus / poker-face phases) | `python -m nonchalant_affect collect --subject-id user_01` |
| **Run Kev yes/no AI on a saved session** | `python -m nonchalant_affect kev-decide --session-dir data\live_sessions\<folder> --save` |

---

## What Happens When You Run It?

### Keyboard Controls (While Webcam Window Is Open)
- Press **`q`** — Quit. With archiving enabled this also prints and saves a summary.
- Press **`r`** — Reset & re-learn your 20-second calm baseline (handy if lighting changes!).
- Press **`m`** — When archiving, drop a manual marker in your log (`events.csv`) whenever something interesting happens.

### Privacy

The desktop stores no session files by default. Enabling session saving adds a plaintext activity.txt report. Optional desktop feedback is encrypted for your Windows account and expires on the next cleanup after 30 days. Use **Delete feedback** to remove it immediately.

The CLI writes **plaintext** numeric logs only with `--save-session`, `--session-dir` or explicit `--export-jsonl`. Keep these outside cloud-synced folders if local-only storage matters. The separate `collect` command records video and adds raw microphone audio with `--audio`. Only record consenting participants.

On Windows `--profile-name` enrolls an encrypted embedding and baseline at `data/subject_profiles.dpapi`. Use `--profiles` for matching. Existing JSON files stay in place. Explicitly selecting a JSON profile path uses plaintext. See [privacy and deletion](docs/DESKTOP.md).

## Verify Everything Works (Tests)

Run the built-in automated test suite (runs cleanly offline with zero camera required):

```powershell
pytest -v
```

---

## Further Reading & Pro Documentation

- **[Pro Engineering README](docs/PRO_README.md)** — Full signal processing math, neural network architectures (`AudioConv1DEncoder`, SSL contrastive pretraining, cross-attention), GPU concurrency, and complete CLI flag reference.
- **[Mathematical Formulas PDF](Mathematical%20Formulation%20and%20Signal-Processing%20Reference.pdf)** ([LaTeX source](mathematical_formulation_and_signal_processing_reference.tex)) — Complete typeset equations for rPPG, HRV, One-Euro filtering, MFCCs, Kalman HR, HMM/conformal uncertainty, convex calibration, and neural losses.
- **[Kev System One Guide](docs/KEV_DECISION_GUIDE.md)** — How to run `jaredpalmer/kev` locally for live yes/no biometric decisions.
- **[Datasets & Self-Supervised Learning Guide](docs/DATASETS_AND_SSL_GUIDE.md)** — Training with `CAS(ME)^3`, `DISFA`, `MAHNOB-HCI`, `RAVDESS`/`SAVEE`, or custom data.
- **[Controlled Data Collection Protocol](docs/DATA_COLLECTION_PROTOCOL.md)** — Designing labeled nonchalant affect experiments.

---

## Other Public Projects by Me ([AdityaANKS](https://github.com/AdityaANKS))

Check out my other open-source tools on GitHub:

- **[accept-downloader](https://github.com/AdityaANKS/accept-downloader)** (`Python`) — High-performance media and lossless music download manager with both an interactive CLI menu and a rich web dashboard.
- **[tornal-watcher](https://github.com/AdityaANKS/tornal-watcher)** (`TypeScript`) — Private browser-based torrent video streaming server featuring sequential HTTP range streaming, on-the-fly FFmpeg transcoding, and subtitle support.
- **[scraper](https://github.com/AdityaANKS/scraper)** (`Python`) — Scraper, OSINT & Namu AI Intelligence Suite combining stealth web scraping, high-resolution media downloading, OSINT gathering, and AI-assisted research.
- **[Bug-Hunter](https://github.com/AdityaANKS/Bug-Hunter)** (`Python`) — AI-powered security research and penetration-testing assistant (Docker/Kali sandbox workflow) that probes targets and generates reports.
