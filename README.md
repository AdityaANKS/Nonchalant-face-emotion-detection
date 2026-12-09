# Nonchalant Face Emotion Detection & Pulse Reader

**Read real, subtle emotions — even on a calm "poker face" — using just your regular webcam and microphone.**

Most emotion apps only work when you smile wide or frown like a cartoon. In real life, people keep a calm ("nonchalant") face even when they feel stressed, deeply focused, sleepy, or hiding tension. This program solves that by combining **tiny facial micro-movements**, your **invisible heartbeat pulse from webcam skin color (rPPG)**, **subtle voice tension**, **sleepiness tracking**, and **DeepFace Age, Gender & anti-spoofing** — all calibrated to *your own* resting baseline.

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

1. **You sit calmly for 20 seconds (`Baseline`):** Everyone has a different resting face (even crooked smiles or one sleepy/closed eye) and different resting pulse (`~55–95 BPM`). The app learns *your* normal first so it doesn't judge you unfairly. *(Save your profile once, and future runs skip the 20s wait automatically!)*
2. **Reads micro face movements:** Tracks eyebrows, squinting, lip presses, blinks, yawning, sleepiness (`PERCLOS`), and even tilted heads or tongue poses.
3. **Reads your pulse without touching you (`rPPG`):** Every heartbeat sends blood to your forehead and cheeks, causing tiny color shifts invisible to human eyes. Your webcam measures live Heart Rate (`BPM`) and Heart Rate Variability (`HRV`).
4. **Listens to *your* voice only:** Uses your lip movement to tell when *you* are speaking vs. background noise/other people talking nearby, checking voice shakiness (jitter), pitch changes, and tone (`MFCC` + vocal tension).
5. **Checks Age, Gender & Real-vs-Phone Liveness (`DeepFace` on GPU):** Uses fast PyTorch CUDA models in the background so the webcam stays smooth while estimating Age, Gender, and whether the face is real or a phone screen/photo replay.
6. **Optional Yes/No AI Brain (`Kev`):** Summarizes your live biometrics every few seconds into clean yes/no & mood decisions (`concealed_tension`, `needs_break_fatigue`, etc.).

> *Note: This is a research & self-awareness project, not a medical device or a lie detector.*

---

## Easy 3-Step Setup

You need **Python 3.11 or 3.12** and a webcam.

```powershell
# 1. Open the project folder and create a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install the app + test runner (plus mic support)
pip install -e ".[dev,audio]"

# 3. Optional: Install DeepFace (Age, Gender, Liveness, Auto-Profile)
pip install --no-deps deepface>=0.0.105 retina-face>=0.0.19
pip install requests gdown tqdm beautifulsoup4
```

*(Note: On your very first run with DeepFace Age & Gender, DeepFace automatically downloads and caches its model weights once into `C:\Users\<you>\.deepface\weights\`.)*

---

## All-In-One Command (Turn On Everything At Once!)

Want to launch **everything** — Webcam Micro-Emotions + Contactless Heartbeat/HRV + Sleepiness + Lip-Gated Voice + DeepFace Age/Gender + Anti-Spoofing + Saved Face Profile + Motion Magnification + Exposure Lock + Kev AI — in **one single command**? Run:

```powershell
.\.venv\Scripts\python.exe -m nonchalant_affect monitor --source 0 --all
```

*(Optional tip: If you also want live Kev yes/no decisions active inside `--all`, start Kev in a second terminal first using `uv run --extra serve python -m kev.serve --run jaredpalmer/kev-0.8b --port 8009`. Without that server running, `--all` still works smoothly and simply shows `Kev: offline`.)*

---

## Easy Commands by Feature

Don't need every feature at once? Pick the exact command you want:

| What You Want to Do | Simple Command |
| --- | --- |
| **Standard live webcam monitor** (Face + Pulse + Voice + Age/Gender + Liveness) | `python -m nonchalant_affect monitor --source 0` |
| **Run ALL features in one command** | `python -m nonchalant_affect monitor --source 0 --all` |
| **Save your face profile** (so future sessions skip the 20s warmup!) | `python -m nonchalant_affect monitor --source 0 --profile-name myname` |
| **Fast lightweight mode** (skips 1 GB Age/Gender models; keeps Liveness & Pulse) | `python -m nonchalant_affect monitor --source 0 --no-age-gender` |
| **Super lightweight CPU mode** (turns off all DeepFace models) | `python -m nonchalant_affect monitor --source 0 --no-deepface` |
| **No microphone / quiet mode** (camera only) | `python -m nonchalant_affect monitor --source 0 --no-audio` |
| **Test on a saved video file** | `python -m nonchalant_affect monitor --source path\to\video.mp4` |
| **Check Age, Gender & Liveness on one photo** | `python -m nonchalant_affect analyze-face --image photo.jpg` |
| **See emotion muscle waves amplified** (side-by-side window) | `python -m nonchalant_affect monitor --source 0 --magnify` |
| **Run the AI training sanity demo** (creates fake data & trains neural nets) | `python -m nonchalant_affect synth-demo --work-dir data\synth_demo` |
| **Print summary of a past session** | `python -m nonchalant_affect summarize-session --session-dir data\live_sessions\<folder>` |
| **Record a guided study session** (neutral / focus / poker-face phases) | `python -m nonchalant_affect collect --subject-id user_01` |
| **Run Kev yes/no AI on a saved session** | `python -m nonchalant_affect kev-decide --session-dir data\live_sessions\<folder> --save` |

---

## What Happens When You Run It?

### Keyboard Controls (While Webcam Window Is Open)
- Press **`q`** — Quit and automatically print/save your session summary.
- Press **`r`** — Reset & re-learn your 20-second calm baseline (handy if lighting changes!).
- Press **`m`** — Drop a manual event marker in your log (`events.csv`) whenever something interesting happens.

### Zero-Photo Privacy & Tiny Storage
Every run automatically saves clean numbers to `data/live_sessions/session_.../` and **never saves JPEG/PNG photos of your face**:
- `telemetry.csv` — Frame metrics (heartbeat BPM, HRV, facial muscle shifts, sleepiness, voice metrics, Age/Gender, liveness).
- `events.csv` — Only moments when your state noticeably changed or you pressed `m`.
- `summary.json` & `summary.txt` — Clean plain-text report printed when you press `q`.
- `data/subject_profiles.json` — Numeric-only face embedding + your resting baseline (no photos stored!).

---

## Verify Everything Works (Tests)

Run the built-in automated test suite (runs cleanly offline with zero camera required):

```powershell
pytest -v
```

---

## Further Reading & Pro Documentation

- **[Pro Engineering README](docs/PRO_README.md)** — Full signal processing math, neural network architectures (`AudioConv1DEncoder`, SSL contrastive pretraining, cross-attention), GPU concurrency, and complete CLI flag reference.
- **[Mathematical Formulas PDF (`math.pdf`)](math.pdf)** ([LaTeX source `math.tex`](math.tex)) — Complete typeset equations for rPPG, HRV, One-Euro filtering, MFCCs, fusion probabilities, and neural losses.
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
