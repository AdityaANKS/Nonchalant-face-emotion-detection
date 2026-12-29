# Kev / System One Decision Engine Guide

This project integrates **`jaredpalmer/kev`** (System One prefill-only decision model over `/v1/systemone`) as an optional, non-blocking semantic decision layer on top of our deterministic facial, rPPG, and vocal telemetry.

---

## Why Kev Fits Nonchalant Affect & Physiology

1. **Prefill-only speed (`output_tokens: 0`):** Instead of generating slow conversational explanations frame-by-frame, Kev scores structured `noul` (yes/no probability), `choice` (discrete state probabilities), and `score` (severity level) criteria directly from compact numeric readings (`5 s` rolling windows or post-session summaries).
2. **Background processing.** `AsyncKevMonitor` keeps only the latest pending window while a request is in flight. Inference shares system resources with the monitor, so frame rate and response time depend on hardware.
3. **Zero heavy dependency footprint:** `KevDecisionClient` communicates with `/v1/systemone` over Python's standard library (`urllib.request`), keeping `.venv` lightweight and avoiding PyTorch/CUDA version conflicts.

---

## 1. Start Local `kev.serve` (Optional External Microservice)

Start from the Nonchalant project root. If [Kev](https://github.com/jaredpalmer/kev) is already installed in the sibling folder, skip the clone. The server runs in its own Python environment.

```powershell
# Run once from the Nonchalant root if you do not have the sibling checkout
git clone https://github.com/jaredpalmer/kev.git ..\kev
cd ..\kev

# Start the local 0.8B server. Leave this terminal open.
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-0.8b --port 8009
```

You can also connect to any TypeSafe-compatible hosted `/v1/systemone` API using `--kev-url` and `--kev-api-key`.

---

For future starts use **Start Local Kev.cmd** in the Nonchalant folder. The live service binds to 127.0.0.1 on port 8009. Stop it with Ctrl+C in that terminal. **Start Full Desktop.cmd** preselects local Kev for live decisions. The standalone installer offers the same choice under **Options**.

The live `check_in` choice can suggest Happy, Excited, Surprised, Focused, Calm, Tense or Tired, or return uncertain. Accepting the suggestion is optional. Neither the activity report nor the **Stop session** action requests a generated summary.

Check [the local model endpoint](http://127.0.0.1:8009/v1/models) before launching another instance. On the development laptop, synthetic requests to Kev 0.8B took roughly 5–6 seconds on CPU. This measures response latency only. The service remains running when a monitoring session ends.

## 2. Live Webcam Monitoring with Kev (`monitor --kev`)

Activate this repo's virtual environment and pass `--kev`:

```powershell
.\.venv\Scripts\Activate.ps1
python -m nonchalant_affect monitor --source 0 --kev --kev-url http://127.0.0.1:8009 --kev-interval 5.0
```

CLI options on `monitor`:
- `--kev`: Enable background System One evaluation during live capture. No extra request is made on exit.
- `--kev-url`: Base URL for `kev.serve` or `/v1/systemone` API (default: `http://127.0.0.1:8009`).
- `--kev-model`: Model name passed in the request JSON (default: `kev-latest`).
- `--kev-api-key`: Optional Bearer token for hosted APIs.
- `--kev-interval`: Evaluation cadence in seconds (default: `5.0`).

What gets produced:
- **Live HUD overlay:** Displays the latest predicted `affect_state`, `concealed_tension`, `needs_break_fatigue`, and `strain_level`.
- **`telemetry.csv` & `events.csv`:** Adds `kev_state`, `kev_concealed_tension`, and `kev_needs_break` columns to logged frames and state transitions (no photos are saved).
- **Optional `--export-jsonl`:** Includes the `"kev"` dictionary per frame record.
- **`activity.txt`** is created only when recording is enabled. The stop summary is deterministic and independent of Kev.

---

## 3. Post-Session & Offline Decision Checks (`kev-decide`)

Evaluate a saved session folder (`summary.json` or `telemetry.csv`) or any plain-text biometric summary:

```powershell
# Query a running kev.serve server and save kev_decisions.json in the session directory
python -m nonchalant_affect kev-decide --session-dir data\live_sessions\<session_dir> --save

# Evaluate custom state text directly
python -m nonchalant_affect kev-decide --state-text "HR_delta_bpm=+9.5, suppression=0.72, perclos=0.08"

# Inspect exact /v1/systemone JSON payload without making an HTTP call
python -m nonchalant_affect kev-decide --state-text "HR_delta_bpm=+9.5, suppression=0.72" --print-payload
```

---

## Default Typed Questions (`DEFAULT_AFFECT_QUESTIONS`)

| Key | Type | Output Meaning |
| --- | --- | --- |
| `concealed_tension` | `noul` (`0..1`) | Probability that autonomic arousal (`ΔHR`, HRV drop) + suppressed micro-AUs indicate masked tension/stress |
| `needs_break_fatigue` | `noul` (`0..1`) | Probability that elevated `PERCLOS`, slow blinks, and/or yawning indicate drowsiness/fatigue |
| `vocal_stress_mismatch` | `noul` (`0..1`) | Probability that vocal micro-acoustics (`jitter_pct`, `pause_ratio`, strain) diverge from a calm visual appearance |
| `signal_trustworthy` | `noul` (`0..1`) | Probability that `rppg_snr_db`, calibration, and face tracking quality support reliable interpretation |
| `affect_state` | `choice` | Discrete class among `calm_neutral`, `focused_cognitive_load`, `suppressed_stress`, `drowsy_fatigued`, `subtle_positive` (plus calibrated class probabilities) |
| `strain_level` | `score` | Ordinal load/strain level across `minimal`, `mild`, `moderate`, `high` |
