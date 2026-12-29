# Mathematical reference audit

The [revised source](../mathematical_formulation_and_signal_processing_reference.tex) and [rendered reference](../Mathematical%20Formulation%20and%20Signal-Processing%20Reference.pdf) describe the estimator implementation at `d47a520`. The audit changed the documentation and added tests. Runtime thresholds and model behavior are unchanged.

## Findings by section

| Section | Finding and correction | Implementation to compare |
| --- | --- | --- |
| 1 | A model signal-to-noise ratio, a passband ratio and a peak concentration measure can rank signals differently. Each proof now identifies the relevant quantity. | [Signal projections](../src/nonchalant_affect/rppg/signal.py) |
| 2.1 | Inverse-variance optimality assumes fixed weights and uncorrelated errors. The camera uses quality-dependent weights with a separate zero-weight fallback. | [ROI extraction](../src/nonchalant_affect/rppg/roi.py) |
| 2.2–2.3 | Raw RGB and normalized chrominance respond differently to illumination. In the equal-noise model the amplitude ratio tends to 1 in high noise. The matched coefficient is signed and generally different. A canceled noiseless trace has undefined SNR. | [Pulse extraction](../src/nonchalant_affect/rppg/signal.py) |
| 2.4 | The bandpass has six poles per pass. Its largest radius is 0.950254. The single-pass delay at the lower edge is about 0.891 s. Zero phase still permits peak movement. The FFT masks preserve real reconstruction. | [SciPy filter design](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html) |
| 2.5 | The stationary expectation and the finite-record identity differ by endpoint terms. The finite bound RMSSD ≤ 2 SDNN holds without stationarity. The interval filter uses a fraction of the median. A 20 s window contains less than one 0.04 Hz cycle. | [Interval calculations](../src/nonchalant_affect/rppg/hrv.py), [LF/HF interpretation](https://pmc.ncbi.nlm.nih.gov/articles/PMC3576706/) |
| 2.6 | A maximum over seven correlated lags cannot use a single-lag Fisher null law. If the seven correlations converge to zero, the probability of passing the −0.25 cutoff approaches one. This gate alone detects extreme disagreement. | [ROI coherence](../src/nonchalant_affect/rppg/signal.py) |
| 3 | The adaptive smoother bounds mean sample age. Frame correlation changes PERCLOS variance. Spatial blur alters magnification gain and clipping can change the mean. | [Smoothing](../src/nonchalant_affect/face/smoothing.py), [eye closure](../src/nonchalant_affect/face/action_units.py), [magnification](../src/nonchalant_affect/face/magnification.py) |
| 4 | The EMA settles in eligible updates. Corrected the floor invariant, autocorrelation assumptions and off-grid parabolic bias. The octave rule is heuristic. Jitter and shimmer are frame-level proxies. | [Audio features](../src/nonchalant_affect/audio/features.py) |
| 5.1 | Including ordinary deviation changes MAD robustness. The maximum saturation error on [−2, 2] is about 0.070924. | [Baseline](../src/nonchalant_affect/fusion/baseline.py) |
| 5.2 | Added missing-modality branches, component clipping, override rules and all six score formulas. Predictive entropy measures dispersion. Calibration requires observations. | [Fusion](../src/nonchalant_affect/fusion/inference.py) |
| 5.3 | Reconstruction MSE averages over 20 features as well as positions. Mask-dependent predictions invalidate the original unbiasedness argument. The unit-scale Smooth L1 derivative is signed. The training head defaults to five labels. | [SSL](../src/nonchalant_affect/training/ssl_pretrain.py), [training](../src/nonchalant_affect/training/multimodal_model.py) |
| 6 | Specified SQI floors and positive-weight equality, normalized LMS target, conditions for Kalman guarantees, forward-only live inference, tie handling and the all-label conformal fallback. | [Tracker](../src/nonchalant_affect/rppg/kalman.py), [calibration and HMM](../src/nonchalant_affect/fusion/calibration_and_hmm.py) |
| 7 | Convexity alone does not ensure a finite temperature optimum. Corrected window counts, FFT length, attention cost, biquad sensitivities and numerical guard assumptions. A fixed sampling grid has no random-sampling confidence guarantee. | [Numerical checks](../tests/test_reference_math.py), [embedding cache](../src/nonchalant_affect/face/deepface_engine.py) |

## Reproduce the review

From the checkout root with the project environment installed, run the following in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_reference_math.py tests/test_math_reference_extensions.py
.\.venv\Scripts\python.exe -m pytest -q
New-Item -ItemType Directory -Force build/math-check | Out-Null
tectonic --keep-logs -o build/math-check mathematical_formulation_and_signal_processing_reference.tex
```

The nine added tests cover raw color response, interpolation dropouts, pole sensitivity and delay, half-power selection, finite interval identities, adaptive smoothing, conformal ranks and ties, overlap counts, and deterministic subsampling. The full run passed 87 tests. The compiled document has 23 pages.

## Remaining empirical questions

1. How often do pulse quality and liveness gates accept interference? Evaluate the whole pipeline on labeled recordings. In a diagnostic simulation using 1,000 pairs of independent Gaussian sequences at each of 300 and 1,200 samples, every pair passed the correlation gate alone. The simulation used NumPy seed 42, a rectangular 0.72–3 Hz real-FFT mask at 30 Hz, and Pearson correlations at lags −3 to 3. This does not measure the full liveness system.
2. How accurately do webcam pulse intervals track a synchronized reference? Measure interval error, rejection rates and agreement across subjects, devices and movements. A short spectral ratio alone cannot answer this.
3. Do confidence scores match observed frequencies? Fit calibration separately from model training and test on held-out people. Evaluate visible actions separately from self-reports. The rank guarantee requires exchangeability.
4. How much time does caching save on each device? Measure hit rates, latency and embedding differences on actual inputs. A thumbnail RMS threshold cannot certify a full-resolution distance bound.
