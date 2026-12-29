# Working with this project

Continue desktop and monitoring feature development on `feature/nonchalant-desktop`, based on `main`. Keep `main` unchanged unless the user requests a merge or a different branch.

Use the local SpannerCG graph for Python code navigation and impact analysis.
From the repository root on Windows, run these commands with Node.js 22.16+
(use `npx` on other platforms).

- On a fresh checkout or after an interrupted build, run `npx.cmd -y @google-cloud/spannercg@0.1.19 index`.
- Before tracing code and after changing Python files, run `npx.cmd -y @google-cloud/spannercg@0.1.19 sync`.
- Find definitions and related tests with `npx.cmd -y @google-cloud/spannercg@0.1.19 query MultimodalAffectFuser`. Substitute the symbol of interest.
- Check freshness with `npx.cmd -y @google-cloud/spannercg@0.1.19 status`.

Keep the graph local in the ignored `.spannercg/` directory. Check the backend
before indexing on a new machine. If a shared backend is configured, avoid
publishing this checkout without the user's approval. Keep secrets, recordings,
subject profiles and model weights out of the graph. Verify inferred references
against source and run relevant tests.

## Code map

Start in `src/nonchalant_affect/apps/cli.py`. For live estimates, follow
`apps/live_monitor.py` through facial dynamics, rPPG and HRV, microphone
features and subject calibration into `fusion/inference.py`. Check
`apps/session_archive.py` for persistence and `decision/kev_client.py` for
optional AI decisions. Training code lives under `training/`.
