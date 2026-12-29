# Run from the project root, using CPython 3.12 (includes msilib).
$ErrorActionPreference = "Stop"
$python = "build/desktop/Scripts/python.exe"
if (!(Test-Path $python)) {
    uv venv build/desktop --python 3.12
}
uv pip install --python $python -r packaging_windows/requirements.txt
if ($LASTEXITCODE) { throw "Dependency installation failed" }
& $python -m PyInstaller --windowed --onedir --name Nonchalant --specpath build --paths src --collect-all mediapipe --hidden-import matplotlib.backends.backend_agg --distpath dist/v0.3.2 --exclude-module torch --add-data "$PWD/models/face_landmarker.task;models" --add-data "$PWD/LICENSE;." src/nonchalant_affect/apps/desktop.py
if ($LASTEXITCODE) { throw "Bundling failed" }
$test = Start-Process -FilePath "dist/v0.3.2/Nonchalant/Nonchalant.exe" -ArgumentList "--self-test" -WindowStyle Hidden -PassThru -Wait
if ($test.ExitCode) { throw "Frozen app self-test failed" }
& $python packaging_windows/installer.py
if ($LASTEXITCODE) { throw "Installer generation failed" }
