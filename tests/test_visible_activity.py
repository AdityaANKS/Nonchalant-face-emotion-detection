"""The desktop must show actions even with no calibration or reliable pulse."""
from dataclasses import replace
import numpy as np
import pytest

from nonchalant_affect.apps import live_monitor as live
from nonchalant_affect.apps.activity import actions, headline
from nonchalant_affect.apps.benchmark import synthetic
from nonchalant_affect.apps.insights import guidance
from nonchalant_affect.face.magnification import TemporalMotionMagnifier


@pytest.mark.parametrize("shapes,expected", [
    ({"mouthSmileLeft": .85, "mouthSmileRight": .92}, "Smiling"),
    ({"mouthSmileLeft": .28}, "Slight smile"),
    ({"mouthFrownLeft": .48}, "Frowning"),
    ({"eyeBlinkLeft": .92}, "One eye closed"),
    ({"eyeBlinkLeft": .92, "eyeBlinkRight": .92}, "Blinking"),
    ({"jawOpen": .82}, "Mouth open"),
    ({"browInnerUp": .8}, "Brows raised"),
    ({"cheekPuff": .7}, "Cheeks puffed"),
])
def test_expression_during_calibration(shapes, expected):
    rgb, obs = synthetic(0)
    obs.blendshapes = shapes
    step = live.AffectPipelineSession().step_frame(rgb, 0, face_obs=obs)
    assert not step.is_calibrated and step.pulse is None
    step.face_dynamics.expression_activity = .85
    assert expected in actions(step)
    assert expected in headline(step)
    assert "relax" not in guidance(step, 200, 110)[1].lower()
    assert not actions(replace(step, face_obs=replace(obs, detected=False)))


def test_desktop_uses_monitor_and_archives_actions(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from nonchalant_affect.apps.desktop import Monitor, Window, QApplication
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = Window()
    cfg = window.options.settings()
    assert not any(cfg[k] for k in ("save_session", "kev_enabled", "deepface_enabled"))
    rgb, obs = synthetic(0)
    obs.blendshapes = {"mouthSmileLeft": .95, "mouthSmileRight": .96}
    worker = Monitor(0, "eco", False, save_session=True, session_dir=tmp_path, outlines=True)
    window.worker = worker

    class Detector:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def detect(self, *args):
            return obs

    class Camera:
        released = False

        def isOpened(self):
            return True

        def set(self, *args):
            return True

        def get(self, key):
            return 30

        def read(self):
            return True, rgb[:, :, ::-1].copy()

        def release(self):
            self.released = True

    camera = Camera()
    monkeypatch.setattr(live.cv2, "VideoCapture", lambda source: camera)
    monkeypatch.setattr(live, "FacialDetector", Detector)
    monkeypatch.setattr(worker, "isInterruptionRequested", lambda: bool(worker.frames))
    live.run_live_monitor(headless=True, desktop=worker, **worker.options)
    assert camera.released
    window.tabs.setCurrentIndex(1)
    window.refresh()
    assert "Smiling" in window.activity.text()
    assert "Smiling" in window.details.toPlainText()
    assert "Smiling" in (tmp_path / "telemetry.csv").read_text()
    assert "Relax" not in window.calibration.text()
    assert (tmp_path / "summary.json").is_file()
    window.stopped()
    window.close()
    app.processEvents()


def test_latest_only_magnification_matches_fft():
    magnifier = TemporalMotionMagnifier()
    rng = np.random.default_rng(32)
    for _ in range(17):
        frame = rng.integers(0, 255, size=(24, 32, 3), dtype=np.uint8)
        result = magnifier.process_frame(frame)
    stack = np.stack(magnifier._frames)
    spectrum = np.fft.rfft(stack - stack.mean(axis=0), axis=0)
    f = np.fft.rfftfreq(len(stack), d=1/30)
    spectrum[(f < .8) | (f > 6)] = 0
    expected = np.clip(frame + np.fft.irfft(spectrum, n=len(stack), axis=0)[-1]*8, 0, 255)
    np.testing.assert_allclose(result, expected, atol=1.01)


def test_classic_monitor_explicit_modules(monkeypatch):
    from nonchalant_affect.apps.cli import main
    cfg = {}
    monkeypatch.setattr(live, "run_live_monitor", lambda **kwargs: cfg.update(kwargs))
    assert main(["monitor", "--source", "0", "--all", "--audio", "--deepface",
                 "--age-gender", "--profiles", "--save-session", "--kev"]) == 0
    assert all(cfg[key] for key in ("magnify", "lock_exposure", "enable_audio", "deepface_enabled",
                                    "deepface_age_gender", "deepface_recognition", "deepface_antispoof",
                                    "auto_load_profile", "save_session", "kev_enabled"))
    assert cfg["profile_name"] is None


def test_baseline_skips_big_smiles_but_tracks_them():
    session = live.AffectPipelineSession()
    rgb, obs = synthetic(0)
    obs.blendshapes = {"mouthSmileLeft": .95, "mouthSmileRight": .93}
    for i in range(25):
        step = session.step_frame(rgb, i / 30, face_obs=obs)
        assert "Smiling" in actions(step)
    assert not session.calibrator._au_samples
