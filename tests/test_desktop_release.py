"""Regression tests for the desktop pipeline without accessing sensors."""
import subprocess
import sys
from time import time

import pytest

from nonchalant_affect.apps import cli, live_monitor
from nonchalant_affect.apps.performance import Governor
from nonchalant_affect.apps.insights import Feedback, guidance
from nonchalant_affect.apps.benchmark import compare, synthetic
from nonchalant_affect import private_store


def test_cli_lazy_imports():
    subprocess.run([sys.executable, "-c",
                    "import sys;sys.path.insert(0,'src');from nonchalant_affect.apps import main;"
                    "assert not {'torch','cv2','pandas','scipy'}.intersection(sys.modules)"], check=True)


@pytest.mark.parametrize("extra", [[], ["--all"]])
def test_no_implicit_consent(monkeypatch, extra):
    settings = {}
    monkeypatch.setattr(live_monitor, "run_live_monitor", lambda **kw: settings.update(kw))
    cli.main(["monitor", *extra])
    for key in ("enable_audio", "save_session", "deepface_enabled", "deepface_recognition",
                "kev_enabled", "deepface_age_gender"):
        assert not settings[key]


def test_auto_load_hysteresis():
    governor = Governor("auto")
    governor.limited = False
    for t, cost, name in [(5, .04, "eco"), (10, .023, "eco"), (15, .01, "balanced")]:
        governor.observe(cost, t)
        assert governor.name == name
    governor = Governor("research")
    governor.observe(.08, 10)
    assert governor.name == "research"


def test_hrv_cadence_and_reset():
    session = live_monitor.AffectPipelineSession()
    short, long = set(), set()
    for i in range(365):
        t = i / 20
        rgb, obs = synthetic(t)
        step = session.step_frame(rgb, t, face_obs=obs)
        short.add(session._last_rppg_eval_t)
        long.add(session._last_hrv_t)
    assert len(short) > 20
    assert sorted(long)[1:] == [10, 15]
    assert step.hrv.is_valid and abs(step.estimate.hr_bpm - 72) < 3
    assert step.hrv.rmssd_ms is not None
    assert guidance(step, 200, 100)[0] == "Good"
    assert guidance(step, 200, 5)[0] == "Low light"
    obs.tracked_faces_count = 2
    assert guidance(step, 200, 100)[0] == "Multiple faces"
    obs.detected = False
    step = session.step_frame(rgb, 22, face_obs=obs)
    assert step.pulse is None and step.hrv is None and step.estimate.hr_bpm is None
    session.recalibrate()
    assert session._long_hrv is None and not session.baseline.calibrated


def test_feedback_is_supervised_and_reversible():
    memory = Feedback()
    for i in range(3):
        memory.add("Focused", [i / 10])
    assert memory.recall([.1]) == "Focused"
    assert memory.recall([.9]) is None
    memory.undo()
    assert memory.recall([.1]) is None
    memory.add("Calm", [.1])
    assert memory.recall([.1]) is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows user-bound storage")
def test_user_bound_storage(tmp_path):
    file = tmp_path / "feedback.dpapi"
    memory = Feedback(file)
    memory.add("Focused", [.2])
    assert b"Focused" not in file.read_bytes()
    assert Feedback(file).rows == memory.rows
    private_store.write(file, [[time() - 31 * 86400, "Old", [.1]]])
    assert not Feedback(file).rows and not file.exists()


def test_validation_counts_dropouts_and_bias():
    out = compare([(0, 73, None), (1, None, 42)],
                  [{"timestamp_s": 0, "bpm": 72}, {"timestamp_s": 1, "bpm": 75, "rmssd_ms": 45},
                   {"timestamp_s": 8, "bpm": 80}])
    assert out["bpm"]["coverage"] == pytest.approx(1 / 3)
    assert out["bpm"]["mae"] == 1
    assert out["rmssd_ms"]["bias"] == -3
    with pytest.raises(ValueError):
        compare([], [{"timestamp_s": 0, "bpm": "nan"}])


def test_desktop_without_camera(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    from nonchalant_affect.apps.desktop import QApplication, Window, Monitor
    from PySide6.QtGui import QImage
    app = QApplication.instance() or QApplication([])
    window = Window()
    assert window.worker is None and not window.audio.isChecked()
    assert not window.remember.isChecked()
    window.worker = Monitor(0, "auto", False)
    image = QImage(320, 240, QImage.Format_RGB888)
    image.fill(0)
    window.worker.frames.append((image, None, ("Multiple faces", "Paused"), "eco", 30, 4))
    window.refresh()
    assert not window.tags[0].isEnabled()
    session = live_monitor.AffectPipelineSession()
    rgb, obs = synthetic(0)
    step = session.step_frame(rgb, 0, face_obs=obs)
    step.is_calibrated = True
    step.estimate.hr_bpm = 72
    window.worker.frames.append((image, step, ("Good", "Ready"), "eco", 30, 6))
    window.refresh()
    window.tags[0].click()
    assert window.feedback.rows[0][1] == "Calm"
    window.stopped()
    assert not window.feedback.rows
    window.close()
    app.processEvents()


def test_independent_annotations(tmp_path):
    from nonchalant_affect.apps.validation import validate
    telemetry = tmp_path / "telemetry.csv"
    ref = tmp_path / "annotations.csv"
    telemetry.write_text("timestamp_s,state_label,calibrated,hr_bpm,rppg_stale,AU1_raw\n"
                         "0,a,False,70,True,.1\n1,b,True,73,False,.3\n")
    ref.write_text("timestamp_s,state_label,hr_bpm,condition,AU1_raw\n"
                   "0,a,69,dim,.2\n1.1,b,72,bright,.3\n2,c,78,dim,.4\n")
    out = validate(telemetry, ref)
    assert out["overall"]["state_label"]["matched"] == 1
    assert out["overall"]["hr_bpm"]["matched"] == 1
    assert out["condition=dim"]["AU1_raw"]["mae"] == pytest.approx(.1)
    assert out["condition=bright"]["state_label"]["agreement"] == 1
    with pytest.raises(ValueError):
        validate(telemetry, telemetry)
