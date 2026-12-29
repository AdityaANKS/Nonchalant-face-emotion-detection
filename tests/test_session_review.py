"""Session summaries use only observed intervals, with or without a model server."""
import pytest

from nonchalant_affect.apps.session_review import SessionReview


def test_smile_is_one_event_across_strength_and_short_dropout():
    report = SessionReview()
    for i, action in enumerate(["Slight smile", "Smiling", "Smiling", "", "Smiling", "Smiling"]):
        report.observe(i * .05, [action] if action else [], True, 72)
    assert report.counts == {"Smiling": 1}
    assert report.seconds["Smiling"] == pytest.approx(.25)
    report.observe(.6, [], True)
    report.observe(.7, ["Smiling"], True)
    report.observe(.9, ["Smiling"], True)
    assert report.counts["Smiling"] == 2
    assert report.seconds["Smiling"] == pytest.approx(.45)


def test_visibility_and_weighted_pulse_ignore_gaps():
    review = SessionReview()
    review.observe(8, ["Smiling"], True, 60)
    review.observe(8.2, ["Smiling"], True, 90)
    review.observe(8.3, ["Smiling"], False, 140)
    review.observe(8.6, [], True, 120)
    review.observe(20, [], True, float("nan"))
    review.observe(20.1, [], True)
    assert review.average == pytest.approx(70)
    assert review.pulse_seconds == pytest.approx(.3)
    assert review.tracked == pytest.approx(.4)
    assert review.elapsed == pytest.approx(12.1)
    assert review.counts == {"Smiling": 1}


def test_no_face_empty_and_limited_timeline():
    review = SessionReview()
    assert "No usable face tracking" in review.text()
    for i in range(100):
        review.observe(i/10, [], False, marker=True)
    assert review.markers == 100 and len(review.timeline) == 12
    assert review.average is None
    assert "Unavailable" in review.text()


def test_review_opens_after_stop_and_can_be_reopened(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    from nonchalant_affect.apps.desktop import QApplication, Window, Monitor
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = Window()
    window.worker = Monitor(0, "auto", False)
    review = window.worker.review = SessionReview()
    review.observe(0, ["Smiling"], True)
    review.observe(.3, ["Smiling"], True)
    window.stopped()
    assert window.dialog and window.report is review and not window.worker
    window.dialog.accept()
    window.review_button.click()
    assert window.dialog is not None
    window.dialog.accept()
    assert not list(tmp_path.rglob("activity.txt"))
    window.close()
    app.processEvents()


def test_kev_suggestions_require_confirmation_and_expire(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtGui import QImage
    from nonchalant_affect.apps.desktop import QApplication, Window, Monitor
    from nonchalant_affect.apps.desktop_style import FEELINGS, FeelingDialog
    from nonchalant_affect.apps.benchmark import synthetic
    from nonchalant_affect.apps.live_monitor import AffectPipelineSession
    from nonchalant_affect.decision.kev_client import KevDecisionResult, DEFAULT_AFFECT_QUESTIONS
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    w = Window()
    assert {"Happy", "Excited", "Sad", "Angry", "Anxious"} <= set(FEELINGS)
    assert "happy" in DEFAULT_AFFECT_QUESTIONS["check_in"]["criteria"]
    chooser = FeelingDialog(w)
    chooser.choose("Hopeful")
    assert chooser.choice == "Hopeful"
    w.worker = Monitor(0, "eco", False, kev_enabled=True)
    frame, face = synthetic(0)
    step = AffectPipelineSession().step_frame(frame, 0, face_obs=face)
    step.is_calibrated = True
    image = QImage(80, 64, QImage.Format_RGB888)
    image.fill(0)

    def feed(t, answer):
        w.worker.kev = KevDecisionResult(1, "test", "", choices={"check_in": answer})
        w.worker.frames.append((image, step, ("Sampling", "Testing"), "eco", 30, t))
        w.refresh()

    feed(2, "happy")
    assert w.pending_feeling == "Happy" and not w.feedback.rows
    feed(10, "happy")
    assert w.pending_feeling is None
    feed(3, "uncertain")
    assert w.pending_feeling is None
    feed(4, "happy")
    w.suggestion.click()
    assert w.feedback.rows[0][1] == "Happy"
    w.stopped()
    w.close()
    app.processEvents()


def test_live_check_in_is_not_anchored_to_previous_state():
    from nonchalant_affect.apps.benchmark import synthetic
    from nonchalant_affect.apps.live_monitor import AffectPipelineSession
    from nonchalant_affect.decision.kev_client import format_window_state
    session = AffectPipelineSession()
    rgb, obs = synthetic(0)
    step = session.step_frame(rgb, 0, face_obs=obs)
    step.estimate.state_label = "Calm / Baseline Neutral"
    step.estimate.age_estimate = 30
    state = format_window_state([step.estimate], session.baseline, observed_actions=("Smiling",))
    assert "Visible expression: Smiling" in state
    assert "RuleState" not in state and "age=" not in state
