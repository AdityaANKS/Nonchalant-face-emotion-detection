"""Unit and CLI integration tests for jaredpalmer/kev System One integration."""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from nonchalant_affect.apps.cli import main as cli_main
from nonchalant_affect.apps.live_monitor import AffectPipelineSession
from nonchalant_affect.apps.session_archive import SessionArchiver
from nonchalant_affect.config import PipelineConfig, SystemOneConfig
from nonchalant_affect.decision import (
    DEFAULT_AFFECT_QUESTIONS,
    AsyncKevMonitor,
    KevDecisionClient,
    KevDecisionResult,
    format_summary_state,
    format_window_state,
)
from nonchalant_affect.face.landmarker import FaceObservation
from nonchalant_affect.fusion.baseline import SubjectBaseline
from nonchalant_affect.fusion.inference import AffectEstimate


def _start_mock_system_one_server(
    answers_factory,
) -> tuple[ThreadingHTTPServer, List[Dict[str, Any]], int]:
    """Spin up an ephemeral local /v1/systemone mock HTTP server."""
    captured: List[Dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw_body)
            captured.append(
                {
                    "path": self.path,
                    "authorization": self.headers.get("Authorization"),
                    "payload": payload,
                }
            )
            resp = {
                "model": payload.get("model", "kev-latest"),
                "answers": answers_factory(payload),
                "usage": {"input_tokens": len(payload.get("state", "")), "output_tokens": 0},
            }
            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, captured, port


def _sample_answers(_payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "concealed_tension": {"type": "noul", "noul": 0.84},
        "needs_break_fatigue": {"type": "noul", "noul": 0.14},
        "vocal_stress_mismatch": {"type": "noul", "noul": 0.61},
        "signal_trustworthy": {"type": "noul", "noul": 0.92},
        "affect_state": {
            "type": "choice",
            "choice": "suppressed_stress",
            "probabilities": {
                "calm_neutral": 0.08,
                "focused_cognitive_load": 0.10,
                "suppressed_stress": 0.79,
                "drowsy_fatigued": 0.02,
                "subtle_positive": 0.01,
            },
        },
        "strain_level": {"type": "score", "score": "moderate"},
    }


def test_format_window_state_and_summary_state() -> None:
    baseline = SubjectBaseline(
        au_mean=np.zeros(17, dtype=np.float64),
        au_std=np.full(17, 0.04, dtype=np.float64),
        blink_rate_mean=14.0,
        hr_bpm_mean=68.0,
        hr_bpm_std=3.5,
        rmssd_ms_mean=48.0,
        sdnn_ms_mean=55.0,
        calibrated=True,
        sample_count=600,
        pitch_hz_mean=132.0,
        vocal_calibrated=True,
    )
    est = AffectEstimate(
        timestamp=25.0,
        state_label="Suppressed Stress / Concealed Arousal",
        arousal_score=0.74,
        valence_tendency=-0.28,
        suppression_mismatch_index=0.78,
        cognitive_load_score=0.45,
        confidence=0.88,
        hr_bpm=78.5,
        hr_delta_bpm=10.5,
        rmssd_ms=30.0,
        hrv_ratio=0.625,
        top_au_zscores={"AU24": 1.9, "AU4": 1.25},
        sleepiness_score=0.12,
        vocal_tension_score=0.58,
        pitch_hz=144.0,
        pitch_shift_semitones=1.5,
        is_speech=True,
        audio_source_label="self_speech",
    )

    win_txt = format_window_state(
        estimates=[est],
        baseline=baseline,
        perclos=0.06,
        avg_blink_duration_ms=145.0,
        yawn_active=False,
        blink_rate_per_min=11.0,
        snr_db=7.5,
        jitter_pct=1.4,
        pause_ratio=0.22,
    )
    assert "78.5" in win_txt
    assert "10.5" in win_txt or "+10.5" in win_txt
    assert "AU24" in win_txt
    assert "0.78" in win_txt

    summary_dict = {
        "duration_s": 60.0,
        "total_logged_samples": 300,
        "baseline": {"calibrated": True, "hr_bpm_mean": 68.0, "rmssd_ms_mean": 48.0},
        "physiology": {
            "hr_median_bpm": 77.0,
            "hr_max_bpm": 83.0,
            "rmssd_median_ms": 31.0,
            "rppg_snr_median_db": 7.1,
            "valid_hr_fraction": 0.94,
        },
        "vocal": {
            "self_speech_fraction": 0.35,
            "surround_noise_fraction": 0.05,
            "max_vocal_tension": 0.62,
            "jitter_median_pct": 1.35,
        },
        "state_breakdown": [
            {"state_label": "Suppressed Stress / Concealed Arousal", "percent": 55.0, "approx_seconds": 33.0},
            {"state_label": "Calm / Baseline Neutral", "percent": 45.0, "approx_seconds": 27.0},
        ],
        "peak_aus": [{"au": "AU24", "peak_z_sd": 2.4, "timestamp_s": 31.2}],
        "events": [{"event_type": "expression_change", "timestamp_s": 28.0}],
    }
    sum_txt = format_summary_state(summary_dict)
    assert "77.0" in sum_txt
    assert "AU24" in sum_txt
    assert "Suppressed Stress" in sum_txt


def test_kev_client_posts_systemone_schema_and_parses_answers() -> None:
    server, captured, port = _start_mock_system_one_server(_sample_answers)
    try:
        cfg = SystemOneConfig(
            enabled=True,
            base_url=f"http://127.0.0.1:{port}",
            model="kev-0.8b",
            api_key="secret-token-123",
            timeout_s=2.0,
        )
        client = KevDecisionClient(cfg)
        res = client.decide("HR_bpm=78.5 delta=+10.5 suppression=0.78", timestamp=12.5)

        assert res.ok is True
        assert res.error == ""
        assert res.timestamp == pytest.approx(12.5)
        assert res.model == "kev-0.8b"
        assert res.nouls["concealed_tension"] == pytest.approx(0.84)
        assert res.nouls["needs_break_fatigue"] == pytest.approx(0.14)
        assert res.choices["affect_state"] == "suppressed_stress"
        assert res.choice_probs["affect_state"]["suppressed_stress"] == pytest.approx(0.79)
        assert res.scores["strain_level"] == "moderate"

        assert len(captured) == 1
        req = captured[0]
        assert req["path"] == "/v1/systemone"
        assert req["authorization"] == "Bearer secret-token-123"
        assert req["payload"]["model"] == "kev-0.8b"
        assert set(req["payload"]["questions"].keys()) == set(DEFAULT_AFFECT_QUESTIONS.keys())
    finally:
        server.shutdown()
        server.server_close()


def test_kev_client_graceful_failure_when_server_unreachable() -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    dead_port = int(sock.getsockname()[1])
    sock.close()

    cfg = SystemOneConfig(
        enabled=True,
        base_url=f"http://127.0.0.1:{dead_port}",
        timeout_s=0.4,
    )
    res = KevDecisionClient(cfg).decide("HR_bpm=72.0")
    assert res.ok is False
    assert res.error != ""


def test_async_kev_monitor_nonblocking_worker() -> None:
    server, captured, port = _start_mock_system_one_server(_sample_answers)
    cfg = SystemOneConfig(
        enabled=True,
        base_url=f"http://127.0.0.1:{port}",
        model="kev-latest",
        eval_interval_s=3.0,
        timeout_s=2.0,
    )
    worker = AsyncKevMonitor(cfg)
    worker.start()
    try:
        worker.submit_if_due(10.0, "HR_bpm=79.0 suppression=0.80")
        deadline = time.monotonic() + 2.5
        latest = None
        while time.monotonic() < deadline:
            latest = worker.latest()
            if latest is not None:
                break
            time.sleep(0.02)

        assert latest is not None
        assert latest.ok is True
        assert latest.choices["affect_state"] == "suppressed_stress"
        assert len(captured) == 1
    finally:
        worker.stop()
        server.shutdown()
        server.server_close()


def test_session_archiver_records_kev_columns_without_photos(tmp_path: Path) -> None:
    cfg = PipelineConfig()
    cfg.calibration.duration_seconds = 0.5
    cfg.calibration.min_valid_samples = 5

    session = AffectPipelineSession(config=cfg, detector=None)
    sdir = tmp_path / "kev_sess"
    archiver = SessionArchiver(sdir, telemetry_interval_s=0.1, event_cooldown_s=0.4)

    kev_res = KevDecisionResult(
        timestamp=1.0,
        model="kev-0.8b",
        state_text="ok",
        nouls={"concealed_tension": 0.77, "needs_break_fatigue": 0.11},
        choices={"affect_state": "suppressed_stress"},
        choice_probs={"affect_state": {"suppressed_stress": 0.77}},
        scores={"strain_level": "moderate"},
        latency_ms=14.0,
        ok=True,
        error="",
    )

    for i in range(25):
        frame_rgb = np.full((120, 160, 3), 130, dtype=np.uint8)
        obs = FaceObservation(detected=True, landmarks_xy=None, blendshapes={}, bbox_xywh=(20, 20, 100, 90))
        step = session.step_frame(frame_rgb, i / 30.0, face_obs=obs)
        archiver.record_frame(step=step, baseline=session.baseline, frame_idx=i, kev_result=kev_res)

    archiver.finalize(session.baseline)
    tel_df = pd.read_csv(sdir / "telemetry.csv")
    assert "kev_state" in tel_df.columns
    assert "kev_concealed_tension" in tel_df.columns
    assert "kev_needs_break" in tel_df.columns
    assert (tel_df["kev_state"] == "suppressed_stress").any()
    assert list(sdir.rglob("*.jpg")) == []
    assert list(sdir.rglob("*.png")) == []


def test_cli_kev_decide_print_payload_and_save(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_payload = cli_main(["kev-decide", "--state-text", "HR_delta=+8.2, AU24_z=+2.1", "--print-payload"])
    assert rc_payload == 0
    payload_out = json.loads(capsys.readouterr().out)
    assert payload_out["state"] == "HR_delta=+8.2, AU24_z=+2.1"
    assert "concealed_tension" in payload_out["questions"]

    sdir = tmp_path / "saved_sess"
    sdir.mkdir()
    (sdir / "summary.json").write_text(
        json.dumps(
            {
                "duration_s": 30.0,
                "total_logged_samples": 150,
                "baseline": {"calibrated": True, "hr_bpm_mean": 70.0},
                "physiology": {"hr_median_bpm": 76.0, "rmssd_median_ms": 34.0},
                "vocal": {"self_speech_fraction": 0.25, "max_vocal_tension": 0.45},
                "state_breakdown": [{"state_label": "Cognitive Load / Deep Focus", "percent": 70.0, "approx_seconds": 21.0}],
                "peak_aus": [{"au": "AU4", "peak_z_sd": 1.8, "timestamp_s": 14.0}],
                "events": [],
            }
        ),
        encoding="utf-8",
    )

    server, captured, port = _start_mock_system_one_server(_sample_answers)
    try:
        rc_live = cli_main(
            [
                "kev-decide",
                "--session-dir",
                str(sdir),
                "--kev-url",
                f"http://127.0.0.1:{port}",
                "--save",
            ]
        )
        assert rc_live == 0
        out_json = json.loads(capsys.readouterr().out)
        assert out_json["ok"] is True
        assert out_json["choices"]["affect_state"] == "suppressed_stress"
        saved_file = sdir / "kev_decisions.json"
        assert saved_file.exists()
        assert len(captured) == 1
    finally:
        server.shutdown()
        server.server_close()
