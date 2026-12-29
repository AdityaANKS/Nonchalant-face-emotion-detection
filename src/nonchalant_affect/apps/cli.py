"""Command-line interface uniting live monitoring, SSL/multimodal training, and data collection."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nonchalant-affect",
        description="Subtle/nonchalant facial emotion + rPPG pulse/HRV analysis toolkit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("desktop", help="Open the private desktop monitor.")
    validate = sub.add_parser("validate", help="Compare telemetry with timestamped independent annotations")
    validate.add_argument("--telemetry", required=True)
    validate.add_argument("--reference", required=True)
    bench = sub.add_parser("benchmark", help="Benchmark synthetic signals or a local video.")
    bench.add_argument("--video")
    bench.add_argument("--reference", help="Reference CSV aligned to video time")
    bench.add_argument("--preset", choices=["auto", "eco", "balanced", "research"], default="auto")
    bench.add_argument("--seconds", type=int, default=35)

    # Path 1: Live monitor
    p_mon = sub.add_parser("monitor", help="Run real-time webcam or video-file affect + rPPG + voice monitor.")
    p_mon.add_argument("--preset", choices=["auto", "eco", "balanced", "research"], default="auto")
    p_mon.add_argument("--audio", action="store_true", help="Enable the microphone")
    p_mon.add_argument("--save-session", action="store_true", help="Write unencrypted telemetry and summaries")
    p_mon.add_argument("--age-gender", action="store_true")
    p_mon.add_argument("--deepface", action="store_true", help="Enable optional liveness models")
    p_mon.add_argument("--profiles", action="store_true", help="Match saved profiles. Enroll with --profile-name.")
    p_mon.add_argument("--source", default="0", help="Webcam index (0) or path to video file.")
    p_mon.add_argument("--calibration-sec", type=float, default=20.0, help="Neutral baseline duration in seconds.")
    p_mon.add_argument("--method", default="hybrid", choices=["hybrid", "pos", "ycgco_cg", "chrom"])
    p_mon.add_argument("--backend", default="auto", choices=["auto", "mediapipe", "yunet", "retinaface", "bbox"])
    p_mon.add_argument("--model-path", default="models/face_landmarker.task")
    p_mon.add_argument("--export-jsonl", default=None, help="Optional JSONL telemetry output path.")
    p_mon.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window.")
    p_mon.add_argument("--magnify", action="store_true", help="Display side-by-side motion-magnified view.")
    p_mon.add_argument("--no-audio", action="store_true", help="Disable live microphone vocal analysis.")
    p_mon.add_argument("--audio-device", default=None, help="Optional microphone index or name.")
    p_mon.add_argument("--no-save-session", action="store_true", help="Disable automatic telemetry + event + summary saving.")
    p_mon.add_argument("--session-dir", default=None, help="Directory for telemetry.csv, events.csv, and deterministic summary.")
    p_mon.add_argument("--fusion-ckpt", default=None, help="Optional trained multimodal fusion .pt checkpoint for GPU inference.")
    p_mon.add_argument("--lock-exposure", action="store_true", help="Attempt locking camera auto-exposure for cleaner rPPG.")
    p_mon.add_argument(
        "--all",
        action="store_true",
        help="Enable magnification, exposure lock and available fusion checkpoint. Sensitive features still require explicit flags.",
    )
    p_mon.add_argument("--no-deepface", action="store_true", help="Disable DeepFace Age, Gender, MiniFASNet, and profile matching.")
    p_mon.add_argument("--no-age-gender", action="store_true", help="Skip DeepFace Age & Gender models (keep MiniFASNet + embeddings).")
    p_mon.add_argument("--no-antispoof", action="store_true", help="Disable DeepFace MiniFASNet presentation-attack detection.")
    p_mon.add_argument("--no-profiles", action="store_true", help="Disable face-embedding baseline profile auto-loading/saving.")
    p_mon.add_argument("--profile-db", default="data/subject_profiles.dpapi", help="Windows DPAPI path for embedding + SubjectBaseline profiles.")
    p_mon.add_argument("--profile-name", default=None, help="Optional profile ID label to enroll/update (e.g. aditya).")
    p_mon.add_argument("--deepface-device", default="auto", choices=["auto", "cuda", "cpu"], help="Execution device for DeepFace models.")
    p_mon.add_argument("--kev", action="store_true", help="Send numeric observations to --kev-url for decisions.")
    p_mon.add_argument("--kev-url", default="http://127.0.0.1:8009", help="Base URL for kev.serve or /v1/systemone API.")
    p_mon.add_argument("--kev-model", default="kev-latest", help="Model identifier sent to /v1/systemone.")
    p_mon.add_argument("--kev-api-key", default=None, help="Optional Bearer token for hosted /v1/systemone endpoints.")
    p_mon.add_argument("--kev-interval", type=float, default=5.0, help="Evaluation cadence in seconds for live Kev updates.")

    # Path 3: Guided data collection
    p_col = sub.add_parser("collect", help="Run guided protocol recorder for neutral/cognitive/concealed affect data.")
    p_col.add_argument("--subject-id", required=True, help="Participant identifier.")
    p_col.add_argument("--output-dir", default="data/sessions")
    p_col.add_argument("--camera", type=int, default=0)
    p_col.add_argument("--fps", type=float, default=30.0)
    p_col.add_argument("--audio", action="store_true", help="Record microphone audio to audio.wav")
    p_col.add_argument("--no-audio", action="store_true", help="Disable microphone audio.wav recording.")
    p_col.add_argument("--audio-device", default=None, help="Optional microphone index or name.")

    p_exp = sub.add_parser("extract-session", help="Convert collected session into Path 2 training windows.")
    p_exp.add_argument("--session-dir", required=True)
    p_exp.add_argument("--output-dir", default="data/processed")
    p_exp.add_argument("--external-hr-csv", default=None, help="Optional contact HR CSV (timestamp_s,hr_bpm).")
    p_exp.add_argument("--backend", default="auto", choices=["auto", "mediapipe", "yunet", "retinaface", "bbox"])

    # Path 2: SSL + Multimodal training
    p_ssl = sub.add_parser("pretrain-ssl", help="Self-supervised pretraining on unlabeled facial AU sequences.")
    p_ssl.add_argument("--manifest", required=True)
    p_ssl.add_argument("--out", default="models/ssl_encoder.pt")
    p_ssl.add_argument("--epochs", type=int, default=15)
    p_ssl.add_argument("--batch-size", type=int, default=16)
    p_ssl.add_argument("--lr", type=float, default=1e-3)

    p_trn = sub.add_parser("train-fusion", help="Train cross-modal attention network (AU + rPPG).")
    p_trn.add_argument("--manifest", required=True)
    p_trn.add_argument("--out", default="models/multimodal_fusion.pt")
    p_trn.add_argument("--ssl-ckpt", default=None)
    p_trn.add_argument("--epochs", type=int, default=20)
    p_trn.add_argument("--batch-size", type=int, default=16)
    p_trn.add_argument("--lr", type=float, default=1e-3)

    p_demo = sub.add_parser("synth-demo", help="Generate synthetic data, run SSL pretraining, and train fusion model.")
    p_demo.add_argument("--work-dir", default="data/synth_demo")
    p_demo.add_argument("--epochs-ssl", type=int, default=8)
    p_demo.add_argument("--epochs-fusion", type=int, default=12)

    p_sum = sub.add_parser("summarize-session", help="Generate non-AI deterministic summary from a saved live session.")
    p_sum.add_argument("--session-dir", required=True)

    p_cmp = sub.add_parser("compare-sessions", help="Compare biometric & affect trends across two or more saved sessions.")
    p_cmp.add_argument("--sessions", nargs="+", required=True, help="Two or more saved session directories.")
    p_cmp.add_argument("--json", action="store_true", help="Print structured JSON comparison.")

    p_prof = sub.add_parser("profiles", help="List enrolled zero-photo subject baseline profiles.")
    p_prof.add_argument("--profile-db", default="data/subject_profiles.dpapi")

    p_kev = sub.add_parser("kev-decide", help="Evaluate saved summary or custom state via jaredpalmer/kev System One API.")
    p_kev.add_argument("--session-dir", default=None, help="Saved session directory containing summary.json or telemetry.csv.")
    p_kev.add_argument("--state-text", default=None, help="Direct plain-text state block to evaluate.")
    p_kev.add_argument("--kev-url", default="http://127.0.0.1:8009", help="Base URL for kev.serve or /v1/systemone API.")
    p_kev.add_argument("--kev-model", default="kev-latest", help="Model identifier sent to /v1/systemone.")
    p_kev.add_argument("--kev-api-key", default=None, help="Optional Bearer token for hosted /v1/systemone endpoints.")
    p_kev.add_argument("--print-payload", action="store_true", help="Print the System One JSON request without sending HTTP.")
    p_kev.add_argument("--save", action="store_true", help="Write kev_decisions.json inside --session-dir.")

    p_df = sub.add_parser("analyze-face", help="Run DeepFace Age, Gender, MiniFASNet liveness, & profile match on an image.")
    p_df.add_argument("--image", required=True, help="Path to an input image file.")
    p_df.add_argument("--backend", default="auto", choices=["auto", "mediapipe", "yunet", "retinaface", "bbox"])
    p_df.add_argument("--model-path", default="models/face_landmarker.task")
    p_df.add_argument("--age-gender", action="store_true")
    p_df.add_argument("--embedding", action="store_true")
    p_df.add_argument("--no-age-gender", action="store_true")
    p_df.add_argument("--no-antispoof", action="store_true")
    p_df.add_argument("--no-embedding", action="store_true")
    p_df.add_argument("--profile-db", default="data/subject_profiles.dpapi")
    p_df.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in {"extract-session", "pretrain-ssl", "train-fusion", "synth-demo"}:
        from importlib.util import find_spec
        if find_spec("torch") is None:
            parser.error("Install training dependencies with pip install -e .[training]")
    if args.command == "desktop":
        from nonchalant_affect.apps.desktop import main as desktop
        return desktop()
    if args.command == "validate":
        from nonchalant_affect.apps.validation import validate
        print(json.dumps(validate(args.telemetry, args.reference), indent=2, allow_nan=False))
        return 0
    if args.command == "benchmark":
        from nonchalant_affect.apps.benchmark import benchmark
        print(json.dumps(benchmark(args.seconds, args.preset, args.video, args.reference), indent=2, allow_nan=False))
        return 0
    if args.command == "monitor":
        from nonchalant_affect.apps.live_monitor import run_live_monitor

        use_all = bool(args.all)
        default_ckpt = Path("models/multimodal_fusion.pt")
        fusion_ckpt = args.fusion_ckpt or (str(default_ckpt) if (use_all and default_ckpt.exists()) else None)
        audio_dev = int(args.audio_device) if (args.audio_device and str(args.audio_device).isdigit()) else args.audio_device
        run_live_monitor(
            source=args.source,
            calibration_seconds=args.calibration_sec,
            method=args.method,
            backend=args.backend,
            model_path=args.model_path,
            export_jsonl=args.export_jsonl,
            headless=args.headless,
            magnify=bool(args.magnify or use_all),
            preset=args.preset,
            enable_audio=args.audio and not args.no_audio,
            audio_device=audio_dev,
            save_session=bool(args.save_session or args.session_dir) and not args.no_save_session,
            session_dir=args.session_dir,
            fusion_ckpt=fusion_ckpt,
            lock_exposure=bool(args.lock_exposure or use_all),
            kev_enabled=args.kev,
            kev_url=args.kev_url,
            kev_model=args.kev_model,
            kev_api_key=args.kev_api_key,
            kev_interval_s=args.kev_interval,
            deepface_enabled=bool(args.deepface or args.age_gender or args.profiles or args.profile_name) and not args.no_deepface,
            deepface_age_gender=args.age_gender and not args.no_age_gender,
            deepface_antispoof=not args.no_antispoof,
            deepface_recognition=bool(args.profiles or args.profile_name) and not args.no_profiles,
            deepface_device=args.deepface_device,
            profile_db_path=args.profile_db,
            profile_name=args.profile_name,
            auto_load_profile=bool(args.profiles or args.profile_name) and not args.no_profiles,
        )
        return 0

    if args.command == "collect":
        from nonchalant_affect.apps.collect_session import run_guided_collection

        audio_dev = int(args.audio_device) if (args.audio_device and str(args.audio_device).isdigit()) else args.audio_device
        out = run_guided_collection(
            subject_id=args.subject_id,
            output_dir=args.output_dir,
            camera_index=args.camera,
            target_fps=args.fps,
            record_audio=args.audio and not args.no_audio,
            audio_device=audio_dev,
        )
        print(f"Saved collected session to: {out}")
        return 0

    if args.command == "extract-session":
        from nonchalant_affect.apps.collect_session import export_session_to_training_windows

        manifest = export_session_to_training_windows(
            session_dir=args.session_dir,
            output_dir=args.output_dir,
            external_hr_csv=args.external_hr_csv,
            backend=args.backend,
        )
        print(f"Exported manifest: {manifest}")
        return 0

    if args.command == "pretrain-ssl":
        from nonchalant_affect.training.ssl_pretrain import pretrain_ssl

        summary = pretrain_ssl(
            manifest_path=args.manifest,
            checkpoint_out=args.out,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        print(json.dumps(asdict(summary), indent=2))
        return 0

    if args.command == "train-fusion":
        from nonchalant_affect.training.multimodal_model import train_multimodal

        summary = train_multimodal(
            manifest_path=args.manifest,
            checkpoint_out=args.out,
            ssl_checkpoint=args.ssl_ckpt,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        print(json.dumps(asdict(summary), indent=2))
        return 0

    if args.command == "synth-demo":
        from nonchalant_affect.training.datasets import generate_synthetic_multimodal_dataset
        from nonchalant_affect.training.multimodal_model import train_multimodal
        from nonchalant_affect.training.ssl_pretrain import pretrain_ssl

        work = Path(args.work_dir)
        unl_man, lbl_man = generate_synthetic_multimodal_dataset(work / "dataset")
        ssl_sum = pretrain_ssl(
            manifest_path=unl_man,
            checkpoint_out=work / "ssl_encoder.pt",
            epochs=args.epochs_ssl,
        )
        trn_sum = train_multimodal(
            manifest_path=lbl_man,
            checkpoint_out=work / "multimodal_fusion.pt",
            ssl_checkpoint=ssl_sum.checkpoint_path,
            epochs=args.epochs_fusion,
        )
        print("SSL summary:", json.dumps(asdict(ssl_sum), indent=2))
        print("Fusion summary:", json.dumps(asdict(trn_sum), indent=2))
        return 0

    if args.command == "summarize-session":
        from nonchalant_affect.apps.session_archive import format_summary_text
        from nonchalant_affect.apps.session_archive import summarize_saved_session

        summary = summarize_saved_session(args.session_dir)
        print(format_summary_text(summary))
        return 0

    if args.command == "compare-sessions":
        from nonchalant_affect.apps.session_archive import compare_sessions
        from nonchalant_affect.apps.session_archive import format_comparison_text

        cmp_res = compare_sessions(args.sessions)
        if args.json:
            print(json.dumps(cmp_res, indent=2))
        else:
            print(format_comparison_text(cmp_res))
        return 0

    if args.command == "profiles":
        from nonchalant_affect.fusion.profiles import SubjectProfileStore

        store = SubjectProfileStore(args.profile_db)
        rows = [
            {
                "profile_id": p.profile_id,
                "model_name": p.model_name,
                "age_estimate": p.age_estimate,
                "gender_label": p.gender_label,
                "hr_bpm_mean": round(float(p.baseline.hr_bpm_mean), 2),
                "rmssd_ms_mean": (
                    round(float(p.baseline.rmssd_ms_mean), 2)
                    if p.baseline.rmssd_ms_mean is not None
                    else None
                ),
                "calibrated": p.baseline.calibrated,
                "match_count": p.match_count,
            }
            for p in store.list_profiles()
        ]
        print(json.dumps(rows, indent=2))
        return 0

    if args.command == "kev-decide":
        from nonchalant_affect.apps.session_archive import summarize_saved_session
        from nonchalant_affect.config import SystemOneConfig
        from nonchalant_affect.decision.kev_client import KevDecisionClient
        from nonchalant_affect.decision.kev_client import format_summary_state

        if args.state_text is not None:
            state_text = str(args.state_text)
        elif args.session_dir is not None:
            session_path = Path(args.session_dir)
            summary_json = session_path / "summary.json"
            if summary_json.exists():
                summary = json.loads(summary_json.read_text(encoding="utf-8"))
            else:
                summary = summarize_saved_session(session_path)
            state_text = format_summary_state(summary)
        else:
            parser.error("Provide either --session-dir or --state-text for kev-decide.")

        cfg = SystemOneConfig(
            enabled=True,
            base_url=args.kev_url,
            model=args.kev_model,
            api_key=args.kev_api_key,
        )
        client = KevDecisionClient(cfg)
        if args.print_payload:
            print(json.dumps(client.build_payload(state_text), indent=2))
            return 0

        res = client.decide(state_text)
        out = {
            "ok": res.ok,
            "model": res.model,
            "latency_ms": round(res.latency_ms, 2),
            "nouls": res.nouls,
            "choices": res.choices,
            "choice_probs": res.choice_probs,
            "scores": res.scores,
            "error": res.error,
            "state_text": res.state_text,
        }
        if args.save and args.session_dir is not None:
            out_path = Path(args.session_dir) / "kev_decisions.json"
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        return 0 if res.ok else 1

    if args.command == "analyze-face":
        from nonchalant_affect.config import DeepFaceConfig
        from nonchalant_affect.face.deepface_engine import DeepFaceAnalyzer
        from nonchalant_affect.face.landmarker import FacialDetector
        from nonchalant_affect.fusion.profiles import SubjectProfileStore

        import cv2

        img_bgr = cv2.imread(str(args.image))
        if img_bgr is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        with FacialDetector(model_path=args.model_path, backend=args.backend, running_mode="IMAGE") as det:
            obs = det.detect(img_rgb, timestamp_s=0.0)
        if not obs.detected:
            print(json.dumps({"detected": False, "error": "no_face_detected"}, indent=2))
            return 1
        df_cfg = DeepFaceConfig(
            enabled=True,
            enable_age_gender=args.age_gender and not args.no_age_gender,
            enable_antispoof=not args.no_antispoof,
            enable_recognition=args.embedding and not args.no_embedding,
            profiles_path=str(args.profile_db),
            device=args.device,
        )
        store = SubjectProfileStore(df_cfg.profiles_path) if df_cfg.enable_recognition else None
        analyzer = DeepFaceAnalyzer(df_cfg, profile_store=store)
        res = analyzer.evaluate(
            frame_bgr=img_bgr,
            landmarks_xy=obs.landmarks_xy,
            bbox_xywh=obs.bbox_xywh,
            timestamp_s=0.0,
            need_age_gender=df_cfg.enable_age_gender,
            need_antispoof=df_cfg.enable_antispoof,
            need_embedding=df_cfg.enable_recognition,
        )
        out = {
            "detected": True,
            "bbox_xywh": obs.bbox_xywh,
            "roll_deg": round(obs.roll_deg, 2),
            "age": res.age,
            "gender": res.gender,
            "gender_confidence": round(res.gender_confidence, 4),
            "gender_scores": res.gender_scores,
            "antispoof_is_real": res.antispoof_is_real,
            "antispoof_score": res.antispoof_score,
            "matched_profile_id": res.matched_profile_id,
            "profile_distance": res.profile_distance,
            "device": res.device,
            "backend_engine": res.backend_engine,
            "error": res.error,
        }
        print(json.dumps(out, indent=2))
        return 0 if res.ready else 1

    return 1
