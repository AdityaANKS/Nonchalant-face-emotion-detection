"""Executable applications and CLI for monitoring, training, and data collection."""

from nonchalant_affect.apps.cli import main
from nonchalant_affect.apps.collect_session import (
    DEFAULT_PROTOCOL_PHASES,
    ProtocolPhase,
    align_external_hr_csv,
    export_session_to_training_windows,
    run_guided_collection,
)
from nonchalant_affect.apps.live_monitor import (
    AffectPipelineSession,
    FrameStepOutput,
    draw_hud_overlay,
    extract_video_to_feature_arrays,
    run_live_monitor,
    step_to_feature_vectors,
)
from nonchalant_affect.apps.session_archive import (
    SessionArchiver,
    build_deterministic_summary,
    format_summary_text,
    summarize_saved_session,
)

__all__ = [
    "AffectPipelineSession",
    "DEFAULT_PROTOCOL_PHASES",
    "FrameStepOutput",
    "ProtocolPhase",
    "SessionArchiver",
    "align_external_hr_csv",
    "build_deterministic_summary",
    "draw_hud_overlay",
    "export_session_to_training_windows",
    "extract_video_to_feature_arrays",
    "format_summary_text",
    "main",
    "run_guided_collection",
    "run_live_monitor",
    "step_to_feature_vectors",
    "summarize_saved_session",
]
