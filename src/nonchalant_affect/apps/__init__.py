"""Executable applications and CLI for monitoring, training, and data collection."""

from importlib import import_module

_EXPORTS = {
    "main": "nonchalant_affect.apps.cli",
    "DEFAULT_PROTOCOL_PHASES": "nonchalant_affect.apps.collect_session",
    "ProtocolPhase": "nonchalant_affect.apps.collect_session",
    "align_external_hr_csv": "nonchalant_affect.apps.collect_session",
    "export_session_to_training_windows": "nonchalant_affect.apps.collect_session",
    "run_guided_collection": "nonchalant_affect.apps.collect_session",
    "AffectPipelineSession": "nonchalant_affect.apps.live_monitor",
    "FrameStepOutput": "nonchalant_affect.apps.live_monitor",
    "draw_hud_overlay": "nonchalant_affect.apps.live_monitor",
    "extract_video_to_feature_arrays": "nonchalant_affect.apps.live_monitor",
    "run_live_monitor": "nonchalant_affect.apps.live_monitor",
    "step_to_feature_vectors": "nonchalant_affect.apps.live_monitor",
    "SessionArchiver": "nonchalant_affect.apps.session_archive",
    "build_deterministic_summary": "nonchalant_affect.apps.session_archive",
    "compare_sessions": "nonchalant_affect.apps.session_archive",
    "format_comparison_text": "nonchalant_affect.apps.session_archive",
    "format_summary_text": "nonchalant_affect.apps.session_archive",
    "summarize_saved_session": "nonchalant_affect.apps.session_archive",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
