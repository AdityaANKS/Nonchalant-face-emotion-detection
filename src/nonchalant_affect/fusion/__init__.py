"""Per-subject calibration and multi-horizon visual + physiological affect fusion."""

from nonchalant_affect.fusion.baseline import BaselineCalibrator, SubjectBaseline
from nonchalant_affect.fusion.calibration_and_hmm import (
    STATE_PROB_NAMES,
    AffectHMM,
    ConformalAffectPredictor,
    DwellTimeFilter,
    fit_temperature_newton,
    normalized_predictive_entropy,
    solve_simplex_fusion_qp,
)
from nonchalant_affect.fusion.inference import AffectEstimate, MultimodalAffectFuser
from nonchalant_affect.fusion.profiles import SubjectProfile, SubjectProfileStore, cosine_distance

__all__ = [
    "AffectEstimate",
    "AffectHMM",
    "BaselineCalibrator",
    "ConformalAffectPredictor",
    "DwellTimeFilter",
    "MultimodalAffectFuser",
    "STATE_PROB_NAMES",
    "SubjectBaseline",
    "SubjectProfile",
    "SubjectProfileStore",
    "cosine_distance",
    "fit_temperature_newton",
    "normalized_predictive_entropy",
    "solve_simplex_fusion_qp",
]
