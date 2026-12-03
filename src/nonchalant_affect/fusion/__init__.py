"""Per-subject calibration and multi-horizon visual + physiological affect fusion."""

from nonchalant_affect.fusion.baseline import BaselineCalibrator, SubjectBaseline
from nonchalant_affect.fusion.inference import AffectEstimate, MultimodalAffectFuser

__all__ = [
    "AffectEstimate",
    "BaselineCalibrator",
    "MultimodalAffectFuser",
    "SubjectBaseline",
]
