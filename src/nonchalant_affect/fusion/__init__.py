"""Per-subject calibration and multi-horizon visual + physiological affect fusion."""

from nonchalant_affect.fusion.baseline import BaselineCalibrator, SubjectBaseline
from nonchalant_affect.fusion.inference import AffectEstimate, MultimodalAffectFuser
from nonchalant_affect.fusion.profiles import SubjectProfile, SubjectProfileStore, cosine_distance

__all__ = [
    "AffectEstimate",
    "BaselineCalibrator",
    "MultimodalAffectFuser",
    "SubjectBaseline",
    "SubjectProfile",
    "SubjectProfileStore",
    "cosine_distance",
]
