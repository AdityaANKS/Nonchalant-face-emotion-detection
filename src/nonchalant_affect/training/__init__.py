"""Self-supervised pretraining, dataset adapters, and multimodal attention fusion training."""

from nonchalant_affect.training.datasets import (
    AUDIO_FEATURE_DIM,
    MultimodalAffectDataset,
    PHYS_FEATURE_DIM,
    STATE_LABELS,
    SequenceRecord,
    VISUAL_FEATURE_DIM,
    build_casme3_manifest,
    build_generic_tabular_manifest,
    generate_synthetic_multimodal_dataset,
    load_manifest,
    save_manifest,
)
from nonchalant_affect.training.multimodal_model import (
    MultimodalTrainSummary,
    NonchalantMultimodalNet,
    PhysiologicalEncoder,
    SequenceContextEncoder,
    train_multimodal,
)
from nonchalant_affect.training.ssl_pretrain import (
    FacialMicroSSLModel,
    SSLTrainingSummary,
    VisualMicroEncoder,
    pretrain_ssl,
)

__all__ = [
    "AUDIO_FEATURE_DIM",
    "FacialMicroSSLModel",
    "MultimodalAffectDataset",
    "MultimodalTrainSummary",
    "NonchalantMultimodalNet",
    "PHYS_FEATURE_DIM",
    "PhysiologicalEncoder",
    "SSLTrainingSummary",
    "STATE_LABELS",
    "SequenceContextEncoder",
    "SequenceRecord",
    "VISUAL_FEATURE_DIM",
    "VisualMicroEncoder",
    "build_casme3_manifest",
    "build_generic_tabular_manifest",
    "generate_synthetic_multimodal_dataset",
    "load_manifest",
    "pretrain_ssl",
    "save_manifest",
    "train_multimodal",
]
