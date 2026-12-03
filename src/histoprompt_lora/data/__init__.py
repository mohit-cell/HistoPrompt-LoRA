"""Dataset contracts and dependency-light synthetic fixtures."""

from .contracts import EvaluationBatch, RawSample, SSLBatch, SyntheticView
from .audit import DatasetAudit, audit_dataset
from .camelyon17 import Camelyon17Metadata, Camelyon17Record, effective_split
from .synthetic import SyntheticMultiHospitalDataset, make_worker_seed
from .transforms import MultiCropConfig, make_multicrop_views, view_seed

__all__ = [
    "EvaluationBatch",
    "RawSample",
    "SSLBatch",
    "SyntheticView",
    "SyntheticMultiHospitalDataset",
    "make_worker_seed",
    "Camelyon17Metadata",
    "Camelyon17Record",
    "effective_split",
    "DatasetAudit",
    "audit_dataset",
    "MultiCropConfig",
    "view_seed",
    "make_multicrop_views",
]
