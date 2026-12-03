"""Explicit data contracts shared by adaptation and evaluation.

These contracts intentionally use dependency-neutral view records. The real
PyTorch tensor adapter is added in the dataset phase; the contracts already
enforce the important invariant that tumor labels cannot enter SSL batches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class SyntheticView:
    """A dependency-free stand-in for an augmented image view."""

    sample_id: str
    view_id: int
    shape: tuple[int, ...]
    dtype: str = "float32"
    generator_seed: int = 0

    def __post_init__(self) -> None:
        if not self.sample_id:
            raise ValueError("view sample_id must not be empty")
        if self.view_id < 0:
            raise ValueError("view_id must be non-negative")
        if not self.shape or any(size <= 0 for size in self.shape):
            raise ValueError("view shape must contain positive dimensions")


@dataclass(frozen=True, slots=True)
class RawSample:
    """One labeled dataset record before SSL label isolation."""

    image: Any
    tumor_label: int
    hospital_id: int
    sample_id: str
    split: str = "train"

    def __post_init__(self) -> None:
        if not self.sample_id:
            raise ValueError("sample_id must not be empty")
        if self.hospital_id < 0:
            raise ValueError("hospital_id must be non-negative")
        if self.tumor_label not in (0, 1):
            raise ValueError("tumor_label must be binary")


@dataclass(frozen=True, slots=True)
class SSLBatch:
    """Unlabeled multi-view batch used by self-supervised adaptation."""

    global_views: tuple[tuple[SyntheticView, ...], ...]
    local_views: tuple[tuple[SyntheticView, ...], ...]
    hospital_ids: tuple[int, ...]
    sample_ids: tuple[str, ...]
    hospital_prompt_mask: tuple[bool, ...]

    def __post_init__(self) -> None:
        batch_size = len(self.sample_ids)
        if len(self.hospital_ids) != batch_size or len(self.hospital_prompt_mask) != batch_size:
            raise ValueError("batch metadata lengths must match sample_ids")
        if len(self.global_views) != batch_size or len(self.local_views) != batch_size:
            raise ValueError("view batches must match sample_ids")
        if any(not views for views in self.global_views + self.local_views):
            raise ValueError("each sample must have at least one view")
        if len(set(self.sample_ids)) != batch_size:
            raise ValueError("sample_ids must be unique within a batch")


@dataclass(frozen=True, slots=True)
class EvaluationBatch:
    """Labeled batch used only by downstream probes and evaluation."""

    images: tuple[Any, ...]
    tumor_labels: tuple[int, ...]
    hospital_ids: tuple[int, ...]
    sample_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        lengths = {len(self.images), len(self.tumor_labels), len(self.hospital_ids), len(self.sample_ids)}
        if len(lengths) != 1:
            raise ValueError("evaluation fields must have equal lengths")
        if any(label not in (0, 1) for label in self.tumor_labels):
            raise ValueError("tumor_labels must be binary")
