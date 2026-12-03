"""Deterministic, multi-hospital fixture for contract and batching tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from .contracts import EvaluationBatch, RawSample, SSLBatch, SyntheticView


def make_worker_seed(base_seed: int, worker_id: int) -> int:
    """Return a stable, distinct worker seed without global RNG state."""

    if base_seed < 0 or worker_id < 0:
        raise ValueError("base_seed and worker_id must be non-negative")
    return (base_seed + 1_000_003 * worker_id) % (2**32)


@dataclass(frozen=True, slots=True)
class SyntheticMultiHospitalDataset:
    """Small fixture that mirrors source-domain hospital routing."""

    num_samples: int = 12
    hospitals: tuple[int, ...] = (0, 1, 2)
    image_shape: tuple[int, int, int] = (3, 96, 96)
    seed: int = 42

    def __post_init__(self) -> None:
        if self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if not self.hospitals:
            raise ValueError("at least one hospital is required")
        if any(hospital < 0 for hospital in self.hospitals):
            raise ValueError("hospital IDs must be non-negative")

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[RawSample]:
        for index in range(self.num_samples):
            hospital = self.hospitals[index % len(self.hospitals)]
            yield RawSample(
                image=f"synthetic-image-{index}",
                tumor_label=index % 2,
                hospital_id=hospital,
                sample_id=f"synthetic-{index:05d}",
            )

    def make_ssl_batch(
        self,
        *,
        indices: tuple[int, ...],
        global_view_count: int = 2,
        local_view_count: int = 6,
        hospital_prompt_drop_probability: float = 0.5,
    ) -> SSLBatch:
        if not indices:
            raise ValueError("indices must not be empty")
        if global_view_count <= 0 or local_view_count <= 0:
            raise ValueError("global and local view counts must be positive")
        if not 0.0 <= hospital_prompt_drop_probability <= 1.0:
            raise ValueError("drop probability must be in [0, 1]")
        samples = list(self)
        chosen = [samples[index] for index in indices]
        global_views = []
        local_views = []
        masks = []
        for sample_index, sample in zip(indices, chosen):
            global_views.append(tuple(self._view(sample, view_id, sample_index) for view_id in range(global_view_count)))
            local_views.append(tuple(self._view(sample, global_view_count + view_id, sample_index) for view_id in range(local_view_count)))
            # A deterministic Bernoulli surrogate keeps this fixture dependency-free.
            threshold = ((self.seed + sample_index * 17) % 1000) / 1000
            masks.append(threshold >= hospital_prompt_drop_probability)
        return SSLBatch(
            global_views=tuple(global_views),
            local_views=tuple(local_views),
            hospital_ids=tuple(sample.hospital_id for sample in chosen),
            sample_ids=tuple(sample.sample_id for sample in chosen),
            hospital_prompt_mask=tuple(masks),
        )

    def make_evaluation_batch(self, indices: tuple[int, ...]) -> EvaluationBatch:
        samples = list(self)
        chosen = [samples[index] for index in indices]
        return EvaluationBatch(
            images=tuple(sample.image for sample in chosen),
            tumor_labels=tuple(sample.tumor_label for sample in chosen),
            hospital_ids=tuple(sample.hospital_id for sample in chosen),
            sample_ids=tuple(sample.sample_id for sample in chosen),
        )

    def _view(self, sample: RawSample, view_id: int, sample_index: int) -> SyntheticView:
        return SyntheticView(
            sample_id=sample.sample_id,
            view_id=view_id,
            shape=self.image_shape,
            generator_seed=make_worker_seed(self.seed + sample_index, view_id),
        )
