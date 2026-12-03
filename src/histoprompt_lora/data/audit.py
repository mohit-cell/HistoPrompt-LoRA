"""Dataset integrity and split audit for Camelyon17-WILDS."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from .camelyon17 import Camelyon17Metadata


@dataclass(frozen=True, slots=True)
class DatasetAudit:
    dataset_root: str
    metadata_rows: int
    counts_by_split: dict[str, int]
    counts_by_center: dict[int, int]
    tumor_counts_by_split: dict[str, dict[int, int]]
    duplicate_sample_ids: int
    missing_image_paths: int

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)


def audit_dataset(dataset_root: str | Path) -> DatasetAudit:
    adapter = Camelyon17Metadata(dataset_root)
    records = list(adapter.records())
    ids = Counter(record.sample_id for record in records)
    split_counts = Counter(record.effective_split for record in records)
    center_counts = Counter(record.center for record in records)
    tumor_counts: dict[str, dict[int, int]] = {}
    for record in records:
        counts = tumor_counts.setdefault(record.effective_split, Counter())
        counts[record.tumor] += 1
    return DatasetAudit(
        dataset_root=str(Path(dataset_root)),
        metadata_rows=len(records),
        counts_by_split=dict(sorted(split_counts.items())),
        counts_by_center=dict(sorted(center_counts.items())),
        tumor_counts_by_split={split: dict(sorted(counts.items())) for split, counts in sorted(tumor_counts.items())},
        duplicate_sample_ids=sum(count - 1 for count in ids.values() if count > 1),
        missing_image_paths=sum(not record.image_path.is_file() for record in records),
    )
