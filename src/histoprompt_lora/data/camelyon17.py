"""Camelyon17-WILDS CSV adapter using the official hospital split mapping."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


REQUIRED_FIELDS = ("patient", "node", "x_coord", "y_coord", "tumor", "slide", "center", "split")
SOURCE_HOSPITALS = frozenset({0, 3, 4})


@dataclass(frozen=True, slots=True)
class Camelyon17Record:
    sample_id: str
    image_path: Path
    patient: str
    node: int
    x_coord: int
    y_coord: int
    tumor: int
    slide: int
    center: int
    raw_split: int
    effective_split: str


def effective_split(*, raw_split: int, center: int) -> str:
    """Map WILDS metadata to source train, ID validation, OOD val/test."""

    if center in SOURCE_HOSPITALS:
        return "source_train" if raw_split == 0 else "source_id_val"
    if center == 1:
        return "ood_val"
    if center == 2:
        return "ood_test"
    raise ValueError(f"unsupported Camelyon17 hospital center: {center}")


class Camelyon17Metadata:
    """Read-only metadata adapter; it never uses tumor labels for SSL routing."""

    def __init__(self, dataset_root: str | Path):
        self.root = Path(dataset_root)
        self.metadata_path = self.root / "metadata.csv"
        if not self.metadata_path.is_file():
            raise FileNotFoundError(f"metadata.csv not found under {self.root}")

    def records(self) -> Iterator[Camelyon17Record]:
        with self.metadata_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = tuple(field for field in (reader.fieldnames or ()) if field)
            missing = set(REQUIRED_FIELDS) - set(fields)
            if missing:
                raise ValueError(f"metadata missing required fields: {sorted(missing)}")
            for row in reader:
                patient = row["patient"]
                node = int(row["node"])
                x_coord = int(row["x_coord"])
                y_coord = int(row["y_coord"])
                center = int(row["center"])
                raw_split = int(row["split"])
                sample_id = f"patient_{patient}_node_{node}_x_{x_coord}_y_{y_coord}"
                image_path = self.root / "patches" / f"patient_{patient}_node_{node}" / f"patch_{sample_id}.png"
                yield Camelyon17Record(
                    sample_id=sample_id,
                    image_path=image_path,
                    patient=patient,
                    node=node,
                    x_coord=x_coord,
                    y_coord=y_coord,
                    tumor=int(row["tumor"]),
                    slide=int(row["slide"]),
                    center=center,
                    raw_split=raw_split,
                    effective_split=effective_split(raw_split=raw_split, center=center),
                )

    def ssl_records(self) -> Iterator[Camelyon17Record]:
        """Yield only source-training records; callers must discard ``tumor``."""

        return (record for record in self.records() if record.effective_split == "source_train")
