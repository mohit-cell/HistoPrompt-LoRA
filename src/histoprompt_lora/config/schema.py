"""Validated, serializable configuration for the repository foundation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class FoundationConfig:
    """Host-independent settings shared by every experiment.

    Dataset and output paths are explicit so that a CVLab mount can be supplied
    without embedding machine-specific paths in source code.
    """

    run_name: str = "phase1-foundation"
    seed: int = 42
    data_root: Path = Path("data")
    output_root: Path = Path("outputs")
    deterministic: bool = True

    def __post_init__(self) -> None:
        if not self.run_name.strip():
            raise ValueError("run_name must not be empty")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if not isinstance(self.deterministic, bool):
            raise TypeError("deterministic must be a boolean")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "FoundationConfig":
        allowed = {"run_name", "seed", "data_root", "output_root", "deterministic"}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"unknown configuration keys: {sorted(unknown)}")
        data = dict(values)
        for key in ("data_root", "output_root"):
            if key in data:
                data[key] = Path(data[key])
        return cls(**data)

    def to_mapping(self) -> dict[str, Any]:
        values = asdict(self)
        values["data_root"] = str(self.data_root)
        values["output_root"] = str(self.output_root)
        return values


def load_json_config(path: str | Path) -> FoundationConfig:
    """Load and validate a foundation config from a JSON file."""

    config_path = Path(path)
    with config_path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("configuration root must be a JSON object")
    return FoundationConfig.from_mapping(payload)
