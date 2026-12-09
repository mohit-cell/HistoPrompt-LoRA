"""Configuration shared by the training command and its saved checkpoints."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    variant: str = "combined"
    seed: int = 42
    epochs: int = 20
    batch: int = 16
    accumulation: int = 16
    resolution: int = 128
    local_size: int = 96
    prototypes: int = 8192
    backbone_lr: float = 3e-5
    prompt_lr: float = 1e-3
    lora_lr: float = 1e-3
    head_lr: float = 5e-4
    limit: int = 0

    def __post_init__(self):
        if self.variant not in {"backbone", "shared", "prompts", "lora", "combined"}:
            raise ValueError(f"Unknown variant {self.variant}")
        if min(self.epochs, self.batch, self.accumulation) < 1 or self.limit < 0:
            raise ValueError(
                "Epochs, batch and accumulation must be positive; limit must be nonnegative."
            )
        if self.resolution not in (96, 128):
            raise ValueError("Choose 96 or 128 for global image resolution.")


def asset(variable):
    value = os.getenv(variable)
    if not value:
        raise ValueError(f"Set {variable} as described in README.md")
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path
