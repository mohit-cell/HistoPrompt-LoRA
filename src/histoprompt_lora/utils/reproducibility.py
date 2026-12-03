"""Reproducibility helpers that do not require the ML stack."""

from __future__ import annotations

import os
import random
from typing import Any


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python and optional numerical backends.

    Optional imports are deliberate: Phase 1 must run before PyTorch is
    installed, while later phases can use the same helper without changing its
    public contract.
    """

    if seed < 0:
        raise ValueError("seed must be non-negative")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        np = None
    if np is not None:
        np.random.seed(seed)

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        torch = None
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False


def _optional_module_available(name: str) -> bool:
    """Internal test seam for optional dependency checks."""

    try:
        __import__(name)
    except ImportError:
        return False
    return True
