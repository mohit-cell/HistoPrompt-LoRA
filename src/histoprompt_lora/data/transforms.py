"""Deterministic multi-crop policy specification for 96x96 pathology patches."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import Any


@dataclass(frozen=True, slots=True)
class MultiCropConfig:
    global_views: int = 2
    local_views: int = 6
    global_size: int = 96
    local_size: int = 96
    global_area: tuple[float, float] = (0.50, 1.00)
    local_area: tuple[float, float] = (0.20, 0.50)
    flip_probability: float = 0.5
    color_jitter_probability: float = 0.8

    def __post_init__(self) -> None:
        if self.global_views <= 0 or self.local_views <= 0:
            raise ValueError("global_views and local_views must be positive")
        if self.global_size <= 0 or self.local_size <= 0:
            raise ValueError("crop sizes must be positive")
        for low, high in (self.global_area, self.local_area):
            if not 0 < low <= high <= 1:
                raise ValueError("crop areas must satisfy 0 < low <= high <= 1")
        for probability in (self.flip_probability, self.color_jitter_probability):
            if not 0 <= probability <= 1:
                raise ValueError("augmentation probabilities must be in [0, 1]")


def view_seed(sample_id: str, view_index: int, base_seed: int = 42) -> int:
    """Derive a stable per-view seed independent of process/hash randomization."""

    if not sample_id or view_index < 0 or base_seed < 0:
        raise ValueError("sample_id must be nonempty; seed and view index non-negative")
    digest = hashlib.sha256(f"{base_seed}:{sample_id}:{view_index}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def make_multicrop_views(image: Any, sample_id: str, config: MultiCropConfig | None = None, *, base_seed: int = 42) -> tuple[Any, ...]:
    """Create deterministic pathology crops using Pillow when called.

    Pillow is imported lazily so metadata and contract tests remain runnable on
    machines that do not yet have the image stack installed.
    """

    try:
        from PIL import Image, ImageEnhance, ImageOps  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - exercised on minimal hosts
        raise RuntimeError("Pillow is required for image augmentation; install project dependencies") from exc
    cfg = config or MultiCropConfig()
    source = image.convert("RGB")
    views: list[Any] = []
    for view_index in range(cfg.global_views + cfg.local_views):
        rng = random.Random(view_seed(sample_id, view_index, base_seed))
        is_global = view_index < cfg.global_views
        low, high = cfg.global_area if is_global else cfg.local_area
        side = max(1, min(source.size))
        crop_side = max(1, int(side * (low + (high - low) * rng.random()) ** 0.5))
        left = rng.randint(0, max(0, source.width - crop_side))
        top = rng.randint(0, max(0, source.height - crop_side))
        view = source.crop((left, top, left + crop_side, top + crop_side))
        output_size = cfg.global_size if is_global else cfg.local_size
        view = view.resize((output_size, output_size), Image.Resampling.BICUBIC)
        if rng.random() < cfg.flip_probability:
            view = ImageOps.mirror(view)
        if rng.random() < cfg.flip_probability:
            view = ImageOps.flip(view)
        view = view.rotate(90 * rng.randrange(4))
        if rng.random() < cfg.color_jitter_probability:
            view = ImageEnhance.Brightness(view).enhance(0.8 + 0.4 * rng.random())
            view = ImageEnhance.Contrast(view).enhance(0.8 + 0.4 * rng.random())
            view = ImageEnhance.Color(view).enhance(0.8 + 0.4 * rng.random())
        views.append(view)
    return tuple(views)
