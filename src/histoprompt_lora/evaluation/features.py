"""Frozen DINOv3 feature extraction for the E0 baseline."""

from __future__ import annotations

from typing import Any, Iterable


def extract_cls_features(model: Any, loader: Iterable[Any], *, device: str = "cuda") -> tuple[Any, Any]:
    """Extract normalized CLS features and labels from an evaluation loader."""

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError("PyTorch is required for feature extraction") from exc
    from histoprompt_lora.models.backbones.dinov3 import extract_normalized_cls

    model.eval()
    features: list[Any] = []
    labels: list[Any] = []
    with torch.inference_mode():
        for images, batch_labels in loader:
            images = images.to(device, non_blocking=True)
            features.append(extract_normalized_cls(model, images).float().cpu())
            labels.append(batch_labels.cpu())
    if not features:
        raise ValueError("feature loader produced no batches")
    return torch.cat(features), torch.cat(labels)
