"""Thin, validated adapter around Meta's official DINOv3 implementation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys
from typing import Any


@dataclass(frozen=True, slots=True)
class DINOv3Spec:
    name: str = "dinov3_vits16"
    embedding_dim: int = 384
    patch_size: int = 16
    block_count: int = 12


def checkpoint_sha256(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Hash a checkpoint without loading it into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_backbone_metadata(model: Any, spec: DINOv3Spec | None = None) -> None:
    """Fail clearly when a loaded model is not the expected ViT-S/16."""

    expected = spec or DINOv3Spec()
    actual_dim = getattr(model, "embed_dim", getattr(model, "num_features", None))
    actual_patch = getattr(model, "patch_size", None)
    blocks = getattr(model, "blocks", None)
    if actual_dim != expected.embedding_dim:
        raise ValueError(f"expected embedding dimension {expected.embedding_dim}, got {actual_dim}")
    if actual_patch not in (expected.patch_size, (expected.patch_size, expected.patch_size)):
        raise ValueError(f"expected patch size {expected.patch_size}, got {actual_patch}")
    if blocks is None or len(blocks) != expected.block_count:
        count = 0 if blocks is None else len(blocks)
        raise ValueError(f"expected {expected.block_count} transformer blocks, got {count}")


def freeze_backbone(model: Any) -> Any:
    """Freeze every parameter and put the backbone in evaluation mode."""

    parameters = getattr(model, "parameters", None)
    if parameters is None:
        raise TypeError("backbone must expose parameters()")
    for parameter in parameters():
        parameter.requires_grad_(False)
    model.eval()
    return model


def load_dinov3_vits16(repo_dir: str | Path, checkpoint: str | Path) -> Any:
    """Load Meta's official local DINOv3 ViT-S/16 hub entry.

    PyTorch is imported lazily because metadata and unit tests must run on
    hosts that do not yet have the GPU environment installed.
    """

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError("PyTorch is required to load DINOv3") from exc
    # Import the backbone module directly instead of torch.hub.load(). The
    # official hubconf eagerly imports unrelated segmentation/classification
    # modules and therefore requires optional packages such as torchmetrics.
    repo_path = str(Path(repo_dir).expanduser().resolve())
    sys.path.insert(0, repo_path)
    try:
        from dinov3.hub.backbones import dinov3_vits16  # type: ignore[import-not-found]

        model = dinov3_vits16(weights=str(Path(checkpoint).expanduser().resolve()), check_hash=True)
    finally:
        sys.path.remove(repo_path)
    validate_backbone_metadata(model)
    return freeze_backbone(model)


def extract_normalized_cls(model: Any, images: Any) -> Any:
    """Extract the official final-normalized CLS output from a DINOv3 model."""

    outputs = model.forward_features(images)
    if isinstance(outputs, dict):
        for key in ("x_norm_clstoken", "cls_token"):
            if key in outputs:
                return outputs[key]
        raise KeyError("DINOv3 forward_features output has no normalized CLS key")
    raise TypeError("expected DINOv3 forward_features to return a mapping")
