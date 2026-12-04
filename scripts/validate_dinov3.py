#!/usr/bin/env python3
"""Validate a local official DINOv3 ViT-S/16 checkpoint on one CUDA batch."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from histoprompt_lora.models.backbones.dinov3 import (
    extract_normalized_cls,
    load_dinov3_vits16,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, help="local clone of facebookresearch/dinov3")
    parser.add_argument("--checkpoint", required=True, help="local ViT-S/16 checkpoint file")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resolution", type=int, default=96)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run on a healthy GPU node")
    model = load_dinov3_vits16(Path(args.repo), Path(args.checkpoint)).to(device)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    print(f"trainable parameters: {trainable}")
    print(f"total parameters: {total}")

    images = torch.zeros(1, 3, args.resolution, args.resolution, device=device)
    with torch.inference_mode():
        cls = extract_normalized_cls(model, images)
    print(f"CLS shape: {tuple(cls.shape)}")
    print(f"CLS dtype/device: {cls.dtype}/{cls.device}")


if __name__ == "__main__":
    main()
