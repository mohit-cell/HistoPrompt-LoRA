#!/usr/bin/env python3
"""Validate late shared/hospital prompt routing on a real DINOv3 checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from histoprompt_lora.models.backbones.dinov3 import extract_normalized_cls, load_dinov3_vits16
from histoprompt_lora.models.prompts import DomainPromptBank, PromptedDINOv3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    backbone = load_dinov3_vits16(Path(args.repo), Path(args.checkpoint)).to(device)
    prompts = DomainPromptBank(source_hospitals=(0, 3, 4)).to(device)
    model = PromptedDINOv3(backbone, prompts).to(device)
    images = torch.zeros(2, 3, 96, 96, device=device)
    hospitals = torch.tensor([0, 3], device=device)
    mask = torch.tensor([True, False], device=device)
    with torch.inference_mode():
        baseline = extract_normalized_cls(backbone, images)
        disabled = model(images, hospitals, mode="disabled")["x_norm_clstoken"]
        shared = model(images, hospitals, mode="shared")["x_norm_clstoken"]
        routed = model(images, hospitals, mode="shared_and_hospital", hospital_prompt_mask=mask)
    print("disabled max difference:", (baseline - disabled).abs().max().item())
    print("shared CLS shape:", tuple(shared.shape), "prompt count:", model(images, hospitals, mode="shared")["prompt_count"])
    print("routed CLS shape:", tuple(routed["x_norm_clstoken"].shape), "prompt count:", routed["prompt_count"])
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    print("trainable parameters:", trainable)


if __name__ == "__main__":
    main()
