#!/usr/bin/env python3
"""Check whether learned prompts change the frozen DINOv3 representation."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from run_prompt_probe import LabeledPatchDataset, load_prompted_student, make_transform, records_for_split
from histoprompt_lora.data import Camelyon17Metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--backbone-checkpoint", required=True)
    parser.add_argument("--ssl-checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resolution", type=int, default=96)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.limit <= 0 or args.batch_size <= 0:
        raise ValueError("limit and batch-size must be positive")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    adapter = Camelyon17Metadata(args.dataset_root)
    records = records_for_split(adapter, "source_train", args.limit)
    dataset = LabeledPatchDataset(records, make_transform(args.resolution))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = load_prompted_student(
        Path(args.repo), Path(args.backbone_checkpoint), Path(args.ssl_checkpoint), device,
    )

    shared_features: list[torch.Tensor] = []
    disabled_features: list[torch.Tensor] = []
    with torch.inference_mode():
        for images, _, hospitals in loader:
            images = images.to(device, non_blocking=True)
            hospitals = hospitals.to(device, non_blocking=True)
            shared_features.append(model(images, hospitals, mode="shared")["x_norm_clstoken"].float().cpu())
            disabled_features.append(model(images, hospitals, mode="disabled")["x_norm_clstoken"].float().cpu())
    shared = torch.cat(shared_features)
    disabled = torch.cat(disabled_features)
    delta = (shared - disabled).abs()
    cosine = torch.nn.functional.cosine_similarity(shared, disabled, dim=1)
    shared_prompt = model.prompt_bank.shared.detach().float().cpu()
    hospital_prompt = model.prompt_bank.hospital.detach().float().cpu()
    print({
        "samples": int(shared.shape[0]),
        "feature_shape": tuple(shared.shape),
        "mean_abs_feature_difference": float(delta.mean()),
        "max_abs_feature_difference": float(delta.max()),
        "mean_cosine_similarity": float(cosine.mean()),
        "shared_prompt_mean": float(shared_prompt.mean()),
        "shared_prompt_std": float(shared_prompt.std()),
        "shared_prompt_norm": float(shared_prompt.norm()),
        "hospital_prompt_mean": float(hospital_prompt.mean()),
        "hospital_prompt_std": float(hospital_prompt.std()),
        "hospital_prompt_norm": float(hospital_prompt.norm()),
    })


if __name__ == "__main__":
    main()
