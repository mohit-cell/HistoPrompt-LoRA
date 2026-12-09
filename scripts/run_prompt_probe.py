#!/usr/bin/env python3
"""Evaluate a prompt-adapted DINOv3 checkpoint with a frozen linear probe.

The SSL checkpoint contains the adapted student prompts and the temporary DINO
head.  Only the student representation is used here; the SSL heads are not
used for classification.  By default, feature extraction retains shared
prompts and omits hospital-specific prompts, which is the transferable
unseen-hospital policy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from histoprompt_lora.data import Camelyon17Metadata
from histoprompt_lora.evaluation.linear_probe import (
    LinearProbeConfig,
    evaluate_linear_probe,
    train_linear_probe,
)
from histoprompt_lora.models.backbones.dinov3 import load_dinov3_vits16
from histoprompt_lora.models.prompts import DomainPromptBank, PromptedDINOv3, PromptMode
from histoprompt_lora.utils import seed_everything


class LabeledPatchDataset(Dataset):
    """Deterministic labeled evaluation dataset retaining domain metadata."""

    def __init__(self, records: list[object], transform: object) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        record = self.records[index]
        with Image.open(record.image_path) as image:  # type: ignore[attr-defined]
            image = image.convert("RGB")
            transformed = self.transform(image)
        return transformed, int(record.tumor), int(record.center)  # type: ignore[attr-defined]


def make_transform(resolution: int) -> object:
    if resolution <= 0 or resolution % 16 != 0:
        raise ValueError("resolution must be a positive multiple of DINOv3 patch size 16")
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((resolution, resolution), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def records_for_split(adapter: Camelyon17Metadata, split: str, limit: int | None) -> list[object]:
    records = [record for record in adapter.records() if record.effective_split == split]
    if limit is None or limit <= 0 or limit >= len(records):
        return records
    # Smoke subsets retain both tumor classes without changing full-run order.
    by_label = {0: [], 1: []}
    for record in records:
        by_label[record.tumor].append(record)
    selected: list[object] = []
    index = 0
    while len(selected) < limit and (index < len(by_label[0]) or index < len(by_label[1])):
        for label in (0, 1):
            if index < len(by_label[label]) and len(selected) < limit:
                selected.append(by_label[label][index])
        index += 1
    return selected


def load_prompted_student(
    repo: Path,
    backbone_checkpoint: Path,
    ssl_checkpoint: Path,
    device: torch.device,
) -> PromptedDINOv3:
    """Load only the adapted student representation from a format-2 checkpoint."""

    payload = torch.load(ssl_checkpoint.expanduser(), map_location="cpu", weights_only=False)
    if payload.get("format_version") != 2:
        raise ValueError("expected format-2 SSL checkpoint with student prompt state")
    student_state = payload.get("student")
    if not isinstance(student_state, dict):
        raise ValueError("SSL checkpoint is missing the student state")
    backbone = load_dinov3_vits16(repo, backbone_checkpoint)
    prompt_bank = DomainPromptBank(source_hospitals=(0, 3, 4),
                                  strict_updates="prompt_bank.hospital_banks.0" in student_state)
    model = PromptedDINOv3(backbone, prompt_bank).to(device)
    model.load_state_dict(student_state, strict=True)
    model.eval()
    return model


def extract_features(
    model: PromptedDINOv3,
    loader: DataLoader,
    *,
    mode: PromptMode,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    features: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    with torch.inference_mode():
        for images, batch_labels, hospitals in loader:
            result = model(
                images.to(device, non_blocking=True),
                hospitals.to(device, non_blocking=True),
                mode=mode,
            )
            features.append(result["x_norm_clstoken"].float().cpu())
            labels.append(batch_labels.cpu())
    if not features:
        raise ValueError("feature loader produced no batches")
    return torch.cat(features), torch.cat(labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--backbone-checkpoint", required=True)
    parser.add_argument("--ssl-checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resolution", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--probe-batch-size", type=int, default=0,
                        help="linear-probe mini-batch size; 0 preserves full-batch training")
    parser.add_argument("--probe-learning-rate", type=float, default=1e-3)
    parser.add_argument("--probe-weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="limit each split for a smoke run")
    parser.add_argument("--probe-epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123, help="reproducible linear-probe initialization seed")
    parser.add_argument("--prompt-mode", choices=("shared", "shared_and_hospital", "disabled"), default="shared")
    parser.add_argument("--select-best-on-ood-val", action="store_true",
                        help="select the linear-probe epoch by OOD-validation accuracy")
    parser.add_argument("--include-ood-test", action="store_true",
                        help="explicitly evaluate official OOD test after configuration is frozen")
    args = parser.parse_args()
    if (args.batch_size <= 0 or args.probe_batch_size < 0 or args.probe_learning_rate <= 0
            or args.probe_weight_decay < 0 or args.workers < 0 or args.probe_epochs <= 0
            or args.seed < 0):
        raise ValueError("batch sizes/probe-epochs must be valid; workers/seed must be nonnegative")

    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    adapter = Camelyon17Metadata(args.dataset_root)
    transform = make_transform(args.resolution)
    model = load_prompted_student(
        Path(args.repo), Path(args.backbone_checkpoint), Path(args.ssl_checkpoint), device,
    )
    splits = ("source_train", "source_id_val", "ood_val")
    if args.include_ood_test:
        splits = (*splits, "ood_test")
    datasets = {
        split: LabeledPatchDataset(records_for_split(adapter, split, args.limit), transform)
        for split in splits
    }
    loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    loaders = {split: DataLoader(dataset, **loader_kwargs) for split, dataset in datasets.items()}
    features: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    mode = args.prompt_mode
    evaluation_splits = ("source_train", "source_id_val", "ood_val")
    for split in evaluation_splits:
        print(f"extracting {split} with prompt mode {mode}: {len(datasets[split])} images")
        features[split] = extract_features(model, loaders[split], mode=mode, device=device)

    # DataLoader iterator creation can consume the global torch RNG even when
    # shuffle=False (worker/base-seed initialization). Reset immediately before
    # classifier construction so adding optional OOD-test extraction cannot
    # change the linear-probe initialization for the same explicit seed.
    seed_everything(args.seed)
    classifier, id_metrics = train_linear_probe(
        features["source_train"][0], features["source_train"][1],
        features["source_id_val"][0], features["source_id_val"][1],
        config=LinearProbeConfig(
            epochs=args.probe_epochs,
            learning_rate=args.probe_learning_rate,
            weight_decay=args.probe_weight_decay,
            batch_size=args.probe_batch_size or None,
        ), device=device,
        selection_features=features["ood_val"][0] if args.select_best_on_ood_val else None,
        selection_labels=features["ood_val"][1] if args.select_best_on_ood_val else None,
    )
    ood_metrics = evaluate_linear_probe(classifier, features["ood_val"][0], features["ood_val"][1])
    metrics = {"prompt_mode": mode, "id_val": id_metrics, "ood_val": ood_metrics}
    if args.include_ood_test:
        print(f"extracting ood_test with prompt mode {mode}: {len(datasets['ood_test'])} images")
        features["ood_test"] = extract_features(model, loaders["ood_test"], mode=mode, device=device)
        metrics["ood_test"] = evaluate_linear_probe(
            classifier, features["ood_test"][0], features["ood_test"][1],
        )
    print(metrics)


if __name__ == "__main__":
    main()
