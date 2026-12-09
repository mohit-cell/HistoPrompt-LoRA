#!/usr/bin/env python3
"""Run the frozen DINOv3 E0 linear-probe baseline on Camelyon17-WILDS."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from histoprompt_lora.data import Camelyon17Metadata
from histoprompt_lora.evaluation.features import extract_cls_features
from histoprompt_lora.evaluation.linear_probe import LinearProbeConfig, evaluate_linear_probe, train_linear_probe
from histoprompt_lora.models.backbones.dinov3 import load_dinov3_vits16
from histoprompt_lora.utils import seed_everything


class PatchDataset(Dataset):
    def __init__(self, records, transform):
        self.records = list(records)
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record.image_path) as image:
            image = image.convert("RGB")
            return self.transform(image), record.tumor


def make_transform(resolution: int):
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((resolution, resolution), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def records_for_split(adapter: Camelyon17Metadata, split: str, limit: int | None):
    records = [record for record in adapter.records() if record.effective_split == split]
    if not limit or limit >= len(records):
        return records
    # Smoke subsets must retain both classes so cross-entropy and ROC-AUC are
    # meaningful; the full baseline still uses the complete official split.
    by_label = {0: [], 1: []}
    for record in records:
        by_label[record.tumor].append(record)
    selected = []
    index = 0
    while len(selected) < limit and (index < len(by_label[0]) or index < len(by_label[1])):
        for label in (0, 1):
            if index < len(by_label[label]) and len(selected) < limit:
                selected.append(by_label[label][index])
        index += 1
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resolution", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--probe-batch-size", type=int, default=0,
                        help="linear-probe mini-batch size; 0 preserves full-batch training")
    parser.add_argument("--probe-learning-rate", type=float, default=1e-3)
    parser.add_argument("--probe-weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="limit each split for a smoke run")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--select-best-on-ood-val", action="store_true")
    parser.add_argument("--include-ood-test", action="store_true")
    args = parser.parse_args()
    if args.seed < 0 or args.probe_batch_size < 0 or args.probe_learning_rate <= 0 or args.probe_weight_decay < 0:
        raise ValueError("invalid seed or linear-probe optimizer setting")
    seed_everything(args.seed)
    device = torch.device(args.device)
    adapter = Camelyon17Metadata(args.dataset_root)
    transform = make_transform(args.resolution)
    loader_kwargs = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": device.type == "cuda"}

    model = load_dinov3_vits16(Path(args.repo), Path(args.checkpoint)).to(device)
    split_names = ("source_train", "source_id_val", "ood_val")
    datasets = {split: PatchDataset(records_for_split(adapter, split, args.limit), transform) for split in split_names}
    loaders = {split: DataLoader(dataset, shuffle=False, **loader_kwargs) for split, dataset in datasets.items()}
    features = {}
    for split, loader in loaders.items():
        print(f"extracting {split}: {len(datasets[split])} images")
        features[split] = extract_cls_features(model, loader, device=device)

    if args.probe_batch_size < 0 or args.probe_learning_rate <= 0 or args.probe_weight_decay < 0:
        raise ValueError("invalid linear-probe optimizer setting")
    seed_everything(args.seed)
    classifier, id_metrics = train_linear_probe(
        features["source_train"][0], features["source_train"][1],
        features["source_id_val"][0], features["source_id_val"][1],
        config=LinearProbeConfig(
            epochs=args.epochs,
            learning_rate=args.probe_learning_rate,
            weight_decay=args.probe_weight_decay,
            batch_size=args.probe_batch_size or None,
        ), device=device,
        selection_features=features["ood_val"][0] if args.select_best_on_ood_val else None,
        selection_labels=features["ood_val"][1] if args.select_best_on_ood_val else None,
    )
    # Evaluate the same classifier on OOD validation; do not refit on OOD data.
    ood_metrics = evaluate_linear_probe(classifier, features["ood_val"][0], features["ood_val"][1])
    metrics = {"id_val": id_metrics, "ood_val": ood_metrics}
    if args.include_ood_test:
        test_dataset = PatchDataset(records_for_split(adapter, "ood_test", args.limit), transform)
        test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
        print(f"extracting ood_test: {len(test_dataset)} images")
        test_features = extract_cls_features(model, test_loader, device=device)
        metrics["ood_test"] = evaluate_linear_probe(classifier, test_features[0], test_features[1])
    print(metrics)


if __name__ == "__main__":
    main()
