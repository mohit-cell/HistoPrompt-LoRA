"""Fit a frozen-feature linear probe, or evaluate a previously selected probe."""

import argparse
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import Patches, audit, open_dataset
from .model import Encoder, load_backbone, restore_adaptation
from .runtime import (
    device_for,
    load_checkpoint,
    new_directory,
    report,
    save_checkpoint,
    seed_all,
    sha256,
)
from .settings import asset


@torch.inference_mode()
def extract(model, dataset, split, mode, size, batch, workers, device, limit, seed):
    samples = Patches(dataset, split, size, limit=limit, seed=seed)
    loader = DataLoader(
        samples, batch_size=batch, num_workers=workers, pin_memory=device.type == "cuda"
    )
    # Allocate once. A full source feature matrix occupies about 0.45 GiB on the host.
    features = torch.empty(len(samples), 384)
    labels = torch.empty(len(samples), dtype=torch.long)
    offset = 0
    for images, targets, sites in loader:
        end = offset + len(targets)
        features[offset:end] = model(
            images.to(device), mode, sites if mode == "source" else None
        ).cpu()
        labels[offset:end] = targets
        offset = end
    return TensorDataset(features, labels)


@torch.no_grad()
def metrics(classifier, data, device):
    predictions = []
    for features, _ in DataLoader(data, batch_size=1024):
        predictions.append(classifier(features.to(device)).float().cpu())
    logits = torch.cat(predictions)
    labels = data.tensors[1]
    auc = None
    if labels.unique().numel() == 2:
        auc = float(roc_auc_score(labels.numpy(), logits.softmax(1)[:, 1].numpy()))
    return {
        "accuracy": (logits.argmax(1) == labels).float().mean().item(),
        "roc_auc": auc,
        "samples": len(labels),
    }


def get_encoder(bundle, info, device):
    if (
        info != bundle["dataset"]
        or sha256(asset("DINO_WEIGHTS")) != bundle["weights_sha256"]
    ):
        raise ValueError(
            "Dataset metadata or base checkpoint differs from the training artifact"
        )
    model = Encoder(load_backbone(), bundle["config"]["variant"], info["sites"])
    if bundle["config"]["variant"] != "pretrained":
        restore_adaptation(model, bundle["adaptation"])
    return model.requires_grad_(False).eval().to(device)


def fit(args, dataset, info, device):
    if args.encoder:
        bundle = load_checkpoint(args.encoder)
        if args.resolution and args.resolution != bundle["config"]["resolution"]:
            raise ValueError("Adapted features must use the training resolution")
    else:
        bundle = {
            "dataset": info,
            "weights_sha256": sha256(asset("DINO_WEIGHTS")),
            "config": {"variant": "pretrained", "resolution": args.resolution or 128},
            "adaptation": {},
        }
    model = get_encoder(bundle, info, device)
    mode = args.mode
    if mode == "source":
        validation = ["id_val"]
    else:
        validation = ["id_val", "val"]
    if args.epochs < 1 or args.limit < 0:
        raise ValueError("epochs must be positive and limit must be nonnegative")
    output = new_directory(args.out)
    size = bundle["config"]["resolution"]
    data = {
        split: extract(
            model,
            dataset,
            split,
            mode,
            size,
            args.batch,
            args.workers,
            device,
            args.limit,
            args.seed,
        )
        for split in ["train", *validation]
    }
    # Variants allocate different numbers of adapter parameters. Reset the probe
    # seed so every comparison starts from the same classifier initialization.
    seed_all(args.seed)
    classifier = nn.Linear(384, 2).to(device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=0.001, weight_decay=0.0)
    train = DataLoader(
        data["train"],
        batch_size=256,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    selection = validation[-1]
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        for features, labels in train:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(
                classifier(features.to(device)), labels.to(device)
            )
            loss.backward()
            optimizer.step()
        results = {
            split: metrics(classifier, data[split], device) for split in validation
        }
        report(output, epoch=epoch, **results)
        if results[selection]["accuracy"] > best:
            best = results[selection]["accuracy"]
            save_checkpoint(
                output / "probe.pt",
                {
                    "encoder": bundle,
                    "mode": mode,
                    "classifier": classifier.state_dict(),
                    "epoch": epoch,
                    "validation": results,
                    "seed": args.seed,
                    "limit": args.limit,
                },
            )
    selected = load_checkpoint(output / "probe.pt")
    classifier.load_state_dict(selected["classifier"])
    report(
        output,
        event="selected",
        epoch=selected["epoch"],
        validation=selected["validation"],
        train=metrics(classifier, data["train"], device),
    )


def test(args, dataset, info, device):
    chosen = load_checkpoint(args.probe)
    bundle, mode = chosen["encoder"], chosen["mode"]
    if mode == "source":
        raise ValueError("Source diagnostic probes apply only to known hospitals")
    if chosen["limit"] or bundle["config"].get("limit", 0):
        raise ValueError("Use full-data training and probe artifacts for final testing")
    model = get_encoder(bundle, info, device)
    classifier = nn.Linear(384, 2).to(device)
    classifier.load_state_dict(chosen["classifier"])
    output = new_directory(args.out)
    data = extract(
        model,
        dataset,
        "test",
        mode,
        bundle["config"]["resolution"],
        args.batch,
        args.workers,
        device,
        0,
        chosen["seed"],
    )
    results = metrics(classifier, data, device)
    id_acc = chosen["validation"]["id_val"]["accuracy"]
    report(
        output,
        mode=mode,
        probe_sha256=sha256(args.probe),
        epoch=chosen["epoch"],
        test=results,
        id_minus_ood_accuracy=id_acc - results["accuracy"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit_cmd = commands.add_parser("fit")
    test_cmd = commands.add_parser("test")
    for cmd in (fit_cmd, test_cmd):
        cmd.add_argument("--out", required=True, type=Path)
        cmd.add_argument(
            "--batch", type=int, default=64, help="Image feature extraction batch size"
        )
        cmd.add_argument("--workers", type=int, default=4)
        cmd.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    fit_cmd.add_argument(
        "--encoder", type=Path, help="SSL encoder.pt; omit for pretrained E0"
    )
    fit_cmd.add_argument(
        "--mode", choices=["transfer", "stripped", "source"], default="transfer"
    )
    fit_cmd.add_argument("--resolution", type=int, choices=[96, 128])
    fit_cmd.add_argument("--epochs", type=int, default=20)
    fit_cmd.add_argument(
        "--limit", type=int, default=0, help="Per-split smoke-test subset size"
    )
    fit_cmd.add_argument("--seed", type=int, default=42)
    test_cmd.add_argument("--probe", type=Path, required=True)
    args = parser.parse_args()
    seed_all(getattr(args, "seed", 42))
    dataset = open_dataset(asset("WILDS_ROOT"))
    info = audit(dataset)
    device = device_for(args.device)
    if args.command == "fit":
        fit(args, dataset, info, device)
    else:
        test(args, dataset, info, device)


if __name__ == "__main__":
    main()
