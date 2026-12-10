#!/usr/bin/env python3
"""Train the selected mini-batch linear probe and save error diagnostics.

This script is deliberately separate from embedding visualization. It follows
the established protocol: fit on source-train, select the probe epoch using
OOD validation accuracy, then evaluate the frozen selected classifier on ID
validation, OOD validation, and finally OOD test. It never refits on OOD data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from histoprompt_lora.evaluation.linear_probe import LinearProbeConfig, train_linear_probe
from histoprompt_lora.models.backbones.dinov3 import extract_normalized_cls, load_dinov3_vits16
from histoprompt_lora.utils import seed_everything

from run_prompt_probe import (
    LabeledPatchDataset,
    extract_features,
    load_prompted_student,
    make_transform,
    records_for_split,
)
from histoprompt_lora.data import Camelyon17Metadata


def _require_plotting() -> tuple[Any, Any, Any]:
    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import (
            average_precision_score,
            confusion_matrix,
            precision_recall_curve,
            roc_auc_score,
            roc_curve,
        )
    except ImportError as exc:  # pragma: no cover - cluster-only
        raise RuntimeError("Install matplotlib and scikit-learn before running diagnostics") from exc
    return plt, (average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve), np


def _extract_baseline(model: Any, loader: Any, device: Any) -> tuple[Any, Any]:
    import torch

    features, labels = [], []
    with torch.inference_mode():
        for images, batch_labels, _hospitals in loader:
            features.append(extract_normalized_cls(model, images.to(device, non_blocking=True)).float().cpu())
            labels.append(batch_labels.cpu())
    return torch.cat(features), torch.cat(labels)


def _predictions(classifier: Any, features: Any, labels: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch

    with torch.inference_mode():
        logits = classifier(features.to(next(classifier.parameters()).device))
        scores = logits[:, 1].sigmoid().cpu().numpy()
        predictions = logits.argmax(dim=1).cpu().numpy()
    return labels.cpu().numpy(), predictions, scores


def _save_split_plots(plt: Any, metric_fns: Any, labels: np.ndarray, predictions: np.ndarray,
                      scores: np.ndarray, split: str, output: Path) -> dict[str, Any]:
    average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve = metric_fns
    matrix = confusion_matrix(labels, predictions, labels=[0, 1]).tolist()
    true_negative, false_positive = matrix[0]
    false_negative, true_positive = matrix[1]
    accuracy = (true_negative + true_positive) / len(labels) if len(labels) else 0.0
    precision_normal = true_negative / (true_negative + false_negative) if true_negative + false_negative else 0.0
    recall_normal = true_negative / (true_negative + false_positive) if true_negative + false_positive else 0.0
    f1_normal = (2 * precision_normal * recall_normal / (precision_normal + recall_normal)
                 if precision_normal + recall_normal else 0.0)
    precision_tumor = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall_tumor = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1_tumor = (2 * precision_tumor * recall_tumor / (precision_tumor + recall_tumor)
                if precision_tumor + recall_tumor else 0.0)
    balanced_accuracy = (recall_normal + recall_tumor) / 2.0
    fpr, tpr, _ = roc_curve(labels, scores)
    precision_curve, recall_curve, _ = precision_recall_curve(labels, scores)
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    for row in range(2):
        for col in range(2):
            ax.text(col, row, matrix[row][col], ha="center", va="center")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["normal", "tumor"],
           yticklabels=["normal", "tumor"], xlabel="predicted", ylabel="actual",
           title=f"{split}: confusion matrix")
    fig.tight_layout(); fig.savefig(output / f"{split}_confusion_matrix.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"ROC-AUC {roc_auc_score(labels, scores):.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set(xlabel="false-positive rate", ylabel="true-positive rate", title=f"{split}: ROC")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(output / f"{split}_roc.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall_curve, precision_curve, label=f"AP {average_precision_score(labels, scores):.4f}")
    ax.set(xlabel="recall", ylabel="precision", title=f"{split}: precision-recall")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(output / f"{split}_pr.png", dpi=180); plt.close(fig)
    return {
        "confusion_matrix": matrix,
        "accuracy": float(accuracy),
        "precision_normal": float(precision_normal),
        "recall_normal": float(recall_normal),
        "f1_normal": float(f1_normal),
        "precision_tumor": float(precision_tumor),
        "recall_tumor": float(recall_tumor),
        "f1_tumor": float(f1_tumor),
        "specificity": float(recall_normal),
        "balanced_accuracy": float(balanced_accuracy),
        "macro_f1": float((f1_normal + f1_tumor) / 2.0),
        "support_normal": int(true_negative + false_positive),
        "support_tumor": int(false_negative + true_positive),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--backbone-checkpoint", required=True)
    parser.add_argument("--adapted-checkpoint", default=None)
    parser.add_argument("--prompt-mode", choices=("shared", "disabled"), default="shared")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--probe-batch-size", type=int, default=256)
    parser.add_argument("--probe-learning-rate", type=float, default=1e-3)
    parser.add_argument("--probe-weight-decay", type=float, default=0.0)
    parser.add_argument("--probe-epochs", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-ood-test", action="store_true")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.probe_batch_size <= 0 or args.probe_epochs <= 0 or args.batch_size <= 0 or args.workers < 0:
        raise ValueError("batch sizes and epochs must be positive; workers must be nonnegative")
    plt, metric_fns, _ = _require_plotting()
    import torch
    from torch.utils.data import DataLoader

    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    adapter = Camelyon17Metadata(args.dataset_root)
    transform = make_transform(args.resolution)
    splits = ("source_train", "source_id_val", "ood_val") + (("ood_test",) if args.include_ood_test else ())
    datasets = {split: LabeledPatchDataset(records_for_split(adapter, split, args.limit), transform) for split in splits}
    kwargs = {"batch_size": args.batch_size, "shuffle": False, "num_workers": args.workers,
              "pin_memory": device.type == "cuda"}
    loaders = {split: DataLoader(dataset, **kwargs) for split, dataset in datasets.items()}
    if args.adapted_checkpoint:
        model = load_prompted_student(Path(args.repo), Path(args.backbone_checkpoint), Path(args.adapted_checkpoint), device)
        features = {}
        for split in splits:
            print(f"extracting {split} with prompt mode {args.prompt_mode}: {len(datasets[split])} images")
            features[split] = extract_features(model, loaders[split], mode=args.prompt_mode, device=device)
    else:
        model = load_dinov3_vits16(Path(args.repo), Path(args.backbone_checkpoint)).to(device).eval()
        features = {}
        for split in splits:
            print(f"extracting {split} with original DINOv3: {len(datasets[split])} images")
            features[split] = _extract_baseline(model, loaders[split], device)
    seed_everything(args.seed)
    classifier, id_metrics = train_linear_probe(
        features["source_train"][0], features["source_train"][1],
        features["source_id_val"][0], features["source_id_val"][1],
        config=LinearProbeConfig(epochs=args.probe_epochs, learning_rate=args.probe_learning_rate,
                                 weight_decay=args.probe_weight_decay, batch_size=args.probe_batch_size),
        device=device, selection_features=features["ood_val"][0], selection_labels=features["ood_val"][1],
    )
    results: dict[str, Any] = {"config": {
        "prompt_mode": args.prompt_mode if args.adapted_checkpoint else "disabled",
        "resolution": args.resolution,
        "probe_batch_size": args.probe_batch_size,
        "probe_learning_rate": args.probe_learning_rate,
        "probe_weight_decay": args.probe_weight_decay,
        "probe_epochs": args.probe_epochs,
        "seed": args.seed,
    }}
    id_labels, id_predictions, id_scores = _predictions(classifier, *features["source_id_val"])
    results["id_val"] = {
        **id_metrics,
        **_save_split_plots(plt, metric_fns, id_labels, id_predictions, id_scores, "id_val", output),
    }
    for split in ("ood_val", "ood_test") if args.include_ood_test else ("ood_val",):
        labels, predictions, scores = _predictions(classifier, *features[split])
        results[split] = _save_split_plots(plt, metric_fns, labels, predictions, scores, split, output)
    (output / "diagnostics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
