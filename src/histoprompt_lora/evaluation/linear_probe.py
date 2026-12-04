"""Dependency-light metric helpers and a PyTorch linear-probe trainer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


def accuracy(labels: Iterable[int], predictions: Iterable[int]) -> float:
    labels_list = list(labels)
    predictions_list = list(predictions)
    if len(labels_list) != len(predictions_list) or not labels_list:
        raise ValueError("labels and predictions must be non-empty and equally sized")
    return sum(label == prediction for label, prediction in zip(labels_list, predictions_list)) / len(labels_list)


def binary_roc_auc(labels: Iterable[int], scores: Iterable[float]) -> float:
    """Compute binary ROC-AUC without requiring scikit-learn."""

    pairs = sorted(zip(scores, labels), key=lambda pair: pair[0])
    positives = sum(label == 1 for _, label in pairs)
    negatives = sum(label == 0 for _, label in pairs)
    if positives == 0 or negatives == 0:
        raise ValueError("ROC-AUC requires both binary classes")
    rank_sum = 0.0
    index = 0
    while index < len(pairs):
        end = index + 1
        while end < len(pairs) and pairs[end][0] == pairs[index][0]:
            end += 1
        average_rank = (index + 1 + end) / 2
        rank_sum += sum(label == 1 for _, label in pairs[index:end]) * average_rank
        index = end
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


@dataclass(frozen=True, slots=True)
class LinearProbeConfig:
    feature_dim: int = 384
    classes: int = 2
    epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4


def train_linear_probe(
    train_features: Any,
    train_labels: Any,
    validation_features: Any,
    validation_labels: Any,
    *,
    config: LinearProbeConfig | None = None,
    device: str = "cpu",
) -> tuple[Any, dict[str, float]]:
    """Fit a linear classifier; the representation tensors remain frozen."""

    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError("PyTorch is required for linear-probe training") from exc
    cfg = config or LinearProbeConfig()
    if train_features.ndim != 2 or train_features.shape[1] != cfg.feature_dim:
        raise ValueError("train_features must have shape [N, feature_dim]")
    classifier = nn.Linear(cfg.feature_dim, cfg.classes).to(device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    train_features = train_features.to(device)
    train_labels = train_labels.to(device)
    validation_features = validation_features.to(device)
    validation_labels = validation_labels.to(device)
    for _ in range(cfg.epochs):
        classifier.train()
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(classifier(train_features), train_labels)
        loss.backward()
        optimizer.step()
    classifier.eval()
    with torch.inference_mode():
        logits = classifier(validation_features)
        predictions = logits.argmax(dim=1)
        scores = logits[:, 1].sigmoid().detach().cpu().tolist()
        labels = validation_labels.detach().cpu().tolist()
        preds = predictions.detach().cpu().tolist()
    roc_auc = binary_roc_auc(labels, scores) if len(set(labels)) == 2 else float("nan")
    metrics = {"loss": float(loss.detach().cpu()), "accuracy": accuracy(labels, preds), "roc_auc": roc_auc}
    return classifier, metrics


def evaluate_linear_probe(classifier: Any, features: Any, labels: Any) -> dict[str, float]:
    """Evaluate one already-fitted classifier on another split."""

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError("PyTorch is required for linear-probe evaluation") from exc
    classifier.eval()
    with torch.inference_mode():
        logits = classifier(features.to(next(classifier.parameters()).device))
        labels_list = labels.detach().cpu().tolist()
        predictions = logits.argmax(dim=1).detach().cpu().tolist()
        scores = logits[:, 1].sigmoid().detach().cpu().tolist()
    return {"accuracy": accuracy(labels_list, predictions), "roc_auc": binary_roc_auc(labels_list, scores)}
