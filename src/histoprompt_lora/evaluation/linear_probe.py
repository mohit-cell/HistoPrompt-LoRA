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
    batch_size: int | None = None


def train_linear_probe(
    train_features: Any,
    train_labels: Any,
    validation_features: Any,
    validation_labels: Any,
    *,
    config: LinearProbeConfig | None = None,
    device: str = "cpu",
    selection_features: Any | None = None,
    selection_labels: Any | None = None,
) -> tuple[Any, dict[str, float]]:
    """Fit a linear classifier; optionally select its epoch on a validation split."""

    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError("PyTorch is required for linear-probe training") from exc
    cfg = config or LinearProbeConfig()
    if cfg.batch_size is not None and cfg.batch_size <= 0:
        raise ValueError("batch_size must be positive or None")
    if train_features.ndim != 2 or train_features.shape[1] != cfg.feature_dim:
        raise ValueError("train_features must have shape [N, feature_dim]")
    classifier = nn.Linear(cfg.feature_dim, cfg.classes).to(device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    # Keep mini-batch training data on CPU so the probe batch size controls
    # feature transfer and classifier memory. Preserve the historical
    # full-batch behavior when batch_size is None.
    train_on_device = cfg.batch_size is None
    if train_on_device:
        train_features = train_features.to(device)
        train_labels = train_labels.to(device)
    validation_features = validation_features.to(device)
    validation_labels = validation_labels.to(device)
    if (selection_features is None) != (selection_labels is None):
        raise ValueError("selection features and labels must be provided together")
    if selection_features is not None:
        if selection_features.ndim != 2 or selection_features.shape[1] != cfg.feature_dim:
            raise ValueError("selection_features must have shape [N, feature_dim]")
        if selection_labels.ndim != 1 or selection_features.shape[0] != selection_labels.shape[0]:
            raise ValueError("selection features and labels must have compatible lengths")
        selection_features = selection_features.to(device)
        selection_labels = selection_labels.to(device)
    best_state = None
    best_score = float("-inf")
    selected_epoch = cfg.epochs
    for epoch in range(1, cfg.epochs + 1):
        classifier.train()
        optimizer.zero_grad(set_to_none=True)
        if train_on_device:
            loss = nn.functional.cross_entropy(classifier(train_features), train_labels)
            loss.backward()
            optimizer.step()
        else:
            dataset = torch.utils.data.TensorDataset(train_features, train_labels)
            loader = torch.utils.data.DataLoader(
                dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=False,
            )
            loss = None
            for batch_features, batch_labels in loader:
                batch_features = batch_features.to(device)
                batch_labels = batch_labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                batch_loss = nn.functional.cross_entropy(classifier(batch_features), batch_labels)
                batch_loss.backward()
                optimizer.step()
                loss = batch_loss
            if loss is None:
                raise ValueError("train_features must be non-empty")
        if selection_features is not None:
            classifier.eval()
            with torch.inference_mode():
                selection_logits = classifier(selection_features)
                selection_predictions = selection_logits.argmax(dim=1)
            score = float((selection_predictions == selection_labels).float().mean().cpu())
            if score > best_score:
                best_score = score
                selected_epoch = epoch
                best_state = {name: value.detach().cpu().clone()
                              for name, value in classifier.state_dict().items()}
    if best_state is not None:
        classifier.load_state_dict(best_state)
    classifier.eval()
    with torch.inference_mode():
        if train_on_device:
            final_train_loss = nn.functional.cross_entropy(classifier(train_features), train_labels)
        else:
            # Evaluate the final loss in the same mini-batch regime used for
            # training; the feature tensor intentionally remains on CPU.
            total_loss = 0.0
            total_items = 0
            dataset = torch.utils.data.TensorDataset(train_features, train_labels)
            loader = torch.utils.data.DataLoader(
                dataset, batch_size=cfg.batch_size, shuffle=False, drop_last=False,
            )
            for batch_features, batch_labels in loader:
                batch_count = int(batch_labels.shape[0])
                batch_logits = classifier(batch_features.to(device))
                batch_loss = nn.functional.cross_entropy(batch_logits, batch_labels.to(device))
                total_loss += float(batch_loss.cpu()) * batch_count
                total_items += batch_count
            if total_items == 0:
                raise ValueError("train_features must be non-empty")
            final_train_loss = torch.tensor(total_loss / total_items, device=device)
    with torch.inference_mode():
        logits = classifier(validation_features)
        predictions = logits.argmax(dim=1)
        scores = logits[:, 1].sigmoid().detach().cpu().tolist()
        labels = validation_labels.detach().cpu().tolist()
        preds = predictions.detach().cpu().tolist()
    roc_auc = binary_roc_auc(labels, scores) if len(set(labels)) == 2 else float("nan")
    metrics = {"loss": float(final_train_loss.detach().cpu()), "accuracy": accuracy(labels, preds), "roc_auc": roc_auc}
    if best_state is not None:
        metrics["selected_epoch"] = float(selected_epoch)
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
