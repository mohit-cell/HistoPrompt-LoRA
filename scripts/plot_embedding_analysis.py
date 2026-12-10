#!/usr/bin/env python3
"""Create reproducible embedding and downstream diagnostic plots.

The script selects one deterministic, stratified sample set and reuses it for
every representation condition.  This is important: a visual difference must
not be caused by comparing different images.  It compares the original
pretrained DINOv3 representation with an adapted SSL checkpoint in one or
more prompt modes, and writes all numeric intermediates alongside the plots.

The script intentionally does not fit a classifier or select a checkpoint.
It visualizes fixed features and, when a probe-result JSON is supplied, can
plot predictions produced by an already-selected downstream probe.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from histoprompt_lora.data import Camelyon17Metadata


@dataclass(frozen=True, slots=True)
class PlotRecord:
    sample_id: str
    image_path: str
    tumor: int
    hospital: int
    split: str


def _require_plotting_dependencies() -> tuple[Any, Any, Any, Any]:
    try:
        import matplotlib.pyplot as plt
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        from sklearn.metrics import (
            adjusted_rand_score,
            normalized_mutual_info_score,
            silhouette_score,
        )
        from sklearn.cluster import KMeans
    except ImportError as exc:  # pragma: no cover - depends on cluster env
        raise RuntimeError(
            "Embedding plots require matplotlib, numpy, and scikit-learn; "
            "install them in the cluster environment before running this script."
        ) from exc
    return plt, PCA, TSNE, (adjusted_rand_score, normalized_mutual_info_score, silhouette_score, KMeans)


def select_records(adapter: Camelyon17Metadata, split: str, limit: int, seed: int) -> list[PlotRecord]:
    """Select a deterministic balanced subset across labels and hospitals."""

    records = [r for r in adapter.records() if r.effective_split == split]
    if not records:
        raise ValueError(f"no records found for split {split!r}")
    rng = np.random.default_rng(seed)
    groups: dict[tuple[int, int], list[Any]] = {}
    for record in records:
        groups.setdefault((int(record.center), int(record.tumor)), []).append(record)
    for group in groups.values():
        rng.shuffle(group)
    if limit <= 0 or limit >= len(records):
        selected = records
    else:
        keys = sorted(groups)
        selected = []
        cursor = 0
        while len(selected) < limit:
            added = False
            for key in keys:
                group = groups[key]
                if cursor < len(group) and len(selected) < limit:
                    selected.append(group[cursor])
                    added = True
            if not added:
                break
            cursor += 1
    return [
        PlotRecord(r.sample_id, str(r.image_path), int(r.tumor), int(r.center), split)
        for r in selected
    ]


def _make_transform(resolution: int) -> Any:
    try:
        import torch
        from torchvision.transforms import v2
    except ImportError as exc:  # pragma: no cover - cluster-only
        raise RuntimeError("Feature extraction requires the project PyTorch environment") from exc
    if resolution <= 0 or resolution % 16 != 0:
        raise ValueError("resolution must be a positive multiple of 16")
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((resolution, resolution), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


class _PlotDataset:
    def __init__(self, records: list[PlotRecord], transform: Any) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        from PIL import Image

        record = self.records[index]
        with Image.open(record.image_path) as image:
            return self.transform(image.convert("RGB")), record.hospital


def _load_models(args: argparse.Namespace, device: Any) -> dict[str, Any]:
    """Load baseline and adapted representations without changing weights."""

    import torch
    from histoprompt_lora.models.backbones.dinov3 import load_dinov3_vits16
    from histoprompt_lora.models.prompts import DomainPromptBank, PromptedDINOv3

    baseline = load_dinov3_vits16(args.repo, args.backbone_checkpoint).to(device).eval()
    models: dict[str, Any] = {"dino_pretrained": (baseline, "baseline")}
    if args.adapted_checkpoint:
        payload = torch.load(args.adapted_checkpoint, map_location="cpu", weights_only=False)
        state = payload.get("student")
        if not isinstance(state, dict):
            raise ValueError("adapted checkpoint must contain a format-2 student state")
        adapted_backbone = load_dinov3_vits16(args.repo, args.backbone_checkpoint)
        prompt_bank = DomainPromptBank(
            source_hospitals=(0, 3, 4),
            strict_updates="prompt_bank.hospital_banks.0" in state,
        )
        adapted = PromptedDINOv3(adapted_backbone, prompt_bank)
        adapted.load_state_dict(state, strict=True)
        models[f"adapted_{args.adapted_mode}"] = (adapted.to(device).eval(), args.adapted_mode)
    return models


def _extract(model: Any, mode: str, dataset: Any, batch_size: int, workers: int, device: Any) -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader
    from histoprompt_lora.models.backbones.dinov3 import extract_normalized_cls

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=device.type == "cuda")
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for images, hospitals in loader:
            images = images.to(device, non_blocking=True)
            hospitals = hospitals.to(device, non_blocking=True)
            if mode == "baseline":
                features = extract_normalized_cls(model, images)
            else:
                features = model(images, hospitals, mode=mode)["x_norm_clstoken"]
            outputs.append(features.float().cpu().numpy())
    if not outputs:
        raise ValueError("feature extraction produced no samples")
    return np.concatenate(outputs, axis=0)


def _plot_scatter(plt: Any, points: np.ndarray, values: np.ndarray, title: str, path: Path, labels: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for value, label in sorted(zip(np.unique(values), labels), key=lambda pair: pair[0]):
        mask = values == value
        ax.scatter(points[mask, 0], points[mask, 1], s=10, alpha=0.65, label=label)
    ax.set_title(title)
    ax.set_xlabel("component 1")
    ax.set_ylabel("component 2")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_metrics(features: dict[str, np.ndarray], records: list[PlotRecord], output: Path, seed: int) -> None:
    _, PCA, _, metric_fns = _require_plotting_dependencies()
    adjusted_rand_score, normalized_mutual_info_score, silhouette_score, KMeans = metric_fns
    labels = np.asarray([r.tumor for r in records])
    domains = np.asarray([r.hospital for r in records])
    rows: dict[str, Any] = {"seed": seed, "samples": len(records), "conditions": {}}
    for name, matrix in features.items():
        reduced = PCA(n_components=2, random_state=seed).fit_transform(matrix)
        clusters = KMeans(n_clusters=len(np.unique(labels)), n_init=10, random_state=seed).fit_predict(matrix)
        rows["conditions"][name] = {
            "feature_dim": int(matrix.shape[1]),
            "label_silhouette": float(silhouette_score(matrix, labels)) if len(np.unique(labels)) > 1 else None,
            "domain_silhouette": float(silhouette_score(matrix, domains)) if len(np.unique(domains)) > 1 else None,
            "label_ari": float(adjusted_rand_score(labels, clusters)),
            "label_nmi": float(normalized_mutual_info_score(labels, clusters)),
            "pca_variance_2d": float(PCA(n_components=2, random_state=seed).fit(matrix).explained_variance_ratio_.sum()),
        }
    (output / "cluster_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--backbone-checkpoint", required=True)
    parser.add_argument("--adapted-checkpoint", default=None)
    parser.add_argument("--adapted-mode", choices=("shared", "disabled"), default="shared")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", choices=("source_train", "source_id_val", "ood_val", "ood_test"), default="ood_val")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.limit < 0 or args.batch_size <= 0 or args.workers < 0 or args.perplexity <= 0:
        raise ValueError("limit must be nonnegative; batch size and perplexity must be positive")
    plt, PCA, TSNE, _ = _require_plotting_dependencies()
    import torch

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = select_records(Camelyon17Metadata(args.dataset_root), args.split, args.limit, args.seed)
    (output / "records.json").write_text(json.dumps([asdict(r) for r in records], indent=2), encoding="utf-8")
    device = torch.device(args.device if hasattr(args, "device") else "cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    transform = _make_transform(args.resolution)
    dataset = _PlotDataset(records, transform)
    models = _load_models(args, device)
    features = {name: _extract(model, mode, dataset, args.batch_size, args.workers, device)
                for name, (model, mode) in models.items()}
    np.savez_compressed(output / "embeddings.npz", **features,
                        labels=np.asarray([r.tumor for r in records]),
                        hospitals=np.asarray([r.hospital for r in records]))
    _write_metrics(features, records, output, args.seed)
    for name, matrix in features.items():
        pca = PCA(n_components=2, random_state=args.seed)
        pca_points = pca.fit_transform(matrix)
        _plot_scatter(plt, pca_points, np.asarray([r.tumor for r in records]),
                      f"{name}: PCA by tumor label", output / f"{name}_pca_label.png", ["normal", "tumor"])
        domain_values = np.asarray([r.hospital for r in records])
        domain_labels = [f"hospital {int(v)}" for v in sorted(np.unique(domain_values))]
        _plot_scatter(plt, pca_points, domain_values, f"{name}: PCA by hospital", output / f"{name}_pca_hospital.png", domain_labels)
        tsne = TSNE(n_components=2, perplexity=min(args.perplexity, max(5.0, (len(records) - 1) / 3)),
                    init="pca", learning_rate="auto", random_state=args.seed)
        tsne_points = tsne.fit_transform(matrix)
        _plot_scatter(plt, tsne_points, np.asarray([r.tumor for r in records]),
                      f"{name}: t-SNE by tumor label", output / f"{name}_tsne_label.png", ["normal", "tumor"])
        _plot_scatter(plt, tsne_points, domain_values, f"{name}: t-SNE by hospital", output / f"{name}_tsne_hospital.png", domain_labels)
    print(json.dumps({"split": args.split, "samples": len(records), "conditions": list(features),
                      "output_dir": str(output)}, indent=2))


if __name__ == "__main__":
    main()
