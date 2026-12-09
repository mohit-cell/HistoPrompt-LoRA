"""Explicitly different sample contracts for label-free SSL and labeled probes."""

import hashlib
from collections import Counter

import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from wilds.datasets.camelyon17_dataset import Camelyon17Dataset

NORMALIZE = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def open_dataset(root):
    return Camelyon17Dataset(
        root_dir=str(root), download=False, split_scheme="official"
    )


def split_indices(dataset, split):
    return (
        torch.as_tensor(dataset.split_array == dataset.split_dict[split])
        .nonzero()
        .flatten()
    )


def hospitals(dataset):
    return dataset.metadata_array[:, dataset.metadata_fields.index("hospital")]


def audit(dataset):
    sites = hospitals(dataset)
    groups = {s: split_indices(dataset, s) for s in ("train", "id_val", "val", "test")}
    counts = {
        s: dict(sorted(Counter(sites[ix].tolist()).items())) for s, ix in groups.items()
    }
    source = set(counts["train"])
    val, test = set(counts["val"]), set(counts["test"])
    if (
        any(not c for c in counts.values())
        or not set(counts["id_val"]) <= source
        or source & (val | test)
        or val & test
    ):
        raise ValueError(f"Unexpected official hospital split: {counts}")
    # Hash the actual metadata, including sample identifiers and split assignments.
    from pathlib import Path

    fingerprint = hashlib.sha256(
        (Path(dataset.data_dir) / "metadata.csv").read_bytes()
    ).hexdigest()
    if len(set(dataset._input_array)) != len(dataset):
        raise ValueError("Duplicate patch paths in Camelyon17 metadata")
    return {
        "sites": sorted(source),
        "split_hospital_counts": counts,
        "metadata_sha256": fingerprint,
    }


class RightAngleRotation:
    def __call__(self, image):
        return image.rotate(90 * int(torch.randint(4, ())))


def crop(size, area):
    return T.Compose(
        [
            T.RandomResizedCrop(size, scale=area),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            RightAngleRotation(),
            T.RandomApply([T.ColorJitter(0.2, 0.2, 0.2, 0.05)], p=0.8),
            T.RandomApply([T.GaussianBlur(3, (0.1, 1.0))], p=0.2),
            T.ToTensor(),
            NORMALIZE,
        ]
    )


def evaluation_transform(size):
    return T.Compose([T.Resize((size, size)), T.ToTensor(), NORMALIZE])


class Patches(Dataset):
    def __init__(
        self, dataset, split, size, *, ssl=False, local_size=96, limit=0, seed=42
    ):
        if ssl and split != "train":
            raise ValueError("SSL requires the official train split")
        self.dataset = dataset
        self.indices = split_indices(dataset, split)
        if limit:
            order = torch.randperm(
                len(self.indices), generator=torch.Generator().manual_seed(seed)
            )
            self.indices = self.indices[order[:limit]]
        self.sites = hospitals(dataset)
        self.ssl = ssl
        self.global_view = crop(size, (0.5, 1.0))
        self.local_view = crop(local_size, (0.2, 0.5))
        self.eval_view = evaluation_transform(size)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = int(self.indices[index])
        image = self.dataset.get_input(row)
        site = int(self.sites[row])
        if self.ssl:
            views = [self.global_view(image) for _ in range(2)]
            views.extend(self.local_view(image) for _ in range(6))
            return {"views": views, "hospital": site, "sample": row}
        return self.eval_view(image), int(self.dataset.y_array[row]), site
