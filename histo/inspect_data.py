"""Print official split/site counts and optionally render source training crops."""

import argparse
import json

import torch
from torchvision.utils import save_image

from .data import Patches, audit, open_dataset
from .settings import asset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grid", help="Optional PNG of four training patches and their eight views"
    )
    args = parser.parse_args()
    ds = open_dataset(asset("WILDS_ROOT"))
    print(json.dumps(audit(ds), indent=2))
    if args.grid:
        from torchvision.transforms import functional as F

        torch.manual_seed(42)
        samples = Patches(ds, "train", 128, ssl=True, limit=4)
        tiles = []
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        for sample in samples:
            original = F.to_tensor(ds.get_input(sample["sample"]))
            tiles.append(F.resize(original, [128, 128]))
            tiles.extend(
                F.resize(view * std + mean, [128, 128]) for view in sample["views"]
            )
        save_image(tiles, args.grid, nrow=9)


if __name__ == "__main__":
    main()
