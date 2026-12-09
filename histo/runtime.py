"""Local runtime selection and atomic experiment artifacts."""

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device_for(name):
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise ValueError("Use one Python process on one allocated GPU for this trainer")
    return torch.device(name)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_checkpoint(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def report(output, **values):
    line = json.dumps(values, allow_nan=False)
    print(line, flush=True)
    with (Path(output) / "metrics.jsonl").open("a") as log:
        log.write(line + "\n")


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def new_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path
