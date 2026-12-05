#!/usr/bin/env python3
"""Compare learned prompt banks across two format-2 SSL checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def prompt_state(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path.expanduser(), map_location="cpu", weights_only=False)
    if payload.get("format_version") != 2:
        raise ValueError(f"{path} is not a format-2 checkpoint")
    student = payload.get("student")
    if not isinstance(student, dict):
        raise ValueError(f"{path} has no student state")
    result = {}
    for key in ("prompt_bank.shared", "prompt_bank.hospital"):
        value = student.get(key)
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"{path} is missing {key}")
        result[key] = value.float().cpu()
    return result


def summarize(before: torch.Tensor, after: torch.Tensor) -> dict[str, float]:
    delta = after - before
    before_flat = before.reshape(-1)
    after_flat = after.reshape(-1)
    return {
        "before_mean": float(before.mean()),
        "before_std": float(before.std()),
        "after_mean": float(after.mean()),
        "after_std": float(after.std()),
        "mean_abs_change": float(delta.abs().mean()),
        "max_abs_change": float(delta.abs().max()),
        "l2_change": float(delta.norm()),
        "relative_l2_change": float(delta.norm() / before_flat.norm().clamp_min(1e-12)),
        "flattened_cosine": float(torch.nn.functional.cosine_similarity(
            before_flat.unsqueeze(0), after_flat.unsqueeze(0), dim=1,
        )[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True, help="earlier checkpoint, e.g. epoch 1")
    parser.add_argument("--after", required=True, help="later checkpoint, e.g. epoch 20")
    args = parser.parse_args()
    before_path = Path(args.before)
    after_path = Path(args.after)
    before = prompt_state(before_path)
    after = prompt_state(after_path)
    if any(before[key].shape != after[key].shape for key in before):
        raise ValueError("prompt shapes differ between checkpoints")
    print({
        "before_checkpoint": str(before_path),
        "after_checkpoint": str(after_path),
        "shared": summarize(before["prompt_bank.shared"], after["prompt_bank.shared"]),
        "hospital": summarize(before["prompt_bank.hospital"], after["prompt_bank.hospital"]),
        "note": "The earlier checkpoint is after epoch 1, not the pre-training initialization.",
    })


if __name__ == "__main__":
    main()
