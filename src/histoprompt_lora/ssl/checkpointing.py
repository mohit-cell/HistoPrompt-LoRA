"""Atomic, resumable checkpoints for prompt-only SSL runs."""

from __future__ import annotations

import hashlib
import os
import random
import tempfile
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(path: str | Path, *, student: Any, teacher: Any, loss: Any,
                    optimizer: Any, epoch: int, step: int, config: dict[str, Any] | None = None,
                    student_head: Any | None = None, teacher_head: Any | None = None,
                    scaler: Any | None = None) -> dict[str, Any]:
    """Save all state needed to resume, using a same-directory atomic rename."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyTorch is required for checkpointing") from exc
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 2,
        "student": student.state_dict(), "teacher": teacher.state_dict(),
        "loss": loss.state_dict(), "optimizer": optimizer.state_dict(),
        "student_head": student_head.state_dict() if student_head is not None else None,
        "teacher_head": teacher_head.state_dict() if teacher_head is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch), "step": int(step), "config": config or {},
        "rng_python": random.getstate(), "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    os.close(fd)
    temporary_path = Path(temporary)
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, target)
    finally:
        temporary_path.unlink(missing_ok=True)
    return {"path": str(target), "sha256": _sha256(target), "epoch": int(epoch), "step": int(step)}


def load_checkpoint(path: str | Path, *, student: Any, teacher: Any, loss: Any, optimizer: Any,
                    student_head: Any | None = None, teacher_head: Any | None = None,
                    scaler: Any | None = None) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyTorch is required for checkpointing") from exc
    payload = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=False)
    student.load_state_dict(payload["student"])
    teacher.load_state_dict(payload["teacher"])
    loss.load_state_dict(payload["loss"])
    if student_head is not None:
        if payload.get("student_head") is None:
            raise ValueError("checkpoint is missing required student_head state")
        student_head.load_state_dict(payload["student_head"])
    if teacher_head is not None:
        if payload.get("teacher_head") is None:
            raise ValueError("checkpoint is missing required teacher_head state")
        teacher_head.load_state_dict(payload["teacher_head"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    optimizer.load_state_dict(payload["optimizer"])
    parameter = next(iter(optimizer.param_groups[0]["params"]), None)
    if parameter is not None:
        device = parameter.device
        for state in optimizer.state.values():
            for key, value in list(state.items()):
                if hasattr(value, "to"):
                    state[key] = value.to(device)
    random.setstate(payload["rng_python"])
    torch.set_rng_state(payload["rng_torch"])
    if payload.get("rng_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["rng_cuda"])
    return {"epoch": int(payload["epoch"]), "step": int(payload["step"]), "config": payload.get("config", {})}
