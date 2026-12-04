"""Exponential-moving-average teacher updates."""

from __future__ import annotations

from typing import Any


def ema_update(teacher: Any, student: Any, momentum: float) -> None:
    """Update teacher parameters/buffers without creating autograd edges."""

    if not 0 <= momentum <= 1:
        raise ValueError("EMA momentum must be in [0, 1]")
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError("PyTorch is required for EMA updates") from exc
    student_parameters = dict(student.named_parameters())
    with torch.no_grad():
        for name, teacher_parameter in teacher.named_parameters():
            source = student_parameters.get(name)
            if source is None:
                source = student_parameters.get(f"module.{name}")
            if source is None:
                raise KeyError(f"student is missing EMA parameter {name}")
            teacher_parameter.mul_(momentum).add_(source, alpha=1 - momentum)
        student_buffers = dict(student.named_buffers())
        for name, teacher_buffer in teacher.named_buffers():
            if name in student_buffers:
                teacher_buffer.copy_(student_buffers[name])
