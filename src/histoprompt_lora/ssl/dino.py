"""CLS-level DINO projection head and cross-view loss."""

from __future__ import annotations

from typing import Any

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - environment-dependent
    torch = None  # type: ignore[assignment]

    class _Module:
        pass

    nn = type("nn", (), {"Module": _Module})  # type: ignore[assignment,misc]


class DINOHead(nn.Module):
    """Temporary projection head discarded after SSL adaptation."""

    def __init__(self, in_dim: int = 384, hidden_dim: int = 1024, bottleneck_dim: int = 256, prototypes: int = 8192) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required to instantiate DINOHead")
        super().__init__()
        if min(in_dim, hidden_dim, bottleneck_dim, prototypes) <= 0:
            raise ValueError("head dimensions must be positive")
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.prototypes = nn.Linear(bottleneck_dim, prototypes, bias=False)
        nn.init.normal_(self.prototypes.weight, std=0.02)

    def forward(self, features: Any) -> Any:
        projected = nn.functional.normalize(self.mlp(features), dim=-1)
        normalized_weight = nn.functional.normalize(self.prototypes.weight, dim=1)
        # Keep DINO logits/loss numerically stable when the forward path uses
        # CUDA float16 autocast; gradients still flow through the cast.
        return nn.functional.linear(projected, normalized_weight).float()


class DINOLoss(nn.Module):
    """DINO cross-view loss for two teacher globals and eight student views."""

    def __init__(self, *, student_temperature: float = 0.1, teacher_temperature: float = 0.04, center_momentum: float = 0.9, prototypes: int = 8192) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required to instantiate DINOLoss")
        super().__init__()
        if student_temperature <= 0 or teacher_temperature <= 0:
            raise ValueError("temperatures must be positive")
        if not 0 <= center_momentum < 1:
            raise ValueError("center_momentum must be in [0, 1)")
        if prototypes <= 0:
            raise ValueError("prototypes must be positive")
        self.student_temperature = student_temperature
        self.teacher_temperature = teacher_temperature
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, prototypes))

    def forward(self, student_logits: list[Any], teacher_logits: list[Any]) -> Any:
        if len(teacher_logits) != 2:
            raise ValueError("DINO teacher must receive exactly two global views")
        if len(student_logits) != 8:
            raise ValueError("DINO student must receive two global plus six local views")
        teacher_probs = [torch.softmax((logits.detach().float() - self.center) / self.teacher_temperature, dim=-1) for logits in teacher_logits]
        student_log_probs = [torch.log_softmax(logits.float() / self.student_temperature, dim=-1) for logits in student_logits]
        total = student_logits[0].new_zeros(())
        pair_count = 0
        for teacher_index, teacher_prob in enumerate(teacher_probs):
            for student_index, student_log_prob in enumerate(student_log_probs):
                if student_index == teacher_index:
                    continue
                total = total - torch.sum(teacher_prob * student_log_prob, dim=-1).mean()
                pair_count += 1
        with torch.no_grad():
            batch_center = torch.cat([logits.float() for logits in teacher_logits], dim=0).mean(dim=0, keepdim=True)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(batch_center)
                batch_center.div_(torch.distributed.get_world_size())
            self.center.mul_(self.center_momentum).add_(batch_center, alpha=1 - self.center_momentum)
        return total / pair_count
