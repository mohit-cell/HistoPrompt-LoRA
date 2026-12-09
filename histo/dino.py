"""The temporary projection head, centered DINO objective, and teacher update."""

import torch
import torch.nn.functional as F
from torch import nn


class ProjectionHead(nn.Module):
    def __init__(self, prototypes):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(384, 1024),
            nn.GELU(),
            nn.Linear(1024, 1024),
            nn.GELU(),
            nn.Linear(1024, 256),
        )
        self.prototypes = nn.Linear(256, prototypes, bias=False)

    def forward(self, features):
        embedding = F.normalize(self.mlp(features).float(), dim=-1)
        weights = F.normalize(self.prototypes.weight.float(), dim=-1)
        return F.linear(embedding, weights)


def dino_loss(student, teacher, center, temperature):
    """Leading dimensions are views, images, prototypes."""
    targets = ((teacher.detach().float() - center) / temperature).softmax(-1)
    log_probs = (student.float() / 0.1).log_softmax(-1)
    terms = [
        -(targets[t] * log_probs[s]).sum(-1).mean()
        for t in range(len(teacher))
        for s in range(len(student))
        if t != s
    ]
    return torch.stack(terms).mean(), -(targets * targets.clamp_min(1e-12).log()).sum(
        -1
    ).mean()


@torch.no_grad()
def update_teacher(student, teacher, momentum):
    for source, target in zip(student.parameters(), teacher.parameters(), strict=True):
        if source.requires_grad:
            target.lerp_(source, 1 - momentum)
