"""Prompt banks and rank-8 query/value updates, independent of the trainer."""

import torch
from torch import nn


class Prompts(nn.Module):
    def __init__(self, width, sites):
        super().__init__()
        self.shared = self.bank(width)
        self.hospitals = nn.ParameterDict({str(s): self.bank(width) for s in sites})

    @staticmethod
    def bank(width):
        tokens = nn.Parameter(torch.empty(4, width))
        nn.init.trunc_normal_(tokens, std=0.1, a=-0.2, b=0.2)
        return tokens

    def insert(self, tokens, prefix, site=None):
        prompts = self.shared
        if site is not None:
            prompts = torch.cat([prompts, self.hospitals[str(site)]])
        prompts = prompts.to(tokens.dtype).expand(tokens.size(0), -1, -1)
        return torch.cat([tokens[:, :prefix], prompts, tokens[:, prefix:]], dim=1)


class LowRank(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def weight_delta(self):
        return self.up.weight @ self.down.weight


class QueryValueLoRA(nn.Module):
    """Match the official fused Q,K,V row order; rank = alpha = 8."""

    def __init__(self, width, rank=8):
        super().__init__()
        self.query = LowRank(width, rank)
        self.value = LowRank(width, rank)

    def weight_delta(self):
        q = self.query.weight_delta()
        return torch.cat([q, torch.zeros_like(q), self.value.weight_delta()])
