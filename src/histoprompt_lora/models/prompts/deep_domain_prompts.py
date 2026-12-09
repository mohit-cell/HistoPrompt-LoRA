"""Per-block shared and hospital-specific visual prompt banks."""

from __future__ import annotations

from typing import Any, Literal

import torch
from torch import nn

DeepPromptMode = Literal["disabled", "shared", "shared_and_hospital"]


class DeepDomainPromptBank(nn.Module):
    """Separate shared and strictly routed prompt banks for every block."""

    def __init__(
        self,
        *,
        block_count: int = 12,
        embedding_dim: int = 384,
        shared_count: int = 4,
        hospital_count: int = 4,
        source_hospitals: tuple[int, ...] = (0, 3, 4),
        initialization_std: float = 0.1,
        strict_updates: bool = True,
    ) -> None:
        super().__init__()
        if block_count <= 0 or embedding_dim <= 0 or shared_count <= 0 or hospital_count <= 0:
            raise ValueError("block and prompt dimensions must be positive")
        if not source_hospitals or len(set(source_hospitals)) != len(source_hospitals):
            raise ValueError("source_hospitals must be non-empty and unique")
        if initialization_std <= 0:
            raise ValueError("initialization_std must be positive")
        if not strict_updates:
            raise ValueError("deep prompt training requires strict_updates=True")
        self.block_count = block_count
        self.embedding_dim = embedding_dim
        self.shared_count = shared_count
        self.hospital_count = hospital_count
        self.source_hospitals = tuple(source_hospitals)
        self.strict_updates = True
        self._hospital_to_index = {hospital: index for index, hospital in enumerate(source_hospitals)}
        self.shared_banks = nn.ParameterList([
            nn.Parameter(torch.empty(shared_count, embedding_dim)) for _ in range(block_count)
        ])
        self.hospital_banks = nn.ModuleList([
            nn.ParameterList([
                nn.Parameter(torch.empty(hospital_count, embedding_dim))
                for _ in source_hospitals
            ])
            for _ in range(block_count)
        ])
        for bank in self.shared_banks:
            nn.init.trunc_normal_(bank, mean=0.0, std=initialization_std)
        for layer_banks in self.hospital_banks:
            for bank in layer_banks:
                nn.init.trunc_normal_(bank, mean=0.0, std=initialization_std)

    def validate_hospital_ids(self, hospital_ids: Any) -> None:
        unknown = sorted({
            int(value) for value in hospital_ids.tolist()
            if int(value) not in self._hospital_to_index
        })
        if unknown:
            raise ValueError(f"hospital(s) {unknown} are not source hospitals")

    def forward(
        self,
        hospital_ids: Any,
        *,
        layer_index: int,
        mode: DeepPromptMode = "shared_and_hospital",
        hospital_prompt_mask: Any | None = None,
    ) -> Any:
        if not 0 <= layer_index < self.block_count:
            raise ValueError("layer_index is outside the deep prompt bank")
        batch_size = int(hospital_ids.shape[0])
        if mode == "disabled":
            return self.shared_banks[layer_index].new_empty((batch_size, 0, self.embedding_dim))
        shared = self.shared_banks[layer_index].unsqueeze(0).expand(batch_size, -1, -1)
        if mode == "shared":
            return shared
        if mode != "shared_and_hospital":
            raise ValueError(f"unsupported prompt mode: {mode}")
        self.validate_hospital_ids(hospital_ids)
        if hospital_prompt_mask is None:
            hospital_prompt_mask = torch.ones(
                batch_size, dtype=torch.bool, device=hospital_ids.device,
            )
        if hospital_prompt_mask.shape != (batch_size,):
            raise ValueError("hospital_prompt_mask must have shape [batch]")
        routed = []
        for hospital_id, keep in zip(hospital_ids.tolist(), hospital_prompt_mask.tolist()):
            if not keep:
                routed.append(self.shared_banks[layer_index].new_empty(
                    (0, self.embedding_dim),
                ))
            else:
                bank_index = self._hospital_to_index[hospital_id]
                routed.append(self.hospital_banks[layer_index][bank_index])
        return torch.stack([
            torch.cat((shared[row], hospital), dim=0)
            for row, hospital in enumerate(routed)
        ], dim=0)

