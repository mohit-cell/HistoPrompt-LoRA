"""Shared and hospital-specific visual prompts for late ViT insertion."""

from __future__ import annotations

from typing import Literal, Any

try:  # Keep metadata-only tests runnable before PyTorch is installed.
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - environment-dependent
    torch = None  # type: ignore[assignment]

    class _Module:
        pass

    nn = type("nn", (), {"Module": _Module})  # type: ignore[assignment,misc]


PromptMode = Literal["disabled", "shared", "shared_and_hospital"]


class DomainPromptBank(nn.Module):
    """Trainable shared and source-hospital prompt banks.

    Parameters are created only when instantiated on a host with PyTorch. The
    backbone is never owned by this module and therefore cannot be unfrozen by
    prompt routing.
    """

    def __init__(
        self,
        *,
        embedding_dim: int = 384,
        shared_count: int = 4,
        hospital_count: int = 4,
        source_hospitals: tuple[int, ...] = (0, 3, 4),
        initialization_std: float = 0.1,
        strict_updates: bool = False,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required to instantiate DomainPromptBank")
        super().__init__()
        if embedding_dim <= 0 or shared_count <= 0 or hospital_count <= 0:
            raise ValueError("embedding_dim and prompt counts must be positive")
        if not source_hospitals or len(set(source_hospitals)) != len(source_hospitals):
            raise ValueError("source_hospitals must be non-empty and unique")
        if initialization_std <= 0:
            raise ValueError("initialization_std must be positive")
        self.embedding_dim = embedding_dim
        self.shared_count = shared_count
        self.hospital_count = hospital_count
        self.source_hospitals = tuple(source_hospitals)
        self._hospital_to_index = {hospital: index for index, hospital in enumerate(source_hospitals)}
        self.shared = nn.Parameter(torch.empty(shared_count, embedding_dim))
        self.strict_updates = strict_updates
        if strict_updates:
            self.hospital_banks = nn.ParameterList([
                nn.Parameter(torch.empty(hospital_count, embedding_dim)) for _ in source_hospitals
            ])
        else:
            self.hospital = nn.Parameter(torch.empty(len(source_hospitals), hospital_count, embedding_dim))
        nn.init.trunc_normal_(self.shared, mean=0.0, std=initialization_std)
        if strict_updates:
            for bank in self.hospital_banks:
                nn.init.trunc_normal_(bank, mean=0.0, std=initialization_std)
        else:
            nn.init.trunc_normal_(self.hospital, mean=0.0, std=initialization_std)

    def validate_hospital_ids(self, hospital_ids: Any) -> None:
        """Reject domains not represented by the source-hospital prompt bank."""
        unknown = sorted({int(value) for value in hospital_ids.tolist()
                          if int(value) not in self._hospital_to_index})
        if unknown:
            raise ValueError(f"hospital(s) {unknown} are not source hospitals")

    def forward(
        self,
        hospital_ids: Any,
        *,
        mode: PromptMode = "shared_and_hospital",
        hospital_prompt_mask: Any | None = None,
    ) -> Any:
        if mode not in ("disabled", "shared", "shared_and_hospital"):
            raise ValueError(f"unsupported prompt mode: {mode}")
        batch_size = int(hospital_ids.shape[0])
        if mode == "disabled":
            return self.shared.new_empty((batch_size, 0, self.embedding_dim))
        shared = self.shared.unsqueeze(0).expand(batch_size, -1, -1)
        if mode == "shared":
            return shared
        self.validate_hospital_ids(hospital_ids)
        if hospital_prompt_mask is None:
            hospital_prompt_mask = torch.ones(batch_size, dtype=torch.bool, device=hospital_ids.device)
        if hospital_prompt_mask.shape != (batch_size,):
            raise ValueError("hospital_prompt_mask must have shape [batch]")
        routed = []
        for hospital_id, keep in zip(hospital_ids.tolist(), hospital_prompt_mask.tolist()):
            if not keep:
                routed.append(self.shared.new_zeros((self.hospital_count, self.embedding_dim)))
                continue
            if hospital_id not in self._hospital_to_index:
                raise ValueError(f"hospital {hospital_id} is not a source hospital")
            index = self._hospital_to_index[hospital_id]
            routed.append(self.hospital_banks[index] if self.strict_updates else self.hospital[index])
        return torch.cat((shared, torch.stack(routed)), dim=1)


def insert_prompts_before_final_blocks(
    tokens: Any,
    prompts: Any,
    *,
    register_count: int = 4,
) -> Any:
    """Insert prompt tokens after CLS/register tokens, before blocks 11-12.

    ``tokens`` has shape ``[batch, sequence, dim]`` and is ordered as
    ``[CLS, registers, patches]``. The returned sequence is
    ``[CLS, registers, prompts, patches]``. Prompt tokens are inserted once;
    callers then pass this sequence through the final two frozen blocks.
    """

    if tokens.ndim != 3 or prompts.ndim != 3:
        raise ValueError("tokens and prompts must be rank-3 tensors")
    if tokens.shape[0] != prompts.shape[0] or tokens.shape[2] != prompts.shape[2]:
        raise ValueError("tokens and prompts must agree on batch and embedding dimensions")
    if register_count < 0 or 1 + register_count > tokens.shape[1]:
        raise ValueError("register_count is incompatible with token sequence")
    prefix = tokens[:, : 1 + register_count]
    patches = tokens[:, 1 + register_count :]
    return torch.cat((prefix, prompts, patches), dim=1)
