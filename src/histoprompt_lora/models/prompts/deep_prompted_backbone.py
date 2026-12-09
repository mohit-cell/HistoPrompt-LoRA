"""DINOv3 wrapper with fresh, per-block deep visual prompts."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .deep_domain_prompts import DeepDomainPromptBank, DeepPromptMode
from .domain_prompts import insert_prompts_before_final_blocks


class DeepPromptedDINOv3(nn.Module):
    """Insert one layer-specific prompt bank before every transformer block."""

    def __init__(self, backbone: Any, prompt_bank: DeepDomainPromptBank) -> None:
        super().__init__()
        if len(backbone.blocks) != prompt_bank.block_count:
            raise ValueError("backbone and deep prompt bank must have equal block counts")
        self.backbone = backbone
        self.prompt_bank = prompt_bank
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone.eval()

    def forward(
        self,
        images: Any,
        hospital_ids: Any,
        *,
        mode: DeepPromptMode = "shared_and_hospital",
        hospital_prompt_mask: Any | None = None,
    ) -> dict[str, Any]:
        tokens, (height, width) = self.backbone.prepare_tokens_with_masks(images)
        rope = self.backbone.rope_embed(H=height, W=width) if self.backbone.rope_embed is not None else None
        batch_size = int(tokens.shape[0])
        if hospital_prompt_mask is not None:
            if hospital_prompt_mask.shape != (batch_size,):
                raise ValueError("hospital_prompt_mask must have shape [batch]")
            hospital_prompt_mask = hospital_prompt_mask.to(device=tokens.device, dtype=torch.bool)
        if mode == "shared_and_hospital":
            self.prompt_bank.validate_hospital_ids(hospital_ids)
        if mode == "shared_and_hospital" and hospital_prompt_mask is not None:
            groups = [
                (torch.nonzero(hospital_prompt_mask, as_tuple=False).flatten(), mode),
                (torch.nonzero(~hospital_prompt_mask, as_tuple=False).flatten(), "shared"),
            ]
        else:
            groups = [(torch.arange(batch_size, device=tokens.device), mode)]

        cls_by_sample: list[Any | None] = [None] * batch_size
        prompt_counts = torch.zeros(batch_size, dtype=torch.long, device=tokens.device)
        prefix_count = 1 + int(self.backbone.n_storage_tokens)
        for indices, group_mode in groups:
            if indices.numel() == 0:
                continue
            group_tokens = tokens.index_select(0, indices)
            for layer_index, block in enumerate(self.backbone.blocks):
                prompts = self.prompt_bank(
                    hospital_ids.index_select(0, indices),
                    layer_index=layer_index,
                    mode=group_mode,
                )
                if layer_index == 0:
                    prompt_counts.index_fill_(0, indices, prompts.shape[1])
                group_tokens = insert_prompts_before_final_blocks(
                    group_tokens, prompts, register_count=int(self.backbone.n_storage_tokens),
                )
                group_tokens = block(group_tokens, rope)
                # Deep prompts are layer-local: remove them before the next
                # block so the sequence length remains the original grid size.
                if prompts.shape[1]:
                    group_tokens = torch.cat(
                        (group_tokens[:, :prefix_count], group_tokens[:, prefix_count + prompts.shape[1]:]),
                        dim=1,
                    )
            normalized = self.backbone.norm(group_tokens)
            for row, original_index in enumerate(indices.tolist()):
                cls_by_sample[original_index] = normalized[row:row + 1, 0]
        if any(feature is None for feature in cls_by_sample):
            raise RuntimeError("deep prompt routing did not produce every batch feature")
        cls = torch.cat([feature for feature in cls_by_sample if feature is not None], dim=0)
        return {
            "x_norm_clstoken": cls,
            "prompt_counts": prompt_counts,
        }

