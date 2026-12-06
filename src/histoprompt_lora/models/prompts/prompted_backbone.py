"""DINOv3 late-prompt wrapper for insertion before the final two blocks."""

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

from .domain_prompts import DomainPromptBank, PromptMode, insert_prompts_before_final_blocks


class PromptedDINOv3(nn.Module):
    """Wrap DINOv3 with late prompts and an optional trainable final block pair."""

    def __init__(self, backbone: Any, prompt_bank: DomainPromptBank, *, insertion_block: int = 10,
                 train_last_two: bool = False) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required to instantiate PromptedDINOv3")
        super().__init__()
        if insertion_block != 10:
            raise ValueError("the approved design inserts prompts before blocks 11 and 12 (index 10)")
        if len(backbone.blocks) != 12:
            raise ValueError("PromptedDINOv3 requires exactly 12 transformer blocks")
        self.backbone = backbone
        self.prompt_bank = prompt_bank
        self.insertion_block = insertion_block
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        if train_last_two:
            for parameter in self.backbone.blocks[10:].parameters():
                parameter.requires_grad_(True)
        self.backbone.eval()

    def forward(
        self,
        images: Any,
        hospital_ids: Any,
        *,
        mode: PromptMode = "shared_and_hospital",
        hospital_prompt_mask: Any | None = None,
    ) -> dict[str, Any]:
        tokens, (height, width) = self.backbone.prepare_tokens_with_masks(images)
        rope = self.backbone.rope_embed(H=height, W=width) if self.backbone.rope_embed is not None else None
        # The prefix is permanently frozen; avoid autograd bookkeeping while
        # retaining a grad-enabled path from the inserted prompts onward.
        with torch.no_grad():
            for block in self.backbone.blocks[: self.insertion_block]:
                tokens = block(tokens, rope)
        batch_size = int(tokens.shape[0])
        if hospital_prompt_mask is not None:
            if hospital_prompt_mask.shape != (batch_size,):
                raise ValueError("hospital_prompt_mask must have shape [batch]")
            hospital_prompt_mask = hospital_prompt_mask.to(device=tokens.device, dtype=torch.bool)

        # Validate before grouping so a dropped sample cannot hide an invalid
        # hospital ID by taking the shared-only path.
        if mode == "shared_and_hospital":
            self.prompt_bank.validate_hospital_ids(hospital_ids)

        # Mixed prompt lengths require separate dense sequences. Run kept and
        # dropped samples as groups, then restore the original batch order.
        if mode == "shared_and_hospital" and hospital_prompt_mask is not None:
            groups = [
                (torch.nonzero(hospital_prompt_mask, as_tuple=False).flatten(), "shared_and_hospital"),
                (torch.nonzero(~hospital_prompt_mask, as_tuple=False).flatten(), "shared"),
            ]
        else:
            groups = [(torch.arange(batch_size, device=tokens.device), mode)]

        cls_by_sample: list[Any | None] = [None] * batch_size
        token_groups: list[Any] = []
        prompt_counts = torch.empty(batch_size, dtype=torch.long, device=tokens.device)
        for indices, group_mode in groups:
            if indices.numel() == 0:
                continue
            group_tokens = tokens.index_select(0, indices)
            group_hospitals = hospital_ids.index_select(0, indices)
            prompts = self.prompt_bank(group_hospitals, mode=group_mode)
            prompt_counts.index_fill_(0, indices, prompts.shape[1])
            group_tokens = insert_prompts_before_final_blocks(
                group_tokens, prompts, register_count=self.backbone.n_storage_tokens,
            )
            for block in self.backbone.blocks[self.insertion_block :]:
                group_tokens = block(group_tokens, rope)
            normalized = self.backbone.norm(group_tokens)
            token_groups.append(normalized)
            for row, original_index in enumerate(indices.tolist()):
                cls_by_sample[original_index] = normalized[row : row + 1, 0]

        if any(feature is None for feature in cls_by_sample):
            raise RuntimeError("prompt routing did not produce every batch feature")
        cls = torch.cat([feature for feature in cls_by_sample if feature is not None], dim=0)
        uniform_prompt_count = int(prompt_counts[0]) if torch.all(prompt_counts == prompt_counts[0]) else -1
        return {
            "x_norm_clstoken": cls,
            "x_norm_tokens": token_groups[0] if len(token_groups) == 1 else token_groups,
            "prompt_count": uniform_prompt_count,
            "prompt_counts": prompt_counts,
        }
