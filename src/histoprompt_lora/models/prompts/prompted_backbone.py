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
    """Wrap a native DINOv3 model while keeping every backbone weight frozen."""

    def __init__(self, backbone: Any, prompt_bank: DomainPromptBank, *, insertion_block: int = 10) -> None:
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
        prompts = self.prompt_bank(
            hospital_ids,
            mode=mode,
            hospital_prompt_mask=hospital_prompt_mask,
        )
        tokens = insert_prompts_before_final_blocks(
            tokens,
            prompts,
            register_count=self.backbone.n_storage_tokens,
        )
        for block in self.backbone.blocks[self.insertion_block :]:
            tokens = block(tokens, rope)
        normalized = self.backbone.norm(tokens)
        return {
            "x_norm_clstoken": normalized[:, 0],
            "x_norm_tokens": normalized,
            "prompt_count": prompts.shape[1],
        }
