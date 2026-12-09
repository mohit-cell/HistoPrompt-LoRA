"""Run the official backbone with a late prompt insertion and per-site Q/V weights."""

import sys
from collections import defaultdict

import torch
from torch import nn
from torch.func import functional_call

from .adapters import Prompts, QueryValueLoRA
from .settings import asset


def load_backbone():
    # Import just the backbone factory; Meta's general hub also imports segmentation tools.
    repo = str(asset("DINO_REPO"))
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from dinov3.hub.backbones import dinov3_vits16

    model = dinov3_vits16(pretrained=False)
    model.load_state_dict(
        torch.load(asset("DINO_WEIGHTS"), map_location="cpu", weights_only=True)
    )
    if (
        len(model.blocks),
        model.embed_dim,
        model.n_storage_tokens,
        model.patch_size,
    ) != (12, 384, 4, 16):
        raise ValueError("Expected the official DINOv3 ViT-S/16 LVD-1689M architecture")
    return model


class Encoder(nn.Module):
    def __init__(self, backbone, variant, sites):
        super().__init__()
        self.base = backbone.requires_grad_(False).eval()
        self.sites = tuple(sites)
        self.base.blocks[-2:].requires_grad_(variant != "pretrained")
        self.prompts = None
        if variant in {"prompts", "combined", "shared"}:
            prompt_sites = sites if variant != "shared" else []
            self.prompts = Prompts(backbone.embed_dim, prompt_sites)
        self.lora = nn.ModuleDict()
        if variant in {"lora", "combined"}:
            for site in sites:
                self.lora[str(site)] = nn.ModuleList(
                    QueryValueLoRA(backbone.embed_dim) for _ in range(2)
                )

    def forward(self, images, mode="transfer", hospitals=None, keep_prompt=None):
        # The same grid indexes the trailing patch tokens even after prompts are added.
        with torch.no_grad():
            tokens, (height, width) = self.base.prepare_tokens_with_masks(images)
            rope = self.base.rope_embed(H=height, W=width)
            for block in self.base.blocks[:-2]:
                tokens = block(tokens, rope)

        if mode in {"transfer", "stripped"}:
            return self._tail(tokens, rope, None, mode == "transfer", False)
        if mode != "source" or hospitals is None or len(hospitals) != len(images):
            raise ValueError("Source mode requires one known hospital ID per image")
        keep = [True] * len(images) if keep_prompt is None else keep_prompt.tolist()
        groups = defaultdict(list)
        for i, (site, present) in enumerate(zip(hospitals.tolist(), keep, strict=True)):
            if site not in self.sites:
                raise ValueError(f"Unknown source hospital {site}")
            has_bank = self.prompts is not None and str(site) in self.prompts.hospitals
            route = site if has_bank or self.lora else None
            groups[route, bool(present and has_bank)].append(i)
        outputs, order = [], []
        for (site, use_hospital_prompt), indices in groups.items():
            outputs.append(
                self._tail(tokens[indices], rope, site, True, use_hospital_prompt)
            )
            order.extend(indices)
        return torch.cat(outputs)[torch.tensor(order, device=tokens.device).argsort()]

    def _tail(self, tokens, rope, site, use_shared, use_hospital_prompt):
        if use_shared and self.prompts is not None:
            tokens = self.prompts.insert(
                tokens,
                1 + self.base.n_storage_tokens,
                site if use_hospital_prompt else None,
            )
        for index, block in enumerate(self.base.blocks[-2:]):
            if site is not None and self.lora:
                # Temporarily substitute one differentiable weight for this forward.
                # The original masked key bias and official attention implementation still run.
                delta = self.lora[str(site)][index].weight_delta()
                weight = block.attn.qkv.weight + delta
                tokens = functional_call(
                    block, {"attn.qkv.weight": weight}, (tokens, rope)
                )
            else:
                tokens = block(tokens, rope)
        return self.base.norm(tokens[:, 0])


def restore_adaptation(encoder, state):
    expected = {n for n, p in encoder.named_parameters() if p.requires_grad}
    if expected != set(state):
        raise ValueError("Checkpoint parameters do not match the selected architecture")
    encoder.load_state_dict(state, strict=False)
