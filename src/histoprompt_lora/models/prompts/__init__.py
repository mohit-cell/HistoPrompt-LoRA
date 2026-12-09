"""Visual prompt modules."""

from .domain_prompts import DomainPromptBank, PromptMode, insert_prompts_before_final_blocks
from .prompted_backbone import PromptedDINOv3
from .deep_domain_prompts import DeepDomainPromptBank, DeepPromptMode
from .deep_prompted_backbone import DeepPromptedDINOv3

__all__ = [
    "DomainPromptBank", "PromptMode", "insert_prompts_before_final_blocks", "PromptedDINOv3",
    "DeepDomainPromptBank", "DeepPromptMode", "DeepPromptedDINOv3",
]
