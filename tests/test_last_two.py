import copy
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires PyTorch")
class LastTwoTests(unittest.TestCase):
    def test_parameter_selection_update_and_ema(self):
        from histoprompt_lora.models.prompts import DomainPromptBank, PromptedDINOv3
        from histoprompt_lora.ssl.ema import ema_update

        backbone = torch.nn.Module()
        backbone.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(12)])
        backbone.norm = torch.nn.LayerNorm(4)
        model = PromptedDINOv3(backbone, DomainPromptBank(embedding_dim=4), train_last_two=True)
        original = copy.deepcopy(backbone.state_dict())
        teacher = copy.deepcopy(backbone.blocks[10:])
        for p in teacher.parameters():
            p.requires_grad_(False)
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
        x = torch.ones(2, 4)
        for block in backbone.blocks:
            x = block(x)
        x.square().sum().backward()
        optimizer.step()
        for name, value in backbone.state_dict().items():
            if not name.startswith(("blocks.10.", "blocks.11.")):
                self.assertTrue(torch.equal(value, original[name]), name)
        self.assertFalse(torch.equal(backbone.blocks[11].weight, original["blocks.11.weight"]))
        old_teacher = [p.clone() for p in teacher.parameters()]
        ema_update(teacher, backbone.blocks[10:], 0.5)
        for old, target, source in zip(old_teacher, teacher.parameters(), backbone.blocks[10:].parameters()):
            torch.testing.assert_close(target, (old + source) / 2)
            self.assertIsNone(target.grad)
        frozen = PromptedDINOv3(copy.deepcopy(backbone), DomainPromptBank(embedding_dim=4))
        self.assertFalse(any(p.requires_grad for p in frozen.backbone.parameters()))
