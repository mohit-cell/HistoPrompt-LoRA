import copy
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires PyTorch")
class StrictHospitalUpdatesTests(unittest.TestCase):
    def test_unknown_hospital_rejected_even_when_prompt_is_dropped(self):
        from histoprompt_lora.models.prompts import DomainPromptBank
        bank = DomainPromptBank(embedding_dim=4, strict_updates=True)
        with self.assertRaises(ValueError):
            bank(torch.tensor([1]), hospital_prompt_mask=torch.tensor([False]))

    def test_adamw_inactive_banks_and_state_remain_exactly_unchanged(self):
        from histoprompt_lora.models.prompts import DomainPromptBank
        bank = DomainPromptBank(embedding_dim=4, strict_updates=True)
        optimizer = torch.optim.AdamW(bank.parameters(), lr=0.01, weight_decay=0.1)
        # Populate momentum in every bank, then test absent banks with nonzero state.
        bank(torch.tensor([0, 3, 4])).square().sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        before = [p.detach().clone() for p in bank.hospital_banks]
        states = [copy.deepcopy(optimizer.state[p]) for p in bank.hospital_banks]
        bank(torch.tensor([0])).square().sum().backward()
        optimizer.step()
        self.assertFalse(torch.equal(before[0], bank.hospital_banks[0]))
        for i in (1, 2):
            self.assertIsNone(bank.hospital_banks[i].grad)
            self.assertTrue(torch.equal(before[i], bank.hospital_banks[i]))
            for key, value in states[i].items():
                self.assertTrue(torch.equal(value, optimizer.state[bank.hospital_banks[i]][key]))

    def test_accumulation_union_and_all_dropped(self):
        from histoprompt_lora.models.prompts import DomainPromptBank
        bank = DomainPromptBank(embedding_dim=4, strict_updates=True)
        bank(torch.tensor([0])).sum().backward()
        bank(torch.tensor([3])).sum().backward()
        self.assertIsNotNone(bank.hospital_banks[0].grad)
        self.assertIsNotNone(bank.hospital_banks[1].grad)
        self.assertIsNone(bank.hospital_banks[2].grad)
        bank.zero_grad(set_to_none=True)
        bank(torch.tensor([4]), mode="shared").sum().backward()
        self.assertIsNotNone(bank.shared.grad)
        self.assertTrue(all(p.grad is None for p in bank.hospital_banks))
