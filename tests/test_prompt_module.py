import ast
from pathlib import Path
import unittest


class PromptModuleContractTests(unittest.TestCase):
    def test_prompt_module_is_valid_python(self) -> None:
        path = Path(__file__).parents[1] / "src/histoprompt_lora/models/prompts/domain_prompts.py"
        ast.parse(path.read_text(encoding="utf-8"))

    def test_prompt_contract_mentions_late_insertion_and_modes(self) -> None:
        source = (Path(__file__).parents[1] / "src/histoprompt_lora/models/prompts/domain_prompts.py").read_text(encoding="utf-8")
        self.assertIn("shared_and_hospital", source)
        self.assertIn("register_count", source)
        self.assertIn("final_blocks", source)


if __name__ == "__main__":
    unittest.main()
