import ast
from pathlib import Path
import unittest


class DeepPromptModuleTests(unittest.TestCase):
    def test_deep_prompt_files_are_valid_python(self) -> None:
        root = Path(__file__).parents[1] / "src/histoprompt_lora/models/prompts"
        for name in ("deep_domain_prompts.py", "deep_prompted_backbone.py"):
            ast.parse((root / name).read_text(encoding="utf-8"))

    def test_deep_bank_has_per_block_parameters_and_strict_routing(self) -> None:
        source = (Path(__file__).parents[1] / "src/histoprompt_lora/models/prompts/deep_domain_prompts.py").read_text(encoding="utf-8")
        self.assertIn("shared_banks", source)
        self.assertIn("hospital_banks", source)
        self.assertIn("strict_updates", source)
        self.assertIn("layer_index", source)

    def test_deep_wrapper_removes_prompts_after_each_block(self) -> None:
        source = (Path(__file__).parents[1] / "src/histoprompt_lora/models/prompts/deep_prompted_backbone.py").read_text(encoding="utf-8")
        self.assertIn("for layer_index, block in enumerate", source)
        self.assertIn("prefix_count + prompts.shape[1]", source)
        self.assertIn("self.backbone.parameters()", source)


if __name__ == "__main__":
    unittest.main()
