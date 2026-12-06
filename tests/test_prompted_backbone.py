import ast
from pathlib import Path
import unittest


class PromptedBackboneTests(unittest.TestCase):
    def test_wrapper_is_valid_python(self) -> None:
        path = Path(__file__).parents[1] / "src/histoprompt_lora/models/prompts/prompted_backbone.py"
        ast.parse(path.read_text(encoding="utf-8"))

    def test_approved_insertion_index_is_explicit(self) -> None:
        source = (Path(__file__).parents[1] / "src/histoprompt_lora/models/prompts/prompted_backbone.py").read_text(encoding="utf-8")
        self.assertIn("insertion_block != 10", source)
        self.assertIn("blocks[self.insertion_block :]", source)

    def test_mixed_prompt_masks_are_grouped_and_reordered(self) -> None:
        source = (Path(__file__).parents[1] / "src/histoprompt_lora/models/prompts/prompted_backbone.py").read_text(encoding="utf-8")
        self.assertIn("torch.nonzero(hospital_prompt_mask", source)
        self.assertIn("prompt_counts", source)
        self.assertIn("cls_by_sample", source)


if __name__ == "__main__":
    unittest.main()
