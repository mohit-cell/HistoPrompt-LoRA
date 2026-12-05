import ast
from pathlib import Path
import unittest


class ComparePromptCheckpointsScriptTests(unittest.TestCase):
    def test_script_is_valid_python(self) -> None:
        path = Path(__file__).parents[1] / "scripts" / "compare_prompt_checkpoints.py"
        ast.parse(path.read_text(encoding="utf-8"))

    def test_reports_initialization_limit_honestly(self) -> None:
        source = (Path(__file__).parents[1] / "scripts" / "compare_prompt_checkpoints.py").read_text(encoding="utf-8")
        self.assertIn("after epoch 1, not the pre-training initialization", source)
        self.assertIn("relative_l2_change", source)


if __name__ == "__main__":
    unittest.main()
