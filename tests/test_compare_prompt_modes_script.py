import ast
from pathlib import Path
import unittest


class ComparePromptModesScriptTests(unittest.TestCase):
    def test_script_is_valid_python(self) -> None:
        path = Path(__file__).parents[1] / "scripts" / "compare_prompt_modes.py"
        ast.parse(path.read_text(encoding="utf-8"))

    def test_compares_shared_and_disabled_modes(self) -> None:
        source = (Path(__file__).parents[1] / "scripts" / "compare_prompt_modes.py").read_text(encoding="utf-8")
        self.assertIn('mode="shared"', source)
        self.assertIn('mode="disabled"', source)
        self.assertIn("mean_abs_feature_difference", source)


if __name__ == "__main__":
    unittest.main()
