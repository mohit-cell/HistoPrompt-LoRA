import ast
from pathlib import Path
import unittest


class PromptProbeScriptTests(unittest.TestCase):
    def test_script_is_valid_python(self) -> None:
        path = Path(__file__).parents[1] / "scripts" / "run_prompt_probe.py"
        ast.parse(path.read_text(encoding="utf-8"))

    def test_default_is_transferable_shared_prompt_mode(self) -> None:
        source = (Path(__file__).parents[1] / "scripts" / "run_prompt_probe.py").read_text(encoding="utf-8")
        self.assertIn('choices=("shared", "shared_and_hospital", "disabled")', source)
        self.assertIn('default="shared"', source)
        self.assertIn('default=123', source)
        self.assertIn('"ood_val"', source)
        self.assertIn("--include-ood-test", source)


if __name__ == "__main__":
    unittest.main()
