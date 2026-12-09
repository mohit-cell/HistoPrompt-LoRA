import ast
from pathlib import Path
import unittest


class DeepSSLScriptTests(unittest.TestCase):
    def test_script_is_valid_and_isolated(self) -> None:
        path = Path(__file__).parents[1] / "scripts" / "run_ssl_deep.py"
        source = path.read_text(encoding="utf-8")
        ast.parse(source)
        self.assertIn("DeepDomainPromptBank", source)
        self.assertIn("DeepPromptedDINOv3", source)
        self.assertIn('"prompt_depth": "deep"', source)
        self.assertIn('"strict_hospital_updates": True', source)
        self.assertIn("hospital_prompt_dropout", source)
        self.assertIn("first_epoch = start_epoch + 1", source)


if __name__ == "__main__":
    unittest.main()
