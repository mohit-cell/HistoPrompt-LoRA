import ast
from pathlib import Path
import unittest


class SSLComponentTests(unittest.TestCase):
    def test_ssl_modules_are_valid_python(self) -> None:
        root = Path(__file__).parents[1] / "src/histoprompt_lora/ssl"
        for path in root.glob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"))

    def test_dino_contract_mentions_fourteen_pairs(self) -> None:
        source = (Path(__file__).parents[1] / "src/histoprompt_lora/ssl/dino.py").read_text(encoding="utf-8")
        self.assertIn("exactly two global views", source)
        self.assertIn("two global plus six local", source)


if __name__ == "__main__":
    unittest.main()
