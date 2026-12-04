import ast
from pathlib import Path
import unittest


class ValidateScriptTests(unittest.TestCase):
    def test_script_is_valid_python(self) -> None:
        path = Path(__file__).parents[1] / "scripts" / "validate_dinov3.py"
        ast.parse(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
