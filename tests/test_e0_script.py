import ast
from pathlib import Path
import unittest


class E0ScriptTests(unittest.TestCase):
    def test_script_is_valid_python(self) -> None:
        path = Path(__file__).parents[1] / "scripts" / "run_e0.py"
        ast.parse(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
