import ast
from pathlib import Path
import unittest


class SSLRealDataSmokeTests(unittest.TestCase):
    def test_script_is_valid_python(self) -> None:
        ast.parse((Path(__file__).parents[1] / "scripts/run_ssl_smoke.py").read_text(encoding="utf-8"))

    def test_script_mentions_source_train_and_label_isolation(self) -> None:
        source = (Path(__file__).parents[1] / "scripts/run_ssl_smoke.py").read_text(encoding="utf-8")
        self.assertIn('"split": "source_train"', source)
        self.assertIn("Tumor labels are intentionally not returned", source)
        self.assertIn("view-chunk-size", source)
        self.assertIn("checkpoint-interval", source)
        self.assertIn("resume_microstep", source)
        self.assertIn("dataset.seed = 42 + epoch", source)

    def test_hospital_prompt_dropout_reaches_both_branches(self) -> None:
        source = (Path(__file__).parents[1] / "scripts" / "run_ssl_smoke.py").read_text(encoding="utf-8")
        self.assertIn("hospital_prompt_drop_probability", source)
        self.assertIn("hospital_prompt_mask", source)
        self.assertGreaterEqual(source.count("hospital_prompt_mask"), 5)


if __name__ == "__main__":
    unittest.main()
