import ast
from pathlib import Path
import unittest


class ProbeDiagnosticsScriptTests(unittest.TestCase):
    def test_script_is_valid_python(self) -> None:
        source = (Path(__file__).parents[1] / "scripts" / "run_probe_diagnostics.py").read_text(encoding="utf-8")
        ast.parse(source)

    def test_selection_happens_before_ood_test(self) -> None:
        source = (Path(__file__).parents[1] / "scripts" / "run_probe_diagnostics.py").read_text(encoding="utf-8")
        self.assertIn("selection_features=features[\"ood_val\"]", source)
        self.assertLess(
            source.index("selection_features=features[\"ood_val\"]"),
            source.index('for split in ("ood_val", "ood_test")'),
        )

    def test_saves_confusion_roc_and_pr(self) -> None:
        source = (Path(__file__).parents[1] / "scripts" / "run_probe_diagnostics.py").read_text(encoding="utf-8")
        self.assertIn("confusion_matrix.png", source)
        self.assertIn("_roc.png", source)
        self.assertIn("_pr.png", source)
        self.assertIn('"precision_tumor"', source)
        self.assertIn('"recall_tumor"', source)
        self.assertIn('"f1_tumor"', source)
        self.assertIn('"precision_normal"', source)
        self.assertIn('"specificity"', source)
        self.assertIn('"balanced_accuracy"', source)
        self.assertIn('"macro_f1"', source)
        self.assertIn('"accuracy"', source)
        self.assertIn("precision_curve, recall_curve", source)


if __name__ == "__main__":
    unittest.main()
