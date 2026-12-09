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
        self.assertIn("--select-best-on-ood-val", source)
        self.assertIn("--probe-batch-size", source)
        self.assertIn("--probe-weight-decay", source)

    def test_probe_reseeds_after_feature_extraction(self) -> None:
        source = (Path(__file__).parents[1] / "scripts" / "run_prompt_probe.py").read_text(encoding="utf-8")
        extraction_end = source.index("features[split] = extract_features")
        probe_start = source.index("classifier, id_metrics", extraction_end)
        self.assertIn("seed_everything(args.seed)", source[extraction_end:probe_start])

    def test_ood_test_extraction_occurs_after_probe_selection(self) -> None:
        source = (Path(__file__).parents[1] / "scripts" / "run_prompt_probe.py").read_text(encoding="utf-8")
        probe_start = source.index("classifier, id_metrics")
        test_extract = source.index('features["ood_test"] = extract_features')
        self.assertGreater(test_extract, probe_start)

    def test_e0_supports_controlled_probe_options(self) -> None:
        path = Path(__file__).parents[1] / "scripts" / "run_e0.py"
        source = path.read_text(encoding="utf-8")
        ast.parse(source)
        self.assertIn("--probe-batch-size", source)
        self.assertIn("--select-best-on-ood-val", source)
        self.assertIn("--include-ood-test", source)


if __name__ == "__main__":
    unittest.main()
