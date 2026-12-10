import ast
from pathlib import Path
import unittest


class EmbeddingAnalysisScriptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = Path(__file__).parents[1] / "scripts" / "plot_embedding_analysis.py"
        self.source = self.path.read_text(encoding="utf-8")

    def test_script_is_valid_python(self) -> None:
        ast.parse(self.source)

    def test_reuses_same_records_and_saves_embeddings(self) -> None:
        self.assertIn("records = select_records", self.source)
        self.assertIn("np.savez_compressed", self.source)
        self.assertIn("embeddings.npz", self.source)

    def test_has_label_and_domain_views(self) -> None:
        self.assertIn("tsne_label.png", self.source)
        self.assertIn("tsne_hospital.png", self.source)
        self.assertIn("cluster_metrics.json", self.source)


if __name__ == "__main__":
    unittest.main()
