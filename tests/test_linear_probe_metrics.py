import unittest

from histoprompt_lora.evaluation import accuracy, binary_roc_auc


class LinearProbeMetricTests(unittest.TestCase):
    def test_probe_config_accepts_explicit_mini_batch_size(self) -> None:
        from histoprompt_lora.evaluation.linear_probe import LinearProbeConfig

        self.assertEqual(LinearProbeConfig(batch_size=256).batch_size, 256)

    def test_accuracy(self) -> None:
        self.assertEqual(accuracy([0, 1, 1], [0, 0, 1]), 2 / 3)

    def test_auc_perfect_scores(self) -> None:
        self.assertEqual(binary_roc_auc([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]), 1.0)

    def test_auc_rejects_single_class(self) -> None:
        with self.assertRaises(ValueError):
            binary_roc_auc([1, 1], [0.2, 0.3])


if __name__ == "__main__":
    unittest.main()
