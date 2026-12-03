import unittest

from histoprompt_lora.data import (
    EvaluationBatch,
    RawSample,
    SSLBatch,
    SyntheticMultiHospitalDataset,
    make_worker_seed,
)


class DataContractTests(unittest.TestCase):
    def test_ssl_batch_has_no_tumor_label_field(self) -> None:
        batch = SyntheticMultiHospitalDataset().make_ssl_batch(indices=(0, 1))
        self.assertFalse(hasattr(batch, "tumor_label"))
        self.assertEqual(len(batch.global_views), 2)
        self.assertEqual(len(batch.local_views), 2)
        self.assertEqual(len(batch.local_views[0]), 6)

    def test_mixed_hospitals_and_stable_ids_batch(self) -> None:
        batch = SyntheticMultiHospitalDataset(hospitals=(0, 3, 4)).make_ssl_batch(indices=(0, 1, 2))
        self.assertEqual(batch.hospital_ids, (0, 3, 4))
        self.assertEqual(batch.sample_ids, ("synthetic-00000", "synthetic-00001", "synthetic-00002"))
        self.assertEqual(batch.global_views[0][0].shape, (3, 96, 96))
        self.assertEqual(batch.global_views[0][0].dtype, "float32")

    def test_evaluation_batch_retains_labels(self) -> None:
        batch = SyntheticMultiHospitalDataset().make_evaluation_batch((0, 1))
        self.assertEqual(batch.tumor_labels, (0, 1))

    def test_contract_rejects_mismatched_lengths(self) -> None:
        with self.assertRaises(ValueError):
            EvaluationBatch(images=("x",), tumor_labels=(), hospital_ids=(0,), sample_ids=("a",))

    def test_raw_sample_rejects_non_binary_label(self) -> None:
        with self.assertRaises(ValueError):
            RawSample(image="x", tumor_label=2, hospital_id=0, sample_id="a")

    def test_worker_seeds_are_reproducible_and_distinct(self) -> None:
        self.assertEqual(make_worker_seed(42, 2), make_worker_seed(42, 2))
        self.assertNotEqual(make_worker_seed(42, 1), make_worker_seed(42, 2))


if __name__ == "__main__":
    unittest.main()
