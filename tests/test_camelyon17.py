import csv
import tempfile
import unittest
from pathlib import Path

from histoprompt_lora.data import Camelyon17Metadata, MultiCropConfig, audit_dataset, effective_split, view_seed


class Camelyon17Tests(unittest.TestCase):
    def _fixture(self) -> Path:
        directory = Path(tempfile.mkdtemp())
        (directory / "patches" / "patient_001_node_0").mkdir(parents=True)
        rows = [
            ["0", "001", "0", "10", "20", "1", "3", "0", "0"],
            ["1", "001", "0", "11", "21", "0", "3", "0", "1"],
            ["2", "002", "1", "12", "22", "1", "4", "1", "0"],
            ["3", "003", "2", "13", "23", "0", "5", "2", "0"],
        ]
        with (directory / "metadata.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["", "patient", "node", "x_coord", "y_coord", "tumor", "slide", "center", "split"])
            writer.writerows(rows)
        (directory / "patches" / "patient_001_node_0" / "patch_patient_001_node_0_x_10_y_20.png").touch()
        return directory

    def test_official_split_mapping(self) -> None:
        self.assertEqual(effective_split(raw_split=0, center=0), "source_train")
        self.assertEqual(effective_split(raw_split=1, center=4), "source_id_val")
        self.assertEqual(effective_split(raw_split=0, center=1), "ood_val")
        self.assertEqual(effective_split(raw_split=0, center=2), "ood_test")

    def test_adapter_derives_paths_and_ssl_filters_source_train(self) -> None:
        root = self._fixture()
        records = list(Camelyon17Metadata(root).records())
        self.assertEqual(len(records), 4)
        self.assertEqual(records[0].sample_id, "patient_001_node_0_x_10_y_20")
        self.assertEqual(len(list(Camelyon17Metadata(root).ssl_records())), 1)

    def test_audit_reports_missing_paths_without_decoding(self) -> None:
        audit = audit_dataset(self._fixture())
        self.assertEqual(audit.metadata_rows, 4)
        self.assertEqual(audit.counts_by_split["source_train"], 1)
        self.assertEqual(audit.missing_image_paths, 3)
        self.assertEqual(audit.duplicate_sample_ids, 0)

    def test_transform_config_and_view_seeds_are_stable(self) -> None:
        config = MultiCropConfig()
        self.assertEqual((config.global_views, config.local_views), (2, 6))
        self.assertEqual(view_seed("patient_001", 0), view_seed("patient_001", 0))
        self.assertNotEqual(view_seed("patient_001", 0), view_seed("patient_001", 1))


if __name__ == "__main__":
    unittest.main()
