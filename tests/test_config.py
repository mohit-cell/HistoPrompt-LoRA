import json
import tempfile
import unittest
from pathlib import Path

from histoprompt_lora.config import FoundationConfig, load_json_config


class FoundationConfigTests(unittest.TestCase):
    def test_defaults_are_serializable_and_round_trip(self) -> None:
        config = FoundationConfig()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config.to_mapping()), encoding="utf-8")
            restored = load_json_config(path)
        self.assertEqual(restored, config)

    def test_rejects_unknown_keys(self) -> None:
        with self.assertRaises(ValueError):
            FoundationConfig.from_mapping({"not_a_setting": 1})

    def test_rejects_invalid_seed(self) -> None:
        with self.assertRaises(ValueError):
            FoundationConfig(seed=-1)
