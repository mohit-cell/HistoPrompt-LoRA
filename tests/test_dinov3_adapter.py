import hashlib
import tempfile
import unittest
from pathlib import Path

from histoprompt_lora.models.backbones.dinov3 import (
    DINOv3Spec,
    checkpoint_sha256,
    extract_normalized_cls,
    freeze_backbone,
    validate_backbone_metadata,
)


class FakeParameter:
    def __init__(self) -> None:
        self.requires_grad = True

    def requires_grad_(self, value: bool) -> None:
        self.requires_grad = value


class FakeModel:
    embed_dim = 384
    patch_size = 16

    def __init__(self) -> None:
        self.blocks = [object() for _ in range(12)]
        self.parameters_list = [FakeParameter(), FakeParameter()]
        self.eval_called = False

    def parameters(self):
        return iter(self.parameters_list)

    def eval(self):
        self.eval_called = True
        return self

    def forward_features(self, images):
        return {"x_norm_clstoken": (images, "cls")}


class DINOv3AdapterTests(unittest.TestCase):
    def test_expected_metadata_and_freezing(self) -> None:
        model = FakeModel()
        validate_backbone_metadata(model)
        freeze_backbone(model)
        self.assertTrue(model.eval_called)
        self.assertTrue(all(not p.requires_grad for p in model.parameters_list))
        self.assertEqual(extract_normalized_cls(model, "image"), ("image", "cls"))

    def test_incompatible_metadata_fails(self) -> None:
        model = FakeModel()
        model.blocks = model.blocks[:-1]
        with self.assertRaises(ValueError):
            validate_backbone_metadata(model)

    def test_checkpoint_hash_is_streaming_and_stable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.bin"
            path.write_bytes(b"checkpoint")
            self.assertEqual(checkpoint_sha256(path), hashlib.sha256(b"checkpoint").hexdigest())

    def test_spec_is_explicit(self) -> None:
        spec = DINOv3Spec()
        self.assertEqual((spec.embedding_dim, spec.patch_size, spec.block_count), (384, 16, 12))


if __name__ == "__main__":
    unittest.main()
