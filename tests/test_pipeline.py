"""Small contract tests; the optional integration test uses the real local ViT checkpoint."""

import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

from histo.adapters import QueryValueLoRA
from histo.data import Patches, audit, open_dataset
from histo.dino import dino_loss, update_teacher
from histo.model import Encoder, load_backbone
from histo.probe import metrics
from histo.runtime import load_checkpoint
from histo.settings import Settings
from histo.train import run


def make_fixture(root):
    folder = Path(root) / "camelyon17_v1.0"
    folder.mkdir(parents=True)
    (folder / "RELEASE_v1.0.txt").touch()
    rng = np.random.default_rng(7)
    rows = []
    for site in range(5):
        patient = f"{site:03d}"
        patches = folder / "patches" / f"patient_{patient}_node_0"
        patches.mkdir(parents=True)
        for i in range(6):
            rows.append(
                {
                    "patient": patient,
                    "node": 0,
                    "x_coord": i,
                    "y_coord": 0,
                    "tumor": i % 2,
                    "center": site,
                    "slide": site,
                    "split": int(i >= 4),
                }
            )
            pixels = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(
                patches / f"patch_patient_{patient}_node_0_x_{i}_y_0.png"
            )
    pd.DataFrame(rows).to_csv(folder / "metadata.csv")


class Contracts(unittest.TestCase):
    def test_official_splits_and_label_isolation(self):
        with tempfile.TemporaryDirectory() as root:
            make_fixture(root)
            dataset = open_dataset(root)
            info = audit(dataset)
            self.assertEqual(info["sites"], [0, 3, 4])
            self.assertEqual(info["split_hospital_counts"]["val"], {1: 6})
            batch = Patches(dataset, "train", 128, ssl=True)[0]
            self.assertEqual(set(batch), {"sample", "hospital", "views"})
            self.assertEqual(
                [v.shape[-1] for v in batch["views"]], [128] * 2 + [96] * 6
            )
            with self.assertRaises(ValueError):
                Patches(dataset, "test", 128, ssl=True)

    def test_adapters_ema_and_loss(self):
        adapter = QueryValueLoRA(16)
        self.assertEqual(adapter.weight_delta().abs().sum(), 0)
        with torch.no_grad():
            adapter.query.up.weight.fill_(1.0)
        q, k, v = adapter.weight_delta().chunk(3)
        self.assertGreater(q.abs().sum(), 0)
        self.assertEqual(k.abs().sum() + v.abs().sum(), 0)
        student = nn.Linear(1, 1, bias=False)
        teacher = copy.deepcopy(student).requires_grad_(False)
        with torch.no_grad():
            student.weight.fill_(1.0)
            teacher.weight.zero_()
        update_teacher(student, teacher, 0.75)
        self.assertEqual(teacher.weight.item(), 0.25)
        s = torch.randn(8, 2, 8, requires_grad=True)
        t = torch.randn(2, 2, 8, requires_grad=True)
        loss, _ = dino_loss(s, t, torch.zeros(8), 0.07)
        refs = [
            nn.functional.cross_entropy(s[j] / 0.1, (t[i] / 0.07).softmax(-1))
            for i in range(2)
            for j in range(8)
            if i != j
        ]
        torch.testing.assert_close(loss, sum(refs) / 14)
        loss.backward()
        self.assertIsNone(t.grad)

    def test_metrics(self):
        data = torch.utils.data.TensorDataset(torch.eye(2), torch.arange(2))
        result = metrics(nn.Identity(), data, torch.device("cpu"))
        self.assertEqual((result["accuracy"], result["roc_auc"]), (1.0, 1.0))


@unittest.skipUnless(
    os.getenv("DINO_REPO") and os.getenv("DINO_WEIGHTS"), "Set local DINO assets"
)
class OfficialBackbone(unittest.TestCase):
    def test_routing_and_gradients(self):
        torch.manual_seed(7)
        base = load_backbone().eval()
        x = torch.randn(3, 3, 96, 96)
        expected = base(x).detach()
        encoder = Encoder(base, "combined", [0, 3, 4])
        torch.testing.assert_close(encoder(x, "stripped"), expected)
        sites, keep = torch.tensor([3, 0, 3]), torch.tensor([True, False, False])
        grouped = encoder(x, "source", sites, keep)
        singles = torch.cat(
            [
                encoder(x[i : i + 1], "source", sites[i : i + 1], keep[i : i + 1])
                for i in range(3)
            ]
        )
        torch.testing.assert_close(grouped, singles, atol=4e-5, rtol=2e-5)
        grouped[:, 0].sum().backward()
        self.assertTrue(all(p.grad is None for p in base.blocks[:10].parameters()))
        self.assertTrue(all(p.grad is not None for p in base.blocks[-2:].parameters()))
        self.assertGreater(encoder.prompts.shared.grad.abs().sum(), 0)
        self.assertIsNone(encoder.prompts.hospitals["0"].grad)
        self.assertGreater(encoder.lora["0"][0].query.up.weight.grad.abs().sum(), 0)
        self.assertIsNone(encoder.lora["4"][0].query.up.weight.grad)

    def test_epoch_resume(self):
        from histo.runtime import save_checkpoint

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, WILDS_ROOT=folder),
        ):
            make_fixture(folder)
            out = Path(folder)
            cfg = Settings(epochs=2, batch=2, accumulation=2, limit=4, prototypes=32)
            run(cfg, out / "whole", 0, torch.device("cpu"), False)

            def interrupt(path, value):
                save_checkpoint(path, value)
                if path.name == "last.pt" and value["epoch"] == 1:
                    raise InterruptedError("simulated preemption")

            with (
                patch("histo.train.save_checkpoint", side_effect=interrupt),
                self.assertRaises(InterruptedError),
            ):
                run(cfg, out / "resumed", 0, torch.device("cpu"), False)
            run(cfg, out / "resumed", 0, torch.device("cpu"), True)
            actual = load_checkpoint(out / "resumed" / "encoder.pt")["adaptation"]
            wanted = load_checkpoint(out / "whole" / "encoder.pt")["adaptation"]
            for key in wanted:
                torch.testing.assert_close(actual[key], wanted[key], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
