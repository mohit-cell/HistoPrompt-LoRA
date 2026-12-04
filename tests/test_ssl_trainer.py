import ast
from pathlib import Path
import unittest


class SSLTrainerTests(unittest.TestCase):
    def test_trainer_and_checkpointing_are_valid_python(self) -> None:
        root = Path(__file__).parents[1] / "src/histoprompt_lora/ssl"
        for name in ("trainer.py", "checkpointing.py"):
            ast.parse((root / name).read_text(encoding="utf-8"))

    def test_trainer_contract_mentions_resume_and_accumulation(self) -> None:
        source = (Path(__file__).parents[1] / "src/histoprompt_lora/ssl/trainer.py").read_text(encoding="utf-8")
        checkpoint = (Path(__file__).parents[1] / "src/histoprompt_lora/ssl/checkpointing.py").read_text(encoding="utf-8")
        self.assertIn("accumulation_steps", source)
        self.assertIn("student_prompt", source)
        self.assertIn("teacher_prompt", source)
        self.assertIn("self.optimizer.param_groups", source)
        self.assertIn("self.scaler", source)
        self.assertIn("finite_gradients", source)
        self.assertIn("rng_cuda", checkpoint)
        self.assertIn("missing required student_head", checkpoint)

    def test_smoke_script_is_valid_python(self) -> None:
        ast.parse((Path(__file__).parents[1] / "scripts/smoke_trainer.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
