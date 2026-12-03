import os
import random
import unittest

from histoprompt_lora.utils import seed_everything


class ReproducibilityTests(unittest.TestCase):
    def test_seed_repeats_python_random_stream(self) -> None:
        seed_everything(7)
        first = [random.random() for _ in range(4)]
        seed_everything(7)
        second = [random.random() for _ in range(4)]
        self.assertEqual(first, second)
        self.assertEqual(os.environ["PYTHONHASHSEED"], "7")

    def test_negative_seed_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            seed_everything(-1)


if __name__ == "__main__":
    unittest.main()
