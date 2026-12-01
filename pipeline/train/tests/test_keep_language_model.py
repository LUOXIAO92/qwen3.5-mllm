"""--keep-language-model-every（一整轮的长训练，checkpoint.prune_language_models）的单元测试：

    python -m unittest pipeline.train.tests.test_keep_language_model

只在 CPU 上运行：较早检查点的 language_model.safetensors 只在步数是给定间隔的整数倍时保留，最近的检查点总是保留，
其他文件不动；这一项可以在命令行给出，不在续训核对的配置中（中途加上不妨碍续训）。
"""

import tempfile
import unittest
from pathlib import Path

from pipeline.train import train
from pipeline.train.checkpoint import LANGUAGE_MODEL_FILE, STATE_FILE, checkpoint_step, prune_language_models


class KeepLanguageModelTest(unittest.TestCase):
    def test_prune(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            steps = (22500, 25000, 27500, 30000, 31234)
            for step in steps:
                directory = out / f"checkpoint-{step:07d}"
                directory.mkdir()
                (directory / LANGUAGE_MODEL_FILE).write_bytes(b"m")
                (directory / "projector.safetensors").write_bytes(b"p")
            (out / f"checkpoint-{steps[-1]:07d}" / STATE_FILE).write_bytes(b"s")
            (out / "checkpoint-0032500.tmp").mkdir()
            removed = prune_language_models(output_dir = out, latest = out / "checkpoint-0031234", every = 25000)
            self.assertEqual(removed, ["checkpoint-0022500", "checkpoint-0027500", "checkpoint-0030000"])
            kept = sorted(path.parent.name for path in out.glob(f"checkpoint-*/{LANGUAGE_MODEL_FILE}"))
            # 较早的只留第 25,000 步；最近的第 31,234 步（例如到时限停下时保存的）总是保留
            self.assertEqual(kept, ["checkpoint-0025000", "checkpoint-0031234"])
            self.assertEqual(len(list(out.glob("checkpoint-*/projector.safetensors"))), len(steps))
            self.assertTrue((out / "checkpoint-0031234" / STATE_FILE).exists())

    def test_checkpoint_step(self):
        self.assertEqual(checkpoint_step(path = "/x/checkpoint-0317483"), 317483)
        self.assertIsNone(checkpoint_step(path = "/x/checkpoint-0317483.tmp"))
        self.assertIsNone(checkpoint_step(path = "/x/latest"))

    def test_argument(self):
        args = train.parse_args(argv = train.REQUIRED_PLACEHOLDERS + ["--keep-language-model-every", "25000"])
        self.assertEqual(args.keep_language_model_every, 25000)
        self.assertEqual(train.parse_args(argv = train.REQUIRED_PLACEHOLDERS).keep_language_model_every, 0)
        self.assertNotIn("keep_language_model_every", train.RESUME_KEYS)


if __name__ == "__main__":
    unittest.main()
