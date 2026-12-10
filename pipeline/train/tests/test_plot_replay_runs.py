import json
import tempfile
import unittest
from pathlib import Path

from pipeline.train.plot_replay_runs import load


def write_jsonl(path: Path, rows: list) -> None:
    path.write_text("".join(json.dumps(obj = row) + "\n" for row in rows), encoding = "utf-8")


class LoadTest(unittest.TestCase):
    def test_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            # 续训时同一步会再写一行，取最后一行；回放损失缺失（None）的记录不画
            write_jsonl(
                path = run / "train_log.jsonl",
                rows = [
                    {"step": 100, "loss": 1.0, "objective": 0.7, "replay_loss": None},
                    {"step": 200, "loss": 0.9, "objective": 0.6, "replay_loss": 0.02},
                    {"step": 200, "loss": 0.8, "objective": 0.5, "replay_loss": 0.03},
                ],
            )
            write_jsonl(
                path = run / "eval_log.jsonl",
                rows = [
                    {"step": 2500, "overall": {"loss": 0.9}, "per_lang": {"zh": {"loss": 1.1}, "en": {"loss": 0.7}}},
                    {"step": 5000, "overall": {"loss": 0.8}, "per_lang": {"zh": {"loss": 1.0}, "en": {"loss": 0.6}}},
                ],
            )
            data = load(directory = run)
        self.assertEqual(data["loss"], [(100, 1.0), (200, 0.8)])
        self.assertEqual(data["objective"], [(100, 0.7), (200, 0.5)])
        self.assertEqual(data["replay_loss"], [(200, 0.03)])
        self.assertEqual(data["dev"], [(2500, 0.9), (5000, 0.8)])
        self.assertEqual(data["per_lang"]["zh"], [(2500, 1.1), (5000, 1.0)])


if __name__ == "__main__":
    unittest.main()
