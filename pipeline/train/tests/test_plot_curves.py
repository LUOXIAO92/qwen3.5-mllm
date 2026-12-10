"""画图脚本的数据部分（不画图，不需要 matplotlib）：python -m unittest pipeline.train.tests.test_plot_curves"""

import json
import tempfile
import unittest
from pathlib import Path

from pipeline.train.plot_curves import load_run, window_mean


class WindowMeanTest(unittest.TestCase):
    def test_blocks_by_step(self):
        # 每 100 步一条记录，按每 200 步一段平均：(0, 200] 与 (200, 400]，最后一段不完整也保留
        points = [(100, 1.0), (200, 3.0), (300, 5.0), (400, 7.0), (483, 9.0)]
        self.assertEqual(window_mean(points = points, window = 200), [(200, 2.0), (400, 6.0), (483, 9.0)])

    def test_window_one_record(self):
        points = [(100, 1.0), (200, 2.0)]
        self.assertEqual(window_mean(points = points, window = 100), points)


class LoadRunTest(unittest.TestCase):
    def test_dev_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            rows = [
                {"step": 5000, "overall": {"loss": 1.2, "lang_mean_loss": 1.1}},
                {"step": 5000, "overall": {"loss": 1.0, "lang_mean_loss": 0.9}},
            ]
            (directory / "eval_log.jsonl").write_text(
                data = "".join(json.dumps(obj = row) + "\n" for row in rows),
                encoding = "utf-8",
            )
            # 同一步有多行时取最后一行
            self.assertEqual(load_run(directory = directory)["dev"], [(5000, 1.0)])
            self.assertEqual(load_run(directory = directory, dev_metric = "lang_mean_loss")["dev"], [(5000, 0.9)])
            self.assertEqual(load_run(directory = directory)["train"], [])


if __name__ == "__main__":
    unittest.main()
