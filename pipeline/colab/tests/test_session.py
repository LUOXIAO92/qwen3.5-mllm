"""会话起点（pipeline/colab/session.py）的单元测试。"""

import tempfile
import unittest
from pathlib import Path

from pipeline.colab.session import session_started


class SessionStartedTest(unittest.TestCase):
    def write_uptime(self, directory, seconds):
        path = Path(directory) / "uptime"
        path.write_text(f"{seconds} 12345.67\n", encoding = "utf-8")
        return path

    def test_short_uptime_uses_boot_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_uptime(directory = tmp, seconds = 5 * 3600.0)
            self.assertAlmostEqual(session_started(deadline_hours = 23, now = 100000.0, uptime_path = path), 100000.0 - 5 * 3600.0)

    def test_long_uptime_uses_now(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_uptime(directory = tmp, seconds = 30 * 3600.0)
            self.assertEqual(session_started(deadline_hours = 23, now = 200000.0, uptime_path = path), 200000.0)

    def test_unreadable_uses_now(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(session_started(deadline_hours = 23, now = 5.0, uptime_path = Path(tmp) / "none"), 5.0)
            bad = Path(tmp) / "bad"
            bad.write_text("x\n", encoding = "utf-8")
            self.assertEqual(session_started(deadline_hours = 23, now = 5.0, uptime_path = bad), 5.0)


if __name__ == "__main__":
    unittest.main()
