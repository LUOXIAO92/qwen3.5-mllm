"""Colab 会话的起点：两个驱动程序（c_runs.py、replay_topup.py）的时限从这里算起。

Colab 的会话时限从运行时（虚拟机）启动时就开始计。驱动程序常常不是一开机就启动（例如 c_runs 接在约 5 小时的回放补充
生成之后），从驱动程序启动起算会高估剩余时间，会话被回收时来不及保存续训状态。所以开机时长短于时限时，以开机时刻
（/proc/uptime）为起点；开机时长超过时限（本机等长期运行的机器）或读不到时，以驱动程序启动的时刻为起点。
"""

import time
from pathlib import Path


def session_started(deadline_hours, now = None, uptime_path = "/proc/uptime"):
    """时限的起点（time.time() 的秒数）：开机时长短于 deadline_hours 时为开机时刻，否则为 now（默认现在）。"""
    now = time.time() if now is None else now
    try:
        uptime = float(Path(uptime_path).read_text(encoding = "utf-8").split()[0])
    except (OSError, ValueError, IndexError):
        return now
    if uptime < deadline_hours * 3600:
        return now - uptime
    return now
