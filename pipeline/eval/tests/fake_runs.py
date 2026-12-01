"""本机评测驱动程序测试共用的假运行文件（不需要 torch，test_sysprompt 也能用有 langdetect 与 nltk 的 python 运行）。"""

import json
import struct
from pathlib import Path

from pipeline.colab import c_runs
from pipeline.eval import c71_local

# 一整轮的运行（#79），测试带步数的写法用
FULL = "c-sys-kl32tail-lr5e-6-full"


def write_safetensors(path, numbers = 4, truncate = 0):
    """写一个只有一个 float32 张量的 safetensors 文件；truncate 大于 0 时去掉末尾这么多字节（模拟没下载完）。"""
    header = json.dumps(obj = {"weight": {"dtype": "F32", "shape": [numbers], "data_offsets": [0, 4 * numbers]}}).encode()
    data = struct.pack("<Q", len(header)) + header + bytes(4 * numbers)
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(data[: len(data) - truncate])


def write_checkpoints(root, key, lm_steps, projector_steps = (), truncated_lm_steps = ()):
    """一整轮运行的假检查点：lm_steps 的检查点有完整的语言模型与 projector，projector_steps 只有 projector，truncated_lm_steps
    的语言模型没有下载完。训练日志与 dev 损失每 2,500 步一行，dev 损失为 1 − 步数 / 10⁶、回放比例为 0.5 + 步数 / 10⁷（核对汇总
    取到哪一步）。返回运行目录。"""
    run_dir = Path(root) / c_runs.run_name(key = key)
    for step in (*lm_steps, *projector_steps, *truncated_lm_steps):
        checkpoint = run_dir / c71_local.checkpoint_name(step = step)
        write_safetensors(path = checkpoint / "projector.safetensors")
        (checkpoint / "projector.json").write_text(data = "{}", encoding = "utf-8")
        if step not in projector_steps:
            write_safetensors(
                path = checkpoint / "language_model.safetensors",
                numbers = 16,
                truncate = 5 if step in truncated_lm_steps else 0,
            )
    steps = range(2500, max((*lm_steps, *projector_steps, *truncated_lm_steps)) + 1, 2500)
    config = {"init_projector": "/x/v2b-2b-cpt77-projector/checkpoint-0002700", "total_steps": 317483}
    (run_dir / "train_config.json").write_text(data = json.dumps(obj = config), encoding = "utf-8")
    rows = [
        {
            "step": step,
            "loss": 0.5,
            "it_per_s": 1.4,
            "mem_gb": 30.0,
            "replay_ratio_total": round(number = 0.5 + step / 1e7, ndigits = 4),
            "replay_grad_share": 0.4,
        }
        for step in steps
    ]
    (run_dir / "train_log.jsonl").write_text(data = "".join(json.dumps(obj = row) + "\n" for row in rows), encoding = "utf-8")
    (run_dir / "eval_log.jsonl").write_text(
        data = "".join(json.dumps(obj = {"step": step, "overall": {"loss": 1 - step / 1e6}}) + "\n" for step in steps),
        encoding = "utf-8",
    )
    (run_dir / "replay_log.jsonl").write_text(data = "", encoding = "utf-8")
    return run_dir
