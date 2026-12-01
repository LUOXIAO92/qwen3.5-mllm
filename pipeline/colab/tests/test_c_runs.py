"""C 组运行登记（pipeline/colab/c_runs.py）的单元测试：python -m unittest pipeline.colab.tests.test_c_runs

只在 CPU 上运行：

- SysRunsTest：第五轮的两个运行（c-sys-kl32tail-lora90、c-sys-kl32tail-lr5e-6）的回放组与权重、kl32 加尾部项、语言模型的
  训练方式（LoRA 秩 90 或全量微调 5e-6），回放组的写法能被训练程序解析；第三、四轮的同名设置不受影响。
- DriversTest：本机的三个评测驱动程序（c71_local、bench_local、sysprompt_local）接受这两个运行名。
- FreeRunsTest：第六、七轮的运行。
- FullEpochTest：第八轮的两个一整轮运行：配方与 3 万步的相同，--epochs 1 与 --keep-language-model-every，续训状态的同步
  间隔，时间估计，整数倍步数的语言模型权重复制到 Drive 之后才删本地的，总步数取自训练配置。
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pipeline.colab import c_runs
from pipeline.eval import bench_local, c71_local, sysprompt_local
from pipeline.train.replay import parse_groups

SYS_KEYS = ("c-sys-kl32tail-lora90", "c-sys-kl32tail-lr5e-6")


class SysRunsTest(unittest.TestCase):
    def test_replay_groups(self):
        for key in SYS_KEYS:
            self.assertEqual(c_runs.ALL_RUNS[key], "cont_raw=2,free_sys_chat=1,free_sys_chat_think=1")
            self.assertEqual(c_runs.replay_loss(key = key), "kl32")
            self.assertIn(key, c_runs.KL_TAIL_RUNS)
        self.assertEqual(
            parse_groups(spec = c_runs.SYS_REPLAY),
            {"cont_raw": 2.0, "free_sys_chat": 1.0, "free_sys_chat_think": 1.0},
        )

    def test_language_model_settings(self):
        lora = c_runs.full_arguments(
            init = "init",
            lm_lr = c_runs.LM_LR.get("c-sys-kl32tail-lora90", "1e-5"),
            lora_rank = c_runs.LORA_RANK.get("c-sys-kl32tail-lora90"),
        )
        self.assertEqual(lora[:4], ["--language-model-lora-rank", "90", "--language-model-lora-lr", "1e-4"])
        self.assertNotIn("--train-language-model", lora)
        full = c_runs.full_arguments(
            init = "init",
            lm_lr = c_runs.LM_LR.get("c-sys-kl32tail-lr5e-6", "1e-5"),
            lora_rank = c_runs.LORA_RANK.get("c-sys-kl32tail-lr5e-6"),
        )
        self.assertEqual(full[:3], ["--train-language-model", "--language-model-lr", "5e-6"])
        self.assertNotIn("--language-model-lora-rank", full)

    def test_replay_arguments(self):
        arguments = c_runs.replay_arguments(
            spec = c_runs.ALL_RUNS["c-sys-kl32tail-lr5e-6"],
            loss = "kl32",
            tail = True,
        )
        self.assertEqual(arguments[arguments.index("--replay-groups") + 1], c_runs.SYS_REPLAY)
        self.assertEqual(arguments[-1], "--replay-kl-tail")

    def test_earlier_runs_unchanged(self):
        self.assertEqual(c_runs.ALL_RUNS["c-cont_raw-kl32tail-lora90"], "cont_raw=1")
        self.assertEqual(c_runs.ALL_RUNS["c-cont_raw-kl32tail-lora32"], "cont_raw=1")
        self.assertEqual(c_runs.ALL_RUNS["c-cont_raw-kl32tail-lr5e-6"], "cont_raw=1")
        self.assertEqual(c_runs.LORA_RANK["c-cont_raw-kl32tail-lora90"], 90)
        self.assertEqual(c_runs.LM_LR["c-cont_raw-kl32tail-lr5e-6"], "5e-6")
        # 加上第六轮的两个 free_raw 运行、改名的 -8bit 运行、第七轮的混合运行和第八轮的两个一整轮运行
        self.assertEqual(len(c_runs.ALL_RUNS), 21)

    def test_run_names(self):
        self.assertEqual(c_runs.run_name(key = "c-sys-kl32tail-lora90"), "v2b-2b-cpt77-c-sys-kl32tail-lora90" + c_runs.TAG)
        self.assertEqual(c_runs.run_name(key = "c-sys-kl32tail-lr5e-6"), "v2b-2b-cpt77-c-sys-kl32tail-lr5e-6" + c_runs.TAG)


class DriversTest(unittest.TestCase):
    def test_drivers_accept_sys_runs(self):
        runs = ",".join(SYS_KEYS)
        args = c71_local.parse_args(argv = ["--dataset", "data", "--runs", runs])
        self.assertEqual(args.keys, list(SYS_KEYS))
        args = bench_local.parse_args(argv = ["--dataset", "data", "--runs", runs])
        self.assertEqual(args.keys, list(SYS_KEYS))
        args = sysprompt_local.parse_args(argv = ["--runs-root", "runs", "--runs", runs, "--dry-run"])
        self.assertEqual(args.keys, list(SYS_KEYS))
        # 默认点名全部运行时也包含这两个
        args = sysprompt_local.parse_args(argv = ["--runs-root", "runs", "--dry-run"])
        self.assertTrue(set(SYS_KEYS) <= set(args.keys))

    def test_unknown_run_rejected(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(new_target = io.StringIO()):
            c71_local.parse_args(argv = ["--dataset", "data", "--runs", "c-sys-kl32"])


if __name__ == "__main__":
    unittest.main()


class FreeRunsTest(unittest.TestCase):
    """第六轮的两个运行：回放以 free_raw 为基础，kl32 加尾部项，语言模型学习率 5e-6，全量微调（不是 LoRA）。"""

    def test_free_runs(self):
        expected = {
            "c-free_raw-kl32tail-lr5e-6": "free_raw=1",
            "c-frsys-kl32tail-lr5e-6": "free_raw=2,free_sys_chat=1,free_sys_chat_think=1",
        }
        for key, spec in expected.items():
            self.assertEqual(c_runs.ALL_RUNS[key], spec)
            self.assertEqual(c_runs.replay_loss(key = key), "kl32")
            self.assertIn(key, c_runs.KL_TAIL_RUNS)
            self.assertEqual(c_runs.LM_LR[key], "5e-6")
            self.assertNotIn(key, c_runs.LORA_RANK)
            arguments = c_runs.replay_arguments(spec = spec, loss = "kl32", tail = True)
            self.assertEqual(arguments[arguments.index("--replay-groups") + 1], spec)
            self.assertIn("--replay-kl-tail", arguments)

    def test_8bit_run_kept(self):
        """第四轮 8 位状态的运行改名为 -8bit 后设置不变，c-sys-kl32tail-lr5e-6 仍在（默认精度重训）。"""
        for key in ("c-sys-kl32tail-lr5e-6", "c-sys-kl32tail-lr5e-6-8bit"):
            self.assertEqual(c_runs.ALL_RUNS[key], c_runs.SYS_REPLAY)
            self.assertIn(key, c_runs.KL_TAIL_RUNS)
            self.assertEqual(c_runs.LM_LR[key], "5e-6")
            self.assertNotIn(key, c_runs.LORA_RANK)

    def test_mix_run(self):
        """第七轮的混合运行：五组按 token 4 : 1 : 1 : 1 : 1，kl32 加尾部项，全量微调 5e-6。"""
        key = "c-frmix-kl32tail-lr5e-6"
        spec = "free_raw=4,free_chat=1,free_sys_chat=1,free_sys_chat_think=1,cont_raw=1"
        self.assertEqual(c_runs.ALL_RUNS[key], spec)
        self.assertIn(key, c_runs.KL_TAIL_RUNS)
        self.assertEqual(c_runs.LM_LR[key], "5e-6")
        self.assertNotIn(key, c_runs.LORA_RANK)


class FullEpochTest(unittest.TestCase):
    """第八轮的两个一整轮运行：配方与 3 万步的 c-sys、c-frmix 相同，--epochs 1，语言模型权重每 25,000 步保留并复制到 Drive。"""

    KEYS = {
        "c-sys-kl32tail-lr5e-6-full": "cont_raw=2,free_sys_chat=1,free_sys_chat_think=1",
        "c-frmix-kl32tail-lr5e-6-full": "free_raw=4,free_chat=1,free_sys_chat=1,free_sys_chat_think=1,cont_raw=1",
    }

    def test_registered_like_30k_runs(self):
        for key, spec in self.KEYS.items():
            self.assertEqual(c_runs.ALL_RUNS[key], spec)
            self.assertEqual(c_runs.ALL_RUNS[key], c_runs.ALL_RUNS[key.removesuffix("-full")])
            self.assertEqual(c_runs.replay_loss(key = key), "kl32")
            self.assertIn(key, c_runs.KL_TAIL_RUNS)
            self.assertEqual(c_runs.LM_LR[key], "5e-6")
            self.assertNotIn(key, c_runs.LORA_RANK)
            self.assertIn(key, c_runs.FULL_EPOCH_RUNS)
        # 3 万步的运行不受影响
        self.assertNotIn("c-sys-kl32tail-lr5e-6", c_runs.FULL_EPOCH_RUNS)

    def test_full_epoch_arguments(self):
        arguments = c_runs.full_arguments(init = "init", lm_lr = "5e-6", full_epoch = True)
        self.assertEqual(arguments[:3], ["--train-language-model", "--language-model-lr", "5e-6"])
        self.assertNotIn("--max-steps", arguments)
        self.assertEqual(arguments[arguments.index("--epochs") + 1], "1")
        self.assertEqual(arguments[arguments.index("--keep-language-model-every") + 1], "25000")
        self.assertEqual(arguments[arguments.index("--warmup-steps") + 1], "1000")
        self.assertEqual(arguments[arguments.index("--save-every") + 1], "2500")
        self.assertEqual(arguments[arguments.index("--lr") + 1], "1e-4")
        short = c_runs.full_arguments(init = "init", lm_lr = "5e-6")
        self.assertEqual(short[short.index("--max-steps") + 1], "30000")
        self.assertNotIn("--epochs", short)
        self.assertNotIn("--keep-language-model-every", short)

    def test_state_sync_default(self):
        with mock.patch.dict(c_runs.ENV, {}, clear = False):
            c_runs.ENV.pop("C71_STATE_SYNC_STEPS", None)
            self.assertEqual(c_runs.state_sync_steps(key = "c-sys-kl32tail-lr5e-6-full"), c_runs.FULL_STATE_SYNC_STEPS)
            self.assertEqual(c_runs.state_sync_steps(key = "c-sys-kl32tail-lr5e-6"), 0)
            c_runs.ENV["C71_STATE_SYNC_STEPS"] = "0"
            with mock.patch.object(c_runs, "STATE_SYNC_STEPS", 0):
                self.assertEqual(c_runs.state_sync_steps(key = "c-sys-kl32tail-lr5e-6-full"), 0)

    def test_estimate_uses_full_length(self):
        with mock.patch.object(c_runs, "SELECTED", list(self.KEYS)), mock.patch.object(c_runs, "TRAIN_ONLY", True), \
                mock.patch.object(c_runs, "is_done", return_value = False):
            plan = c_runs.estimate()
        for key in self.KEYS:
            self.assertGreater(plan["stages_minutes"][f"train:{key}"], 20 * 60)

    def test_push_and_prune_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            drive = Path(tmp) / "drive"
            out = Path(tmp) / "out"
            for step in (25000, 27500, 30000):
                directory = out / f"checkpoint-{step:07d}"
                directory.mkdir(parents = True)
                (directory / "projector.safetensors").write_bytes(b"p")
                (directory / "language_model.safetensors").write_bytes(b"m" * step)
            with mock.patch.object(c_runs, "DRIVE", drive):
                self.assertEqual(c_runs.push_models(out = out, name = "run", keep_lm_every = 25000), [25000])
                remote = drive / "runs" / "run" / "checkpoint-0025000" / "language_model.safetensors"
                self.assertEqual(remote.stat().st_size, 25000)
                # 已复制过的不再复制
                self.assertEqual(c_runs.push_models(out = out, name = "run", keep_lm_every = 25000), [])
                c_runs.prune_local(out = out, name = "run", keep_lm_every = 25000)
                self.assertFalse((out / "checkpoint-0025000" / "language_model.safetensors").exists())
                self.assertFalse((out / "checkpoint-0027500" / "language_model.safetensors").exists())
                # 最近的检查点总是保留
                self.assertTrue((out / "checkpoint-0030000" / "language_model.safetensors").exists())
                # 整数倍的检查点还没有复制到 Drive 时不删
                directory = out / "checkpoint-0050000"
                directory.mkdir()
                (directory / "projector.safetensors").write_bytes(b"p")
                (directory / "language_model.safetensors").write_bytes(b"m")
                newer = out / "checkpoint-0052500"
                newer.mkdir()
                (newer / "projector.safetensors").write_bytes(b"p")
                c_runs.prune_local(out = out, name = "run", keep_lm_every = 25000)
                self.assertTrue((directory / "language_model.safetensors").exists())

    def test_total_steps_from_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            (work / "runs" / "x").mkdir(parents = True)
            (work / "runs" / "x" / "train_config.json").write_text(json.dumps({"total_steps": 317483}))
            with mock.patch.object(c_runs, "WORK", work), mock.patch.object(c_runs, "DRIVE", Path(tmp) / "drive"):
                self.assertEqual(c_runs.total_steps(name = "x"), 317483)
                self.assertEqual(c_runs.total_steps(name = "y"), c_runs.FULL_STEPS)

