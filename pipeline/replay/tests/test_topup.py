"""回放数据的补充生成（#71 topup1：pipeline/replay/topup.py、store.py「补充生成」、pipeline/colab/replay_topup.py）的单元测试：

    python -m unittest pipeline.replay.tests.test_topup

只在 CPU 上运行：

- StoreTest：part_file、index_files、supplement_parts、load_prompts（补充清单中同编号的行优先）、in_part。
- PlanTest：simulate 按每步的 ASR token 数用训练的抽样器取样，各组取走的 token 按权重分配，样本池不够时标出重复；
  prompts_for_quota；check_against_log 容许训练时跳过的样本，发现日志比算出的多时报错。
- ReaderTest：训练的读取程序把 samples-topup1.jsonl 接在 samples.jsonl 后面，补充的样本能读出 token 与 top-32；同一个
  sample_id 出现两次时报错；抽样器的状态记下各组样本数，续训时样本数变了就报错（没有样本数的旧状态照常续训）。
- PackTest：new_files 只列出补充的文件，drop_orphan_shards 删掉没有索引的 shard 数据；upload_candidates 在 finalize 之前
  只有样本集合与在途样本，top-32 整组算完后才加入 teacher 文件；reader_check 在补充的样本上通过，top-32 有问题时报出来。
- TemplatesTest：template_problems 报出要补充的组缺少的模板 token；place_templates 在原有的组相同时用输入目录中的
  templates.json 替换本地的（并加入上传），不同时停下、本地的不变；step_check 在开始时就报出缺少的模板 token。
- UploadFlowTest（需要命令行的 zstd，Drive 用临时目录代替）：会话中由旧版本换成新版本时接着用本地的状态，先修复中途停下的
  shard，再把本地的文件（含已同步到 stage/ 的）全部登记上传；登记后被改写的文件，压缩包中是登记时的副本；Drive 上 status.json
  的 done 只含输出已在压缩包中的步骤；新的会话按 manifest 取回的文件与原来逐字节相同，删掉的在途样本不会从 stage/ 回来；
  只有 stage/ 时取回后全部登记上传；收尾时上传写完后 phase 为 done、manifest 完成；只含 top-32 文件的任务收尾时不等。
- DryRunTest（需要模型目录中的分词器文件）：用假的 vLLM 引擎走一遍补充生成：原有提示生成前几条、finalize 写出 samples.jsonl；
  topup 的提示取原清单中没有生成过的行加上 part（cont_raw），带系统提示的组按元指令新抽、编号接在原清单之后；generate @topup1
  只投放这些提示，新的样本写进新的 shard，运行记录写到 runs-topup1.jsonl；finalize --part 写出 samples-topup1.jsonl；原有文件
  逐字节不变；不给 --part 的 finalize 写出的 samples.jsonl 与原来相同（不含补充的样本）；teacher.kept_records 按部分取样本。
"""

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from pipeline.colab import replay_topup
from pipeline.replay import topup
from pipeline.replay.store import in_part, index_files, load_prompts, part_file, supplement_parts
from pipeline.replay.tests.test_system_prompts import (
    CHAT_BETWEEN,
    ENDOFTEXT,
    HAS_MODEL,
    IM_END,
    SYSTEM_BETWEEN,
    SYSTEM_START,
    USER_START,
    FakeEngine,
    copy_tokenizer,
)
from pipeline.train.replay import ReplayGroup, ReplaySampler
from pipeline.train.tests.test_replay import FakeReplay

PART = "topup1"


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    with open(path, "w", encoding = "utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii = False) + "\n")


def read_jsonl(path):
    with open(path, encoding = "utf-8") as handle:
        return [json.loads(line) for line in handle]


def file_hashes(directory):
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(Path(directory).rglob("*")) if path.is_file()}


class StoreTest(unittest.TestCase):
    def test_part_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            split_dir = Path(tmp)
            self.assertEqual(part_file(directory = split_dir, stem = "samples").name, "samples.jsonl")
            self.assertEqual(part_file(directory = split_dir, stem = "samples", part = PART).name, "samples-topup1.jsonl")
            write_jsonl(path = split_dir / "prompts.jsonl", rows = [{"prompt_index": 0, "x": "a"}, {"prompt_index": 1, "x": "b"}])
            self.assertEqual(supplement_parts(split_dir = split_dir), [])
            write_jsonl(path = split_dir / "prompts-topup2.jsonl", rows = [{"prompt_index": 3, "x": "d", "part": "topup2"}])
            write_jsonl(path = split_dir / "prompts-topup1.jsonl", rows = [{"prompt_index": 1, "x": "b", "part": PART}])
            (split_dir / "prompts-topup3.jsonl.tmp").write_text("")
            self.assertEqual([path.name for path in index_files(directory = split_dir, stem = "prompts")],
                             ["prompts.jsonl", "prompts-topup1.jsonl", "prompts-topup2.jsonl"])
            self.assertEqual(supplement_parts(split_dir = split_dir), ["topup1", "topup2"])
            rows = load_prompts(split_dir = split_dir)
            self.assertEqual([row["prompt_index"] for row in rows], [0, 1, 3])
            # 同编号以补充清单的为准（多了 part）
            self.assertEqual(rows[1]["part"], PART)
            parts = ["topup1", "topup2"]
            self.assertTrue(in_part(record = {"prompt_index": 0}, part = None, parts = parts))
            self.assertFalse(in_part(record = {"part": PART}, part = None, parts = parts))
            # 提示清单中 part 字段的分部（没有单独提示清单）仍属于 samples.jsonl
            self.assertTrue(in_part(record = {"part": "instruct"}, part = None, parts = parts))
            self.assertTrue(in_part(record = {"part": PART}, part = PART, parts = parts))
            self.assertFalse(in_part(record = {"prompt_index": 0}, part = PART, parts = parts))


class PlanTest(unittest.TestCase):
    def test_simulate_shares_and_repeats(self):
        losses = {"cont_raw": np.full(shape = 50, fill_value = 100), "free_raw": np.full(shape = 200, fill_value = 50)}
        result = topup.simulate(
            asr_tokens = np.full(shape = 100, fill_value = 300),
            losses = losses,
            weights = {"cont_raw": 2.0, "free_raw": 1.0},
            ratio = 0.5,
            seed = 0,
        )
        total = 0.5 * 300 * 100
        self.assertLessEqual(abs(result["cont_raw"]["tokens"] - total * 2 / 3), 100)
        self.assertLessEqual(abs(result["free_raw"]["tokens"] - total / 3), 100)
        # cont_raw 的样本池 5,000 个 token，要取约 10,000 个：重复；free_raw 的样本池 10,000 个，取约 5,000 个：不重复
        self.assertTrue(result["cont_raw"]["repeats"])
        self.assertFalse(result["free_raw"]["repeats"])
        self.assertEqual(result["cont_raw"]["pool"], 5000)
        self.assertGreater(result["cont_raw"]["passes"], 1.9)

    def test_exact_pool_is_not_a_repeat(self):
        """恰好取完一遍（下一条还没取）不算重复。"""
        result = topup.simulate(
            asr_tokens = np.full(shape = 10, fill_value = 20),
            losses = {"cont_raw": np.full(shape = 10, fill_value = 10)},
            weights = {"cont_raw": 1.0},
            ratio = 0.5,
            seed = 0,
        )
        self.assertEqual(result["cont_raw"]["tokens"], 100)
        self.assertFalse(result["cont_raw"]["repeats"])

    def test_prompts_for_quota(self):
        self.assertEqual(topup.prompts_for_quota(quota = 10, rate = 1.0), 10)
        self.assertEqual(topup.prompts_for_quota(quota = 0, rate = 0.5), 0)
        count = topup.prompts_for_quota(quota = 100, rate = 0.7)
        self.assertGreaterEqual(count * 0.7 - 2.5 * (count * 0.7 * 0.3) ** 0.5, 100)
        smaller = count - 1
        self.assertLess(smaller * 0.7 - 2.5 * (smaller * 0.7 * 0.3) ** 0.5, 100)

    def test_parse_runs(self):
        runs = topup.parse_runs(specs = ["c-sys=cont_raw=2,free_sys_chat=1", "x=free_raw=1"])
        self.assertEqual(runs, {"c-sys": "cont_raw=2,free_sys_chat=1", "x": "free_raw=1"})

    def test_check_against_log(self):
        tokens = np.asarray([10, 20, 30, 40])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "replay_log.jsonl"
            # 日志第 s 步对应计划的第 s − 1 步；第 2 步训练时跳过了一条 3 个 token 的样本
            write_jsonl(path = path, rows = [{"step": 1, "asr_tokens": 10}, {"step": 2, "asr_tokens": 17}, {"step": 3, "asr_tokens": 30}])
            with mock.patch.object(topup, "MAX_SKIPPED_SHARE", 0.5):
                result = topup.check_against_log(tokens = tokens, log_path = path)
            self.assertIsNone(result["error"])
            self.assertEqual((result["steps"], result["over_steps"], result["over_tokens"]), (3, 1, 3))
            self.assertEqual(result["logged_total"], 57)
            # 千分之一的容许：3 步中 1 步不同就报错
            self.assertIsNotNone(topup.check_against_log(tokens = tokens, log_path = path)["error"])
            write_jsonl(path = path, rows = [{"step": 1, "asr_tokens": 11}])
            self.assertEqual(topup.check_against_log(tokens = tokens, log_path = path)["error"]["step"], 1)


def write_topup_shard(directory, fake, group, count, number = 1, start_index = 100):
    """在 FakeReplay 写好的组旁边加一个补充的 shard 与 samples-topup1.jsonl（无模板组的格式），返回各样本的 token。"""
    directory = Path(directory)
    generated, records, bodies = [], [], []
    for offset in range(count):
        body = fake.tokens(count = 30 + offset) + [ENDOFTEXT]
        pieces = [{"ids": [198]}, {"gen": "text", "length": len(body), "offset": len(generated), "keep": len(body)}]
        generated += body
        bodies.append([198] + body)
        records.append({
            "sample_id": f"{group}-train-{start_index + offset:07d}",
            "prompt_index": start_index + offset,
            "part": PART,
            "shard": number,
            "keep": True,
            "drop_reason": None,
            "pieces": pieces,
        })
    ids = np.asarray(a = generated, dtype = np.int32)
    ids.tofile(directory / "raw" / f"shard-{number:05d}.ids.i32")
    lp = -fake.rng.random(size = len(ids)).astype(np.float32)
    lp.tofile(directory / "raw" / f"shard-{number:05d}.lp.f32")
    write_jsonl(path = directory / "raw" / f"shard-{number:05d}.jsonl", rows = records)
    top_ids = np.stack([fake.rng.choice(a = 5000, size = 32, replace = False) for _ in range(len(ids))]).astype(np.int32)
    probs = fake.rng.dirichlet(alpha = np.ones(shape = 33), size = len(ids))[:, :32]
    top_ids.tofile(directory / "teacher" / f"shard-{number:05d}.top_ids.i32")
    np.log(np.sort(probs, axis = 1)[:, ::-1]).astype(np.float16).tofile(directory / "teacher" / f"shard-{number:05d}.top_lp.f16")
    np.zeros(shape = len(ids), dtype = np.float32).tofile(directory / "teacher" / f"shard-{number:05d}.lse.f32")
    (lp - 0.01).astype(np.float32).tofile(directory / "teacher" / f"shard-{number:05d}.lp.f32")
    write_jsonl(path = directory / f"samples-{PART}.jsonl", rows = records)
    write_jsonl(path = directory / "teacher" / f"progress-{PART}.jsonl", rows = [{"sample_ids": [record["sample_id"] for record in records]}])
    return bodies


class ReaderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fake = FakeReplay(root = self.root)
        self.fake.write_all(count = 5)
        self.directory = self.root / "cont_raw" / "train"
        self.bodies = write_topup_shard(directory = self.directory, fake = self.fake, group = "cont_raw", count = 3)

    def tearDown(self):
        self.tmp.cleanup()

    def test_supplement_follows_base(self):
        group = ReplayGroup(root = self.root, group = "cont_raw")
        # 原有 5 条中 1 条 keep 为假
        self.assertEqual(len(group), 4 + 3)
        self.assertEqual(group.file_counts(), {"samples.jsonl": 4, f"samples-{PART}.jsonl": 3})
        for number, body in enumerate(self.bodies):
            sample = group.sample(index = 4 + number, teacher = True, reference = True)
            self.assertEqual(sample["ids"].tolist(), body)
            self.assertEqual(sample["n_loss"], len(body) - 1)
            self.assertEqual(sample["teacher_ids"].shape, (len(body) - 1, 32))
            self.assertEqual(sample["record"]["part"], PART)
        # 原有样本照常读出
        self.assertEqual(group.sample(index = 0)["record"]["sample_id"], "cont_raw-train-0000000")

    def test_duplicate_sample_rejected(self):
        rows = read_jsonl(path = self.directory / f"samples-{PART}.jsonl")
        rows.append(dict(rows[0]))
        write_jsonl(path = self.directory / f"samples-{PART}.jsonl", rows = rows)
        with self.assertRaises(ValueError):
            ReplayGroup(root = self.root, group = "cont_raw")

    def test_sampler_sizes_checked_on_resume(self):
        groups = {"cont_raw": ReplayGroup(root = self.root, group = "cont_raw")}
        sampler = ReplaySampler(groups = groups, weights = {"cont_raw": 1.0}, ratio = 0.5, seed = 0)
        sampler.take(asr_tokens = 200)
        state = sampler.state_dict()
        self.assertEqual(state["sizes"], {"cont_raw": 7})
        same = ReplaySampler(groups = groups, weights = {"cont_raw": 1.0}, ratio = 0.5, seed = 0)
        same.load_state_dict(state = state)
        self.assertEqual(same.take(asr_tokens = 200), sampler.take(asr_tokens = 200))
        # 开始训练时没有补充的样本、续训时有了：样本顺序不同，不能接着取
        (self.directory / f"samples-{PART}.jsonl").unlink()
        smaller = {"cont_raw": ReplayGroup(root = self.root, group = "cont_raw")}
        other = ReplaySampler(groups = smaller, weights = {"cont_raw": 1.0}, ratio = 0.5, seed = 0)
        with self.assertRaises(ValueError):
            other.load_state_dict(state = state)
        # 加入样本数之前的检查点没有 sizes，照常续训
        old = {key: value for key, value in state.items() if key != "sizes"}
        other.load_state_dict(state = old)
        self.assertEqual(other.state["sizes"], {"cont_raw": 4})


# 只补 cont_raw 一组的计划（replay_topup 的 topup_groups 用）
PLAN = {"generate": {"plan": f"cont_raw:train@{PART}"}, "groups": {"cont_raw": {"deficit": 1}}}


class TopupFixture:
    """原有回放（FakeReplay）加 cont_raw 的一个补充 shard；replay_topup 的本地目录、Drive 上的暂存目录与压缩包目录都换成临时目录。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dataset = Path(self.tmp.name) / "dataset"
        self.root = self.dataset / replay_topup.REPLAY_REL
        self.fake = FakeReplay(root = self.root)
        self.fake.write_all(count = 5)
        self.directory = self.root / "cont_raw" / "train"
        write_topup_shard(directory = self.directory, fake = self.fake, group = "cont_raw", count = 3)
        write_jsonl(path = self.directory / f"prompts-{PART}.jsonl", rows = [{"prompt_index": 100, "part": PART}])
        (self.directory / "raw" / f"runs-{PART}.jsonl").write_text("{}\n")
        (self.directory / "raw" / f"inflight-{PART}.pkl").write_bytes(b"x")
        (self.directory / "raw" / "runs.jsonl").write_text("{}\n")
        self.base = {"cont_raw": {"raw_shards": [0], "teacher_shards": [0]}}
        # 本地状态与 Drive（暂存目录、压缩包目录）都放在临时目录中
        local = Path(self.tmp.name) / "local"
        stage = Path(self.tmp.name) / "drive" / f"replay-{PART}"
        self.local = mock.patch.multiple(
            replay_topup,
            DATASET = self.dataset,
            REPLAY_DIR = self.root,
            LOCAL = local,
            UPLOADS = local / "uploads",
            STAGE = stage,
            PARTS = stage / "parts",
            PUSHER = None,
            UPLOAD_NICE = 0,
        )
        self.local.start()

    def tearDown(self):
        self.local.stop()
        self.tmp.cleanup()


class PackTest(TopupFixture, unittest.TestCase):
    def test_new_files(self):
        prefix = f"{replay_topup.REPLAY_REL}/cont_raw/train/"
        text = replay_topup.new_files(dataset = self.dataset, base = self.base, groups = ["cont_raw"], part = PART, kind = "text")
        self.assertEqual(text, sorted(prefix + name for name in (
            f"prompts-{PART}.jsonl",
            f"samples-{PART}.jsonl",
            "raw/shard-00001.ids.i32",
            "raw/shard-00001.jsonl",
            "raw/shard-00001.lp.f32",
            f"raw/runs-{PART}.jsonl",
        )))
        teacher = replay_topup.new_files(dataset = self.dataset, base = self.base, groups = ["cont_raw"], part = PART, kind = "teacher")
        self.assertEqual(teacher, sorted(prefix + name for name in (
            "teacher/shard-00001.lp.f32",
            "teacher/shard-00001.lse.f32",
            "teacher/shard-00001.top_ids.i32",
            "teacher/shard-00001.top_lp.f16",
            f"teacher/progress-{PART}.jsonl",
        )))
        everything = replay_topup.new_files(dataset = self.dataset, base = self.base, groups = ["cont_raw"], part = PART, inflight = True)
        self.assertIn(prefix + f"raw/inflight-{PART}.pkl", everything)
        self.assertEqual(len(everything), len(text) + len(teacher) + 1)

    def test_drop_orphan_shards(self):
        orphan = self.directory / "raw" / "shard-00002.ids.i32"
        orphan.write_bytes(b"1234")
        removed = replay_topup.drop_orphan_shards(dataset = self.dataset, base = self.base, groups = ["cont_raw"])
        self.assertEqual(removed, [str(orphan)])
        self.assertTrue((self.directory / "raw" / "shard-00001.ids.i32").exists())
        self.assertTrue((self.directory / "raw" / "shard-00000.ids.i32").exists())

    def test_upload_candidates_wait_for_teacher(self):
        prefix = f"{replay_topup.REPLAY_REL}/cont_raw/train/"
        text = replay_topup.new_files(dataset = self.dataset, base = self.base, groups = ["cont_raw"], part = PART, kind = "text", inflight = True)
        teacher = replay_topup.new_files(dataset = self.dataset, base = self.base, groups = ["cont_raw"], part = PART, kind = "teacher")
        # finalize 之前只有样本集合与在途样本
        self.assertEqual(replay_topup.upload_candidates(base = self.base, plan = PLAN), text)
        self.assertIn(prefix + f"raw/inflight-{PART}.pkl", text)
        replay_topup.mark_done("finalize")
        self.assertEqual(sorted(replay_topup.upload_candidates(base = self.base, plan = PLAN)), sorted(text + teacher))
        # top-32 还没有算完的组不上传 teacher 文件
        write_jsonl(path = self.directory / "teacher" / f"progress-{PART}.jsonl", rows = [{"sample_ids": ["cont_raw-train-0000100"]}])
        self.assertEqual(replay_topup.upload_candidates(base = self.base, plan = PLAN), text)

    def test_reader_check(self):
        report = replay_topup.reader_check(replay_dir = self.root, runs = {"x": "cont_raw=2,free_raw=1"}, part = PART, groups = ["cont_raw"])
        self.assertEqual(report["problems"], [])
        self.assertEqual(set(report["samples"]), {"cont_raw:first", "cont_raw:last", "cont_raw:longest"})
        self.assertEqual(report["runs"]["x"]["groups"]["cont_raw"]["files"], {"samples.jsonl": 4, f"samples-{PART}.jsonl": 3})
        # top-32 的概率总和超过 1（数据坏了）时报出来
        path = self.directory / "teacher" / "shard-00001.top_lp.f16"
        np.zeros(shape = path.stat().st_size // 2, dtype = np.float16).tofile(path)
        report = replay_topup.reader_check(replay_dir = self.root, runs = {"x": "cont_raw=1"}, part = PART, groups = ["cont_raw"])
        self.assertEqual(len(report["problems"]), 3)


class TemplatesTest(TopupFixture, unittest.TestCase):
    """templates.json：Colab 上由旧的 tar 解出的版本没有带系统提示的两组，check 一步先按输入目录补上，再核对各组要用的模板 token。"""

    OLD = {
        "cont_raw": {"start_text": "文档开头", "template": None},
        "free_chat": {"start_ids": USER_START, "between_ids": CHAT_BETWEEN},
    }
    NEW = dict(OLD, free_sys_chat = {"start_ids": SYSTEM_START, "system_between_ids": SYSTEM_BETWEEN, "between_ids": CHAT_BETWEEN})

    def setUp(self):
        super().setUp()
        self.inputs = Path(self.tmp.name) / "inputs"
        self.inputs.mkdir()
        self.extra = mock.patch.object(replay_topup, "INPUTS", self.inputs)
        self.extra.start()
        self.target = self.root / "templates.json"
        self.target.write_text(json.dumps(self.OLD), encoding = "utf-8")

    def tearDown(self):
        self.extra.stop()
        super().tearDown()

    def test_template_problems(self):
        groups = ["cont_raw", "free_raw", "free_chat", "free_sys_chat", "free_sys_chat_think"]
        problems = replay_topup.template_problems(templates = self.OLD, groups = groups)
        self.assertEqual(problems, [
            "templates.json 中 free_sys_chat 缺少 ['between_ids', 'system_between_ids']",
            "templates.json 中 free_sys_chat_think 缺少 ['between_ids', 'system_between_ids']",
        ])
        self.assertEqual(replay_topup.template_problems(templates = self.NEW, groups = groups[:4]), [])

    def test_place_templates(self):
        # 输入目录中没有 templates.json：不动本地的
        self.assertFalse(replay_topup.place_templates())
        (self.inputs / "templates.json").write_text(json.dumps(self.NEW), encoding = "utf-8")
        self.assertTrue(replay_topup.place_templates())
        self.assertEqual(json.loads(self.target.read_text(encoding = "utf-8")), self.NEW)
        self.assertFalse(replay_topup.place_templates())
        # 补全后的 templates.json 一起上传
        self.assertIn(f"{replay_topup.REPLAY_REL}/templates.json", replay_topup.upload_candidates(base = self.base, plan = PLAN))
        # 本地已有的组与输入不同：停下，本地的不变
        changed = dict(self.NEW, free_chat = {"start_ids": USER_START, "between_ids": CHAT_BETWEEN[:-1]})
        (self.inputs / "templates.json").write_text(json.dumps(changed), encoding = "utf-8")
        with self.assertRaises(replay_topup.Blocked):
            replay_topup.place_templates()
        self.assertEqual(json.loads(self.target.read_text(encoding = "utf-8")), self.NEW)

    def test_check_reports_missing_templates(self):
        plan = {"generate": {"plan": f"cont_raw:train@{PART},free_sys_chat:train@{PART}"},
                "groups": {"cont_raw": {"deficit": 1}, "free_sys_chat": {"deficit": 1}}}
        base = dict(self.base, free_sys_chat = {"raw_shards": [0], "teacher_shards": [0]})
        with self.assertRaises(replay_topup.Blocked) as caught:
            replay_topup.step_check(base = base, plan = plan)
        self.assertIn("templates.json 中 free_sys_chat 缺少", str(caught.exception))
        (self.inputs / "templates.json").write_text(json.dumps(self.NEW), encoding = "utf-8")
        with self.assertRaises(replay_topup.Blocked) as caught:
            replay_topup.step_check(base = base, plan = plan)
        self.assertNotIn("templates.json", str(caught.exception))


@unittest.skipUnless(shutil.which("zstd") is not None, "需要命令行的 zstd")
class UploadFlowTest(TopupFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.prefix = f"{replay_topup.REPLAY_REL}/cont_raw/train/"
        # 后台的上传进程由测试在需要的时候直接调用 upload_main
        self.extra = mock.patch.multiple(replay_topup, start_uploader = mock.DEFAULT, clean_local = mock.DEFAULT)
        self.extra.start()

    def tearDown(self):
        self.extra.stop()
        super().tearDown()

    def topup_files(self):
        """补充生成的全部文件（含在途样本）及其 SHA-256。"""
        paths = replay_topup.new_files(dataset = self.dataset, base = self.base, groups = ["cont_raw"], part = PART, inflight = True)
        return {path: hashlib.sha256((self.dataset / path).read_bytes()).hexdigest() for path in paths}

    def drive_status(self):
        return json.loads((replay_topup.STAGE / "status.json").read_text(encoding = "utf-8"))

    def write_local_status(self, status):
        replay_topup.LOCAL.mkdir(parents = True, exist_ok = True)
        (replay_topup.LOCAL / "status.json").write_text(json.dumps(status), encoding = "utf-8")

    def test_switch_then_new_session(self):
        prefix = self.prefix
        # 旧版本的驱动程序：本地 status.json 没有 durable_done，raw shard 已经同步到 stage/
        self.write_local_status(status = {"done": ["generate", "finalize"], "phase": "teacher"})
        stage = replay_topup.STAGE / "stage"
        for name in ("raw/shard-00001.ids.i32", "raw/shard-00001.lp.f32", "raw/shard-00001.jsonl"):
            (stage / prefix / name).parent.mkdir(parents = True, exist_ok = True)
            shutil.copy2(src = self.dataset / prefix / name, dst = stage / prefix / name)
        # 旧版本的一段生成被中途停下：shard 尾部多出半条样本
        binary = self.directory / "raw" / "shard-00001.ids.i32"
        size = binary.stat().st_size
        with open(binary, "ab") as handle:
            handle.write(b"\0" * 12)
        with open(self.directory / "raw" / "shard-00001.jsonl", "a", encoding = "utf-8") as handle:
            handle.write('{"sample_id": "half')
        # 换成新版本：接着用本地的状态，修复 shard 之后把本地的文件全部登记上传
        replay_topup.restore_status()
        self.assertEqual(replay_topup.read_status()["durable_done"], ["generate", "finalize"])
        replay_topup.restore_uploads(base = self.base, plan = PLAN)
        self.assertEqual(binary.stat().st_size, size)
        candidates = replay_topup.upload_candidates(base = self.base, plan = PLAN)
        self.assertIn(prefix + "teacher/shard-00001.top_ids.i32", candidates)
        job = replay_topup.enqueue(base = self.base, plan = PLAN)
        self.assertEqual(sorted(item["path"] for item in job["files"]), sorted(candidates))
        replay_topup.start_uploader.assert_called_once()
        # 下一段开始：追加运行记录、生成完成后删掉在途样本；上传进程写的是登记时的副本
        with open(self.directory / "raw" / f"runs-{PART}.jsonl", "a", encoding = "utf-8") as handle:
            handle.write('{"run": 2}\n')
        (self.directory / "raw" / f"inflight-{PART}.pkl").unlink()
        self.assertEqual(replay_topup.upload_main(), 0)
        self.assertEqual(self.drive_status()["done"], ["generate", "finalize"])
        replay_topup.mark_done("teacher")
        second = replay_topup.enqueue(base = self.base, plan = PLAN)
        self.assertEqual([item["path"] for item in second["files"]], [prefix + f"raw/runs-{PART}.jsonl"])
        self.assertEqual(second["deleted"], [prefix + f"raw/inflight-{PART}.pkl"])
        # 还没有写到 Drive：Drive 上的 done 不含 teacher，本地的在 done_local
        replay_topup.push_status()
        self.assertEqual(self.drive_status()["done"], ["generate", "finalize"])
        self.assertIn("teacher", self.drive_status()["done_local"])
        self.assertEqual(replay_topup.upload_main(), 0)
        self.assertEqual(self.drive_status()["done"], ["generate", "finalize", "teacher"])
        final = self.topup_files()
        # 新的会话：本地盘清空，setup.sh 只解出了原有数据；stage/ 中还有旧版本留下的在途样本
        (stage / prefix / f"raw/inflight-{PART}.pkl").write_bytes(b"stale")
        for path in final:
            (self.dataset / path).unlink()
        shutil.rmtree(replay_topup.LOCAL)
        replay_topup.restore_status()
        status = replay_topup.read_status()
        self.assertEqual((status["done"], status["durable_done"]), (["generate", "finalize", "teacher"],) * 2)
        replay_topup.restore_uploads(base = self.base, plan = PLAN)
        self.assertEqual(self.topup_files(), final)
        self.assertFalse((self.directory / "raw" / f"inflight-{PART}.pkl").exists())
        self.assertIsNone(replay_topup.enqueue(base = self.base, plan = PLAN))

    def test_stage_only_files_are_uploaded(self):
        # 新的会话，Drive 上只有旧版本的 stage/：取回后全部登记上传
        stage = replay_topup.STAGE / "stage"
        final = self.topup_files()
        for path in final:
            (stage / path).parent.mkdir(parents = True, exist_ok = True)
            shutil.move(src = self.dataset / path, dst = stage / path)
        (replay_topup.STAGE / "status.json").write_text(json.dumps({"done": ["generate"], "phase": "finalize"}), encoding = "utf-8")
        replay_topup.restore_status()
        replay_topup.restore_uploads(base = self.base, plan = PLAN)
        self.assertEqual(self.topup_files(), final)
        job = replay_topup.enqueue(base = self.base, plan = PLAN)
        self.assertEqual(sorted(item["path"] for item in job["files"]), sorted(replay_topup.upload_candidates(base = self.base, plan = PLAN)))
        self.assertEqual(job["done"], ["generate"])

    def test_finish_hands_off_upload(self):
        self.write_local_status(status = {"done": ["generate", "finalize", "teacher", "reader"]})
        replay_topup.restore_status()
        replay_topup.restore_uploads(base = self.base, plan = PLAN)
        self.assertFalse(replay_topup.upload_complete())
        # 上传进程在登记时当场运行（代替后台进程）
        replay_topup.start_uploader.side_effect = replay_topup.upload_main
        self.assertEqual(replay_topup.finish(base = self.base, plan = PLAN), 0)
        replay_topup.clean_local.assert_called_once()
        self.assertTrue(replay_topup.upload_complete())
        self.assertEqual(replay_topup.read_status()["phase"], "done")
        self.assertEqual(self.drive_status()["phase"], "done")
        manifest = json.loads((replay_topup.PARTS / "manifest.json").read_text(encoding = "utf-8"))
        self.assertTrue(manifest["complete"])
        self.assertEqual(manifest["done"], ["generate", "finalize", "teacher", "reader"])

    def test_text_only_wait(self):
        replay_topup.restore_status()
        replay_topup.restore_uploads(base = self.base, plan = PLAN)
        replay_topup.mark_done("finalize")
        replay_topup.enqueue(base = self.base, plan = PLAN)
        self.assertEqual(len(replay_topup.pending_uploads(text_only = True)), 1)
        self.assertEqual(replay_topup.upload_main(), 0)
        # 只有 top-32 的文件变了：收尾时不等这个任务
        with open(self.directory / "teacher" / f"verify-{PART}.jsonl", "a", encoding = "utf-8") as handle:
            handle.write("{}\n")
        job = replay_topup.enqueue(base = self.base, plan = PLAN)
        self.assertEqual([item["path"] for item in job["files"]], [self.prefix + f"teacher/verify-{PART}.jsonl"])
        self.assertEqual(replay_topup.pending_uploads(text_only = True), [])
        self.assertEqual(len(replay_topup.pending_uploads()), 1)
        self.assertTrue(replay_topup.wait_uploads(text_only = True, minutes = 0))

def fake_args(replay_dir, prior_mean):
    return argparse.Namespace(
        replay_dir = str(replay_dir),
        count_closed_think = True,
        topk = 0,
        prior_mean = prior_mean,
        max_inflight = "0",
        max_num_seqs = 4,
        max_new_tokens = 16384,
        no_filter = False,
        drop_loops = True,
        check_every = 256,
        loop_margin = 1024,
        log_every = 600,
        seed = 0,
        model = "fake",
    )


@unittest.skipUnless(HAS_MODEL, "需要模型目录中的分词器文件")
class DryRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        cls.tmp = tempfile.TemporaryDirectory()
        cls.model_dir = copy_tokenizer(target = Path(cls.tmp.name) / "model")
        cls.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path = str(cls.model_dir))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def encode(self, text):
        return self.tokenizer(text, add_special_tokens = False)["input_ids"]

    def generator(self, replay_dir, engine, prior_mean):
        from pipeline.replay.generate import Generator

        generator = Generator.__new__(Generator)
        generator.args = fake_args(replay_dir = replay_dir, prior_mean = prior_mean)
        generator.SamplingParams = dict
        generator.delta = None
        generator.engine = engine
        generator.stop_ids = [IM_END, ENDOFTEXT]
        generator.im_end = IM_END
        generator.think_end = 248069
        generator.load_seconds = 0.0
        return generator

    def test_cont_raw_topup(self):
        from pipeline.replay.finalize import finalize_split
        from pipeline.replay.teacher import kept_records

        langs = ["zh", "en", "ja", "de"]
        texts = [f"文档 {number} 的开头。" if langs[number % 4] == "zh" else f"Document number {number} begins here." for number in range(8)]
        with tempfile.TemporaryDirectory() as tmp:
            replay_dir = Path(tmp) / "replay"
            split_dir = replay_dir / "cont_raw" / "train"
            rows = [
                {
                    "prompt_ids": self.encode(text = text),
                    "prefix_id": f"p{number}",
                    "lang": langs[number % 4],
                    "source": "test",
                    "source_license": "test",
                    "source_ref": str(number),
                    "doc_id": f"d{number}",
                    "prefix_text": text,
                    "prefix_tokens": len(self.encode(text = text)),
                    "target_tokens": 64,
                    "prompt_index": number,
                }
                for number, text in enumerate(texts)
            ]
            write_jsonl(path = split_dir / "prompts.jsonl", rows = rows)
            body = self.encode(text = " ".join(f"word{number}" for number in range(40)))
            loop = self.encode(text = " ".join(f"w{number}" for number in range(12))) * 12

            def script(request_id, prompt_ids):
                index = int(request_id.split("-")[0])
                if index in (1, 5):
                    return loop + [ENDOFTEXT], "stop"
                return body[: 50 + index] + [ENDOFTEXT], "stop"

            # 原有数据：只生成了提示清单的前几条（与正式数据一样，目标达到后停止）
            engine = FakeEngine(script = script)
            self.assertTrue(self.generator(replay_dir = replay_dir, engine = engine, prior_mean = "50").run_split(
                group = "cont_raw", split = "train", target = 150, deadline = time.time() + 600,
            ))
            base_indices = sorted({int(name.split("-")[0]) for name in engine.prompts})
            self.assertEqual(base_indices, [0, 1, 2, 3])
            finalize_split(replay_dir = replay_dir, group = "cont_raw", split = "train", model_dir = str(self.model_dir), jobs = 1, drop_loops = True)
            before = file_hashes(directory = split_dir)

            # 补充提示：原清单中没有生成过的行，编号不变，加上 part
            topup_rows = topup.topup_prompt_rows(replay_dir = replay_dir, group = "cont_raw", plan = None, tokenizer = self.tokenizer)
            self.assertEqual([row["prompt_index"] for row in topup_rows], [4, 5, 6, 7])
            self.assertTrue(all(row["part"] == PART for row in topup_rows))
            write_jsonl(path = split_dir / f"prompts-{PART}.jsonl", rows = topup_rows)

            engine = FakeEngine(script = script)
            self.assertTrue(self.generator(replay_dir = replay_dir, engine = engine, prior_mean = "50").run_split(
                group = "cont_raw", split = "train", target = 10**9, deadline = time.time() + 600, part = PART,
            ))
            self.assertEqual(sorted({int(name.split("-")[0]) for name in engine.prompts}), [4, 5, 6, 7])
            self.assertEqual(engine.prompts["4-1"], rows[4]["prompt_ids"])
            new_index = read_jsonl(path = split_dir / "raw" / "shard-00001.jsonl")
            self.assertEqual(sorted(record["prompt_index"] for record in new_index), [4, 5, 6, 7])
            self.assertTrue(all(record["part"] == PART for record in new_index))
            self.assertTrue((split_dir / "raw" / f"runs-{PART}.jsonl").exists())

            finalize_split(
                replay_dir = replay_dir,
                group = "cont_raw",
                split = "train",
                model_dir = str(self.model_dir),
                jobs = 1,
                drop_loops = True,
                part = PART,
            )
            topup_samples = read_jsonl(path = split_dir / f"samples-{PART}.jsonl")
            self.assertEqual([row["prompt_index"] for row in topup_samples], [4, 5, 6, 7])
            self.assertEqual({row["prompt_index"]: row["drop_reason"] for row in topup_samples if not row["keep"]}, {5: "loop"})
            self.assertEqual(topup_samples[0]["prefix_text"], texts[4])
            # 原有文件逐字节不变
            after = file_hashes(directory = split_dir)
            self.assertEqual({name: after[name] for name in before}, before)
            # 不给 --part 时补充的样本不进入 samples.jsonl：重新整理的结果与原来相同
            finalize_split(replay_dir = replay_dir, group = "cont_raw", split = "train", model_dir = str(self.model_dir), jobs = 1, drop_loops = True)
            self.assertEqual(file_hashes(directory = split_dir)["samples.jsonl"], before["samples.jsonl"])
            self.assertEqual(sorted(record["prompt_index"] for record in kept_records(split_dir = split_dir, part = PART)), [4, 6, 7])
            self.assertEqual(sorted(record["prompt_index"] for record in kept_records(split_dir = split_dir)), [0, 2, 3])
            group = ReplayGroup(root = replay_dir, group = "cont_raw")
            self.assertEqual(group.file_counts(), {"samples.jsonl": 3, f"samples-{PART}.jsonl": 3})
            sample = group.sample(index = 3)
            self.assertEqual(sample["ids"].tolist(), rows[4]["prompt_ids"] + body[:54] + [ENDOFTEXT])
            # 同一个部分不能再写一次提示
            with self.assertRaises(SystemExit):
                topup.topup_prompt_rows(replay_dir = replay_dir, group = "cont_raw", plan = None, tokenizer = self.tokenizer)

    def test_system_topup_prompts(self):
        from pipeline.replay.prompts import main as prompts_main

        with tempfile.TemporaryDirectory() as tmp:
            replay_dir = Path(tmp) / "replay"
            argv = ["prompts", "--model", str(self.model_dir), "--replay-dir", str(replay_dir), "--groups", "free_sys_chat",
                    "--meta-per-lang", "eval=1,train=2"]
            with mock.patch.object(sys, "argv", argv):
                prompts_main()
            existing = read_jsonl(path = replay_dir / "free_sys_chat" / "train" / "prompts.jsonl")
            self.assertEqual(len(existing), 36)
            per_lang = {"zh": 3, "en": 1, "tr": 5}
            plan = {"groups": {"free_sys_chat": {"prompts_per_lang": per_lang}}}
            rows = topup.topup_prompt_rows(replay_dir = replay_dir, group = "free_sys_chat", plan = plan, tokenizer = self.tokenizer)
            self.assertEqual([row["prompt_index"] for row in rows], list(range(36, 45)))
            self.assertEqual({lang: sum(row["meta_lang"] == lang for row in rows) for lang in per_lang}, per_lang)
            self.assertTrue(all(row["part"] == PART and row["prompt_ids"] == existing[0]["prompt_ids"] for row in rows))
            # 元指令的渲染与原清单相同（同样的元指令得到同样的 token）
            known = {row["meta_text"]: row["meta_ids"] for row in existing}
            for row in rows:
                if row["meta_text"] in known:
                    self.assertEqual(row["meta_ids"], known[row["meta_text"]])
                self.assertEqual(row["meta_version"], existing[0]["meta_version"])


if __name__ == "__main__":
    unittest.main()
