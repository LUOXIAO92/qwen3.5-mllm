"""回放数据的补充生成（#71 topup1：pipeline/replay/topup.py、store.py「补充生成」、pipeline/colab/replay_topup.py）的单元测试：

    python -m unittest pipeline.replay.tests.test_topup

只在 CPU 上运行：

- StoreTest：part_file、index_files、supplement_parts、load_prompts（补充清单中同编号的行优先）、in_part。
- PlanTest：simulate 按每步的 ASR token 数用训练的抽样器取样，各组取走的 token 按权重分配，样本池不够时标出重复；
  prompts_for_quota；check_against_log 容许训练时跳过的样本，发现日志比算出的多时报错。
- ReaderTest：训练的读取程序把 samples-topup1.jsonl 接在 samples.jsonl 后面，补充的样本能读出 token 与 top-32；同一个
  sample_id 出现两次时报错；抽样器的状态记下各组样本数，续训时样本数变了就报错（没有样本数的旧状态照常续训）。
- PackTest：new_files 只列出补充的文件，drop_orphan_shards 删掉没有索引的 shard 数据，pack_tar 的成员与本地文件相同；
  reader_check 在补充的样本上通过，top-32 有问题时报出来。
- DryRunTest（需要模型目录中的分词器文件）：用假的 vLLM 引擎走一遍补充生成：原有提示生成前几条、finalize 写出 samples.jsonl；
  topup 的提示取原清单中没有生成过的行加上 part（cont_raw），带系统提示的组按元指令新抽、编号接在原清单之后；generate @topup1
  只投放这些提示，新的样本写进新的 shard，运行记录写到 runs-topup1.jsonl；finalize --part 写出 samples-topup1.jsonl；原有文件
  逐字节不变；不给 --part 的 finalize 写出的 samples.jsonl 与原来相同（不含补充的样本）；teacher.kept_records 按部分取样本。
"""

import argparse
import hashlib
import json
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
from pipeline.replay.tests.test_system_prompts import ENDOFTEXT, HAS_MODEL, IM_END, FakeEngine, copy_tokenizer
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


class PackTest(unittest.TestCase):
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
        self.local = mock.patch.object(replay_topup, "LOCAL", Path(self.tmp.name) / "local")
        self.local.start()

    def tearDown(self):
        self.local.stop()
        self.tmp.cleanup()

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

    def test_pack_tar(self):
        files = replay_topup.new_files(dataset = self.dataset, base = self.base, groups = ["cont_raw"], part = PART, kind = "teacher")
        upload = Path(self.tmp.name) / "upload"
        size = replay_topup.pack_tar(files = files, name = "t.tar", dataset = self.dataset, upload = upload)
        self.assertEqual(size, (upload / "t.tar").stat().st_size)
        self.assertFalse((upload / "t.tar.tmp").exists())
        with tarfile.open(upload / "t.tar") as handle:
            self.assertEqual(sorted(member.name for member in handle.getmembers()), files)
        # 解到别处与原文件逐字节相同
        target = Path(self.tmp.name) / "extract"
        with tarfile.open(upload / "t.tar") as handle:
            handle.extractall(path = target, filter = "data")
        for name in files:
            self.assertEqual((target / name).read_bytes(), (self.dataset / name).read_bytes())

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
