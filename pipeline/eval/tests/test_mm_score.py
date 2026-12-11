"""多模态评测（任务 #72）的打分规则与评测集定义的单元测试：python -m unittest pipeline.eval.tests.test_mm_score

只在 CPU 上运行，不读评测集文件：

- ScoreTest：各评测集的答案抽取与判定（MMMU 选择题与开放题、can_infer、OCRBench、MathVista、Video-MME、MMAU / MMAR 的
  string_match、MMSU 的两种分母、VoiceBench 模板、Belebele、Daily-Omni、WorldSense）。
- BenchTest：提示的写法（音频、图片、视频、音视频各部分的顺序）、MMBench v1.1 的 CircularEval 展开与汇总、Belebele 按语言
  平均、OCRBench 的 /10 尺度、Video-MME 的两种分母。
- RerunTest：--rerun-capped 找写到上限的记录、并回、另存原结果、summary 的 rerun 字段、官方上限时不补跑、汇总表的说明。
- MMMUFinalTest：MMMU 的「结尾答案优先」准确率。
- PrepareTest：MMBench v1.1 的 TSV（轮换版本按 index % 1,000,000 归到原题、image 为 index 时取原题的图片、只把空字符串
  当作缺失的选项、md5 核对）。
- LocalTest：每类评测的多模态数量上限、请求种子与题目顺序无关、首步 logits 的比较、汇总表与模型卡列、模型标签的检查点路径、
  准备状态的判断与演习计划的顺序（评测集在外层）、
  vLLM 插件的入口点文件与容器的 PYTHONPATH。
"""

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from pipeline.eval import mm_bench, mm_local, mm_prepare, mm_score, mm_vllm


class ScoreTest(unittest.TestCase):
    def test_mmmu_multi_choice(self):
        choices = ["A", "B", "C", "D"]
        index2ans = {"A": "cat", "B": "dog", "C": "bird", "D": "fish"}
        pred, fallback = mm_score.mmmu_parse_multi_choice(response = "The answer is (B).", all_choices = choices, index2ans = index2ans, key = "q1")
        self.assertEqual(pred, "B")
        self.assertFalse(fallback)
        pred, fallback = mm_score.mmmu_parse_multi_choice(response = "I think it is a dog here", all_choices = choices, index2ans = index2ans, key = "q1")
        self.assertEqual(pred, "B")
        first, fallback = mm_score.mmmu_parse_multi_choice(response = "no idea", all_choices = choices, index2ans = index2ans, key = "q7")
        second, _ = mm_score.mmmu_parse_multi_choice(response = "no idea", all_choices = choices, index2ans = index2ans, key = "q7")
        self.assertTrue(fallback)
        self.assertEqual(first, second)

    def test_mmmu_open(self):
        preds = mm_score.mmmu_parse_open_response(response = "The value is 3.5 meters.")
        self.assertTrue(mm_score.mmmu_eval_open(gold = mm_score.mmmu_gold(answer = "3.5"), pred_list = preds))
        self.assertFalse(mm_score.mmmu_eval_open(gold = mm_score.mmmu_gold(answer = "4"), pred_list = preds))
        self.assertEqual(mm_score.mmmu_gold(answer = "['1', '2']"), ["1", "2"])

    def test_can_infer(self):
        choices = {"A": "red", "B": "blue", "C": "green"}
        self.assertEqual(mm_score.can_infer(answer = "B", choices = choices), "B")
        self.assertEqual(mm_score.can_infer(answer = "The answer is green", choices = choices), "C")
        self.assertFalse(mm_score.can_infer(answer = "A or B", choices = choices))

    def test_ocrbench(self):
        self.assertTrue(mm_score.ocrbench_correct(prediction = "It says CENTRE here", answers = ["centre"], dataset = "IIIT5K"))
        self.assertFalse(mm_score.ocrbench_correct(prediction = "center", answers = ["centre"], dataset = "IIIT5K"))
        self.assertTrue(mm_score.ocrbench_correct(prediction = "x ^ 2", answers = ["x^2"], dataset = "HME100k"))
        self.assertFalse(mm_score.ocrbench_correct(prediction = "X^2", answers = ["x^2"], dataset = "HME100k"))

    def test_mathvista(self):
        extraction, rule = mm_score.mathvista_extract(response = "So the answer is 12.", question_type = "free_form", answer_type = "integer", choices = None)
        value = mm_score.mathvista_normalize(extraction = extraction, choices = None, question_type = "free_form", answer_type = "integer", precision = None)
        self.assertEqual(value, "12")
        extraction, _ = mm_score.mathvista_extract(response = "Answer: (B)", question_type = "multi_choice", answer_type = "text", choices = ["3", "5"])
        value = mm_score.mathvista_normalize(extraction = extraction, choices = ["3", "5"], question_type = "multi_choice", answer_type = "text", precision = None)
        self.assertEqual(value, "5")

    def test_videomme(self):
        options = mm_score.option_dict(choices = ["A. a dog", "B. a cat", "C. a bird", "D. a fish"])
        self.assertEqual(options["B"], "a cat")
        self.assertEqual(mm_score.videomme_answer(text = "B", options = options)[0], "B")
        self.assertEqual(mm_score.videomme_answer(text = "The best answer is (C)", options = options)[0], "C")
        answer, finished = mm_score.strip_think(text = "<think>hmm</think>\n\nD")
        self.assertEqual((answer, finished), ("D", True))
        self.assertFalse(mm_score.strip_think(text = "still thinking")[1])

    def test_string_match(self):
        choices = ["Man", "Woman", "Child", "Robot"]
        self.assertTrue(mm_score.string_match(answer = "Man", prediction = mm_score.letter_to_choice(response = "A", choices = choices), choices = choices))
        self.assertFalse(mm_score.string_match(answer = "Man", prediction = "Man or Woman", choices = choices))
        self.assertEqual(mm_score.letter_to_choice(response = "(B) Woman", choices = choices), "Woman")

    def test_mmsu(self):
        self.assertEqual(mm_score.mmsu_predict(response = "C"), ("C", True))
        self.assertEqual(mm_score.mmsu_predict(response = "The answer is B."), ("B", True))
        # 官方规则只看第一个字符：以 "Answer" 开头的回答取到 A
        self.assertEqual(mm_score.mmsu_predict(response = "Answer: B."), ("A", True))
        self.assertEqual(mm_score.mmsu_predict(response = "I am not sure"), (None, False))

    def test_voicebench(self):
        self.assertEqual(mm_score.voicebench_mcq_extract(response = "The answer is B."), "B")
        self.assertEqual(mm_score.voicebench_mcq_extract(response = "c"), "C")
        self.assertIsNone(mm_score.voicebench_mcq_extract(response = "no idea"))
        self.assertEqual(mm_score.seeded_choice(options = ["A", "B", "C", "D"], key = "x"), mm_score.seeded_choice(options = ["A", "B", "C", "D"], key = "x"))

    def test_letters(self):
        self.assertEqual(mm_score.belebele_letter(response = "(C)"), "C")
        self.assertEqual(mm_score.belebele_letter(response = "B is right"), "B")
        self.assertEqual(mm_score.dailyomni_letter(text = "The answer is D"), "D")
        self.assertIsNone(mm_score.dailyomni_letter(text = "none"))
        self.assertEqual(mm_score.worldsense_extract_characters_regex(s = "The best answer is B"), "B")


def image_item(item_id = "1", **q):
    return {"id": item_id, "media": {"images": [{"path": "/x.png", "height": 32, "width": 32, "tokens": 1}]}, "q": q, "answer": "A", "meta": {}}


class FinalAnswerTest(unittest.TestCase):
    """回答结尾明确给出的选项字母：推理中带括号的字母不影响结尾的答案。"""

    def test_final_answer_letter(self):
        choices = ["A", "B", "C", "D"]
        self.assertEqual(mm_score.final_answer_letter(response = "Option (A) is wrong, so the answer is **B**.", all_choices = choices), "B")
        self.assertEqual(mm_score.final_answer_letter(response = "...\n\\boxed{C}", all_choices = choices), "C")
        self.assertEqual(mm_score.final_answer_letter(response = "(A) and (D) differ\n\n**Answer: D. 12 m**", all_choices = choices), "D")
        self.assertEqual(mm_score.final_answer_letter(response = "long reasoning\n\nB", all_choices = choices), "B")
        self.assertIsNone(mm_score.final_answer_letter(response = "the answer depends on many things", all_choices = choices))
        self.assertIsNone(mm_score.final_answer_letter(response = "Answer: E", all_choices = choices))
        # 官方规则在这里会取推理中带括号的 (A)
        response = "Compare (A) with the figure ... therefore\n\nAnswer: B"
        official, _ = mm_score.mmmu_parse_multi_choice(response = response, all_choices = choices, index2ans = dict(zip(choices, ["1", "2", "3", "4"])), key = "x")
        self.assertEqual(official, "A")
        self.assertEqual(mm_score.final_answer_letter(response = response, all_choices = choices), "B")


class BenchTest(unittest.TestCase):
    def test_mmbench_circular(self):
        bench = mm_bench.BENCHES["mmbench"]
        self.assertEqual(mm_bench.prep_name(bench = "mmbench"), "mmbench_v11")
        circular = [
            {"index": "7", "question": "Which?", "hint": None, "options": {"A": "x", "B": "y", "C": "z"}, "answer": "B"},
            {"index": "1000007", "question": "Which?", "hint": None, "options": {"A": "y", "B": "z", "C": "x"}, "answer": "A"},
            {"index": "2000007", "question": "Which?", "hint": "H", "options": {"A": "z", "B": "x", "C": "y"}, "answer": "C"},
        ]
        item = image_item(item_id = "7", question = "Which?", circular = circular)
        item["answer"] = "B"
        requests = bench.requests(items = [item])
        self.assertEqual(len(requests), 3)
        self.assertEqual([request["options"][request["gold"]] for request in requests], ["y", "y", "y"])
        text = requests[1]["content"][-1]["text"]
        self.assertTrue(text.startswith("Question: Which?\nOptions:\nA. y\nB. z\nC. x\n"))
        self.assertTrue(text.endswith("Answer with the option letter only."))
        self.assertTrue(requests[2]["content"][-1]["text"].startswith("Hint: H\nQuestion: Which?\n"))
        records = []
        for request, reply in zip(requests, ["B", request_letter(requests[1]), "A"]):
            record = mm_bench.record_of(bench = bench, request = request, text = reply, raw = reply)
            records.append(record)
        summary = bench.summarize(records = records)
        self.assertEqual(summary["n"], 1)
        self.assertEqual(summary["score"], 0.0)
        self.assertEqual(summary["vanilla_acc"], 100.0)
        self.assertIn("v1.1", summary["version"])

    def test_ocrbench_scale(self):
        bench = mm_bench.BENCHES["ocrbench"]
        records = [{"correct": index < 850, "meta": {"question_type": "t"}} for index in range(1000)]
        self.assertEqual(bench.summarize(records = records)["score"], 85.0)

    def test_content_order(self):
        audio = {"id": "a", "media": {"audio": {"path": "/a.flac", "duration": 1.0}}, "q": {"question": "Q", "choices": ["(A) x", "(B) y"]}, "answer": "(A) x", "meta": {}}
        content = mm_bench.BENCHES["mmau"].content(item = audio)
        self.assertEqual([part["type"] for part in content], ["audio", "text"])
        self.assertEqual(content[1]["text"], "Q\nA. x\nB. y\nAnswer with the option's letter from the given choices directly.")
        belebele = {"id": "b", "media": {"audio": {"path": "/b.flac", "duration": 1.0}}, "q": {"question": "Q", "choices": ["1", "2", "3", "4"]}, "answer": "2", "meta": {"lang": "en"}}
        content = mm_bench.BENCHES["belebele"].content(item = belebele)
        self.assertEqual([part["type"] for part in content], ["text", "audio", "text"])
        av = {
            "id": "c",
            "media": {"av": "/v.mkv", "av_prep": {"frames": "f", "audio": "a", "meta": "m"}, "av_tokens": 100},
            "q": {"question": "Q", "choices": ["A. x", "B. y"]},
            "answer": "A",
            "meta": {},
        }
        part = mm_bench.BENCHES["worldsense"].content(item = av)[0]
        self.assertEqual((part["type"], part["path"], part["tokens"]), ("av", "/v.mkv", 100))

    def test_belebele_mean(self):
        bench = mm_bench.BENCHES["belebele"]
        records = [
            {"correct": True, "meta": {"lang": "en"}},
            {"correct": False, "meta": {"lang": "en"}},
            {"correct": True, "meta": {"lang": "ja"}},
        ]
        summary = bench.summarize(records = records)
        self.assertEqual(summary["score"], 75.0)
        self.assertAlmostEqual(summary["pooled_acc"], 66.67)

    def test_videomme_denominators(self):
        bench = mm_bench.BENCHES["videomme"]
        item = {"id": "v", "media": {"video": {"frames": "f", "meta": {}}}, "q": {"question": "Q", "options": ["A. a", "B. b", "C. c", "D. d"]}, "answer": "B", "meta": {"duration": "short"}}
        request = bench.requests(items = [item])[0]
        records = [
            mm_bench.record_of(bench = bench, request = request, text = "<think>x</think>B", raw = ""),
            mm_bench.record_of(bench = bench, request = request, text = "<think>never finished", raw = ""),
        ]
        summary = bench.summarize(records = records)
        self.assertEqual(summary["score"], 50.0)
        self.assertEqual(summary["official_answered_acc"], 100.0)
        self.assertEqual(summary["unfinished_thinking"], 1)


def request_letter(request):
    return request["gold"]


def png_base64() -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new(mode = "RGB", size = (40, 30), color = (200, 10, 10)).save(fp = buffer, format = "PNG")
    return base64.b64encode(s = buffer.getvalue()).decode()


class PrepareTest(unittest.TestCase):
    def test_mmbench_tsv(self):
        header = ["index", "question", "hint", "A", "B", "C", "D", "answer", "category", "image", "l2-category", "split"]
        rows = [
            ["1000003", "Q?", "", "None", "x", "", "", "A", "cat", "3", "l2", "dev"],
            ["3", "Q?", "", "x", "None", "", "", "B", "cat", png_base64(), "l2", "dev"],
            ["4", "R?", "a hint", "p", "q", "r", "s", "D", "cat", png_base64(), "l2", "dev"],
        ]
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            source = root / "src"
            source.mkdir()
            tsv = source / mm_prepare.MMBENCH_TSV
            tsv.write_text("\n".join("\t".join(row) for row in [header] + rows) + "\n", encoding = "utf-8")
            with self.assertRaises(ValueError):
                mm_prepare.prepare_mmbench(source = source, out_dir = root / "out")
            import hashlib

            digest = hashlib.md5(data = tsv.read_bytes(), usedforsecurity = False).hexdigest()
            with mock.patch.object(target = mm_prepare, attribute = "MMBENCH_MD5", new = digest):
                items = mm_prepare.prepare_mmbench(source = source, out_dir = root / "out")
            self.assertEqual([item["id"] for item in items], ["3", "4"])
            first = items[0]
            self.assertEqual([variant["index"] for variant in first["q"]["circular"]], ["3", "1000003"])
            self.assertEqual(first["q"]["circular"][0]["options"], {"A": "x", "B": "None"})
            self.assertEqual(first["q"]["circular"][1]["answer"], "A")
            self.assertIsNone(first["q"]["circular"][0]["hint"])
            self.assertEqual(items[1]["q"]["circular"][0]["hint"], "a hint")
            self.assertEqual(first["meta"], {"category": "cat", "l2_category": "l2", "versions": 2})
            self.assertTrue(Path(first["media"]["images"][0]["path"]).exists())


class LocalTest(unittest.TestCase):
    def test_limits(self):
        self.assertEqual(mm_local.mm_limits(bench = mm_bench.BENCHES["mmmu"])["image"], 7)
        self.assertEqual(mm_local.mm_limits(bench = mm_bench.BENCHES["mmau"]), {"image": 0, "video": 0, "audio": 1, "av": 0})
        self.assertEqual(mm_local.mm_limits(bench = mm_bench.BENCHES["dailyomni"]), {"image": 0, "video": 1, "audio": 0, "av": 1})

    def test_seed(self):
        self.assertEqual(mm_local.request_seed(rid = "q1"), mm_local.request_seed(rid = "q1"))
        self.assertNotEqual(mm_local.request_seed(rid = "q1"), mm_local.request_seed(rid = "q2"))

    def test_compare_logits(self):
        a = [[1, 5.0], [2, 4.0], [3, 1.0]]
        b = [[2, 4.1], [1, 5.05], [3, 0.9]]
        result = mm_local.compare_logits(a = a, b = b)
        self.assertTrue(result["top1_same"])
        self.assertTrue(result["top5_same_set"])
        self.assertAlmostEqual(result["max_abs_diff"], 0.1, places = 4)
        self.assertEqual(mm_local.vllm_first_logits(row = {"logprobs": [[[1, 5.0], [2, 4.0]]]}), [[1, 5.0], [2, 4.0]])
        self.assertIsNone(mm_local.vllm_first_logits(row = {}))

    def test_summary_table(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            (out / "ref" / "mmmu").mkdir(parents = True)
            (out / "ref" / "mmmu" / "summary.json").write_text(json.dumps({"score": 60.1}))
            table, data = mm_local.summary_table(out_root = out, labels = ["ref", "run@1"], benches = ["mmmu", "mmau"])
            self.assertIn("| mmmu | acc（validation） | 60.1 | — | 64.2 / 64.2 |", table)
            self.assertIn("| mmau | acc（string_match） | — | — |  |", table)
            self.assertEqual(data, {"mmmu": {"ref": 60.1}})

    def test_resolve_model(self):
        args = SimpleNamespace(tmp_root = Path("/t"), ref_projector = Path("/p.safetensors"), runs_root = Path("/runs"))
        ref = mm_local.resolve_model(label = "ref", args = args)
        self.assertIsNone(ref["language_model"])
        run = mm_local.resolve_model(label = "c-frmix-kl32tail-lr1e-6-full@317483", args = args)
        self.assertEqual(run["language_model"], Path("/runs/v2b-2b-cpt77-c-frmix-kl32tail-lr1e-6-full/checkpoint-0317483/language_model.safetensors"))
        self.assertEqual(run["export"], Path("/t/vllm-full/c-frmix-kl32tail-lr1e-6-full-317483"))
        with self.assertRaises(ValueError):
            mm_local.resolve_model(label = "bad", args = args)

    def test_plan_and_prepared(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            args = SimpleNamespace(out_root = root / "out", prep_root = root / "prep")
            (root / "prep" / "mmau").mkdir(parents = True)
            (root / "prep" / "mmau" / mm_prepare.DONE).write_text(json.dumps({"limit": 12}))
            (root / "prep" / "mmau" / "items.jsonl").write_text("")
            self.assertTrue(mm_local.prepared(args = args, prep = "mmau", limit = 10))
            self.assertFalse(mm_local.prepared(args = args, prep = "mmau", limit = None))
            self.assertFalse(mm_local.prepared(args = args, prep = "mmar", limit = None))
            (root / "out" / "ref" / "mmau").mkdir(parents = True)
            (root / "out" / "ref" / "mmau" / "summary.json").write_text("{}")
            text = mm_local.plan_text(args = args, labels = ["ref", "run@1"], benches = ["mmau", "mmar"])
            rows = [line.split() for line in text.splitlines()[1:5]]
            self.assertEqual([(row[0], row[1]) for row in rows], [("ref", "mmau"), ("run@1", "mmau"), ("ref", "mmar"), ("run@1", "mmar")])
            self.assertIn("已完成", text.splitlines()[1])
            self.assertIn("只准备了前 12 题", text)
            args.skip_prepare = False
            running = SimpleNamespace(poll = lambda: None)
            name = mm_local.next_bench(args = args, pending = ["videomme", "mmau"], limit = 10, process = running, log = print)
            self.assertEqual(name, "mmau")
            finished = SimpleNamespace(poll = lambda: 0)
            name = mm_local.next_bench(args = args, pending = ["videomme", "mmar"], limit = None, process = finished, log = print)
            self.assertEqual(name, "videomme")

    def test_plugin_dist(self):
        with tempfile.TemporaryDirectory() as root:
            plugin = mm_vllm.write_plugin_dist(job_dir = Path(root))
            entry = (plugin / f"{mm_vllm.PLUGIN_NAME}-0.1.dist-info" / "entry_points.txt").read_text()
            self.assertIn("[vllm.general_plugins]", entry)
            self.assertIn("pipeline.eval.vllm_mllm:register", entry)
            command = mm_vllm.docker_command(
                image = "img",
                model_path = Path(root),
                job_dir = Path(root),
                home = Path(root),
                name = "vllm-t72-x",
                library_path = "",
                mounts = [],
            )
            env = [value for value in command if value.startswith("PYTHONPATH=")][0]
            self.assertIn(str(Path(root).resolve() / "plugin"), env)


class FakeLock:
    def __init__(self, **_):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def audio_item(item_id: str) -> dict:
    return {
        "id": item_id,
        "media": {"audio": {"path": f"/{item_id}.flac", "duration": 1.0}},
        "q": {"question": "Who speaks?", "choices": ["(A) Man", "(B) Woman"]},
        "answer": "(A) Man",
        "meta": {"task": "t", "category": "c"},
    }


class RerunTest(unittest.TestCase):
    """mm_local --rerun-capped：找写到上限的记录、补跑（vLLM 用假的代替）、并回、另存原结果、summary 的 rerun 字段。"""

    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        root = Path(self.root.name)
        prep = root / "prep" / "mmau"
        prep.mkdir(parents = True)
        (prep / "items.jsonl").write_text("".join(json.dumps(audio_item(item_id = name)) + "\n" for name in ("q1", "q2", "q3")))
        (prep / mm_prepare.DONE).write_text("{}")
        self.out = root / "out" / "ref" / "mmau"
        self.out.mkdir(parents = True)
        records = [
            {"rid": "q1", "response": "A", "new_tokens": 1, "finish_reason": "stop"},
            {"rid": "q2", "response": "Let me think " * 50, "new_tokens": 256, "finish_reason": "length"},
            {"rid": "q3", "response": "B", "new_tokens": 1, "finish_reason": "stop"},
        ]
        (self.out / "predictions.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
        self.old_summary = {"bench": "mmau", "model": "ref", "score": 33.33, "n": 3, "max_tokens": 256, "limit": None, "capped": 1}
        (self.out / "summary.json").write_text(json.dumps(self.old_summary))
        (self.out / "summary.md").write_text("old")
        self.args = SimpleNamespace(
            out_root = root / "out",
            prep_root = root / "prep",
            job_root = root / "jobs",
            gpu_lock = root / "gpu.lock",
            busy_mib = 3000,
            model_dir = root,
            context_limit = 1000,
            rerun_max_tokens = None,
            rerun_limit = None,
            limit = None,
        )
        self.model = {"label": "ref", "export": root / "export", "projector": None, "language_model": None}
        self.prompter = SimpleNamespace(tokenizer = SimpleNamespace(decode = lambda token_ids, skip_special_tokens: "A"))
        self.calls = []

    def tearDown(self):
        self.root.cleanup()

    def fake_run_vllm(self, **kwargs):
        self.calls.append(kwargs)
        outputs = {request["rid"]: {"token_ids": [1, 2, 3], "finish_reason": "stop", "prompt_len": 100} for request in kwargs["requests"]}
        return outputs, {"engine": "fake"}, 0

    def run_rerun(self):
        with mock.patch.object(target = mm_local, attribute = "run_vllm", new = self.fake_run_vllm), \
                mock.patch.object(target = mm_local, attribute = "GpuLock", new = FakeLock):
            return mm_local.rerun_capped(args = self.args, model = self.model, name = "mmau", prompter = self.prompter, log = lambda message: None)

    def test_capped_rids(self):
        records = [{"rid": "a", "finish_reason": "length"}, {"rid": "b", "finish_reason": "stop"}, {"rid": "c"}]
        self.assertEqual(mm_local.capped_rids(records = records), ["a"])
        self.assertEqual(mm_local.backup_paths(out_dir = Path("/o"), cap = 16384)["predictions.jsonl"], Path("/o/predictions.cap16384.jsonl"))

    def test_rerun_merges_and_backs_up(self):
        summary = self.run_rerun()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual([request["rid"] for request in self.calls[0]["requests"]], ["q2"])
        self.assertEqual(self.calls[0]["request_max_tokens"](100), 900)
        self.assertEqual(self.calls[0]["max_model_len"], 1000)
        self.assertEqual(json.loads((self.out / "summary.cap256.json").read_text()), self.old_summary)
        self.assertEqual((self.out / "summary.cap256.md").read_text(), "old")
        self.assertEqual(len((self.out / "predictions.cap256.jsonl").read_text().splitlines()), 3)
        records = mm_local.read_predictions(path = self.out / "predictions.jsonl")
        self.assertEqual([record["rid"] for record in records], ["q1", "q2", "q3"])
        self.assertEqual(records[1]["finish_reason"], "stop")
        self.assertEqual(records[1]["rerun"]["max_tokens"], 900)
        self.assertEqual(records[1]["rerun"]["old_new_tokens"], 256)
        self.assertTrue(records[1]["correct"])
        self.assertEqual(summary["score"], 66.67)
        self.assertEqual(summary["capped"], 0)
        self.assertEqual(summary["max_tokens"], 256)
        rerun = summary["rerun"]
        self.assertEqual((rerun["capped_before"], rerun["rerun"], rerun["still_capped"]), (1, 1, 0))
        self.assertEqual(rerun["ended_below_first_cap"], 1)
        self.assertIn("不设人为上限", rerun["max_tokens"])
        self.assertEqual(json.loads((self.out / "summary.json").read_text())["rerun"]["rerun"], 1)
        # 再补跑一次时不覆盖最初另存的文件
        self.run_rerun()
        self.assertEqual(json.loads((self.out / "summary.cap256.json").read_text()), self.old_summary)

    def test_official_cap_keeps_first_pass(self):
        with mock.patch.object(target = mm_bench.BENCHES["mmau"], attribute = "official_max_tokens", new = 256):
            summary = self.run_rerun()
        self.assertEqual(self.calls, [])
        self.assertEqual((summary["rerun"]["capped_before"], summary["rerun"]["rerun"]), (1, 0))
        self.assertEqual(summary["capped"], 1)
        self.assertEqual(mm_local.cap_note(rerun = summary["rerun"]), "生成上限 256（官方 256）")

    def test_official_cap_above_first_pass(self):
        with mock.patch.object(target = mm_bench.BENCHES["mmau"], attribute = "official_max_tokens", new = 2560):
            summary = self.run_rerun()
        self.assertEqual(self.calls[0]["request_max_tokens"](100), 2560)
        self.assertIsNone(self.calls[0]["max_model_len"])
        self.assertEqual(summary["rerun"]["rerun"], 1)
        self.assertEqual(mm_local.cap_note(rerun = summary["rerun"]), "生成上限为官方的 2,560")

    def test_summary_table_marks_uncapped(self):
        self.run_rerun()
        table, _ = mm_local.summary_table(out_root = self.args.out_root, labels = ["ref"], benches = ["mmau"])
        self.assertIn("acc（string_match），不设人为上限", table)


class MMMUFinalTest(unittest.TestCase):
    def test_final_first_acc(self):
        bench = mm_bench.BENCHES["mmmu"]
        item = {
            "id": "validation_X_1",
            "media": {"images_by_number": {}},
            "q": {"question": "Q", "options": ["1", "2", "3"], "question_type": "multiple-choice"},
            "answer": "B",
            "meta": {},
        }
        request = {"rid": item["id"], "item": item}
        text = "Option (A) looks wrong, (C) too.\n\nAnswer: B"
        record = mm_bench.record_of(bench = bench, request = request, text = text, raw = text)
        self.assertEqual(record["final"], "B")
        self.assertTrue(record["correct_final"])
        summary = bench.summarize(records = [record])
        self.assertEqual(summary["final_first_acc"], 100.0)
        self.assertEqual(summary["final_found"], 1)
        self.assertEqual(summary["final_differs"], int(record["pred"] != "B"))


if __name__ == "__main__":
    unittest.main()
