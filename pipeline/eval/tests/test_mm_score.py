"""多模态评测（任务 #72）的打分规则与评测集定义的单元测试：python -m unittest pipeline.eval.tests.test_mm_score

只在 CPU 上运行，不读评测集文件：

- ScoreTest：各评测集的答案抽取与判定（MMMU 选择题与开放题、can_infer、OCRBench、MathVista、Video-MME、MMAU / MMAR 的
  string_match、MMSU 的两种分母、VoiceBench 模板、Belebele、Daily-Omni、WorldSense）。
- BenchTest：提示的写法（音频、图片、视频、音视频各部分的顺序）、MMBench v1.1 的 CircularEval 展开与汇总、Belebele 按语言
  平均、OCRBench 的 /10 尺度、Video-MME 的两种分母。
- PrepareTest：MMBench v1.1 的 TSV（轮换版本按 index % 1,000,000 归到原题、image 为 index 时取原题的图片、只把空字符串
  当作缺失的选项、md5 核对）。
- CapTest：各评测集的生成上限（统一为模型卡建议的 81,920）与汇总表中旧上限结果的说明。
- MMMUFinalTest：MMMU 的「结尾答案优先」准确率。
- LocalTest：每类评测的多模态数量上限、请求种子与题目顺序无关、首步 logits 的比较、汇总表（开头的设置说明，识图与视频、语音与音视频两张，每个（评测集，模式）一行，各列模型的名称与说明，计划外的「不评测」，MMMU 第二行，旧目录与存档不读）与模型卡列、只列计划中的模型、循环提前结束的条数、模型标签的检查点路径（含只训练 projector 的 cpt-proj-2b@<步数>）与缺检查点的模型、计划表（文件内容、筛选与执行顺序、不允许的组合）、两种模式的采样与打分用的回答、
  准备状态的判断与演习计划的顺序（先全部评测集的非思考，再全部评测集的思考）、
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
        bench = mm_bench.variant(name = "videomme", mode = "think")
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

            def write(label, name, summary):
                path = mm_local.item_dir(out_root = out, label = label, name = name, mode = summary["mode"])
                path.mkdir(parents = True)
                (path / "summary.json").write_text(json.dumps({"max_tokens": 81920, **summary}))

            write(label = "ref", name = "mmmu", summary = {"mode": "nothink", "score": 60.1, "final_first_acc": 66.0, "n": 900, "loop_stopped": 0})
            write(label = "ref", name = "mmmu", summary = {"mode": "think", "score": 62.0, "n": 900, "responses": 900, "loop_stopped": 12, "loop_stopped_exact": 4, "loop_stopped_near": 8, "loop_check_every": 512, "loop_near_wait": 1024})
            write(label = "cpt-proj-2b@317483", name = "mmau", summary = {"mode": "nothink", "score": 30.5})
            write(label = "old@5", name = "mmar", summary = {"mode": "nothink", "score": 20.0})
            write(label = "run@1", name = "mmau", summary = {"mode": "think", "score": 50.0, "max_tokens": 256, "capped": 2, "n": 1000})
            # 旧的目录（没有 @模式）与存档目录不读
            (out / "ref" / "mmmu").mkdir()
            (out / "ref" / "mmmu" / "summary.json").write_text(json.dumps({"score": 1.0}))
            (out / "first-pass" / "ref" / "mmmu@nothink").mkdir(parents = True)
            (out / "first-pass" / "ref" / "mmmu@nothink" / "summary.json").write_text(json.dumps({"score": 2.0}))
            plan = [
                ("ref", "mmmu", "nothink"), ("ref", "mmmu", "think"), ("ref", "mmau", "nothink"),
                ("run@1", "mmmu", "nothink"), ("run@1", "mmmu", "think"), ("run@1", "mmau", "nothink"), ("run@1", "mmau", "think"),
                ("cpt-proj-2b@317483", "mmau", "nothink"),
            ]
            table, data = mm_local.summary_table(out_root = out, plan = plan)
            self.assertTrue(table.startswith("设置：生成上限统一 81,920（模型卡建议）。"))
            self.assertIn("近似循环判出后再生成 N 个 token，到那时最新的窗口仍达 0.75 才停（N = 1,024）", table)
            self.assertIn("以上设置用户 12-11 确认", table)
            vision, audio = table.split("## 语音与音视频")
            # 识图与视频：ref 为原始 Qwen3.5-2B，只训练 projector 的模型不列；每种模式一行，模型卡取同一模式
            self.assertIn("| 评测集 | 模式 | 主指标 | 原始 Qwen3.5-2B | run 第 1 步 | 模型卡 |", vision)
            self.assertIn("| mmmu | 非思考 | acc（validation） | 60.1 | — | 64.2 |", vision)
            self.assertIn("| mmmu | 思考 | acc（validation） | 62.0 | — | 64.2 |", vision)
            self.assertIn("| mmmu（结尾答案） | 非思考 | acc（选择题先取回答结尾明确写出的答案，找不到时用官方规则；开放题同官方） | 66.0 | — |  |", vision)
            self.assertIn("- 原始 Qwen3.5-2B（标签 ref）：", vision)
            self.assertNotIn("cpt-proj", vision)
            # 循环提前结束的条数：条数 / 题数，没有结果的为 —
            self.assertIn("生成中判定为循环而提前结束的条数", vision)
            self.assertIn("| mmmu | 非思考 | 0 / 900 | — |", vision)
            self.assertIn("| mmmu | 思考 | 12（原样 4，近似 8）/ 900 | — |", vision)
            # 语音与音视频：表前注明原版不能接收音频，ref 为 #80 起点；计划中没有的写「不评测」
            self.assertTrue(audio.lstrip().startswith("原版 Qwen3.5-2B 不能接收音频。各 projector 都用续写格式训练"))
            header = "| 评测集 | 模式 | 主指标 | #80 起点（原始语言模型 + 只训练 2,700 步的 projector） | run 第 1 步 | " \
                "只训练 projector 的整轮 2B（与 #80 同起点、同 projector 设置，语言模型始终冻结） |"
            self.assertIn(header, audio)
            self.assertIn("| mmau | 非思考 | acc（string_match） | — | — | 30.5 |", audio)
            self.assertIn("| mmau | 思考 | acc（string_match）（run@1 按旧上限 256 运行，2 条写到上限） | 不评测 | 50.0 | 不评测 |", audio)
            self.assertIn("（标签 cpt-proj-2b@317483）：", audio)
            self.assertIn("评测时语音问答照常用对话格式，与 #80 起点相同", audio)
            self.assertIn("在训练损失突降的临界点第 2,700 步停下（那时还在预热）", audio)
            self.assertNotIn("原始 Qwen3.5-2B（标签 ref）", audio)
            self.assertIn("| mmau | 思考 | — | 未检测 | — |", audio)
            # 计划中没有的模型（old@5，mmar 只有它的结果）不列
            self.assertNotIn("old", table)
            self.assertNotIn("| mmar |", audio)
            self.assertEqual(
                data,
                {
                    "mmmu@nothink": {"ref": 60.1},
                    "mmmu@nothink:final_first_acc": {"ref": 66.0},
                    "mmmu@think": {"ref": 62.0},
                    "mmau@nothink": {"cpt-proj-2b@317483": 30.5},
                    "mmau@think": {"run@1": 50.0},
                },
            )

    def test_resolve_model(self):
        args = SimpleNamespace(
            tmp_root = Path("/t"),
            ref_projector = Path("/p.safetensors"),
            runs_root = Path("/runs"),
            cpt_proj_root = Path("/T72/v2b-2b-cpt77-projector-only-full"),
        )
        proj = mm_local.resolve_model(label = "cpt-proj-2b@317483", args = args)
        self.assertIsNone(proj["language_model"])
        self.assertEqual(proj["projector"], Path("/T72/v2b-2b-cpt77-projector-only-full/checkpoint-0317483/projector.safetensors"))
        self.assertEqual(proj["export"], Path("/t/vllm-full/cpt-proj-2b-317483"))
        self.assertTrue(mm_local.audio_only(label = "cpt-proj-2b@317483"))
        # 检查点文件不存在的模型：列出缺的文件（驱动程序据此跳过这个模型）
        self.assertEqual(mm_local.missing_files(model = proj), [proj["projector"]])
        with tempfile.TemporaryDirectory() as root:
            projector = Path(root) / "projector.safetensors"
            projector.write_bytes(b"x")
            self.assertEqual(mm_local.missing_files(model = {**proj, "projector": projector}), [])
            self.assertEqual(
                mm_local.missing_files(model = {**proj, "projector": projector, "language_model": Path(root) / "lm.safetensors"}),
                [Path(root) / "lm.safetensors"],
            )
        self.assertFalse(mm_local.audio_only(label = "ref"))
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
            (root / "out" / "ref" / "mmau@nothink").mkdir(parents = True)
            (root / "out" / "ref" / "mmau@nothink" / "summary.json").write_text("{}")
            plan = [
                ("run@1", "mmar", "think"), ("ref", "mmar", "nothink"), ("run@1", "mmar", "nothink"),
                ("ref", "mmau", "nothink"), ("run@1", "mmau", "nothink"), ("ref", "mmau", "think"),
            ]
            items = mm_local.select_plan(plan = plan)
            # 先全部评测集的非思考，再全部评测集的思考；同一模式内评测集按 DEFAULT_ORDER，同一评测集内 ref 在前
            self.assertEqual(items, [
                ("ref", "mmau", "nothink"), ("run@1", "mmau", "nothink"),
                ("ref", "mmar", "nothink"), ("run@1", "mmar", "nothink"),
                ("ref", "mmau", "think"), ("run@1", "mmar", "think"),
            ])
            self.assertEqual(mm_local.select_plan(plan = plan, models = "run@1", modes = "think"), [("run@1", "mmar", "think")])
            with self.assertRaises(SystemExit):
                mm_local.select_plan(plan = plan, benches = "videomme_nothink")
            text = mm_local.plan_text(args = args, items = items)
            rows = [line.split() for line in text.splitlines()[1:7]]
            self.assertEqual([tuple(row[:3]) for row in rows], [tuple(item) for item in items])
            self.assertIn("已完成", text.splitlines()[1])
            self.assertIn("约 10 分钟", text.splitlines()[6])
            self.assertIn("只准备了前 12 题", text)
            # 还在准备的评测集往后排，但不跨到下一个模式
            args.skip_prepare = False
            running = SimpleNamespace(poll = lambda: None)
            pending = [("nothink", "videomme"), ("nothink", "mmau"), ("think", "mmau")]
            self.assertEqual(mm_local.next_bench(args = args, pending = pending, limit = 10, process = running, log = print), ("nothink", "mmau"))
            finished = SimpleNamespace(poll = lambda: 0)
            pending = [("nothink", "videomme"), ("think", "mmau")]
            self.assertEqual(mm_local.next_bench(args = args, pending = pending, limit = 10, process = finished, log = print), ("nothink", "videomme"))

    def test_plan_file(self):
        plan = mm_local.load_plan(path = mm_local.REPO / "pipeline" / "eval" / "mm_plan.json")
        # 第二轮的计划表只含第二轮的评测集（第三批在 mm_plan_t72_extra.json）
        round2 = set(mm_bench.BENCHES) - set(mm_bench.EXTRA_BENCHES)
        vision = {"mmmu", "mmbench", "ocrbench", "mathvista", "videomme"}
        audio = round2 - vision
        both = {"nothink", "think"}

        def modes(label, names):
            return {name: {mode for item_label, item_name, mode in plan if item_label == label and item_name == name} for name in names}

        self.assertFalse([item for item in plan if item[1] in mm_bench.EXTRA_BENCHES])
        self.assertEqual(modes(label = "ref", names = round2), {name: both for name in round2})
        self.assertEqual(modes(label = "c-frmix-kl32tail-lr1e-6-full@317483", names = round2), {name: both for name in round2})
        # 语音基线：只训练 projector 的整轮 2B（与 #80 同起点、同 projector 设置），只评测语音、音视频
        self.assertEqual(modes(label = "cpt-proj-2b@317483", names = audio), {name: both for name in audio})
        self.assertFalse([item for item in plan if item[0] == "cpt-proj-2b@317483" and item[1] in vision])
        self.assertEqual({label for label, _, _ in plan}, {"ref", "c-frmix-kl32tail-lr1e-6-full@317483", "cpt-proj-2b@317483"})
        self.assertEqual(len(plan), 28 + 28 + 18)
        with tempfile.TemporaryDirectory() as root:
            bad = Path(root) / "bad.json"
            bad.write_text(json.dumps({"cpt-proj-2b@317483": {"mmmu": ["nothink"]}}))
            with self.assertRaises(SystemExit):
                mm_local.load_plan(path = bad)

    def test_modes(self):
        # 采样：识图与视频用模型卡识图、视频评测的设置；语音与音视频两种模式都用模型卡「文本任务」的设置
        expected = {
            ("image", "nothink"): "card_nothink", ("image", "think"): "card_think_image",
            ("video", "nothink"): "card_nothink", ("video", "think"): "card_think_video",
            ("audio", "nothink"): "card_text_nothink", ("audio", "think"): "card_text_think",
            ("av", "nothink"): "card_text_nothink", ("av", "think"): "card_text_think",
        }
        for (kind, mode), preset in expected.items():
            self.assertEqual(mm_bench.sampling_for(kind = kind, mode = mode), preset)
        self.assertEqual(mm_bench.SAMPLING["card_think_image"]["temperature"], 0.6)
        self.assertEqual(mm_bench.SAMPLING["card_think_video"]["temperature"], 1.0)
        self.assertEqual(
            mm_bench.SAMPLING["card_text_think"],
            {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0},
        )
        self.assertEqual(
            mm_bench.SAMPLING["card_text_nothink"],
            {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "presence_penalty": 2.0, "repetition_penalty": 1.0},
        )
        self.assertEqual(mm_bench.variant(name = "worldsense", mode = "nothink").sampling, "card_text_nothink")
        bench = mm_bench.variant(name = "mmau", mode = "think")
        self.assertTrue(bench.thinking)
        self.assertEqual(bench.sampling, "card_text_think")
        self.assertFalse(mm_bench.BENCHES["mmau"].thinking)
        self.assertNotIn("videomme_nothink", mm_bench.BENCHES)
        # Video-MME 的提示随模式不同
        item = {"id": "v", "media": {"video": {"frames": "f", "meta": {}}}, "q": {"question": "Q", "options": ["A. a", "B. b"]}, "answer": "B", "meta": {}}
        think = mm_bench.variant(name = "videomme", mode = "think").content(item = item)[-1]["text"]
        nothink = mm_bench.variant(name = "videomme", mode = "nothink").content(item = item)[-1]["text"]
        self.assertIn("reason step-by-step", think)
        self.assertTrue(nothink.endswith("The best answer is:"))
        # 思考模式只拿 </think> 之后的回答打分，没写完思考时为空；Video-MME 保留原文
        self.assertEqual(mm_local.response_text(bench = bench, raw = "推理 A B</think>\n\n(B) Woman"), "(B) Woman")
        self.assertEqual(mm_local.response_text(bench = bench, raw = "推理没有写完 (A)"), "")
        self.assertEqual(mm_local.response_text(bench = mm_bench.variant(name = "mmau", mode = "nothink"), raw = "(A) Man"), "(A) Man")
        # 没写完思考的回答按答错算（MMMU 的官方规则对空回答会随机选一个选项）
        record = {"rid": "q", "pred": "C", "correct": True, "correct_final": True, "finished_thinking": False}
        self.assertEqual(mm_local.unfinished_wrong(record = dict(record))["correct"], False)
        self.assertEqual(mm_local.unfinished_wrong(record = dict(record))["correct_final"], False)
        self.assertTrue(mm_local.unfinished_wrong(record = {**record, "finished_thinking": True})["correct"])
        video = mm_bench.variant(name = "videomme", mode = "think")
        self.assertEqual(mm_local.response_text(bench = video, raw = "x</think>B"), "x</think>B")
        self.assertEqual(mm_local.item_dir(out_root = Path("/o"), label = "ref", name = "mmmu", mode = "think"), Path("/o/ref/mmmu@think"))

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


class CapTest(unittest.TestCase):
    """生成上限：所有评测集统一用模型卡建议的 81,920。"""

    def test_caps(self):
        for name, bench in mm_bench.BENCHES.items():
            self.assertEqual(bench.max_tokens, 81920, name)
            self.assertEqual(bench.max_tokens_source, "模型卡建议", name)

    def test_cap_note(self):
        self.assertEqual(mm_local.cap_note(name = "mmau", summaries = {}), "")
        summaries = {"ref": {"max_tokens": 81920, "capped": 3}}
        self.assertEqual(mm_local.cap_note(name = "mmau", summaries = summaries), "")
        summaries = {"ref": {"max_tokens": 256, "capped": 0}, "run@1": {"max_tokens": 81920, "capped": 1}}
        self.assertEqual(mm_local.cap_note(name = "mmsu", summaries = summaries), "（ref 按旧上限 256 运行，0 条写到上限）")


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


class Opd84ModelLabelTest(unittest.TestCase):
    def test_opd84_registered_in_mm_local(self):
        args = SimpleNamespace(
            tmp_root = Path("/t"),
            ref_projector = Path("/p.safetensors"),
            runs_root = Path("/runs"),
            cpt_proj_root = Path("/T72/v2b-2b-cpt77-projector-only-full"),
        )
        label = "opd84-cjk-av-rkl32-dpo-800@800"
        resolved = mm_local.resolve_model(label = label, args = args)
        self.assertEqual(
            resolved["language_model"],
            Path("/runs/v2b-2b-cpt77-opd84-cjk-av-rkl32-dpo-800/checkpoint-0000800/language_model.safetensors"),
        )
        self.assertEqual(
            resolved["projector"],
            Path("/runs/v2b-2b-cpt77-opd84-cjk-av-rkl32-dpo-800/checkpoint-0000800/projector.safetensors"),
        )
        self.assertIn("opd84-cjk-av-rkl32-dpo-800", mm_local.KNOWN_RUNS)
        self.assertEqual(mm_local.short_name(label = label, group = "audio"), "#84 第 800 步")
        name, desc = mm_local.model_name(label = label, group = "audio")
        self.assertIn("#84", name)
        self.assertIn("800", desc)


if __name__ == "__main__":
    unittest.main()
