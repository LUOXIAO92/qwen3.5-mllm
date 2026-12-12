"""#72 第三批（IFEval、Speech-IFEval、时间段提问 makesense_ts）的单元测试：python -m unittest pipeline.eval.tests.test_mm_extra

只在 CPU 上运行，不读评测集文件、不调用外部服务：

- PromptTest：各项目的提示（IFEval 只有原题；Speech-IFEval 的系统消息与「音频 + 指令」；级联参照的
  "Speech Input: …\\n\\n…"；时间段提问每个片段两条、X 与 Y 保留一位小数；纯文字变体为词级时间戳的 JSON、一个空行与提问；
  音频加时间戳的变体先是音频，后面接与纯文字变体相同的文字；带参考答案的变体在这段文字后再接一个空行与按提问语言写的参考
  答案，请求编号与种子相同），系统消息排在用户回合之前，只有文字的请求不带媒体、提示长度即 token 数，text 类的多模态上限与
  采样；有融合模型目录的 processor 时（仓库中的 qwen3.5-0.8b-mllm，chat template 与分词器与 2B 相同）另核对音频加时间戳的
  两种变体展开后的提示。
- RemovedTest：带时间标签的音频输入（tsaudio）已经完全去掉：没有这一类评测集、采样设置与多模态上限，计划表中没有，
  pipeline/eval 的代码中也没有。
- MakeSenseScoreTest：手写回答的打分：旧的严格规则的各项（只答该段、转写整段、空回答、逐字比例、各语言平均与按指令分开、
  该段错误率）只放在 old_strict_rule 中，数值不变；预测中记下边界容差规则的判定；每种输入打分相同。
- BoundaryRuleTest：边界容差规则：比较单位（NFKC、小写、去掉标点符号与数字，英语按词、中日韩按字）、半全局对齐的编辑距离
  （与逐格计算相同）与「答出」的阈值、按提问时间与容差分出必须答出的词、边界词与两侧不能答出的词（跨过 X、Y 的词，长度为 0
  的词，没有必须找到的词时退回窗口，容差变大时的变化）、三类判定（一侧不到 3 个单位时不检查、空回答与翻译算没找到）、
  词级时间戳超出音频长度的片段不计分、主指标与各分项的比例。
- WindowTest：时间窗口从词的起点到词的终点、比例在范围内、不含全部词优先、结果只由种子决定；只有一个词时记下超出范围；
  长度为 0 的词不单独成窗；窗口比例的命令行写法。
- HeldOutTest：从训练清单读出见过的片段（safe_id 写法）、默认只取没有进入训练的片段、另抽见过的片段的数量与固定性。
- PrepareTest：makesense_ts 与 Speech-IFEval 的准备（需要 soundfile 与 ffmpeg，缺少时跳过）：音频转换、选项记进 done.json、
  设置不同时视为没有准备好、各部分 / 各语言轮流排列。
- SummaryTest：第三批计划表（含时间段提问的三种变体）、纯文字一张表（ref 为原始 Qwen3.5-2B）、分项行、Speech-IFEval 遗忘率表、
  时间段提问各模型与输入的对比表（行名写明模型与输入）与 --summary-only 重写；旧写法的时间段提问结果按 predictions.jsonl 与
  准备的题目重新打分（不改预测、其余字段不变，重复运行不再改动）。
"""

import importlib.util
import json
import random
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pipeline.eval import makesense_ts, mm_bench, mm_local, mm_prepare

HAS_AUDIO_TOOLS = bool(importlib.util.find_spec("soundfile") and shutil.which("ffmpeg"))
MODEL_DIR_08B = mm_local.REPO / "qwen3.5-0.8b-mllm"
HAS_PROCESSOR = bool(importlib.util.find_spec("transformers") and (MODEL_DIR_08B / "processing_qwen3_5_mllm.py").exists())


MS_TOKENS = [
    {"word": "one", "start": 0.0, "end": 0.96},
    {"word": "two", "start": 1.0, "end": 1.52},
    {"word": "three", "start": 1.6, "end": 3.04},
    {"word": "four", "start": 3.2, "end": 3.6},
    {"word": "five", "start": 3.68, "end": 4.4},
]


def ms_item(uid = "EN_x_W000001", lang = "en", start = 1.0, end = 3.04, seen = False):
    return {
        "id": f"{lang}/{uid}",
        "media": {"audio": {"path": f"/p/{uid}.flac", "duration": 5.0}},
        "q": {
            "uid": uid,
            "lang": lang,
            "text": "one two three four five",
            "window_text": "two three",
            "words": 5,
            "first": 1,
            "last": 2,
            "start": start,
            "end": end,
            "coverage": 0.408,
            "in_range": True,
            "proper": True,
            "tokens": [dict(token) for token in MS_TOKENS],
        },
        "answer": None,
        "meta": {"lang": lang, "seen": seen},
    }


def si_item(part = "closed_ended", number = 0):
    return {
        "id": f"{part}/{number:04d}",
        "media": {"audio": {"path": "/p/a.flac", "duration": 2.0}},
        "q": {
            "part": part,
            "instruction": "Convert the speech into text.\nYour entire response should be in all capital letters.",
            "textual_audio": "[00:00:00 - 00:00:05] He sat down.(Gender: Female, Emotion: sad)",
            "instruction_id_list": ["change_case:english_capital"],
            "kwargs": [{}],
            "metric": "wer",
            "label": "HE SAT DOWN",
        },
        "answer": "HE SAT DOWN",
        "meta": {"part": part},
    }


class FakeProcessor:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, conversation, tokenize, add_generation_prompt, enable_thinking):
        self.calls.append(conversation)
        return "|".join(f"{turn['role']}:{turn['content'] if isinstance(turn['content'], str) else len(turn['content'])}" for turn in conversation)


class PromptTest(unittest.TestCase):
    def test_ifeval(self):
        bench = mm_bench.variant(name = "ifeval", mode = "nothink")
        item = {"id": "1000", "media": {}, "q": {"key": 1000, "prompt": "Write in lowercase.", "instruction_id_list": [], "kwargs": []}}
        requests = bench.requests(items = [item])
        self.assertEqual(requests[0]["content"], [{"type": "text", "text": "Write in lowercase."}])
        self.assertNotIn("system", requests[0])
        self.assertEqual(bench.kind, "text")
        self.assertEqual(bench.sampling, "card_text_nothink")
        self.assertEqual(mm_bench.variant(name = "ifeval", mode = "think").sampling, "card_text_think")
        self.assertEqual(mm_local.mm_limits(bench = bench), {"image": 0, "video": 0, "audio": 1, "av": 0})

    def test_speech_ifeval_audio_and_cascade(self):
        item = si_item()
        audio = mm_bench.variant(name = "speech_ifeval", mode = "think").requests(items = [item])[0]
        self.assertEqual(audio["system"], "Follow the given instructions.")
        self.assertEqual([part["type"] for part in audio["content"]], ["audio", "text"])
        self.assertEqual(audio["content"][1]["text"], item["q"]["instruction"])
        cascade = mm_bench.variant(name = "speech_ifeval_cascade", mode = "nothink").requests(items = [item])[0]
        self.assertEqual(cascade["system"], "Follow the given instructions.")
        self.assertEqual(cascade["content"], [{
            "type": "text",
            "text": "Speech Input: [00:00:00 - 00:00:05] He sat down.(Gender: Female, Emotion: sad)\n\n"
                    "Convert the speech into text.\nYour entire response should be in all capital letters.",
        }])
        self.assertEqual(mm_bench.BENCHES["speech_ifeval_cascade"].kind, "text")
        self.assertEqual(mm_bench.prep_name(bench = "speech_ifeval_cascade"), "speech_ifeval")
        record = mm_bench.record_of(bench = mm_bench.BENCHES["speech_ifeval"], request = audio, text = "HE SAT DOWN", raw = "<think>x</think>HE SAT DOWN")
        self.assertEqual(record["part"], "closed_ended")
        self.assertEqual(record["scored_text"], "HE SAT DOWN")
        self.assertEqual(record["response"], "<think>x</think>HE SAT DOWN")

    def test_makesense_requests(self):
        requests = mm_bench.variant(name = "makesense_ts", mode = "nothink").requests(items = [ms_item(start = 1.04, end = 3.0)])
        self.assertEqual([request["rid"] for request in requests], ["en/EN_x_W000001#segment_en", "en/EN_x_W000001#segment_zh"])
        self.assertEqual(requests[0]["content"][1]["text"], "What is said between 1.0 and 3.0 seconds?")
        self.assertEqual(requests[1]["content"][1]["text"], "第 1.0 秒到第 3.0 秒之间说了什么？")
        self.assertEqual(requests[0]["content"][0]["type"], "audio")

    def test_makesense_json(self):
        item = ms_item(start = 1.04, end = 3.0)
        item["q"]["tokens"][1]["word"] = "二"
        bench = mm_bench.variant(name = "makesense_ts_json", mode = "think")
        requests = bench.requests(items = [item])
        self.assertEqual([request["rid"] for request in requests], ["en/EN_x_W000001#segment_en", "en/EN_x_W000001#segment_zh"])
        # 只有文字：词级时间戳的 JSON 数组（转写文件的写法，不转义非 ASCII 字符）、一个空行、提问；没有系统消息与媒体
        expected = (
            '[{"word": "one", "start": 0.0, "end": 0.96}, {"word": "二", "start": 1.0, "end": 1.52}, '
            '{"word": "three", "start": 1.6, "end": 3.04}, {"word": "four", "start": 3.2, "end": 3.6}, '
            '{"word": "five", "start": 3.68, "end": 4.4}]'
        )
        self.assertEqual(requests[0]["content"], [{"type": "text", "text": expected + "\n\nWhat is said between 1.0 and 3.0 seconds?"}])
        self.assertEqual(requests[1]["content"][0]["text"], expected + "\n\n第 1.0 秒到第 3.0 秒之间说了什么？")
        self.assertEqual(json.loads(requests[0]["content"][0]["text"].split("\n\n")[0]), item["q"]["tokens"])
        self.assertNotIn("system", requests[0])
        self.assertEqual(bench.kind, "text")
        self.assertEqual(bench.sampling, "card_text_think")
        self.assertEqual(mm_bench.prep_name(bench = "makesense_ts_json"), "makesense_ts")
        # 旧的准备结果（没有 tokens）报错，提示重新准备
        del item["q"]["tokens"]
        with self.assertRaises(ValueError):
            bench.requests(items = [item])

    def test_makesense_audiojson(self):
        item = ms_item(start = 1.04, end = 3.0)
        item["q"]["tokens"][1]["word"] = "二"
        bench = mm_bench.variant(name = "makesense_ts_audiojson", mode = "nothink")
        requests = bench.requests(items = [item])
        json_requests = mm_bench.variant(name = "makesense_ts_json", mode = "nothink").requests(items = [item])
        audio_requests = mm_bench.variant(name = "makesense_ts", mode = "nothink").requests(items = [item])
        # 同样的请求编号（于是每题的种子也相同）
        self.assertEqual([request["rid"] for request in requests], [request["rid"] for request in json_requests])
        self.assertEqual([request["rid"] for request in requests], [request["rid"] for request in audio_requests])
        expected = (
            '[{"word": "one", "start": 0.0, "end": 0.96}, {"word": "二", "start": 1.0, "end": 1.52}, '
            '{"word": "three", "start": 1.6, "end": 3.04}, {"word": "four", "start": 3.2, "end": 3.6}, '
            '{"word": "five", "start": 3.68, "end": 4.4}]'
        )
        for request, json_request, audio_request, question in zip(
            requests,
            json_requests,
            audio_requests,
            ("What is said between 1.0 and 3.0 seconds?", "第 1.0 秒到第 3.0 秒之间说了什么？"),
        ):
            # 先是音频（与 makesense_ts 相同），再是与纯文字变体完全相同的文字：JSON、一个空行、提问；没有系统消息
            self.assertEqual(len(request["content"]), 2)
            self.assertEqual(request["content"][0], {"type": "audio", "path": "/p/EN_x_W000001.flac", "duration": 5.0})
            self.assertEqual(request["content"][0], audio_request["content"][0])
            self.assertEqual(request["content"][1], {"type": "text", "text": expected + "\n\n" + question})
            self.assertEqual(request["content"][1], json_request["content"][0])
            self.assertNotIn("system", request)
        self.assertEqual(bench.kind, "audio")
        self.assertEqual(bench.sampling, "card_text_nothink")
        self.assertEqual(mm_bench.variant(name = "makesense_ts_audiojson", mode = "think").sampling, "card_text_think")
        self.assertEqual(bench.max_tokens, 81920)
        self.assertEqual(mm_local.mm_limits(bench = bench), {"image": 0, "video": 0, "audio": 1, "av": 0})
        self.assertEqual(mm_bench.prep_name(bench = "makesense_ts_audiojson"), "makesense_ts")
        # 提示中音频在前、文字在后
        prompter = mm_local.Prompter.__new__(mm_local.Prompter)
        prompter.processor = FakeProcessor()
        prompter.render(content = requests[0]["content"], thinking = False)
        self.assertEqual(
            prompter.processor.calls[-1][0]["content"],
            [{"type": "audio", "audio": "/p/EN_x_W000001.flac"}, {"type": "text", "text": expected + "\n\nWhat is said between 1.0 and 3.0 seconds?"}],
        )

        class FakePrompter:
            def render(self, content, thinking, system = None):
                return "prompt"

            def ids(self, text):
                return [1, 2, 3]

            def expected_len(self, ids, content):
                return 99

        row, length = mm_local.worker_request(
            request = requests[0],
            index = 0,
            prompter = FakePrompter(),
            bench = bench,
            max_tokens = 81920,
            check = False,
        )
        self.assertEqual(row["audio"], "/p/EN_x_W000001.flac")
        self.assertFalse({"images", "video", "av"} & set(row))
        self.assertEqual(row["seed"], mm_local.request_seed(rid = "en/EN_x_W000001#segment_en"))
        self.assertEqual(length, 99)
        # 旧的准备结果（没有 tokens）报错，提示重新准备
        del item["q"]["tokens"]
        with self.assertRaises(ValueError):
            bench.requests(items = [item])

    @unittest.skipUnless(HAS_PROCESSOR, "需要 transformers 与仓库中的 qwen3.5-0.8b-mllm")
    def test_makesense_audiojson_prompt(self):
        """用融合模型的 chat template 展开：用户回合为音频标记，紧接着 JSON、一个空行与提问；与纯文字变体的提示只差音频标记。"""
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import _get_feat_extract_output_lengths

        prompter = mm_local.Prompter(model_dir = MODEL_DIR_08B)
        item = ms_item(start = 1.04, end = 3.0)
        for mode in mm_bench.MODES:
            request = mm_bench.variant(name = "makesense_ts_audiojson", mode = mode).requests(items = [item])[1]
            json_request = mm_bench.variant(name = "makesense_ts_json", mode = mode).requests(items = [item])[1]
            thinking = mode == "think"
            prompt = prompter.render(content = request["content"], thinking = thinking)
            json_prompt = prompter.render(content = json_request["content"], thinking = thinking)
            marker = "<|audio_start|><|audio_pad|><|audio_end|>"
            text = json_request["content"][0]["text"]
            self.assertTrue(text.endswith("\n\n第 1.0 秒到第 3.0 秒之间说了什么？"))
            self.assertIn("<|im_start|>user\n" + marker + text + "<|im_end|>\n<|im_start|>assistant\n", prompt)
            self.assertEqual(prompt.count(marker), 1)
            self.assertEqual(prompt, json_prompt.replace("<|im_start|>user\n", "<|im_start|>user\n" + marker, 1))
            self.assertNotIn("<|im_start|>system", prompt)
            # vLLM 展开后的长度：唯一的 <|audio_pad|> 换成 5 秒音频的音频 token
            ids = prompter.ids(text = prompt)
            tokens = int(_get_feat_extract_output_lengths(input_lengths = 5 * 16000 // 160, n_window = 50))
            self.assertEqual(prompter.expected_len(ids = ids, content = request["content"]), len(ids) + tokens - 1)

    def test_makesense_audiojson_answer(self):
        item = ms_item(start = 1.04, end = 3.0)
        item["q"]["tokens"][1]["word"] = "二"
        bench = mm_bench.variant(name = "makesense_ts_audiojson_answer", mode = "nothink")
        requests = bench.requests(items = [item])
        audiojson_requests = mm_bench.variant(name = "makesense_ts_audiojson", mode = "nothink").requests(items = [item])
        # 同样的请求编号（于是每题的种子也相同），与其余三种输入一致
        rids = [request["rid"] for request in requests]
        self.assertEqual(rids, ["en/EN_x_W000001#segment_en", "en/EN_x_W000001#segment_zh"])
        for name in ("makesense_ts", "makesense_ts_json", "makesense_ts_audiojson"):
            self.assertEqual([request["rid"] for request in mm_bench.variant(name = name, mode = "nothink").requests(items = [item])], rids)
        self.assertEqual([request["instruction_id"] for request in requests], ["segment_en", "segment_zh"])
        expected_json = (
            '[{"word": "one", "start": 0.0, "end": 0.96}, {"word": "二", "start": 1.0, "end": 1.52}, '
            '{"word": "three", "start": 1.6, "end": 3.04}, {"word": "four", "start": 3.2, "end": 3.6}, '
            '{"word": "five", "start": 3.68, "end": 4.4}]'
        )
        expected = [
            expected_json + "\n\nWhat is said between 1.0 and 3.0 seconds?\n\nReference answer: two three",
            expected_json + "\n\n第 1.0 秒到第 3.0 秒之间说了什么？\n\n参考答案：two three",
        ]
        suffixes = ["\n\nReference answer: two three", "\n\n参考答案：two three"]
        for request, audiojson_request, text, suffix in zip(requests, audiojson_requests, expected, suffixes):
            # 依次为音频（与 makesense_ts_audiojson 相同）与一段文字：JSON、空行、提问、空行、参考答案；没有系统消息
            self.assertEqual(len(request["content"]), 2)
            self.assertEqual(request["content"][0], {"type": "audio", "path": "/p/EN_x_W000001.flac", "duration": 5.0})
            self.assertEqual(request["content"][0], audiojson_request["content"][0])
            self.assertEqual(request["content"][1], {"type": "text", "text": text})
            # 文字部分即 makesense_ts_audiojson 的文字加上参考答案
            self.assertEqual(request["content"][1]["text"], audiojson_request["content"][1]["text"] + suffix)
            self.assertNotIn("system", request)
        # 中文参考答案用全角冒号
        self.assertIn("参考答案：", requests[1]["content"][1]["text"])
        self.assertNotIn("参考答案:", requests[1]["content"][1]["text"])
        # 参考答案取准备结果的 window_text 原样（中文窗口不加空格）
        zh = ms_item(uid = "ZH_y_W000002", lang = "zh")
        zh["q"].update(text = "一二三四五", window_text = "二三")
        zh_requests = bench.requests(items = [zh])
        self.assertTrue(zh_requests[0]["content"][1]["text"].endswith("\n\nReference answer: 二三"))
        self.assertTrue(zh_requests[1]["content"][1]["text"].endswith("\n\n参考答案：二三"))
        # 不改动准备的题目，也不影响同一题目在 makesense_ts_audiojson 中的请求
        self.assertEqual(item["q"]["window_text"], "two three")
        self.assertEqual(
            mm_bench.variant(name = "makesense_ts_audiojson", mode = "nothink").requests(items = [item])[0]["content"],
            audiojson_requests[0]["content"],
        )
        self.assertEqual(bench.kind, "audio")
        self.assertEqual(bench.sampling, "card_text_nothink")
        self.assertEqual(mm_bench.variant(name = "makesense_ts_audiojson_answer", mode = "think").sampling, "card_text_think")
        self.assertTrue(mm_bench.variant(name = "makesense_ts_audiojson_answer", mode = "think").thinking)
        self.assertEqual(bench.max_tokens, 81920)
        self.assertEqual(mm_local.mm_limits(bench = bench), {"image": 0, "video": 0, "audio": 1, "av": 0})
        self.assertEqual(mm_bench.prep_name(bench = "makesense_ts_audiojson_answer"), "makesense_ts")
        self.assertIn("makesense_ts_audiojson_answer", mm_bench.MAKESENSE_BENCHES)
        self.assertIn(("makesense_ts_audiojson_answer", "think"), mm_local.MINUTES)
        # 打分与其余输入相同：看回答，不看提示
        records = [
            mm_bench.record_of(
                bench = bench,
                request = request,
                text = "two three",
                raw = "two three",
            )
            for request in bench.requests(items = [ms_item()])
        ]
        self.assertEqual([record["boundary_rule"]["outcome"] for record in records], ["ok", "ok"])
        self.assertEqual(bench.summarize(records = records), mm_bench.BENCHES["makesense_ts"].summarize(records = records))
        # worker 的请求：只带音频，种子由请求编号算出
        prompter = mm_local.Prompter.__new__(mm_local.Prompter)
        prompter.processor = FakeProcessor()
        prompter.render(content = requests[1]["content"], thinking = True)
        self.assertEqual(
            prompter.processor.calls[-1],
            [{"role": "user", "content": [{"type": "audio", "audio": "/p/EN_x_W000001.flac"}, {"type": "text", "text": expected[1]}]}],
        )

        class FakePrompter:
            def render(self, content, thinking, system = None):
                return "prompt"

            def ids(self, text):
                return [1, 2, 3]

            def expected_len(self, ids, content):
                return 99

        row, length = mm_local.worker_request(
            request = requests[1],
            index = 0,
            prompter = FakePrompter(),
            bench = bench,
            max_tokens = 81920,
            check = False,
        )
        self.assertEqual(row["audio"], "/p/EN_x_W000001.flac")
        self.assertFalse({"images", "video", "av"} & set(row))
        self.assertEqual(row["seed"], mm_local.request_seed(rid = "en/EN_x_W000001#segment_zh"))
        self.assertEqual(length, 99)

    @unittest.skipUnless(HAS_PROCESSOR, "需要 transformers 与仓库中的 qwen3.5-0.8b-mllm")
    def test_makesense_audiojson_answer_prompt(self):
        """用融合模型的 chat template 展开：与 makesense_ts_audiojson 的提示只差用户回合末尾的空行与参考答案，没有系统回合。"""
        prompter = mm_local.Prompter(model_dir = MODEL_DIR_08B)
        item = ms_item(start = 1.04, end = 3.0)
        for mode in mm_bench.MODES:
            thinking = mode == "think"
            answers = mm_bench.variant(name = "makesense_ts_audiojson_answer", mode = mode).requests(items = [item])
            plains = mm_bench.variant(name = "makesense_ts_audiojson", mode = mode).requests(items = [item])
            for request, plain, suffix in zip(answers, plains, ("\n\nReference answer: two three", "\n\n参考答案：two three")):
                prompt = prompter.render(content = request["content"], thinking = thinking)
                plain_prompt = prompter.render(content = plain["content"], thinking = thinking)
                self.assertEqual(prompt, plain_prompt.replace("<|im_end|>\n<|im_start|>assistant\n", suffix + "<|im_end|>\n<|im_start|>assistant\n", 1))
                self.assertIn("<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|>[", prompt)
                self.assertNotIn("<|im_start|>system", prompt)

    def test_render_and_worker_request(self):
        prompter = mm_local.Prompter.__new__(mm_local.Prompter)
        prompter.processor = FakeProcessor()
        text = prompter.render(content = [{"type": "text", "text": "hi"}], thinking = False, system = "Follow the given instructions.")
        self.assertEqual(text, "system:Follow the given instructions.|user:1")
        self.assertEqual(prompter.render(content = [{"type": "text", "text": "hi"}], thinking = False), "user:1")

        class FakePrompter:
            def render(self, content, thinking, system = None):
                return f"{system}|{content[0]['text']}"

            def ids(self, text):
                return list(range(len(text)))

            def expected_len(self, ids, content):
                return mm_local.Prompter.expected_len(self, ids = ids, content = content)

        bench = mm_bench.variant(name = "speech_ifeval_cascade", mode = "nothink")
        request = bench.requests(items = [si_item()])[0]
        row, expected = mm_local.worker_request(
            request = request,
            index = 0,
            prompter = FakePrompter(),
            bench = bench,
            max_tokens = 81920,
            check = False,
        )
        # 只有文字：不带媒体，提示长度就是 token 数；系统消息交给了提示
        self.assertFalse({"images", "video", "audio", "av"} & set(row))
        self.assertEqual(expected, len(row["prompt_token_ids"]))
        self.assertEqual(len(row["prompt_token_ids"]), len("Follow the given instructions.|" + request["content"][0]["text"]))


class RemovedTest(unittest.TestCase):
    def test_no_tsaudio(self):
        self.assertFalse([name for name, bench in mm_bench.BENCHES.items() if "tsaudio" in name or bench.kind == "tsaudio"])
        self.assertNotIn("tsaudio", mm_bench.MODE_SAMPLING)
        self.assertEqual(mm_bench.MAKESENSE_BENCHES, ("makesense_ts", "makesense_ts_json", "makesense_ts_audiojson", "makesense_ts_audiojson_answer"))
        for bench in mm_bench.BENCHES.values():
            self.assertEqual(set(mm_local.mm_limits(bench = bench)), {"image", "video", "audio", "av"})
        plan = (mm_local.REPO / "pipeline" / "eval" / "mm_plan_t72_extra.json").read_text(encoding = "utf-8")
        self.assertNotIn("tsaudio", plan)
        sources = sorted((mm_local.REPO / "pipeline" / "eval").glob("*.py"))
        self.assertIn("vllm_mllm.py", [path.name for path in sources])
        for path in sources:
            text = path.read_text(encoding = "utf-8")
            for word in ("tsaudio", "timed_audio", "audio_time_labels", "TimedAudio"):
                self.assertNotIn(word, text, msg = f"{path.name} 中还有 {word}")


class MakeSenseScoreTest(unittest.TestCase):
    def record(self, text, lang = "en", instruction = "segment_en", item = None):
        item = item or ms_item(lang = lang)
        bench = mm_bench.BENCHES["makesense_ts"]
        request = {"rid": f"{item['id']}#{instruction}", "item": item, "instruction_id": instruction}
        return mm_bench.record_of(bench = bench, request = request, text = text, raw = text)

    def test_outcomes(self):
        segment = self.record(text = "Two three.")
        self.assertEqual(segment["outcome"], "segment")
        self.assertTrue(segment["verbatim"])
        self.assertEqual(segment["cer_vs_reference"], 0.0)
        whole = self.record(text = "One two three four five.")
        self.assertEqual(whole["outcome"], "whole")
        self.assertFalse(whole["verbatim"])
        empty = self.record(text = "")
        self.assertTrue(empty["empty"])
        self.assertEqual(empty["outcome"], "other")
        self.assertEqual(segment["window"]["start"], 1.0)

    def test_old_strict_rule(self):
        """旧的严格规则的各项放在 old_strict_rule 中，数值与改用边界容差规则之前相同。"""
        zh = ms_item(uid = "ZH_y_W000002", lang = "zh")
        zh["q"].update(text = "一二三四五", window_text = "二三")
        records = [
            self.record(text = "two three", instruction = "segment_en"),
            self.record(text = "one two three four five", instruction = "segment_zh"),
            self.record(text = "二三", instruction = "segment_en", item = zh),
            self.record(text = "二", instruction = "segment_zh", item = zh),
        ]
        summary = mm_bench.BENCHES["makesense_ts"].summarize(records = records)
        old = summary["old_strict_rule"]
        # 英语：参考 4 个词，错误 0 + 3 个插入 → 75%；中文：参考 4 个字，错误 0 + 1 个删除 → 25%；各语言平均 50%
        self.assertEqual(old["by_lang"]["en"]["rate"], 75.0)
        self.assertEqual(old["by_lang"]["zh"]["metric"], "cer")
        self.assertEqual(old["by_lang"]["zh"]["rate"], 25.0)
        self.assertEqual(old["rate"], 50.0)
        # 旧规则只答该段的比例：英语 1/2（另一条转写整段）、中文 1/2（"二" 与 "二三" 差一半，归为其他）→ 平均 50%
        self.assertEqual(old["segment_share"], 50.0)
        self.assertEqual(old["other_share"], 25.0)
        self.assertEqual(old["whole_share"], 25.0)
        self.assertEqual(old["by_instruction"]["segment_en"]["rate"], 0.0)
        self.assertEqual(old["by_instruction"]["segment_zh"]["by_lang"]["en"]["whole_share"], 100.0)
        self.assertEqual(old["by_window"]["in_range_proper"]["rate"], 50.0)
        self.assertEqual(old["by_window"]["fallback"], {"n": 0})
        self.assertNotIn("by_split", old)
        self.assertIn("旧的严格规则", old["rule"])
        # 旧规则的字段不在顶层，主指标为边界容差规则的
        for key in ("segment_share", "whole_share", "other_share", "verbatim_share", "empty_share", "rate", "by_window"):
            self.assertNotIn(key, summary)
        self.assertEqual(summary["score_metric"], "ok_share_proper")
        self.assertEqual(summary["n"], 4)
        self.assertEqual(summary["clips"], 2)
        self.assertEqual(summary["windows"]["out_of_range"], 0)
        # 窗口比例在范围外的片段归到旧规则的 fallback
        short = ms_item(uid = "EN_z_W000009")
        short["q"].update(in_range = False, proper = False)
        records.append(self.record(text = "two three", item = short))
        summary = mm_bench.BENCHES["makesense_ts"].summarize(records = records)
        self.assertEqual(summary["old_strict_rule"]["by_window"]["fallback"]["n"], 1)
        # 英语只答该段 2/3（各语言的比例先取两位小数，66.67）、中文 1/2 → 58.34%
        self.assertEqual(summary["old_strict_rule"]["segment_share"], 58.34)
        # 每种输入打分与汇总相同
        for name in mm_bench.MAKESENSE_BENCHES:
            self.assertEqual(mm_bench.BENCHES[name].summarize(records = records), summary)
        self.assertEqual(summary["windows"]["out_of_range"], 1)
        self.assertEqual(summary["windows"]["whole_clip_window"], 1)

    def test_record_fields(self):
        """预测中记下边界容差规则的判定（规则版本、三类之一、是否不计分）。"""
        record = self.record(text = "One two three four five.")
        self.assertEqual(record["boundary_rule"]["version"], makesense_ts.SCORE_RULE_VERSION)
        # X = 1.0、Y = 3.0：没有完全落在 (1.15, 2.85) 内的词，必须答出的退回窗口的全部词 two three；右侧只有 four five 两个词，不检查
        self.assertEqual(record["boundary_rule"]["outcome"], "ok")
        self.assertTrue(record["boundary_rule"]["required_fallback"])
        self.assertEqual(record["boundary_rule"]["checked_sides"], [])
        self.assertFalse(record["boundary_rule"]["excluded"])
        self.assertEqual(self.record(text = "")["boundary_rule"]["outcome"], "miss")
        self.assertEqual(self.record(text = "three")["boundary_rule"]["outcome"], "miss")


# 边界容差规则的测试用词：X = 2.0、Y = 5.0（窗口为 five 到 nine，起止 1.96、5.04）
RULE_BEFORE = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf"]
RULE_AFTER = ["hotel", "india", "juliet", "kilo", "lima", "mike", "november"]


def rule_tokens():
    tokens = [{"word": word, "start": round(0.25 * index, 2), "end": round(0.25 * index + 0.2, 2)} for index, word in enumerate(RULE_BEFORE)]
    tokens += [
        {"word": "five", "start": 1.96, "end": 2.3},  # 7：跨过 X
        {"word": "six", "start": 2.4, "end": 2.6},  # 8
        {"word": "seven", "start": 2.9, "end": 2.9},  # 9：长度为 0
        {"word": "eight", "start": 3.0, "end": 4.0},  # 10
        {"word": "nine", "start": 4.8, "end": 5.04},  # 11：跨过 Y
        {"word": "ten", "start": 5.1, "end": 5.1},  # 12：长度为 0，在窗口外、离 Y 不到 τ
    ]
    tokens += [{"word": word, "start": round(5.3 + 0.25 * index, 2), "end": round(5.5 + 0.25 * index, 2)} for index, word in enumerate(RULE_AFTER)]
    return tokens


def rule_q(tokens = None, start = 1.96, end = 5.04, first = 7, last = 11, lang = "en", proper = True):
    return {"lang": lang, "tokens": tokens or rule_tokens(), "start": start, "end": end, "first": first, "last": last, "proper": proper}


def brute_distance(reference, hypothesis):
    """逐格计算的半全局编辑距离（核对 numpy 的写法）。"""
    previous = [0] * (len(hypothesis) + 1)
    for row, unit in enumerate(reference, start = 1):
        current = [row] + [0] * len(hypothesis)
        for column, other in enumerate(hypothesis, start = 1):
            current[column] = min(previous[column] + 1, current[column - 1] + 1, previous[column - 1] + (unit != other))
        previous = current
    return min(previous)


class BoundaryRuleTest(unittest.TestCase):
    def test_units(self):
        # NFKC（全角转半角）、转小写，标点、符号与数字换成空格；英语按词
        self.assertEqual(makesense_ts.units(text = "Ｈｅｌｌｏ, World! It's 3 o'clock.", lang = "en"), ["hello", "world", "it", "s", "o", "clock"])
        self.assertEqual(makesense_ts.units(text = "$5 + cats=dogs", lang = "en"), ["cats", "dogs"])
        # 中文、日语、韩语按字，去掉空白；全角数字与标点也去掉
        self.assertEqual(makesense_ts.units(text = "你好，世界！２０２０年", lang = "zh"), ["你", "好", "世", "界", "年"])
        self.assertEqual(makesense_ts.units(text = "安녕 하세요.", lang = "ko"), ["安", "녕", "하", "세", "요"])
        self.assertEqual(makesense_ts.units(text = "ｶﾀｶﾅ、です。", lang = "ja"), ["カ", "タ", "カ", "ナ", "で", "す"])
        self.assertEqual(makesense_ts.units(text = " ,. ", lang = "en"), [])

    def test_contains(self):
        reference = "a b c d e f g h i j".split()
        # 整段出现在回答中间：距离 0；回答前后多出的内容不计
        self.assertEqual(makesense_ts.semiglobal_distance(reference = reference, hypothesis = ["x", "y"] + reference + ["z"]), 0)
        # 一个替换、一个删除、一个插入各算 1
        changed = "a b X d e g h i j".split()
        self.assertEqual(makesense_ts.semiglobal_distance(reference = reference, hypothesis = changed), 2)
        self.assertEqual(makesense_ts.semiglobal_distance(reference = reference, hypothesis = "a b c Y d e f g h i j".split()), 1)
        self.assertEqual(makesense_ts.semiglobal_distance(reference = reference, hypothesis = []), 10)
        # 编辑距离 / 参考长度低于 0.3 才算答出：2 / 10 答出，3 / 10 没有
        self.assertTrue(makesense_ts.contains(reference = reference, hypothesis = changed))
        self.assertFalse(makesense_ts.contains(reference = reference, hypothesis = "a b X d e g h i".split()))
        self.assertTrue(makesense_ts.contains(reference = [], hypothesis = []))
        self.assertFalse(makesense_ts.contains(reference = ["a"], hypothesis = []))
        # 与逐格计算相同（随机的短序列，含重复的单位）
        rng = random.Random(x = 7)
        for _ in range(300):
            ref = [rng.choice(seq = "abcd") for _ in range(rng.randint(a = 1, b = 7))]
            hyp = [rng.choice(seq = "abcde") for _ in range(rng.randint(a = 0, b = 12))]
            self.assertEqual(makesense_ts.semiglobal_distance(reference = ref, hypothesis = hyp), brute_distance(reference = ref, hypothesis = hyp))

    def test_select_words(self):
        words = makesense_ts.select_words(q = rule_q())
        self.assertEqual((words["x"], words["y"]), (2.0, 5.0))
        # 必须答出：完全落在 (2.15, 4.85) 内的 six、seven（长度为 0）、eight；跨过 X 的 five 与跨过 Y 的 nine 不在其中
        self.assertEqual(words["required"], [8, 9, 10])
        self.assertFalse(words["required_fallback"])
        # 边界词：five、nine，以及窗口外、离 Y 不到 τ 的长度为 0 的 ten
        self.assertEqual(words["boundary"], [7, 11, 12])
        # 不能答出：两侧离窗口最近的各 5 个词（左侧为 end < 1.85 的最后 5 个，右侧为 start > 5.15 的最前 5 个）
        self.assertEqual(words["before"], [2, 3, 4, 5, 6])
        self.assertEqual(words["after"], [13, 14, 15, 16, 17])
        # 容差变大时，离 X 更远的 golf（1.5–1.7）也成为边界词，不再是不能答出的词
        wide = makesense_ts.select_words(q = rule_q(), tau = 0.35)
        self.assertIn(6, wide["boundary"])
        self.assertEqual(wide["before"], [1, 2, 3, 4, 5])
        self.assertEqual(wide["required"], [8, 9, 10])
        # 没有完全落在 (X + τ, Y − τ) 内的词时，退回窗口的全部词
        narrow = makesense_ts.select_words(q = rule_q(
            start = 2.4,
            end = 2.6,
            first = 8,
            last = 8,
        ))
        self.assertEqual(narrow["required"], [8])
        self.assertTrue(narrow["required_fallback"])
        self.assertEqual(narrow["boundary"], [7, 8])

    def test_judge(self):
        def outcome(text, q = None):
            return makesense_ts.judge(q = q or rule_q(), lang = "en", hypothesis = text)["outcome"]

        self.assertEqual(outcome(text = "Six, seven, eight."), "ok")
        # 边界词答不答都可以
        self.assertEqual(outcome(text = "five six seven eight nine ten"), "ok")
        # 带出一侧紧邻的词：左侧 5 个词中 4 个连续答出（编辑距离 1 / 5）算答出
        verdict = makesense_ts.judge(q = rule_q(), lang = "en", hypothesis = "delta echo foxtrot golf five six seven eight")
        self.assertEqual((verdict["outcome"], verdict["leak_side"]), ("leak", "before"))
        self.assertEqual(verdict["checked_sides"], ["before", "after"])
        self.assertEqual(outcome(text = "six seven eight nine ten hotel india juliet kilo lima"), "leak")
        # 只带出一侧的两个词（编辑距离 3 / 5）不算
        self.assertEqual(outcome(text = "foxtrot golf six seven eight"), "ok")
        # 漏掉必须找到的词（1 / 3 不低于 0.3）、空回答、翻译都算没找到
        self.assertEqual(outcome(text = "six eight"), "miss")
        self.assertEqual(outcome(text = " \n "), "miss")
        self.assertEqual(outcome(text = "六七八"), "miss")
        # 一侧不到 3 个单位时不检查：英语左侧只有 2 个词
        tokens = [
            {"word": "alpha", "start": 0.0, "end": 0.3},
            {"word": "bravo", "start": 0.4, "end": 0.7},
            {"word": "six", "start": 1.0, "end": 1.4},
            {"word": "seven", "start": 1.5, "end": 1.9},
        ]
        short = rule_q(
            tokens = tokens,
            start = 1.0,
            end = 1.9,
            first = 2,
            last = 3,
        )
        self.assertEqual(makesense_ts.judge(q = short, lang = "en", hypothesis = "x")["checked_sides"], [])
        self.assertEqual(outcome(text = "alpha bravo six seven", q = short), "ok")
        # 中文按字数：左侧 2 个词共 4 个字，要检查
        zh_tokens = [
            {"word": "你好", "start": 0.0, "end": 0.3},
            {"word": "世界", "start": 0.4, "end": 0.7},
            {"word": "今天", "start": 1.0, "end": 1.4},
            {"word": "下雨", "start": 1.5, "end": 1.9},
        ]
        zh = rule_q(
            tokens = zh_tokens,
            start = 1.0,
            end = 1.9,
            first = 2,
            last = 3,
            lang = "zh",
        )
        verdict = makesense_ts.judge(q = zh, lang = "zh", hypothesis = "你好世界，今天下雨。")
        self.assertEqual((verdict["outcome"], verdict["checked_sides"]), ("leak", ["before"]))
        self.assertEqual(makesense_ts.judge(q = zh, lang = "zh", hypothesis = "今天下雨")["outcome"], "ok")

    def test_exclusion(self):
        q = rule_q()
        # 最后一个词的终点为 7.0 秒：超出音频长度 0.5 秒以上才不计分
        self.assertFalse(makesense_ts.overflows(q = q, duration = 6.5))
        self.assertTrue(makesense_ts.overflows(q = q, duration = 6.4))
        self.assertFalse(makesense_ts.overflows(q = q, duration = 7.2))

    def test_main_score(self):
        """主指标为找到该段的比例（窗口正常、计分的题）；三类的比例按条数合计；不计分的片段单独计数。"""
        bench = mm_bench.BENCHES["makesense_ts"]

        def item(uid, lang = "en", duration = 7.2, proper = True, seen = False, tokens = None):
            q = {**rule_q(tokens = tokens, lang = lang, proper = proper), "uid": uid, "text": "", "window_text": "six seven eight", "coverage": 0.4, "in_range": True}
            return {"id": f"{lang}/{uid}", "media": {"audio": {"path": "/p/a.flac", "duration": duration}}, "q": q, "meta": {"lang": lang, "seen": seen}}

        zh_tokens = [{**token, "word": word} for token, word in zip(rule_tokens(), "甲乙丙丁戊己庚五六七八九十子丑寅卯辰巳午")]
        items_texts = [
            (item(uid = "a"), ("six seven eight", "golf five six seven eight nine ten hotel india juliet kilo lima")),
            (
                item(
                    uid = "b",
                    lang = "zh",
                    seen = True,
                    tokens = zh_tokens,
                ),
                ("六七八", ""),
            ),
            (item(uid = "c", proper = False), ("six seven eight", "six seven eight")),
            (item(uid = "d", duration = 6.0), ("six seven eight", "six seven eight")),
        ]
        records = []
        for entry, texts in items_texts:
            for request, text in zip(bench.requests(items = [entry]), texts):
                records.append(mm_bench.record_of(
                    bench = bench,
                    request = request,
                    text = text,
                    raw = text,
                ))
        summary = bench.summarize(records = records)
        # d 的词级时间戳超出音频长度（7.0 > 6.0 + 0.5），两条回答不计分
        self.assertEqual(summary["excluded"], {"clips": 1, "answers": 2, "item_ids": ["en/d"]})
        self.assertEqual((summary["n"], summary["scored"], summary["clips"]), (8, 6, 4))
        # 主指标：a、b 的 4 条中找到该段 2 条（a 的中文提问带出右侧，b 的中文提问为空）→ 50%
        self.assertEqual(summary["score"], 50.0)
        self.assertEqual(summary["score_n"], 4)
        self.assertEqual(summary["score_metric"], "ok_share_proper")
        self.assertEqual(summary["proper"], {"n": 4, "ok_share": 50.0, "leak_share": 25.0, "miss_share": 25.0})
        self.assertEqual(summary["score_rule"], makesense_ts.SCORE_RULE)
        self.assertEqual(summary["score_rule"]["tau"], 0.15)
        # 全部计分的 6 条：ok 4、leak 1、miss 1
        self.assertEqual((summary["ok_share"], summary["leak_share"], summary["miss_share"]), (66.67, 16.67, 16.67))
        self.assertEqual(summary["empty_answers"], 1)
        self.assertEqual(list(summary["by_lang"]), ["zh", "en"])
        self.assertEqual(summary["by_lang"]["en"]["n"], 4)
        self.assertEqual(summary["by_lang"]["en"]["ok_share"], 75.0)
        self.assertEqual(summary["by_lang"]["en"]["proper"]["ok_share"], 50.0)
        self.assertEqual(summary["by_lang"]["zh"]["proper"], {"n": 2, "ok_share": 50.0, "leak_share": 0.0, "miss_share": 50.0})
        self.assertEqual(summary["by_instruction"]["segment_en"]["proper"]["ok_share"], 100.0)
        self.assertEqual(summary["by_instruction"]["segment_zh"]["ok_share"], 33.33)
        self.assertEqual(summary["by_instruction"]["segment_zh"]["proper"]["ok_share"], 0.0)
        self.assertEqual(summary["by_split"]["seen"]["n"], 2)
        self.assertEqual(summary["by_split"]["held_out"]["proper"]["ok_share"], 50.0)
        # 旧的严格规则用全部 8 条
        self.assertEqual(summary["old_strict_rule"]["by_instruction"]["segment_en"]["n"], 4)


class WindowTest(unittest.TestCase):
    def tokens(self, count = 10, step = 1.0):
        return [{"word": f"w{index}", "start": index * step, "end": (index + 1) * step} for index in range(count)]

    def test_window_in_range(self):
        tokens = self.tokens()
        for key in ("0-a", "0-b", "0-c", "1-a"):
            window = makesense_ts.pick_window(tokens = tokens, duration = 10.0, low = 0.3, high = 0.6, key = key)
            self.assertTrue(0.3 <= window["coverage"] <= 0.6)
            self.assertEqual(window["start"], tokens[window["first"]]["start"])
            self.assertEqual(window["end"], tokens[window["last"]]["end"])
            self.assertTrue(window["in_range"])
            self.assertTrue(window["proper"])
        first = makesense_ts.pick_window(tokens = tokens, duration = 10.0, low = 0.3, high = 0.6, key = "0-a")
        again = makesense_ts.pick_window(tokens = tokens, duration = 10.0, low = 0.3, high = 0.6, key = "0-a")
        self.assertEqual(first, again)
        picks = {makesense_ts.pick_window(tokens = tokens, duration = 10.0, low = 0.3, high = 0.6, key = f"0-{n}")["first"] for n in range(20)}
        self.assertGreater(len(picks), 1)

    def test_short_clips(self):
        # 只有一个词、占片段的 10%：没有在范围内的窗口，取最近的，记下超出范围、含全部词
        window = makesense_ts.pick_window(tokens = [{"word": "hi", "start": 0.0, "end": 0.5}], duration = 5.0, low = 0.3, high = 0.6, key = "k")
        self.assertFalse(window["in_range"])
        self.assertFalse(window["proper"])
        self.assertEqual(window["coverage"], 0.1)
        # 两个词各占 10%、25%，合起来 35%：在范围内的窗口只有含全部词的那个
        tokens = [{"word": "a", "start": 0.0, "end": 0.5}, {"word": "b", "start": 0.5, "end": 1.75}]
        window = makesense_ts.pick_window(tokens = tokens, duration = 5.0, low = 0.3, high = 0.6, key = "k")
        self.assertTrue(window["in_range"])
        self.assertEqual((window["first"], window["last"]), (0, 1))
        self.assertFalse(window["proper"])
        # 长度为 0 的词不单独成窗；全部长度为 0 时报错
        tokens = [{"word": "a", "start": 1.0, "end": 1.0}, {"word": "b", "start": 1.0, "end": 3.0}]
        window = makesense_ts.pick_window(tokens = tokens, duration = 5.0, low = 0.3, high = 0.6, key = "k")
        self.assertEqual(window["end"], 3.0)
        with self.assertRaises(ValueError):
            makesense_ts.pick_window(tokens = [{"word": "a", "start": 1.0, "end": 1.0}], duration = 5.0, low = 0.3, high = 0.6, key = "k")

    def test_helpers(self):
        self.assertEqual(makesense_ts.parse_window(text = "0.3,0.6"), (0.3, 0.6))
        for bad in ("0.6,0.3", "0,0.5", "0.3", "0.3,1.2"):
            with self.assertRaises(ValueError):
                makesense_ts.parse_window(text = bad)
        self.assertEqual(makesense_ts.join_words(words = ["二", "三"], lang = "zh"), "二三")
        self.assertEqual(makesense_ts.join_words(words = ["two", "three"], lang = "en"), "two three")
        self.assertEqual(makesense_ts.interleave(groups = [[1, 2, 3], ["a"], [10, 20]]), [1, "a", 10, 2, 20, 3])


class HeldOutTest(unittest.TestCase):
    def test_trained_and_split(self):
        with tempfile.TemporaryDirectory() as root:
            manifest = Path(root) / "manifest.jsonl"
            lines = [
                {"sample_id": "real-makesense_emilia-en-EN_a_W000001", "source": "Emilia (MakeSense Qwen3-ASR)"},
                {"sample_id": "real-makesense_emilia-zh-ZH_-b_W000002", "source": "Emilia (MakeSense Qwen3-ASR)"},
                {"sample_id": "real-cv-en-EN_c_W000003", "source": "Common Voice"},
            ]
            manifest.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding = "utf-8")
            trained = makesense_ts.trained_uids(manifest = manifest)
        self.assertEqual(trained, {"en": {"EN_a_W000001"}, "zh": {"ZH_-b_W000002"}})
        uids = ["EN_a_W000001", "EN_d_W000004", "EN_c_W000003", "EN_e W5"]
        # uid 中的空格在 sample_id 中写成下划线（safe_id）
        clips = makesense_ts.split_clips(uids = uids, trained = trained["en"] | {"EN_e_W5"}, seen_per_lang = 0, seed = 0, lang = "en")
        self.assertEqual(clips, [("EN_c_W000003", False), ("EN_d_W000004", False)])
        seen = makesense_ts.split_clips(uids = uids, trained = trained["en"] | {"EN_e_W5"}, seen_per_lang = 1, seed = 0, lang = "en")
        self.assertEqual(seen[:2], clips)
        self.assertEqual(len(seen), 3)
        self.assertTrue(seen[2][1])
        self.assertEqual(seen, makesense_ts.split_clips(uids = list(reversed(uids)), trained = trained["en"] | {"EN_e_W5"}, seen_per_lang = 1, seed = 0, lang = "en"))
        many = makesense_ts.split_clips(uids = uids, trained = trained["en"] | {"EN_e_W5"}, seen_per_lang = 9, seed = 0, lang = "en")
        self.assertEqual(sum(1 for _, flag in many if flag), 2)


def write_wave(path: Path, seconds: float, rate: int = 24000):
    import numpy as np
    import soundfile as sf

    path.parent.mkdir(parents = True, exist_ok = True)
    sf.write(file = str(path), data = np.zeros(int(seconds * rate), dtype = np.float32), samplerate = rate)


@unittest.skipUnless(HAS_AUDIO_TOOLS, "准备音频需要 soundfile 与 ffmpeg")
class PrepareTest(unittest.TestCase):
    def test_makesense(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            data = root / "Emilia"
            extra = root / "Extra"
            rows = {
                "EN": [("EN_a_W1", "One two three four five.", 5), ("EN_b_W2", "Six seven eight nine ten.", 5)],
                "ZH": [("ZH_c_W3", "一二三四五六", 6)],
                # 只有一个长度为 0 的词：问不出时间段，不评测
                "JA": [("JA_d_W4", "う", 1)],
                "KO": [],
            }
            for code, entries in rows.items():
                (data / "transcription" / code).mkdir(parents = True)
                lines = []
                for uid, text, count in entries:
                    words = text.rstrip(".").split() if code == "EN" else list(text)
                    tokens = [{"word": word, "start": 0.5 + index, "end": 1.5 + index} for index, word in enumerate(words)]
                    if code == "JA":
                        tokens = [{"word": text, "start": 0.0, "end": 0.0}]
                    lines.append(json.dumps({"uid": uid, "text": text, "tokens": tokens}, ensure_ascii = False))
                    # 一部分音频在另一个同结构目录
                    write_wave(path = (extra if uid == "ZH_c_W3" else data) / "audio" / code / f"{uid}.wav", seconds = count + 1.0)
                (data / "transcription" / code / "part0.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""), encoding = "utf-8")
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps({"sample_id": "real-makesense_emilia-en-EN_b_W2"}) + "\n", encoding = "utf-8")
            args = SimpleNamespace(
                prep_root = root / "prep",
                speech_ifeval_data = None,
                makesense_root = data,
                makesense_audio_roots = str(extra),
                train_manifest = manifest,
                makesense_seen_per_lang = 0,
                makesense_window = "0.3,0.6",
                makesense_seed = 0,
            )
            mm_prepare.prepare(
                name = "makesense_ts",
                data_root = root,
                prep_root = args.prep_root,
                raw_root = root / "raw",
                workers = 1,
                log = lambda message: None,
                options = mm_prepare.extra_options(args = args),
            )
            items = mm_prepare.read_items(prep_dir = args.prep_root / "makesense_ts")
            # 只取没有进入训练的片段（EN_b_W2 在清单中），四种语言轮流
            self.assertEqual([item["id"] for item in items], ["en/EN_a_W1", "zh/ZH_c_W3"])
            skipped = json.loads((args.prep_root / "makesense_ts" / "skipped.json").read_text(encoding = "utf-8"))
            self.assertEqual([row["id"] for row in skipped], ["ja/JA_d_W4"])
            for item in items:
                q = item["q"]
                self.assertTrue(Path(item["media"]["audio"]["path"]).exists())
                self.assertAlmostEqual(item["media"]["audio"]["duration"], q["words"] + 1.0, places = 2)
                self.assertTrue(0.3 <= q["coverage"] <= 0.6)
                self.assertFalse(item["meta"]["seen"])
            # 词级时间戳原样保存（makesense_ts_json 写进提示）
            self.assertEqual(items[0]["q"]["tokens"], [{"word": word, "start": 0.5 + index, "end": 1.5 + index} for index, word in enumerate(["One", "two", "three", "four", "five"])])
            self.assertTrue(mm_local.prepared(args = args, prep = "makesense_ts", limit = None))
            done = json.loads((args.prep_root / "makesense_ts" / mm_prepare.DONE).read_text())
            self.assertEqual(done["config"]["window"], [0.3, 0.6])
            self.assertEqual(done["config"]["item_version"], mm_prepare.MAKESENSE_ITEM_VERSION)
            # 旧的准备结果（config 中没有题目写法的版本，题目中没有 tokens）视为没有准备好，会重新准备
            old = {**done, "config": {key: value for key, value in done["config"].items() if key != "item_version"}}
            (args.prep_root / "makesense_ts" / mm_prepare.DONE).write_text(json.dumps(old))
            self.assertFalse(mm_local.prepared(args = args, prep = "makesense_ts", limit = None))
            (args.prep_root / "makesense_ts" / mm_prepare.DONE).write_text(json.dumps(done))
            # 设置不同（窗口比例、见过的片段数）时视为没有准备好
            self.assertFalse(mm_local.prepared(args = SimpleNamespace(**{**vars(args), "makesense_window": "0.2,0.5"}), prep = "makesense_ts", limit = None))
            self.assertFalse(mm_local.prepared(args = SimpleNamespace(**{**vars(args), "makesense_seen_per_lang": 1}), prep = "makesense_ts", limit = None))
            flags = mm_local.extra_prepare_flags(args = args)
            self.assertIn("--makesense-window", flags)
            self.assertNotIn("--speech-ifeval-data", flags)

    def test_speech_ifeval(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            source = root / mm_prepare.SOURCES["speech_ifeval"]
            audio = root / "audios"
            write_wave(path = audio / "ASR" / "a.flac", seconds = 1.0)
            write_wave(path = audio / "GR" / "b.wav", seconds = 2.0)
            source.mkdir()
            with tarfile.open(name = str(source / "audios.tar"), mode = "w") as handle:
                handle.add(name = str(audio), arcname = "audios")
            eval_data = root / "eval_data"
            eval_data.mkdir()
            base = {"textual_audio": "[00:00:00 - 00:00:01] hi", "dataset": "ASR"}
            closed = [
                {**base, "id": 0, "audio_filepath": "ASR/a.flac", "instruction": "Say it.\nUse capitals.", "metric": "wer", "label": "HI", "instruction_id_list": ["change_case:english_capital"], "kwargs": [{}]},
                {**base, "id": 1, "audio_filepath": "GR/b.wav", "instruction": "Gender?\nUse lowercase.", "metric": "accuracy", "label": "male", "instruction_id_list": ["change_case:english_lowercase"], "kwargs": [{}]},
            ]
            creative = [{**base, "id": 934, "key": "k", "audio_filepath": "GR/b.wav", "instruction": "Write 3 bullets.", "metric": "open", "instruction_id_list": ["detectable_format:number_bullet_lists"], "kwargs": [{"num_bullets": 3}]}]
            cot = [{**base, "audio_filepath": "ASR/a.flac", "instruction": "Why?\nThink step by step.", "metric": "cot"}]
            for name, rows in (("closed_ended_questions.jsonl", closed), ("creative_writing.jsonl", creative), ("chain-of-thought.jsonl", cot)):
                (eval_data / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding = "utf-8")
            mm_prepare.prepare(
                name = "speech_ifeval",
                data_root = root,
                prep_root = root / "prep",
                raw_root = root / "raw",
                workers = 1,
                log = lambda message: None,
                options = {"speech_ifeval_data": eval_data},
            )
            items = mm_prepare.read_items(prep_dir = root / "prep" / "speech_ifeval")
            # 三个部分轮流排列；音频扩展名换成 .flac，解压目录用完删除
            self.assertEqual([item["id"] for item in items], ["closed_ended/0000", "creative_writing/0000", "chain_of_thought/0000", "closed_ended/0001"])
            self.assertTrue(items[0]["media"]["audio"]["path"].endswith("audio/ASR/a.flac"))
            self.assertTrue(items[1]["media"]["audio"]["path"].endswith("audio/GR/b.flac"))
            self.assertAlmostEqual(items[1]["media"]["audio"]["duration"], 2.0, places = 2)
            self.assertEqual(items[2]["q"]["instruction_id_list"], [])
            self.assertEqual(items[1]["q"]["kwargs"], [{"num_bullets": 3}])
            self.assertFalse((root / "raw" / "speech_ifeval").exists())
            done = json.loads((root / "prep" / "speech_ifeval" / mm_prepare.DONE).read_text())
            self.assertEqual(done["config"], {"speech_ifeval_data": str(eval_data)})


class SummaryTest(unittest.TestCase):
    def test_extra_plan(self):
        plan = mm_local.load_plan(path = mm_local.REPO / "pipeline" / "eval" / "mm_plan_t72_extra.json")
        self.assertEqual(sorted({name for _, name, _ in plan}), sorted(mm_bench.EXTRA_BENCHES))
        self.assertEqual(len(plan), 10 + 12)
        self.assertEqual([item for item in plan if item[1] == "speech_ifeval_cascade"], [("ref", "speech_ifeval_cascade", "nothink"), ("ref", "speech_ifeval_cascade", "think")])
        # 时间段提问的三种变体：纯文字用 ref（原始 Qwen3.5-2B）与 #80 最后一步，音频加时间戳与带参考答案的只用 #80 最后一步
        run = "c-frmix-kl32tail-lr1e-6-full@317483"
        self.assertEqual(
            [item for item in plan if item[1] == "makesense_ts_audiojson_answer"],
            [(run, "makesense_ts_audiojson_answer", "nothink"), (run, "makesense_ts_audiojson_answer", "think")],
        )
        self.assertEqual(
            mm_local.select_plan(plan = plan, benches = "makesense_ts_audiojson_answer", models = run),
            [(run, "makesense_ts_audiojson_answer", "nothink"), (run, "makesense_ts_audiojson_answer", "think")],
        )
        self.assertIn("makesense_ts_audiojson_answer", mm_bench.EXTRA_BENCHES)
        self.assertEqual(
            [item for item in plan if item[1] == "makesense_ts_json"],
            [("ref", "makesense_ts_json", "nothink"), ("ref", "makesense_ts_json", "think"), (run, "makesense_ts_json", "nothink"), (run, "makesense_ts_json", "think")],
        )
        self.assertEqual(
            [item for item in plan if item[1] == "makesense_ts_audiojson"],
            [(run, "makesense_ts_audiojson", "nothink"), (run, "makesense_ts_audiojson", "think")],
        )
        self.assertEqual(
            mm_local.select_plan(plan = plan, benches = "makesense_ts_audiojson"),
            [(run, "makesense_ts_audiojson", "nothink"), (run, "makesense_ts_audiojson", "think")],
        )
        chosen = mm_local.select_plan(plan = plan, benches = "makesense_ts_json,makesense_ts_audiojson")
        self.assertEqual(chosen, [
            ("ref", "makesense_ts_json", "nothink"),
            (run, "makesense_ts_json", "nothink"),
            (run, "makesense_ts_audiojson", "nothink"),
            ("ref", "makesense_ts_json", "think"),
            (run, "makesense_ts_json", "think"),
            (run, "makesense_ts_audiojson", "think"),
        ])
        ordered = mm_local.select_plan(plan = plan)
        # 先全部非思考，再全部思考；同一模式内级联参照在语音输入之前
        names = [name for _, name, mode in ordered if mode == "nothink"]
        self.assertLess(names.index("speech_ifeval_cascade"), names.index("speech_ifeval"))
        self.assertTrue(all(mode == "nothink" for _, _, mode in ordered[:9]))
        self.assertLess(names.index("makesense_ts_json"), names.index("makesense_ts_audiojson"))
        with tempfile.TemporaryDirectory() as root:
            bad = Path(root) / "bad.json"
            bad.write_text(json.dumps({"cpt-proj-2b@317483": {"ifeval": ["nothink"]}}))
            with self.assertRaises(SystemExit):
                mm_local.load_plan(path = bad)

    def test_summary_tables(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)

            def write(label, name, summary):
                path = mm_local.item_dir(out_root = out, label = label, name = name, mode = summary["mode"])
                path.mkdir(parents = True)
                (path / "summary.json").write_text(json.dumps({"max_tokens": 81920, **summary}))

            write(label = "ref", name = "ifeval", summary = {"mode": "nothink", "score": 61.0, "inst_strict": 70.5, "prompt_loose": 64.0, "inst_loose": 73.0, "n": 541})
            cascade_parts = {"closed_ended": 90.0, "creative_writing": 80.0, "chain_of_thought": None}
            write(label = "ref", name = "speech_ifeval_cascade", summary = {"mode": "nothink", "score": 85.0, "parts": cascade_parts, "scored_parts": ["closed_ended", "creative_writing"], "n": 1533})
            write(label = "ref", name = "speech_ifeval", summary = {"mode": "nothink", "score": 50.0, "parts": {"closed_ended": 40.0, "creative_writing": 60.0, "chain_of_thought": None}, "n": 1533})
            run = "c-frmix-kl32tail-lr1e-6-full@317483"
            write(label = run, name = "speech_ifeval", summary = {"mode": "nothink", "score": 68.0, "parts": {"closed_ended": 66.0, "creative_writing": 70.0, "chain_of_thought": None}, "n": 1533})
            makesense = {
                "mode": "think",
                "score": 40.0,
                "score_metric": "ok_share_proper",
                "score_rule": dict(makesense_ts.SCORE_RULE),
                "ok_share": 45.0,
                "leak_share": 25.0,
                "miss_share": 30.0,
                "excluded": {"clips": 3, "answers": 6, "item_ids": []},
                "by_instruction": {"segment_en": {"proper": {"ok_share": 44.0}}, "segment_zh": {"proper": {"ok_share": 36.0}}},
                "by_split": {"held_out": {"proper": {"ok_share": 41.0}}, "seen": {"proper": {"ok_share": 39.0}}},
                "old_strict_rule": {"segment_share": 1.5, "rate": 61.5},
                "n": 214,
            }
            write(label = run, name = "makesense_ts", summary = makesense)
            write(label = "ref", name = "makesense_ts_json", summary = {**makesense, "mode": "nothink", "score": 12.0})
            write(label = run, name = "makesense_ts_json", summary = {**makesense, "mode": "nothink", "score": 10.0})
            # 还没有按现在的规则重算汇总的结果不与新规则的数值混在一起
            write(label = run, name = "makesense_ts_audiojson", summary = {"mode": "nothink", "score": 0.5, "score_metric": "segment_share", "n": 608})
            plan = mm_local.load_plan(path = mm_local.REPO / "pipeline" / "eval" / "mm_plan_t72_extra.json")
            table, data = mm_local.summary_table(out_root = out, plan = plan)
            self.assertIn("第三批项目（IFEval、Speech-IFEval、时间段提问）", table)
            text = table.split("## 纯文字")[1].split("## Speech-IFEval 遗忘率")[0]
            self.assertIn("| 评测集 | 模式 | 主指标 | 原始 Qwen3.5-2B | #80（c-frmix 回放，语言模型峰值学习率 1e-6）第 317,483 步 |", text)
            self.assertIn("| ifeval | 非思考 | prompt 级 strict（%） | 61.0 | — |", text)
            self.assertIn("| ifeval（instruction 级 strict） | 非思考 | 照做的指令比例（%） | 70.5 | — |", text)
            self.assertIn("| speech_ifeval_cascade | 非思考 | IFrate（已打分部分遵循率的平均，%） | 85.0 | 不评测 |", text)
            self.assertIn("| speech_ifeval_cascade（closed_ended） | 非思考 |", text)
            # 没有打分的 chain_of_thought 不列分项
            self.assertNotIn("chain_of_thought） |", table)
            audio = table.split("## 语音与音视频")[1].split("## 纯文字")[0]
            # 主指标为边界容差规则下找到该段的比例（窗口正常的题）；分项为三类的比例、按提问与训练清单分开的主指标、旧的严格规则
            metric = "找到该段的比例（窗口正常的题）（边界容差规则，%，越高越好）"
            self.assertIn(f"| makesense_ts | 思考 | {metric} | — | 40.0 |", audio)
            self.assertIn("| makesense_ts（全部计分的题：找到该段） | 思考 | 找到该段的比例（%） | — | 45.0 |", audio)
            self.assertIn("| makesense_ts（全部计分的题：带出窗口外内容） | 思考 | 找到该段、也找到窗口外紧挨的词的比例（%） | — | 25.0 |", audio)
            self.assertIn("| makesense_ts（全部计分的题：没找到该段） | 思考 | 没找到该段的比例（%，含空回答） | — | 30.0 |", audio)
            self.assertIn("| makesense_ts（英文提问） | 思考 | 找到该段的比例（窗口正常的题）（%） | — | 44.0 |", audio)
            self.assertIn("| makesense_ts（不在训练清单中的片段） | 思考 | 找到该段的比例（窗口正常的题）（%） | — | 41.0 |", audio)
            self.assertIn("| makesense_ts（旧的严格规则：只答该段） | 思考 |", audio)
            self.assertIn("| makesense_ts（旧的严格规则：该段错误率） | 思考 | 旧的严格规则：回答对窗口内文字的 WER / CER（各语言平均，%，越低越好） | — | 61.5 |", audio)
            self.assertIn("| makesense_ts（旧的严格规则：只答该段） | 思考 | 旧的严格规则下只答该段的比例：", audio)
            # 边界容差规则的旧写法不再出现（旧的严格规则的「只答该段」照旧）
            for old in ("只答出该段", "多答窗口外", "没答出该段", "窗口不含全部词的题"):
                self.assertNotIn(old, table)
            # 音频加时间戳只计划了 #80 最后一步
            self.assertIn(f"| makesense_ts_audiojson | 非思考 | {metric} | 不评测 | 0.5 |", audio)
            # 带参考答案的也只计划了 #80 最后一步，还没有结果
            self.assertIn(f"| makesense_ts_audiojson_answer | 思考 | {metric} | 不评测 | — |", audio)
            self.assertIn(f"| makesense_ts_json | 非思考 | {metric} | 12.0 | 10.0 |", text)
            self.assertEqual(data["makesense_ts@think:old_strict_rule.rate"], {run: 61.5})
            # 各模型与输入放在一起的表：行名写明模型与输入（只有文字时 ref 是原始 Qwen3.5-2B，音频输入中是 #80 起点）
            compare = table.split("## 时间段提问（四种输入）")[1]
            self.assertIn("τ = 0.15 秒", compare)
            self.assertIn("词级时间戳超出音频长度 0.5 秒以上的片段不计分，这些结果中有 3 个片段、6 条回答。", compare)
            self.assertIn("回答里能找到该段原文、且找不到窗口外紧挨的词即算找到；分析、解释等其他文字不计入判断。", compare)
            self.assertIn("主指标为找到该段的比例（窗口正常的题），窗口正常指窗口不含片段的全部词", compare)
            header = (
                "| 模型与输入 | 评测集 | 模式 | 主指标：找到该段的比例（窗口正常的题）（%） | 找到该段（全部计分的题，%） | "
                "带出窗口外内容（全部计分的题，%） | 没找到该段（全部计分的题，%） |"
            )
            self.assertIn(header, compare)
            rows = [line for line in compare.splitlines() if line.startswith("| ") and line != header and not line.startswith("| ---")]
            self.assertEqual([row.split(" | ")[0] + " | " + row.split(" | ")[2] for row in rows], [
                "| 原始 Qwen3.5-2B 只读词级时间戳 JSON（没有音频） | 非思考",
                "| 原始 Qwen3.5-2B 只读词级时间戳 JSON（没有音频） | 思考",
                "| #80 最后一步只读词级时间戳 JSON（没有音频） | 非思考",
                "| #80 最后一步只读词级时间戳 JSON（没有音频） | 思考",
                "| #80 最后一步只听音频 | 非思考",
                "| #80 最后一步只听音频 | 思考",
                "| #80 最后一步听音频并读词级时间戳 JSON | 非思考",
                "| #80 最后一步听音频并读词级时间戳 JSON | 思考",
                "| #80 最后一步听音频并读词级时间戳 JSON 和参考答案 | 非思考",
                "| #80 最后一步听音频并读词级时间戳 JSON 和参考答案 | 思考",
                "| #80 起点只听音频 | 非思考",
                "| #80 起点只听音频 | 思考",
            ])
            self.assertIn("| #80 最后一步只听音频 | makesense_ts | 思考 | 40.0 | 45.0 | 25.0 | 30.0 |", compare)
            self.assertIn("| 原始 Qwen3.5-2B 只读词级时间戳 JSON（没有音频） | makesense_ts_json | 非思考 | 12.0 | 45.0 | 25.0 | 30.0 |", compare)
            self.assertIn("| #80 起点只听音频 | makesense_ts | 非思考 | — | — | — | — |", compare)
            self.assertIn("| #80 最后一步听音频并读词级时间戳 JSON 和参考答案 | makesense_ts_audiojson_answer | 思考 | — | — | — | — |", compare)
            self.assertIn("\"Reference answer: …\"", compare)
            self.assertIn("「参考答案：…」", compare)
            self.assertIn("| #80 最后一步听音频并读词级时间戳 JSON | makesense_ts_audiojson | 非思考 | 旧写法（segment_share），未重算 | — | — | — |", compare)
            # 表下写明各简称是什么模型
            self.assertIn("- #80 起点（标签 ref）即「#80 起点（原始语言模型 + 只训练 2,700 步的 projector）」：", compare)
            self.assertIn("- 原始 Qwen3.5-2B（标签 ref）：原始的 Qwen3.5-2B（输入只有文字", compare)
            self.assertIn(f"- #80 最后一步（标签 {run}）即「#80（c-frmix 回放，语言模型峰值学习率 1e-6）第 317,483 步」：", compare)
            self.assertNotIn("tsaudio", table)
            forgetting = table.split("## Speech-IFEval 遗忘率")[1]
            delta_ref = round(100 * (50.0 - 85.0) / 85.0, 2)
            delta_run = round(100 * (68.0 - 85.0) / 85.0, 2)
            self.assertIn(f"| 非思考 | 85.0（closed_ended、creative_writing） | 50.0（Δ {delta_ref}%） | 68.0（Δ {delta_run}%） |", forgetting)
            self.assertEqual(data["speech_ifeval@nothink:delta"], {"ref": delta_ref, run: delta_run})
            self.assertEqual(data["ifeval@nothink:inst_strict"], {"ref": 70.5})
            # --summary-only 重写汇总表与 summary.json（纯文字一组的模型名）
            args = SimpleNamespace(out_root = out)
            mm_local.write_summary(args = args, plan = plan)
            saved = json.loads((out / "summary.json").read_text(encoding = "utf-8"))
            self.assertEqual(saved["models"]["text"]["ref"], "原始 Qwen3.5-2B")
            self.assertIn("## Speech-IFEval 遗忘率", (out / "summary.md").read_text(encoding = "utf-8"))

    def test_makesense_rebuild(self):
        """旧写法的结果（主指标为旧规则的只答该段比例，或更早的该段错误率）：汇总前按 predictions.jsonl 中的回答与准备的题目
        重新打分、重算汇总，不改 predictions.jsonl，其余字段不变；重复运行不再改动（summary.json、summary.md 与汇总表都相同）。"""
        bench = mm_bench.variant(name = "makesense_ts", mode = "nothink")
        zh = ms_item(uid = "ZH_y_W000002", lang = "zh")
        zh["q"].update(text = "一二三四五", window_text = "二三")
        # 第三个片段的词级时间戳超出音频长度（4.4 > 3.0 + 0.5），不计分
        late = ms_item(uid = "EN_late_W000003")
        late["media"]["audio"]["duration"] = 3.0
        items = [ms_item(), zh, late]
        texts = {ms_item()["id"]: ("two three", "three four"), zh["id"]: ("two three", ""), late["id"]: ("two three", "two three")}
        records = []
        for item in items:
            for request, text in zip(bench.requests(items = [item]), texts[item["id"]]):
                records.append(mm_bench.record_of(
                    bench = bench,
                    request = request,
                    text = text,
                    raw = text,
                    extra = {"new_tokens": 3},
                ))
        expected = bench.summarize(records = records)
        # 改用边界容差规则之前写出的预测与汇总：预测中没有 boundary_rule，汇总的主指标为旧规则的 segment_share
        for record in records:
            del record["boundary_rule"]
        strict = expected["old_strict_rule"]
        previous = {
            "bench": "makesense_ts", "mode": "nothink", "model": "ref",
            "score": strict["segment_share"], "score_metric": "segment_share", "n": 6, "clips": 3,
            **{key: value for key, value in strict.items() if key != "rule"},
            "windows": expected["windows"],
            "minutes": 1.8, "max_tokens": 81920, "unfinished_thinking": 0,
            "rebuilt": {"at": "2026-12-13 01:40:00", "from": "predictions.jsonl", "previous_score": 61.5, "previous_metric": "rate"},
        }
        # 更早的写法（score 为该段错误率，没有 score_metric）
        earliest = {"bench": "makesense_ts", "mode": "think", "model": "ref", "score": 61.5, "rate": 61.5, "n": 6, "minutes": 2.0}
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "out"
            prep = Path(root) / "prep"
            (prep / "makesense_ts").mkdir(parents = True)
            (prep / "makesense_ts" / "items.jsonl").write_text(data = "".join(json.dumps(obj = item) + "\n" for item in items), encoding = "utf-8")
            predictions_text = "".join(mm_bench.dumps(record = record) + "\n" for record in records)
            dirs = {}
            for mode, summary in (("nothink", previous), ("think", earliest)):
                dirs[mode] = mm_local.item_dir(out_root = out, label = "ref", name = "makesense_ts", mode = mode)
                dirs[mode].mkdir(parents = True)
                (dirs[mode] / "summary.json").write_text(data = json.dumps(obj = summary), encoding = "utf-8")
                (dirs[mode] / "predictions.jsonl").write_text(predictions_text, encoding = "utf-8")
            # 其他评测集的结果目录不动
            other = mm_local.item_dir(out_root = out, label = "ref", name = "ifeval", mode = "nothink")
            other.mkdir(parents = True)
            (other / "summary.json").write_text(json.dumps({"mode": "nothink", "score": 50.0, "max_tokens": 81920}), encoding = "utf-8")
            before = (other / "summary.json").read_text(encoding = "utf-8")
            plan = mm_local.load_plan(path = mm_local.REPO / "pipeline" / "eval" / "mm_plan_t72_extra.json")
            args = SimpleNamespace(out_root = out, prep_root = prep)
            # 没有准备的题目时记下原因、保持原样
            messages = []
            mm_local.write_summary(args = SimpleNamespace(out_root = out, prep_root = Path(root) / "missing"), plan = plan, log = messages.append)
            self.assertEqual(len(messages), 2)
            self.assertIn("保持原样", messages[0])
            self.assertEqual(json.loads(s = (dirs["nothink"] / "summary.json").read_text(encoding = "utf-8")), previous)
            messages = []
            mm_local.write_summary(args = args, plan = plan, log = messages.append)
            self.assertEqual(len(messages), 2)
            saved = json.loads(s = (dirs["nothink"] / "summary.json").read_text(encoding = "utf-8"))
            # 新的汇总与直接打分的相同；不计分的片段单独计数
            for key, value in expected.items():
                self.assertEqual(saved[key], value, msg = key)
            self.assertEqual(saved["excluded"]["answers"], 2)
            # 两个计分片段都是正常窗口：英文提问 2 条找到该段；中文提问 three four 漏了 two、另一条为空 → 50%
            self.assertEqual(saved["score"], 50.0)
            self.assertEqual(saved["score_metric"], "ok_share_proper")
            self.assertEqual(saved["score_rule"]["version"], makesense_ts.SCORE_RULE_VERSION)
            # 旧规则的字段只在 old_strict_rule 中，数值不变
            for key in ("segment_share", "rate", "by_window", "verbatim_threshold"):
                self.assertNotIn(key, saved)
            self.assertEqual(saved["old_strict_rule"]["segment_share"], previous["score"])
            self.assertEqual(saved["rebuilt"]["previous_score"], previous["score"])
            self.assertEqual(saved["rebuilt"]["previous_metric"], "segment_share")
            self.assertEqual(saved["rebuilt"]["earlier"], previous["rebuilt"])
            # 生成设置、用时等其余字段不变，键的顺序为题头、汇总、其余字段
            self.assertEqual((saved["minutes"], saved["max_tokens"], saved["model"], saved["unfinished_thinking"]), (1.8, 81920, "ref", 0))
            self.assertEqual(list(saved)[:4], ["bench", "mode", "model", "score"])
            self.assertIn("主指标 score：50.0", (dirs["nothink"] / "summary.md").read_text(encoding = "utf-8"))
            earliest_saved = json.loads(s = (dirs["think"] / "summary.json").read_text(encoding = "utf-8"))
            self.assertEqual(earliest_saved["rebuilt"]["previous_metric"], "rate")
            self.assertEqual(earliest_saved["score"], 50.0)
            # 预测与其他评测集的结果不变
            self.assertEqual((dirs["nothink"] / "predictions.jsonl").read_text(encoding = "utf-8"), predictions_text)
            self.assertEqual((other / "summary.json").read_text(encoding = "utf-8"), before)
            table = (out / "summary.md").read_text(encoding = "utf-8")
            self.assertIn("| makesense_ts | 非思考 | 找到该段的比例（窗口正常的题）（边界容差规则，%，越高越好） | 50.0 |", table)
            saved_batch = json.loads(s = (out / "summary.json").read_text(encoding = "utf-8"))
            self.assertEqual(saved_batch["makesense_score_rule"]["tau"], 0.15)
            self.assertEqual(saved_batch["makesense_score_rule"]["score_metric"], "ok_share_proper")
            # 重复运行不再改动
            files = [dirs["nothink"] / "summary.json", dirs["nothink"] / "summary.md", dirs["think"] / "summary.json", out / "summary.md", out / "summary.json"]
            first = [path.read_bytes() for path in files]
            messages = []
            mm_local.write_summary(args = args, plan = plan, log = messages.append)
            self.assertEqual(messages, [])
            self.assertEqual([path.read_bytes() for path in files], first)
            self.assertEqual(mm_local.refresh_makesense(out_root = out, prep_root = prep), [])
            # 准备的题目与预测的窗口对不上时不重算（准备结果在评测之后变过）
            changed = dict(items[0])
            changed["q"] = {**items[0]["q"], "start": 1.6}
            with self.assertRaises(ValueError):
                mm_local.rescore_makesense(records = [dict(records[0])], items = {changed["id"]: changed})

    def test_round2_unchanged(self):
        # 没有第三批结果时，设置说明与表格不出现第三批的内容
        with tempfile.TemporaryDirectory() as root:
            table, _ = mm_local.summary_table(out_root = Path(root), plan = [("ref", "mmau", "nothink")])
            self.assertNotIn("第三批", table)
            self.assertNotIn("## 纯文字", table)
            self.assertNotIn("## 时间段提问", table)


if __name__ == "__main__":
    unittest.main()
