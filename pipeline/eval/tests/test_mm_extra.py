"""#72 第三批（IFEval、Speech-IFEval、时间段提问 makesense_ts）的单元测试：python -m unittest pipeline.eval.tests.test_mm_extra

只在 CPU 上运行，不读评测集文件、不调用外部服务：

- PromptTest：各项目的提示（IFEval 只有原题；Speech-IFEval 的系统消息与「音频 + 指令」；级联参照的
  "Speech Input: …\\n\\n…"；时间段提问每个片段两条、X 与 Y 保留一位小数；纯文字变体为词级时间戳的 JSON、一个空行与提问，
  带时间标签的变体为 tsaudio 部分），系统消息排在用户回合之前，只有文字的请求不带媒体、提示长度即 token 数，text 与 tsaudio
  类的多模态上限与采样，tsaudio 交给容器的写法。
- TimedAudioTest：带时间标签的音频序列（相邻同标签共用、首尾位置、<|audio_pad|> 个数等于音频 token 数）；有融合模型目录的
  processor 时（仓库中的 qwen3.5-0.8b-mllm，代码与分词器与 2B 相同）另与融合 processor 自己的 replace_video_token 写法、整串分词
  的结果、transformers 一侧的输入与预期的提示长度核对。
- MakeSenseScoreTest：手写回答的打分（只答该段、转写整段、空回答、逐字比例、各语言平均与按指令分开）；主指标为只答该段的
  比例，该段错误率为次要指标；三种输入打分相同。
- WindowTest：时间窗口从词的起点到词的终点、比例在范围内、不含全部词优先、结果只由种子决定；只有一个词时记下超出范围；
  长度为 0 的词不单独成窗；窗口比例的命令行写法。
- HeldOutTest：从训练清单读出见过的片段（safe_id 写法）、默认只取没有进入训练的片段、另抽见过的片段的数量与固定性。
- PrepareTest：makesense_ts 与 Speech-IFEval 的准备（需要 soundfile 与 ffmpeg，缺少时跳过）：音频转换、选项记进 done.json、
  设置不同时视为没有准备好、各部分 / 各语言轮流排列。
- SummaryTest：第三批计划表（含时间段提问的两种变体）、纯文字一张表（ref 为原始 Qwen3.5-2B）、分项行、Speech-IFEval 遗忘率表、
  时间段提问三种输入的对比表与 --summary-only 重写；主指标还是旧写法的时间段提问结果按 predictions.jsonl 重算汇总（只做一次）。
"""

import importlib.util
import json
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pipeline.eval import makesense_ts, mm_bench, mm_local, mm_media, mm_prepare

HAS_AUDIO_TOOLS = bool(importlib.util.find_spec("soundfile") and shutil.which("ffmpeg"))


MS_TOKENS = [
    {"word": "one", "start": 0.0, "end": 0.96},
    {"word": "two", "start": 1.0, "end": 1.52},
    {"word": "three", "start": 1.6, "end": 3.04},
    {"word": "four", "start": 3.2, "end": 3.6},
    {"word": "five", "start": 3.68, "end": 4.4},
]
MODEL_DIR_08B = mm_local.REPO / "qwen3.5-0.8b-mllm"
HAS_PROCESSOR = bool(importlib.util.find_spec("transformers") and (MODEL_DIR_08B / "processing_qwen3_5_mllm.py").exists())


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
        self.assertEqual(mm_local.mm_limits(bench = bench), {"image": 0, "video": 0, "audio": 1, "av": 0, "tsaudio": 0})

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

    def test_makesense_tsaudio(self):
        bench = mm_bench.variant(name = "makesense_ts_tsaudio", mode = "nothink")
        requests = bench.requests(items = [ms_item(start = 1.04, end = 3.0)])
        self.assertEqual(requests[0]["content"][0], {"type": "tsaudio", "path": "/p/EN_x_W000001.flac", "duration": 5.0})
        self.assertEqual(requests[0]["content"][1]["text"], "What is said between 1.0 and 3.0 seconds?")
        self.assertEqual(bench.kind, "tsaudio")
        self.assertEqual(bench.sampling, "card_text_nothink")
        self.assertEqual(mm_bench.variant(name = "makesense_ts_tsaudio", mode = "think").sampling, "card_text_think")
        self.assertEqual(mm_local.mm_limits(bench = bench), {"image": 0, "video": 0, "audio": 0, "av": 0, "tsaudio": 1})
        self.assertEqual(mm_bench.prep_name(bench = "makesense_ts_tsaudio"), "makesense_ts")
        # 提示中写成一个音频标记（由 vLLM 换成带时间标签的序列）
        prompter = mm_local.Prompter.__new__(mm_local.Prompter)
        prompter.processor = FakeProcessor()
        prompter.render(content = requests[0]["content"], thinking = False)
        self.assertEqual(prompter.processor.calls[-1][0]["content"][0], {"type": "audio", "audio": "/p/EN_x_W000001.flac"})

        class FakePrompter:
            def render(self, content, thinking, system = None):
                return "prompt"

            def ids(self, text):
                return [1, 2, 3]

            def expected_len(self, ids, content):
                return 99

        row, expected = mm_local.worker_request(
            request = requests[0],
            index = 0,
            prompter = FakePrompter(),
            bench = bench,
            max_tokens = 81920,
            check = False,
        )
        self.assertEqual(row["tsaudio"], "/p/EN_x_W000001.flac")
        self.assertFalse({"images", "video", "audio", "av"} & set(row))
        self.assertEqual(expected, 99)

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


class TimedAudioTest(unittest.TestCase):
    def test_label_sharing(self):
        labels = ["<0.0 seconds>", "<0.1 seconds>", "<0.2 seconds>", "<0.2 seconds>", "<0.3 seconds>", "<0.3 seconds>"]
        text = mm_media.timed_audio_text(labels = labels)
        # 第一个位置写标签；相邻同标签共用；最后两个位置共用一个标签；<|audio_pad|> 的个数等于位置数
        self.assertEqual(
            text,
            "<0.0 seconds><|audio_pad|><0.1 seconds><|audio_pad|><0.2 seconds><|audio_pad|><|audio_pad|>"
            "<0.3 seconds><|audio_pad|><|audio_pad|>",
        )
        self.assertEqual(text.count("<|audio_pad|>"), len(labels))
        self.assertEqual(mm_media.timed_audio_text(labels = []), "")
        # 只与前一个位置比较：不相邻的相同标签各写一次
        self.assertEqual(mm_media.timed_audio_text(labels = ["<a>", "<b>", "<a>"], audio_token = "P"), "<a>P<b>P<a>P")

    @unittest.skipUnless(HAS_PROCESSOR, "需要 transformers 与仓库中的 qwen3.5-0.8b-mllm")
    def test_against_fused_processor(self):
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import _get_feat_extract_output_lengths

        from pipeline.eval import mm_hf
        from pipeline.eval.run_eval import load_processor

        processor = load_processor(model_dir = MODEL_DIR_08B)
        tokenizer = processor.tokenizer
        audio_id = tokenizer.convert_tokens_to_ids(tokens = "<|audio_pad|>")
        # 不足一个特征帧、一个位置、不满一个分块、正好在分块边界、14 秒多、30 秒
        for samples in (159, 1600, 16000, 32000, 16000 * 14 + 123, 16000 * 30):
            labels = mm_media.audio_time_labels(processor = processor, samples = samples)
            ids = mm_media.timed_audio_ids(processor = processor, samples = samples)
            count = int(_get_feat_extract_output_lengths(input_lengths = samples // 160, n_window = 50))
            self.assertEqual(len(labels), count)
            self.assertEqual(ids.count(audio_id), count)
            text = mm_media.timed_audio_text(labels = labels)
            # 逐个标签分词再拼接与整串分词相同；与融合 processor 自己（联合音视频时的 replace_video_token，视频部分为空）的写法相同
            self.assertEqual(ids, tokenizer.encode(text = text, add_special_tokens = False))
            self.assertEqual(mm_hf.timed_audio_reference(processor = processor, samples = samples), "<|audio_start|>" + text + "<|audio_end|>")
            if count:
                self.assertEqual(labels[0], "<0.0 seconds>")
                self.assertTrue(text.startswith("<0.0 seconds><|audio_pad|>"))
                self.assertTrue(text.endswith(labels[-1] + "<|audio_pad|>") or text.endswith("<|audio_pad|><|audio_pad|>"))
        # 1 秒：13 个位置，时间为 0、0.08、…、0.96 秒（每个位置 8 个特征帧）；0.16 与 0.24 秒都写作 0.2，共用一个标签
        labels = mm_media.audio_time_labels(processor = processor, samples = 16000)
        self.assertEqual(len(labels), 13)
        self.assertEqual(labels[-1], "<1.0 seconds>")
        text = mm_media.timed_audio_text(labels = labels)
        self.assertTrue(text.startswith("<0.0 seconds><|audio_pad|><0.1 seconds><|audio_pad|><0.2 seconds><|audio_pad|><|audio_pad|><0.3 seconds>"))
        self.assertEqual(text.count("seconds>"), len(set(labels)))
        # 2 秒：第二个分块从第 100 帧（1.0 秒）开始，它的第一个位置与前一个位置（0.96 秒）都写作 1.0，共用；最后一个位置 1.96 秒
        labels = mm_media.audio_time_labels(processor = processor, samples = 32000)
        self.assertEqual(labels[12:15], ["<1.0 seconds>", "<1.0 seconds>", "<1.1 seconds>"])
        self.assertIn("<1.0 seconds><|audio_pad|><|audio_pad|><1.1 seconds><|audio_pad|>", mm_media.timed_audio_text(labels = labels))
        self.assertEqual(labels[-1], "<2.0 seconds>")

    @unittest.skipUnless(HAS_PROCESSOR, "需要 transformers 与仓库中的 qwen3.5-0.8b-mllm")
    def test_both_engines_same_prompt(self):
        import numpy as np

        from pipeline.eval import mm_hf

        prompter = mm_local.Prompter(model_dir = MODEL_DIR_08B)
        processor = prompter.processor
        duration = 2.5
        content = [{"type": "tsaudio", "path": "/p/a.flac", "duration": duration}, {"type": "text", "text": "What is said between 1.0 and 2.0 seconds?"}]
        prompt = prompter.render(content = content, thinking = False)
        self.assertEqual(prompt.count("<|audio_start|><|audio_pad|><|audio_end|>"), 1)
        # vLLM 一侧：提示分词后，唯一的 <|audio_pad|> 换成 timed_audio_ids 的序列
        ids = prompter.ids(text = prompt)
        audio_id = processor.tokenizer.convert_tokens_to_ids(tokens = "<|audio_pad|>")
        position = ids.index(audio_id)
        samples = round(duration * 16000)
        expanded = ids[:position] + mm_media.timed_audio_ids(processor = processor, samples = samples) + ids[position + 1:]
        self.assertEqual(prompter.expected_len(ids = ids, content = content), len(expanded))
        # transformers 一侧：融合 processor 自己的标签写法，整串分词；特征与纯音频相同；音频位置的类型为 3
        wave = np.random.default_rng(seed = 0).standard_normal(size = samples).astype(np.float32) * 0.1
        inputs = mm_hf.timed_audio_inputs(processor = processor, prompt = prompt, wave = wave)
        self.assertEqual(inputs["input_ids"][0].tolist(), expanded)
        self.assertEqual((inputs["mm_token_type_ids"][0] == 3).tolist(), [token == audio_id for token in expanded])
        plain = processor(text = [prompt], audio = [wave], sampling_rate = 16000, return_tensors = "pt")
        self.assertTrue(bool((inputs["input_features"] == plain["input_features"]).all()))
        self.assertEqual(int(inputs["feature_attention_mask"].sum()), samples // 160)
        self.assertEqual(int((inputs["input_ids"] == audio_id).sum()), int((plain["input_ids"] == audio_id).sum()))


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

    def test_summary(self):
        zh = ms_item(uid = "ZH_y_W000002", lang = "zh")
        zh["q"].update(text = "一二三四五", window_text = "二三")
        records = [
            self.record(text = "two three", instruction = "segment_en"),
            self.record(text = "one two three four five", instruction = "segment_zh"),
            self.record(text = "二三", instruction = "segment_en", item = zh),
            self.record(text = "二", instruction = "segment_zh", item = zh),
        ]
        summary = mm_bench.BENCHES["makesense_ts"].summarize(records = records)
        # 英语：参考 4 个词，错误 0 + 3 个插入 → 75%；中文：参考 4 个字，错误 0 + 1 个删除 → 25%；各语言平均 50%（次要指标）
        self.assertEqual(summary["by_lang"]["en"]["rate"], 75.0)
        self.assertEqual(summary["by_lang"]["zh"]["metric"], "cer")
        self.assertEqual(summary["by_lang"]["zh"]["rate"], 25.0)
        self.assertEqual(summary["rate"], 50.0)
        # 主指标：只答该段的比例，英语 1/2（另一条转写整段）、中文 1/2（"二" 与 "二三" 差一半，归为其他）→ 平均 50%
        self.assertEqual(summary["score_metric"], "segment_share")
        self.assertEqual(summary["score"], summary["segment_share"])
        self.assertEqual(summary["score"], 50.0)
        self.assertEqual(summary["other_share"], 25.0)
        self.assertEqual(summary["n"], 4)
        self.assertEqual(summary["clips"], 2)
        # 转写整段：英语 1/2、中文 0/2 → 平均 25%
        self.assertEqual(summary["whole_share"], 25.0)
        self.assertEqual(summary["by_instruction"]["segment_en"]["rate"], 0.0)
        self.assertEqual(summary["by_instruction"]["segment_zh"]["by_lang"]["en"]["whole_share"], 100.0)
        self.assertEqual(summary["windows"]["out_of_range"], 0)
        self.assertNotIn("by_split", summary)
        self.assertEqual(summary["by_window"]["in_range_proper"]["rate"], 50.0)
        self.assertEqual(summary["by_window"]["fallback"], {"n": 0})
        # 窗口比例在范围外的片段归到 fallback
        short = ms_item(uid = "EN_z_W000009")
        short["q"].update(in_range = False, proper = False)
        records.append(self.record(text = "two three", item = short))
        summary = mm_bench.BENCHES["makesense_ts"].summarize(records = records)
        self.assertEqual(summary["by_window"]["fallback"]["n"], 1)
        # 英语只答该段 2/3（各语言的比例先取两位小数，66.67）、中文 1/2 → 主指标 58.34%；错误率不变成主指标
        self.assertEqual(summary["score"], 58.34)
        self.assertNotEqual(summary["score"], summary["rate"])
        # 三种输入打分与汇总相同
        for name in mm_bench.MAKESENSE_BENCHES:
            self.assertEqual(mm_bench.BENCHES[name].summarize(records = records), summary)
        self.assertEqual(summary["windows"]["out_of_range"], 1)
        self.assertEqual(summary["windows"]["whole_clip_window"], 1)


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
        self.assertEqual(len(plan), 10 + 8)
        self.assertEqual([item for item in plan if item[1] == "speech_ifeval_cascade"], [("ref", "speech_ifeval_cascade", "nothink"), ("ref", "speech_ifeval_cascade", "think")])
        # 时间段提问的两种变体：纯文字只用 ref（原始 Qwen3.5-2B），带时间标签的音频只用 #80 最后一步
        self.assertEqual([item for item in plan if item[1] == "makesense_ts_json"], [("ref", "makesense_ts_json", "nothink"), ("ref", "makesense_ts_json", "think")])
        run = "c-frmix-kl32tail-lr1e-6-full@317483"
        self.assertEqual([item for item in plan if item[1] == "makesense_ts_tsaudio"], [(run, "makesense_ts_tsaudio", "nothink"), (run, "makesense_ts_tsaudio", "think")])
        chosen = mm_local.select_plan(plan = plan, benches = "makesense_ts_json,makesense_ts_tsaudio")
        self.assertEqual(chosen, [
            ("ref", "makesense_ts_json", "nothink"),
            (run, "makesense_ts_tsaudio", "nothink"),
            ("ref", "makesense_ts_json", "think"),
            (run, "makesense_ts_tsaudio", "think"),
        ])
        ordered = mm_local.select_plan(plan = plan)
        # 先全部非思考，再全部思考；同一模式内级联参照在语音输入之前
        names = [name for _, name, mode in ordered if mode == "nothink"]
        self.assertLess(names.index("speech_ifeval_cascade"), names.index("speech_ifeval"))
        self.assertTrue(all(mode == "nothink" for _, _, mode in ordered[:9]))
        self.assertLess(names.index("makesense_ts"), names.index("makesense_ts_tsaudio"))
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
                "score_metric": "segment_share",
                "whole_share": 30.0,
                "other_share": 30.0,
                "empty_share": 5.0,
                "rate": 61.5,
                "by_instruction": {"segment_en": {"rate": 38.0, "segment_share": 44.0}, "segment_zh": {"rate": 42.0, "segment_share": 36.0}},
                "n": 214,
            }
            write(label = run, name = "makesense_ts", summary = makesense)
            write(label = "ref", name = "makesense_ts_json", summary = {**makesense, "mode": "nothink", "score": 12.0})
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
            # 主指标为只答该段的比例，该段错误率为次要的分项
            self.assertIn("| makesense_ts | 思考 | 只答该段的比例（各语言平均，%，越高越好） | — | 40.0 |", audio)
            self.assertIn("| makesense_ts（英文提问） | 思考 | 只答该段的比例（%） | — | 44.0 |", audio)
            self.assertIn("| makesense_ts（转写整段） | 思考 | 回答为整段片段转写的比例（%） | — | 30.0 |", audio)
            self.assertIn("| makesense_ts（该段错误率） | 思考 | 该段 WER / CER（各语言平均，%，越低越好；次要指标） | — | 61.5 |", audio)
            # 带时间标签的音频只计划了 #80 最后一步
            self.assertIn("| makesense_ts_tsaudio | 非思考 | 只答该段的比例（各语言平均，%，越高越好） | 不评测 | — |", audio)
            self.assertIn("| makesense_ts_json | 非思考 | 只答该段的比例（各语言平均，%，越高越好） | 12.0 | 不评测 |", text)
            # 三种输入放在一起的表：只有文字时 ref 是原始 Qwen3.5-2B，音频输入中是 #80 起点
            compare = table.split("## 时间段提问（三种输入）")[1]
            self.assertIn("| 输入 | 模型 | 模式 | 只答该段（主指标） | 转写整段 | 其他 | 其中空回答 | 该段错误率 |", compare)
            self.assertIn(
                "| makesense_ts：音频 | #80（c-frmix 回放，语言模型峰值学习率 1e-6）第 317,483 步 | 思考 | 40.0 | 30.0 | 30.0 | 5.0 | 61.5 |",
                compare,
            )
            self.assertIn("| makesense_ts：音频 | #80 起点（原始语言模型 + 只训练 2,700 步的 projector） | 非思考 | — | — | — | — | — |", compare)
            self.assertIn("| makesense_ts_json：词级时间戳 JSON（只有文字） | 原始 Qwen3.5-2B | 非思考 | 12.0 |", compare)
            self.assertIn("| makesense_ts_tsaudio：音频，每个音频位置带时间标签 | #80（c-frmix 回放，语言模型峰值学习率 1e-6）第 317,483 步 | 思考 | — |", compare)
            self.assertNotIn("makesense_ts_tsaudio：音频，每个音频位置带时间标签 | #80 起点", compare)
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
        """主指标还是旧写法（score 为该段错误率）的结果：汇总前按 predictions.jsonl 重算，只做一次，其余字段不变。"""
        bench = mm_bench.variant(name = "makesense_ts", mode = "nothink")
        zh = ms_item(uid = "ZH_y_W000002", lang = "zh")
        zh["q"].update(text = "一二三四五", window_text = "二三")
        records = []
        for item, texts in ((ms_item(), ("two three", "one two three four five")), (zh, ("二三", "二"))):
            for request, text in zip(bench.requests(items = [item]), texts):
                records.append(mm_bench.record_of(bench = bench, request = request, text = text, raw = text, extra = {"new_tokens": 3}))
        current = bench.summarize(records = records)
        old = {key: value for key, value in current.items() if key not in ("score_metric", "rate")}
        old.update(score = current["rate"], bench = "makesense_ts", mode = "nothink", model = "ref", minutes = 1.8, max_tokens = 81920)
        self.assertNotEqual(current["score"], current["rate"] + 1)
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            item_dir = mm_local.item_dir(out_root = out, label = "ref", name = "makesense_ts", mode = "nothink")
            item_dir.mkdir(parents = True)
            (item_dir / "summary.json").write_text(json.dumps(old), encoding = "utf-8")
            (item_dir / "predictions.jsonl").write_text("".join(mm_bench.dumps(record = record) + "\n" for record in records), encoding = "utf-8")
            # 第二轮的结果目录（其他评测集）不动
            other = mm_local.item_dir(out_root = out, label = "ref", name = "mmau", mode = "nothink")
            other.mkdir(parents = True)
            (other / "summary.json").write_text(json.dumps({"mode": "nothink", "score": 50.0, "max_tokens": 81920}), encoding = "utf-8")
            before = (other / "summary.json").read_text(encoding = "utf-8")
            messages = []
            plan = mm_local.load_plan(path = mm_local.REPO / "pipeline" / "eval" / "mm_plan_t72_extra.json")
            mm_local.write_summary(args = SimpleNamespace(out_root = out), plan = plan, log = messages.append)
            saved = json.loads((item_dir / "summary.json").read_text(encoding = "utf-8"))
            self.assertEqual(saved["score"], current["segment_share"])
            self.assertEqual(saved["score_metric"], "segment_share")
            self.assertEqual(saved["rate"], current["rate"])
            self.assertEqual(saved["rebuilt"]["previous_score"], current["rate"])
            self.assertEqual(saved["rebuilt"]["previous_metric"], "rate")
            # 生成设置、用时等其余字段不变
            self.assertEqual((saved["minutes"], saved["max_tokens"], saved["model"]), (1.8, 81920, "ref"))
            self.assertIn(f"主指标 score：{current['segment_share']}", (item_dir / "summary.md").read_text(encoding = "utf-8"))
            self.assertEqual(len(messages), 1)
            self.assertEqual((other / "summary.json").read_text(encoding = "utf-8"), before)
            summary = (out / "summary.md").read_text(encoding = "utf-8")
            self.assertIn(f"| makesense_ts | 非思考 | 只答该段的比例（各语言平均，%，越高越好） | {current['segment_share']} |", summary)
            # 已经是新写法时不再重算
            self.assertEqual(mm_local.refresh_makesense(out_root = out), [])
            self.assertEqual(json.loads((item_dir / "summary.json").read_text(encoding = "utf-8"))["rebuilt"], saved["rebuilt"])

    def test_round2_unchanged(self):
        # 没有第三批结果时，设置说明与表格不出现第三批的内容
        with tempfile.TemporaryDirectory() as root:
            table, _ = mm_local.summary_table(out_root = Path(root), plan = [("ref", "mmau", "nothink")])
            self.assertNotIn("第三批", table)
            self.assertNotIn("## 纯文字", table)
            self.assertNotIn("## 时间段提问", table)


if __name__ == "__main__":
    unittest.main()
